#include "models/model_loader.h"
#include "models/vidu_conditioning_internal.h"
#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/Context.h>
#include <ATen/autocast_mode.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace {
using at::Tensor;
constexpr int channels = 48;
constexpr int scale = 16;
constexpr std::array<float, channels> mean{
    -.2289f, -.0052f, -.1323f, -.2339f, -.2799f, .0174f, .1838f, .1557f,
    -.1382f, .0542f, .2813f, .0891f, .1570f, -.0098f, .0375f, -.1825f,
    -.2246f, -.1207f, -.0698f, .5109f, .2665f, -.2108f, -.2158f, .2502f,
    -.2055f, -.0322f, .1109f, .1567f, -.0729f, .0899f, -.2799f, -.1230f,
    -.0313f, -.1649f, .0117f, .0723f, -.2839f, -.2083f, -.0520f, .3748f,
    .0152f, .1957f, .1433f, -.2944f, .3573f, -.0548f, -.1681f, -.0667f,
};
constexpr std::array<float, channels> deviation{
    .4765f, 1.0364f, .4514f, 1.1677f, .5313f, .4990f, .4818f, .5013f,
    .8158f, 1.0344f, .5894f, 1.0901f, .6885f, .6165f, .8454f, .4978f,
    .5759f, .3523f, .7135f, .6804f, .5833f, 1.4146f, .8986f, .5659f,
    .7069f, .5338f, .4889f, .4917f, .4069f, .4999f, .6866f, .4093f,
    .5709f, .6065f, .6415f, .4944f, .5726f, 1.2042f, .5458f, 1.6887f,
    .3971f, 1.0600f, .3943f, .5537f, .5444f, .4089f, .7468f, .7744f,
};

at::ScalarType vae_dtype(int device) {
    static const bool force_bf16 = std::getenv("LOCAVATAR_SM75_BF16_VAE") != nullptr;
    if (force_bf16) return at::kBFloat16;
    int major = 8;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    return major < 8 ? at::kHalf : at::kBFloat16;
}

at::TensorOptions cuda_options(at::ScalarType dtype, int device = -1) {
    if (device < 0) cudaGetDevice(&device);
    return at::TensorOptions().device(at::Device(at::kCUDA, device)).dtype(dtype);
}

Tensor statistic(const std::array<float, channels>& values, int device, at::ScalarType dtype) {
    return at::tensor(at::ArrayRef<float>(values)).to(cuda_options(dtype, device)).view({1, channels, 1, 1, 1});
}

class VaeAutocast {
public:
    explicit VaeAutocast(at::ScalarType target) {
        at::autocast::set_autocast_dtype(at::kCUDA, target);
        at::autocast::set_autocast_enabled(at::kCUDA, true);
        at::autocast::increment_nesting();
    }

    ~VaeAutocast() {
        if (at::autocast::decrement_nesting() == 0) at::autocast::clear_cache();
        at::autocast::set_autocast_enabled(at::kCUDA, enabled_);
        at::autocast::set_autocast_dtype(at::kCUDA, dtype_);
    }

private:
    bool enabled_ = at::autocast::is_autocast_enabled(at::kCUDA);
    at::ScalarType dtype_ = at::autocast::get_autocast_dtype(at::kCUDA);
};

class VideoVae {
public:
    VideoVae(const char* path, bool decoder)
        : device_([] { int d = 0; cudaGetDevice(&d); return d; }()),
          compute_dtype_(vae_dtype(device_)),
          center_(statistic(mean, device_, compute_dtype_)),
          inverse_std_(1.0 / statistic(deviation, device_, compute_dtype_)),
          decoder_(decoder) {
        c10::cuda::CUDAGuard guard(device_);
        bool ema = false;
        if (decoder) {
            auto config = std::filesystem::path(path).replace_extension(".json");
            if (std::ifstream file(config); file) {
                ema = nlohmann::json::parse(file).value("use_ema", true);
            } else {
                ema = true;
            }
        }
        h3::SafetensorsLoader loader;
        if (!loader.load(path)) throw std::runtime_error("Cannot load Vidu video VAE checkpoint");
        for (const auto& key : loader.list_tensors()) {
            if (decoder && !key.starts_with(ema ? "model_ema.aestudent" : "ae.student.")) continue;
            auto raw = loader.get_tensor(key);
            at::ScalarType dtype;
            switch (raw.dtype()) {
                case h3::DataType::BF16: dtype = at::kBFloat16; break;
                case h3::DataType::FP16: dtype = at::kHalf; break;
                case h3::DataType::FP32: dtype = at::kFloat; break;
                default: throw std::runtime_error("Unsupported Vidu video VAE weight dtype");
            }
            weights_.emplace(key, at::from_blob(raw.data(), raw.shape(), at::TensorOptions().dtype(dtype))
                                      .to(cuda_options(compute_dtype_, device_)));
        }
        prefix_ = decoder ? (ema ? "model_ema.aestudent" : "ae.student.") : "";
        ema_ = ema;
        weight(decoder ? "decoder.conv1.weight" : "encoder.conv1.weight");
    }

    Tensor encode(const Tensor& pixels) {
        c10::cuda::CUDAGuard guard(device_);
        VaeAutocast autocast(compute_dtype_);
        const auto height = pixels.size(3) / 2;
        const auto width = pixels.size(4) / 2;
        auto hidden = pixels.reshape({1, 3, 1, height, 2, width, 2})
                          .permute({0, 1, 6, 4, 2, 3, 5}).reshape({1, 12, 1, height, width});
        hidden = conv3(hidden, "encoder.conv1");
        for (int level = 0; level < 4; ++level) {
            const auto group = "encoder.downsamples." + std::to_string(level) + ".downsamples.";
            const auto input = hidden;
            for (int block = 0; block < 2; ++block)
                hidden = residual(hidden, group + std::to_string(block));
            const int spatial = level < 3 ? 2 : 1;
            const int temporal = level == 1 || level == 2 ? 2 : 1;
            if (spatial == 2) {
                auto frames = hidden.transpose(1, 2).squeeze(0);
                frames = at::constant_pad_nd(frames, {0, 1, 0, 1});
                hidden = conv2(frames, group + "2.resample.1", 2, 0).unsqueeze(0).transpose(1, 2);
            }
            auto shortcut = temporal == 2 ? at::constant_pad_nd(input, {0, 0, 0, 0, 1, 0}) : input;
            const auto out_h = hidden.size(3), out_w = hidden.size(4), out_channels = hidden.size(1);
            shortcut = shortcut.reshape({1, input.size(1), 1, temporal, out_h, spatial, out_w, spatial})
                           .permute({0, 1, 3, 5, 7, 2, 4, 6})
                           .reshape({1, out_channels, -1, 1, out_h, out_w}).mean(2);
            hidden = hidden + shortcut;
        }
        hidden = middle(hidden, "encoder.middle.");
        hidden = conv3(at::silu(norm(hidden, "encoder.head.0")), "encoder.head.2");
        return ((conv3(hidden, "conv1").slice(1, 0, channels) - center_) * inverse_std_).to(at::kFloat);
    }

    Tensor decode(const Tensor& latent) {
        c10::cuda::CUDAGuard guard(device_);
        VaeAutocast autocast(compute_dtype_);
        const auto dims = std::array{latent.size(3), latent.size(4)};
        if (!first_ && resolution_ != dims) throw std::invalid_argument("Vidu video VAE stream changed resolution");
        resolution_ = dims;
        auto projected = conv3(latent.to(compute_dtype_) / inverse_std_ + center_, "conv2");
        std::vector<Tensor> decoded;
        for (int64_t index = 0; index < projected.size(2); ++index) {
            auto hidden = conv3(projected.slice(2, index, index + 1), "decoder.conv1", true);
            hidden = middle(hidden, "decoder.middle.");
            for (int level = 0; level < 4; ++level) {
                const auto group = "decoder.upsamples." + std::to_string(level) + ".upsamples.";
                const auto input = hidden;
                for (int block = 0; block < 3; ++block)
                    hidden = residual(hidden, group + std::to_string(block));
                if (level == 3) break;
                const int temporal = level < 2 ? 2 : 1;
                if (temporal == 2) hidden = temporal_up(hidden, group + "3.time_conv");
                const auto frames = hidden.size(2), depth = hidden.size(1);
                const auto height = hidden.size(3), width = hidden.size(4);
                auto spatial = hidden.transpose(1, 2).reshape({frames, depth, height, width});
                spatial = at::_upsample_nearest_exact2d(spatial.to(at::kFloat), {height * 2, width * 2}, 2.0, 2.0)
                              .to(compute_dtype_);
                hidden = conv2(spatial, group + "3.resample.1", 1, 1)
                             .reshape({1, frames, depth, height * 2, width * 2}).transpose(1, 2);
                const auto source_frames = input.size(2);
                auto shortcut = at::repeat_interleave(input, depth * temporal * 4 / input.size(1), 1)
                                    .reshape({1, depth, temporal, 2, 2, source_frames, height, width})
                                    .permute({0, 1, 5, 2, 6, 3, 7, 4})
                                    .reshape({1, depth, source_frames * temporal, height * 2, width * 2});
                hidden = hidden + shortcut.slice(2, first_ ? temporal - 1 : 0);
            }
            decoded.push_back(conv3(at::silu(norm(hidden, "decoder.head.0")), "decoder.head.2", true));
            first_ = false;
        }
        auto output = at::cat(decoded, 2);
        const auto frames = output.size(2), height = output.size(3), width = output.size(4);
        return output.reshape({1, 3, 2, 2, frames, height, width})
            .permute({0, 1, 4, 5, 3, 6, 2}).reshape({3, frames, height * 2, width * 2})
            .clamp(-1, 1).to(at::kFloat).transpose(0, 1).contiguous();
    }

    int device() const { return device_; }
    bool decoder() const { return decoder_; }
    bool first() const { return first_; }
    void reset() {
        first_ = true;
        history_.clear();
    }

private:
    std::string checkpoint_key(const std::string& name) const {
        auto key = name;
        if (ema_) key.erase(std::remove(key.begin(), key.end(), '.'), key.end());
        return prefix_ + key;
    }

    const Tensor& weight(const std::string& name) const {
        const auto search = weights_.find(checkpoint_key(name));
        if (search == weights_.end()) throw std::runtime_error("Missing Vidu video VAE tensor " + name);
        return search->second;
    }

    Tensor conv2(const Tensor& input, const std::string& name, int stride, int pad) const {
        return at::conv2d(input, weight(name + ".weight"), weight(name + ".bias"),
                          {stride, stride}, {pad, pad}, {1, 1}, 1);
    }

    Tensor conv3(const Tensor& input, const std::string& name, bool cache = false) {
        const auto& kernel = weight(name + ".weight");
        auto hidden = input;
        int64_t front = kernel.size(2) - 1;
        if (cache) {
            auto& previous = history_[name];
            if (previous.defined()) {
                front -= previous.size(2);
                hidden = at::cat({previous, input}, 2);
            }
            previous = hidden.slice(2, -2).clone();
        }
        const auto py = kernel.size(3) / 2, px = kernel.size(4) / 2;
        return at::conv3d(at::constant_pad_nd(hidden, {px, px, py, py, front, 0}).to(compute_dtype_),
                          kernel, weight(name + ".bias"), {1, 1, 1}, {0, 0, 0}, {1, 1, 1}, 1);
    }

    Tensor temporal_up(const Tensor& input, const std::string& name) {
        if (first_) return input;
        if (!history_.contains(name) && input.size(2) == 1)
            history_[name] = at::zeros_like(input);
        auto output = conv3(input, name, true);
        const auto depth = input.size(1), frames = input.size(2), height = input.size(3), width = input.size(4);
        return output.reshape({1, 2, depth, frames, height, width})
            .permute({0, 2, 3, 1, 4, 5}).reshape({1, depth, frames * 2, height, width});
    }

    Tensor norm(const Tensor& input, const std::string& name) const {
        auto length = at::norm(input, at::Scalar(2.0), {1}, true).clamp_min(1e-12);
        return (input / length) * std::sqrt(static_cast<double>(input.size(1))) * weight(name + ".gamma");
    }

    Tensor residual(const Tensor& input, const std::string& group) {
        const auto name = group + ".residual.";
        const auto projection = group + ".shortcut";
        auto shortcut = weights_.contains(checkpoint_key(projection + ".weight")) ? conv3(input, projection) : input;
        auto hidden = conv3(at::silu(norm(input, name + "0")), name + "2", decoder_);
        return conv3(at::silu(norm(hidden, name + "3")), name + "6", decoder_) + shortcut;
    }

    Tensor middle(const Tensor& input, const std::string& name) {
        auto identity = residual(input, name + "0");
        const auto group = name + "1";
        const auto depth = identity.size(1), frames = identity.size(2);
        const auto height = identity.size(3), width = identity.size(4);
        auto hidden = identity.transpose(1, 2).reshape({frames, depth, height, width});
        auto qkv = conv2(norm(hidden, group + ".norm"), group + ".to_qkv", 1, 0)
                       .reshape({frames, 1, depth * 3, -1}).transpose(2, 3).contiguous().chunk(3, -1);
        hidden = at::scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]);
        hidden = hidden.squeeze(1).transpose(1, 2).reshape({frames, depth, height, width});
        hidden = conv2(hidden, group + ".proj", 1, 0).unsqueeze(0).transpose(1, 2) + identity;
        return residual(hidden, name + "2");
    }

    int device_ = 0;
    at::ScalarType compute_dtype_ = at::kBFloat16;
    std::unordered_map<std::string, Tensor> weights_, history_;
    Tensor center_, inverse_std_;
    std::string prefix_;
    bool decoder_, ema_ = false, first_ = true;
    std::array<int64_t, 2> resolution_{};
};

Tensor device_view(void* pointer, at::IntArrayRef shape, at::ScalarType dtype, int device = -1) {
    return at::from_blob(pointer, shape, cuda_options(dtype, device));
}
}

namespace vidu::conditioning {
thread_local std::string last_error;
}
using vidu::conditioning::invoke;

extern "C" {
const char* vidu_conditioning_error() { return vidu::conditioning::last_error.c_str(); }

void* vidu_video_vae_open(const char* checkpoint, bool decoder) {
    std::unique_ptr<VideoVae> model;
    invoke([&] {
        if (!checkpoint || !*checkpoint) throw std::invalid_argument("Missing Vidu video VAE checkpoint");
        model = std::make_unique<VideoVae>(checkpoint, decoder);
    });
    return model.release();
}

void vidu_video_vae_close(void* handle) { delete static_cast<VideoVae*>(handle); }

void vidu_video_vae_reset(void* handle) {
    if (handle) static_cast<VideoVae*>(handle)->reset();
}

int vidu_video_vae_encode(void* handle, void* input, void* output, int height, int width) {
    return invoke([&] {
        auto* model = static_cast<VideoVae*>(handle);
        if (!model || model->decoder() || !input || !output || height < scale || width < scale ||
            height % scale || width % scale) throw std::invalid_argument("Invalid Vidu Wan single-image request");
        c10::cuda::CUDAGuard guard(model->device());
        auto dst = device_view(output, {1, channels, 1, height / scale, width / scale}, at::kFloat, model->device());
        dst.copy_(model->encode(device_view(input, {1, 3, 1, height, width}, at::kFloat, model->device())));
    });
}

int vidu_video_vae_decode(void* handle, void* input, void* output, int frames, int height, int width, bool bf16) {
    return invoke([&] {
        auto* model = static_cast<VideoVae*>(handle);
        if (!model || !model->decoder() || !input || !output || frames < 1 || height < 1 || width < 1)
            throw std::invalid_argument("Invalid Vidu LightVAE streaming request");
        c10::cuda::CUDAGuard guard(model->device());
        auto dst = device_view(output, {int64_t(frames) * 4 - (model->first() ? 3 : 0), 3,
                                         int64_t(height) * scale, int64_t(width) * scale}, at::kFloat, model->device());
        dst.copy_(model->decode(device_view(input, {1, channels, frames, height, width}, bf16 ? at::kBFloat16 : at::kFloat, model->device())));
    });
}

void* vidu_noise_open(uint64_t seed) {
    at::Generator* generator = nullptr;
    invoke([&] { generator = new at::Generator(at::make_generator<at::CPUGeneratorImpl>(seed)); });
    return generator;
}

void vidu_noise_close(void* generator) { delete static_cast<at::Generator*>(generator); }

int vidu_noise_fill(void* generator, void* output, int64_t tokens) {
    return invoke([&] {
        if (!generator || !output || tokens <= 0) throw std::invalid_argument("Invalid Vidu noise request");
        auto noise = at::randn({tokens, channels}, *static_cast<at::Generator*>(generator), at::kFloat);
        device_view(output, {tokens, channels}, at::kFloat).copy_(noise.to(cuda_options(at::kBFloat16)));
    });
}
}
