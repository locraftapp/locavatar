#include "models/model_loader.h"
#include "models/vidu_avatar.h"
#include "models/vidu_conditioning_internal.h"
#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/Context.h>
#include <ATen/autocast_mode.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace {
using at::Tensor;

struct VaeProf {
    static bool on() {
        static const bool enabled = std::getenv("LOCAVATAR_VAE_PROFILE") != nullptr;
        return enabled;
    }
    static void add(const char* name, double ms) {
        static std::unordered_map<std::string, double> totals;
        totals[name] += ms;
        static const bool enabled = on();
        if (enabled) std::fprintf(stderr, "[vae-prof] %-22s %8.2f ms (total %8.2f)\n", name, ms, totals[name]);
    }
};

struct VaeScope {
    const char* name;
    std::chrono::steady_clock::time_point start;
    explicit VaeScope(const char* n) : name(n) {
        if (VaeProf::on()) {
            cudaDeviceSynchronize();
            start = std::chrono::steady_clock::now();
        }
    }
    ~VaeScope() {
        if (VaeProf::on()) {
            cudaDeviceSynchronize();
            VaeProf::add(name, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        }
    }
};

constexpr int channels = 48;
static void vae_dbg(const char* where, const at::Tensor& a, const at::Tensor& b) {
    static const bool enabled = std::getenv("LOCAVATAR_VAE_DEBUG") != nullptr;
    if (!enabled) return;
    std::fprintf(stderr, "[vae-dbg] %s a sizes:", where);
    for (auto s : a.sizes()) std::fprintf(stderr, " %lld", (long long)s);
    std::fprintf(stderr, "  b sizes:");
    for (auto s : b.sizes()) std::fprintf(stderr, " %lld", (long long)s);
    std::fprintf(stderr, "\n");
}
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
            auto tensor = at::from_blob(raw.data(), raw.shape(), at::TensorOptions().dtype(dtype))
                              .to(cuda_options(compute_dtype_, device_));
            // cuDNN's NHWC kernels are markedly faster than NCHW on Turing; keep decoder conv
            // weights in channels-last so at::conv3d/conv2d dispatch to them. The encoder still
            // runs its layout-shuffling shortcut in NCDHW, so it keeps NCHW weights.
            if (decoder_ && !key.ends_with("gamma")) {
                if (tensor.dim() == 5) tensor = tensor.contiguous(at::MemoryFormat::ChannelsLast3d);
                else if (tensor.dim() == 4) tensor = tensor.contiguous(at::MemoryFormat::ChannelsLast);
            }
            weights_.emplace(key, std::move(tensor));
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
                          .permute({0, 1, 6, 4, 2, 3, 5}).reshape({1, 12, 1, height, width})
                          .to(at::kBFloat16).contiguous(at::MemoryFormat::ChannelsLast3d);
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
                frames = at::constant_pad_nd(frames, {0, 1, 0, 1}).contiguous(at::MemoryFormat::ChannelsLast);
                hidden = conv2(frames, group + "2.resample.1", 2, 0).unsqueeze(0).transpose(1, 2);
            }
            auto shortcut = temporal == 2 ? at::constant_pad_nd(input, {0, 0, 0, 0, 1, 0}) : input;
            const auto out_h = hidden.size(3), out_w = hidden.size(4), out_channels = hidden.size(1);
            shortcut = shortcut.reshape({1, input.size(1), 1, temporal, out_h, spatial, out_w, spatial})
                           .permute({0, 1, 3, 5, 7, 2, 4, 6})
                           .reshape({1, out_channels, -1, 1, out_h, out_w}).mean(2)
                           .contiguous(at::MemoryFormat::ChannelsLast3d);
            hidden = hidden + shortcut;
        }
            hidden = middle(hidden, "encoder.middle.");
            hidden = conv3(norm_silu(hidden, "encoder.head.0"), "encoder.head.2");
            return ((conv3(hidden, "conv1").slice(1, 0, channels) - center_) * inverse_std_).to(at::kFloat);
    }

    // Causal multi-frame video encode matching official Wan2.2_VAE._encode() for T = 1 + 4*N frames.
    // Input:  [1, 3, T, H, W] FP32 in [-1, 1] on CUDA
    // Output: [1, 48, 1 + (T - 1) / 4, H / 16, W / 16] FP32 on CUDA
    Tensor encode_video(const Tensor& pixels) {
        c10::cuda::CUDAGuard guard(device_);
        VaeAutocast autocast(compute_dtype_);
        const int64_t total_t = pixels.size(2);
        const int64_t height = pixels.size(3) / 2;
        const int64_t width = pixels.size(4) / 2;
        if (total_t < 1 || (total_t - 1) % 4 != 0)
            throw std::invalid_argument("Wan2.2 encode_video requires T = 1 + 4*N frames");

        auto patched = pixels.reshape({1, 3, total_t, height, 2, width, 2})
                           .permute({0, 1, 6, 4, 2, 3, 5})
                           .reshape({1, 12, total_t, height, width})
                           .to(compute_dtype_)
                           .contiguous(at::MemoryFormat::ChannelsLast3d);

        history_.clear();
        std::unordered_map<std::string, Tensor> time_cache;
        const int64_t iters = 1 + (total_t - 1) / 4;
        std::vector<Tensor> chunks;
        chunks.reserve(iters);

        for (int64_t it = 0; it < iters; ++it) {
            Tensor x = (it == 0) ? patched.slice(2, 0, 1) : patched.slice(2, 1 + 4 * (it - 1), 1 + 4 * it);
            auto hidden = conv3(x, "encoder.conv1", true);

            for (int level = 0; level < 4; ++level) {
                const auto group = "encoder.downsamples." + std::to_string(level) + ".downsamples.";
                const auto input = hidden;
                for (int block = 0; block < 2; ++block)
                    hidden = residual_cached(hidden, group + std::to_string(block), true);

                const int spatial = level < 3 ? 2 : 1;
                const int temporal = (level == 1 || level == 2) ? 2 : 1;
                if (spatial == 2) {
                    const int64_t cur_t = hidden.size(2);
                    auto frames = hidden.transpose(1, 2).reshape({cur_t, hidden.size(1), hidden.size(3), hidden.size(4)});
                    frames = at::constant_pad_nd(frames, {0, 1, 0, 1}).contiguous(at::MemoryFormat::ChannelsLast);
                    hidden = conv2(frames, group + "2.resample.1", 2, 0)
                                 .reshape({1, cur_t, hidden.size(1), hidden.size(3) / 2, hidden.size(4) / 2})
                                 .transpose(1, 2)
                                 .contiguous(at::MemoryFormat::ChannelsLast3d);
                }
                if (temporal == 2) {
                    const std::string tkey = group + "2.time_conv";
                    auto found = time_cache.find(tkey);
                    if (found == time_cache.end()) {
                        time_cache[tkey] = hidden.clone();
                    } else {
                        auto next_cache = hidden.slice(2, hidden.size(2) - 1, hidden.size(2)).clone();
                        auto cat = at::cat({found->second.slice(2, found->second.size(2) - 1, found->second.size(2)), hidden}, 2)
                                       .contiguous(at::MemoryFormat::ChannelsLast3d);
                        const auto& tk = weight(tkey + ".weight");
                        const auto& tb = weight(tkey + ".bias");
                        hidden = at::conv3d(cat, tk, tb, {2, 1, 1}, {0, 0, 0}, {1, 1, 1}, 1);
                        found->second = std::move(next_cache);
                    }
                }
                // AvgDown3D shortcut (wan2_2.py:325-357)
                const int64_t in_t = input.size(2);
                const int64_t pad_t = (temporal - in_t % temporal) % temporal;
                auto sc = pad_t > 0 ? at::constant_pad_nd(input, {0, 0, 0, 0, pad_t, 0}) : input;
                const int64_t out_t = sc.size(2) / temporal;
                const int64_t out_h = hidden.size(3), out_w = hidden.size(4), out_channels = hidden.size(1);
                sc = sc.contiguous()
                       .reshape({1, input.size(1), out_t, temporal, out_h, spatial, out_w, spatial})
                       .permute({0, 1, 3, 5, 7, 2, 4, 6})
                       .contiguous()
                       .reshape({1, out_channels, -1, out_t, out_h, out_w})
                       .mean(2)
                       .contiguous(at::MemoryFormat::ChannelsLast3d);
                hidden = hidden + sc;
            }
            hidden = middle_cached(hidden, "encoder.middle.", true);
            hidden = conv3(norm_silu(hidden, "encoder.head.0"), "encoder.head.2", true);
            chunks.push_back(std::move(hidden));
        }
        history_.clear();
        auto out = at::cat(chunks, 2).contiguous(at::MemoryFormat::ChannelsLast3d);
        return ((conv3(out, "conv1", false).slice(1, 0, channels) - center_) * inverse_std_).to(at::kFloat);
    }

    Tensor decode(const Tensor& latent) {
        c10::cuda::CUDAGuard guard(device_);
        VaeAutocast autocast(compute_dtype_);
        const auto dims = std::array{latent.size(3), latent.size(4)};
        if (!first_ && resolution_ != dims) throw std::invalid_argument("Vidu video VAE stream changed resolution");
        resolution_ = dims;
        auto projected = [&] {
            VaeScope scope("conv2");
            return conv3((latent.to(compute_dtype_) / inverse_std_ + center_).contiguous(at::MemoryFormat::ChannelsLast3d), "conv2");
        }();
        std::vector<Tensor> decoded;
        for (int64_t index = 0; index < projected.size(2); ++index) {
            auto hidden = [&] {
                VaeScope scope("decoder.conv1");
                return conv3(projected.slice(2, index, index + 1), "decoder.conv1", true);
            }();
            {
                VaeScope scope("middle");
                hidden = middle(hidden, "decoder.middle.");
            }
            for (int level = 0; level < 4; ++level) {
                const auto group = "decoder.upsamples." + std::to_string(level) + ".upsamples.";
                const auto input = hidden;
                {
                    VaeScope scope("residual");
                    for (int block = 0; block < 3; ++block)
                        hidden = residual(hidden, group + std::to_string(block));
                }
                if (level == 3) break;
                const int temporal = level < 2 ? 2 : 1;
                if (temporal == 2) {
                    VaeScope scope("temporal_up");
                    hidden = temporal_up(hidden, group + "3.time_conv");
                }
                const auto frames = hidden.size(2), depth = hidden.size(1);
                const auto height = hidden.size(3), width = hidden.size(4);
                {
                    VaeScope scope("spatial_upsample");
                    auto spatial = hidden.transpose(1, 2).squeeze(0);
                    if (!spatial.is_contiguous(at::MemoryFormat::ChannelsLast))
                        spatial = spatial.contiguous(at::MemoryFormat::ChannelsLast);
                    spatial = at::_upsample_nearest_exact2d(spatial, {height * 2, width * 2}, 2.0, 2.0);
                    hidden = conv2(spatial, group + "3.resample.1", 1, 1)
                                 .unsqueeze(0).transpose(1, 2);
                }
                {
                    VaeScope scope("shortcut");
                    const auto source_frames = input.size(2);
                    const int skip_t = first_ ? temporal - 1 : 0;
                    if (hidden.scalar_type() == at::kHalf &&
                        hidden.is_contiguous(at::MemoryFormat::ChannelsLast3d) &&
                        input.is_contiguous(at::MemoryFormat::ChannelsLast3d)) {
                        vidu::vae_add_upsample_shortcut_f16_cl(
                            input.data_ptr(), hidden.data_ptr(), static_cast<int>(input.size(1)),
                            static_cast<int>(depth), static_cast<int>(hidden.size(2)), skip_t, temporal,
                            static_cast<int>(height), static_cast<int>(width),
                            c10::cuda::getCurrentCUDAStream().stream());
                    } else if (hidden.scalar_type() == at::kBFloat16 && input.scalar_type() == at::kBFloat16 &&
                               hidden.is_contiguous(at::MemoryFormat::ChannelsLast3d) &&
                               input.is_contiguous(at::MemoryFormat::ChannelsLast3d)) {
                        vidu::vae_add_upsample_shortcut_bf16_cl(
                            input.data_ptr(), hidden.data_ptr(),
                            static_cast<int>(input.size(1)), static_cast<int>(depth),
                            static_cast<int>(source_frames), static_cast<int>(hidden.size(2)),
                            skip_t, temporal, static_cast<int>(height), static_cast<int>(width),
                            c10::cuda::getCurrentCUDAStream().stream());
                    } else {
                        auto shortcut = at::repeat_interleave(input, depth * temporal * 4 / input.size(1), 1)
                                            .reshape({1, depth, temporal, 2, 2, source_frames, height, width})
                                            .permute({0, 1, 5, 2, 6, 3, 7, 4})
                                            .reshape({1, depth, source_frames * temporal, height * 2, width * 2});
                        hidden.add_(shortcut.slice(2, skip_t));
                    }
                }
            }
            {
                VaeScope scope("head");
                decoded.push_back(conv3(norm_silu(hidden, "decoder.head.0"), "decoder.head.2", true));
            }
            first_ = false;
        }
        int64_t total_frames = 0;
        for (const auto& entry : decoded) total_frames += entry.size(2);
        const auto height = decoded.front().size(3), width = decoded.front().size(4);
        auto output = at::empty({total_frames, 3, height * 2, width * 2}, cuda_options(at::kFloat, device_));
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        int64_t frame_offset = 0;
        for (const auto& entry : decoded) {
            auto channels_last = entry.is_contiguous(at::MemoryFormat::ChannelsLast3d)
                ? entry : entry.contiguous(at::MemoryFormat::ChannelsLast3d);
            if (channels_last.scalar_type() == at::kHalf) {
                vidu::vae_decode_finalize_f16_cl_to_fp32_nchw(
                    channels_last.data_ptr(), output.narrow(0, frame_offset, channels_last.size(2)).data_ptr<float>(),
                    static_cast<int>(channels_last.size(2)), static_cast<int>(height), static_cast<int>(width), stream);
            } else if (channels_last.scalar_type() == at::kBFloat16) {
                vidu::vae_decode_finalize_bf16_cl_to_fp32_nchw(
                    channels_last.data_ptr(), output.narrow(0, frame_offset, channels_last.size(2)).data_ptr<float>(),
                    static_cast<int>(channels_last.size(2)), static_cast<int>(height), static_cast<int>(width), stream);
            } else {
                auto shuffled = channels_last.to(at::MemoryFormat::Contiguous)
                    .reshape({1, 3, 2, 2, channels_last.size(2), height, width})
                    .permute({0, 1, 4, 5, 3, 6, 2})
                    .reshape({3, channels_last.size(2), height * 2, width * 2})
                    .clamp(-1, 1).to(at::kFloat).transpose(0, 1).contiguous();
                output.narrow(0, frame_offset, channels_last.size(2)).copy_(shuffled);
            }
            frame_offset += channels_last.size(2);
        }
        return output;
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
        auto in = input.scalar_type() == compute_dtype_ ? input : input.to(compute_dtype_);
        if (!in.is_contiguous(at::MemoryFormat::ChannelsLast3d))
            in = in.contiguous(at::MemoryFormat::ChannelsLast3d);
        int64_t front = kernel.size(2) - 1;
        Tensor previous;
        if (cache) {
            auto& slot = history_[name];
            if (slot.defined()) previous = slot;
        }
        const int64_t prev_t = previous.defined() ? previous.size(2) : 0;
        const int64_t cur_t = in.size(2);
        // Cached 3-D convs see the last (kernel_t - 1) frames of the previous chunk; anything
        // not covered by real history is zero padding, and a surplus is cropped off the front.
        if (previous.defined()) front -= prev_t;
        const int64_t pad_front = std::max<int64_t>(front, 0);
        const int64_t drop = front < 0 ? -front : 0;
        const int64_t prev_used = std::max<int64_t>(prev_t - drop, 0);
        Tensor hidden = in;
        if (pad_front > 0 || prev_used > 0) {
            // Assemble the temporal window in one channels-last buffer instead of
            // at::cat + at::constant_pad_nd, both of which allocate and copy.
            const int64_t ch = in.size(1), height = in.size(3), width = in.size(4);
            const int64_t total_t = pad_front + prev_used + cur_t;
            hidden = at::empty({1, ch, total_t, height, width}, in.options(), at::MemoryFormat::ChannelsLast3d);
            auto stream = c10::cuda::getCurrentCUDAStream().stream();
            const size_t frame_bytes = static_cast<size_t>(ch) * height * width * in.element_size();
            auto* dst = static_cast<char*>(hidden.data_ptr());
            if (pad_front > 0) cudaMemsetAsync(dst, 0, pad_front * frame_bytes, stream);
            if (prev_used > 0) {
                const auto* src = static_cast<const char*>(previous.data_ptr()) + drop * frame_bytes;
                cudaMemcpyAsync(dst + pad_front * frame_bytes, src, prev_used * frame_bytes,
                                cudaMemcpyDeviceToDevice, stream);
            }
            cudaMemcpyAsync(dst + (pad_front + prev_used) * frame_bytes, in.data_ptr(), cur_t * frame_bytes,
                            cudaMemcpyDeviceToDevice, stream);
        }
        if (cache) {
            const int64_t keep = std::min<int64_t>(2, hidden.size(2));
            const int64_t start_t = hidden.size(2) - keep;
            auto history = at::empty({1, hidden.size(1), keep, hidden.size(3), hidden.size(4)},
                                     hidden.options(), at::MemoryFormat::ChannelsLast3d);
            const size_t frame_bytes = static_cast<size_t>(hidden.size(1)) * hidden.size(3) * hidden.size(4) *
                                       hidden.element_size();
            cudaMemcpyAsync(history.data_ptr(), static_cast<const char*>(hidden.data_ptr()) + start_t * frame_bytes,
                            keep * frame_bytes, cudaMemcpyDeviceToDevice, c10::cuda::getCurrentCUDAStream().stream());
            history_[name] = std::move(history);
        }
        const auto py = kernel.size(3) / 2, px = kernel.size(4) / 2;
        static const bool conv_dbg = std::getenv("LOCAVATAR_VAE_DEBUG") != nullptr;
        if (conv_dbg) {
            std::fprintf(stderr, "[vae-conv] %s in_t=%lld k_t=%lld prev_t=%lld pad=%lld total_t=%lld\n",
                         name.c_str(), (long long)in.size(2), (long long)kernel.size(2), (long long)prev_t,
                         (long long)pad_front, (long long)hidden.size(2));
        }
        return at::conv3d(hidden, kernel, weight(name + ".bias"), {1, 1, 1}, {0, py, px}, {1, 1, 1}, 1);
    }

    Tensor temporal_up(const Tensor& input, const std::string& name) {
        if (first_) return input;
        if (!history_.contains(name) && input.size(2) == 1)
            history_[name] = at::zeros_like(input, at::MemoryFormat::ChannelsLast3d);
        auto output = conv3(input, name, true);
        const auto depth = input.size(1), frames = input.size(2), height = input.size(3), width = input.size(4);
        if (output.scalar_type() == at::kHalf && output.is_contiguous(at::MemoryFormat::ChannelsLast3d)) {
            auto unpacked = at::empty({1, depth, frames * 2, height, width}, output.options(),
                                      at::MemoryFormat::ChannelsLast3d);
            vidu::vae_temporal_unpack_f16_cl(output.data_ptr(), unpacked.data_ptr(), static_cast<int>(frames),
                                             static_cast<int>(height), static_cast<int>(width),
                                             static_cast<int>(depth),
                                             c10::cuda::getCurrentCUDAStream().stream());
            return unpacked;
        }
        if (output.scalar_type() == at::kBFloat16 && output.is_contiguous(at::MemoryFormat::ChannelsLast3d)) {
            auto unpacked = at::empty({1, depth, frames * 2, height, width}, output.options(),
                                      at::MemoryFormat::ChannelsLast3d);
            vidu::vae_temporal_unpack_bf16_cl(output.data_ptr(), unpacked.data_ptr(),
                                              static_cast<int>(frames), static_cast<int>(height),
                                              static_cast<int>(width), static_cast<int>(depth),
                                              c10::cuda::getCurrentCUDAStream().stream());
            return unpacked;
        }
        return output.reshape({1, 2, depth, frames, height, width})
            .permute({0, 2, 3, 1, 4, 5}).reshape({1, depth, frames * 2, height, width});
    }

    Tensor norm_impl(const Tensor& input, const std::string& name, bool apply_silu) const {
        const auto& gamma = weight(name + ".gamma");
        const int channels_per_pixel = static_cast<int>(input.size(1));
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        if (input.scalar_type() == at::kHalf) {
            if (input.dim() == 5 && input.is_contiguous(at::MemoryFormat::ChannelsLast3d)) {
                auto output = at::empty_like(input, at::MemoryFormat::ChannelsLast3d);
                vidu::vae_rms_norm_f16_cl(input.data_ptr(), gamma.data_ptr(), output.data_ptr(),
                                          input.numel() / channels_per_pixel, channels_per_pixel, apply_silu, stream);
                return output;
            }
            if (input.dim() == 4 && input.is_contiguous(at::MemoryFormat::ChannelsLast)) {
                auto output = at::empty_like(input, at::MemoryFormat::ChannelsLast);
                vidu::vae_rms_norm_f16_cl(input.data_ptr(), gamma.data_ptr(), output.data_ptr(),
                                          input.numel() / channels_per_pixel, channels_per_pixel, apply_silu, stream);
                return output;
            }
        }
        if (input.scalar_type() == at::kBFloat16) {
            if (input.dim() == 5 && input.is_contiguous(at::MemoryFormat::ChannelsLast3d)) {
                auto output = at::empty_like(input, at::MemoryFormat::ChannelsLast3d);
                vidu::vae_rms_norm_bf16_cl(input.data_ptr(), gamma.data_ptr(), output.data_ptr(),
                                           input.numel() / channels_per_pixel, channels_per_pixel, apply_silu, stream);
                return output;
            }
            if (input.dim() == 4 && input.is_contiguous(at::MemoryFormat::ChannelsLast)) {
                auto output = at::empty_like(input, at::MemoryFormat::ChannelsLast);
                vidu::vae_rms_norm_bf16_cl(input.data_ptr(), gamma.data_ptr(), output.data_ptr(),
                                           input.numel() / channels_per_pixel, channels_per_pixel, apply_silu, stream);
                return output;
            }
            auto src = input.contiguous();
            auto output = at::empty_like(src);
            const int outer = static_cast<int>(src.size(0));
            const int spatial = static_cast<int>(src.numel() / (int64_t(outer) * channels_per_pixel));
            vidu::vae_rms_norm_bf16(src.data_ptr(), gamma.data_ptr(), output.data_ptr(),
                                    outer, channels_per_pixel, spatial, apply_silu, stream);
            return output;
        }
        auto hidden = (input / at::norm(input, at::Scalar(2.0), {1}, true).clamp_min(1e-12)) *
                      std::sqrt(static_cast<double>(input.size(1))) * gamma;
        return apply_silu ? at::silu(hidden) : hidden;
    }

    Tensor norm(const Tensor& input, const std::string& name) const { return norm_impl(input, name, false); }
    Tensor norm_silu(const Tensor& input, const std::string& name) const { return norm_impl(input, name, true); }

    Tensor residual_cached(const Tensor& input, const std::string& group, bool use_cache) {
        const auto name = group + ".residual.";
        const auto projection = group + ".shortcut";
        auto shortcut = weights_.contains(checkpoint_key(projection + ".weight")) ? conv3(input, projection) : input;
        auto hidden = conv3(norm_silu(input, name + "0"), name + "2", use_cache);
        auto output = conv3(norm_silu(hidden, name + "3"), name + "6", use_cache);
        vae_dbg("residual", output, shortcut);
        return output + shortcut;
    }

    Tensor residual(const Tensor& input, const std::string& group) {
        return residual_cached(input, group, decoder_);
    }

    Tensor middle_cached(const Tensor& input, const std::string& name, bool use_cache) {
        auto identity = residual_cached(input, name + "0", use_cache);
        const auto group = name + "1";
        const auto depth = identity.size(1), frames = identity.size(2);
        const auto height = identity.size(3), width = identity.size(4);
        auto hidden = identity.transpose(1, 2).reshape({frames, depth, height, width});
        auto qkv = conv2(norm(hidden, group + ".norm"), group + ".to_qkv", 1, 0)
                       .reshape({frames, 1, depth * 3, -1}).transpose(2, 3).contiguous().chunk(3, -1);
        hidden = at::scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]);
        hidden = hidden.squeeze(1).transpose(1, 2).reshape({frames, depth, height, width})
                     .contiguous(at::MemoryFormat::ChannelsLast);
        auto projected = conv2(hidden, group + ".proj", 1, 0).unsqueeze(0).transpose(1, 2);
        vae_dbg("middle", projected, identity);
        hidden = projected + identity;
        return residual_cached(hidden, name + "2", use_cache);
    }

    Tensor middle(const Tensor& input, const std::string& name) {
        return middle_cached(input, name, decoder_);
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

int vidu_video_vae_encode_video(void* handle, void* input, void* output, int frames, int height, int width) {
    return invoke([&] {
        auto* model = static_cast<VideoVae*>(handle);
        if (!model || model->decoder() || !input || !output || frames < 1 || (frames - 1) % 4 != 0 ||
            height < scale || width < scale || height % scale || width % scale)
            throw std::invalid_argument("Invalid Vidu Wan video encode request");
        c10::cuda::CUDAGuard guard(model->device());
        const int64_t lat_t = 1 + (frames - 1) / 4;
        auto dst = device_view(output, {1, channels, lat_t, height / scale, width / scale}, at::kFloat, model->device());
        dst.copy_(model->encode_video(device_view(input, {1, 3, frames, height, width}, at::kFloat, model->device())));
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
