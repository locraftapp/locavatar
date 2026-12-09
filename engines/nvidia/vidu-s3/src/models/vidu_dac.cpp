#include "models/vidu_dac.h"

#include "core/ops.h"
#include "cuda/h3_conv.h"
#include "models/model_loader.h"
#ifdef LOCRAFT_VIDU_USE_ATEN
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#endif

#include <array>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace vidu {
namespace {
using h3::Backend;
using h3::DataType;
using h3::Tensor;

constexpr std::array<int, 4> strides{4, 5, 6, 8};
constexpr std::array<int, 3> dilations{1, 3, 9};

Tensor load(h3::SafetensorsLoader& checkpoint, const std::string& name, const std::vector<int64_t>& shape) {
    if (!checkpoint.has_tensor(name) || checkpoint.tensor_dtype(name) != DataType::FP32 || checkpoint.tensor_shape(name) != shape)
        throw std::runtime_error("Invalid Avatar Mini DAC weight: " + name);
    return checkpoint.get_tensor_cuda(name);
}

#ifdef LOCRAFT_VIDU_USE_ATEN
at::Tensor aten_view(const Tensor& tensor) {
    return at::from_blob(const_cast<void*>(tensor.data()), tensor.shape(), at::TensorOptions().device(at::kCUDA).dtype(at::kFloat));
}

Tensor aten_result(const at::Tensor& tensor) {
    Tensor result(tensor.sizes().vec(), DataType::FP32, Backend::CUDA);
    aten_view(result).copy_(tensor);
    return result;
}
#endif

Tensor snake(const Tensor& input, const Tensor& alpha, bool aligned_math) {
#ifdef LOCRAFT_VIDU_USE_ATEN
    if (aligned_math) {
        const auto signal = aten_view(input);
        const auto parameter = aten_view(alpha);
        return aten_result(signal + (parameter + 1e-9).reciprocal() * (parameter * signal).sin().pow(2));
    }
#endif
    return h3::cuda::snake1d(input, alpha);
}

struct Convolution {
    Tensor weight, bias;
    int stride, padding, dilation;
    bool aligned_math;

    Convolution(h3::SafetensorsLoader& checkpoint, const std::string& name, int input, int output, int kernel,
                bool aligned_math, int stride = 1, int padding = 0, int dilation = 1)
        : bias(load(checkpoint, name + ".bias", {output})), stride(stride), padding(padding), dilation(dilation),
          aligned_math(aligned_math) {
        const std::vector<int64_t> shape{output, input, kernel};
        if (checkpoint.has_tensor(name + ".weight")) {
            weight = load(checkpoint, name + ".weight", shape);
        } else {
            const bool legacy = checkpoint.has_tensor(name + ".weight_g");
            const auto magnitude = load(checkpoint, name + (legacy ? ".weight_g" : ".parametrizations.weight.original0"), {output, 1, 1});
            const auto direction = load(checkpoint, name + (legacy ? ".weight_v" : ".parametrizations.weight.original1"), shape);
#ifdef LOCRAFT_VIDU_USE_ATEN
            if (aligned_math) {
                weight = aten_result(at::_weight_norm(aten_view(direction), aten_view(magnitude), 0));
                return;
            }
#endif
            weight = dac::normalize_weight(direction, magnitude);
        }
    }

    Tensor forward(const Tensor& input) const {
#ifdef LOCRAFT_VIDU_USE_ATEN
        if (aligned_math) return aten_result(at::conv1d(aten_view(input), aten_view(weight), aten_view(bias),
                                                       {stride}, at::IntArrayRef{padding}, {dilation}, 1));
#endif
        return h3::cuda::conv1d(input, weight, bias, stride, padding, dilation);
    }
};

struct Residual {
    Tensor alpha_first, alpha_second;
    Convolution first, second;

    Residual(h3::SafetensorsLoader& checkpoint, const std::string& name, int channels, int dilation, bool aligned_math)
        : alpha_first(load(checkpoint, name + ".0.alpha", {1, channels, 1})),
          alpha_second(load(checkpoint, name + ".2.alpha", {1, channels, 1})),
          first(checkpoint, name + ".1", channels, channels, 7, aligned_math, 1, 3 * dilation, dilation),
          second(checkpoint, name + ".3", channels, channels, 1, aligned_math) {}

    Tensor forward(const Tensor& input) const {
        auto hidden = first.forward(snake(input, alpha_first, first.aligned_math));
        return h3::ops::add(input, second.forward(snake(hidden, alpha_second, second.aligned_math)));
    }
};

struct EncoderBlock {
    std::vector<Residual> residuals;
    Tensor alpha;
    Convolution down;

    EncoderBlock(h3::SafetensorsLoader& checkpoint, const std::string& name, int channels, int stride, bool aligned_math)
        : alpha(load(checkpoint, name + ".3.alpha", {1, channels, 1})),
          down(checkpoint, name + ".4", channels, 2 * channels, 2 * stride, aligned_math, stride, (stride + 1) / 2) {
        for (size_t index = 0; index < dilations.size(); ++index)
            residuals.emplace_back(checkpoint, name + "." + std::to_string(index) + ".block", channels, dilations[index], aligned_math);
    }

    Tensor forward(Tensor input) const {
        for (const auto& residual : residuals) input = residual.forward(input);
        return down.forward(snake(input, alpha, down.aligned_math));
    }
};

Tensor statistics(const nlohmann::json& config, const char* key, bool variance) {
    const auto values = config.at(key).get<std::vector<float>>();
    if (values.size() != AvatarDacEncoder::latent_channels) throw std::runtime_error("Invalid DAC latent statistics");
    Tensor host({AvatarDacEncoder::latent_channels}, DataType::FP32, Backend::CPU);
    auto* output = static_cast<float*>(host.data());
    for (size_t index = 0; index < values.size(); ++index) {
        if (!std::isfinite(values[index]) || (variance && values[index] <= 0.f))
            throw std::runtime_error("Invalid DAC latent statistics");
        output[index] = variance ? std::sqrt(values[index]) : values[index];
    }
    return host.to_cuda();
}
}

struct AvatarDacEncoder::Impl {
    Convolution initial, final, projection;
    std::vector<EncoderBlock> blocks;
    Tensor alpha, mean, deviation;

    Impl(h3::SafetensorsLoader& checkpoint, const nlohmann::json& config, bool aligned_math)
        : initial(checkpoint, "encoder.encoder.block.0", channels, 128, 7, aligned_math, 1, 3),
          final(checkpoint, "encoder.encoder.block.6", 2048, 2048, 3, aligned_math, 1, 1),
          projection(checkpoint, "encoder.proj_out", 2048, 2 * latent_channels, 1, aligned_math),
          alpha(load(checkpoint, "encoder.encoder.block.5.alpha", {1, 2048, 1})),
          mean(statistics(config, "latents_mean", false)), deviation(statistics(config, "latents_var", true)) {
        for (size_t index = 0; index < strides.size(); ++index)
            blocks.emplace_back(checkpoint, "encoder.encoder.block." + std::to_string(index + 1) + ".block",
                                128 << index, strides[index], aligned_math);
    }
};

AvatarDacEncoder::AvatarDacEncoder(const std::filesystem::path& checkpoint_path, bool aligned_math) {
#ifdef LOCRAFT_VIDU_USE_ATEN
    c10::InferenceMode inference;
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getDefaultCUDAStream());
#else
    if (aligned_math) throw std::invalid_argument("Aligned Vidu DAC requires the LibTorch build");
#endif
    auto config_path = checkpoint_path;
    std::ifstream file(config_path.replace_extension(".json"));
    const auto config = nlohmann::json::parse(file);
    const auto& encoder = config.at("encoder");
    if (config.at("model_type") != "dac_vae" || config.at("sample_rate") != rate || config.at("io_channels") != channels ||
        config.at("latent_dim") != latent_channels || config.at("downsampling_ratio") != stride || !config.at("norm_latents").get<bool>() ||
        encoder.at("d_model") != 128 || encoder.at("in_channels") != channels || encoder.at("latent_dim") != 2 * latent_channels ||
        encoder.at("strides").get<std::array<int, strides.size()>>() != strides)
        throw std::runtime_error("Unsupported Avatar Mini DAC configuration");
    h3::SafetensorsLoader checkpoint;
    if (!checkpoint.load(checkpoint_path.string())) throw std::runtime_error("Cannot load Avatar Mini DAC checkpoint");
    checkpoint.enable_mmap_cuda();
    impl_ = std::make_unique<Impl>(checkpoint, config, aligned_math);
}

AvatarDacEncoder::~AvatarDacEncoder() = default;

int64_t AvatarDacEncoder::output_tokens(int64_t samples) {
    for (const int factor : strides) samples = (samples + factor % 2) / factor;
    return samples;
}

Tensor AvatarDacEncoder::encode(const Tensor& waveform) const {
    if (waveform.backend() != Backend::CUDA || waveform.dtype() != DataType::FP32 || !waveform.is_contiguous() ||
        waveform.ndim() != 3 || waveform.size(0) < 1 || waveform.size(1) != channels || waveform.size(2) < stride ||
        waveform.size(2) > INT32_MAX / 128)
        throw std::invalid_argument("Invalid FP32 stereo DAC input");
#ifdef LOCRAFT_VIDU_USE_ATEN
    c10::InferenceMode inference;
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getDefaultCUDAStream());
#endif
    auto hidden = impl_->initial.forward(waveform);
    for (const auto& block : impl_->blocks) hidden = block.forward(std::move(hidden));
    hidden = impl_->final.forward(snake(hidden, impl_->alpha, impl_->final.aligned_math));
#ifdef LOCRAFT_VIDU_USE_ATEN
    if (impl_->final.aligned_math) {
        auto projection = impl_->projection.forward(hidden);
        auto latent = aten_view(projection).slice(1, 0, latent_channels);
        auto mean = aten_view(impl_->mean).view({1, -1, 1});
        auto deviation = aten_view(impl_->deviation).view({1, -1, 1});
        return aten_result((latent - mean) / deviation);
    }
#endif
    return dac::normalize_latents(impl_->projection.forward(hidden), impl_->mean, impl_->deviation);
}
}
