#include "models/vidu_dac.h"
#include "hip/hip_ops.h"
#include "models/model_loader.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace vidu {
namespace {
using h3::Backend;
using h3::DataType;
using h3::Tensor;

constexpr std::array<int, 4> strides{4, 5, 6, 8};
constexpr std::array<int, 3> dilations{1, 3, 9};

Tensor load_fp32(h3::SafetensorsLoader& checkpoint, const std::string& name, const std::vector<int64_t>& shape) {
    if (!checkpoint.has_tensor(name) || checkpoint.tensor_dtype(name) != DataType::FP32 || checkpoint.tensor_shape(name) != shape)
        throw std::runtime_error("Invalid Avatar Mini DAC weight: " + name);
    return checkpoint.get_tensor_hip(name);
}

struct Convolution {
    Tensor weight, bias;
    int stride, padding, dilation;

    Convolution(h3::SafetensorsLoader& checkpoint, const std::string& name, int input, int output, int kernel,
                int stride = 1, int padding = 0, int dilation = 1)
        : bias(load_fp32(checkpoint, name + ".bias", {output})),
          stride(stride), padding(padding), dilation(dilation) {
        const std::vector<int64_t> shape{output, input, kernel};
        if (checkpoint.has_tensor(name + ".weight")) {
            weight = load_fp32(checkpoint, name + ".weight", shape);
        } else {
            const bool legacy = checkpoint.has_tensor(name + ".weight_g");
            const auto magnitude = load_fp32(checkpoint, name + (legacy ? ".weight_g" : ".parametrizations.weight.original0"), {output, 1, 1});
            const auto direction = load_fp32(checkpoint, name + (legacy ? ".weight_v" : ".parametrizations.weight.original1"), shape);
            weight = dac::normalize_weight(direction, magnitude);
        }
    }

    Tensor forward(const Tensor& input) const {
        return h3::hip::conv1d_fp32(input, weight, bias, stride, padding, dilation);
    }
};

struct Residual {
    Tensor alpha_first, alpha_second;
    Convolution first, second;

    Residual(h3::SafetensorsLoader& checkpoint, const std::string& name, int channels, int dilation)
        : alpha_first(load_fp32(checkpoint, name + ".0.alpha", {1, channels, 1})),
          alpha_second(load_fp32(checkpoint, name + ".2.alpha", {1, channels, 1})),
          first(checkpoint, name + ".1", channels, channels, 7, 1, 3 * dilation, dilation),
          second(checkpoint, name + ".3", channels, channels, 1) {}

    Tensor forward(const Tensor& input) const {
        auto hidden = first.forward(h3::hip::snake1d_fp32(input, alpha_first));
        return h3::hip::add_fp32(input, second.forward(h3::hip::snake1d_fp32(hidden, alpha_second)));
    }
};

struct EncoderBlock {
    std::vector<Residual> residuals;
    Tensor alpha;
    Convolution down;

    EncoderBlock(h3::SafetensorsLoader& checkpoint, const std::string& name, int channels, int stride)
        : alpha(load_fp32(checkpoint, name + ".3.alpha", {1, channels, 1})),
          down(checkpoint, name + ".4", channels, 2 * channels, 2 * stride, stride, (stride + 1) / 2) {
        for (size_t index = 0; index < dilations.size(); ++index)
            residuals.emplace_back(checkpoint, name + "." + std::to_string(index) + ".block", channels, dilations[index]);
    }

    Tensor forward(Tensor input) const {
        for (const auto& residual : residuals) input = residual.forward(input);
        return down.forward(h3::hip::snake1d_fp32(input, alpha));
    }
};

Tensor statistics(const nlohmann::json& config, const char* key, bool variance) {
    const auto values = config.at(key).get<std::vector<float>>();
    if (values.size() != AvatarDacEncoder::latent_channels)
        throw std::runtime_error("Invalid DAC latent statistics");
    Tensor host({AvatarDacEncoder::latent_channels}, DataType::FP32, Backend::CPU);
    auto* output = static_cast<float*>(host.data());
    for (size_t index = 0; index < values.size(); ++index) {
        if (!std::isfinite(values[index]) || (variance && values[index] <= 0.f))
            throw std::runtime_error("Invalid DAC latent statistics");
        output[index] = variance ? std::sqrt(values[index]) : values[index];
    }
    return host.to_hip();
}
} // namespace

struct AvatarDacEncoder::Impl {
    Convolution initial, final, projection;
    std::vector<EncoderBlock> blocks;
    Tensor alpha, mean, deviation;

    Impl(h3::SafetensorsLoader& checkpoint, const nlohmann::json& config)
        : initial(checkpoint, "encoder.encoder.block.0", channels, 128, 7, 1, 3),
          final(checkpoint, "encoder.encoder.block.6", 2048, 2048, 3, 1, 1),
          projection(checkpoint, "encoder.proj_out", 2048, 2 * latent_channels, 1),
          alpha(load_fp32(checkpoint, "encoder.encoder.block.5.alpha", {1, 2048, 1})),
          mean(statistics(config, "latents_mean", false)),
          deviation(statistics(config, "latents_var", true)) {
        for (size_t index = 0; index < strides.size(); ++index)
            blocks.emplace_back(checkpoint, "encoder.encoder.block." + std::to_string(index + 1) + ".block",
                                128 << index, strides[index]);
    }
};

AvatarDacEncoder::AvatarDacEncoder(const std::filesystem::path& checkpoint_path) {
    auto config_path = checkpoint_path;
    std::ifstream file(config_path.replace_extension(".json"));
    const auto config = nlohmann::json::parse(file);
    const auto& encoder = config.at("encoder");
    if (config.at("model_type") != "dac_vae" || config.at("sample_rate") != rate || config.at("io_channels") != channels ||
        config.at("latent_dim") != latent_channels || config.at("downsampling_ratio") != stride ||
        !config.at("norm_latents").get<bool>() ||
        encoder.at("d_model") != 128 || encoder.at("in_channels") != channels ||
        encoder.at("latent_dim") != 2 * latent_channels ||
        encoder.at("strides").get<std::array<int, strides.size()>>() != strides)
        throw std::runtime_error("Unsupported Avatar Mini DAC configuration");
    h3::SafetensorsLoader checkpoint;
    if (!checkpoint.load(checkpoint_path)) throw std::runtime_error("Cannot load Avatar Mini DAC checkpoint");
    impl_ = std::make_unique<Impl>(checkpoint, config);
}

AvatarDacEncoder::~AvatarDacEncoder() = default;

int64_t AvatarDacEncoder::output_tokens(int64_t samples) {
    for (const int factor : strides) samples = (samples + factor % 2) / factor;
    return samples;
}

Tensor AvatarDacEncoder::encode(const Tensor& waveform) const {
    if (waveform.backend() != Backend::HIP || waveform.dtype() != DataType::FP32 ||
        waveform.ndim() != 3 || waveform.size(0) < 1 || waveform.size(1) != channels ||
        waveform.size(2) < stride || waveform.size(2) > INT32_MAX / 128)
        throw std::invalid_argument("Invalid FP32 stereo DAC input");
    auto hidden = impl_->initial.forward(waveform);
    for (const auto& block : impl_->blocks) hidden = block.forward(std::move(hidden));
    hidden = impl_->final.forward(h3::hip::snake1d_fp32(hidden, impl_->alpha));
    return dac::normalize_latents(impl_->projection.forward(hidden), impl_->mean, impl_->deviation);
}

} // namespace vidu
