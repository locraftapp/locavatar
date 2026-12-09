#pragma once

#include "core/tensor.h"

#include <filesystem>
#include <memory>

namespace vidu {

class AvatarDacEncoder {
public:
    static constexpr int channels = 2, latent_channels = 64, rate = 48000, stride = 960;
    static int64_t output_tokens(int64_t samples);

    explicit AvatarDacEncoder(const std::filesystem::path& checkpoint_path, bool aligned_math = false);
    ~AvatarDacEncoder();
    h3::Tensor encode(const h3::Tensor& waveform) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace dac {
h3::Tensor normalize_weight(const h3::Tensor& direction, const h3::Tensor& magnitude);
h3::Tensor normalize_latents(const h3::Tensor& input, const h3::Tensor& mean, const h3::Tensor& deviation);
}

}
