#ifndef H3_VIDEO_GEN_VAE_H
#define H3_VIDEO_GEN_VAE_H

#include "core/tensor.h"
#include <string>
#include "core/ops.h"
#include <memory>
#include <vector>

namespace h3 {

// Video VAE Decoder
class VideoVAEDecoder {
public:
    VideoVAEDecoder(
        int64_t latent_channels,
        int64_t out_channels,
        const std::vector<int64_t>& channel_mult
    );

    // Decode video latents to frames
    // Input: [batch, latent_channels, T, H, W]
    // Output: [batch, out_channels, T*temporal_scale, H*spatial_scale, W*spatial_scale]
    Tensor forward(const Tensor& latents);

    // Load VAE weights
    bool load_from_file(const std::string& path);

private:
    int64_t latent_channels_;
    int64_t out_channels_;
    std::vector<int64_t> channel_mult_;

    // Decoder blocks will be added here
};

// Audio VAE Decoder
class AudioVAEDecoder {
public:
    AudioVAEDecoder(
        int64_t latent_channels,
        int64_t out_channels
    );

    // Decode audio latents to waveform
    // Input: [batch, latent_channels, time]
    // Output: [batch, out_channels, time*temporal_scale]
    Tensor forward(const Tensor& latents);

    // Load VAE weights
    bool load_from_file(const std::string& path);

private:
    int64_t latent_channels_;
    int64_t out_channels_;
};

// 3D Convolution Layer
class Conv3D {
public:
    Conv3D(
        int64_t in_channels,
        int64_t out_channels,
        const std::vector<int>& kernel_size,
        const std::vector<int>& stride = {1, 1, 1},
        const std::vector<int>& padding = {0, 0, 0}
    );

    virtual Tensor forward(const Tensor& input);

    void load_weights(const Tensor& weight, const Tensor& bias);

    virtual ~Conv3D() = default;

protected:
    int64_t in_channels_;
    int64_t out_channels_;
    std::vector<int> kernel_size_;
    std::vector<int> stride_;
    std::vector<int> padding_;

    Tensor weight_;
    Tensor bias_;
};

// Causal Conv3D (for temporal causality)
class CausalConv3D : public Conv3D {
public:
    CausalConv3D(
        int64_t in_channels,
        int64_t out_channels,
        const std::vector<int>& kernel_size,
        const std::vector<int>& stride = {1, 1, 1},
        const std::vector<int>& padding = {0, 0, 0}
    );

    Tensor forward(const Tensor& input) override;

private:
    std::vector<int> temporal_padding_;
};

} // namespace h3

#endif // H3_VIDEO_GEN_VAE_H
