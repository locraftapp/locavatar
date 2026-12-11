#pragma once

#include "models/model_loader.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vidu {

using h3::Tensor;

class AvatarMiniBundle {
public:
    explicit AvatarMiniBundle(const std::filesystem::path& root);
    const std::filesystem::path& component(const std::string& name) const;
    static const std::vector<std::string>& component_names();

private:
    std::unordered_map<std::string, std::filesystem::path> components_;
};

class PackedProjection {
public:
    PackedProjection(h3::SafetensorsLoader& checkpoint, const std::string& prefix);
    Tensor forward(const Tensor& input) const;
    Tensor forward_rms(const Tensor& input, const Tensor& scale, int prefix = 0, int start = 0) const;
    Tensor forward_swiglu(const Tensor& input) const;
    int64_t input_width() const { return weight_.size(1) * (int4_ ? 2 : 1); }
    int64_t output_width() const { return weight_.size(0); }
    bool is_int4() const { return int4_; }

private:
    Tensor weight_, scale_, bias_;
    bool int4_ = false;
    bool packed_k64_ = false;
};

class LatentUpscaler {
public:
    LatentUpscaler(h3::SafetensorsLoader& checkpoint, int channels, int hidden, int blocks);
    Tensor forward(const Tensor& input) const;

private:
    using Layer = std::pair<Tensor, Tensor>;
    struct Block { Layer conv1, norm1, conv2, norm2; };
    Tensor residual_block(const Tensor& input, const Block& block) const;

    int channels_;
    Layer initial_conv_, initial_norm_, spatial_conv_, final_conv_;
    std::vector<Block> before_, after_;
};

class AvatarRefiner {
public:
    explicit AvatarRefiner(const std::filesystem::path& checkpoint_path);
    ~AvatarRefiner();
    Tensor velocity(const Tensor& state, const Tensor& audio) const;
    Tensor upscale(const Tensor& input) const;
    Tensor infer(const Tensor& video, const Tensor& audio, const Tensor& reference,
                 int64_t start, int64_t seed);
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class AvatarBackbone {
public:
    explicit AvatarBackbone(const std::filesystem::path& checkpoint_path);
    ~AvatarBackbone();
    Tensor infer(const Tensor& video, const Tensor& caption, const Tensor& audio,
                 const std::vector<Tensor>& references, int height, int width, bool prefill);
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace backbone {
struct KV { Tensor key, value; };
struct QKV { Tensor query; KV kv; };
struct Grid { int frames, height, width; };
struct Rope { Tensor phases, identity_ids; bool video = false; };
Tensor scaled_rms(const Tensor& input, const Tensor& scale, const Tensor& residual = {});
QKV unpack_qkv(const Tensor& input, const Tensor& qnorm, const Tensor& knorm);
Tensor unpack_rotate_qkv_into(const Tensor& packed, const Tensor& qnorm, const Tensor& knorm,
                              const Rope& rope, const Tensor& identity,
                              Tensor& dst_key, Tensor& dst_value, int offset, KV* saved_unrotated = nullptr);
Rope video_rope(const std::vector<Grid>& grids, int start, bool pinned = false);
Rope audio_rope(int tokens, int start, float inverse_interpolation);
Tensor rotate(const Tensor& input, const Rope& rope, const Tensor& identity = {});
Tensor join_heads(const std::vector<const Tensor*>& parts);
void copy_heads_2d_bf16(void* dst, int dst_stride_tokens, int dst_offset_tokens,
                        const void* src, int src_tokens, int heads);
void euler(Tensor& state, const Tensor& velocity, float delta);
} // namespace backbone

namespace kernels {
Tensor bf16_linear(const Tensor& input, const Tensor& weight, const Tensor& bias = {});
Tensor silu(const Tensor& input);
Tensor modulation(const Tensor& input, bool gated);
Tensor rms(const Tensor& input, const Tensor& scale, int prefix = 0, const Tensor& residual = {}, int start = 0);
Tensor swiglu(const Tensor& input);
Tensor tokens(const Tensor& input);
Tensor latent(const Tensor& input, const std::vector<int64_t>& shape);
std::pair<Tensor, Tensor> refiner_rope(int tokens, int height, int width, float inverse_interpolation);
void refiner_qkv(const Tensor& packed, const Tensor& qnorm, const Tensor& knorm, Tensor& q, Tensor& k, Tensor& v,
                 int offset, const std::pair<Tensor, Tensor>& rope);
Tensor to_bf16(const Tensor& input);
void refiner_noise(Tensor& state, int frame, uint64_t seed);
void refiner_euler(Tensor& state, const Tensor& velocity);
} // namespace kernels

// Quantized projections
void unpack_int4(const void* packed, const void* scale, void* output, int64_t count);
Tensor w4a16(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias);
Tensor w8a16(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias);
Tensor w8a16_swiglu(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias);
Tensor w4a8_packed(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias);
Tensor w4a8_packed_swiglu(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias);
Tensor w8a8_packed(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias);
Tensor w8a8_packed_rms(const Tensor& input, const Tensor& rms_scale, int prefix, int start,
                       const Tensor& weight, const Tensor& scale, const Tensor& bias);
Tensor w8a8_packed_swiglu(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias);

// LatentUpscaler helpers (FP32 legacy + fast BF16 NDHWC)
Tensor frames_to_batch(const Tensor& input);
Tensor spatial_shuffle_2x(const Tensor& input, int64_t batch, int64_t frames);
Tensor add_bilinear_2x(const Tensor& input, const Tensor& skip);
Tensor ncthw_fp32_to_ndhwc_bf16(const Tensor& input);
Tensor volume_groupnorm_silu_bf16_ndhwc(const Tensor& input, const Tensor& weight, const Tensor& bias,
                                        const Tensor& residual = {});
Tensor spatial_shuffle_2x_bf16_ndhwc(const Tensor& input);
Tensor add_bilinear_2x_bf16_ndhwc_to_fp32_ncthw(const Tensor& input_ndhwc_bf16, const Tensor& skip_ncthw_fp32);

// Video VAE channels-last BF16 kernels
void vae_rms_norm_bf16_cl(const void* input, const void* gamma, void* output,
                          int64_t pixels, int channels, bool apply_silu);
void vae_temporal_unpack_bf16_cl(const void* input, void* output, int frames, int height, int width, int depth);
void vae_add_upsample_shortcut_bf16_cl(const void* input, void* dst, int in_channels, int out_channels,
                                       int in_frames, int out_frames, int skip_frames, int temporal,
                                       int in_h, int in_w);
void vae_decode_finalize_bf16_cl_to_fp32_nchw(const void* input, float* output, int frames, int in_h, int in_w);

// NanoVSR FP16 NHWC kernels
void pixel_shuffle_2x_prelu_nhwc_fp16(const void* input, const void* slope, void* output,
                                      int batch, int out_channels, int in_h, int in_w, int slope_count);
void prelu_inplace_nhwc_fp16(void* data, const void* slope, int64_t pixels, int channels, int slope_count);
void concat_nhwc_fp16(const void* a, const void* b, void* out, int64_t pixels, int channels);
void nanovsr_finalize_2x_fp16_to_fp32_nchw(const void* conv_nhwc, const void* in_nchw, float* out_nchw,
                                           int in_h, int in_w,
                                           int y_out_start = 0, int y_out_count = -1, int src_row_offset = 0);

} // namespace vidu
