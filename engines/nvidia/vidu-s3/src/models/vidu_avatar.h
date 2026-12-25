#pragma once

#include "models/model_loader.h"

#include <filesystem>
#include <functional>
#include <string>
#include <tuple>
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

class EditingMiniBundle {
public:
    explicit EditingMiniBundle(const std::filesystem::path& root);
    const std::filesystem::path& component(const std::string& name) const;
    static const std::vector<std::string>& component_names();

private:
    std::unordered_map<std::string, std::filesystem::path> components_;
};

enum class ProjectionCache { packed, bf16, mxfp8, nvfp4 };

class PackedProjection {
public:
    PackedProjection(h3::SafetensorsLoader& checkpoint, const std::string& prefix,
                     ProjectionCache cache = ProjectionCache::packed);
    static PackedProjection from_cache(h3::SafetensorsLoader& cache, const std::string& prefix, bool is_int4);
    void export_cached(const std::string& prefix, std::vector<std::pair<std::string, Tensor>>& out) const;
    Tensor forward(const Tensor& input, bool aligned_math = false) const;
    Tensor forward_rms(const Tensor& input, const Tensor& scale, int prefix = 0) const;
    std::pair<Tensor, Tensor> forward_rms_residual(const Tensor& proj_out, const Tensor& residual,
                                                   const Tensor& scale1, const Tensor& scale2, int prefix = 0) const;
    Tensor forward_swiglu(const Tensor& input) const;
    void cache_bf16();
    int64_t input_width() const;
    int64_t output_width() const { return bf16_weight_.data() ? bf16_weight_.size(0) : weight_.size(0); }
    bool is_int4() const { return int4_; }
    bool is_mxfp8() const { return weight_.dtype() == h3::DataType::FP8_E4M3; }
    bool is_nvfp4() const { return nvfp4_global_scale_.data() != nullptr; }

private:
    PackedProjection() = default;
    Tensor weight_, scale_, bias_, bf16_weight_, nvfp4_global_scale_;
    bool int4_ = false;
};

class LatentUpscaler {
public:
    LatentUpscaler(h3::SafetensorsLoader& checkpoint, int channels, int hidden, int blocks);
    void export_cached(std::vector<std::pair<std::string, Tensor>>& out) const;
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
    using BusyQuery = std::function<bool()>;
    using PrefetchCallback = std::function<bool(const BusyQuery& is_tail_busy, int next_frames,
                                                int height, int width, void* dst_fp32_device)>;

    explicit AvatarRefiner(const std::filesystem::path& checkpoint_path, ProjectionCache cache = ProjectionCache::packed);
    ~AvatarRefiner();
    Tensor velocity(const Tensor& state, const Tensor& audio,
                    const std::function<void(const BusyQuery&)>& on_tail_launched = {}) const;
    Tensor upscale(const Tensor& input) const;
    Tensor infer(const Tensor& video, const Tensor& audio, const Tensor& reference, int64_t start, int64_t seed,
                 const PrefetchCallback& prefetch_next = {});
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class AvatarBackbone {
public:
    explicit AvatarBackbone(const std::filesystem::path& checkpoint_path, bool split_kv = false,
                            bool aligned_math = false, ProjectionCache cache = ProjectionCache::packed);
    ~AvatarBackbone();
    Tensor infer(const Tensor& video, const Tensor& caption, const Tensor& audio,
                 const std::vector<Tensor>& references, int height, int width, bool prefill);
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class EditingBackbone {
public:
    explicit EditingBackbone(const std::filesystem::path& checkpoint_path, bool split_kv = false,
                             bool aligned_math = false, ProjectionCache cache = ProjectionCache::packed);
    ~EditingBackbone();
    void prefill(const std::vector<Tensor>& references, const Tensor& caption);
    Tensor infer_chunk(const Tensor& noise_video, const Tensor& source_latent, int height, int width);
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class EditingRefiner {
public:
    explicit EditingRefiner(const std::filesystem::path& checkpoint_path, ProjectionCache cache = ProjectionCache::packed);
    ~EditingRefiner();
    Tensor infer(const Tensor& video, const Tensor& reference, int64_t start, int64_t seed);
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace backbone {
struct KV { Tensor key, value; };
struct QKV { Tensor query; KV kv; };
struct Grid { int frames, height, width; };
struct Rope { Tensor phases, identity_ids; bool video; };
Tensor scaled_rms(const Tensor& input, const Tensor& scale, const Tensor& residual = {});
QKV unpack_qkv(const Tensor& input, const Tensor& qnorm, const Tensor& knorm);
Tensor unpack_rotate_qkv_into(const Tensor& packed, const Tensor& qnorm, const Tensor& knorm,
                              const Rope& rope, const Tensor& identity,
                              Tensor& dst_key, Tensor& dst_value, int offset, KV* saved_unrotated = nullptr);
Rope video_rope(const std::vector<Grid>& grids, int start, bool pinned = false);
Rope audio_rope(int tokens, int start, float inverse_interpolation);
Rope segment_rope(int segment_id);
Tensor rotate(const Tensor& input, const Rope& rope, const Tensor& identity = {});
Tensor rotate_low_precision(const Tensor& input, const Rope& segment);
Tensor join_heads(const std::vector<const Tensor*>& parts);
void euler(Tensor& state, const Tensor& velocity, float delta);
void euler_fp32(Tensor& state, const Tensor& velocity_bf16, float delta);
}

namespace kernels {
Tensor bf16_linear(const Tensor& input, const Tensor& weight, const Tensor& bias);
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
void refiner_euler(Tensor& state, const Tensor& velocity, int prefix_frames = 1);
}

Tensor w4a16(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias);
Tensor unpack_w8(const Tensor& weight, const Tensor& scale);
std::pair<Tensor, Tensor> pack_mxfp8(const Tensor& weight, const Tensor& scale);
Tensor mxfp8_linear(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias,
                    bool swiglu = false);
Tensor mxfp8_rms_linear(const Tensor& input, const Tensor& rms_scale, int prefix,
                        const Tensor& weight, const Tensor& scale, const Tensor& bias);
std::pair<Tensor, Tensor> mxfp8_rms_residual_linear(const Tensor& proj_out, const Tensor& residual,
                                                    const Tensor& scale1, const Tensor& scale2, int prefix,
                                                    const Tensor& weight, const Tensor& scale, const Tensor& bias);
bool mxfp8_supported();
bool nvfp4_supported();
std::tuple<Tensor, Tensor, Tensor> pack_nvfp4(const Tensor& weight, const Tensor& scale);
Tensor nvfp4_linear(const Tensor& input, const Tensor& weight, const Tensor& scale,
                    const Tensor& global_scale, const Tensor& bias, bool swiglu = false);
Tensor nvfp4_unpack_bf16(const Tensor& weight, const Tensor& scale, const Tensor& global_scale);
std::filesystem::path weight_cache_path(const std::filesystem::path& checkpoint_path, const std::string& tag);
void save_weight_cache(const std::filesystem::path& path, const std::vector<std::pair<std::string, Tensor>>& tensors);
void pack_int4_to_mxfp8_raw(const void* packed, const void* scale, void* out_fp8, void* out_scales,
                            int rows, int width, int source_group, void* stream = nullptr);
void mxfp8_linear_raw(const void* input_bf16, int raw_rows, int width,
                      const void* weight_fp8, const void* weight_scales, int columns,
                      void* output_bf16, void* stream = nullptr);
std::pair<Tensor, Tensor> pack_w8(const Tensor& weight, const Tensor& scale);
Tensor w8a8(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias);
Tensor w8a8_swiglu(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias);
Tensor frames_to_batch(const Tensor& input);
Tensor spatial_shuffle_2x(const Tensor& input, int64_t batch, int64_t frames);
Tensor add_bilinear_2x(const Tensor& input, const Tensor& skip);
void vae_rms_norm_f16_cl(const void* input, const void* gamma, void* output,
                         int64_t pixels, int channels, bool apply_silu, void* stream = nullptr);
void vae_temporal_unpack_f16_cl(const void* input, void* output, int frames, int height, int width,
                                int depth, void* stream = nullptr);
void vae_add_upsample_shortcut_f16_cl(const void* input, void* dst, int in_channels, int out_channels,
                                      int out_frames, int skip_frames, int temporal,
                                      int in_h, int in_w, void* stream = nullptr);
void vae_decode_finalize_f16_cl_to_fp32_nchw(const void* input, float* output, int frames, int in_h, int in_w,
                                             void* stream = nullptr);
void vae_rms_norm_bf16(const void* input, const void* gamma, void* output,
                       int outer, int channels, int spatial, bool apply_silu, void* stream = nullptr);
void vae_rms_norm_bf16_cl(const void* input, const void* gamma, void* output,
                          int64_t pixels, int channels, bool apply_silu, void* stream = nullptr);
void vae_temporal_unpack_bf16_cl(const void* input, void* output, int frames, int height, int width,
                                 int depth, void* stream = nullptr);
void vae_add_upsample_shortcut_bf16_cl(const void* input, void* dst, int in_channels, int out_channels,
                                       int in_frames, int out_frames, int skip_frames, int temporal,
                                       int in_h, int in_w, void* stream = nullptr);
void vae_decode_finalize_bf16_cl_to_fp32_nchw(const void* input, float* output, int frames, int in_h, int in_w,
                                              void* stream = nullptr);
void pixel_shuffle_2x_prelu_nhwc_fp16(const void* input, const void* slope, void* output,
                                      int batch, int out_channels, int in_h, int in_w, int slope_count, void* stream = nullptr);
void prelu_inplace_nhwc_fp16(void* data, const void* slope, int64_t pixels, int channels, int slope_count, void* stream = nullptr);
void concat_nhwc_fp16(const void* a, const void* b, void* out, int64_t pixels, int channels, void* stream = nullptr);
void nanovsr_finalize_2x_fp16_to_fp32_nchw(const void* conv_nhwc, const void* in_nchw, float* out_nchw,
                                           int in_h, int in_w, void* stream = nullptr,
                                           int y_out_start = 0, int y_out_count = -1, int src_row_offset = 0);

} // namespace vidu
