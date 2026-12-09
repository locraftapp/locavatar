#pragma once

#include "models/model_loader.h"

#include <filesystem>
#include <functional>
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
    Tensor forward(const Tensor& input, bool aligned_math = false) const;
    Tensor forward_swiglu(const Tensor& input) const;
    void cache_bf16();
    int64_t input_width() const;
    int64_t output_width() const { return bf16_weight_.data() ? bf16_weight_.size(0) : weight_.size(0); }
    bool is_int4() const { return bf16_weight_.data() || weight_.dtype() == h3::DataType::UINT8; }

private:
    Tensor weight_, scale_, bias_, bf16_weight_;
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
    using BusyQuery = std::function<bool()>;
    using PrefetchCallback = std::function<bool(const BusyQuery& is_tail_busy, int next_frames,
                                                int height, int width, void* dst_fp32_device)>;

    explicit AvatarRefiner(const std::filesystem::path& checkpoint_path);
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
                            bool aligned_math = false, bool cache_bf16 = false);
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
struct Rope { Tensor phases, identity_ids; bool video; };
Tensor scaled_rms(const Tensor& input, const Tensor& scale, const Tensor& residual = {});
QKV unpack_qkv(const Tensor& input, const Tensor& qnorm, const Tensor& knorm);
Rope video_rope(const std::vector<Grid>& grids, int start, bool pinned = false);
Rope audio_rope(int tokens, int start, float inverse_interpolation);
Tensor rotate(const Tensor& input, const Rope& rope, const Tensor& identity = {});
Tensor join_heads(const std::vector<const Tensor*>& parts);
void euler(Tensor& state, const Tensor& velocity, float delta);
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
void refiner_euler(Tensor& state, const Tensor& velocity);
}

Tensor w4a16(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias);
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

} // namespace vidu
