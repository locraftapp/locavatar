#pragma once

#include "cuda_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace joi {

struct Fp8Linear {
    __nv_fp8_e4m3* weight = nullptr;  // [N, K]
    float* scale = nullptr;           // [1] FP32
    __nv_bfloat16* bias = nullptr;    // [N] optional
    int N = 0;
    int K = 0;
};

struct Bf16Linear {
    __nv_bfloat16* weight = nullptr;  // [N, K]
    __nv_bfloat16* bias = nullptr;    // [N] optional
    int N = 0;
    int K = 0;
};

struct CausalConv3dState {
    __nv_bfloat16* history = nullptr; // [C, hist_len, H, W]
    int hist_len = 0;
    int seen_frames = 0;
    size_t cap_elems = 0;
};

struct FixedKVCacheLayer {
    int recent = 0;
    bool use_anchor = false;
    int capacity = 0;
    int anchor_initial = 5;
    int anchor_stride = 6;
    int anchor_count = 2;

    __nv_bfloat16* key = nullptr;   // [capacity * span, H_heads, 128]
    __nv_bfloat16* value = nullptr; // [capacity * span, H_heads, 128]
    size_t cap_elems = 0;

    std::map<int, int> frame_to_slot;
    int next_latent_frame = 0;
};

struct ReCaVSRBlockWeights {
    float* modulation = nullptr;         // [6, 3072] FP32
    __nv_bfloat16* cross_k = nullptr;    // [512, 24, 128] BF16
    __nv_bfloat16* cross_v = nullptr;    // [512, 24, 128] BF16

    Fp8Linear attn1_qkv;                 // [9216, 3072]
    __nv_bfloat16* attn1_norm_q = nullptr; // [3072]
    __nv_bfloat16* attn1_norm_k = nullptr; // [3072]
    Fp8Linear attn1_out;                 // [3072, 3072]

    __nv_bfloat16* norm2_w = nullptr;    // [3072]
    __nv_bfloat16* norm2_b = nullptr;    // [3072]
    Fp8Linear attn2_q;                   // [3072, 3072]
    __nv_bfloat16* attn2_norm_q = nullptr; // [3072]
    Fp8Linear attn2_out;                 // [3072, 3072]

    Fp8Linear ffn_up;                    // [14336, 3072]
    Fp8Linear ffn_down;                  // [3072, 14336]
};

class ReCaVSRDiT {
public:
    ReCaVSRDiT() = default;
    ~ReCaVSRDiT();
    ReCaVSRDiT(const ReCaVSRDiT&) = delete;
    ReCaVSRDiT& operator=(const ReCaVSRDiT&) = delete;

    void load_fp8_safetensors(const std::string& path);
    void prepare(int H_pad, int W_pad, uint64_t seed, cudaStream_t stream);
    void reset(uint64_t seed);

    // Run 1 streaming block (prefix: T_rgb=21 -> F=6; body: T_rgb=8 -> F=2).
    // `lq_cthw` is [3, T_rgb, H_pad, W_pad] BF16 in [-1, 1].
    // Writes denormalized latents [F, H_lat * W_lat, 48] BF16 into `out_dec_latents`.
    void step(
        wearact::BlasContext& blas,
        const __nv_bfloat16* lq_cthw,
        int T_rgb,
        __nv_bfloat16* out_dec_latents,
        cudaStream_t stream);

    int H_pad() const { return H_pad_; }
    int W_pad() const { return W_pad_; }
    int H_lat() const { return H_pad_ / 16; }
    int W_lat() const { return W_pad_ / 16; }
    int num_layers() const { return static_cast<int>(blocks_.size()); }

private:
    void free_weights();
    void free_workspace();
    void build_rope_tables(cudaStream_t stream);
    void run_lq_proj(wearact::BlasContext& blas, const __nv_bfloat16* lq_cthw, int T_rgb, __nv_bfloat16* out_tokens, cudaStream_t stream);
    void run_causal_conv3d(
        wearact::BlasContext& blas,
        const __nv_bfloat16* in_cthw, int C_in, int T_in, int H_in, int W_in,
        const __nv_bfloat16* weight, const __nv_bfloat16* bias, const float* norm_w,
        int C_out, int stride_t, int stride_s,
        CausalConv3dState& st,
        __nv_bfloat16* out_cthw, int& T_out,
        cudaStream_t stream);

    std::vector<void*> owned_weights_;
    std::vector<void*> owned_ws_;

    // Weights
    Bf16Linear patch_emb_;       // [3072, 192]
    Bf16Linear sr_proj_;         // [3072, 3072]

    __nv_bfloat16* lq_conv1_w_ = nullptr; // [2048, 768*36]
    __nv_bfloat16* lq_conv1_b_ = nullptr; // [2048]
    float* lq_norm1_w_ = nullptr;         // [2048]
    __nv_bfloat16* lq_conv2_w_ = nullptr; // [3072, 2048*36]
    __nv_bfloat16* lq_conv2_b_ = nullptr; // [3072]
    float* lq_norm2_w_ = nullptr;         // [3072]
    Bf16Linear lq_out_proj_;              // [3072, 3072]

    std::vector<ReCaVSRBlockWeights> blocks_;
    float* final_shift_ = nullptr;        // [3072]
    float* final_scale_ = nullptr;        // [3072]
    Bf16Linear proj_out_;                 // [192, 3072]

    float* vae_mean_ = nullptr;           // [48]
    float* vae_std_ = nullptr;            // [48]

    std::vector<std::string> layer_actions_;
    int anchor_cap_ = 2;
    int anchor_init_ = 5;
    int anchor_stride_ = 6;

    // Geometry & RoPE
    int H_pad_ = 0;
    int W_pad_ = 0;
    int H_tok_ = 0;
    int W_tok_ = 0;
    int win_h_ = 22;
    int win_w_ = 40;
    int t_pairs_ = 22;  // tdim = 44 -> 22 pairs

    float* spatial_cos_ = nullptr;  // [H_tok * W_tok, 64]
    float* spatial_sin_ = nullptr;  // [H_tok * W_tok, 64]
    float* temp_cos_ = nullptr;     // [22, 22]
    float* temp_sin_ = nullptr;     // [22, 22]

    // Streaming state
    uint64_t seed_ = 1;
    uint64_t noise_offset_ = 0;
    int latent_offset_ = 0;
    bool has_prev_latents_ = false;
    __nv_bfloat16* prev_latents_ = nullptr;  // [48, 2, H_lat, W_lat]
    CausalConv3dState lq_st1_;
    CausalConv3dState lq_st2_;
    std::vector<FixedKVCacheLayer> kv_caches_;

    // Scratch workspaces (allocated for max prefix F=6)
    float* ws_noise_f32_ = nullptr;
    __nv_bfloat16* ws_noise_bf16_ = nullptr;
    float* ws_result_f32_ = nullptr;
    __nv_bfloat16* ws_result_bf16_ = nullptr;
    __nv_bfloat16* ws_patches_ = nullptr;
    __nv_bfloat16* ws_hidden_ = nullptr;
    __nv_bfloat16* ws_cond_ = nullptr;
    __nv_bfloat16* ws_tmp_bf16_ = nullptr;
    __nv_bfloat16* ws_qkv_ = nullptr;
    __nv_bfloat16* ws_q_ = nullptr;
    __nv_bfloat16* ws_k_ = nullptr;
    __nv_bfloat16* ws_v_ = nullptr;
    __nv_bfloat16* ws_attn_out_ = nullptr;
    __nv_bfloat16* ws_ffn_ = nullptr;
    __nv_fp8_e4m3* ws_fp8_ = nullptr;
    uint32_t* ws_amax_ = nullptr;
    float* ws_scale_ = nullptr;
    float* ws_lse_ = nullptr;
    int32_t* ws_slots_ = nullptr;
    int32_t* ws_ppos_ = nullptr;
    int32_t* ws_qpos_ = nullptr;

    // LQ proj scratch
    __nv_bfloat16* ws_lq_unshuf_ = nullptr;
    __nv_bfloat16* ws_lq_comb_ = nullptr;
    __nv_bfloat16* ws_lq_col_ = nullptr;
    __nv_bfloat16* ws_lq_gemm_ = nullptr;
    __nv_bfloat16* ws_lq_c1_out_ = nullptr;
    __nv_bfloat16* ws_lq_c2_out_ = nullptr;
    __nv_bfloat16* ws_lq_mc_ = nullptr;
};

}  // namespace joi
