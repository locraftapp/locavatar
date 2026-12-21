#pragma once

#include "cuda_ops.h"
#include "safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace wearact {

struct WearActDiTConfig {
    int dim = 3072;
    int ffn_dim = 14336;
    int num_heads = 24;
    int head_dim = 128;
    int num_layers = 30;
    int in_dim = 48;
    int out_dim = 48;
    int freq_dim = 256;
    int text_dim = 4096;
    int text_len = 512;
    int local_attn_size = 4;
    int num_frame_per_block = 2;
    float timestep_shift = 5.0f;
    bool tokencat_y_timestep_zero = true;
    bool pin_first_chunk = true;
};

struct Fp8Weight {
    __nv_fp8_e4m3* weight = nullptr;  // [N, K] row-major
    float* scale = nullptr;           // scalar fp32 on device
    __nv_bfloat16* bias = nullptr;    // [N] optional
    int N = 0;
    int K = 0;
};

struct Bf16Weight {
    __nv_bfloat16* weight = nullptr;  // [N, K] row-major
    __nv_bfloat16* bias = nullptr;    // [N] optional
    int N = 0;
    int K = 0;
};

struct DiTBlockWeights {
    __nv_bfloat16* modulation = nullptr;  // [6, dim]
    __nv_bfloat16* norm3_w = nullptr;     // [dim]
    __nv_bfloat16* norm3_b = nullptr;     // [dim]
    __nv_bfloat16* sa_norm_q = nullptr;   // [dim]
    __nv_bfloat16* sa_norm_k = nullptr;   // [dim]
    __nv_bfloat16* ca_norm_q = nullptr;   // [dim]
    __nv_bfloat16* ca_norm_k = nullptr;   // [dim]
    Fp8Weight sa_qkv;
    Fp8Weight sa_o;
    Fp8Weight ca_q;
    Bf16Weight ca_k;
    Bf16Weight ca_v;
    Fp8Weight ca_o;
    Fp8Weight ffn_0;
    Fp8Weight ffn_2;
};

class WearActDiT {
public:
    explicit WearActDiT(const WearActDiTConfig& cfg = {});
    ~WearActDiT();
    WearActDiT(const WearActDiT&) = delete;
    WearActDiT& operator=(const WearActDiT&) = delete;

    // Load pre-quantized FP8 E4M3 safetensors (wearact-480p-fp8-e4m3.safetensors).
    void load_fp8_safetensors(const std::string& path);

    // Prepare workspace, KV/CrossAttn caches, and 3D RoPE tables for a given latent resolution.
    void prepare(int lat_h, int lat_w, int num_ref_frames, cudaStream_t stream = nullptr);

    // Encode prompt_embeds [text_len=512, text_dim=4096] BF16 (device ptr) once into crossattn_cache.
    void set_prompt_embeds(const __nv_bfloat16* prompt_embeds_dev, cudaStream_t stream = nullptr);

    // Reset KV cache indices for a new clip (reuses fixed device buffers so CUDA graphs stay valid).
    void reset_kv_cache();

    // Commit reference latent [num_ref, 48, lat_h, lat_w] BF16 into KV cache.
    void commit_reference(const __nv_bfloat16* ref_latent_dev, cudaStream_t stream = nullptr);

    // Run one denoise pass: noisy_x [block, 48, lat_h, lat_w], src_y [block, 48, lat_h, lat_w] -> pred_x0_out.
    // step_idx: 0 computes cached-K RoPE; >0 reuses cached-K RoPE.
    void denoise_step(
        const __nv_bfloat16* noisy_x_dev,
        const __nv_bfloat16* src_y_dev,
        int timestep,
        int start_frame,
        int step_idx,
        __nv_bfloat16* pred_x0_out,
        bool use_cuda_graph,
        cudaStream_t stream);

    // Run commit pass on clean_x [block, 48, lat_h, lat_w] to update sliding KV cache.
    void commit_chunk(
        const __nv_bfloat16* clean_x_dev,
        int start_frame,
        bool use_cuda_graph,
        cudaStream_t stream);

    // Scheduler helper: compute exact sigma for integer timestep (FlowMatchScheduler shift=5.0).
    float sigma_for_timestep(int timestep) const;
    // Warped denoising schedule matching WanVideoEditPipeline._schedule (warp_denoising_step=True).
    std::vector<int> schedule(bool first_chunk) const;

    const WearActDiTConfig& config() const { return cfg_; }
    int lat_h() const { return lat_h_; }
    int lat_w() const { return lat_w_; }
    int frame_seqlen() const { return frame_seqlen_; }
    int physical_cache_tokens() const { return physical_cache_tokens_; }

private:
    void free_weights();
    void free_workspace();
    void destroy_graphs();
    void build_scheduler_tables();
    void build_rope_table(int max_f);
    void precompute_time_embeddings(cudaStream_t stream);

    // Internal core forward (100% CUDA-graph-capturable when steady).
    void forward_denoise_core(
        const __nv_bfloat16* noisy_x,
        const __nv_bfloat16* src_y,
        int timestep,
        int step_idx,
        __nv_bfloat16* pred_x0_out,
        cudaStream_t stream);

    void forward_commit_core(
        const __nv_bfloat16* clean_x,
        int num_frames,
        int start_frame,
        bool roll_cache,
        cudaStream_t stream);

    WearActDiTConfig cfg_;
    BlasContext blas_;

    // --- Weights ---
    Bf16Weight patch_embed_;       // [3072, 192] + bias
    Bf16Weight text_emb_0_;        // [3072, 4096] + bias
    Bf16Weight text_emb_2_;        // [3072, 3072] + bias
    Bf16Weight time_emb_0_;        // [3072, 256] + bias
    Bf16Weight time_emb_2_;        // [3072, 3072] + bias
    Bf16Weight time_proj_;         // [18432, 3072] + bias
    Bf16Weight head_linear_;       // [192, 3072] + bias
    __nv_bfloat16* head_mod_ = nullptr;  // [2, 3072]
    std::vector<DiTBlockWeights> blocks_;
    std::vector<void*> owned_weight_ptrs_;

    // --- Scheduler ---
    std::vector<double> sched_sigmas_;
    std::vector<double> sched_timesteps_;

    // --- Cached time embeddings per discrete timestep (0, 250, 500, 750, 1000) ---
    struct TimeCacheEntry {
        __nv_bfloat16* e_proj = nullptr;  // [6, 3072]
        __nv_bfloat16* e_head = nullptr;  // [3072]
    };
    std::unordered_map<int, TimeCacheEntry> time_cache_;

    // --- Per-resolution workspace & caches ---
    int lat_h_ = 0;
    int lat_w_ = 0;
    int h_p_ = 0;
    int w_p_ = 0;
    int frame_seqlen_ = 0;
    int num_ref_ = 0;
    int sink_tokens_ = 0;
    int physical_cache_frames_ = 0;
    int physical_cache_tokens_ = 0;

    int local_end_tokens_ = 0;
    int global_end_tokens_ = 0;

    // 3D RoPE tables: [max_f * frame_seqlen, 64]
    float* rope_cos_ = nullptr;
    float* rope_sin_ = nullptr;
    // Doubled RoPE for denoise [2 * block * frame_seqlen, 64] per cached_frames value (0..physical_cache_frames)
    std::unordered_map<int, std::pair<float*, float*>> rope_denoise_cache_;

    // KV caches per layer: [physical_cache_tokens, 3072]
    std::vector<__nv_bfloat16*> kv_k_;
    std::vector<__nv_bfloat16*> kv_v_;
    std::vector<__nv_bfloat16*> kv_k_roped_;  // persistent cached-K RoPE buffer per layer
    // Cross-attention caches per layer: [text_len=512, 3072]
    std::vector<__nv_bfloat16*> ca_k_cache_;
    std::vector<__nv_bfloat16*> ca_v_cache_;

    // Reusable activation scratch buffers (zero alloc during streaming!)
    __nv_bfloat16* buf_patches_ = nullptr;     // [max_tok, 192]
    __nv_bfloat16* buf_x_ = nullptr;           // [max_tok, 3072]
    __nv_bfloat16* buf_tmp_ = nullptr;         // [max_tok_pad, 3072]
    __nv_bfloat16* buf_qkv_ = nullptr;         // [max_tok_pad, 9216]
    __nv_bfloat16* buf_q_ = nullptr;           // [max_tok, 3072]
    __nv_bfloat16* buf_k_attn_ = nullptr;      // [physical_cache_tokens + max_tok, 3072]
    __nv_bfloat16* buf_v_attn_ = nullptr;      // [physical_cache_tokens + max_tok, 3072]
    __nv_bfloat16* buf_attn_out_ = nullptr;    // [max_tok, 3072]
    __nv_bfloat16* buf_proj_out_ = nullptr;    // [max_tok_pad, 3072]
    __nv_bfloat16* buf_ffn_ = nullptr;         // [max_tok_pad, 14336]
    __nv_bfloat16* buf_head_out_ = nullptr;    // [block * frame_seqlen, 192]
    __nv_bfloat16* buf_e_frame_ = nullptr;     // [2 * block, 6, 3072]
    __nv_bfloat16* buf_e_head_ = nullptr;      // [block, 3072]
    __nv_fp8_e4m3* buf_fp8_ = nullptr;         // [max_tok_pad, 14336]
    uint32_t* buf_amax_ = nullptr;             // [1]
    float* buf_scale_ = nullptr;               // [1]
    float* buf_lse_ = nullptr;                 // [24, max_tok_rounded]
    std::vector<void*> owned_ws_ptrs_;

    // --- Steady-State 3-Graph CUDA Graph Cache (denoise_0, denoise_1, commit) ---
    struct SteadyGraph {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        __nv_bfloat16* static_x = nullptr;
        __nv_bfloat16* static_y = nullptr;
        __nv_bfloat16* static_out = nullptr;
        int sightings = 0;
    };
    std::unordered_map<int, SteadyGraph> steady_graphs_;  // key: 0=commit, 1000+step_idx*10000+t=denoise
};

}  // namespace wearact
