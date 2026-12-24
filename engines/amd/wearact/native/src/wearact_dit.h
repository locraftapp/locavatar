#pragma once

#include "hip_ops.h"
#include "safetensors.h"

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
    fp8_e4m3_t* weight = nullptr;  // [N, K] row-major
    float* scale = nullptr;        // scalar fp32 on device
    bf16_t* bias = nullptr;        // [N] optional
    int N = 0;
    int K = 0;
};

struct Bf16Weight {
    bf16_t* weight = nullptr;      // [N, K] row-major
    bf16_t* bias = nullptr;        // [N] optional
    int N = 0;
    int K = 0;
};

struct DiTBlockWeights {
    bf16_t* modulation = nullptr;  // [6, dim]
    bf16_t* norm3_w = nullptr;     // [dim]
    bf16_t* norm3_b = nullptr;     // [dim]
    bf16_t* sa_norm_q = nullptr;   // [dim]
    bf16_t* sa_norm_k = nullptr;   // [dim]
    bf16_t* ca_norm_q = nullptr;   // [dim]
    bf16_t* ca_norm_k = nullptr;   // [dim]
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

    void load_fp8_safetensors(const std::string& path);
    void prepare(int lat_h, int lat_w, int num_ref_frames, hipStream_t stream = nullptr);
    void set_prompt_embeds(const bf16_t* prompt_embeds_dev, hipStream_t stream = nullptr);
    void reset_kv_cache();
    void commit_reference(const bf16_t* ref_latent_dev, hipStream_t stream = nullptr);

    void denoise_step(
        const bf16_t* noisy_x_dev,
        const bf16_t* src_y_dev,
        int timestep,
        int start_frame,
        int step_idx,
        bf16_t* pred_x0_out,
        bool use_cuda_graph,
        hipStream_t stream);

    void commit_chunk(
        const bf16_t* clean_x_dev,
        int start_frame,
        bool use_cuda_graph,
        hipStream_t stream);

    float sigma_for_timestep(int timestep) const;
    std::vector<int> schedule(bool first_chunk) const;

    const WearActDiTConfig& config() const { return cfg_; }
    int lat_h() const { return lat_h_; }
    int lat_w() const { return lat_w_; }
    int frame_seqlen() const { return frame_seqlen_; }
    int physical_cache_tokens() const { return physical_cache_tokens_; }

private:
    void free_weights();
    void free_workspace();
    void build_scheduler_tables();
    void build_rope_table(int max_f);
    void precompute_time_embeddings(hipStream_t stream);

    void forward_denoise_core(
        const bf16_t* noisy_x,
        const bf16_t* src_y,
        int timestep,
        int step_idx,
        bf16_t* pred_x0_out,
        hipStream_t stream);

    void forward_commit_core(
        const bf16_t* clean_x,
        int num_frames,
        int start_frame,
        bool roll_cache,
        hipStream_t stream);

    WearActDiTConfig cfg_;
    BlasContext blas_;

    Bf16Weight patch_embed_;
    Bf16Weight text_emb_0_;
    Bf16Weight text_emb_2_;
    Bf16Weight time_emb_0_;
    Bf16Weight time_emb_2_;
    Bf16Weight time_proj_;
    Bf16Weight head_linear_;
    bf16_t* head_mod_ = nullptr;
    std::vector<DiTBlockWeights> blocks_;
    std::vector<void*> owned_weight_ptrs_;

    std::vector<double> sched_sigmas_;
    std::vector<double> sched_timesteps_;

    struct TimeCacheEntry {
        bf16_t* e_proj = nullptr;
        bf16_t* e_head = nullptr;
    };
    std::unordered_map<int, TimeCacheEntry> time_cache_;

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

    float* rope_cos_ = nullptr;
    float* rope_sin_ = nullptr;
    std::unordered_map<int, std::pair<float*, float*>> rope_denoise_cache_;

    std::vector<bf16_t*> kv_k_;
    std::vector<bf16_t*> kv_v_;
    std::vector<bf16_t*> kv_k_roped_;
    std::vector<bf16_t*> ca_k_cache_;
    std::vector<bf16_t*> ca_v_cache_;

    bf16_t* buf_patches_ = nullptr;
    bf16_t* buf_x_ = nullptr;
    bf16_t* buf_tmp_ = nullptr;
    bf16_t* buf_qkv_ = nullptr;
    bf16_t* buf_q_ = nullptr;
    bf16_t* buf_k_attn_ = nullptr;
    bf16_t* buf_v_attn_ = nullptr;
    bf16_t* buf_attn_out_ = nullptr;
    bf16_t* buf_proj_out_ = nullptr;
    bf16_t* buf_ffn_ = nullptr;
    bf16_t* buf_head_out_ = nullptr;
    bf16_t* buf_e_frame_ = nullptr;
    bf16_t* buf_e_head_ = nullptr;
    fp8_e4m3_t* buf_fp8_ = nullptr;
    uint32_t* buf_amax_ = nullptr;
    float* buf_scale_ = nullptr;
    float* buf_lse_ = nullptr;
    std::vector<void*> owned_ws_ptrs_;
};

}  // namespace wearact
