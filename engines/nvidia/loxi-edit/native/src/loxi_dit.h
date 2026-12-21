#pragma once

#include "cuda_ops.h"
#include "safetensors.h"

#include <array>
#include <string>
#include <vector>

namespace loxi {

struct Fp8LinearWeights {
    __nv_fp8_e4m3* weight = nullptr;
    float* scale = nullptr;
    __nv_bfloat16* bias = nullptr;
};

struct Bf16LinearWeights {
    __nv_bfloat16* weight = nullptr;
    __nv_bfloat16* bias = nullptr;
};

struct BlockWeights {
    Fp8LinearWeights sa_qkv;
    Fp8LinearWeights sa_o;
    __nv_bfloat16* sa_norm_q = nullptr;
    __nv_bfloat16* sa_norm_k = nullptr;

    Fp8LinearWeights ca_q;
    Fp8LinearWeights ca_o;
    __nv_bfloat16* ca_norm_q = nullptr;
    __nv_bfloat16* ca_k_cache = nullptr;    // [512, 1536] full fallback
    __nv_bfloat16* ca_v_cache = nullptr;    // [512, 1536] full fallback
    __nv_bfloat16* ca_k_compact = nullptr;  // [12, ca_kv_len, 128] HND exact compressed cache
    __nv_bfloat16* ca_v_compact = nullptr;  // [12, ca_kv_len, 128] HND exact compressed cache
    int ca_kv_len = 0;                      // >0 enables exact compressed CA (last token has +ca_pad_logw)
    float ca_pad_logw = 0.0f;

    __nv_bfloat16* norm3_w = nullptr;
    __nv_bfloat16* norm3_b = nullptr;

    Fp8LinearWeights ffn_0;
    Fp8LinearWeights ffn_2;
    __nv_bfloat16* modulation = nullptr;  // [6, 1536]
};

struct StageModel {
    Bf16LinearWeights patch_embed;
    Bf16LinearWeights time_emb_0;
    Bf16LinearWeights time_emb_2;
    Bf16LinearWeights time_proj;
    Bf16LinearWeights head_linear;
    __nv_bfloat16* head_mod = nullptr;  // [2, 1536]
    std::vector<BlockWeights> blocks;

    // Precomputed time embeddings for the 2 timesteps of this stage
    __nv_bfloat16* e_head[2] = {nullptr, nullptr};
    __nv_bfloat16* e_proj[2] = {nullptr, nullptr};
};

class LoxiDiT {
public:
    static constexpr int kDim = 1536;
    static constexpr int kFfnDim = 8960;
    static constexpr int kNumHeads = 12;
    static constexpr int kNumLayers = 30;
    static constexpr int kInDim = 16;
    static constexpr int kOutDim = 16;
    static constexpr int kFreqDim = 256;
    static constexpr int kTextLen = 512;

    static constexpr std::array<float, 5> kTimesteps = {1000.0f, 937.5f, 833.3333f, 625.0f, 0.0f};

    LoxiDiT() = default;
    ~LoxiDiT();

    LoxiDiT(const LoxiDiT&) = delete;
    LoxiDiT& operator=(const LoxiDiT&) = delete;

    void load(const std::string& high_fp8_path, const std::string& low_fp8_path, cudaStream_t stream);
    void prepare(int lat_h, int lat_w, cudaStream_t stream);
    void reset_kv_cache(cudaStream_t stream);
    void set_use_cuda_graph(bool enable) { use_cuda_graph_ = enable; }

    // Run all 4 denoising steps for one chunk:
    // - cid == 0: start_idx=0, f=2; ref_lat=[16,1,H,W], cond_lat=[16,2,H,W], noise0=[16,2,H,W], eps[0..3]=[16,2,H,W], clean_out=[16,2,H,W]
    // - cid >= 1: start_idx=min(cid+1, 6), f=1; cond_lat=[16,1,H,W], noise0=[16,1,H,W], eps[0..3]=[16,1,H,W], clean_out=[16,1,H,W]
    void run_chunk(
        int cid,
        const __nv_bfloat16* ref_lat,
        const __nv_bfloat16* cond_lat,
        const __nv_bfloat16* noise0,
        const __nv_bfloat16* const eps_steps[4],
        __nv_bfloat16* clean_out,
        bool use_sage_attn,
        cudaStream_t stream);

private:
    void load_stage(const std::string& path, StageModel& st, const float ts[2], cudaStream_t stream);
    void build_rope_tables();
    void free_workspace();
    void forward_step(
        int step_idx,
        int start_idx,
        int f_lat,
        const __nv_bfloat16* input_cfhw,
        __nv_bfloat16* npred_cfhw,
        bool use_sage_attn,
        cudaStream_t stream);

    BlasContext blas_;
    SageWorkspace sage_ws_;
    StageModel high_;
    StageModel low_;

    int lat_h_ = 0;
    int lat_w_ = 0;
    int h_p_ = 0;
    int w_p_ = 0;
    int frame_len_ = 0;

    // Stage-local shared KV caches (halves KV VRAM & eliminates Stage-Local Forcing copies!):
    //   shared_k_[stage][layer]: [8 * FL, 1536] holds sink_odd[0..2*FL) + shared_history[2*FL..8*FL)
    //   sink_even_k_[stage][layer]: [2 * FL, 1536] holds step 0 / step 2's pinned sink [0..2*FL)
    std::vector<__nv_bfloat16*> shared_k_[2];
    std::vector<__nv_bfloat16*> shared_v_[2];
    std::vector<__nv_bfloat16*> sink_even_k_[2];
    std::vector<__nv_bfloat16*> sink_even_v_[2];
    std::vector<__nv_bfloat16*> sink_odd_v_[2];

    // Prebuilt RoPE tables for start_idx in {0, 2, 3, 4, 5} (start_idx=6 reuses 5)
    struct RopePair {
        float* cos_q = nullptr;
        float* sin_q = nullptr;
        float* cos_k = nullptr;
        float* sin_k = nullptr;
    };
    RopePair rope_tbl_[7]{};

    // Reusable activation buffers
    __nv_bfloat16* buf_inp_cfhw_ = nullptr;   // [16, 5, H, W]
    __nv_bfloat16* buf_npred_cfhw_ = nullptr; // [16, 5, H, W]
    __nv_bfloat16* buf_lat_cur_ = nullptr;    // [16, 2, H, W]
    __nv_bfloat16* buf_patches_ = nullptr;    // [5*FL, 64]
    __nv_bfloat16* buf_x_ = nullptr;          // [5*FL, 1536]
    __nv_bfloat16* buf_tmp_ = nullptr;        // [pad(5*FL), 1536]
    __nv_bfloat16* buf_qkv_ = nullptr;        // [pad(5*FL), 3*1536]
    __nv_bfloat16* buf_q_ = nullptr;          // [5*FL, 1536]
    __nv_bfloat16* buf_k_raw_ = nullptr;      // [5*FL, 1536]
    __nv_bfloat16* buf_v_raw_ = nullptr;      // [5*FL, 1536]
    __nv_bfloat16* buf_k_roped_ = nullptr;    // [8*FL, 1536]
    __nv_bfloat16* buf_attn_out_ = nullptr;   // [5*FL, 1536]
    __nv_bfloat16* buf_proj_out_ = nullptr;   // [pad(5*FL), 1536]
    __nv_bfloat16* buf_ffn_ = nullptr;        // [pad(5*FL), 8960]
    __nv_bfloat16* buf_head_out_ = nullptr;   // [5*FL, 64]
    __nv_fp8_e4m3* buf_fp8_ = nullptr;        // [pad(5*FL), 8960]
    uint32_t* buf_amax_ = nullptr;
    float* buf_scale_ = nullptr;
    float* buf_lse_ = nullptr;

    std::vector<void*> owned_weight_ptrs_;
    std::vector<void*> owned_ws_ptrs_;

    // Fixed I/O buffers & captured CUDA Graph for steady-state chunks (start_idx == 6, cid >= 5)
    __nv_bfloat16* buf_g_cond_ = nullptr;
    __nv_bfloat16* buf_g_noise0_ = nullptr;
    __nv_bfloat16* buf_g_eps_[4] = {nullptr, nullptr, nullptr, nullptr};
    __nv_bfloat16* buf_g_clean_ = nullptr;
    cudaGraphExec_t steady_graph_exec_ = nullptr;
    bool steady_graph_sage_ = true;
    bool use_cuda_graph_ = true;
};

}  // namespace loxi
