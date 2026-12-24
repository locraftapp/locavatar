#pragma once

#include "hip_ops.h"
#include "safetensors.h"

#include <array>
#include <string>
#include <vector>

namespace loxi {

struct Fp8LinearWeights {
    fp8_e4m3_t* weight = nullptr;
    float* scale = nullptr;
    bf16_t* bias = nullptr;
};

struct Bf16LinearWeights {
    bf16_t* weight = nullptr;
    bf16_t* bias = nullptr;
};

struct BlockWeights {
    Fp8LinearWeights sa_qkv;
    Fp8LinearWeights sa_o;
    bf16_t* sa_norm_q = nullptr;
    bf16_t* sa_norm_k = nullptr;

    Fp8LinearWeights ca_q;
    Fp8LinearWeights ca_o;
    bf16_t* ca_norm_q = nullptr;
    bf16_t* ca_k_cache = nullptr;
    bf16_t* ca_v_cache = nullptr;
    bf16_t* ca_k_compact = nullptr;
    bf16_t* ca_v_compact = nullptr;
    int ca_kv_len = 0;
    float ca_pad_logw = 0.0f;

    bf16_t* norm3_w = nullptr;
    bf16_t* norm3_b = nullptr;

    Fp8LinearWeights ffn_0;
    Fp8LinearWeights ffn_2;
    bf16_t* modulation = nullptr;
};

struct StageModel {
    Bf16LinearWeights patch_embed;
    Bf16LinearWeights time_emb_0;
    Bf16LinearWeights time_emb_2;
    Bf16LinearWeights time_proj;
    Bf16LinearWeights head_linear;
    bf16_t* head_mod = nullptr;
    std::vector<BlockWeights> blocks;

    bf16_t* e_head[2] = {nullptr, nullptr};
    bf16_t* e_proj[2] = {nullptr, nullptr};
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

    void load(const std::string& high_fp8_path, const std::string& low_fp8_path, hipStream_t stream);
    void prepare(int lat_h, int lat_w, hipStream_t stream);
    void reset_kv_cache(hipStream_t stream);

    void run_chunk(
        int cid,
        const bf16_t* ref_lat,
        const bf16_t* cond_lat,
        const bf16_t* noise0,
        const bf16_t* const eps_steps[4],
        bf16_t* clean_out,
        hipStream_t stream);

private:
    void load_stage(const std::string& path, StageModel& st, const float ts[2], hipStream_t stream);
    void build_rope_tables();
    void free_workspace();
    void forward_step(
        int step_idx,
        int start_idx,
        int f_lat,
        const bf16_t* input_cfhw,
        bf16_t* npred_cfhw,
        hipStream_t stream);

    BlasContext blas_;
    StageModel high_;
    StageModel low_;

    int lat_h_ = 0;
    int lat_w_ = 0;
    int h_p_ = 0;
    int w_p_ = 0;
    int frame_len_ = 0;

    std::vector<bf16_t*> shared_k_[2];
    std::vector<bf16_t*> shared_v_[2];
    std::vector<bf16_t*> sink_even_k_[2];
    std::vector<bf16_t*> sink_even_v_[2];
    std::vector<bf16_t*> sink_odd_v_[2];

    struct RopePair {
        float* cos_q = nullptr;
        float* sin_q = nullptr;
        float* cos_k = nullptr;
        float* sin_k = nullptr;
    };
    RopePair rope_tbl_[7]{};

    bf16_t* buf_inp_cfhw_ = nullptr;
    bf16_t* buf_npred_cfhw_ = nullptr;
    bf16_t* buf_lat_cur_ = nullptr;
    bf16_t* buf_patches_ = nullptr;
    bf16_t* buf_x_ = nullptr;
    bf16_t* buf_tmp_ = nullptr;
    bf16_t* buf_qkv_ = nullptr;
    bf16_t* buf_q_ = nullptr;
    bf16_t* buf_k_raw_ = nullptr;
    bf16_t* buf_v_raw_ = nullptr;
    bf16_t* buf_k_roped_ = nullptr;
    bf16_t* buf_attn_out_ = nullptr;
    bf16_t* buf_proj_out_ = nullptr;
    bf16_t* buf_ffn_ = nullptr;
    bf16_t* buf_head_out_ = nullptr;
    fp8_e4m3_t* buf_fp8_ = nullptr;
    uint32_t* buf_amax_ = nullptr;
    float* buf_scale_ = nullptr;

    std::vector<void*> owned_weight_ptrs_;
    std::vector<void*> owned_ws_ptrs_;
};

}  // namespace loxi
