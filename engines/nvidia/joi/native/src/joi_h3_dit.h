#pragma once

#include "cuda_ops.h"
#include "joi_h3_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace joi {

struct W4A8Linear {
    uint8_t* qdata = nullptr;        // [N, K/2]
    __nv_fp8_e4m3* gscale = nullptr; // [N, K/16]
    float* inv_rm = nullptr;         // [N]
    float* w_scale = nullptr;        // [N]
    int N = 0;
    int K = 0;
};

struct Int8Linear {
    int8_t* weight = nullptr;  // [N, K]
    float* scale = nullptr;    // [N]
    int N = 0;
    int K = 0;
};

struct Bf16LinearH3 {
    __nv_bfloat16* weight = nullptr;
    __nv_bfloat16* bias = nullptr;
    int N = 0;
    int K = 0;
};

struct H3RefinerBlockWeights {
    __nv_bfloat16* norm1 = nullptr;
    __nv_bfloat16* norm2 = nullptr;
    __nv_bfloat16* norm_q = nullptr;
    __nv_bfloat16* norm_k = nullptr;
    Int8Linear qkv;
    Int8Linear out;
    Int8Linear ff_up;
    Int8Linear ff_down;
};

struct H3DiTBlockWeights {
    __nv_bfloat16* norm1 = nullptr;
    __nv_bfloat16* norm2 = nullptr;
    __nv_bfloat16* norm_q = nullptr;
    __nv_bfloat16* norm_k = nullptr;
    // Pre-sliced [6, 5376] BF16 per (step, slot) where step in {0, 1, 2, 3=clean, 4=prefix_clean}
    // adaln_raw is [7, 6, 3*5376] BF16
    __nv_bfloat16* adaln_raw = nullptr;
    W4A8Linear qkv;      // [21504, 5376]
    W4A8Linear out;      // [5376, 7168]
    W4A8Linear ff_up;    // [28672, 5376]
    W4A8Linear ff_down;  // [5376, 14336]
};

struct JoiConditioningSample {
    int video_t = 0;
    int latent_h = 0;
    int latent_w = 0;
    int audio_ch = 2;
    int audio_t = 0;
    int ref_latent_t = 1;
    int ref_latent_h = 0;
    int ref_latent_w = 0;
    int text_len = 0;

    std::vector<float> audio_latents;       // [2, 32, audio_t]
    std::vector<float> visual_anchor_aug;   // [ref_rows, 96]
    std::vector<uint16_t> prompt_embeds_bf16; // [text_len, 5120] raw bf16 bits
    std::vector<int32_t> text_tags;         // [text_len]
    std::vector<float> input_audio;         // [samples] or [ch, samples] @ 24 kHz
    int input_audio_channels = 1;
    int input_audio_samples = 0;
};

struct JoiScheduleConfig {
    int history = 2;
    int sink = 1;
    int clean_interval = 3;
    int reuse_count = 32;  // 0 for Full-44L
    std::vector<int> skip_s0 = {4, 6, 8, 11, 12, 18};
    uint64_t seed = 42;
};

struct ChunkPlan {
    int v_start = 0, v_end = 0;
    int a_start = 0, a_end = 0;
    int total_rows = 0;
    int commit_rows = 0;  // excludes audio lookahead rows
    float min_time = 0.0f;

    // Device buffers prepared once per clip
    __nv_bfloat16* d_template = nullptr;  // [total_rows, 5376] with audio + lookahead already projected!
    int32_t* d_video_pos = nullptr;       // [n_vid]
    int32_t* d_tags = nullptr;            // [total_rows] (0 for video, 4 for text, 5 for audio)
    float* d_rope_cos = nullptr;          // [total_rows, 96]
    float* d_rope_sin = nullptr;          // [total_rows, 96]
    int n_vid = 0;
};

// Pure C++20/CUDA Joi C1-Avatar Turbo 44L Pruned H3 W4A8 Streaming DiT Engine
class JoiH3DiT {
public:
    static constexpr int HIDDEN = 5376;
    static constexpr int HEADS = 56;
    static constexpr int HEAD_DIM = 128;
    static constexpr int INNER_DIM = 7168;
    static constexpr int FFN_DIM = 14336;
    static constexpr float NORM_EPS = 1e-5f;

    JoiH3DiT() = default;
    ~JoiH3DiT();
    JoiH3DiT(const JoiH3DiT&) = delete;
    JoiH3DiT& operator=(const JoiH3DiT&) = delete;

    void load_safetensors(const std::string& path);
    static JoiConditioningSample load_sample(const std::string& path);

    // Prepare clip plans, prefix KV cache, workspace, and optional step-1 reuse calibration.
    void prepare_clip(
        wearact::BlasContext& bf16_blas,
        Int8BlasContext& i8_blas,
        const JoiConditioningSample& sample,
        const JoiScheduleConfig& cfg,
        cudaStream_t stream);

    // Reset KV cache back to precomputed prefix (for warmup -> measured clip without re-running prefix).
    void reset_to_prefix(cudaStream_t stream);

    // Run 1 streaming chunk `chunk_idx` -> writes denoised latent [24, T_c, H_lat, W_lat] FP32 into `out_latent_f32`.
    // Returns T_c (5 for normal chunks, 2 for final chunk).
    int run_chunk(
        wearact::BlasContext& bf16_blas,
        Int8BlasContext& i8_blas,
        int chunk_idx,
        float* out_latent_f32,
        cudaStream_t stream);

    int num_chunks() const { return static_cast<int>(chunks_.size()); }
    int latent_h() const { return latent_h_; }
    int latent_w() const { return latent_w_; }
    int video_t() const { return video_t_; }

    void release_all();

private:
    void free_weights();
    void free_clip();

    void run_w4a8_linear(
        Int8BlasContext& i8_blas,
        const W4A8Linear& w,
        int M_pad,
        cudaStream_t stream);

    void run_token_refiner(
        wearact::BlasContext& bf16_blas,
        Int8BlasContext& i8_blas,
        __nv_bfloat16* x,
        int M,
        cudaStream_t stream);

    void run_blocks(
        Int8BlasContext& i8_blas,
        __nv_bfloat16* hidden,
        const int32_t* d_tags,
        const float* d_rope_cos,
        const float* d_rope_sin,
        int M,
        int step_idx,           // 0, 1, 2, 3 (clean), 4 (prefix)
        bool write_kv,
        bool is_prefix,
        bool record_probe,
        int probe_step,
        cudaStream_t stream);

    void commit_kv(int n_tokens, cudaStream_t stream);

    // Model weights
    int num_layers_ = 44;
    std::vector<int32_t> adaln_keys_;
    int step_key_idx_[3] = {0, 1, 3};  // 0, 119048, 370370
    int clean_key_idx_ = 6;            // 1000000
    float sigmas_[3] = {1.0f, 0.88095238f, 0.62962963f};
    float deltas_[3] = {-0.11904762f, -0.25132275f, -0.62962963f};

    Bf16LinearH3 proj_in_;
    Bf16LinearH3 audio_proj_in_;
    Bf16LinearH3 context_embedder_;
    Bf16LinearH3 proj_out_;
    __nv_bfloat16* refiner_final_norm_ = nullptr;
    __nv_bfloat16* norm_out_w_ = nullptr;
    __nv_bfloat16* norm_out_shift_ = nullptr;  // [7, 5376]
    __nv_bfloat16* norm_out_scale_ = nullptr;  // [7, 5376]

    H3RefinerBlockWeights refiner_[2];
    std::vector<H3DiTBlockWeights> blocks_;
    // Pre-packed [6, 5376] BF16 modulation pointers for each (layer, step 0..3, slot 0..5)
    // Layout: block_mods_[layer][step][slot] -> device [6, 5376] BF16
    std::vector<std::vector<std::vector<__nv_bfloat16*>>> block_mods_;

    // Clip state
    JoiScheduleConfig cfg_;
    int video_t_ = 0;
    int latent_h_ = 0;
    int latent_w_ = 0;
    int capacity_ = 0;
    int max_rows_ = 0;
    int prefix_len_ = 0;
    int kv_len_ = 0;
    std::vector<int> spans_;
    int sink_start_ = 0;
    int sink_end_ = 0;
    float* active_sink_cos_ = nullptr;
    float* active_sink_sin_ = nullptr;

    std::vector<ChunkPlan> chunks_;
    std::unordered_map<int, std::pair<float*, float*>> sink_rotations_;  // chunk_idx -> (d_cos96, d_sin96)
    std::unordered_set<int> clean_schedule_;
    std::unordered_set<int> skip_first_;
    std::unordered_set<int> skip_second_;
    std::unordered_map<int, int> reuse_ends_;             // last_layer -> first_layer
    std::unordered_map<int, __nv_bfloat16*> step_res_;    // first_layer -> [max_rows, 5376]

    // Probe state during step-1 reuse calibration
    std::vector<int> probe_rows_;
    std::unordered_map<int, std::vector<float>> probe_diffs_[2];

    // FP8 KV caches (44 layers) + prefix backup for instant reset
    std::vector<__nv_fp8_e4m3*> kv_caches_;   // each [2, cap, 56, 128]
    std::vector<__half*> kv_scales_;          // each [2, cap, 56]
    std::vector<__nv_fp8_e4m3*> prefix_kv_;   // each [2, prefix_len, 56, 128]
    std::vector<__half*> prefix_scales_;      // each [2, prefix_len, 56]

    // Reusable GPU scratch buffers
    int8_t* ws_w_i8_ = nullptr;               // [28672 * 5376] = 154 MB
    int8_t* ws_x_i8_ = nullptr;               // [max_rows_pad * 14336]
    float* ws_x_scale_ = nullptr;             // [max_rows_pad]
    int32_t* ws_y_i32_ = nullptr;             // [max_rows_pad * 28672]
    __nv_bfloat16* ws_hidden_ = nullptr;      // [max_rows * 5376]
    __nv_bfloat16* ws_before_ = nullptr;      // [max_rows * 5376]
    __nv_bfloat16* ws_q_ = nullptr;           // [max_rows * 7168]
    __nv_bfloat16* ws_k_ = nullptr;           // [max_rows * 7168]
    __nv_bfloat16* ws_v_ = nullptr;           // [max_rows * 7168]
    __nv_bfloat16* ws_attn_out_ = nullptr;    // [max_rows * 7168]
    __nv_bfloat16* ws_kv_bf16_ = nullptr;     // [2 * cap * 7168]
    float* ws_lse_ = nullptr;                 // [56 * align128(max_rows)]
    __nv_bfloat16* ws_patches_ = nullptr;     // [max_vid * 96]
    __nv_bfloat16* ws_vid_emb_ = nullptr;     // [max_vid * 5376]
    __nv_bfloat16* ws_norm_out_ = nullptr;    // [max_vid * 5376]
    __nv_bfloat16* ws_pred_ = nullptr;        // [max_vid * 96]
    float* ws_video_f32_ = nullptr;           // [24 * 5 * H_lat * W_lat]

    uint64_t noise_counter_ = 0;

    std::vector<void*> owned_weights_;
    std::vector<void*> owned_clip_;
};

}  // namespace joi
