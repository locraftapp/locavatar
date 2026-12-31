#pragma once

#include "cuda_ops.h"
#include "recavsr_dit.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace joi {

struct FlashDecoderBlockWeights {
    __nv_bfloat16* attn_norm_w = nullptr;  // [512]
    Bf16Linear q_proj;                     // [512, 512]
    Bf16Linear k_proj;                     // [128, 512]
    Bf16Linear v_proj;                     // [128, 512]
    __nv_bfloat16* k_norm_w = nullptr;     // [64]
    __nv_bfloat16* v_norm_w = nullptr;     // [64]
    Bf16Linear o_proj;                     // [512, 512]

    __nv_bfloat16* ffn_norm_w = nullptr;   // [512]
    Bf16Linear gate_proj;                  // [2048, 512]
    Bf16Linear up_proj;                    // [2048, 512]
    Bf16Linear down_proj;                  // [512, 2048]
};

struct FDKVCache {
    __nv_bfloat16* key = nullptr;    // [max_frames * HW, 2, 64]
    __nv_bfloat16* value = nullptr;  // [max_frames * HW, 2, 64]
    int stored_frames = 0;
};

class FlashDecoderS {
public:
    FlashDecoderS() = default;
    ~FlashDecoderS();
    FlashDecoderS(const FlashDecoderS&) = delete;
    FlashDecoderS& operator=(const FlashDecoderS&) = delete;

    void load_safetensors(const std::string& path);
    void prepare(int H_lat, int W_lat, int H_out, int W_out);
    void reset();

    // Decode 1 latent frame [H_lat * W_lat, 48] BF16 + corresponding LR RGB slice from `lq_cthw`
    // into FP32 [F_take, 3, H_out, W_out] in [0, 1] (F_take=1 on frame_index==0, else 4).
    int decode_step(
        wearact::BlasContext& blas,
        const __nv_bfloat16* latent_frame,  // [H_lat * W_lat, 48]
        const __nv_bfloat16* lq_cthw,       // [3, T_blk, H_pad, W_pad]
        int t_offset, int T_blk,
        float* out_rgb_f32,                 // [F_take, 3, H_out, W_out] in [0, 1]
        cudaStream_t stream);

private:
    void free_weights();
    void free_workspace();
    void run_stack(
        wearact::BlasContext& blas,
        const std::vector<FlashDecoderBlockWeights>& blocks,
        std::vector<FDKVCache>& caches,
        __nv_bfloat16* hidden,
        int cur_frames,
        int max_frames,
        cudaStream_t stream);

    std::vector<void*> owned_weights_;
    std::vector<void*> owned_ws_;

    static constexpr int DIM = 512;
    static constexpr int HIDDEN = 2048;
    static constexpr int HEADS = 8;
    static constexpr int KV_HEADS = 2;
    static constexpr int HEAD_DIM = 64;
    static constexpr int WIN_H = 24;
    static constexpr int WIN_W = 24;
    static constexpr float NORM_EPS = 1e-5f;

    Bf16Linear latent_proj_;          // [512, 48]
    Bf16Linear temporal_proj_;        // [2048, 512]
    Bf16Linear spatial_fc1_;          // [2048, 512]
    Bf16Linear spatial_fc2_;          // [768, 2048]
    Bf16Linear lr_stem_;              // [48, 768]
    Bf16Linear lr_early_proj_;        // [512, 192]
    Bf16Linear lr_late_proj_;         // [512, 48]

    std::vector<FlashDecoderBlockWeights> backbone_;    // 12 blocks
    std::vector<FlashDecoderBlockWeights> refinement_;  // 2 blocks

    int H_lat_ = 0;
    int W_lat_ = 0;
    int H_out_ = 0;
    int W_out_ = 0;
    int frame_index_ = 0;

    std::vector<FDKVCache> backbone_caches_;    // max_frames = 2
    std::vector<FDKVCache> refinement_caches_;  // max_frames = 8

    // Scratch buffers
    __nv_bfloat16* ws_lr_unshuf_ = nullptr;
    __nv_bfloat16* ws_lr_feat48_ = nullptr;
    __nv_bfloat16* ws_lr_early192_ = nullptr;
    __nv_bfloat16* ws_lr_late48_ = nullptr;
    __nv_bfloat16* ws_lr_early512_ = nullptr;
    __nv_bfloat16* ws_lr_late512_ = nullptr;

    __nv_bfloat16* ws_hidden1_ = nullptr;   // [HW, 512]
    __nv_bfloat16* ws_temp2048_ = nullptr;  // [HW, 2048]
    __nv_bfloat16* ws_hidden4_ = nullptr;   // [4*HW, 512]

    __nv_bfloat16* ws_norm_ = nullptr;      // [4*HW, 512]
    __nv_bfloat16* ws_q_ = nullptr;         // [4*HW, 512]
    __nv_bfloat16* ws_k_cur_ = nullptr;     // [4*HW, 128]
    __nv_bfloat16* ws_v_cur_ = nullptr;     // [4*HW, 128]
    __nv_bfloat16* ws_attn_ = nullptr;      // [4*HW, 512]
    __nv_bfloat16* ws_proj_ = nullptr;      // [4*HW, 512]
    __nv_bfloat16* ws_gate_ = nullptr;      // [4*HW, 2048]
    __nv_bfloat16* ws_up_ = nullptr;        // [4*HW, 2048]
    __nv_bfloat16* ws_pixels_ = nullptr;    // [4*HW, 768]
};

}  // namespace joi
