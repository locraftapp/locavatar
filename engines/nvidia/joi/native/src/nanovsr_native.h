#pragma once

#include "cuda_ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace joi {

// Pure C++20/CUDA NanoVSR-644k 2x Video Super-Resolution + optional FidelityFX CAS.
// Zero LibTorch, zero Python, < 150 MiB VRAM, > 200 FPS on RTX 4090 GPU buffers.
class NanoVSRNative {
public:
    NanoVSRNative() = default;
    ~NanoVSRNative();

    NanoVSRNative(const NanoVSRNative&) = delete;
    NanoVSRNative& operator=(const NanoVSRNative&) = delete;

    void load_safetensors(const std::string& path);
    void prepare(int in_h, int in_w, int max_window);

    // Upscale GPU uint8 NHWC RGB24 [N, in_h, in_w, 3] -> GPU uint8 NHWC RGB24 [N, 2*in_h, 2*in_w, 3].
    // Applies optional halo-free AMD FidelityFX CAS when cas_strength > 0.
    void upscale_2x_u8(
        wearact::BlasContext& blas,
        const uint8_t* d_in_u8,
        uint8_t* d_out_u8,
        int num_frames,
        float cas_strength,
        cudaStream_t stream);

    void release();

private:
    struct Conv2d {
        __nv_bfloat16* weight = nullptr;  // [C_out, C_in * 9] (or [C_out, C_in] for 1x1)
        __nv_bfloat16* bias = nullptr;    // [C_out]
        int c_out = 0;
        int c_in = 0;
        int k_dim = 0;
    };

    Conv2d feat_extract_;
    std::vector<Conv2d> fwd_blocks_;  // 12 RepVGG 3x3 blocks (48 -> 48)
    std::vector<Conv2d> bwd_blocks_;  // 12 RepVGG 3x3 blocks (48 -> 48)
    Conv2d fusion_;                   // 1x1 (96 -> 48)
    Conv2d upsample1_;                // 3x3 (48 -> 192)
    Conv2d upsample2_;                // 3x3 (48 -> 128)
    Conv2d image_2x_;                 // folded 2x downsample conv_last 3x3 (128 -> 3)
    float prelu1_slope_ = 0.25f;
    float prelu2_slope_ = 0.25f;

    int in_h_ = 0;
    int in_w_ = 0;
    int max_win_ = 0;

    // Reusable GPU scratch buffers
    __nv_bfloat16* ws_in_bf16_ = nullptr;   // [max_win, H, W, 3]
    __nv_bfloat16* ws_feat_ = nullptr;      // [max_win, H, W, 48]
    __nv_bfloat16* ws_fwd_ = nullptr;       // [max_win, H, W, 48]
    __nv_bfloat16* ws_bwd_ = nullptr;       // [max_win, H, W, 48]
    __nv_bfloat16* ws_buf_a_ = nullptr;     // [H, W, 48]
    __nv_bfloat16* ws_buf_b_ = nullptr;     // [H, W, 48]
    __nv_bfloat16* ws_cat_ = nullptr;       // [H, W, 96]
    __nv_bfloat16* ws_up1_ = nullptr;       // [H, W, 192]
    __nv_bfloat16* ws_shuf_ = nullptr;      // [2H, 2W, 48]
    __nv_bfloat16* ws_up2_ = nullptr;       // [2H, 2W, 128]
    __nv_bfloat16* ws_rgb_ = nullptr;       // [2H, 2W, 3]
    __nv_bfloat16* ws_col_ = nullptr;       // [2H*2W, 128*9] (shared im2col buffer!)
    uint8_t* ws_cas_tmp_ = nullptr;         // [max_win, 2H, 2W, 3]

    std::vector<void*> owned_weights_;
    std::vector<void*> owned_scratch_;

    void free_scratch();
    void run_conv3x3(
        wearact::BlasContext& blas, const Conv2d& c,
        const __nv_bfloat16* in_hwc, __nv_bfloat16* out_hwc,
        int H, int W, float lrelu_slope, cudaStream_t stream);
};

}  // namespace joi
