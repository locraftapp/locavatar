#pragma once

#include "cuda_ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace joi {

struct Conv2dWeights {
    __nv_bfloat16* weight = nullptr;  // [C_out, C_in * k * k] BF16
    __nv_bfloat16* bias = nullptr;    // [C_out] BF16 or nullptr
    int C_out = 0;
    int C_in = 0;
};

struct MemBlockWeights {
    Conv2dWeights c0;  // 2*C -> C, 3x3
    Conv2dWeights c1;  // C -> C, 3x3
    Conv2dWeights c2;  // C -> C, 3x3
};

// Pure C++20/CUDA TAEH3 Streaming Video Decoder (21.6 MiB, zero Python/PyTorch)
class TAEH3DecoderNative {
public:
    TAEH3DecoderNative() = default;
    ~TAEH3DecoderNative();
    TAEH3DecoderNative(const TAEH3DecoderNative&) = delete;
    TAEH3DecoderNative& operator=(const TAEH3DecoderNative&) = delete;

    void load_safetensors(const std::string& path);
    void prepare(int H_lat, int W_lat, int max_T_lat = 5);
    void reset();

    // Decode 1 latent chunk [24, T_lat, H_lat, W_lat] FP32 -> GPU uint8 NHWC [T_lat*4 - 3, H_lat*16, W_lat*16, 3].
    // Returns number of output RGB frames (17 for T_lat=5, 5 for T_lat=2).
    int decode_chunk(
        wearact::BlasContext& blas,
        const float* latent_cthw_f32,
        int T_lat,
        bool is_final,
        uint8_t* out_u8_nhwc,
        cudaStream_t stream);

private:
    void free_weights();
    void free_workspace();
    void run_conv3x3(
        wearact::BlasContext& blas,
        const Conv2dWeights& w,
        const __nv_bfloat16* in_tchw,
        const __nv_bfloat16* skip_tchw,
        __nv_bfloat16* out_tchw,
        int T, int H, int W, bool relu,
        cudaStream_t stream);
    void run_memblock(
        wearact::BlasContext& blas,
        const MemBlockWeights& mb,
        int hist_idx,
        __nv_bfloat16* x_tchw,
        int T, int C, int H, int W,
        cudaStream_t stream);
    void run_tgrow(
        wearact::BlasContext& blas,
        const Conv2dWeights& w,
        const __nv_bfloat16* in_tchw,
        __nv_bfloat16* out_tchw,
        int T, int stride, int C, int H, int W,
        cudaStream_t stream);

    Conv2dWeights dec1_;
    MemBlockWeights mb_[9];
    Conv2dWeights tgrow_[3];  // indices 7 (s=1, 256->256), 13 (s=2, 128->256), 19 (s=2, 64->128)
    Conv2dWeights down_[3];   // indices 8 (256->128), 14 (128->64), 20 (64->64)
    Conv2dWeights dec22_;     // 64 -> 12

    int H_lat_ = 0;
    int W_lat_ = 0;
    int max_T_lat_ = 0;

    // Causal memory buffers for the 9 MemBlocks
    __nv_bfloat16* history_[9] = {};
    bool has_history_[9] = {};

    // Reusable scratch buffers
    __nv_bfloat16* ws_a_ = nullptr;
    __nv_bfloat16* ws_b_ = nullptr;
    __nv_bfloat16* ws_cat_ = nullptr;
    __nv_bfloat16* ws_col_ = nullptr;
    __nv_bfloat16* ws_mc_ = nullptr;

    std::vector<void*> owned_weights_;
    std::vector<void*> owned_ws_;
};

}  // namespace joi
