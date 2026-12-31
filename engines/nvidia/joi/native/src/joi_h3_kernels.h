#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace joi {

// ---------------- Autotuned cuBLASLt INT8 Tensor Core Context (SM89 660 TOPS) ----------------

class Int8BlasContext {
public:
    Int8BlasContext();
    ~Int8BlasContext();
    Int8BlasContext(const Int8BlasContext&) = delete;
    Int8BlasContext& operator=(const Int8BlasContext&) = delete;

    // Y_i32 [M_pad, N] = X_i8 [M_pad, K] @ W_i8 [N, K]^T (all row-major)
    void int8_gemm(
        const int8_t* x_i8,
        const int8_t* w_i8,
        int32_t* y_i32,
        int M_pad, int N, int K,
        cudaStream_t stream);

private:
    struct Plan;
    cublasLtHandle_t handle_ = nullptr;
    void* workspace_ = nullptr;
    size_t workspace_bytes_ = 32ULL << 20;
    std::vector<std::unique_ptr<Plan>> plans_;
};

// ---------------- Codebook & W4A8 Unpack-to-INT8 ----------------

// Upload 16-entry Lloyd-Max FP32 codebook to constant memory (call once after loading model).
void joi_upload_w4a8_codebook(const float* h_codebook16);

// Unpack canonical row-major W4A8 [N, K/2] uint8 + [N, K/16] fp8 + [N] inv_rm -> W_i8 [N, K] int8.
void launch_w4a8_unpack_to_s8(
    const uint8_t* qdata,
    const __nv_fp8_e4m3* gscale,
    const float* inv_rm,
    int8_t* w_i8,
    int N, int K,
    cudaStream_t stream);

// ---------------- Sylvester Hadamard-256 (H_256 / 16) + Per-Row INT8 Quant ----------------

// Standalone: X [M, K] BF16 -> FWHT-256 -> X_i8 [M_pad, K] INT8 + X_scale [M] FP32 (0 DRAM temp).
void launch_fwht256_quant_s8(
    const __nv_bfloat16* x,
    int8_t* x_i8,
    float* x_scale,
    int M, int M_pad, int K,
    cudaStream_t stream);

// Fused: RMSNorm(eps=1e-5) + AdaLN(scale/shift indexed by tags[m]) + FWHT-256 + per-row INT8 quant.
void launch_rms_adaln_fwht256_quant_s8(
    const __nv_bfloat16* hidden,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* scale6,   // [6, K]
    const __nv_bfloat16* shift6,   // [6, K]
    const int32_t* tags,           // [M] in 0..5
    int8_t* x_i8,
    float* x_scale,
    int M, int M_pad, int K, float eps,
    cudaStream_t stream);

// Fused: hidden += gate6[tags] * dequant(y_i32) -> RMSNorm2 + AdaLN2 + FWHT-256 + per-row INT8 quant.
void launch_dequant_gated_res_rms_adaln_fwht256_quant_s8(
    __nv_bfloat16* hidden,
    const int32_t* y_i32,
    const float* y_x_scale,
    const float* y_w_scale,
    const __nv_bfloat16* gate6,    // [6, K]
    const __nv_bfloat16* norm2_w,
    const __nv_bfloat16* scale2_6, // [6, K]
    const __nv_bfloat16* shift2_6, // [6, K]
    const int32_t* tags,           // [M]
    int8_t* x_i8,
    float* x_scale,
    int M, int M_pad, int K, float eps,
    cudaStream_t stream);

// Fused: dequant(ff1_i32 [M, 2*D]) -> SwiGLU(xa * silu(xb)) -> FWHT-256 -> X_i8 [M_pad, D] + X_scale [M].
void launch_dequant_swiglu_fwht256_quant_s8(
    const int32_t* ff1_i32,
    const float* x_scale_in,
    const float* w_scale_in,       // [2*D]
    int8_t* x_i8,
    float* x_scale_out,
    int M, int M_pad, int D,
    cudaStream_t stream);

// ---------------- INT32 Dequant Epilogues & QKV + 3D-MRoPE ----------------

// Fused: dequant(qkv_i32 [M, 3*H*128]) -> per-head QK-RMSNorm(eps=1e-5) -> optional 3D-MRoPE(96/128) -> Q, K, V [M, H, 128] BF16.
// Pass rope_cos == nullptr to skip RoPE (used by TokenRefiner).
void launch_dequant_i32_qkv_norm_rope(
    const int32_t* qkv_i32,
    const float* x_scale,
    const float* w_scale,          // [3*H*128]
    const __nv_bfloat16* norm_q_w, // [128]
    const __nv_bfloat16* norm_k_w, // [128]
    const float* rope_cos,         // [M, 96] or nullptr
    const float* rope_sin,         // [M, 96] or nullptr
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int M, int H_heads, float eps,
    cudaStream_t stream);

// Fused: hidden[m, n] += gate6[tags[m], n] * (y_i32[m, n] * x_scale[m] * w_scale[n])
void launch_dequant_i32_gated_add(
    __nv_bfloat16* hidden,
    const int32_t* y_i32,
    const float* x_scale,
    const float* w_scale,
    const __nv_bfloat16* gate6,
    const int32_t* tags,
    int M, int N,
    cudaStream_t stream);

// Fused: hidden[m, n] += y_i32[m, n] * x_scale[m] * w_scale[n] (TokenRefiner plain residual)
void launch_dequant_i32_res_add(
    __nv_bfloat16* hidden,
    const int32_t* y_i32,
    const float* x_scale,
    const float* w_scale,
    int M, int N,
    cudaStream_t stream);

// Fused: RMSNorm(eps=1e-5) + FWHT-256 + per-row INT8 quant (TokenRefiner, no AdaLN)
void launch_rms_fwht256_quant_s8(
    const __nv_bfloat16* x,
    const __nv_bfloat16* norm_w,
    int8_t* x_i8,
    float* x_scale,
    int M, int M_pad, int K, float eps,
    cudaStream_t stream);

// ---------------- FP8 KV Cache & Sink RoPE ----------------

// Pack K, V [M, H, 128] BF16 -> cache_fp8 [2, cap, H, 128] at offset `dst_off` + scales_f16 [2, cap, H].
void launch_h3_fp8_kv_pack(
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_fp8_e4m3* cache_fp8,
    __half* scales_f16,
    int M, int dst_off, int cap, int H_heads,
    cudaStream_t stream);

// Expand cache_fp8 [2, cap, H, 128] for tokens [0..kv_len) -> scratch_bf16 [2, cap, H, 128],
// applying sink temporal RoPE (cos96/sin96) to K in [sink_start..sink_end), and append current K, V [M, H, 128] at offset kv_len.
void launch_h3_fp8_kv_expand_and_append(
    const __nv_fp8_e4m3* cache_fp8,
    const __half* scales_f16,
    const __nv_bfloat16* cur_k,
    const __nv_bfloat16* cur_v,
    const float* sink_cos96,
    const float* sink_sin96,
    __nv_bfloat16* scratch_bf16,
    int kv_len, int cur_len, int cap, int H_heads,
    int sink_start, int sink_end,
    cudaStream_t stream);

// ---------------- H3 Patchify / Unpatchify / Scatter / Final Head / Step-1 Reuse ----------------

// Patchify H3 video latent [24, T, H, W] FP32 -> [T * (H/2) * (W/2), 96] BF16 (channel-first [c, t, h, w] -> [t, h/2, w/2, c, 2, 2]).
void launch_h3_patchify_video_f32_to_bf16(
    const float* latent_cthw,
    __nv_bfloat16* patches_bf16,
    int T, int H, int W,
    cudaStream_t stream);

// Gather video rows `hidden[pos[i]]` -> Final RMSNorm(eps=1e-5) * (1 + scale) + shift -> out [N_vid, C] BF16.
void launch_h3_gather_final_norm_bf16(
    const __nv_bfloat16* hidden,
    const int32_t* video_pos,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* scale,
    const __nv_bfloat16* shift,
    __nv_bfloat16* out_bf16,
    int N_vid, int C, float eps,
    cudaStream_t stream);

// Unpatchify velocity [T*(H/2)*(W/2), 96] BF16 and Euler update: video_f32 -= pred * delta (matches video = video - pred * delta!).
void launch_h3_unpatchify_euler_step(
    const __nv_bfloat16* pred_patches,
    float* video_cthw_f32,
    int T, int H, int W, float delta,
    cudaStream_t stream);

// Scatter rows `src [N, C]` -> `dst [pos[i], C]`
void launch_h3_scatter_rows_bf16(
    const __nv_bfloat16* src,
    const int32_t* pos,
    __nv_bfloat16* dst,
    int N, int C,
    cudaStream_t stream);

// Residual diff & add for step-1 block reuse: out[i] = a[i] - b[i]
void launch_sub_bf16(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    int64_t numel,
    cudaStream_t stream);

// ---------------- TAEH3 2D Conv & Upsample Kernels ----------------

// Clamp: out[i] = tanh(x[i] / 3.0f) * 3.0f -> BF16
void launch_taeh3_clamp_f32_to_bf16(const float* in_cthw, __nv_bfloat16* out_tchw, int T, int C, int HW, cudaStream_t stream);

// im2col for 2D 3x3 conv (pad=1, stride=1): [T, C_in, H, W] -> [T*H*W, C_in*9]
void launch_conv2d_3x3_im2col_bf16(
    const __nv_bfloat16* in_tchw,
    __nv_bfloat16* col,
    int T, int C_in, int H, int W,
    cudaStream_t stream);

// Transpose GEMM output [T*H*W, C_out] -> [T, C_out, H, W] (+ optional ReLU + optional residual add)
void launch_tchw_from_mc_bf16(
    const __nv_bfloat16* in_mc,
    const __nv_bfloat16* skip_tchw,  // nullptr if no residual
    __nv_bfloat16* out_tchw,
    int T, int C_out, int HW, bool apply_relu,
    cudaStream_t stream);

// MemBlock concat [x, memory] along C: x [T, C, H, W], prev_last [1, C, H, W] (nullptr -> zero) -> out [T, 2*C, H, W]
void launch_taeh3_mem_concat_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* prev_last,
    __nv_bfloat16* out_2c,
    int T, int C, int HW,
    cudaStream_t stream);

// Nearest 2x spatial upsample: [T, C, H, W] -> [T, C, 2*H, 2*W]
void launch_upsample2x_nearest_bf16(
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int T, int C, int H, int W,
    cudaStream_t stream);

// TGrow 1x1 conv reorder: GEMM output [T*H*W, stride*C] -> [T*stride, C, H, W]
void launch_taeh3_tgrow_reorder_bf16(
    const __nv_bfloat16* in_mc,
    __nv_bfloat16* out_tchw,
    int T, int stride, int C, int HW,
    cudaStream_t stream);

// Final TAEH3 PixelShuffle(2) + trim first `trim_t` frames + clamp [0, 1] -> GPU uint8 NHWC [T - trim_t, 2*H, 2*W, 3]
void launch_taeh3_pixel_shuffle2_u8(
    const __nv_bfloat16* in_tchw12, // [T, 12, H, W]
    uint8_t* out_u8_nhwc,           // [T - trim_t, 2*H, 2*W, 3]
    int T, int trim_t, int H, int W,
    cudaStream_t stream);

// ReLU inplace BF16
void launch_relu_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream);

// ---------------- Pure CUDA NanoVSR 2x + FidelityFX CAS Kernels ----------------

void launch_u8_nhwc_to_bf16_01(const uint8_t* in_u8, __nv_bfloat16* out_bf16, int64_t numel, cudaStream_t stream);

void launch_im2col_nhwc_3x3_bf16(
    const __nv_bfloat16* in_hwc,
    __nv_bfloat16* col_hw_9c,
    int H, int W, int C_in,
    int y_start, int y_rows,
    cudaStream_t stream);

void launch_leaky_relu_inplace_bf16(__nv_bfloat16* x, int64_t numel, float slope, cudaStream_t stream);

void launch_add_bf16_out(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t numel, cudaStream_t stream);

void launch_concat_nhwc_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out_2c, int HW, int C, cudaStream_t stream);

void launch_pixel_shuffle_2x_lrelu_nhwc_bf16(
    const __nv_bfloat16* in_hw_4c,
    __nv_bfloat16* out_2h2w_c,
    int H, int W, int C_out, float slope,
    cudaStream_t stream);

void launch_nanovsr_bilinear_res_u8_nhwc(
    const __nv_bfloat16* res_2h2w_3,
    const uint8_t* in_hw_3_u8,
    uint8_t* out_2h2w_3_u8,
    int H, int W,
    cudaStream_t stream);

// Fused direct 3x3 conv (C_in=128 -> C_out=3) + bilinear 2x input residual -> uint8 RGB24 (zero im2col!).
void launch_nanovsr_conv3x3_128to3_bilinear_res_u8(
    const __nv_bfloat16* in_2h2w_128,
    const __nv_bfloat16* weight_3_9_128,
    const __nv_bfloat16* bias_3,
    const uint8_t* in_hw_3_u8,
    uint8_t* out_2h2w_3_u8,
    int H, int W,
    cudaStream_t stream);

void launch_cas_u8_nhwc(
    const uint8_t* in_nhwc,
    uint8_t* out_nhwc,
    int N, int H, int W, float strength,
    cudaStream_t stream);

}  // namespace joi
