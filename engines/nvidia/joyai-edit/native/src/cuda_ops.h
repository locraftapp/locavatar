#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace joyai {

// Persistent cuBLAS / cuBLASLt context with cached FP8 plans, scratch raw output, and INT4 unpack buffer.
class BlasContext {
public:
    BlasContext();
    ~BlasContext();
    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;

    // Row-wise x_scale[M_pad] x Col-wise w_scale[N] FP8 E4M3 GEMM -> BF16 Y[M, N] (+ optional bias[N]).
    // M_pad = ((M + 15) / 16) * 16; N and K must be multiples of 16.
    void fp8_gemm_rowcol_bf16(
        const __nv_fp8_e4m3* x_fp8,
        const float* x_scale,
        const __nv_fp8_e4m3* w_fp8,
        const float* w_scale,
        const __nv_bfloat16* bias,
        __nv_bfloat16* y_bf16,
        int M,
        int M_pad,
        int N,
        int K,
        cudaStream_t stream);

    // Fused FP8 GEMM + row/col post-scale + bias + GELU(tanh) + per-token FP8 quant (for MLP proj_in -> proj_out).
    void fp8_gemm_rowcol_gelu_to_fp8(
        const __nv_fp8_e4m3* x_fp8,
        const float* x_scale,
        const __nv_fp8_e4m3* w_fp8,
        const float* w_scale,
        const __nv_bfloat16* bias,
        __nv_fp8_e4m3* y_fp8_out,
        float* y_scale_out,
        int M,
        int M_pad,
        int N,
        int K,
        cudaStream_t stream);

    // Fused FP8 GEMM + row/col post-scale + bias + residual += y * gate (for attn_proj & mlp.proj_out).
    void fp8_gemm_rowcol_add_gate_bf16(
        const __nv_fp8_e4m3* x_fp8,
        const float* x_scale,
        const __nv_fp8_e4m3* w_fp8,
        const float* w_scale,
        const __nv_bfloat16* bias,
        const __nv_bfloat16* gate,
        __nv_bfloat16* residual_io,
        int M,
        int M_pad,
        int N,
        int K,
        cudaStream_t stream);

    // Group-128 signed INT4 GEMM: Y[M, N] (BF16) = X[M, K] (BF16) @ dequant(W[N, K/2], S[N, K/128])^T + bias[N].
    // Automatically dispatches fused warp-GEMV when M == 1, or vectorized unpack + cuBLAS BF16 when M > 1.
    void int4_gemm_bf16(
        const __nv_bfloat16* x,
        const uint8_t* w_packed,
        const __half* w_scale,
        const __nv_bfloat16* bias,
        __nv_bfloat16* y,
        int M,
        int N,
        int K,
        cudaStream_t stream);

    // Standard BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (optional).
    void bf16_gemm(
        const __nv_bfloat16* x,
        const __nv_bfloat16* w,
        const __nv_bfloat16* bias,
        __nv_bfloat16* y,
        int M,
        int N,
        int K,
        cudaStream_t stream);

    // Strided batched BF16 GEMM -> FP32 (for small-head attention like ViT hdim=80 or VAE mid attn).
    // C[b] = A[b]^opA @ B[b]^opB (row-major views handled by caller).
    cublasHandle_t cublas_handle() const;
    void release_scratch();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Zero-transpose FlashAttention-2 (head_dim=128, BF16) on [S, H, 128] row-major tensors.
// Supports both non-causal (DiT: H=32, H_k=32, is_causal=false) and causal GQA (MiMo-VL: H=32, H_k=8, is_causal=true).
void launch_flash_attn_bf16_shd(
    const __nv_bfloat16* q,     // [S_q, H, 128]
    const __nv_bfloat16* k,     // [S_kv, H_k, 128]
    const __nv_bfloat16* v,     // [S_kv, H_k, 128]
    __nv_bfloat16* out,         // [S_q, H, 128]
    float* lse_buf,             // [H, S_q_rounded]
    int S_q,
    int S_kv,
    int H,
    int H_k,
    bool is_causal,
    cudaStream_t stream);

// General BF16/FP32 helper kernels
void launch_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, int M, int N, cudaStream_t stream);
void launch_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream);
void launch_silu_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream);
void launch_gelu_tanh_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream);
void launch_swiglu_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, int64_t numel, cudaStream_t stream);
void launch_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int M, int C, float eps, cudaStream_t stream);
void launch_layernorm_noaffine_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, int M, int C, float eps, cudaStream_t stream);

// Per-token FP8 quantization: BF16 [M, K] -> FP8 [M_pad, K] + F32 scale[M_pad] (zero-pads rows M..M_pad-1).
void launch_per_token_quant_fp8(
    const __nv_bfloat16* x,
    __nv_fp8_e4m3* q_out,
    float* scale_out,
    int M, int M_pad, int K,
    cudaStream_t stream);

// Fused LayerNorm(no-affine, eps=1e-6) + modulate(shift, scale) -> per-token FP8 [M_pad, C] + scale[M_pad].
void launch_fused_ln_mod_to_fp8(
    const __nv_bfloat16* x,
    const __nv_bfloat16* shift,
    const __nv_bfloat16* scale,
    __nv_fp8_e4m3* q_out,
    float* scale_out,
    int M, int M_pad, int C,
    float eps,
    cudaStream_t stream);

// Fused LayerNorm(no-affine, eps=1e-6) + modulate(shift, scale) -> BF16 [M, C] (for text stream).
void launch_fused_ln_mod_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* shift,
    const __nv_bfloat16* scale,
    __nv_bfloat16* out,
    int M, int C,
    float eps,
    cudaStream_t stream);

// out[6, C] = table[6, C] + vec[6, C]
void launch_modulate_add_bf16(
    const __nv_bfloat16* table,
    const __nv_bfloat16* vec,
    __nv_bfloat16* out,
    int C,
    cudaStream_t stream);

// Fused residual += y * gate[C]
void launch_fused_add_gate_bf16(
    __nv_bfloat16* residual,
    const __nv_bfloat16* y,
    const __nv_bfloat16* gate,
    int M, int C,
    cudaStream_t stream);

// Fused img QKV split [S, 3, H, 128] + per-head RMSNorm(128) + interleaved 3D+Role RoPE + optional KV cache write.
void launch_fused_split_qkv_rmsnorm_rope3d(
    const __nv_bfloat16* qkv,       // [S, 3, H, 128]
    const __nv_bfloat16* q_norm_w,  // [128]
    const __nv_bfloat16* k_norm_w,  // [128]
    const float* cos_tbl,           // [S, 128]
    const float* sin_tbl,           // [S, 128]
    __nv_bfloat16* q_out,           // [S, H, 128]
    __nv_bfloat16* k_out,           // [S, H, 128]
    __nv_bfloat16* v_out,           // [S, H, 128]
    __nv_bfloat16* kv_save_k,       // optional [S, H, 128]
    __nv_bfloat16* kv_save_v,       // optional [S, H, 128]
    bool save_pre_rope,
    int S, int H,
    float eps,
    cudaStream_t stream);

// Fused txt QKV split [S, 3, H, 128] + per-head RMSNorm(128) (no RoPE).
void launch_fused_split_qkv_rmsnorm_txt(
    const __nv_bfloat16* qkv,       // [S, 3, H, 128]
    const __nv_bfloat16* q_norm_w,  // [128]
    const __nv_bfloat16* k_norm_w,  // [128]
    __nv_bfloat16* q_out,           // [S, H, 128]
    __nv_bfloat16* k_out,           // [S, H, 128]
    __nv_bfloat16* v_out,           // [S, H, 128]
    int S, int H,
    float eps,
    cudaStream_t stream);

// Apply interleaved-pair 3D RoPE to cached K [S, H, 128] -> out [S, H, 128].
void launch_apply_rope3d_bf16(
    const __nv_bfloat16* x,
    const float* cos_tbl,  // [S, 128]
    const float* sin_tbl,  // [S, 128]
    __nv_bfloat16* out,
    int S, int H,
    cudaStream_t stream);

// Sinusoidal timestep embedding matching diffusers Timesteps(256, flip_sin_to_cos=True).
void launch_sinusoidal_t_emb(float timestep, __nv_bfloat16* out_256, cudaStream_t stream);

// FP32 Euler step: lat_f32[i] += float(pred_bf16[i]) * dt, and write lat_bf16[i] = bf16(lat_f32[i]).
void launch_euler_step_f32(
    float* lat_f32,
    const __nv_bfloat16* pred_bf16,
    __nv_bfloat16* lat_bf16_out,
    float dt,
    int64_t numel,
    cudaStream_t stream);

// Convert FP32 -> BF16
void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, int64_t numel, cudaStream_t stream);

// Transpose [C, T*H*W] <-> [T*H*W, C] (for JoyAI DiT img_in / proj_out with patch_size=(1,1,1))
void launch_transpose_2d_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int rows, int cols, cudaStream_t stream);

// Qwen2.5-VL M-RoPE (half-split rotate_half: [-x[D/2:], x[:D/2]]) for Q [S, H_q, 128] and K [S, H_k, 128].
void launch_qwen_mrope_bf16(
    __nv_bfloat16* q,          // [S, H_q, 128] in-place
    __nv_bfloat16* k,          // [S, H_k, 128] in-place
    const float* cos_tbl,      // [S, 64]
    const float* sin_tbl,      // [S, 64]
    int S, int H_q, int H_k, int D,
    cudaStream_t stream);

// Softmax row-wise on FP32 scores [rows, cols] -> BF16 [rows, cols] (with optional causal/window mask not needed for full tile).
void launch_softmax_f32_to_bf16(
    const float* scores_f32,
    __nv_bfloat16* probs_bf16,
    int rows, int cols,
    float scale,
    cudaStream_t stream);

}  // namespace joyai
