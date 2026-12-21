#pragma once

#include "hip_compat.h"

#include <cstdint>

namespace wearact {

// Persistent HIP GEMM context (custom gfx1151 BF16/FP8 WMMA — zero slow rocBLAS fallback).
class BlasContext {
public:
    BlasContext();
    ~BlasContext();
    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;

    // FP8 E4M3 GEMM: Y[M_pad, N] (BF16) = (X[M_pad, K] * *x_scale) @ (W[N, K] * *w_scale)^T + bias[N] (optional BF16).
    void fp8_gemm(
        const fp8_e4m3_t* x_fp8,
        const float* x_scale,
        const fp8_e4m3_t* w_fp8,
        const float* w_scale,
        const bf16_t* bias,
        bf16_t* y_bf16,
        int M_pad,
        int N,
        int K,
        hipStream_t stream);

    // BF16 GEMM: Y[M, N] (BF16) = X[M, K] (BF16) @ W[N, K]^T (BF16) + bias[N] (optional BF16).
    // Supports arbitrary M, N, K (including VAE Cin=12 / K=108 / K=324).
    void bf16_gemm(
        const bf16_t* x,
        const bf16_t* w,
        const bf16_t* bias,
        bf16_t* y,
        int M,
        int N,
        int K,
        hipStream_t stream);

    // BF16 GEMM with FP32 output: Y[M, N] (FP32) = X[M, K] (BF16) @ W[N, K]^T (BF16).
    void bf16_gemm_f32out(
        const bf16_t* x,
        const bf16_t* w,
        float* y_f32,
        int M,
        int N,
        int K,
        hipStream_t stream);
};

// Zero-transpose FlashAttention-2 (head_dim=128, BF16) on [S, H, 128] row-major tensors.
void launch_flash_attn_bf16_shd(
    const bf16_t* q,     // [S_q, H, 128]
    const bf16_t* k,     // [S_kv, H, 128]
    const bf16_t* v,     // [S_kv, H, 128]
    bf16_t* out,         // [S_q, H, 128]
    float* lse_buf,      // unused on AMD (kept for API parity)
    int S_q,
    int S_kv,
    int H,
    hipStream_t stream);

// Patchify [F, C=48, H_lat, W_lat] -> [F * (H_lat/2) * (W_lat/2), 192] matching Conv3d(kernel=(1,2,2), stride=(1,2,2)).
void launch_patchify_1x2x2(
    const bf16_t* latent,
    bf16_t* patches,
    int F, int C, int H_lat, int W_lat,
    hipStream_t stream);

// Unpatchify head output [F * H_p * W_p, 192] -> [F, 48, H_lat, W_lat] AND compute x0 = xt - sigma * flow.
void launch_unpatchify_and_flow_to_x0(
    const bf16_t* head_out,
    const bf16_t* xt,
    bf16_t* x0_out,
    float sigma_t,
    int F, int C, int H_lat, int W_lat,
    hipStream_t stream);

// FlowMatchScheduler::add_noise: out = (1 - sigma) * clean + sigma * noise.
void launch_add_noise(
    const bf16_t* clean,
    const bf16_t* noise,
    bf16_t* out,
    float sigma,
    int64_t numel,
    hipStream_t stream);

// Add bias [N] to matrix [M, N] in-place.
void launch_add_bias_bf16(bf16_t* x, const bf16_t* bias, int M, int N, hipStream_t stream);

// SiLU in-place on BF16 tensor.
void launch_silu_inplace_bf16(bf16_t* x, int64_t numel, hipStream_t stream);

// GELU(approximate='tanh') in-place on BF16 tensor.
void launch_gelu_tanh_inplace_bf16(bf16_t* x, int64_t numel, hipStream_t stream);

// Quantize BF16 [M, K] -> FP8 E4M3 [M_pad, K] (16-aligned) + scalar FP32 scale_out.
void launch_quant_bf16_to_fp8_pad(
    const bf16_t* x,
    fp8_e4m3_t* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int K,
    hipStream_t stream);

// Fused LayerNorm(no-affine, eps=1e-6) + frame modulation (e0=shift, e1=scale) + BF16->FP8+Pad.
void launch_fused_ln_mod_to_fp8(
    const bf16_t* x,
    const bf16_t* e_frame,
    const bf16_t* block_mod,
    bf16_t* tmp_bf16,
    fp8_e4m3_t* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int frame_seqlen,
    int slot_shift, int slot_scale,
    hipStream_t stream);

// Fused Residual-Gate (x += y * (e_frame[slot_gate] + block_mod[slot_gate])).
void launch_fused_res_gate_bf16(
    bf16_t* x,
    const bf16_t* y,
    const bf16_t* e_frame,
    const bf16_t* block_mod,
    int M, int C,
    int frame_seqlen,
    int slot_gate,
    hipStream_t stream);

void launch_fused_res_gate_ln3_to_fp8(
    bf16_t* x,
    const bf16_t* y,
    const bf16_t* e_frame,
    const bf16_t* block_mod,
    const bf16_t* norm3_w,
    const bf16_t* norm3_b,
    bf16_t* tmp_bf16,
    fp8_e4m3_t* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int frame_seqlen,
    int slot_gate,
    hipStream_t stream);

// Fused x += y (plain residual) + LayerNorm(no-affine) + Mod(slot_shift, slot_scale) -> FP8+Pad.
void launch_fused_res_ln_mod_to_fp8(
    bf16_t* x,
    const bf16_t* y,
    const bf16_t* e_frame,
    const bf16_t* block_mod,
    bf16_t* tmp_bf16,
    fp8_e4m3_t* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int frame_seqlen,
    int slot_shift, int slot_scale,
    hipStream_t stream);

// Fused GELU(tanh) in-place + FP8+Pad quant (for FFN hidden [M, 14336]).
void launch_fused_gelu_to_fp8(
    bf16_t* x,
    fp8_e4m3_t* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int K,
    hipStream_t stream);

// Fused Split-QKV [S, 3*C] + full-C RMSNorm(q, k) + Real-RoPE(q, k).
void launch_fused_split_qkv_rmsnorm_rope(
    const bf16_t* qkv,
    const bf16_t* norm_q_w,
    const bf16_t* norm_k_w,
    const float* cos_tbl,  // [S, 64]
    const float* sin_tbl,  // [S, 64]
    bf16_t* q_out,
    bf16_t* k_attn_tail,
    bf16_t* v_attn_tail,
    bf16_t* kv_raw_k,  // optional
    bf16_t* kv_raw_v,  // optional
    int S, int C, int H,
    hipStream_t stream);

// Apply Real-RoPE to cached K [S_cached, H, 128] -> out [S_cached, H, 128].
void launch_apply_rope_bf16(
    const bf16_t* x,
    const float* cos_tbl,  // [S, 64]
    const float* sin_tbl,  // [S, 64]
    bf16_t* out,
    int S, int H,
    hipStream_t stream);

// Full-C RMSNorm on [S, C].
void launch_rmsnorm_bf16(
    const bf16_t* x,
    const bf16_t* w,
    bf16_t* out,
    int S, int C,
    hipStream_t stream);

// Head LayerNorm(no-affine) + modulation [2, C].
void launch_head_ln_mod_bf16(
    const bf16_t* x,
    const bf16_t* e_head,
    const bf16_t* head_mod,
    bf16_t* out,
    int M, int C,
    int frame_seqlen,
    hipStream_t stream);

}  // namespace wearact
