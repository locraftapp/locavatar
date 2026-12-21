#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace wearact {

// Persistent cuBLAS / cuBLASLt context with cached FP8 heuristic algorithms & workspace.
class BlasContext {
public:
    BlasContext();
    ~BlasContext();
    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;

    // FP8 E4M3 GEMM: Y[M_pad, N] (BF16) = X[M_pad, K] (FP8) @ W[N, K]^T (FP8) + bias[N] (optional BF16).
    // M_pad, N, K must be multiples of 16.
    void fp8_gemm(
        const __nv_fp8_e4m3* x_fp8,
        const float* x_scale,
        const __nv_fp8_e4m3* w_fp8,
        const float* w_scale,
        const __nv_bfloat16* bias,
        __nv_bfloat16* y_bf16,
        int M_pad,
        int N,
        int K,
        cudaStream_t stream);

    // BF16 GEMM: Y[M, N] (BF16) = X[M, K] (BF16) @ W[N, K]^T (BF16) + bias[N] (optional BF16).
    void bf16_gemm(
        const __nv_bfloat16* x,
        const __nv_bfloat16* w,
        const __nv_bfloat16* bias,
        __nv_bfloat16* y,
        int M,
        int N,
        int K,
        cudaStream_t stream);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Zero-transpose FlashAttention-2 (head_dim=128, BF16) on [S, H, 128] row-major tensors.
void launch_flash_attn_bf16_shd(
    const __nv_bfloat16* q,     // [S_q, H, 128]
    const __nv_bfloat16* k,     // [S_kv, H, 128]
    const __nv_bfloat16* v,     // [S_kv, H, 128]
    __nv_bfloat16* out,         // [S_q, H, 128]
    float* lse_buf,             // [H, S_q_rounded]
    int S_q,
    int S_kv,
    int H,
    cudaStream_t stream);

// Patchify [F, C=48, H_lat, W_lat] -> [F * (H_lat/2) * (W_lat/2), 192] matching Conv3d(kernel=(1,2,2), stride=(1,2,2)).
void launch_patchify_1x2x2(
    const __nv_bfloat16* latent,
    __nv_bfloat16* patches,
    int F, int C, int H_lat, int W_lat,
    cudaStream_t stream);

// Unpatchify head output [F * H_p * W_p, 192] -> [F, 48, H_lat, W_lat] AND compute x0 = xt - sigma * flow.
void launch_unpatchify_and_flow_to_x0(
    const __nv_bfloat16* head_out,
    const __nv_bfloat16* xt,
    __nv_bfloat16* x0_out,
    float sigma_t,
    int F, int C, int H_lat, int W_lat,
    cudaStream_t stream);

// FlowMatchScheduler::add_noise: out = (1 - sigma) * clean + sigma * noise.
void launch_add_noise(
    const __nv_bfloat16* clean,
    const __nv_bfloat16* noise,
    __nv_bfloat16* out,
    float sigma,
    int64_t numel,
    cudaStream_t stream);

// Add bias [N] to matrix [M, N] in-place.
void launch_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, int M, int N, cudaStream_t stream);

// SiLU in-place on BF16 tensor.
void launch_silu_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream);

// GELU(approximate='tanh') in-place on BF16 tensor.
void launch_gelu_tanh_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream);

// Quantize BF16 [M, K] -> FP8 E4M3 [M_pad, K] (16-aligned) + scalar FP32 scale_out.
void launch_quant_bf16_to_fp8_pad(
    const __nv_bfloat16* x,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int K,
    cudaStream_t stream);

// Fused LayerNorm(no-affine, eps=1e-6) + frame modulation (e0=shift, e1=scale) + BF16->FP8+Pad.
// e_frame has shape [num_frames, 6, C], block_mod has shape [6, C].
// slot_shift/slot_scale are 0/1 for norm1 or 3/4 for norm2.
void launch_fused_ln_mod_to_fp8(
    const __nv_bfloat16* x,
    const __nv_bfloat16* e_frame,
    const __nv_bfloat16* block_mod,
    __nv_bfloat16* tmp_bf16,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int frame_seqlen,
    int slot_shift, int slot_scale,
    cudaStream_t stream);

// Fused Residual-Gate (x += y * (e_frame[slot_gate] + block_mod[slot_gate])) + optional affine LayerNorm3 -> FP8+Pad.
void launch_fused_res_gate_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* y,
    const __nv_bfloat16* e_frame,
    const __nv_bfloat16* block_mod,
    int M, int C,
    int frame_seqlen,
    int slot_gate,
    cudaStream_t stream);

void launch_fused_res_gate_ln3_to_fp8(
    __nv_bfloat16* x,
    const __nv_bfloat16* y,
    const __nv_bfloat16* e_frame,
    const __nv_bfloat16* block_mod,
    const __nv_bfloat16* norm3_w,
    const __nv_bfloat16* norm3_b,
    __nv_bfloat16* tmp_bf16,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int frame_seqlen,
    int slot_gate,
    cudaStream_t stream);

// Fused x += y (plain residual) + LayerNorm(no-affine) + Mod(slot_shift, slot_scale) -> FP8+Pad.
void launch_fused_res_ln_mod_to_fp8(
    __nv_bfloat16* x,
    const __nv_bfloat16* y,
    const __nv_bfloat16* e_frame,
    const __nv_bfloat16* block_mod,
    __nv_bfloat16* tmp_bf16,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int frame_seqlen,
    int slot_shift, int slot_scale,
    cudaStream_t stream);

// Fused GELU(tanh) in-place + FP8+Pad quant (for FFN hidden [M, 14336]).
void launch_fused_gelu_to_fp8(
    __nv_bfloat16* x,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int K,
    cudaStream_t stream);

// Fused Split-QKV [S, 3*C] + full-C RMSNorm(q, k) + Real-RoPE(q, k) directly into q_out[S, C],
// k_attn[kv_offset..kv_offset+S-1, C], v_attn[kv_offset..kv_offset+S-1, C].
// If kv_raw_k != nullptr (commit pass), also writes un-RoPE'd post-norm k and v into kv_raw_k/kv_raw_v.
void launch_fused_split_qkv_rmsnorm_rope(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* norm_q_w,
    const __nv_bfloat16* norm_k_w,
    const float* cos_tbl,  // [S, 64]
    const float* sin_tbl,  // [S, 64]
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_attn_tail,
    __nv_bfloat16* v_attn_tail,
    __nv_bfloat16* kv_raw_k,  // optional
    __nv_bfloat16* kv_raw_v,  // optional
    int S, int C, int H,
    cudaStream_t stream);

// Apply Real-RoPE to cached K [S_cached, H, 128] -> out [S_cached, H, 128].
void launch_apply_rope_bf16(
    const __nv_bfloat16* x,
    const float* cos_tbl,  // [S, 64]
    const float* sin_tbl,  // [S, 64]
    __nv_bfloat16* out,
    int S, int H,
    cudaStream_t stream);

// Full-C RMSNorm on [S, C] in-place or out-of-place (for cross_attn.norm_q / cross_attn.norm_k).
void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int S, int C,
    cudaStream_t stream);

// Head LayerNorm(no-affine) + modulation [2, C]: e_head has shape [F, C], head_mod [2, C].
void launch_head_ln_mod_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* e_head,
    const __nv_bfloat16* head_mod,
    __nv_bfloat16* out,
    int M, int C,
    int frame_seqlen,
    cudaStream_t stream);

}  // namespace wearact
