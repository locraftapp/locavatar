#pragma once

#include "hip_compat.h"

#include <cstdint>

namespace loxi {

inline int align16(int x) { return (x + 15) & ~15; }

class BlasContext {
public:
    BlasContext();
    ~BlasContext();
    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;

    // FP8 E4M3 GEMM: Y[M_pad, N] BF16 = (X_fp8[M_pad, K] * *x_scale) @ (W_fp8[N, K] * *w_scale)^T + bias[N]
    void fp8_gemm(
        const fp8_e4m3_t* x_fp8,
        const float* x_scale,
        const fp8_e4m3_t* w_fp8,
        const float* w_scale,
        const bf16_t* bias,
        bf16_t* y_bf16,
        int M_pad, int N, int K,
        hipStream_t stream);

    // BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (supports arbitrary M, N, K)
    void bf16_gemm(
        const bf16_t* x,
        const bf16_t* w,
        const bf16_t* bias,
        bf16_t* y,
        int M, int N, int K,
        hipStream_t stream);

    // BF16 GEMM with FP32 output: Y[M, N] FP32 = X[M, K] @ W[N, K]^T
    void bf16_gemm_f32out(
        const bf16_t* x,
        const bf16_t* w,
        float* y_f32,
        int M, int N, int K,
        hipStream_t stream);
};

// Zero-transpose FlashAttention-2 (head_dim=128 BF16, [S, H, 128] NHD layout)
void launch_flash_attn_bf16_shd(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* lse_buf,
    int S_q, int S_kv, int H,
    hipStream_t stream);

// Patchify [C, F, H_lat, W_lat] -> [F * H_p * W_p, C * 4]
void launch_patchify_1x2x2_cfhw(
    const bf16_t* latent_cfhw,
    bf16_t* patches,
    int C, int F, int H_lat, int W_lat,
    hipStream_t stream);

// Unpatchify [F * H_p * W_p, 4 * C] -> [C, F, H_lat, W_lat]
void launch_unpatchify_1x2x2_cfhw(
    const bf16_t* head_out,
    bf16_t* latent_cfhw,
    int C, int F, int H_lat, int W_lat,
    hipStream_t stream);

// Flow Euler step: x0 = lat - npred * sigma; out = (1 - sigma_next) * x0 + sigma_next * eps
void launch_flow_step_bf16(
    const bf16_t* lat,
    const bf16_t* npred,
    const bf16_t* eps,
    bf16_t* out,
    float sigma,
    float sigma_next,
    int64_t numel,
    hipStream_t stream);

void launch_add_bias_bf16(bf16_t* x, const bf16_t* bias, int M, int N, hipStream_t stream);
void launch_silu_inplace_bf16(bf16_t* x, int64_t numel, hipStream_t stream);
void launch_gelu_tanh_inplace_bf16(bf16_t* x, int64_t numel, hipStream_t stream);

void launch_quant_bf16_to_fp8_pad(
    const bf16_t* x,
    fp8_e4m3_t* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int K,
    hipStream_t stream);

void launch_fused_ln_mod_to_fp8(
    const bf16_t* x,
    const bf16_t* e6,
    const bf16_t* block_mod,
    bf16_t* tmp_bf16,
    fp8_e4m3_t* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int slot_shift, int slot_scale,
    hipStream_t stream);

void launch_fused_res_gate_bf16(
    bf16_t* x,
    const bf16_t* y,
    const bf16_t* e6,
    const bf16_t* block_mod,
    int M, int C,
    int slot_gate,
    hipStream_t stream);

void launch_fused_res_gate_ln3_to_fp8(
    bf16_t* x,
    const bf16_t* y,
    const bf16_t* e6,
    const bf16_t* block_mod,
    const bf16_t* norm3_w,
    const bf16_t* norm3_b,
    bf16_t* tmp_bf16,
    fp8_e4m3_t* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int slot_gate,
    hipStream_t stream);

void launch_fused_res_ln_mod_to_fp8(
    bf16_t* x,
    const bf16_t* y,
    const bf16_t* e6,
    const bf16_t* block_mod,
    bf16_t* tmp_bf16,
    fp8_e4m3_t* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int slot_shift, int slot_scale,
    hipStream_t stream);

void launch_fused_gelu_to_fp8(
    bf16_t* x,
    fp8_e4m3_t* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int K,
    hipStream_t stream);

void launch_fused_split_qkv_rmsnorm_qrope(
    const bf16_t* qkv,
    const bf16_t* norm_q_w,
    const bf16_t* norm_k_w,
    const float* cos_q,
    const float* sin_q,
    bf16_t* q_roped_out,
    bf16_t* k_raw_out,
    bf16_t* v_raw_out,
    int S, int C,
    hipStream_t stream);

void launch_apply_rope_bf16(
    const bf16_t* x,
    const float* cos_tbl,
    const float* sin_tbl,
    bf16_t* out,
    int S, int H,
    hipStream_t stream);

void launch_rmsnorm_bf16(
    const bf16_t* x,
    const bf16_t* w,
    bf16_t* out,
    int S, int C,
    hipStream_t stream);

void launch_head_ln_mod_bf16(
    const bf16_t* x,
    const bf16_t* e_head,
    const bf16_t* head_mod,
    bf16_t* out,
    int M, int C,
    hipStream_t stream);

void launch_fused_rmsnorm_compact_ca_to_fp8(
    const bf16_t* q_raw,
    const bf16_t* norm_q_w,
    const bf16_t* k_hnd,
    const bf16_t* v_hnd,
    bf16_t* attn_out_bf16,
    fp8_e4m3_t* q_out_fp8,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int S_q, int S_pad, int K_len, float pad_logw,
    hipStream_t stream);

void launch_fused_kv_update_rope_steady_c1536(
    bf16_t* sk,
    bf16_t* sv,
    const bf16_t* sink_k,
    const bf16_t* sink_v,
    const bf16_t* k_raw,
    const bf16_t* v_raw,
    const float* cos_k,
    const float* sin_k,
    bf16_t* k_roped_out,
    int frame_len,
    bool is_even,
    hipStream_t stream);

}  // namespace loxi
