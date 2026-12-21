#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace loxi {

inline int align16(int x) { return (x + 15) & ~15; }

class BlasContext {
public:
    BlasContext();
    ~BlasContext();
    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;

    // FP8 E4M3 GEMM with automatic sm_89/sm_120 epilogue fallback:
    // Y[M_pad, N] BF16 = (X_fp8[M_pad, K] * *x_scale) @ (W_fp8[N, K] * *w_scale)^T + bias[N]
    void fp8_gemm(
        const __nv_fp8_e4m3* x_fp8,
        const float* x_scale,
        const __nv_fp8_e4m3* w_fp8,
        const float* w_scale,
        const __nv_bfloat16* bias,
        __nv_bfloat16* y_bf16,
        int M_pad, int N, int K,
        cudaStream_t stream);

    // BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]
    void bf16_gemm(
        const __nv_bfloat16* x,
        const __nv_bfloat16* w,
        const __nv_bfloat16* bias,
        __nv_bfloat16* y,
        int M, int N, int K,
        cudaStream_t stream);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// FlashAttention-2 (head_dim=128 BF16, zero-transpose [S, H, 128] NHD layout)
void launch_flash_attn_bf16_shd(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    float* lse_buf,
    int S_q, int S_kv, int H,
    cudaStream_t stream);

// Pure C++/CUDA SageAttention (INT8 QK + INT8 PV, head_dim=128, zero-transpose [S, H, 128] NHD!)
struct SageWorkspace {
    int8_t* q8 = nullptr;
    int8_t* k8 = nullptr;
    int8_t* v8 = nullptr;
    float* q_scale = nullptr;
    float* k_scale = nullptr;
    float* v_scale = nullptr;
    uint32_t* v_amax_u32 = nullptr;
    int* anchors = nullptr;
    int cap_sq = 0;
    int cap_skv = 0;
    int cap_h = 0;

    void ensure(int H, int max_sq, int max_skv);
    void free_all();
    ~SageWorkspace() { free_all(); }
};

void launch_sage_attn_bf16_shd(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    SageWorkspace& ws,
    int S_q, int S_kv, int H,
    cudaStream_t stream);

// Patchify [C, F, H_lat, W_lat] -> [F * H_p * W_p, C * 4] (Wan2.1 Conv3d 1x2x2 weight layout)
void launch_patchify_1x2x2_cfhw(
    const __nv_bfloat16* latent_cfhw,
    __nv_bfloat16* patches,
    int C, int F, int H_lat, int W_lat,
    cudaStream_t stream);

// Unpatchify [F * H_p * W_p, 4 * C] (Head Linear layout: (q*2 + r)*C + c) -> [C, F, H_lat, W_lat]
void launch_unpatchify_1x2x2_cfhw(
    const __nv_bfloat16* head_out,
    __nv_bfloat16* latent_cfhw,
    int C, int F, int H_lat, int W_lat,
    cudaStream_t stream);

// Flow Euler step: x0 = lat - npred * sigma; out = (1 - sigma_next) * x0 + sigma_next * eps
void launch_flow_step_bf16(
    const __nv_bfloat16* lat,
    const __nv_bfloat16* npred,
    const __nv_bfloat16* eps,
    __nv_bfloat16* out,
    float sigma,
    float sigma_next,
    int64_t numel,
    cudaStream_t stream);

void launch_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, int M, int N, cudaStream_t stream);
void launch_silu_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream);
void launch_gelu_tanh_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream);

// Dynamic per-tensor BF16 -> FP8 E4M3 quantization + 16-align zero pad
void launch_quant_bf16_to_fp8_pad(
    const __nv_bfloat16* x,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int K,
    cudaStream_t stream);

// Single-step broadcast LayerNorm(no-affine) + Modulation(e[6, C] + block_mod[6, C]) -> FP8
void launch_fused_ln_mod_to_fp8(
    const __nv_bfloat16* x,
    const __nv_bfloat16* e6,          // [6, C]
    const __nv_bfloat16* block_mod,   // [6, C]
    __nv_bfloat16* tmp_bf16,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int slot_shift, int slot_scale,
    cudaStream_t stream);

void launch_fused_res_gate_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* y,
    const __nv_bfloat16* e6,
    const __nv_bfloat16* block_mod,
    int M, int C,
    int slot_gate,
    cudaStream_t stream);

void launch_fused_res_gate_ln3_to_fp8(
    __nv_bfloat16* x,
    const __nv_bfloat16* y,
    const __nv_bfloat16* e6,
    const __nv_bfloat16* block_mod,
    const __nv_bfloat16* norm3_w,
    const __nv_bfloat16* norm3_b,
    __nv_bfloat16* tmp_bf16,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int slot_gate,
    cudaStream_t stream);

void launch_fused_res_ln_mod_to_fp8(
    __nv_bfloat16* x,
    const __nv_bfloat16* y,
    const __nv_bfloat16* e6,
    const __nv_bfloat16* block_mod,
    __nv_bfloat16* tmp_bf16,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int C,
    int slot_shift, int slot_scale,
    cudaStream_t stream);

void launch_fused_gelu_to_fp8(
    __nv_bfloat16* x,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32_buf,
    float* scale_out,
    int M, int M_pad, int K,
    cudaStream_t stream);

// Split fused QKV [S, 3*C] -> q_roped [S, C], k_raw [S, C], v_raw [S, C] (RMSNorm on Q & K; RoPE on Q!)
void launch_fused_split_qkv_rmsnorm_qrope(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* norm_q_w,
    const __nv_bfloat16* norm_k_w,
    const float* cos_q,
    const float* sin_q,
    __nv_bfloat16* q_roped_out,
    __nv_bfloat16* k_raw_out,
    __nv_bfloat16* v_raw_out,
    int S, int C,
    cudaStream_t stream);

// Apply complex RoPE [S, 64] to [S, H, 128]
void launch_apply_rope_bf16(
    const __nv_bfloat16* x,
    const float* cos_tbl,
    const float* sin_tbl,
    __nv_bfloat16* out,
    int S, int H,
    cudaStream_t stream);

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int S, int C,
    cudaStream_t stream);

void launch_head_ln_mod_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* e_head,   // [C]
    const __nv_bfloat16* head_mod, // [2, C]
    __nv_bfloat16* out,
    int M, int C,
    cudaStream_t stream);

// Exact lossless compressed Cross-Attention (K_len <= 64, last token carries pad_logw = ln(pad_count))
// Fuses RMSNorm(ca_q) + Exact CrossAttn + FP8 Absmax+Quant into a single L1-resident pass!
void launch_fused_rmsnorm_compact_ca_to_fp8(
    const __nv_bfloat16* q_raw,       // [S_q, 1536]
    const __nv_bfloat16* norm_q_w,    // [1536]
    const __nv_bfloat16* k_hnd,       // [12, K_len, 128]
    const __nv_bfloat16* v_hnd,       // [12, K_len, 128]
    __nv_bfloat16* attn_out_bf16,     // [S_q, 1536]
    __nv_fp8_e4m3* q_out_fp8,         // [S_pad, 1536]
    uint32_t* amax_u32_buf,
    float* scale_out,
    int S_q, int S_pad, int K_len, float pad_logw,
    cudaStream_t stream);

// Fused steady-state (start_idx == 6, S_kv = 8*FL) zero-double-copy KV shift + sink select + RoPE!
void launch_fused_kv_update_rope_steady_c1536(
    __nv_bfloat16* sk,                // [8*FL, 1536]
    __nv_bfloat16* sv,                // [8*FL, 1536]
    const __nv_bfloat16* sink_k,      // [2*FL, 1536] (pre-RoPEd)
    const __nv_bfloat16* sink_v,      // [2*FL, 1536]
    const __nv_bfloat16* k_raw,       // [2*FL, 1536]
    const __nv_bfloat16* v_raw,       // [2*FL, 1536]
    const float* cos_k,               // [8*FL, 64]
    const float* sin_k,               // [8*FL, 64]
    __nv_bfloat16* k_roped_out,       // [8*FL, 1536]
    int frame_len,
    bool is_even,
    cudaStream_t stream);

}  // namespace loxi
