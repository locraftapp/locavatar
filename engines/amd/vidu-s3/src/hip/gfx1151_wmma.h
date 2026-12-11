#pragma once

#include <cstdint>

namespace h3::hip::wmma {

// Returns true when running on gfx1151 (RDNA 3.5 with native WMMA).
bool supported();

// BF16 WMMA GEMM: C[M, N] = A[M, K] * B[N, K]^T + bias[N] (all BF16, FP32 accumulation).
// Supports any M, N, K >= 16 (uses fast uint4 vectorized path when K % 32 == 0).
void bf16_gemm_nt(const void* a_bf16, const void* b_bf16, const void* bias_bf16,
                  void* c_bf16, int M, int N, int K);

// Fused W4A16 BF16 WMMA: C[M, N] = A[M, K] * dequant(W_u4[N, K/2], S_fp16[N, K/128])^T + bias[N].
// Requires K % 128 == 0. Zero intermediate DRAM buffer!
void w4a16_bf16_gemm(const void* a_bf16, const void* w_u4, const void* s_fp16,
                     const void* bias_bf16, void* c_bf16, int M, int N, int K);

// Fused W8A16 BF16 WMMA: C[M, N] = A[M, K] * dequant(W_i8[N, K], S_fp32[N, K/G])^T + bias[N].
// Requires G == 64 or G == 128 and K % G == 0. Zero intermediate DRAM buffer!
void w8a16_bf16_gemm(const void* a_bf16, const void* w_i8, const void* s_fp32,
                     const void* bias_bf16, void* c_bf16, int M, int N, int K, int group_size);

// FP16 WMMA GEMM with optional fused Bias + LeakyReLU:
// C[M, N] = lrelu(A[M, K] * B[N, K]^T + bias[N], slope) (all FP16, FP32 accumulation).
void fp16_gemm_nt(const void* a_fp16, const void* b_fp16, const void* bias_fp16,
                  void* c_fp16, int M, int N, int K, bool apply_lrelu = false, float slope = 0.1f);

// FP16 WMMA fused pair for NanoVSR 1x1 merge:
// Out[M, N] = A[M, K] * W0[N, K]^T + B[M, K] * W1[N, K]^T + bias[N]
void fp16_addmm_pair_nt(const void* a_fp16, const void* w0_nk_fp16,
                        const void* b_fp16, const void* w1_nk_fp16,
                        const void* bias_fp16, void* out_fp16, int M, int N, int K);

// Direct 3x3 pad=1 FP16 WMMA Conv2D (zero im2col DRAM traffic!) for NanoVSR:
// x: [B, H, W, Cin] FP16, w: [Cout, 3, 3, Cin] FP16, bias: [Cout] FP16 (optional), out: [B, H, W, Cout] FP16.
// Requires Cin in {16, 32, 48, 64}. Returns true if handled.
bool direct_conv3x3_fp16_nhwc(const void* x_fp16, const void* w_ohwi_fp16, const void* bias_fp16,
                              void* out_fp16, int B, int H, int W, int Cin, int Cout,
                              bool apply_lrelu = false, float slope = 0.1f);

// BF16 WMMA FlashAttention for head_dim == 128, rectangular Q != K.
// q: [H, Q, 128] BF16, k: [H, K, 128] BF16, v: [H, K, 128] BF16
// out: [Q, H * 128] BF16 (written directly in token-major [Q, H, 128] layout!).
void flash_attn_bf16_h128(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                          void* out_bf16, int H, int Q, int K);

} // namespace h3::hip::wmma
