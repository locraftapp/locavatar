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

// Pre-pack weights in-place (via reusable scratch) into K64-major layout and transpose scales to [K/G, N]:
//   INT8: [N, K] -> [K/64, N, 64] (contiguous 128-byte loads per BN tile), S_f32 [N, K/G] -> [K/G, N]
//   INT4: [N, K/2] -> [K/64, N, 32] (contiguous 128-byte loads per BN tile), S_f16 [N, K/128] -> [K/128, N]
void pack_i8_k64_inplace(void* w_i8, void* s_f32, int N, int K, int group_size);
void pack_u4_k64_inplace(void* w_u4, void* s_f16, int N, int K);
// Re-quantize INT8 [N, K] + FP32 scale [N, K/G] -> K128-packed INT4 [K/128, N, 64B] + transposed FP16 scale [K/128, N].
void requant_i8_to_u4_k128(const void* w_i8, const void* s_f32, void* dst_u4_k128, void* dst_s_f16_t,
                           int N, int K, int group_size);

// Native gfx1151 iu8 WMMA GEMMs consuming K64-packed weights and [K/G, N] transposed scales:
//   W8A8: dynamic per-group INT8 activation quantization + native iu8 WMMA (falls back to kpar for M <= 32).
//   W4A8: dynamic per-group INT8 activation quantization + in-register INT4->INT8 SWAR + native iu8 WMMA.
//   W8A8 SwiGLU: fused SwiGLU + per-group INT8 activation quantization (zero intermediate BF16 tensor).
void w8a8_packed_gemm(const void* a_bf16, const void* w_i8_packed, const void* s_f32_t,
                      const void* bias_bf16, void* c_bf16, int M, int N, int K, int group_size);
void w8a8_packed_rms_gemm(const void* a_bf16, const void* rms_scale_f32, int prefix, int start,
                          const void* w_i8_packed, const void* s_f32_t,
                          const void* bias_bf16, void* c_bf16, int M, int N, int K, int group_size);
void w8a8_packed_swiglu_gemm(const void* a_2k_bf16, const void* w_i8_packed, const void* s_f32_t,
                             const void* bias_bf16, void* c_bf16, int M, int N, int K, int group_size);
void w4a8_packed_gemm(const void* a_bf16, const void* w_u4_packed, const void* s_f16_t,
                      const void* bias_bf16, void* c_bf16, int M, int N, int K);
void w4a8_packed_swiglu_gemm(const void* a_2k_bf16, const void* w_u4_packed, const void* s_f16_t,
                             const void* bias_bf16, void* c_bf16, int M, int N, int K);

// FP16 WMMA GEMM with optional fused Bias + LeakyReLU:
// C[M, N] = lrelu(A[M, K] * B[N, K]^T + bias[N], slope) (all FP16, FP32 accumulation).
void fp16_gemm_nt(const void* a_fp16, const void* b_fp16, const void* bias_fp16,
                  void* c_fp16, int M, int N, int K, bool apply_lrelu = false, float slope = 0.1f);

// FP16 WMMA fused pair for NanoVSR 1x1 merge:
// Out[M, N] = A[M, K] * W0[N, K]^T + B[M, K] * W1[N, K]^T + bias[N]
void fp16_addmm_pair_nt(const void* a_fp16, const void* w0_nk_fp16,
                        const void* b_fp16, const void* w1_nk_fp16,
                        const void* bias_fp16, void* out_fp16, int M, int N, int K);

// Pack 48->48 3x3 FP16 conv weights [48, 9, 48] -> [9, 3, 48, 16] in-place for 100% coalesced Half16 loads!
void pack_conv3x3_fp16_48to48_inplace(void* w_fp16);

// Direct 3x3 pad=1 FP16 WMMA Conv2D (zero im2col DRAM traffic!) for NanoVSR:
// x: [B, H, W, Cin] FP16, w: [Cout, 3, 3, Cin] FP16, bias: [Cout] FP16 (optional), out: [B, H, W, Cout] FP16.
// Supports Cin in {3, 16, 32, 48, 64} or any Cin % 32 == 0. Returns true if handled.
bool direct_conv3x3_fp16_nhwc(const void* x_fp16, const void* w_ohwi_fp16, const void* bias_fp16,
                              void* out_fp16, int B, int H, int W, int Cin, int Cout,
                              bool apply_lrelu = false, float slope = 0.1f, bool packed_w = false);

// Fused NanoVSR 2x final stage: Direct 3x3 FP16 Conv2D (Cin=128 -> Cout=3) + bilinear skip -> FP32 NCHW.
// Eliminates intermediate [H*2, W*2, 3] FP16 buffer and 75% wasted output-channel WMMAs.
void direct_conv3x3_fp16_128to3_finalize_2x(const void* x_fp16, const void* w_ohwi_fp16, const void* bias_fp16,
                                            const void* in_nchw_fp16, float* out_nchw_fp32,
                                            int in_h, int in_w);

// Pre-pack 3x3 or 3x3x3 BF16 conv weights [Cout, Kt, 3, 3, Cin] -> [Kt*9, Cin/32, Cout, 32] in-place
// for 100% coalesced 4 KB weight bursts in direct_conv3d_bf16_ndhwc (requires Cin >= 32 && Cin % 32 == 0).
void pack_conv3d_bf16_ck32_inplace(void* w_bf16, int Cout, int Kt, int Cin);

// Direct 3x3x3 or 1x3x3 (pad_h=1, pad_w=1, pad_t in {0, 1}) BF16 WMMA Conv3D/Conv2D (zero im2col DRAM traffic!)
// x: [N, Tin, H, W, Cin] BF16, w: [Cout, Kt, 3, 3, Cin] (or packed [Kt*9, Cin/32, Cout, 32]), bias: [Cout] BF16 (optional)
// out: [N, Tout, H, W, Cout] BF16 where Tout = Tin + 2*pad_t - Kt + 1. Requires Kt in {1, 3} and Cin % 32 == 0.
bool direct_conv3d_bf16_ndhwc(const void* x_bf16, const void* w_othwi_bf16, const void* bias_bf16,
                              void* out_bf16, int N, int Tin, int H, int W, int Cin, int Cout, int Kt,
                              bool packed_w = false, int pad_t = 0);

// BF16 WMMA FlashAttention for head_dim == 128, rectangular Q != K.
// q: [H, Q, 128] BF16, k: [H, K, 128] BF16, v: [H, K, 128] BF16
// out: [Q, H * 128] BF16 (written directly in token-major [Q, H, 128] layout!).
void flash_attn_bf16_h128(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                          void* out_bf16, int H, int Q, int K);

} // namespace h3::hip::wmma
