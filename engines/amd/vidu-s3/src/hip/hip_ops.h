#pragma once

#include "core/tensor.h"
#include <cstdint>
#include <vector>

namespace h3::hip {

// ---- Linear / GEMM ----
// input: [M, K], weight: [N, K], optional bias: [N] -> [M, N]
Tensor bf16_linear(const Tensor& input, const Tensor& weight, const Tensor& bias = {});
void bf16_linear_raw(const void* input, const void* weight, const void* bias,
                     void* output, int M, int N, int K);
Tensor fp16_linear(const Tensor& input, const Tensor& weight, const Tensor& bias = {});
Tensor fp32_linear(const Tensor& input, const Tensor& weight, const Tensor& bias = {});

// NanoVSR 1x1 fusion: out[M, N] = a[M, K] * w0_t[K, N] + b[M, K] * w1_t[K, N] + bias[N] (FP16)
void fp16_addmm_pair(const Tensor& a, const Tensor& w0_t, const Tensor& b, const Tensor& w1_t,
                     const Tensor& bias, Tensor& out);

// ---- SDPA (Q-chunked hipBLAS batched GEMM + FP32 masked softmax) ----
// q: [B, H, Q, D], k: [B, H_kv, K, D], v: [B, H_kv, K, D] (all BF16 contiguous)
// optional key_mask: [B, K] BOOL/UINT8 (1 = attend, 0 = mask out)
// scale <= 0 uses 1/sqrt(D).
// Returns [B, H, Q, D] BF16.
Tensor sdpa_bf16(const Tensor& q, const Tensor& k, const Tensor& v,
                 float scale = 0.f, const Tensor& key_mask = {});

// Convenience for [H, Q, D] (B=1) returning [Q, H*D] BF16 (matching flash_attention_rect_bf16_output).
Tensor sdpa_rect_bf16_to_tokens(const Tensor& q, const Tensor& k, const Tensor& v);

// ---- Convolutions (bounded im2col + hipBLAS) ----
// FP32 NCHW Conv1D (DAC): x [N, Cin, L], w [Cout, Cin, K], optional bias [Cout]
Tensor conv1d_fp32(const Tensor& x, const Tensor& w, const Tensor& bias,
                   int stride, int padding, int dilation);

// BF16 NCHW Conv1D with groups (Wav2Vec2): x [N, Cin, L], w [Cout, Cin/groups, K], optional bias [Cout]
Tensor conv1d_bf16(const Tensor& x, const Tensor& w, const Tensor& bias,
                   int stride, int padding, int dilation, int groups = 1);

// FP32 NCHW Conv2D (LatentUpscaler): x [N, Cin, H, W], w [Cout, Cin, Kh, Kw], optional bias [Cout]
Tensor conv2d_fp32_nchw(const Tensor& x, const Tensor& w, const Tensor& bias, int stride, int pad);

// FP32 NCDHW Conv3D (LatentUpscaler): x [N, Cin, T, H, W], w [Cout, Cin, Kt, Kh, Kw], optional bias [Cout]
Tensor conv3d_fp32_ncdhw(const Tensor& x, const Tensor& w, const Tensor& bias, int pad = 1);

// BF16 NHWC Conv2D (Wan2.2 / LightVAE): x [N, H, W, Cin], w_nhwc [Cout, Kh, Kw, Cin], optional bias [Cout]
Tensor conv2d_bf16_nhwc(const Tensor& x, const Tensor& w_nhwc, const Tensor& bias,
                        int stride, int pad_top, int pad_bottom, int pad_left, int pad_right,
                        bool packed_w = false);

// BF16 NDHWC Conv3D (Wan2.2 / LightVAE / LatentUpscaler): x [N, T, H, W, Cin], w_ndhwc [Cout, Kt, Kh, Kw, Cin], optional bias [Cout]
Tensor conv3d_bf16_ndhwc(const Tensor& x, const Tensor& w_ndhwc, const Tensor& bias,
                         int pad_t, int pad_h, int pad_w, bool packed_w = false);

// FP16 NHWC Conv2D with optional fused LeakyReLU (NanoVSR):
// x [N, H, W, Cin], w_nhwc [Cout, Kh, Kw, Cin], bias [Cout], out [N, H, W, Cout]
void conv2d_fp16_nhwc_into(const Tensor& x, const Tensor& w_nhwc, const Tensor& bias,
                           Tensor& out, int pad, bool apply_lrelu = false, float slope = 0.1f,
                           bool packed_w = false);
Tensor conv2d_fp16_nhwc(const Tensor& x, const Tensor& w_nhwc, const Tensor& bias,
                        int pad, bool apply_lrelu = false, float slope = 0.1f,
                        bool packed_w = false);

// ---- Norms, Activations & Elementwise ----
Tensor add_fp32(const Tensor& a, const Tensor& b);
Tensor add_bf16(const Tensor& a, const Tensor& b);
void add_inplace_bf16(Tensor& dst, const Tensor& src);
void add_fp16_into(const Tensor& a, const Tensor& b, Tensor& out);

Tensor cast_fp32_to_bf16(const Tensor& x);
Tensor cast_bf16_to_fp32(const Tensor& x);
Tensor cast_fp32_to_fp16(const Tensor& x);
Tensor cast_fp16_to_fp32(const Tensor& x);
Tensor cast_fp16_to_bf16(const Tensor& x);

// T5Gemma / Wav2Vec2 ops
Tensor rms_norm_bf16(const Tensor& x, const Tensor& weight, float eps);
Tensor layer_norm_bf16(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps);
// GroupNorm on [N, C, L] BF16 with groups == C (Wav2Vec2 layer 0)
Tensor group_norm_ncl_bf16(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps);
Tensor gelu_erf_bf16(const Tensor& x);
Tensor gelu_tanh_mul_bf16(const Tensor& gate, const Tensor& up);
Tensor embedding_scale_bf16(const Tensor& table, const Tensor& ids_i64, float scale);
Tensor t5_rotary_bf16(const Tensor& x, const Tensor& cos_bf16, const Tensor& sin_bf16);
Tensor transpose_0123_to_0213_bf16(const Tensor& x); // [B, D1, D2, D3] -> [B, D2, D1, D3]
Tensor transpose_ncl_to_nlc_bf16(const Tensor& x);   // [B, C, L] -> [B, L, C]
Tensor transpose_nlc_to_ncl_bf16(const Tensor& x);   // [B, L, C] -> [B, C, L]
Tensor weight_norm_dim2_bf16(const Tensor& weight_v, const Tensor& weight_g);
Tensor slice_dim2_bf16(const Tensor& x, int64_t start, int64_t len); // [B, C, L] -> [B, C, len]
Tensor slice_dim1_bf16(const Tensor& x, int64_t start, int64_t len); // [B, L, C] -> [B, len, C]

// DAC & LatentUpscaler ops
Tensor snake1d_fp32(const Tensor& x, const Tensor& alpha);
Tensor volume_groupnorm_silu_fp32(const Tensor& x, const Tensor& weight, const Tensor& bias,
                                  const Tensor& residual = {});

// Video VAE helpers
Tensor transpose_weight_oihw_to_ohwi(const Tensor& w);
Tensor transpose_weight_oithw_to_othwi(const Tensor& w);
Tensor vae_encode_patchify_bf16_ndhwc(const Tensor& pixels_fp32_ncthw);
Tensor vae_encode_shortcut_bf16_ndhwc(const Tensor& input_ndhwc, int out_channels, int spatial, int temporal);
Tensor vae_encode_finish_ndhwc_to_ncthw_fp32(const Tensor& x_ndhwc, const Tensor& mean_bf16,
                                             const Tensor& inv_std_bf16, int out_channels);
Tensor vae_decode_prep_ncthw_to_ndhwc_bf16(const Tensor& latent, const Tensor& mean_bf16,
                                           const Tensor& std_bf16);
Tensor upsample_nearest_2x_nhwc_bf16(const Tensor& x_nhwc);
// Split [F, S, 3*C] BF16 -> Q, K, V each [F, 1, S, C] BF16
void split_qkv_nhwc_bf16(const Tensor& qkv, Tensor& q, Tensor& k, Tensor& v);

// NanoVSR & media helpers
// Convert FP32 NCHW [-1, 1] -> FP16 NCHW [0, 1] and FP16 NHWC [0, 1]
void nanovsr_prep_input(const Tensor& frames_fp32_nchw, Tensor& out_nchw_fp16, Tensor& out_nhwc_fp16);
// NanoVSR 4x finalize: add bilinear 4x of in_nchw_fp16 to conv_nhwc_fp16 and map [0,1]->[-1,1] FP32 NCHW
void nanovsr_finalize_4x_fp16_to_fp32_nchw(const Tensor& conv_nhwc_fp16, const Tensor& in_nchw_fp16,
                                           Tensor& out_fp32_nchw);
// Convert FP32 NCHW [-1, 1] -> UINT8 NHWC [0, 255]
Tensor fp32_nchw_to_rgb24_nhwc(const Tensor& frames_fp32_nchw);

} // namespace h3::hip
