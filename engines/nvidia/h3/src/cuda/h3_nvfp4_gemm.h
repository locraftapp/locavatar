#pragma once
#include "core/tensor.h"

namespace h3::cuda {

// True on SM 8.0+ GPUs where INT8 Tensor Core (m16n8k32.s8, 660 TOPS on RTX 4090) is available.
bool nvfp4_int8_tc_available();

// Computes per-row unpack & dequant scales ONCE from FP8 block-16 scales [N, K/16]:
//   inv_row_max[r] = (127.0f / 6.0f) / max_g(block_scales[r, g])
//   w_row_scale[r] = max_g(block_scales[r, g]) * (6.0f / 127.0f) * global_scale
void h3_nvfp4_prepare_row_scales(const Tensor& block_scales_fp8, float global_scale,
                                 Tensor& inv_row_max_out, Tensor& w_row_scale_out);

// Single-pass ConvRot-256 + per-row INT8 activation quantization (0 DRAM temp).
// Supports CUDA FP32 or BF16 [M, K] (K % 256 == 0, K <= 16384).
// Writes x_i8 [m_pad, K] (INT8, zero-padded rows [M..m_pad)) and x_row_scale [M] (FP32).
void h3_convrot_quantize_s8_rowwise(const Tensor& input, Tensor& x_i8, Tensor& x_row_scale);

// Fused RMSNorm + AdaLN Modulate + ConvRot-256 + per-row INT8 quantization (0 DRAM temp).
void h3_rms_modulate_convrot_s8_rowwise(const Tensor& input, const Tensor& norm_weight,
                                        const Tensor& mods, const Tensor& indices, int mod_offset,
                                        Tensor& x_i8, Tensor& x_row_scale);

// Unpacks NVFP4 [N, K/2] -> reusable INT8 scratch (unless pre-unpacked `cached_w_i8` is supplied)
// + runs cached cuBLASLt INT8 Tensor Core GEMM writing INT32 [m_pad, N] into reusable scratch.
const int32_t* h3_nvfp4_gemm_int8_raw(const Tensor& x_i8, int m,
                                      const Tensor& packed_weight,
                                      const Tensor& block_scales_fp8,
                                      const Tensor& inv_row_max,
                                      const Tensor* cached_w_i8 = nullptr);

// Unpacks NVFP4 [N, K/2] -> INT8 [N, K] into caller-owned destination (for opportunistic VRAM cache).
void h3_nvfp4_unpack_to_int8(const Tensor& packed_weight, const Tensor& block_scales_fp8,
                             const Tensor& inv_row_max, Tensor& out_i8);

// GPU-native streaming FAST8 VAE window post-process:
// blends pixels[3..7] with previous GPU overlap[0..4], updates overlap = pixels[23..27],
// applies ImageNet denorm, and outputs packed RGB24 UINT8 [emit_frames, H, W, 3] on CUDA.
Tensor h3_vae_stream_blend_rgb24(const Tensor& decoded_28_gpu, Tensor& overlap_gpu,
                                 bool is_last, int max_frames, float sharpen_strength = 0.0f);

// GPU-native VAE spatial tiling helpers (eliminates per-tile D2H + CPU FP32 blending).
void h3_vae_gather_tile_gpu(const Tensor& latents_gpu, Tensor& tile_gpu, int y0, int x0);
void h3_vae_tile_blend_accumulate_gpu(const Tensor& tile_px_gpu, Tensor& out_px_gpu,
                                      Tensor* wsum_2d_gpu,
                                      int oy, int ox,
                                      int ov_top, int ov_bot, int ov_left, int ov_right);
void h3_vae_normalize_wsum_gpu(Tensor& out_px_gpu, const Tensor& wsum_2d_gpu);

// Fused epilogue 1: INT32 GEMM output -> FP32 [M, N] (with optional bias).
void h3_dequant_i32_to_fp32(const int32_t* src_i32, const Tensor& x_row_scale,
                            const Tensor& w_row_scale, const Tensor& bias,
                            Tensor& out_fp32, int m, int n);

// Fused epilogue 2: INT32 GEMM output -> gated residual add directly into FP32 `residual` [M, N].
void h3_dequant_i32_gated_residual_inplace(const int32_t* src_i32, const Tensor& x_row_scale,
                                           const Tensor& w_row_scale, const Tensor& bias,
                                           Tensor& residual, const Tensor& mods,
                                           const Tensor& indices, int mod_offset);

// Fused epilogue 3: INT32 QKV [M, 21504] -> QK-RMSNorm + 3D MRoPE(Q) + pre/post-RoPE FP8 K & V.
// When `rope_k` is true, also applies 3D MRoPE to K before storing into FP8 `k_out` so static
// KV-cache segments need zero RoPE recomputation on subsequent denoising steps.
void h3_dequant_i32_prepare_qkv_kvcache(const int32_t* qkv_i32, const Tensor& x_row_scale,
                                        const Tensor& w_row_scale, const Tensor& bias,
                                        const Tensor& qnorm, const Tensor& knorm,
                                        const Tensor& inv_freq, const Tensor& query_positions,
                                        Tensor& q_rot_out, Tensor& k_out, Tensor& v_out,
                                        int tokens, bool rope_k);

// Fused epilogue 4: INT32 FC1 [M, 2*K] -> dequant + bias + SwiGLU (gate first, value second) +
// ConvRot-256 + per-row INT8 quantization directly into `x_i8_out` [m_pad, K] & `x_row_scale_out` [M].
void h3_dequant_i32_swiglu_convrot_s8_rowwise(const int32_t* fc1_i32, const Tensor& fc1_x_scale,
                                              const Tensor& fc1_w_scale, const Tensor& fc1_bias,
                                              int m, int inner_k,
                                              Tensor& x_i8_out, Tensor& x_row_scale_out);

// Standalone convenience wrapper for convrot_linear_nvfp4 (allocates FP32 [M, N] output).
Tensor h3_convrot_linear_nvfp4_int8_tc(const Tensor& input, const Tensor& packed_weight,
                                       const Tensor& block_scales_fp8, float global_scale,
                                       const Tensor& bias,
                                       const Tensor* cached_inv_row_max = nullptr,
                                       const Tensor* cached_w_row_scale = nullptr);

// GPU-native Philox4x32-10 Box-Muller Renoise step (zero host sync / H2D / D2H).
void h3_renoise_inplace_gpu(Tensor& x, const Tensor& velocity,
                            float sigma, float sigma_next, uint64_t seed, uint64_t step_salt);

// ============================================================================
// Blackwell SM 12.0+ native hardware NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) path
// ============================================================================

// True on Blackwell SM 12.0+ with CUDA 12.8+ unless H3_DISABLE_SM120_NVFP4=1.
bool nvfp4_sm120_tc_available();

// Swizzles linear FP8 block-16 scales [N, K/16] into Blackwell SWIZZLE_32_4_4 layout once.
Tensor h3_nvfp4_swizzle_weight_scales(const Tensor& block_scales_fp8);

// Single-pass register-only ConvRot-256 + Block-16 NVFP4 + SWIZZLE_32_4_4 quantization.
void h3_convrot_quantize_nvfp4_swizzled(const Tensor& input, Tensor& x_fp4, Tensor& x_scales, float act_gscale);

// Single-pass fused RMSNorm + AdaLN Modulate + ConvRot-256 + Block-16 NVFP4 + SWIZZLE_32_4_4.
void h3_rms_modulate_convrot_nvfp4_swizzled(const Tensor& input, const Tensor& norm_weight,
                                            const Tensor& mods, const Tensor& indices, int mod_offset,
                                            Tensor& x_fp4, Tensor& x_scales, float act_gscale);

// Autotuned Blackwell cuBLASLt native NVFP4 GEMM writing BF16 [m_pad, N] into reusable scratch.
const void* h3_nvfp4_gemm_sm120_raw(const Tensor& x_fp4, const Tensor& x_scales, int m,
                                    const Tensor& packed_weight,
                                    const Tensor& swizzled_weight_scales,
                                    float alpha);

// Fused BF16 epilogue: gated residual add directly into FP32 `residual` [M, N].
void h3_bf16_gated_residual_inplace(const void* src_bf16, const Tensor& bias,
                                    Tensor& residual, const Tensor& mods,
                                    const Tensor& indices, int mod_offset);

// Fused BF16 epilogue: QKV [M, 21504] -> QK-RMSNorm + 3D MRoPE(Q) + FP8 K & V.
void h3_bf16_prepare_qkv_kvcache(const void* qkv_bf16, const Tensor& bias,
                                 const Tensor& qnorm, const Tensor& knorm,
                                 const Tensor& inv_freq, const Tensor& query_positions,
                                 Tensor& q_rot_out, Tensor& k_out, Tensor& v_out,
                                 int tokens, bool rope_k);

// Fused BF16 epilogue: FC1 [M, 2*K] -> bias + SwiGLU + ConvRot-256 + Block-16 NVFP4 + SWIZZLE_32_4_4.
void h3_bf16_swiglu_convrot_nvfp4_swizzled(const void* fc1_bf16, const Tensor& fc1_bias,
                                           int m, int inner_k,
                                           Tensor& x_fp4_out, Tensor& x_scales_out, float act_gscale);

// Standalone Blackwell native NVFP4 linear (returns FP32 [M, N] for prefill / generic path).
Tensor h3_convrot_linear_nvfp4_sm120_tc(const Tensor& input, const Tensor& packed_weight,
                                        const Tensor& swizzled_weight_scales, float global_scale,
                                        const Tensor& bias);

// True on Blackwell SM 12.0+ with CUDA 12.8+ (unless H3_DISABLE_SM120_NVFP4=1).
// Used automatically for calibrated SVDQuant-r32 + SmoothQuant NVFP4 checkpoints.
bool nvfp4_sm120_hw_supported();

// Elementwise BF16 reciprocal (1.0f / smooth_scale) computed once per layer at load time.
Tensor h3_invert_smooth_scale_bf16(const Tensor& smooth_scale_bf16);

// Single-pass SmoothQuant (+ optional Block-16 Hadamard) + Block-16 NVFP4 + SWIZZLE_32_4_4.
// Optionally writes raw BF16 activation [M, K] into `x_bf16_out` for the rank-32 SVDQuant branch.
void h3_smooth_quantize_nvfp4_swizzled(const Tensor& input, const Tensor& inv_smooth_bf16,
                                       Tensor& x_fp4, Tensor& x_scales, float act_gscale,
                                       bool use_h16, Tensor* x_bf16_out = nullptr);

// Fused RMSNorm + AdaLN Modulate + SmoothQuant (+ optional H16) + Block-16 NVFP4,
// simultaneously writing unsmoothed modulated BF16 [M, K] into `x_bf16_out` for rank-32 LoRA.
void h3_rms_modulate_smooth_nvfp4_swizzled(const Tensor& input, const Tensor& norm_weight,
                                           const Tensor& mods, const Tensor& indices, int mod_offset,
                                           const Tensor& inv_smooth_bf16,
                                           Tensor& x_fp4, Tensor& x_scales, float act_gscale,
                                           bool use_h16, Tensor& x_bf16_out);

// Fused BF16 FC1 -> bias + SwiGLU + SmoothQuant (+ optional H16) + Block-16 NVFP4,
// simultaneously writing unsmoothed SwiGLU BF16 [M, inner_k] into `x_bf16_out` for rank-32 LoRA.
void h3_bf16_swiglu_smooth_nvfp4_swizzled(const void* fc1_bf16, const Tensor& fc1_bias,
                                          int m, int inner_k,
                                          const Tensor& inv_smooth_bf16,
                                          Tensor& x_fp4_out, Tensor& x_scales_out, float act_gscale,
                                          bool use_h16, Tensor& x_bf16_out);

// Accumulates rank-R SVDQuant BF16 residual branch in-place into `out_bf16` [m_pad, N]:
//   out_bf16[0..m) += (x_bf16[0..m) @ lora_down^T) @ lora_up^T
void h3_nvfp4_add_lora_r32_bf16_inplace(const void* x_bf16, int m,
                                        const Tensor& lora_down_bf16,
                                        const Tensor& lora_up_bf16,
                                        void* out_bf16_raw);

// Standalone Blackwell SVDQuant-r32 + SmoothQuant NVFP4 linear (returns FP32 [M, N]).
Tensor h3_svdquant_linear_nvfp4_sm120_tc(const Tensor& input,
                                         const Tensor& inv_smooth_bf16,
                                         const Tensor& lora_down_bf16,
                                         const Tensor& lora_up_bf16,
                                         const Tensor& packed_weight,
                                         const Tensor& swizzled_weight_scales,
                                         float global_scale,
                                         const Tensor& bias,
                                         bool use_h16);

// ============================================================================
// SM 8.0 / SM 8.9 (RTX 4090) SVDQuant-r32 W4A8 INT8 Tensor Core path
// ============================================================================

// Single-pass SmoothQuant (+ optional Block-16 Hadamard) + per-row INT8 quantization.
// Simultaneously writes unsmoothed BF16 [M, K] into `x_bf16_out` (if non-null) for rank-32 LoRA.
void h3_smooth_quantize_s8_rowwise(const Tensor& input, const Tensor& inv_smooth_bf16,
                                   Tensor& x_i8, Tensor& x_row_scale,
                                   bool use_h16, Tensor* x_bf16_out = nullptr);

// Fused RMSNorm + AdaLN Modulate + SmoothQuant (+ optional H16) + per-row INT8 quantization.
void h3_rms_modulate_smooth_s8_rowwise(const Tensor& input, const Tensor& norm_weight,
                                       const Tensor& mods, const Tensor& indices, int mod_offset,
                                       const Tensor& inv_smooth_bf16,
                                       Tensor& x_i8, Tensor& x_row_scale,
                                       bool use_h16, Tensor& x_bf16_out);

// Fused BF16 FC1 -> bias + SwiGLU + SmoothQuant (+ optional H16) + per-row INT8 quantization.
void h3_bf16_swiglu_smooth_s8_rowwise(const void* fc1_bf16, const Tensor& fc1_bias,
                                      int m, int inner_k,
                                      const Tensor& inv_smooth_bf16,
                                      Tensor& x_i8_out, Tensor& x_row_scale_out,
                                      bool use_h16, Tensor& x_bf16_out);

// Dequantizes INT32 [m_pad, N] GEMM output into reusable BF16 scratch [m_pad, N] (for LoRA + BF16 epilogue).
void* h3_dequant_i32_to_bf16_raw(const int32_t* src_i32, const Tensor& x_row_scale,
                                 const Tensor& w_row_scale, int m, int n);

// Standalone SM80/SM89 SVDQuant-r32 W4A8 INT8 TC linear (returns FP32 [M, N]).
Tensor h3_svdquant_linear_nvfp4_int8_tc(const Tensor& input,
                                        const Tensor& inv_smooth_bf16,
                                        const Tensor& lora_down_bf16,
                                        const Tensor& lora_up_bf16,
                                        const Tensor& packed_weight,
                                        const Tensor& block_scales_fp8,
                                        float global_scale,
                                        const Tensor& bias,
                                        bool use_h16,
                                        const Tensor* cached_inv_row_max = nullptr,
                                        const Tensor* cached_w_row_scale = nullptr);

// ============================================================================
// Sol-H3-VAE (24-layer non-causal shifted-window ViT decoder) GPU helpers
// ============================================================================

// Gathers Q/K/V valid box [t0..t1) x [y0..y1) x [x0..x1) + global tokens of blocks b0 (and optional b1 != b0)
// from [32, n_tokens, 64] BF16 into contiguous [32, n_seq, 64] BF16 on current_cuda_stream().
void h3_sol_gather_window_qkv(const Tensor& q_all, const Tensor& k_all, const Tensor& v_all,
                              Tensor& q_win, Tensor& k_win, Tensor& v_win,
                              int H, int W, int count,
                              int t0, int t_len, int y0, int y_len, int x0, int x_len,
                              int b0, int b1, int global_S);

// Scatters first n_win rows of window output [n_seq, 2048] BF16 into attended [n_tokens, 2048] BF16.
void h3_sol_scatter_window_out(const Tensor& win_out, Tensor& attended_all,
                               int H, int W,
                               int t0, int t_len, int y0, int y_len, int x0, int x_len);

// Exact FP32 online-softmax attention for global tokens [count + b*S .. +S) attending to
// block tokens [bt0*H*W .. bt1*H*W) + own global tokens [count + b*S .. +S), writing BF16 into attended_all.
void h3_sol_global_attn_bf16(const Tensor& q_all, const Tensor& k_all, const Tensor& v_all,
                             Tensor& attended_all,
                             int b_tok_start, int b_tok_count,
                             int g_start, int global_S);

} // namespace h3::cuda
