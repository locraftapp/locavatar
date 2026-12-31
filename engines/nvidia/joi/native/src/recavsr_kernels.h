#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace joi {

// Convert NHWC uint8 [T, H_in, W_in, 3] -> NCHW-padded BF16 [3, T_blk, H_pad, W_pad] in [-1, 1]
// using bilinear resize to (H_out, W_out), replicate last frame if T < T_blk, reflect/replicate spatial pad.
void launch_prep_lq_block_bf16(
    const uint8_t* src_u8,   // [T_valid, H_in, W_in, 3]
    __nv_bfloat16* dst_bf16, // [3, T_blk, H_pad, W_pad]
    int T_valid, int T_blk,
    int H_in, int W_in,
    int H_out, int W_out,
    int H_pad, int W_pad,
    cudaStream_t stream);

// Pixel unshuffle 16x16: [3, T, H, W] -> [768, T, H/16, W/16] (channel-first layout matching PyTorch rearrange "c t (h ph) (w pw) -> (c ph pw) t h w")
void launch_pixel_unshuffle16_cthw(
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int T, int H, int W,
    cudaStream_t stream);

// Build CausalConv3d combined buffer [C_in, T_conv_in, H_in, W_in] in a single GPU kernel launch
void launch_causal_conv3d_build_comb(
    const __nv_bfloat16* hist, const __nv_bfloat16* in_cthw, __nv_bfloat16* comb,
    int C_in, int hist_len, int T_in, int left_pad, int local_start, int T_conv_in, int HW,
    cudaStream_t stream);

// Scatter single temporal output frame [C_out, M_1f] -> out_cthw[c, to, :] in 1 GPU launch
void launch_cthw_scatter_frame(
    const __nv_bfloat16* src_cm, __nv_bfloat16* dst_cthw,
    int C_out, int T_out, int to, int M_1f, cudaStream_t stream);

// Save last `new_hist` frames from (hist + in_cthw) into `dst_hist` (using tmp buffer if overlapping) in 1 GPU launch
void launch_causal_conv3d_save_hist(
    const __nv_bfloat16* hist, const __nv_bfloat16* in_cthw, __nv_bfloat16* tmp_hist, __nv_bfloat16* dst_hist,
    int C_in, int hist_len, int T_in, int tail_start, int new_hist, int HW,
    cudaStream_t stream);

// CausalConv3d im2col for kernel=(4,3,3), stride=(st, sh, sw), spatial pad=(1,1), temporal left-pad handled via history buffer.
// Input `comb` has shape [C_in, T_comb, H_in, W_in] (already includes left temporal pad/history).
// Output `col` has shape [T_out * H_out * W_out, C_in * 4 * 3 * 3] for cuBLASLt GEMM [M, K] @ [N, K]^T.
void launch_conv3d_im2col_bf16(
    const __nv_bfloat16* comb,
    __nv_bfloat16* col,
    int C_in, int T_comb, int H_in, int W_in,
    int T_out, int H_out, int W_out,
    int stride_t, int stride_s,
    cudaStream_t stream);

// Transpose GEMM output [T_out * H_out * W_out, C_out] -> [C_out, T_out, H_out, W_out]
// + ChannelRMSNorm3d (weight [C_out] FP32, eps=1e-6) + SiLU.
void launch_cthw_channel_rmsnorm_silu(
    const __nv_bfloat16* gemm_out, // [M, C_out]
    const float* norm_w,           // [C_out]
    __nv_bfloat16* out_cthw,       // [C_out, M]
    int M, int C_out, float eps,
    cudaStream_t stream);

// Transpose [C, M] -> [M, C]
void launch_transpose_cm_to_mc_bf16(
    const __nv_bfloat16* in_cm,
    __nv_bfloat16* out_mc,
    int C, int M,
    cudaStream_t stream);

// Elementwise add in-place: a[i] += b[i]
void launch_add_inplace_bf16(__nv_bfloat16* a, const __nv_bfloat16* b, int64_t numel, cudaStream_t stream);

// Standard normal Gaussian noise on GPU (Philox-style deterministic PRNG matching seed) -> FP32 & BF16
void launch_fill_normal_f32_bf16(
    float* out_f32,
    __nv_bfloat16* out_bf16,
    int64_t numel,
    uint64_t seed,
    uint64_t offset,
    cudaStream_t stream);

// Precomputed modulation LayerNorm (no-affine, eps=1e-6) + mod[slot_shift/slot_scale] -> FP8+Pad.
// `mod` has shape [6, C] FP32.
void launch_recavsr_ln_mod_to_fp8(
    const __nv_bfloat16* x,
    const float* mod6,
    __nv_bfloat16* tmp_bf16,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32,
    float* scale_out,
    int M, int M_pad, int C,
    int slot_shift, int slot_scale,
    cudaStream_t stream);

// Residual gate x += y * mod6[slot_gate] + affine LayerNorm2 -> FP8+Pad.
void launch_recavsr_res_gate_ln2_to_fp8(
    __nv_bfloat16* x,
    const __nv_bfloat16* y,
    const float* mod6,
    const __nv_bfloat16* norm2_w,
    const __nv_bfloat16* norm2_b,
    __nv_bfloat16* tmp_bf16,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32,
    float* scale_out,
    int M, int M_pad, int C,
    int slot_gate,
    cudaStream_t stream);

// Plain residual x += y + no-affine LayerNorm + mod6[slot_shift/slot_scale] -> FP8+Pad.
void launch_recavsr_res_ln_mod_to_fp8(
    __nv_bfloat16* x,
    const __nv_bfloat16* y,
    const float* mod6,
    __nv_bfloat16* tmp_bf16,
    __nv_fp8_e4m3* q_out,
    uint32_t* amax_u32,
    float* scale_out,
    int M, int M_pad, int C,
    int slot_shift, int slot_scale,
    cudaStream_t stream);

// Residual gate x += y * mod6[slot_gate] (in-place BF16, FP32 accumulation).
void launch_recavsr_res_gate_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* y,
    const float* mod6,
    int M, int C,
    int slot_gate,
    cudaStream_t stream);

// Final head LayerNorm(no-affine, eps=1e-6) * (1 + final_scale) + final_shift -> BF16
void launch_recavsr_final_ln_mod_bf16(
    const __nv_bfloat16* x,
    const float* final_shift,
    const float* final_scale,
    __nv_bfloat16* out,
    int M, int C,
    cudaStream_t stream);

// Split QKV [S, 3*C] -> Q [S, H, 128], K [S, H, 128], V [S, H, 128]
// Applies full-C RMSNorm(norm_q_w, norm_k_w, eps=1e-6) + 2D Spatial RoPE (cos_sp/sin_sp [H_tok*W_tok, 64] FP32).
void launch_recavsr_split_qkv_rmsnorm_srope(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* norm_q_w,
    const __nv_bfloat16* norm_k_w,
    const float* spatial_cos, // [H_tok * W_tok, 64]
    const float* spatial_sin, // [H_tok * W_tok, 64]
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int F, int H_tok, int W_tok, int H_heads,
    cudaStream_t stream);

// Exact ReCaVSR 2D-Window (or full-grid) Self-Attention with sparse physical KV slots & rolling temporal RoPE.
// Q, CK, CV: [F_q * H_tok * W_tok, H_heads, 128] BF16
// PK, PV: [cap * H_tok * W_tok, H_heads, 128] BF16 (may be nullptr if cap==0)
// slots_host[cap], past_pos_host[cap]: HOST int32 (no D2H sync needed!), q_pos[F_q]: device int32
// temp_cos, temp_sin: [22, 22] FP32 (tdim=44 -> 22 pairs)
void launch_recavsr_window_attn_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* ck,
    const __nv_bfloat16* cv,
    const __nv_bfloat16* pk,
    const __nv_bfloat16* pv,
    const int32_t* slots_host,
    const int32_t* past_pos_host,
    const int32_t* q_pos,
    const float* temp_cos,
    const float* temp_sin,
    __nv_bfloat16* out,
    int F_q, int cap, int H_tok, int W_tok,
    int H_heads, int t_pairs,
    int win_h, int win_w,
    cudaStream_t stream);

// Unpatchify [F * H_tok * W_tok, 192] (48 * 2 * 2) -> [F, 48, H_lat, W_lat]
// Computes result_f32 = noise_f32 - pred_f32 and also stores result_bf16 (and unnormalized latent for FlashDecoder: res * std + mean).
void launch_recavsr_unpatchify_and_denorm(
    const __nv_bfloat16* proj_out,
    const float* noise_f32,
    const float* latents_mean, // [48]
    const float* latents_std,  // [48]
    float* result_f32,         // [48, F, H_lat, W_lat]
    __nv_bfloat16* result_bf16,// [48, F, H_lat, W_lat]
    __nv_bfloat16* dec_in_bf16,// [F, H_lat * W_lat, 48] (denormalized, token-last for FlashDecoder!)
    int F, int H_lat, int W_lat,
    cudaStream_t stream);

// ---------------- FlashDecoder-S Kernels ----------------

// RMSNorm with configurable eps (FlashDecoder uses eps=1e-5, head_dim=64 or dim=512).
void launch_rmsnorm_eps_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int rows, int C, float eps,
    cudaStream_t stream);

// FlashDecoder LR stem helper: pixel_unshuffle16 on [F_rgb, 3, H_pad, W_pad] -> [F_rgb * H_lat * W_lat, 768] BF16
void launch_fd_lr_unshuffle16(
    const __nv_bfloat16* lq_cthw, // [3, T_blk, H_pad, W_pad]
    int t_offset, int F_rgb,
    int T_blk, int H_pad, int W_pad,
    __nv_bfloat16* out_tokens,    // [F_rgb * H_lat * W_lat, 768]
    cudaStream_t stream);

// Group 4 frames of LR features [4, H_lat*W_lat, 48] -> early [H_lat*W_lat, 192] & late [4*H_lat*W_lat, 48]
// (For first_chunk=true, input has 1 frame and is replicated 4x).
void launch_fd_lr_group4(
    const __nv_bfloat16* feat48, // [F_in * H_lat * W_lat, 48]
    __nv_bfloat16* early192,     // [H_lat * W_lat, 192]
    __nv_bfloat16* late48,       // [4 * H_lat * W_lat, 48]
    int H_lat, int W_lat, bool first_chunk,
    cudaStream_t stream);

// Temporal projection reorder: [H*W, 4*dim] -> [4*H*W, dim] (matches view(H,W,4,dim).permute(2,0,1,3).reshape(4*H*W,dim))
void launch_fd_temporal_reorder(
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int HW, int dim,
    cudaStream_t stream);

// FlashDecoder SwiGLU: out[i] = silu(gate[i]) * up[i]
void launch_swiglu_mul_bf16(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int64_t numel,
    cudaStream_t stream);

// FlashDecoder GQA Local 2D-Window Attention (head_dim=64, 3D-RoPE 16/24/24 applied on the fly!)
// Q: [qf * H * W, num_heads=8, 64] BF16 (unrotated)
// K, V: [nf * H * W, num_kv=2, 64] BF16 (unrotated, RMSNorm'd; includes previous + current frames!)
// Output: [qf * H * W, num_heads=8, 64] BF16
void launch_fd_gqa_local_attn_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    int qf, int nf, int H, int W,
    int num_heads, int num_kv,
    int win_h, int win_w,
    int group_size, int temporal_window,
    cudaStream_t stream);

// PixelShuffle 16x16 + crop to (H_out, W_out) + convert [-1, 1] -> [0, 1] FP32 [F_take, 3, H_out, W_out]
// Input `pixels` has shape [4 * H_lat * W_lat, 768] (C_out=3, 16x16).
// If first_frame=true, takes only frame index 3 (F_take=1); else takes all 4 frames (F_take=4).
void launch_fd_pixel_shuffle16_crop_f32(
    const __nv_bfloat16* pixels,
    float* out_f32_nchw, // [F_take, 3, H_out, W_out] in [0, 1]
    int H_lat, int W_lat, int H_out, int W_out,
    bool first_frame,
    cudaStream_t stream);

// ---------------- Wavelet-EMA Color Fix Kernel ----------------

// Bicubic resize uint8 NHWC [N, H_in, W_in, 3] -> FP32 NCHW [N, 3, H_out, W_out] in [0, 1]
void launch_bicubic_u8_to_f32_nchw(
    const uint8_t* src_u8,
    float* dst_f32,
    int N, int H_in, int W_in, int H_out, int W_out,
    cudaStream_t stream);

// 5-level a-trous B3-spline wavelet color transfer + causal EMA (alpha=0.25) -> GPU uint8 NHWC [N, H, W, 3]
// `ema_state` has shape [3, H, W] FP32 (persistent across frames; pass `has_ema_state=false` on very first frame).
void launch_wavelet_ema_to_u8(
    const float* content_f32,    // [N, 3, H, W] in [0, 1]
    const float* ref_f32,        // [N, 3, H, W] in [0, 1]
    float* tmp_a,                // scratch [N, 3, H, W]
    float* tmp_b,                // scratch [N, 3, H, W]
    float* tmp_c,                // scratch [N, 3, H, W]
    float* high_detail,          // scratch [N, 3, H, W]
    float* ema_state,            // [3, H, W]
    bool* has_ema_state,
    uint8_t* out_u8_nhwc,        // [N, H, W, 3]
    int N, int H, int W, float alpha,
    cudaStream_t stream);

}  // namespace joi
