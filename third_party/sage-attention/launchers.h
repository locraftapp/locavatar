// SPDX-License-Identifier: Apache-2.0
// Launchers of the INT8 attention vendored from comfy-kitchen 0.2.38 (see NOTICE), with the
// signatures of its CUDA extension's launchers. Only bf16 inputs and outputs and unmasked
// attention are compiled; any other dtype code or a mask throws.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace jasna_ltx::sage_attention {

constexpr int kBFloat16 = 2;  // comfy-kitchen's dtype code for bfloat16

void launch_quant_qk_per_thread_int8(
    const void *q, void *q_int8, void *q_scale, const void *k, void *k_int8,
    void *k_scale, int B, int H_q, int Lq, int H_kv, int Lk, int C, int BLKQ,
    int WARPQ, int BLKK, int WARPK, int64_t q_stride_b, int64_t q_stride_h,
    int64_t q_stride_n, int64_t k_stride_b, int64_t k_stride_h,
    int64_t k_stride_n, int input_dtype_code, void *anchor_indices,
    cudaStream_t stream);

void launch_quant_v_int8_kernel(const void *v, void *out, void *scale,
                                int B, int H, int N, int D,
                                int padded_N, int64_t sb, int64_t sh,
                                int64_t sn, int input_dtype_code,
                                cudaStream_t stream);

// Step-invariant prefix KV cache helpers (head_dim=128, CTA_K=128, B=1, BF16):
// Extract selected anchor key vectors [H, 128] FP32 from K [H, Lk, 128] BF16.
void launch_extract_k_anchor_vec(const void *k_bf16, const void *anchor_indices,
                                 float *anchor_vec_out, int H, int Lk,
                                 cudaStream_t stream);

// Quantize Q [H, Lq, 128] BF16 + ONLY K tail [H, tail_len, 128] BF16 starting at
// k_prefix_full (must be a multiple of 128) into k_int8 [H, total_Lk, 128] and
// k_scale [1, H, ((total_Lk+127)/128)*4], reusing cached anchor_vec [H, 128] FP32.
void launch_quant_qk_tail_c128_int8(
    const void *q_bf16, void *q_int8, void *q_scale,
    const void *k_tail_bf16, void *k_int8_full, void *k_scale_full,
    const float *anchor_vec, int H, int Lq, int k_prefix_full, int tail_len,
    int total_Lk, cudaStream_t stream);

// Same as launch_quant_v_int8_kernel with a multiplicative scale_margin (>= 1.0f).
void launch_quant_v_int8_kernel_scaled(const void *v, void *out, void *scale,
                                       int B, int H, int N, int D,
                                       int padded_N, int64_t sb, int64_t sh,
                                       int64_t sn, int input_dtype_code,
                                       float scale_margin, cudaStream_t stream);

// Single-pass V tail quantization using cached per-channel scale [H*D] FP32:
// quantizes v_tail [H, tail_len, D] BF16 into out [H*D, padded_N] INT8 starting at
// v_prefix_full (must be a multiple of 16) and zero-fills [total_N, padded_N).
void launch_quant_v_tail_int8_kernel(const void *v_tail_bf16, void *out_full,
                                     const void *scale, int H, int v_prefix_full,
                                     int tail_len, int total_N, int D,
                                     int padded_N, cudaStream_t stream);

void launch_sage_attn_kernel(
    const void *q, const void *k, const void *v, void *o, const void *q_scale,
    const void *k_scale, const void *v_scale, const void *mask,
    int64_t mask_stride_b, int64_t mask_stride_h, int64_t mask_stride_q,
    int64_t mask_stride_k, int mask_dtype_code, int cta_k, int batch_size,
    int qo_len,
    int kv_len, int num_qo_heads, int num_kv_heads, int head_dim,
    int64_t stride_bz_q, int stride_seq_q, int64_t stride_h_q, int64_t stride_bz_k,
    int stride_seq_k, int64_t stride_h_k, int64_t stride_bz_v, int64_t stride_h_v,
    int stride_d_v, int64_t stride_bz_o, int stride_seq_o, int64_t stride_h_o,
    float sm_scale, int output_dtype_code, cudaStream_t stream,
    const float *mask_tile_bias);

}  // namespace jasna_ltx::sage_attention
