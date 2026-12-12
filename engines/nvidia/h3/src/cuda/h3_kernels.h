#pragma once
#include "core/tensor.h"

namespace h3::cuda {
Tensor h3_rms_norm(const Tensor& x, const Tensor& weight, float eps = 1e-5f);
// Fused RMSNorm followed by the H3 AdaLN scale/shift. The operation keeps
// FP32 inputs and preserves the existing modulation row layout.
Tensor h3_rms_modulate(const Tensor& x, const Tensor& weight, const Tensor& mods,
                       const Tensor& row_indices, int offset, int vectors = 6,
                       float eps = 1e-5f);
Tensor h3_modulate(const Tensor& x, const Tensor& mods, const Tensor& row_indices, int offset, int vectors = 6);
Tensor h3_gated_residual(const Tensor& x, const Tensor& branch, const Tensor& mods, const Tensor& row_indices, int offset);
void h3_gated_residual_inplace(Tensor& x, const Tensor& branch, const Tensor& mods,
                               const Tensor& row_indices, int offset);
Tensor h3_attention(const Tensor& qkv, const Tensor& qnorm, const Tensor& knorm,
                    const Tensor& inv_freq, const Tensor* positions);
Tensor h3_swiglu(const Tensor& x, bool value_first = false);
// Channels-last latents [T,H,W,24] <-> rows [T*H/2*W/2,24*2*2].
Tensor h3_patchify(const Tensor& latents);
Tensor h3_unpatchify(const Tensor& rows, int frames, int height, int width);
// In-place data-ward Euler update for CUDA FP32 latent buffers.  Kept
// separate from the CPU reference update so callers can opt into eliminating
// the per-step device-to-host/host-to-device round trip.
void h3_euler_inplace(Tensor& state, const Tensor& velocity, float delta);
Tensor transformer_attention(const Tensor& qkv, int heads, int head_dim,
    const Tensor& qnorm, const Tensor& knorm, const Tensor& inv_freq,
    const Tensor* positions, bool qkv_per_head);
Tensor channel_affine(const Tensor& x, const Tensor& scale, const Tensor& bias);
Tensor scaled_residual(const Tensor& x, const Tensor& branch, const Tensor& scale);
Tensor vae_unpatchify_pixels(const Tensor& rows, int frames, int height, int width, bool finalize = true);
Tensor qwen_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& qnorm, const Tensor& knorm, const Tensor* positions=nullptr);
Tensor vision_attention(const Tensor& qkv,const Tensor& positions);
Tensor gelu(const Tensor& x,bool approximate=false);
// Audio posterior: independent stereo causal attention, head mean and 256->32 pooling.
Tensor audio_posterior_attention(const Tensor& qkv);
Tensor convrot_linear(const Tensor& input, const Tensor& weight, const Tensor& row_scales, const Tensor& bias = Tensor());
// NVFP4 (FP4 E2M1 block-16 + FP8 E4M3 scales + global FP32 scale) ConvRot-256 linear.
// Uses hardware NVFP4 Tensor Cores on Blackwell (SM 12.0+, CUDA 12.8+) and fast
// BF16 Tensor Core LUT unpack on Ada (SM 8.9, RTX 4090).
Tensor convrot_linear_nvfp4(const Tensor& input, const Tensor& packed_weight,
                            const Tensor& block_scales_fp8, float global_scale,
                            const Tensor& bias = Tensor());
const char* nvfp4_execution_backend();
// Causal KV-cache attention primitives for SenseNova-Realita 17-frame streaming:
// 1. Prepare rotated Q [56,Lq,128] BF16, pre-RoPE normalized K [56,Lq,128] FP8_E4M3, V [56,Lq,128] FP8_E4M3
//    (FP8 KV-cache halves streaming KV VRAM & bandwidth for 384p/544p on 24 GB GPUs).
void h3_prepare_qkv_kvcache(const Tensor& qkv, const Tensor& qnorm, const Tensor& knorm,
                            const Tensor& inv_freq, const Tensor& query_positions,
                            Tensor& q_rot_out, Tensor& k_prerope_out, Tensor& v_out);
// 2. Concatenate cached pre-RoPE FP8/BF16 K/V segments + current K/V, apply 3D MRoPE to joined K,
//    and run rectangular BF16 FlashAttention -> FP32 [Lq, 7168].
Tensor h3_attend_with_kvcache(const Tensor& q_rot,
                              const std::vector<const Tensor*>& k_segments,
                              const std::vector<const Tensor*>& v_segments,
                              const Tensor& key_positions,
                              const Tensor& inv_freq);
// Fast streaming KV-cache attention returning reusable BF16 [nq, 7168].
// Uses rectangular SageAttention INT8 when attention_backend()=="sage-int8" and skips RoPE
// on any segment marked `k_is_roped[i] != 0`.
Tensor h3_attend_with_kvcache_bf16(const Tensor& q_rot,
                                   const std::vector<const Tensor*>& k_segments,
                                   const std::vector<const Tensor*>& v_segments,
                                   const Tensor& key_positions,
                                   const Tensor& inv_freq,
                                   const std::vector<uint8_t>* k_is_roped = nullptr,
                                   int block_index = -1,
                                   uint64_t prefix_pos_hash = 0);
void clear_h3_kv_workspace();

// Native BF16/FP8 fused primitives for FastH3 8-layer Video VAE decoder (zero per-block allocation):
void h3_rms_norm_to_bf16(const Tensor& x_fp32, const Tensor& weight_fp32, Tensor& out_bf16, float eps = 1e-5f);
void h3_bf16_gemm_into(const Tensor& x_bf16, const Tensor& w_bf16, Tensor& out_bf16);
bool h3_fp8_vae_gemm_available();
void h3_quantize_bf16_to_fp8_weight(const Tensor& w_bf16, Tensor& w_fp8_out, float& scale_out);
void h3_bf16_x_fp8_gemm_into(const Tensor& x_bf16, const Tensor& w_fp8, float w_scale, Tensor& out_bf16);
void h3_vae_prepare_qkv_bf16(const Tensor& qkv_bf16, const Tensor& qkv_bias_fp32,
                             const Tensor& inv_freq, const Tensor& positions,
                             Tensor& q_bf16, Tensor& k_bf16, Tensor& v_bf16);
void h3_swiglu_bias_bf16(const Tensor& x_bf16, const Tensor& bias_fp32, Tensor& out_bf16, bool value_first = true);
void h3_scaled_residual_bias_bf16_inplace(Tensor& hidden_fp32, const Tensor& branch_bf16,
                                          const Tensor& bias_fp32, const Tensor& scale_fp32);
}
