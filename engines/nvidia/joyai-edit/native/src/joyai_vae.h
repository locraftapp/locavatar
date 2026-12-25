#pragma once

#include "cuda_ops.h"
#include "safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace joyai {

// Pure C++/CUDA + cuDNN 9 NDHWC BF16 implementation of JoyAI-Video-Edit-1.1 XVAEChunkCausal.
// Zero PyTorch, zero diffusers; matches joyai_vae.py to >50 dB PSNR.
class JoyAIVae {
public:
    JoyAIVae();
    ~JoyAIVae();
    JoyAIVae(const JoyAIVae&) = delete;
    JoyAIVae& operator=(const JoyAIVae&) = delete;

    // Load from vae_dir containing config.json + diffusion_pytorch_model.safetensors.
    void load(const std::string& vae_dir, BlasContext* blas);

    int ffactor_temporal() const;   // 8
    int ffactor_spatial() const;    // 16 (patch_size=2 * 2^3)
    int latent_channels() const;    // 64
    int chunk_size() const;         // 48
    int stem_stride() const { return 3; }
    int stem_group() const { return 2; }

    // Encode RGB uint8 [T, H, W, 3] (on device) -> latent [1, 64, T_lat, H_lat, W_lat] (FCHW/CTHW BF16 on device).
    // If deterministic=true uses posterior mean; otherwise samples mean + std * N(0,1) using seed.
    // Returns T_lat = 1 + ceil((T - 1) / 8) -> actually matches joyai_vae.py chunked encode (chunk_size=48).
    int encode_u8_to_latent(
        const uint8_t* rgb_u8_dev,
        int T, int H, int W,
        bool normalize,
        bool deterministic,
        uint64_t rng_seed,
        __nv_bfloat16* latent_cthw_out,
        cudaStream_t stream);

    // Encode BF16 pixel tensor [-1, 1] NDHWC [T, H, W, 3] (used for pseudo-latent feedback from last decoded frame).
    int encode_px_ndhwc_to_latent(
        const __nv_bfloat16* px_ndhwc_dev,
        int T, int H, int W,
        bool normalize,
        bool deterministic,
        uint64_t rng_seed,
        __nv_bfloat16* latent_cthw_out,
        cudaStream_t stream);

    // Denormalize latent [64, T_lat, H_lat, W_lat] CTHW BF16 in-place or out-of-place.
    void denormalize_latent(
        const __nv_bfloat16* in_cthw,
        __nv_bfloat16* out_cthw,
        int T_lat, int H_lat, int W_lat,
        cudaStream_t stream);

    // Decode latent [64, T_lat, H_lat, W_lat] CTHW BF16 -> RGB [-1, 1] NDHWC [T_out, H_out, W_out, 3] BF16
    // AND optionally convert last N frames (or all frames) to RGB uint8 [T_out, H_out, W_out, 3].
    // Returns T_out = 1 + (T_lat - 1) * 8.
    int decode_latent(
        const __nv_bfloat16* latent_cthw_dev,
        int T_lat, int H_lat, int W_lat,
        bool denormalize,
        __nv_bfloat16* px_ndhwc_out,     // optional [T_out, H_out, W_out, 3] BF16 in [-1, 1]
        uint8_t* rgb_u8_out,             // optional [T_out, H_out, W_out, 3] uint8
        cudaStream_t stream);

    // Warmup cuDNN Conv3d plans for target (H, W) so streaming chunks have zero algorithm search jitter.
    void warmup(int H, int W, cudaStream_t stream);

    // Release transient activation scratch pool & cuDNN workspace (keeps weights & plans intact).
    void release_scratch();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// --- XVAE NDHWC BF16 CUDA Kernels ---
void xvae_launch_u8_to_bf16_norm(const uint8_t* rgb_u8, __nv_bfloat16* out_bf16, int64_t numel, cudaStream_t stream);
void xvae_launch_bf16_to_u8_clamp(const __nv_bfloat16* px_bf16, uint8_t* rgb_u8, int64_t numel, cudaStream_t stream);
void xvae_launch_pixel_unshuffle_nhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, int r, cudaStream_t stream);
void xvae_launch_pixel_shuffle_nhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C_out, int r, cudaStream_t stream);
void xvae_launch_patchify2_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream);
void xvae_launch_unpatchify2_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C_out, cudaStream_t stream);
void xvae_launch_rmsnorm_ndhwc(const __nv_bfloat16* x, const __nv_bfloat16* gamma, __nv_bfloat16* out, int N_pix, int C, bool apply_swish, cudaStream_t stream);
void xvae_launch_downsample_rearrange_add(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* conv_out,
    __nv_bfloat16* out,
    int T_in, int H_in, int W_in,
    int C_in, int C_out,
    bool temporal_ds, bool first_chunk,
    cudaStream_t stream);
void xvae_launch_upsample_rearrange_add(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* conv_out,
    __nv_bfloat16* out,
    int T_in, int H_in, int W_in,
    int C_in, int C_out,
    bool temporal_us, bool first_chunk,
    cudaStream_t stream);
void xvae_launch_posterior_sample_norm_ndhwc_to_cthw(
    const __nv_bfloat16* params_128,
    const float* mean_64,
    const float* inv_std_64,
    __nv_bfloat16* out_cthw,
    int T, int H, int W, int C_lat,
    bool normalize, bool deterministic, uint64_t seed,
    cudaStream_t stream);
void xvae_launch_denorm_cthw(
    const __nv_bfloat16* in_cthw,
    const float* mean_64,
    const float* std_64,
    __nv_bfloat16* out_cthw,
    int T, int H, int W, int C_lat,
    cudaStream_t stream);
void xvae_launch_cthw_to_ndhwc(
    const __nv_bfloat16* in_cthw,
    __nv_bfloat16* out_ndhwc,
    int C, int T, int H, int W,
    cudaStream_t stream);
void xvae_launch_conv2d_3x3_nhwc(
    const __nv_bfloat16* in,
    const __nv_bfloat16* w_nhwc,   // [Cout, 3, 3, Cin]
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int N, int H, int W, int Cin, int Cout,
    bool relu,
    cudaStream_t stream);
void xvae_launch_head_resblock_nhwc(
    const __nv_bfloat16* x,
    const __nv_bfloat16* dw_w,     // [C, 3, 3]
    const __nv_bfloat16* dw_b,     // [C]
    const __nv_bfloat16* pw_w,     // [C, C]
    const __nv_bfloat16* pw_b,     // [C]
    __nv_bfloat16* out,
    int N, int H, int W, int C,
    cudaStream_t stream);
void xvae_launch_bilinear_upsample_nhwc(
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int N, int H_in, int W_in, int H_out, int W_out, int C,
    cudaStream_t stream);
void xvae_launch_add_clamp_bf16(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    int64_t numel,
    float lo, float hi,
    cudaStream_t stream);

}  // namespace joyai
