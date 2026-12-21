#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace loxi {

// Pure C++/CUDA + cuDNN 9 NDHWC Causal Wan2.1 3D VAE (Encoder + Decoder).
// Auto-detects base_dim (96 for full Wan2.1_VAE, 24 for 75%-pruned lightvaew2_1) from checkpoint!
class Wan21Vae {
public:
    Wan21Vae();
    ~Wan21Vae();

    Wan21Vae(const Wan21Vae&) = delete;
    Wan21Vae& operator=(const Wan21Vae&) = delete;

    // Load encoder & decoder from a single Wan2.1 safetensors file (or separate enc/dec files).
    void load(const std::string& enc_safetensors, const std::string& dec_safetensors);

    void clear_encode_cache();
    void clear_decode_cache();
    void clear_all_caches();

    // Streaming causal encode:
    //   rgb_u8_dev: [T_pix, H, W, 3] RGB uint8 on device (T_pix = 1 for first frame, 4 for subsequent chunks)
    //   out_lat_cfhw_dev: [16, 1, H/8, W/8] BF16 channel-first (normalized!)
    void encode_u8_to_latent(
        const uint8_t* rgb_u8_dev,
        int T_pix, int H, int W,
        __nv_bfloat16* out_lat_cfhw_dev,
        cudaStream_t stream);

    // Streaming causal decode:
    //   in_lat_cfhw_dev: [16, F_lat, H_lat, W_lat] BF16 channel-first (normalized; F_lat = 2 on chunk 0, 1 afterward)
    //   out_rgb_u8_dev: [T_pix_out, H_lat*8, W_lat*8, 3] RGB uint8 on device
    //   Returns T_pix_out (5 on chunk 0 when F_lat=2 from cleared cache, 4 on steady chunks when F_lat=1)
    int decode_latent_to_u8(
        const __nv_bfloat16* in_lat_cfhw_dev,
        int F_lat, int H_lat, int W_lat,
        uint8_t* out_rgb_u8_dev,
        cudaStream_t stream);

    int enc_base_dim() const;
    int dec_base_dim() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// Low-level VAE CUDA kernels (NDHWC layout)
void vae21_u8_to_ndhwc(const uint8_t* rgb_u8, __nv_bfloat16* out_ndhwc, int T, int H, int W, cudaStream_t stream);
void vae21_ndhwc_to_u8(const __nv_bfloat16* in_ndhwc, uint8_t* rgb_u8, int T, int H, int W, cudaStream_t stream);
void vae21_rms_norm_ndhwc(const __nv_bfloat16* x, const __nv_bfloat16* gamma, __nv_bfloat16* out,
                          int N_pix, int C, bool apply_silu, cudaStream_t stream);
void vae21_bias_rms_norm_ndhwc(const __nv_bfloat16* x, const __nv_bfloat16* bias, const __nv_bfloat16* gamma,
                               __nv_bfloat16* out, int N_pix, int C, bool apply_silu, cudaStream_t stream);
void vae21_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream);
void vae21_add_bias_and_res_ndhwc(__nv_bfloat16* dst, const __nv_bfloat16* bias, const __nv_bfloat16* res,
                                  int N_pix, int C, cudaStream_t stream);
void vae21_add_bias_ndhwc(__nv_bfloat16* x, const __nv_bfloat16* bias, int N_pix, int C, cudaStream_t stream);
void vae21_pad_spatial_0101_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream);
void vae21_upsample_nearest2d_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream);
void vae21_temporal_unpack_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream);
void vae21_norm_mu_ndhwc_to_cfhw(const __nv_bfloat16* in_32ch_ndhwc, __nv_bfloat16* out_16ch_cfhw,
                                 const float* mean16, const float* inv_std16, int T, int H, int W, cudaStream_t stream);
void vae21_unnorm_cfhw_to_ndhwc(const __nv_bfloat16* in_16ch_cfhw, __nv_bfloat16* out_16ch_ndhwc,
                                const float* mean16, const float* inv_std16, int T, int H, int W, cudaStream_t stream);
void vae21_softmax_inplace_f32(float* scores, int rows, int cols, float scale, cudaStream_t stream);
void vae21_f32_to_bf16(const float* in, __nv_bfloat16* out, int64_t numel, cudaStream_t stream);

// Real-time GPU 1.25x (or arbitrary) Catmull-Rom Bicubic upscale + AMD FidelityFX CAS sharpening on RGB uint8 frames
void vae21_bicubic_cas_u8(
    const uint8_t* in_rgb_u8, uint8_t* tmp_rgb_u8, uint8_t* out_rgb_u8,
    int T, int H_in, int W_in, int H_out, int W_out,
    float cas_strength, cudaStream_t stream);

}  // namespace loxi
