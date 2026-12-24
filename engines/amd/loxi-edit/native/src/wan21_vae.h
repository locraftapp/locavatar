#pragma once

#include "hip_ops.h"

#include <cstdint>
#include <string>

namespace loxi {

// Pure C++/HIP NDHWC Causal Wan2.1 3D VAE (Encoder + Decoder) — zero cuDNN, zero MIOpen, zero LibTorch.
// Auto-detects base_dim (96 for full Wan2.1_VAE, 24 for 75%-pruned lightvaew2_1) from checkpoint!
class Wan21Vae {
public:
    Wan21Vae();
    ~Wan21Vae();

    Wan21Vae(const Wan21Vae&) = delete;
    Wan21Vae& operator=(const Wan21Vae&) = delete;

    void load(const std::string& enc_safetensors, const std::string& dec_safetensors);

    void clear_encode_cache();
    void clear_decode_cache();
    void clear_all_caches();

    void encode_u8_to_latent(
        const uint8_t* rgb_u8_dev,
        int T_pix, int H, int W,
        bf16_t* out_lat_cfhw_dev,
        hipStream_t stream);

    int decode_latent_to_u8(
        const bf16_t* in_lat_cfhw_dev,
        int F_lat, int H_lat, int W_lat,
        uint8_t* out_rgb_u8_dev,
        hipStream_t stream);

    int enc_base_dim() const;
    int dec_base_dim() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

void vae21_im2col_3d_chunk_ndhwc(
    const bf16_t* in, bf16_t* col,
    int T_in, int H_in, int W_in, int Cin,
    int Ho, int Wo,
    int kT, int kH, int kW,
    int st, int sy, int sx,
    int pt, int py, int px,
    int m0, int chunk_m,
    hipStream_t stream);

void vae21_split_qkv_pack_ndhwc(
    const bf16_t* qkv, bf16_t* q_out, bf16_t* k_out, bf16_t* v_trans_out,
    int HW, int C, hipStream_t stream);

void vae21_u8_to_ndhwc(const uint8_t* rgb_u8, bf16_t* out_ndhwc, int T, int H, int W, hipStream_t stream);
void vae21_ndhwc_to_u8(const bf16_t* in_ndhwc, uint8_t* rgb_u8, int T, int H, int W, hipStream_t stream);
void vae21_rms_norm_ndhwc(const bf16_t* x, const bf16_t* gamma, bf16_t* out,
                          int N_pix, int C, bool apply_silu, hipStream_t stream);
void vae21_bias_rms_norm_ndhwc(const bf16_t* x, const bf16_t* bias, const bf16_t* gamma,
                               bf16_t* out, int N_pix, int C, bool apply_silu, hipStream_t stream);
void vae21_add_inplace_bf16(bf16_t* dst, const bf16_t* src, int64_t numel, hipStream_t stream);
void vae21_add_bias_and_res_ndhwc(bf16_t* dst, const bf16_t* bias, const bf16_t* res,
                                  int N_pix, int C, hipStream_t stream);
void vae21_add_bias_ndhwc(bf16_t* x, const bf16_t* bias, int N_pix, int C, hipStream_t stream);
void vae21_pad_spatial_0101_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream);
void vae21_upsample_nearest2d_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream);
void vae21_temporal_unpack_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream);
void vae21_norm_mu_ndhwc_to_cfhw(const bf16_t* in_32ch_ndhwc, bf16_t* out_16ch_cfhw,
                                 const float* mean16, const float* inv_std16, int T, int H, int W, hipStream_t stream);
void vae21_unnorm_cfhw_to_ndhwc(const bf16_t* in_16ch_cfhw, bf16_t* out_16ch_ndhwc,
                                const float* mean16, const float* inv_std16, int T, int H, int W, hipStream_t stream);
void vae21_softmax_inplace_f32(float* scores, int rows, int cols, float scale, hipStream_t stream);
void vae21_f32_to_bf16(const float* in, bf16_t* out, int64_t numel, hipStream_t stream);

void vae21_bicubic_cas_u8(
    const uint8_t* in_rgb_u8, uint8_t* tmp_rgb_u8, uint8_t* out_rgb_u8,
    int T, int H_in, int W_in, int H_out, int W_out,
    float cas_strength, hipStream_t stream);

}  // namespace loxi
