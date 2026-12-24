#pragma once

#include "hip_ops.h"
#include "safetensors.h"

#include <cstdint>
#include <string>

namespace wearact {

// Pure HIP Wan2.2-TI2V-5B Causal 3D VAE (Encoder + LightVAE 64-ch Decoder).
// Zero cuDNN, zero MIOpen, zero LibTorch, zero Python — uses NDHWC im2col + gfx1151 BF16 WMMA!
class Wan22Vae {
public:
    Wan22Vae();
    ~Wan22Vae();
    Wan22Vae(const Wan22Vae&) = delete;
    Wan22Vae& operator=(const Wan22Vae&) = delete;

    void load(const std::string& encoder_safetensors, const std::string& lightvae_decoder_safetensors);

    void clear_encoder_cache();
    void clear_decoder_cache();
    void clear_all_caches() {
        clear_encoder_cache();
        clear_decoder_cache();
    }

    void encode_u8_to_latent(
        const uint8_t* rgb_u8_dev,
        int T, int H, int W,
        bool first_chunk,
        bool use_cache,
        bf16_t* latent_fchw_out,
        hipStream_t stream);

    int decode_latent_to_u8(
        const bf16_t* latent_fchw_dev,
        int T_lat, int lat_h, int lat_w,
        bool first_chunk,
        uint8_t* rgb_u8_out,
        int out_h, int out_w,
        hipStream_t stream);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// --- VAE NDHWC BF16 HIP Kernels ---
void vae_launch_im2col_3d_chunk_ndhwc(
    const bf16_t* in, bf16_t* col,
    int T_in, int H_in, int W_in, int Cin,
    int Ho, int Wo,
    int kT, int kH, int kW,
    int st, int sy, int sx,
    int pt, int py, int px,
    int m0, int chunk_m,
    hipStream_t stream);

void vae_launch_split_qkv_pack_ndhwc(
    const bf16_t* qkv, bf16_t* q_out, bf16_t* k_out, bf16_t* v_trans_out,
    int HW, int C, hipStream_t stream);

void vae_launch_u8_to_patch2_ndhwc(const uint8_t* rgb_u8, bf16_t* out_ndhwc, int T, int H, int W, hipStream_t stream);
void vae_launch_unpatch2_ndhwc_to_u8(const bf16_t* in_ndhwc, uint8_t* rgb_u8, int T, int H_half, int W_half, int out_h, int out_w, hipStream_t stream);
void vae_launch_rms_norm_ndhwc(const bf16_t* x, const bf16_t* gamma, bf16_t* out, int N_pix, int C, bool apply_silu, hipStream_t stream);
void vae_launch_add_inplace_bf16(bf16_t* dst, const bf16_t* src, int64_t numel, hipStream_t stream);
void vae_launch_add_bias_ndhwc(bf16_t* x, const bf16_t* bias, int N_pix, int C, hipStream_t stream);
void vae_launch_pad_spatial_0101_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream);
void vae_launch_upsample_nearest2d_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream);
void vae_launch_temporal_unpack_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream);
void vae_launch_avg_down3d_add_ndhwc(const bf16_t* in, bf16_t* out_add, int T_in, int H_in, int W_in, int C_in, int C_out, int ft, int fs, hipStream_t stream);
void vae_launch_dup_up3d_add_ndhwc(const bf16_t* in, bf16_t* out_add, int T_in, int H_in, int W_in, int C_in, int C_out, int ft, int fs, bool first_chunk, hipStream_t stream);
void vae_launch_latent_norm_ndhwc_to_fchw(const bf16_t* in_96, const float* mean_48, const float* inv_std_48, bf16_t* out_fchw, int T, int H, int W, hipStream_t stream);
void vae_launch_latent_denorm_fchw_to_ndhwc(const bf16_t* in_fchw, const float* mean_48, const float* std_48, bf16_t* out_ndhwc, int T, int H, int W, hipStream_t stream);
void vae_launch_attn_softmax_to_bf16(float* scores_f32, bf16_t* scores_bf16, int rows, int cols, float scale, hipStream_t stream);

}  // namespace wearact
