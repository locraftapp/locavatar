#pragma once

#include "cuda_ops.h"
#include "safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace wearact {

// NDHWC BF16 CUDA tensor view (owned or scratch).
struct VaeBuf {
    __nv_bfloat16* ptr = nullptr;
    int T = 0, H = 0, W = 0, C = 0;
    size_t cap_elems = 0;

    int64_t numel() const { return static_cast<int64_t>(T) * H * W * C; }
};

// Pure cuDNN 9 + CUDA Wan2.2-TI2V-5B Causal 3D VAE (Encoder + LightVAE 64-ch Decoder).
// Zero LibTorch, zero Python; operates natively in NDHWC BF16 Tensor Core layout.
class Wan22Vae {
public:
    Wan22Vae();
    ~Wan22Vae();
    Wan22Vae(const Wan22Vae&) = delete;
    Wan22Vae& operator=(const Wan22Vae&) = delete;

    // Load pure BF16 safetensors for Encoder (wan22_vae_encoder_bf16.safetensors)
    // and LightVAE 64-ch Decoder (lightvae_wan22_64ch_decoder.safetensors).
    void load(const std::string& encoder_safetensors, const std::string& lightvae_decoder_safetensors);

    void clear_encoder_cache();
    void clear_decoder_cache();
    void clear_all_caches() {
        clear_encoder_cache();
        clear_decoder_cache();
    }

    // Encode RGB uint8 frames [T, H, W, 3] (host or device) -> latent [T_lat, 48, H/16, W/16] BF16 on device.
    // For single reference image: first_chunk=true, use_cache=false, T=1 -> T_lat=1.
    // For streaming chunk 0: first_chunk=true, use_cache=true, T=5 -> T_lat=2.
    // For streaming chunk k>0: first_chunk=false, use_cache=true, T=8 -> T_lat=2.
    void encode_u8_to_latent(
        const uint8_t* rgb_u8_dev,
        int T, int H, int W,
        bool first_chunk,
        bool use_cache,
        __nv_bfloat16* latent_fchw_out,
        cudaStream_t stream);

    // Decode latent [T_lat, 48, lat_h, lat_w] BF16 on device -> RGB uint8 [T_out, H_out, W_out, 3] on device.
    // Returns T_out (5 if first_chunk && T_lat==2, else 4*T_lat).
    int decode_latent_to_u8(
        const __nv_bfloat16* latent_fchw_dev,
        int T_lat, int lat_h, int lat_w,
        bool first_chunk,
        uint8_t* rgb_u8_out,
        int out_h, int out_w,
        cudaStream_t stream);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

// --- VAE NDHWC BF16 CUDA Kernels ---
void vae_launch_u8_to_patch2_ndhwc(const uint8_t* rgb_u8, __nv_bfloat16* out_ndhwc, int T, int H, int W, cudaStream_t stream);
void vae_launch_unpatch2_ndhwc_to_u8(const __nv_bfloat16* in_ndhwc, uint8_t* rgb_u8, int T, int H_half, int W_half, int out_h, int out_w, cudaStream_t stream);
void vae_launch_rms_norm_ndhwc(const __nv_bfloat16* x, const __nv_bfloat16* gamma, __nv_bfloat16* out, int N_pix, int C, bool apply_silu, cudaStream_t stream);
void vae_launch_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream);
void vae_launch_add_bias_ndhwc(__nv_bfloat16* x, const __nv_bfloat16* bias, int N_pix, int C, cudaStream_t stream);
void vae_launch_pad_spatial_0101_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream);
void vae_launch_upsample_nearest2d_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream);
void vae_launch_temporal_unpack_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream);
void vae_launch_avg_down3d_add_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out_add, int T_in, int H_in, int W_in, int C_in, int C_out, int ft, int fs, cudaStream_t stream);
void vae_launch_dup_up3d_add_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out_add, int T_in, int H_in, int W_in, int C_in, int C_out, int ft, int fs, bool first_chunk, cudaStream_t stream);
void vae_launch_latent_norm_ndhwc_to_fchw(const __nv_bfloat16* in_96, const float* mean_48, const float* inv_std_48, __nv_bfloat16* out_fchw, int T, int H, int W, cudaStream_t stream);
void vae_launch_latent_denorm_fchw_to_ndhwc(const __nv_bfloat16* in_fchw, const float* mean_48, const float* std_48, __nv_bfloat16* out_ndhwc, int T, int H, int W, cudaStream_t stream);
void vae_launch_attn_softmax_to_bf16(float* scores_f32, __nv_bfloat16* scores_bf16, int rows, int cols, float scale, cudaStream_t stream);

}  // namespace wearact
