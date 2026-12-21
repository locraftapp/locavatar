#include "wan22_vae.h"

#include <algorithm>
#include <cmath>

namespace wearact {

namespace {

__device__ __forceinline__ float warp_reduce_sum_v(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max_v(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float block_reduce_sum_v(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_reduce_sum_v(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_reduce_sum_v(v);
    __syncthreads();
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

// patchify(patch_size=2): "b c f (h q) (w r) -> b (c r q) f h w"
// In NDHWC [T, H/2, W/2, 12]: ch = (c * 2 + r) * 2 + q
__global__ void u8_to_patch2_ndhwc_kernel(
    const uint8_t* __restrict__ rgb_u8,
    __nv_bfloat16* __restrict__ out_ndhwc,
    int T, int H, int W) {
    const int Hh = H >> 1;
    const int Wh = W >> 1;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_pix = static_cast<int64_t>(T) * Hh * Wh;
    if (idx >= total_pix) return;

    const int xh = static_cast<int>(idx % Wh);
    const int tmp = static_cast<int>(idx / Wh);
    const int yh = tmp % Hh;
    const int t = tmp / Hh;

    __nv_bfloat16* dst = out_ndhwc + idx * 12;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int y = (yh << 1) + q;
                const int x = (xh << 1) + r;
                const int64_t src_off = ((static_cast<int64_t>(t) * H + y) * W + x) * 3 + c;
                const float v = static_cast<float>(rgb_u8[src_off]) * (1.0f / 127.5f) - 1.0f;
                dst[(c * 2 + r) * 2 + q] = __float2bfloat16(v);
            }
        }
    }
}

// unpatchify(patch_size=2): "b (c r q) f h w -> b c f (h q) (w r)"
__global__ void unpatch2_ndhwc_to_u8_kernel(
    const __nv_bfloat16* __restrict__ in_ndhwc,
    uint8_t* __restrict__ rgb_u8,
    int T, int Hh, int Wh, int out_h, int out_w) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(T) * out_h * out_w;
    if (idx >= total) return;

    const int x = static_cast<int>(idx % out_w);
    const int tmp = static_cast<int>(idx / out_w);
    const int y = tmp % out_h;
    const int t = tmp / out_h;

    const int yh = y >> 1;
    const int q = y & 1;
    const int xh = x >> 1;
    const int r = x & 1;

    const __nv_bfloat16* src = in_ndhwc + ((static_cast<int64_t>(t) * Hh + yh) * Wh + xh) * 12;
    uint8_t* dst = rgb_u8 + idx * 3;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = __bfloat162float(src[(c * 2 + r) * 2 + q]);
        v = fminf(fmaxf((v + 1.0f) * 127.5f, 0.0f), 255.0f);
        dst[c] = static_cast<uint8_t>(v);
    }
}

// Wan2.2 RMS_norm: F.normalize(x, dim=-1) * sqrt(C) * gamma, optional SiLU.
// 1 block per pixel when C >= 128, or 1 warp per pixel when C <= 64.
__global__ void rms_norm_ndhwc_block_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ out,
    int C, bool apply_silu) {
    __shared__ float smem[32];
    const int64_t pix = blockIdx.x;
    const __nv_bfloat16* xr = x + pix * C;
    __nv_bfloat16* orow = out + pix * C;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss += v * v;
    }
    const float norm = fmaxf(sqrtf(block_reduce_sum_v(ss, smem)), 1e-12f);
    const float scale = sqrtf(static_cast<float>(C)) / norm;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float y = __bfloat162float(xr[c]) * scale * __bfloat162float(gamma[c]);
        if (apply_silu) {
            y = __bfloat162float(__float2bfloat16(y));
            y = y / (1.0f + expf(-y));
        }
        orow[c] = __float2bfloat16(y);
    }
}

__global__ void rms_norm_ndhwc_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ out,
    int N_pix, int C, bool apply_silu) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= N_pix) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(warp_id) * C;
    __nv_bfloat16* orow = out + static_cast<int64_t>(warp_id) * C;
    float ss = 0.0f;
    for (int c = lane; c < C; c += 32) {
        const float v = __bfloat162float(xr[c]);
        ss += v * v;
    }
    const float norm = fmaxf(sqrtf(warp_reduce_sum_v(ss)), 1e-12f);
    const float scale = sqrtf(static_cast<float>(C)) / norm;
    for (int c = lane; c < C; c += 32) {
        float y = __bfloat162float(xr[c]) * scale * __bfloat162float(gamma[c]);
        if (apply_silu) {
            y = __bfloat162float(__float2bfloat16(y));
            y = y / (1.0f + expf(-y));
        }
        orow[c] = __float2bfloat16(y);
    }
}

__global__ void add_inplace_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

__global__ void add_bias_ndhwc_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int64_t total, int C) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(bias[i % C]));
    }
}

__global__ void pad_spatial_0101_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int W, int C) {
    const int Ho = H + 1;
    const int Wo = W + 1;
    const int64_t total = static_cast<int64_t>(T) * Ho * Wo * C;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = static_cast<int>(i % C);
    int64_t rem = i / C;
    const int x = static_cast<int>(rem % Wo);
    rem /= Wo;
    const int y = static_cast<int>(rem % Ho);
    const int t = static_cast<int>(rem / Ho);
    if (y < H && x < W) {
        out[i] = in[(((static_cast<int64_t>(t) * H + y) * W + x) * C) + c];
    } else {
        out[i] = __float2bfloat16(0.0f);
    }
}

__global__ void upsample_nearest2d_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int W, int C) {
    const int Ho = H << 1;
    const int Wo = W << 1;
    const int64_t total = static_cast<int64_t>(T) * Ho * Wo * C;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = static_cast<int>(i % C);
    int64_t rem = i / C;
    const int x = static_cast<int>(rem % Wo);
    rem /= Wo;
    const int y = static_cast<int>(rem % Ho);
    const int t = static_cast<int>(rem / Ho);
    out[i] = in[(((static_cast<int64_t>(t) * H + (y >> 1)) * W + (x >> 1)) * C) + c];
}

// temporal_unpack: [T, H, W, 2*C] -> [2*T, H, W, C], where in[t, h, w, s*C + c] -> out[2*t + s, h, w, c].
__global__ void temporal_unpack_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int W, int C) {
    const int64_t total = static_cast<int64_t>(2 * T) * H * W * C;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = static_cast<int>(i % C);
    int64_t rem = i / C;
    const int x = static_cast<int>(rem % W);
    rem /= W;
    const int y = static_cast<int>(rem % H);
    const int t_out = static_cast<int>(rem / H);
    const int t_in = t_out >> 1;
    const int s = t_out & 1;
    out[i] = in[(((static_cast<int64_t>(t_in) * H + y) * W + x) * (2 * C)) + s * C + c];
}

// AvgDown3D shortcut (matching vae2_2.py lines 311-343) + residual add to out_add!
// Front zero-pads T_in to multiple of ft: pad_t = (ft - T_in % ft) % ft.
// Permutes (C_in, ft, fs, fs) into flat C_in * ft * fs * fs = C_out * group_size, averages over group_size.
__global__ void avg_down3d_add_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out_add,
    int T_in, int H_in, int W_in, int C_in,
    int T_out, int H_out, int W_out, int C_out,
    int ft, int fs, int pad_t, int group_size) {
    const int64_t total = static_cast<int64_t>(T_out) * H_out * W_out * C_out;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int co = static_cast<int>(i % C_out);
    int64_t rem = i / C_out;
    const int xo = static_cast<int>(rem % W_out);
    rem /= W_out;
    const int yo = static_cast<int>(rem % H_out);
    const int to = static_cast<int>(rem / H_out);

    const int factor = ft * fs * fs;
    float sum = 0.0f;
    for (int g = 0; g < group_size; ++g) {
        const int flat = co * group_size + g;
        const int ci = flat / factor;
        const int f_rem = flat - ci * factor;
        const int dt = f_rem / (fs * fs);
        const int s_rem = f_rem - dt * (fs * fs);
        const int dy = s_rem / fs;
        const int dx = s_rem - dy * fs;

        const int t_pad = to * ft + dt;
        const int ti = t_pad - pad_t;
        if (ti >= 0 && ti < T_in) {
            const int yi = yo * fs + dy;
            const int xi = xo * fs + dx;
            sum += __bfloat162float(in[(((static_cast<int64_t>(ti) * H_in + yi) * W_in + xi) * C_in) + ci]);
        }
    }
    const float avg = sum / static_cast<float>(group_size);
    out_add[i] = __float2bfloat16(__bfloat162float(out_add[i]) + avg);
}

// DupUp3D shortcut (matching vae2_2.py lines 366-388) + residual add to out_add!
// repeat_interleave(repeats, dim=1) where repeats = C_out * ft * fs * fs / C_in.
// Output frame index t_out corresponds to unskipped frame t_full = t_out + skip_t, where skip_t = first_chunk ? (ft - 1) : 0.
__global__ void dup_up3d_add_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out_add,
    int T_in, int H_in, int W_in, int C_in,
    int T_out, int H_out, int W_out, int C_out,
    int ft, int fs, int skip_t, int repeats) {
    const int64_t total = static_cast<int64_t>(T_out) * H_out * W_out * C_out;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int co = static_cast<int>(i % C_out);
    int64_t rem = i / C_out;
    const int xo = static_cast<int>(rem % W_out);
    rem /= W_out;
    const int yo = static_cast<int>(rem % H_out);
    const int to = static_cast<int>(rem / H_out);

    const int t_full = to + skip_t;
    const int ti = t_full / ft;
    const int dt = t_full - ti * ft;
    const int yi = yo / fs;
    const int dy = yo - yi * fs;
    const int xi = xo / fs;
    const int dx = xo - xi * fs;

    // flat index inside repeat_interleave'd [C_out, ft, fs, fs]:
    const int flat = ((co * ft + dt) * fs + dy) * fs + dx;
    const int ci = flat / repeats;
    const float v = __bfloat162float(in[(((static_cast<int64_t>(ti) * H_in + yi) * W_in + xi) * C_in) + ci]);
    out_add[i] = __float2bfloat16(__bfloat162float(out_add[i]) + v);
}

__global__ void latent_norm_ndhwc_to_fchw_kernel(
    const __nv_bfloat16* __restrict__ in_96,
    const float* __restrict__ mean_48,
    const float* __restrict__ inv_std_48,
    __nv_bfloat16* __restrict__ out_fchw,
    int T, int H, int W) {
    const int64_t total = static_cast<int64_t>(T) * 48 * H * W;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int x = static_cast<int>(i % W);
    int64_t rem = i / W;
    const int y = static_cast<int>(rem % H);
    rem /= H;
    const int c = static_cast<int>(rem % 48);
    const int t = static_cast<int>(rem / 48);
    const float v = __bfloat162float(in_96[(((static_cast<int64_t>(t) * H + y) * W + x) * 96) + c]);
    out_fchw[i] = __float2bfloat16((v - mean_48[c]) * inv_std_48[c]);
}

__global__ void latent_denorm_fchw_to_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ in_fchw,
    const float* __restrict__ mean_48,
    const float* __restrict__ std_48,
    __nv_bfloat16* __restrict__ out_ndhwc,
    int T, int H, int W) {
    const int64_t total = static_cast<int64_t>(T) * H * W * 48;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = static_cast<int>(i % 48);
    int64_t rem = i / 48;
    const int x = static_cast<int>(rem % W);
    rem /= W;
    const int y = static_cast<int>(rem % H);
    const int t = static_cast<int>(rem / H);
    const float v = __bfloat162float(in_fchw[(((static_cast<int64_t>(t) * 48 + c) * H + y) * W) + x]);
    out_ndhwc[i] = __float2bfloat16(v * std_48[c] + mean_48[c]);
}

__global__ void attn_softmax_to_bf16_kernel(float* __restrict__ scores, __nv_bfloat16* __restrict__ out_bf16, int cols, float scale) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    float* r = scores + static_cast<int64_t>(row) * cols;
    __nv_bfloat16* o = out_bf16 + static_cast<int64_t>(row) * cols;
    float mx = -1e30f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = r[c] * scale;
        r[c] = v;
        mx = fmaxf(mx, v);
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    mx = warp_reduce_max_v(mx);
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    float bmx = (threadIdx.x < nwarps) ? smem[threadIdx.x] : -1e30f;
    if (wid == 0) bmx = warp_reduce_max_v(bmx);
    __syncthreads();
    if (threadIdx.x == 0) smem[0] = bmx;
    __syncthreads();
    bmx = smem[0];

    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float e = expf(r[c] - bmx);
        r[c] = e;
        sum += e;
    }
    const float inv_sum = 1.0f / block_reduce_sum_v(sum, smem);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        o[c] = __float2bfloat16(r[c] * inv_sum);
    }
}

}  // namespace

void vae_launch_u8_to_patch2_ndhwc(const uint8_t* rgb_u8, __nv_bfloat16* out_ndhwc, int T, int H, int W, cudaStream_t stream) {
    const int64_t total_pix = static_cast<int64_t>(T) * (H >> 1) * (W >> 1);
    u8_to_patch2_ndhwc_kernel<<<static_cast<int>((total_pix + 255) / 256), 256, 0, stream>>>(rgb_u8, out_ndhwc, T, H, W);
}

void vae_launch_unpatch2_ndhwc_to_u8(const __nv_bfloat16* in_ndhwc, uint8_t* rgb_u8, int T, int H_half, int W_half, int out_h, int out_w, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * out_h * out_w;
    unpatch2_ndhwc_to_u8_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in_ndhwc, rgb_u8, T, H_half, W_half, out_h, out_w);
}

void vae_launch_rms_norm_ndhwc(const __nv_bfloat16* x, const __nv_bfloat16* gamma, __nv_bfloat16* out, int N_pix, int C, bool apply_silu, cudaStream_t stream) {
    if (C <= 128) {
        const int warps_per_blk = 8;
        const int blocks = (N_pix + warps_per_blk - 1) / warps_per_blk;
        rms_norm_ndhwc_warp_kernel<<<blocks, warps_per_blk * 32, 0, stream>>>(x, gamma, out, N_pix, C, apply_silu);
    } else {
        const int threads = (C <= 256) ? 128 : 256;
        rms_norm_ndhwc_block_kernel<<<N_pix, threads, 0, stream>>>(x, gamma, out, C, apply_silu);
    }
}

void vae_launch_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream) {
    add_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(dst, src, numel);
}

void vae_launch_add_bias_ndhwc(__nv_bfloat16* x, const __nv_bfloat16* bias, int N_pix, int C, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(N_pix) * C;
    add_bias_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(x, bias, total, C);
}

void vae_launch_pad_spatial_0101_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * (H + 1) * (W + 1) * C;
    pad_spatial_0101_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
}

void vae_launch_upsample_nearest2d_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * (H * 2) * (W * 2) * C;
    upsample_nearest2d_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
}

void vae_launch_temporal_unpack_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(2 * T) * H * W * C;
    temporal_unpack_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
}

void vae_launch_avg_down3d_add_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out_add, int T_in, int H_in, int W_in, int C_in, int C_out, int ft, int fs, cudaStream_t stream) {
    const int pad_t = (ft - (T_in % ft)) % ft;
    const int T_out = (T_in + pad_t) / ft;
    const int H_out = H_in / fs;
    const int W_out = W_in / fs;
    const int group_size = (C_in * ft * fs * fs) / C_out;
    const int64_t total = static_cast<int64_t>(T_out) * H_out * W_out * C_out;
    avg_down3d_add_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in, out_add, T_in, H_in, W_in, C_in, T_out, H_out, W_out, C_out, ft, fs, pad_t, group_size);
}

void vae_launch_dup_up3d_add_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out_add, int T_in, int H_in, int W_in, int C_in, int C_out, int ft, int fs, bool first_chunk, cudaStream_t stream) {
    const int skip_t = first_chunk ? (ft - 1) : 0;
    const int T_out = T_in * ft - skip_t;
    const int H_out = H_in * fs;
    const int W_out = W_in * fs;
    const int repeats = (C_out * ft * fs * fs) / C_in;
    const int64_t total = static_cast<int64_t>(T_out) * H_out * W_out * C_out;
    dup_up3d_add_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in, out_add, T_in, H_in, W_in, C_in, T_out, H_out, W_out, C_out, ft, fs, skip_t, repeats);
}

void vae_launch_latent_norm_ndhwc_to_fchw(const __nv_bfloat16* in_96, const float* mean_48, const float* inv_std_48, __nv_bfloat16* out_fchw, int T, int H, int W, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * 48 * H * W;
    latent_norm_ndhwc_to_fchw_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in_96, mean_48, inv_std_48, out_fchw, T, H, W);
}

void vae_launch_latent_denorm_fchw_to_ndhwc(const __nv_bfloat16* in_fchw, const float* mean_48, const float* std_48, __nv_bfloat16* out_ndhwc, int T, int H, int W, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * H * W * 48;
    latent_denorm_fchw_to_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in_fchw, mean_48, std_48, out_ndhwc, T, H, W);
}

void vae_launch_attn_softmax_to_bf16(float* scores_f32, __nv_bfloat16* scores_bf16, int rows, int cols, float scale, cudaStream_t stream) {
    attn_softmax_to_bf16_kernel<<<rows, 256, 0, stream>>>(scores_f32, scores_bf16, cols, scale);
}

}  // namespace wearact
