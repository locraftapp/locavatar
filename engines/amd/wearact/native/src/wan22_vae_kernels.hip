#include "wan22_vae.h"

#include <algorithm>
#include <cmath>

namespace wearact {

namespace {

__device__ __forceinline__ float warp_reduce_sum_v(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_reduce_max_v(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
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
    const float out = smem[0];
    __syncthreads();
    return out;
}

// Unified NDHWC 3D/2D im2col gather for chunk [m0 .. m0+chunk_m) -> col[chunk_m, kT*kH*kW*Cin]
__global__ void im2col_3d_chunk_ndhwc_kernel(
    const bf16_t* __restrict__ in,
    bf16_t* __restrict__ col,
    int T_in, int H_in, int W_in, int Cin,
    int Ho, int Wo,
    int kT, int kH, int kW,
    int st, int sy, int sx,
    int pt, int py, int px,
    int m0, int chunk_m, int K) {
    const int64_t total = static_cast<int64_t>(chunk_m) * K;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int local_m = static_cast<int>(idx / K);
    int k_rem = static_cast<int>(idx - static_cast<int64_t>(local_m) * K);

    const int ci = k_rem % Cin;
    k_rem /= Cin;
    const int kw = k_rem % kW;
    k_rem /= kW;
    const int kh = k_rem % kH;
    const int kt = k_rem / kH;

    const int m = m0 + local_m;
    const int wo = m % Wo;
    const int m_hw = m / Wo;
    const int ho = m_hw % Ho;
    const int to = m_hw / Ho;

    const int ti = to * st - pt + kt;
    const int hi = ho * sy - py + kh;
    const int wi = wo * sx - px + kw;

    if (ti >= 0 && ti < T_in && hi >= 0 && hi < H_in && wi >= 0 && wi < W_in) {
        const int64_t src_off = (((static_cast<int64_t>(ti) * H_in + hi) * W_in + wi) * Cin) + ci;
        col[idx] = in[src_off];
    } else {
        col[idx] = 0u;
    }
}

// Unpack strided [HW, 3*C] into Q[HW, C], K[HW, C], and V_T[C, HW] for pure WMMA attention.
__global__ void split_qkv_pack_ndhwc_kernel(
    const bf16_t* __restrict__ qkv,
    bf16_t* __restrict__ q_out,
    bf16_t* __restrict__ k_out,
    bf16_t* __restrict__ v_trans_out,
    int HW, int C) {
    const int64_t total = static_cast<int64_t>(HW) * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % C);
    const int p = static_cast<int>(idx / C);
    const bf16_t* row = qkv + static_cast<int64_t>(p) * (3 * C);
    q_out[idx] = row[c];
    k_out[idx] = row[C + c];
    v_trans_out[static_cast<int64_t>(c) * HW + p] = row[2 * C + c];
}

__global__ void u8_to_patch2_ndhwc_kernel(
    const uint8_t* __restrict__ rgb_u8,
    bf16_t* __restrict__ out_ndhwc,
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

    bf16_t* dst = out_ndhwc + idx * 12;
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
                dst[(c * 2 + r) * 2 + q] = f32_to_bf16(v);
            }
        }
    }
}

__global__ void unpatch2_ndhwc_to_u8_kernel(
    const bf16_t* __restrict__ in_ndhwc,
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

    const bf16_t* src = in_ndhwc + ((static_cast<int64_t>(t) * Hh + yh) * Wh + xh) * 12;
    uint8_t* dst = rgb_u8 + idx * 3;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = bf16_to_f32(src[(c * 2 + r) * 2 + q]);
        v = fminf(fmaxf((v + 1.0f) * 127.5f, 0.0f), 255.0f);
        dst[c] = static_cast<uint8_t>(v);
    }
}

__global__ void rms_norm_ndhwc_block_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ gamma,
    bf16_t* __restrict__ out,
    int C, bool apply_silu) {
    __shared__ float smem[32];
    const int64_t pix = blockIdx.x;
    const bf16_t* xr = x + pix * C;
    bf16_t* orow = out + pix * C;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = bf16_to_f32(xr[c]);
        ss += v * v;
    }
    const float norm = fmaxf(sqrtf(block_reduce_sum_v(ss, smem)), 1e-12f);
    const float scale = sqrtf(static_cast<float>(C)) / norm;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float y = bf16_to_f32(xr[c]) * scale * bf16_to_f32(gamma[c]);
        if (apply_silu) {
            y = bf16_to_f32(f32_to_bf16(y));
            y = y / (1.0f + expf(-y));
        }
        orow[c] = f32_to_bf16(y);
    }
}

__global__ void rms_norm_ndhwc_warp_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ gamma,
    bf16_t* __restrict__ out,
    int N_pix, int C, bool apply_silu) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= N_pix) return;
    const bf16_t* xr = x + static_cast<int64_t>(warp_id) * C;
    bf16_t* orow = out + static_cast<int64_t>(warp_id) * C;
    float ss = 0.0f;
    for (int c = lane; c < C; c += 32) {
        const float v = bf16_to_f32(xr[c]);
        ss += v * v;
    }
    const float norm = fmaxf(sqrtf(warp_reduce_sum_v(ss)), 1e-12f);
    const float scale = sqrtf(static_cast<float>(C)) / norm;
    for (int c = lane; c < C; c += 32) {
        float y = bf16_to_f32(xr[c]) * scale * bf16_to_f32(gamma[c]);
        if (apply_silu) {
            y = bf16_to_f32(f32_to_bf16(y));
            y = y / (1.0f + expf(-y));
        }
        orow[c] = f32_to_bf16(y);
    }
}

__global__ void add_inplace_bf16_kernel(bf16_t* __restrict__ dst, const bf16_t* __restrict__ src, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
    }
}

__global__ void add_bias_ndhwc_kernel(bf16_t* __restrict__ x, const bf16_t* __restrict__ bias, int64_t total, int C) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(bias[i % C]));
    }
}

__global__ void pad_spatial_0101_ndhwc_kernel(
    const bf16_t* __restrict__ in,
    bf16_t* __restrict__ out,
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
        out[i] = 0u;
    }
}

__global__ void upsample_nearest2d_ndhwc_kernel(
    const bf16_t* __restrict__ in,
    bf16_t* __restrict__ out,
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

__global__ void temporal_unpack_ndhwc_kernel(
    const bf16_t* __restrict__ in,
    bf16_t* __restrict__ out,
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

__global__ void avg_down3d_add_ndhwc_kernel(
    const bf16_t* __restrict__ in,
    bf16_t* __restrict__ out_add,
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
            sum += bf16_to_f32(in[(((static_cast<int64_t>(ti) * H_in + yi) * W_in + xi) * C_in) + ci]);
        }
    }
    const float avg = sum / static_cast<float>(group_size);
    out_add[i] = f32_to_bf16(bf16_to_f32(out_add[i]) + avg);
}

__global__ void dup_up3d_add_ndhwc_kernel(
    const bf16_t* __restrict__ in,
    bf16_t* __restrict__ out_add,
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

    const int flat = ((co * ft + dt) * fs + dy) * fs + dx;
    const int ci = flat / repeats;
    const float v = bf16_to_f32(in[(((static_cast<int64_t>(ti) * H_in + yi) * W_in + xi) * C_in) + ci]);
    out_add[i] = f32_to_bf16(bf16_to_f32(out_add[i]) + v);
}

__global__ void latent_norm_ndhwc_to_fchw_kernel(
    const bf16_t* __restrict__ in_96,
    const float* __restrict__ mean_48,
    const float* __restrict__ inv_std_48,
    bf16_t* __restrict__ out_fchw,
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
    const float v = bf16_to_f32(in_96[(((static_cast<int64_t>(t) * H + y) * W + x) * 96) + c]);
    out_fchw[i] = f32_to_bf16((v - mean_48[c]) * inv_std_48[c]);
}

__global__ void latent_denorm_fchw_to_ndhwc_kernel(
    const bf16_t* __restrict__ in_fchw,
    const float* __restrict__ mean_48,
    const float* __restrict__ std_48,
    bf16_t* __restrict__ out_ndhwc,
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
    const float v = bf16_to_f32(in_fchw[(((static_cast<int64_t>(t) * 48 + c) * H + y) * W) + x]);
    out_ndhwc[i] = f32_to_bf16(v * std_48[c] + mean_48[c]);
}

__global__ void attn_softmax_to_bf16_kernel(float* __restrict__ scores, bf16_t* __restrict__ out_bf16, int cols, float scale) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    float* r = scores + static_cast<int64_t>(row) * cols;
    bf16_t* o = out_bf16 + static_cast<int64_t>(row) * cols;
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
        o[c] = f32_to_bf16(r[c] * inv_sum);
    }
}

}  // namespace

void vae_launch_im2col_3d_chunk_ndhwc(
    const bf16_t* in, bf16_t* col,
    int T_in, int H_in, int W_in, int Cin,
    int Ho, int Wo,
    int kT, int kH, int kW,
    int st, int sy, int sx,
    int pt, int py, int px,
    int m0, int chunk_m,
    hipStream_t stream) {
    const int K = kT * kH * kW * Cin;
    const int64_t total = static_cast<int64_t>(chunk_m) * K;
    im2col_3d_chunk_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in, col, T_in, H_in, W_in, Cin, Ho, Wo, kT, kH, kW, st, sy, sx, pt, py, px, m0, chunk_m, K);
}

void vae_launch_split_qkv_pack_ndhwc(
    const bf16_t* qkv, bf16_t* q_out, bf16_t* k_out, bf16_t* v_trans_out,
    int HW, int C, hipStream_t stream) {
    const int64_t total = static_cast<int64_t>(HW) * C;
    split_qkv_pack_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        qkv, q_out, k_out, v_trans_out, HW, C);
}

void vae_launch_u8_to_patch2_ndhwc(const uint8_t* rgb_u8, bf16_t* out_ndhwc, int T, int H, int W, hipStream_t stream) {
    const int64_t total_pix = static_cast<int64_t>(T) * (H >> 1) * (W >> 1);
    u8_to_patch2_ndhwc_kernel<<<static_cast<int>((total_pix + 255) / 256), 256, 0, stream>>>(rgb_u8, out_ndhwc, T, H, W);
}

void vae_launch_unpatch2_ndhwc_to_u8(const bf16_t* in_ndhwc, uint8_t* rgb_u8, int T, int H_half, int W_half, int out_h, int out_w, hipStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * out_h * out_w;
    unpatch2_ndhwc_to_u8_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in_ndhwc, rgb_u8, T, H_half, W_half, out_h, out_w);
}

void vae_launch_rms_norm_ndhwc(const bf16_t* x, const bf16_t* gamma, bf16_t* out, int N_pix, int C, bool apply_silu, hipStream_t stream) {
    if (C <= 128) {
        const int warps_per_blk = 8;
        const int blocks = (N_pix + warps_per_blk - 1) / warps_per_blk;
        rms_norm_ndhwc_warp_kernel<<<blocks, warps_per_blk * 32, 0, stream>>>(x, gamma, out, N_pix, C, apply_silu);
    } else {
        const int threads = (C <= 256) ? 128 : 256;
        rms_norm_ndhwc_block_kernel<<<N_pix, threads, 0, stream>>>(x, gamma, out, C, apply_silu);
    }
}

void vae_launch_add_inplace_bf16(bf16_t* dst, const bf16_t* src, int64_t numel, hipStream_t stream) {
    add_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(dst, src, numel);
}

void vae_launch_add_bias_ndhwc(bf16_t* x, const bf16_t* bias, int N_pix, int C, hipStream_t stream) {
    const int64_t total = static_cast<int64_t>(N_pix) * C;
    add_bias_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(x, bias, total, C);
}

void vae_launch_pad_spatial_0101_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * (H + 1) * (W + 1) * C;
    pad_spatial_0101_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
}

void vae_launch_upsample_nearest2d_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * (H * 2) * (W * 2) * C;
    upsample_nearest2d_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
}

void vae_launch_temporal_unpack_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream) {
    const int64_t total = static_cast<int64_t>(2 * T) * H * W * C;
    temporal_unpack_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
}

void vae_launch_avg_down3d_add_ndhwc(const bf16_t* in, bf16_t* out_add, int T_in, int H_in, int W_in, int C_in, int C_out, int ft, int fs, hipStream_t stream) {
    const int pad_t = (ft - (T_in % ft)) % ft;
    const int T_out = (T_in + pad_t) / ft;
    const int H_out = H_in / fs;
    const int W_out = W_in / fs;
    const int group_size = (C_in * ft * fs * fs) / C_out;
    const int64_t total = static_cast<int64_t>(T_out) * H_out * W_out * C_out;
    avg_down3d_add_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in, out_add, T_in, H_in, W_in, C_in, T_out, H_out, W_out, C_out, ft, fs, pad_t, group_size);
}

void vae_launch_dup_up3d_add_ndhwc(const bf16_t* in, bf16_t* out_add, int T_in, int H_in, int W_in, int C_in, int C_out, int ft, int fs, bool first_chunk, hipStream_t stream) {
    const int skip_t = first_chunk ? (ft - 1) : 0;
    const int T_out = T_in * ft - skip_t;
    const int H_out = H_in * fs;
    const int W_out = W_in * fs;
    const int repeats = (C_out * ft * fs * fs) / C_in;
    const int64_t total = static_cast<int64_t>(T_out) * H_out * W_out * C_out;
    dup_up3d_add_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in, out_add, T_in, H_in, W_in, C_in, T_out, H_out, W_out, C_out, ft, fs, skip_t, repeats);
}

void vae_launch_latent_norm_ndhwc_to_fchw(const bf16_t* in_96, const float* mean_48, const float* inv_std_48, bf16_t* out_fchw, int T, int H, int W, hipStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * 48 * H * W;
    latent_norm_ndhwc_to_fchw_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in_96, mean_48, inv_std_48, out_fchw, T, H, W);
}

void vae_launch_latent_denorm_fchw_to_ndhwc(const bf16_t* in_fchw, const float* mean_48, const float* std_48, bf16_t* out_ndhwc, int T, int H, int W, hipStream_t stream) {
    const int64_t total = static_cast<int64_t>(T) * H * W * 48;
    latent_denorm_fchw_to_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in_fchw, mean_48, std_48, out_ndhwc, T, H, W);
}

void vae_launch_attn_softmax_to_bf16(float* scores_f32, bf16_t* scores_bf16, int rows, int cols, float scale, hipStream_t stream) {
    attn_softmax_to_bf16_kernel<<<rows, 256, 0, stream>>>(scores_f32, scores_bf16, cols, scale);
}

}  // namespace wearact
