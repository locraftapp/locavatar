#include "wan21_vae.h"

#include <cmath>

namespace loxi {

namespace {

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

__global__ void u8_to_ndhwc_kernel(const uint8_t* __restrict__ in, bf16_t* __restrict__ out, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        out[i] = f32_to_bf16(static_cast<float>(in[i]) * (2.0f / 255.0f) - 1.0f);
    }
}

__global__ void ndhwc_to_u8_kernel(const bf16_t* __restrict__ in, uint8_t* __restrict__ out, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        float v = bf16_to_f32(in[i]);
        v = fminf(fmaxf(v, -1.0f), 1.0f);
        int iv = static_cast<int>((v + 1.0f) * 127.5f + 0.5f);
        out[i] = static_cast<uint8_t>(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
    }
}

__global__ void bias_rms_norm_ndhwc_kernel(
    const bf16_t* __restrict__ x, const bf16_t* __restrict__ bias,
    const bf16_t* __restrict__ gamma, bf16_t* __restrict__ out,
    int N_pix, int C, bool apply_silu) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int p = blockIdx.x * warps_per_block + warp_in_block;
    if (p >= N_pix) return;

    const bf16_t* xr = x + static_cast<int64_t>(p) * C;
    bf16_t* orow = out + static_cast<int64_t>(p) * C;

    float sum_sq = 0.0f;
    for (int c = lane; c < C; c += 32) {
        float v = bf16_to_f32(xr[c]);
        if (bias) v = bf16_to_f32(f32_to_bf16(v + bf16_to_f32(bias[c])));
        sum_sq += v * v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_sq += __shfl_xor(sum_sq, o, 32);

    const float inv_rms = sqrtf(static_cast<float>(C)) * rsqrtf(fmaxf(sum_sq, 1e-24f));
    for (int c = lane; c < C; c += 32) {
        float v = bf16_to_f32(xr[c]);
        if (bias) v = bf16_to_f32(f32_to_bf16(v + bf16_to_f32(bias[c])));
        v = v * inv_rms * bf16_to_f32(gamma[c]);
        if (apply_silu) v = v / (1.0f + expf(-v));
        orow[c] = f32_to_bf16(v);
    }
}

__global__ void add_inplace_bf16_kernel(bf16_t* __restrict__ dst, const bf16_t* __restrict__ src, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
}

__global__ void add_bias_and_res_ndhwc_kernel(
    bf16_t* __restrict__ dst, const bf16_t* __restrict__ bias,
    const bf16_t* __restrict__ res, int N_pix, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N_pix) * C;
    if (idx < total) {
        float a = bf16_to_f32(dst[idx]);
        if (bias) a = bf16_to_f32(f32_to_bf16(a + bf16_to_f32(bias[idx % C])));
        dst[idx] = f32_to_bf16(a + bf16_to_f32(res[idx]));
    }
}

__global__ void add_bias_ndhwc_kernel(bf16_t* __restrict__ x, const bf16_t* __restrict__ bias, int N_pix, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N_pix) * C;
    if (idx < total) x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(bias[idx % C]));
}

__global__ void pad_spatial_0101_kernel(
    const bf16_t* __restrict__ in, bf16_t* __restrict__ out, int T, int H, int W, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int Hp = H + 1, Wp = W + 1;
    const int64_t total = static_cast<int64_t>(T) * Hp * Wp * C;
    if (idx >= total) return;
    int64_t rem = idx;
    const int c = static_cast<int>(rem % C); rem /= C;
    const int x = static_cast<int>(rem % Wp); rem /= Wp;
    const int y = static_cast<int>(rem % Hp); rem /= Hp;
    const int t = static_cast<int>(rem);
    if (y < H && x < W) {
        out[idx] = in[(((static_cast<int64_t>(t) * H + y) * W) + x) * C + c];
    } else {
        out[idx] = 0u;
    }
}

__global__ void upsample_nearest2d_kernel(
    const bf16_t* __restrict__ in, bf16_t* __restrict__ out, int T, int H, int W, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int H2 = H * 2, W2 = W * 2;
    const int64_t total = static_cast<int64_t>(T) * H2 * W2 * C;
    if (idx >= total) return;
    int64_t rem = idx;
    const int c = static_cast<int>(rem % C); rem /= C;
    const int x = static_cast<int>(rem % W2); rem /= W2;
    const int y = static_cast<int>(rem % H2); rem /= H2;
    const int t = static_cast<int>(rem);
    out[idx] = in[(((static_cast<int64_t>(t) * H + (y >> 1)) * W) + (x >> 1)) * C + c];
}

__global__ void temporal_unpack_kernel(
    const bf16_t* __restrict__ in, bf16_t* __restrict__ out, int T, int H, int W, int C) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(2 * T) * H * W * C;
    if (idx >= total) return;
    int64_t rem = idx;
    const int c = static_cast<int>(rem % C); rem /= C;
    const int x = static_cast<int>(rem % W); rem /= W;
    const int y = static_cast<int>(rem % H); rem /= H;
    const int t2 = static_cast<int>(rem);
    const int t = t2 >> 1;
    const int parity = t2 & 1;
    out[idx] = in[(((static_cast<int64_t>(t) * H + y) * W) + x) * (2 * C) + parity * C + c];
}

__global__ void norm_mu_ndhwc_to_cfhw_kernel(
    const bf16_t* __restrict__ in, bf16_t* __restrict__ out,
    const float* __restrict__ mean16, const float* __restrict__ inv_std16, int T, int H, int W) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(16) * T * H * W;
    if (idx >= total) return;
    int64_t rem = idx;
    const int x = static_cast<int>(rem % W); rem /= W;
    const int y = static_cast<int>(rem % H); rem /= H;
    const int t = static_cast<int>(rem % T); rem /= T;
    const int c = static_cast<int>(rem);
    const float v = bf16_to_f32(in[(((static_cast<int64_t>(t) * H + y) * W) + x) * 32 + c]);
    out[idx] = f32_to_bf16((v - mean16[c]) * inv_std16[c]);
}

__global__ void unnorm_cfhw_to_ndhwc_kernel(
    const bf16_t* __restrict__ in, bf16_t* __restrict__ out,
    const float* __restrict__ mean16, const float* __restrict__ inv_std16, int T, int H, int W) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(T) * H * W * 16;
    if (idx >= total) return;
    int64_t rem = idx;
    const int c = static_cast<int>(rem % 16); rem /= 16;
    const int x = static_cast<int>(rem % W); rem /= W;
    const int y = static_cast<int>(rem % H); rem /= H;
    const int t = static_cast<int>(rem);
    const float v = bf16_to_f32(in[(((static_cast<int64_t>(c) * T + t) * H + y) * W) + x]);
    out[idx] = f32_to_bf16(v / inv_std16[c] + mean16[c]);
}

__global__ void softmax_rows_f32_kernel(float* __restrict__ s, int rows, int cols, float scale) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    float* row = s + static_cast<int64_t>(r) * cols;
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    float mx = -1e30f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = row[c] * scale;
        row[c] = v;
        mx = fmaxf(mx, v);
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    mx = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : -1e30f;
    if (wid == 0) {
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
        if (threadIdx.x == 0) smem[0] = mx;
    }
    __syncthreads();
    mx = smem[0];

    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const float e = expf(row[c] - mx);
        row[c] = e;
        sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    sum = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
        if (threadIdx.x == 0) smem[0] = sum;
    }
    __syncthreads();
    const float inv = 1.0f / fmaxf(smem[0], 1e-12f);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) row[c] *= inv;
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, bf16_t* __restrict__ out, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) out[i] = f32_to_bf16(in[i]);
}

__device__ __forceinline__ float catmull_rom_w(float x) {
    x = fabsf(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

__global__ void bicubic_upscale_u8_kernel(
    const uint8_t* __restrict__ in, uint8_t* __restrict__ out,
    int T, int H_in, int W_in, int H_out, int W_out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int t = blockIdx.z;
    if (x >= W_out || y >= H_out || t >= T) return;

    const float sx = (static_cast<float>(x) + 0.5f) * (static_cast<float>(W_in) / static_cast<float>(W_out)) - 0.5f;
    const float sy = (static_cast<float>(y) + 0.5f) * (static_cast<float>(H_in) / static_cast<float>(H_out)) - 0.5f;
    const int ix = static_cast<int>(floorf(sx));
    const int iy = static_cast<int>(floorf(sy));
    const float fx = sx - static_cast<float>(ix);
    const float fy = sy - static_cast<float>(iy);

    float wx[4], wy[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        wx[k] = catmull_rom_w(fx - static_cast<float>(k - 1));
        wy[k] = catmull_rom_w(fy - static_cast<float>(k - 1));
    }

    const uint8_t* frame_in = in + static_cast<int64_t>(t) * H_in * W_in * 3;
    float r = 0.0f, g = 0.0f, b = 0.0f;
    #pragma unroll
    for (int dy = 0; dy < 4; ++dy) {
        const int py = min(max(iy + dy - 1, 0), H_in - 1);
        const float w_y = wy[dy];
        const uint8_t* row = frame_in + static_cast<int64_t>(py) * W_in * 3;
        #pragma unroll
        for (int dx = 0; dx < 4; ++dx) {
            const int px = min(max(ix + dx - 1, 0), W_in - 1);
            const float w = w_y * wx[dx];
            const uint8_t* p = row + px * 3;
            r += w * static_cast<float>(p[0]);
            g += w * static_cast<float>(p[1]);
            b += w * static_cast<float>(p[2]);
        }
    }
    uint8_t* dst = out + (static_cast<int64_t>(t) * H_out * W_out + static_cast<int64_t>(y) * W_out + x) * 3;
    dst[0] = static_cast<uint8_t>(min(max(static_cast<int>(r + 0.5f), 0), 255));
    dst[1] = static_cast<uint8_t>(min(max(static_cast<int>(g + 0.5f), 0), 255));
    dst[2] = static_cast<uint8_t>(min(max(static_cast<int>(b + 0.5f), 0), 255));
}

__global__ void cas_sharpen_u8_kernel(
    const uint8_t* __restrict__ in, uint8_t* __restrict__ out,
    int T, int H, int W, float peak) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int t = blockIdx.z;
    if (x >= W || y >= H || t >= T) return;

    const uint8_t* fr = in + static_cast<int64_t>(t) * H * W * 3;
    const int xm = max(x - 1, 0), xp = min(x + 1, W - 1);
    const int ym = max(y - 1, 0), yp = min(y + 1, H - 1);

    const uint8_t* pe = fr + (static_cast<int64_t>(y) * W + x) * 3;
    const uint8_t* pb = fr + (static_cast<int64_t>(ym) * W + x) * 3;
    const uint8_t* ph = fr + (static_cast<int64_t>(yp) * W + x) * 3;
    const uint8_t* pd = fr + (static_cast<int64_t>(y) * W + xm) * 3;
    const uint8_t* pf = fr + (static_cast<int64_t>(y) * W + xp) * 3;

    uint8_t* dst = out + (static_cast<int64_t>(t) * H * W + static_cast<int64_t>(y) * W + x) * 3;
    constexpr float inv255 = 1.0f / 255.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float e = static_cast<float>(pe[c]) * inv255;
        const float b = static_cast<float>(pb[c]) * inv255;
        const float h = static_cast<float>(ph[c]) * inv255;
        const float d = static_cast<float>(pd[c]) * inv255;
        const float f = static_cast<float>(pf[c]) * inv255;
        const float mn = fminf(e, fminf(fminf(b, h), fminf(d, f)));
        const float mx = fmaxf(e, fmaxf(fmaxf(b, h), fmaxf(d, f)));
        const float amp = sqrtf(fminf(mn, 1.0f - mx) / fmaxf(mx, 1e-5f));
        const float w = amp * peak;
        const float v = (e + w * (b + h + d + f)) / (1.0f + 4.0f * w);
        const int iv = static_cast<int>(fminf(fmaxf(v, 0.0f), 1.0f) * 255.0f + 0.5f);
        dst[c] = static_cast<uint8_t>(iv);
    }
}

}  // namespace

void vae21_im2col_3d_chunk_ndhwc(
    const bf16_t* in, bf16_t* col,
    int T_in, int H_in, int W_in, int Cin,
    int Ho, int Wo, int kT, int kH, int kW,
    int st, int sy, int sx, int pt, int py, int px,
    int m0, int chunk_m, hipStream_t stream) {
    const int K = kT * kH * kW * Cin;
    const int64_t total = static_cast<int64_t>(chunk_m) * K;
    im2col_3d_chunk_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in, col, T_in, H_in, W_in, Cin, Ho, Wo, kT, kH, kW, st, sy, sx, pt, py, px, m0, chunk_m, K);
}

void vae21_split_qkv_pack_ndhwc(
    const bf16_t* qkv, bf16_t* q_out, bf16_t* k_out, bf16_t* v_trans_out,
    int HW, int C, hipStream_t stream) {
    const int64_t total = static_cast<int64_t>(HW) * C;
    split_qkv_pack_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        qkv, q_out, k_out, v_trans_out, HW, C);
}

void vae21_u8_to_ndhwc(const uint8_t* rgb_u8, bf16_t* out_ndhwc, int T, int H, int W, hipStream_t stream) {
    const int64_t n = static_cast<int64_t>(T) * H * W * 3;
    u8_to_ndhwc_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(rgb_u8, out_ndhwc, n);
}

void vae21_ndhwc_to_u8(const bf16_t* in_ndhwc, uint8_t* rgb_u8, int T, int H, int W, hipStream_t stream) {
    const int64_t n = static_cast<int64_t>(T) * H * W * 3;
    ndhwc_to_u8_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(in_ndhwc, rgb_u8, n);
}

void vae21_rms_norm_ndhwc(const bf16_t* x, const bf16_t* gamma, bf16_t* out,
                          int N_pix, int C, bool apply_silu, hipStream_t stream) {
    const int blocks = (N_pix + 7) / 8;
    bias_rms_norm_ndhwc_kernel<<<blocks, 256, 0, stream>>>(x, nullptr, gamma, out, N_pix, C, apply_silu);
}

void vae21_bias_rms_norm_ndhwc(const bf16_t* x, const bf16_t* bias, const bf16_t* gamma,
                               bf16_t* out, int N_pix, int C, bool apply_silu, hipStream_t stream) {
    const int blocks = (N_pix + 7) / 8;
    bias_rms_norm_ndhwc_kernel<<<blocks, 256, 0, stream>>>(x, bias, gamma, out, N_pix, C, apply_silu);
}

void vae21_add_inplace_bf16(bf16_t* dst, const bf16_t* src, int64_t numel, hipStream_t stream) {
    add_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(dst, src, numel);
}

void vae21_add_bias_and_res_ndhwc(bf16_t* dst, const bf16_t* bias, const bf16_t* res,
                                  int N_pix, int C, hipStream_t stream) {
    const int64_t n = static_cast<int64_t>(N_pix) * C;
    add_bias_and_res_ndhwc_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(dst, bias, res, N_pix, C);
}

void vae21_add_bias_ndhwc(bf16_t* x, const bf16_t* bias, int N_pix, int C, hipStream_t stream) {
    const int64_t n = static_cast<int64_t>(N_pix) * C;
    add_bias_ndhwc_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(x, bias, N_pix, C);
}

void vae21_pad_spatial_0101_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream) {
    const int64_t n = static_cast<int64_t>(T) * (H + 1) * (W + 1) * C;
    pad_spatial_0101_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
}

void vae21_upsample_nearest2d_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream) {
    const int64_t n = static_cast<int64_t>(T) * (H * 2) * (W * 2) * C;
    upsample_nearest2d_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
}

void vae21_temporal_unpack_ndhwc(const bf16_t* in, bf16_t* out, int T, int H, int W, int C, hipStream_t stream) {
    const int64_t n = static_cast<int64_t>(2 * T) * H * W * C;
    temporal_unpack_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
}

void vae21_norm_mu_ndhwc_to_cfhw(const bf16_t* in_32ch_ndhwc, bf16_t* out_16ch_cfhw,
                                 const float* mean16, const float* inv_std16, int T, int H, int W, hipStream_t stream) {
    const int64_t n = static_cast<int64_t>(16) * T * H * W;
    norm_mu_ndhwc_to_cfhw_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
        in_32ch_ndhwc, out_16ch_cfhw, mean16, inv_std16, T, H, W);
}

void vae21_unnorm_cfhw_to_ndhwc(const bf16_t* in_16ch_cfhw, bf16_t* out_16ch_ndhwc,
                                const float* mean16, const float* inv_std16, int T, int H, int W, hipStream_t stream) {
    const int64_t n = static_cast<int64_t>(T) * H * W * 16;
    unnorm_cfhw_to_ndhwc_kernel<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(
        in_16ch_cfhw, out_16ch_ndhwc, mean16, inv_std16, T, H, W);
}

void vae21_softmax_inplace_f32(float* scores, int rows, int cols, float scale, hipStream_t stream) {
    softmax_rows_f32_kernel<<<rows, 256, 0, stream>>>(scores, rows, cols, scale);
}

void vae21_f32_to_bf16(const float* in, bf16_t* out, int64_t numel, hipStream_t stream) {
    f32_to_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(in, out, numel);
}

void vae21_bicubic_cas_u8(
    const uint8_t* in_rgb_u8, uint8_t* tmp_rgb_u8, uint8_t* out_rgb_u8,
    int T, int H_in, int W_in, int H_out, int W_out,
    float cas_strength, hipStream_t stream) {
    const dim3 block(16, 16, 1);
    const dim3 grid((W_out + 15) / 16, (H_out + 15) / 16, T);
    const bool do_up = (H_out != H_in || W_out != W_in);
    const bool do_cas = (cas_strength > 1e-4f);
    if (do_up && do_cas) {
        bicubic_upscale_u8_kernel<<<grid, block, 0, stream>>>(in_rgb_u8, tmp_rgb_u8, T, H_in, W_in, H_out, W_out);
        const float clamped = fminf(fmaxf(cas_strength, 0.0f), 1.0f);
        const float peak = -1.0f / (8.0f - 3.0f * clamped);
        cas_sharpen_u8_kernel<<<grid, block, 0, stream>>>(tmp_rgb_u8, out_rgb_u8, T, H_out, W_out, peak);
    } else if (do_up) {
        bicubic_upscale_u8_kernel<<<grid, block, 0, stream>>>(in_rgb_u8, out_rgb_u8, T, H_in, W_in, H_out, W_out);
    } else if (do_cas) {
        const float clamped = fminf(fmaxf(cas_strength, 0.0f), 1.0f);
        const float peak = -1.0f / (8.0f - 3.0f * clamped);
        cas_sharpen_u8_kernel<<<grid, block, 0, stream>>>(in_rgb_u8, out_rgb_u8, T, H_out, W_out, peak);
    } else if (in_rgb_u8 != out_rgb_u8) {
        (void)hipMemcpyAsync(out_rgb_u8, in_rgb_u8, static_cast<size_t>(T) * H_out * W_out * 3, hipMemcpyDeviceToDevice, stream);
    }
}

}  // namespace loxi
