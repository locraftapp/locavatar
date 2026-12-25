#include "joyai_vae.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace joyai {

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t philox_hash(uint64_t seed, uint64_t idx) {
    uint64_t x = seed ^ (idx * 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<uint32_t>(x ^ (x >> 31));
}

__device__ __forceinline__ float rand_normal(uint64_t seed, uint64_t idx) {
    uint32_t h1 = philox_hash(seed, idx * 2);
    uint32_t h2 = philox_hash(seed, idx * 2 + 1);
    float u1 = (float(h1) + 0.5f) * (1.0f / 4294967296.0f);
    float u2 = (float(h2) + 0.5f) * (1.0f / 4294967296.0f);
    return sqrtf(-2.0f * logf(fmaxf(u1, 1e-12f))) * cosf(6.283185307179586f * u2);
}

__global__ void u8_to_bf16_norm_kernel(const uint8_t* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(float(in[i]) * (1.0f / 127.5f) - 1.0f);
}

__global__ void bf16_to_u8_clamp_kernel(const __nv_bfloat16* __restrict__ in, uint8_t* __restrict__ out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(in[i]) * 0.5f + 0.5f;
    v = fminf(fmaxf(v, 0.0f), 1.0f) * 255.0f;
    int iv = __float2int_rn(v);
    out[i] = static_cast<uint8_t>(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
}

// PyTorch F.pixel_unshuffle(x, r): [N, C, H*r, W*r] -> [N, C*r*r, H, W] where out_c = c*r*r + dy*r + dx.
// In NHWC layout: in[t, y*r + dy, x*r + dx, c] -> out[t, y, x, c*r*r + dy*r + dx].
__global__ void pixel_unshuffle_nhwc_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
    int T, int H, int W, int C, int r) {
    const int oh = H / r;
    const int ow = W / r;
    const int Cout = C * r * r;
    const int64_t total = int64_t(T) * oh * ow * Cout;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int tmp = static_cast<int>(idx);
    const int co = tmp % Cout; tmp /= Cout;
    const int x = tmp % ow; tmp /= ow;
    const int y = tmp % oh;
    const int t = tmp / oh;
    const int c = co / (r * r);
    const int rem = co - c * (r * r);
    const int dy = rem / r;
    const int dx = rem - dy * r;
    const int64_t in_idx = (((int64_t(t) * H + (y * r + dy)) * W + (x * r + dx)) * C) + c;
    out[idx] = in[in_idx];
}

// PyTorch F.pixel_shuffle(x, r): [N, C_out*r*r, H, W] -> [N, C_out, H*r, W*r] where in_c = c*r*r + dy*r + dx.
__global__ void pixel_shuffle_nhwc_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
    int T, int H, int W, int C_out, int r) {
    const int oh = H * r;
    const int ow = W * r;
    const int C_in = C_out * r * r;
    const int64_t total = int64_t(T) * oh * ow * C_out;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int tmp = static_cast<int>(idx);
    const int c = tmp % C_out; tmp /= C_out;
    const int ox = tmp % ow; tmp /= ow;
    const int oy = tmp % oh;
    const int t = tmp / oh;
    const int y = oy / r, dy = oy - y * r;
    const int x = ox / r, dx = ox - x * r;
    const int ci = c * r * r + dy * r + dx;
    const int64_t in_idx = (((int64_t(t) * H + y) * W + x) * C_in) + ci;
    out[idx] = in[in_idx];
}

// joyai_vae.py:440 patchify(2): rearrange("b c t (h r1) (w r2) -> b (c r1 r2) t h w") -> out_c = c*4 + dy*2 + dx
__global__ void patchify2_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
    int T, int H, int W, int C) {
    const int oh = H >> 1;
    const int ow = W >> 1;
    const int Cout = C * 4;
    const int64_t total = int64_t(T) * oh * ow * Cout;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int tmp = static_cast<int>(idx);
    const int co = tmp % Cout; tmp /= Cout;
    const int x = tmp % ow; tmp /= ow;
    const int y = tmp % oh;
    const int t = tmp / oh;
    const int c = co >> 2;
    const int dy = (co >> 1) & 1;
    const int dx = co & 1;
    const int64_t in_idx = (((int64_t(t) * H + (y * 2 + dy)) * W + (x * 2 + dx)) * C) + c;
    out[idx] = in[in_idx];
}

// joyai_vae.py:446 unpatchify(2): rearrange("b (r1 r2 c) t h w -> b c t (h r1) (w r2)") -> in_c = (dy*2 + dx)*C_out + c
__global__ void unpatchify2_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
    int T, int H, int W, int C_out) {
    const int oh = H * 2;
    const int ow = W * 2;
    const int C_in = C_out * 4;
    const int64_t total = int64_t(T) * oh * ow * C_out;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int tmp = static_cast<int>(idx);
    const int c = tmp % C_out; tmp /= C_out;
    const int ox = tmp % ow; tmp /= ow;
    const int oy = tmp % oh;
    const int t = tmp / oh;
    const int y = oy >> 1, dy = oy & 1;
    const int x = ox >> 1, dx = ox & 1;
    const int ci = (dy * 2 + dx) * C_out + c;
    const int64_t in_idx = (((int64_t(t) * H + y) * W + x) * C_in) + ci;
    out[idx] = in[in_idx];
}

// XVAE RMSNorm: F.normalize(x, dim=C, eps=1e-12) * sqrt(C) * gamma (+ optional swish)
__global__ void xvae_rmsnorm_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ out,
    int N_pix, int C, bool apply_swish) {
    const int p = blockIdx.x;
    if (p >= N_pix) return;
    __shared__ float smem[32];
    const __nv_bfloat16* row = x + int64_t(p) * C;
    __nv_bfloat16* dst = out + int64_t(p) * C;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = __bfloat162float(row[c]);
        ss += v * v;
    }
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    ss = warp_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    float tot = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot = warp_sum(tot);
    if (threadIdx.x == 0) smem[0] = tot;
    __syncthreads();
    const float scale = sqrtf(float(C)) * rsqrtf(fmaxf(smem[0], 1e-24f));
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float y = __bfloat162float(row[c]) * scale * __bfloat162float(gamma[c]);
        if (apply_swish) y = y / (1.0f + expf(-y));
        dst[c] = __float2bfloat16(y);
    }
}

// Exact match to joyai_vae.py DownsampleBlock (lines 148-165):
// If temporal_ds && first_chunk: T_in==1 is duplicated to T_eff=2 (both index 0 and 1 read t=0).
// rearrange("b c (f r1) (h r2) (w r3) -> b (r1 r2 r3 c) f h w")
// shortcut_c = (((dt*2 + dy)*2 + dx) * C_in) + c  -> averaged in groups of group_size = (r1*4*C_in)/C_out
// conv_c_out = (((dt*2 + dy)*2 + dx) * C_conv) + c_conv where C_conv = C_out / (r1*4)
__global__ void xvae_downsample_rearrange_add_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ conv_out,
    __nv_bfloat16* __restrict__ out,
    int T_in, int H_in, int W_in,
    int C_in, int C_out,
    bool temporal_ds, bool first_chunk) {
    const int r1 = temporal_ds ? 2 : 1;
    const int factor = r1 * 4;
    const int T_eff = (temporal_ds && first_chunk) ? (T_in + 1) : T_in;
    const int T_out = T_eff / r1;
    const int H_out = H_in >> 1;
    const int W_out = W_in >> 1;
    const int C_conv = C_out / factor;
    const int group_size = (factor * C_in) / C_out;

    const int64_t total = int64_t(T_out) * H_out * W_out * C_out;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int tmp = static_cast<int>(idx);
    const int co = tmp % C_out; tmp /= C_out;
    const int ow = tmp % W_out; tmp /= W_out;
    const int oh = tmp % H_out;
    const int ot = tmp / H_out;

    // 1. Conv path: co = sub * C_conv + cc, sub = (dt*2 + dy)*2 + dx
    const int sub = co / C_conv;
    const int cc = co - sub * C_conv;
    const int dt = sub >> 2;
    const int dy = (sub >> 1) & 1;
    const int dx = sub & 1;
    int t_eff_c = ot * r1 + dt;
    int t_src_c = (temporal_ds && first_chunk) ? (t_eff_c == 0 ? 0 : t_eff_c - 1) : t_eff_c;
    const int64_t conv_idx = (((int64_t(t_src_c) * H_in + (oh * 2 + dy)) * W_in + (ow * 2 + dx)) * C_conv) + cc;
    float val = __bfloat162float(conv_out[conv_idx]);

    // 2. Shortcut path: average group_size channels [co*group_size .. (co+1)*group_size - 1]
    float sc_sum = 0.0f;
    const int flat_base = co * group_size;
    for (int g = 0; g < group_size; ++g) {
        const int flat = flat_base + g;
        const int s_sub = flat / C_in;
        const int s_c = flat - s_sub * C_in;
        const int s_dt = s_sub >> 2;
        const int s_dy = (s_sub >> 1) & 1;
        const int s_dx = s_sub & 1;
        int t_eff_s = ot * r1 + s_dt;
        int t_src_s = (temporal_ds && first_chunk) ? (t_eff_s == 0 ? 0 : t_eff_s - 1) : t_eff_s;
        const int64_t x_idx = (((int64_t(t_src_s) * H_in + (oh * 2 + s_dy)) * W_in + (ow * 2 + s_dx)) * C_in) + s_c;
        sc_sum += __bfloat162float(x_in[x_idx]);
    }
    out[idx] = __float2bfloat16(val + sc_sum / float(group_size));
}

// Exact match to joyai_vae.py UpsampleBlock (lines 176-192):
// shortcut = x.repeat_interleave(repeats, dim=1) -> rearrange("b (r1 r2 r3 c) f h w -> b c (f r1) (h r2) (w r3)")
// If temporal_us && first_chunk: drop t_full == 0, so T_out = T_in * r1 - 1.
__global__ void xvae_upsample_rearrange_add_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ conv_out,
    __nv_bfloat16* __restrict__ out,
    int T_in, int H_in, int W_in,
    int C_in, int C_out,
    bool temporal_us, bool first_chunk) {
    const int r1 = temporal_us ? 2 : 1;
    const int factor = r1 * 4;
    const int repeats = (factor * C_out) / C_in;
    const int T_skip = (temporal_us && first_chunk) ? 1 : 0;
    const int T_out = T_in * r1 - T_skip;
    const int H_out = H_in * 2;
    const int W_out = W_in * 2;
    const int C_conv = C_out * factor;

    const int64_t total = int64_t(T_out) * H_out * W_out * C_out;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int tmp = static_cast<int>(idx);
    const int co = tmp % C_out; tmp /= C_out;
    const int ox = tmp % W_out; tmp /= W_out;
    const int oy = tmp % H_out;
    const int ot = tmp / H_out;

    const int t_full = ot + T_skip;
    const int f = t_full / r1, dt = t_full - f * r1;
    const int h = oy >> 1, dy = oy & 1;
    const int w = ox >> 1, dx = ox & 1;
    const int flat_c = (((dt * 2 + dy) * 2 + dx) * C_out) + co;
    const int src_c = flat_c / repeats;

    const int64_t conv_idx = (((int64_t(f) * H_in + h) * W_in + w) * C_conv) + flat_c;
    const int64_t x_idx = (((int64_t(f) * H_in + h) * W_in + w) * C_in) + src_c;
    out[idx] = __float2bfloat16(__bfloat162float(conv_out[conv_idx]) + __bfloat162float(x_in[x_idx]));
}

__global__ void posterior_sample_norm_ndhwc_to_cthw_kernel(
    const __nv_bfloat16* __restrict__ params,
    const float* __restrict__ mean_buf,
    const float* __restrict__ inv_std_buf,
    __nv_bfloat16* __restrict__ out_cthw,
    int T, int H, int W, int C_lat,
    bool normalize, bool deterministic, uint64_t seed) {
    const int64_t total = int64_t(C_lat) * T * H * W;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t tmp = idx;
    const int w = static_cast<int>(tmp % W); tmp /= W;
    const int h = static_cast<int>(tmp % H); tmp /= H;
    const int t = static_cast<int>(tmp % T);
    const int c = static_cast<int>(tmp / T);

    const int64_t p_base = (((int64_t(t) * H + h) * W + w) * (C_lat * 2));
    float z = __bfloat162float(params[p_base + c]);
    if (!deterministic) {
        float lv = __bfloat162float(params[p_base + C_lat + c]);
        lv = fminf(fmaxf(lv, -30.0f), 20.0f);
        float std_v = expf(0.5f * lv);
        z += std_v * rand_normal(seed, idx);
    }
    if (normalize) {
        z = (z - mean_buf[c]) * inv_std_buf[c];
    }
    out_cthw[idx] = __float2bfloat16(z);
}

__global__ void denorm_cthw_kernel(
    const __nv_bfloat16* __restrict__ in_cthw,
    const float* __restrict__ mean_buf,
    const float* __restrict__ std_buf,
    __nv_bfloat16* __restrict__ out_cthw,
    int T, int H, int W, int C_lat) {
    const int64_t total = int64_t(C_lat) * T * H * W;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx / (int64_t(T) * H * W));
    float v = __bfloat162float(in_cthw[idx]) * std_buf[c] + mean_buf[c];
    out_cthw[idx] = __float2bfloat16(v);
}

__global__ void cthw_to_ndhwc_kernel(
    const __nv_bfloat16* __restrict__ in_cthw,
    __nv_bfloat16* __restrict__ out_ndhwc,
    int C, int T, int H, int W) {
    const int64_t total = int64_t(C) * T * H * W;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t tmp = idx;
    const int c = static_cast<int>(tmp % C); tmp /= C;
    const int w = static_cast<int>(tmp % W); tmp /= W;
    const int h = static_cast<int>(tmp % H);
    const int t = static_cast<int>(tmp / H);
    const int64_t src = (((int64_t(c) * T + t) * H + h) * W) + w;
    out_ndhwc[idx] = in_cthw[src];
}

__global__ void conv2d_3x3_nhwc_kernel(
    const __nv_bfloat16* __restrict__ in,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int N, int H, int W, int Cin, int Cout, bool relu) {
    const int64_t total = int64_t(N) * H * W * Cout;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int tmp = static_cast<int>(idx);
    const int co = tmp % Cout; tmp /= Cout;
    const int x = tmp % W; tmp /= W;
    const int y = tmp % H;
    const int n = tmp / H;

    float acc = bias ? __bfloat162float(bias[co]) : 0.0f;
    const __nv_bfloat16* w_co = w + int64_t(co) * 9 * Cin;
    for (int ky = -1; ky <= 1; ++ky) {
        const int iy = y + ky;
        if (iy < 0 || iy >= H) continue;
        for (int kx = -1; kx <= 1; ++kx) {
            const int ix = x + kx;
            if (ix < 0 || ix >= W) continue;
            const __nv_bfloat16* x_pix = in + (((int64_t(n) * H + iy) * W + ix) * Cin);
            const __nv_bfloat16* w_k = w_co + ((ky + 1) * 3 + (kx + 1)) * Cin;
            for (int ci = 0; ci < Cin; ++ci) {
                acc += __bfloat162float(x_pix[ci]) * __bfloat162float(w_k[ci]);
            }
        }
    }
    if (relu && acc < 0.0f) acc = 0.0f;
    out[idx] = __float2bfloat16(acc);
}

// Fused HeadResBlock: out = x + pw(relu(dw(x))) for small C=32 (1 thread per output pixel-channel)
__global__ void head_resblock_nhwc_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dw_w,
    const __nv_bfloat16* __restrict__ dw_b,
    const __nv_bfloat16* __restrict__ pw_w,
    const __nv_bfloat16* __restrict__ pw_b,
    __nv_bfloat16* __restrict__ out,
    int N, int H, int W, int C) {
    const int64_t pix = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_pix = int64_t(N) * H * W;
    if (pix >= total_pix) return;
    const int x_pos = static_cast<int>(pix % W);
    const int y_pos = static_cast<int>((pix / W) % H);
    const int n = static_cast<int>(pix / (int64_t(H) * W));

    float dw_out[32];
    for (int c = 0; c < C; ++c) {
        float acc = __bfloat162float(dw_b[c]);
        const __nv_bfloat16* wc = dw_w + c * 9;
        for (int ky = -1; ky <= 1; ++ky) {
            const int iy = y_pos + ky;
            if (iy < 0 || iy >= H) continue;
            for (int kx = -1; kx <= 1; ++kx) {
                const int ix = x_pos + kx;
                if (ix < 0 || ix >= W) continue;
                acc += __bfloat162float(x[(((int64_t(n) * H + iy) * W + ix) * C) + c]) *
                       __bfloat162float(wc[(ky + 1) * 3 + (kx + 1)]);
            }
        }
        dw_out[c] = acc > 0.0f ? acc : 0.0f;
    }
    const __nv_bfloat16* x_here = x + pix * C;
    __nv_bfloat16* out_here = out + pix * C;
    for (int co = 0; co < C; ++co) {
        float acc = __bfloat162float(pw_b[co]);
        const __nv_bfloat16* pw_row = pw_w + co * C;
        for (int ci = 0; ci < C; ++ci) {
            acc += dw_out[ci] * __bfloat162float(pw_row[ci]);
        }
        out_here[co] = __float2bfloat16(__bfloat162float(x_here[co]) + acc);
    }
}

// PyTorch F.interpolate(..., mode='bilinear', align_corners=False) on NHWC
__global__ void bilinear_upsample_nhwc_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int N, int H_in, int W_in, int H_out, int W_out, int C) {
    const int64_t total = int64_t(N) * H_out * W_out * C;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int tmp = static_cast<int>(idx);
    const int c = tmp % C; tmp /= C;
    const int ox = tmp % W_out; tmp /= W_out;
    const int oy = tmp % H_out;
    const int n = tmp / H_out;

    const float scale_y = float(H_in) / float(H_out);
    const float scale_x = float(W_in) / float(W_out);
    float fy = (float(oy) + 0.5f) * scale_y - 0.5f;
    float fx = (float(ox) + 0.5f) * scale_x - 0.5f;
    fy = fminf(fmaxf(fy, 0.0f), float(H_in - 1));
    fx = fminf(fmaxf(fx, 0.0f), float(W_in - 1));
    const int y0 = static_cast<int>(floorf(fy));
    const int x0 = static_cast<int>(floorf(fx));
    const int y1 = min(y0 + 1, H_in - 1);
    const int x1 = min(x0 + 1, W_in - 1);
    const float wy = fy - float(y0);
    const float wx = fx - float(x0);

    const int64_t base = int64_t(n) * H_in * W_in * C;
    float v00 = __bfloat162float(in[base + (int64_t(y0) * W_in + x0) * C + c]);
    float v01 = __bfloat162float(in[base + (int64_t(y0) * W_in + x1) * C + c]);
    float v10 = __bfloat162float(in[base + (int64_t(y1) * W_in + x0) * C + c]);
    float v11 = __bfloat162float(in[base + (int64_t(y1) * W_in + x1) * C + c]);
    float top = v00 + (v01 - v00) * wx;
    float bot = v10 + (v11 - v10) * wx;
    out[idx] = __float2bfloat16(top + (bot - top) * wy);
}

__global__ void add_clamp_bf16_kernel(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out, int64_t n, float lo, float hi) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(a[i]) + __bfloat162float(b[i]);
    out[i] = __float2bfloat16(fminf(fmaxf(v, lo), hi));
}

}  // namespace

void xvae_launch_u8_to_bf16_norm(const uint8_t* rgb_u8, __nv_bfloat16* out_bf16, int64_t numel, cudaStream_t stream) {
    u8_to_bf16_norm_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(rgb_u8, out_bf16, numel);
    cuda_check(cudaGetLastError(), "u8_to_bf16_norm");
}

void xvae_launch_bf16_to_u8_clamp(const __nv_bfloat16* px_bf16, uint8_t* rgb_u8, int64_t numel, cudaStream_t stream) {
    bf16_to_u8_clamp_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(px_bf16, rgb_u8, numel);
    cuda_check(cudaGetLastError(), "bf16_to_u8_clamp");
}

void xvae_launch_pixel_unshuffle_nhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, int r, cudaStream_t stream) {
    int64_t total = int64_t(T) * H * W * C;
    pixel_unshuffle_nhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C, r);
    cuda_check(cudaGetLastError(), "pixel_unshuffle_nhwc");
}

void xvae_launch_pixel_shuffle_nhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C_out, int r, cudaStream_t stream) {
    int64_t total = int64_t(T) * (H * r) * (W * r) * C_out;
    pixel_shuffle_nhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C_out, r);
    cuda_check(cudaGetLastError(), "pixel_shuffle_nhwc");
}

void xvae_launch_patchify2_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C, cudaStream_t stream) {
    int64_t total = int64_t(T) * H * W * C;
    patchify2_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C);
    cuda_check(cudaGetLastError(), "patchify2_ndhwc");
}

void xvae_launch_unpatchify2_ndhwc(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, int C_out, cudaStream_t stream) {
    int64_t total = int64_t(T) * (H * 2) * (W * 2) * C_out;
    unpatchify2_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, T, H, W, C_out);
    cuda_check(cudaGetLastError(), "unpatchify2_ndhwc");
}

void xvae_launch_rmsnorm_ndhwc(const __nv_bfloat16* x, const __nv_bfloat16* gamma, __nv_bfloat16* out, int N_pix, int C, bool apply_swish, cudaStream_t stream) {
    int threads = C <= 128 ? 128 : 256;
    xvae_rmsnorm_ndhwc_kernel<<<N_pix, threads, 0, stream>>>(x, gamma, out, N_pix, C, apply_swish);
    cuda_check(cudaGetLastError(), "xvae_rmsnorm_ndhwc");
}

void xvae_launch_downsample_rearrange_add(
    const __nv_bfloat16* x_in, const __nv_bfloat16* conv_out, __nv_bfloat16* out,
    int T_in, int H_in, int W_in, int C_in, int C_out,
    bool temporal_ds, bool first_chunk, cudaStream_t stream) {
    int r1 = temporal_ds ? 2 : 1;
    int T_eff = (temporal_ds && first_chunk) ? (T_in + 1) : T_in;
    int64_t total = int64_t(T_eff / r1) * (H_in >> 1) * (W_in >> 1) * C_out;
    xvae_downsample_rearrange_add_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        x_in, conv_out, out, T_in, H_in, W_in, C_in, C_out, temporal_ds, first_chunk);
    cuda_check(cudaGetLastError(), "xvae_downsample_rearrange_add");
}

void xvae_launch_upsample_rearrange_add(
    const __nv_bfloat16* x_in, const __nv_bfloat16* conv_out, __nv_bfloat16* out,
    int T_in, int H_in, int W_in, int C_in, int C_out,
    bool temporal_us, bool first_chunk, cudaStream_t stream) {
    int r1 = temporal_us ? 2 : 1;
    int T_skip = (temporal_us && first_chunk) ? 1 : 0;
    int64_t total = int64_t(T_in * r1 - T_skip) * (H_in * 2) * (W_in * 2) * C_out;
    xvae_upsample_rearrange_add_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        x_in, conv_out, out, T_in, H_in, W_in, C_in, C_out, temporal_us, first_chunk);
    cuda_check(cudaGetLastError(), "xvae_upsample_rearrange_add");
}

void xvae_launch_posterior_sample_norm_ndhwc_to_cthw(
    const __nv_bfloat16* params_128, const float* mean_64, const float* inv_std_64,
    __nv_bfloat16* out_cthw, int T, int H, int W, int C_lat,
    bool normalize, bool deterministic, uint64_t seed, cudaStream_t stream) {
    int64_t total = int64_t(C_lat) * T * H * W;
    posterior_sample_norm_ndhwc_to_cthw_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        params_128, mean_64, inv_std_64, out_cthw, T, H, W, C_lat, normalize, deterministic, seed);
    cuda_check(cudaGetLastError(), "posterior_sample_norm");
}

void xvae_launch_denorm_cthw(
    const __nv_bfloat16* in_cthw, const float* mean_64, const float* std_64,
    __nv_bfloat16* out_cthw, int T, int H, int W, int C_lat, cudaStream_t stream) {
    int64_t total = int64_t(C_lat) * T * H * W;
    denorm_cthw_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in_cthw, mean_64, std_64, out_cthw, T, H, W, C_lat);
    cuda_check(cudaGetLastError(), "denorm_cthw");
}

void xvae_launch_cthw_to_ndhwc(const __nv_bfloat16* in_cthw, __nv_bfloat16* out_ndhwc, int C, int T, int H, int W, cudaStream_t stream) {
    int64_t total = int64_t(C) * T * H * W;
    cthw_to_ndhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in_cthw, out_ndhwc, C, T, H, W);
    cuda_check(cudaGetLastError(), "cthw_to_ndhwc");
}

void xvae_launch_conv2d_3x3_nhwc(
    const __nv_bfloat16* in, const __nv_bfloat16* w_nhwc, const __nv_bfloat16* bias,
    __nv_bfloat16* out, int N, int H, int W, int Cin, int Cout, bool relu, cudaStream_t stream) {
    int64_t total = int64_t(N) * H * W * Cout;
    conv2d_3x3_nhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in, w_nhwc, bias, out, N, H, W, Cin, Cout, relu);
    cuda_check(cudaGetLastError(), "conv2d_3x3_nhwc");
}

void xvae_launch_head_resblock_nhwc(
    const __nv_bfloat16* x, const __nv_bfloat16* dw_w, const __nv_bfloat16* dw_b,
    const __nv_bfloat16* pw_w, const __nv_bfloat16* pw_b,
    __nv_bfloat16* out, int N, int H, int W, int C, cudaStream_t stream) {
    int64_t total_pix = int64_t(N) * H * W;
    head_resblock_nhwc_kernel<<<static_cast<int>((total_pix + 255) / 256), 256, 0, stream>>>(
        x, dw_w, dw_b, pw_w, pw_b, out, N, H, W, C);
    cuda_check(cudaGetLastError(), "head_resblock_nhwc");
}

void xvae_launch_bilinear_upsample_nhwc(
    const __nv_bfloat16* in, __nv_bfloat16* out,
    int N, int H_in, int W_in, int H_out, int W_out, int C, cudaStream_t stream) {
    int64_t total = int64_t(N) * H_out * W_out * C;
    bilinear_upsample_nhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in, out, N, H_in, W_in, H_out, W_out, C);
    cuda_check(cudaGetLastError(), "bilinear_upsample_nhwc");
}

void xvae_launch_add_clamp_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out,
    int64_t numel, float lo, float hi, cudaStream_t stream) {
    add_clamp_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(a, b, out, numel, lo, hi);
    cuda_check(cudaGetLastError(), "add_clamp_bf16");
}

}  // namespace joyai
