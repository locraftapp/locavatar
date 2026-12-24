#include "hip/hip_ops.h"
#include "hip/gfx1151_wmma.h"
#include "core/hip_runtime_ctx.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace h3::hip {
namespace {

using BF16 = __hip_bfloat16;
using FP16 = __half;
constexpr int kThreads = 256;
constexpr size_t kMaxIm2ColBytes = size_t{96} << 20; // 96 MiB cap per chunk

inline int blocks_for(int64_t n) { return static_cast<int>((n + kThreads - 1) / kThreads); }
inline void check_launch(const char* name) { hip_check(hipGetLastError(), name); }

// ---- Conv1D NCHW im2col: output [chunk_L, Cin_g * K] (row-major) ----
template <typename T>
__global__ void im2col_1d_ncl_kernel(const T* __restrict__ in, T* __restrict__ col,
                                     int Cin, int L, int K, int stride, int pad, int dilation,
                                     int out_l0, int chunk_l, int group_cin, int c_offset) {
    const int col_w = group_cin * K;
    const int64_t total = int64_t(chunk_l) * col_w;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int l_local = static_cast<int>(idx / col_w);
    const int ck = static_cast<int>(idx % col_w);
    const int c_local = ck / K;
    const int k = ck % K;
    const int il = (out_l0 + l_local) * stride - pad + k * dilation;
    if (il >= 0 && il < L) {
        col[idx] = in[int64_t(c_offset + c_local) * L + il];
    } else {
        col[idx] = T(0);
    }
}

// Scatter [chunk_l, Cout_g] (row-major) -> out [Cout, out_L] (NCL, with optional bias)
template <typename T>
__global__ void scatter_1d_ncl_kernel(const T* __restrict__ mat, const T* __restrict__ bias,
                                      T* __restrict__ out, int out_L, int out_l0, int chunk_l,
                                      int group_cout, int co_offset) {
    const int64_t total = int64_t(chunk_l) * group_cout;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int l_local = static_cast<int>(idx / group_cout);
    const int co_local = static_cast<int>(idx % group_cout);
    const int co = co_offset + co_local;
    float v;
    if constexpr (std::is_same_v<T, float>) {
        v = mat[idx] + (bias ? bias[co] : 0.f);
        out[int64_t(co) * out_L + (out_l0 + l_local)] = v;
    } else {
        v = __bfloat162float(mat[idx]) + (bias ? __bfloat162float(bias[co]) : 0.f);
        out[int64_t(co) * out_L + (out_l0 + l_local)] = __float2bfloat16(v);
    }
}

// ---- Conv2D FP32 NCHW im2col: [chunk_p, Cin * Kh * Kw] ----
__global__ void im2col_2d_nchw_f32_kernel(const float* __restrict__ in, float* __restrict__ col,
                                          int Cin, int H, int W, int Kh, int Kw, int stride, int pad,
                                          int out_H, int out_W, int p0, int chunk_p) {
    const int K_col = Cin * Kh * Kw;
    const int64_t total = int64_t(chunk_p) * K_col;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p_local = static_cast<int>(idx / K_col);
    const int p = p0 + p_local;
    const int oy = p / out_W;
    const int ox = p % out_W;
    const int rem = static_cast<int>(idx % K_col);
    const int c = rem / (Kh * Kw);
    const int khw = rem % (Kh * Kw);
    const int ky = khw / Kw;
    const int kx = khw % Kw;
    const int iy = oy * stride - pad + ky;
    const int ix = ox * stride - pad + kx;
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        col[idx] = in[(int64_t(c) * H + iy) * W + ix];
    } else {
        col[idx] = 0.f;
    }
}

__global__ void scatter_2d_nchw_f32_kernel(const float* __restrict__ mat, const float* __restrict__ bias,
                                           float* __restrict__ out, int Cout, int plane, int p0, int chunk_p) {
    const int64_t total = int64_t(chunk_p) * Cout;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p_local = static_cast<int>(idx / Cout);
    const int co = static_cast<int>(idx % Cout);
    out[int64_t(co) * plane + (p0 + p_local)] = mat[idx] + (bias ? bias[co] : 0.f);
}

// ---- Conv3D FP32 NCDHW im2col: [chunk_v, Cin * Kt * Kh * Kw] ----
__global__ void im2col_3d_ncdhw_f32_kernel(const float* __restrict__ in, float* __restrict__ col,
                                           int Cin, int T, int H, int W, int Kt, int Kh, int Kw, int pad,
                                           int out_T, int out_H, int out_W, int v0, int chunk_v) {
    const int khw = Kh * Kw;
    const int kthw = Kt * khw;
    const int K_col = Cin * kthw;
    const int64_t total = int64_t(chunk_v) * K_col;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int v_local = static_cast<int>(idx / K_col);
    const int v = v0 + v_local;
    const int ox = v % out_W;
    const int oy = (v / out_W) % out_H;
    const int ot = v / (out_H * out_W);
    const int rem = static_cast<int>(idx % K_col);
    const int c = rem / kthw;
    const int rem2 = rem % kthw;
    const int kt = rem2 / khw;
    const int ky = (rem2 % khw) / Kw;
    const int kx = rem2 % Kw;
    const int it = ot - pad + kt;
    const int iy = oy - pad + ky;
    const int ix = ox - pad + kx;
    if (it >= 0 && it < T && iy >= 0 && iy < H && ix >= 0 && ix < W) {
        col[idx] = in[(((int64_t(c) * T + it) * H + iy) * W) + ix];
    } else {
        col[idx] = 0.f;
    }
}

__global__ void scatter_3d_ncdhw_f32_kernel(const float* __restrict__ mat, const float* __restrict__ bias,
                                            float* __restrict__ out, int Cout, int vol, int v0, int chunk_v) {
    const int64_t total = int64_t(chunk_v) * Cout;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int v_local = static_cast<int>(idx / Cout);
    const int co = static_cast<int>(idx % Cout);
    out[int64_t(co) * vol + (v0 + v_local)] = mat[idx] + (bias ? bias[co] : 0.f);
}

// Vectorized uint4 (8 elements = 16 bytes) im2col_2d_nhwc when Cin % 8 == 0
__global__ void im2col_2d_nhwc_vec8_kernel(const uint4* __restrict__ in, uint4* __restrict__ col,
                                           int H, int W, int Cin8, int Kh, int Kw,
                                           int stride, int pad_t, int pad_l,
                                           int out_H, int out_W, int p0, int chunk_p) {
    const int K_col8 = Kh * Kw * Cin8;
    const int64_t total = int64_t(chunk_p) * K_col8;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p_local = static_cast<int>(idx / K_col8);
    const int rem = static_cast<int>(idx % K_col8);
    const int c8 = rem % Cin8;
    const int khw = rem / Cin8;
    const int ky = khw / Kw;
    const int kx = khw % Kw;
    const int p = p0 + p_local;
    const int n = p / (out_H * out_W);
    const int rem_p = p % (out_H * out_W);
    const int oy = rem_p / out_W;
    const int ox = rem_p % out_W;
    const int iy = oy * stride - pad_t + ky;
    const int ix = ox * stride - pad_l + kx;
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        col[idx] = in[(((int64_t(n) * H + iy) * W + ix) * Cin8) + c8];
    } else {
        col[idx] = uint4{};
    }
}

// Block-per-voxel vectorized uint4 (8 elements = 16 bytes) im2col_3d_ndhwc when Cin % 8 == 0.
// Eliminates per-element 3D coordinate divisions for full memory bandwidth on LightVAE.
__global__ void im2col_3d_ndhwc_vec8_kernel(const uint4* __restrict__ in, uint4* __restrict__ col,
                                            int T, int H, int W, int Cin8, int Kt, int Kh, int Kw,
                                            int pad_t, int pad_h, int pad_w,
                                            int out_T, int out_H, int out_W, int v0, int chunk_v) {
    const int v_local = blockIdx.x;
    if (v_local >= chunk_v) return;
    const int v = v0 + v_local;
    const int hw = out_H * out_W;
    const int vol = out_T * hw;
    const int n = v / vol;
    const int rem_v = v - n * vol;
    const int ot = rem_v / hw;
    const int rem_hw = rem_v - ot * hw;
    const int oy = rem_hw / out_W;
    const int ox = rem_hw - oy * out_W;

    const int K_col8 = Kt * Kh * Kw * Cin8;
    uint4* dst = col + int64_t(v_local) * K_col8;
    const uint4* in_n = in + int64_t(n) * T * H * W * Cin8;

    const int taps = Kt * Kh * Kw;
    for (int idx = threadIdx.x; idx < K_col8; idx += blockDim.x) {
        const int tap = idx / Cin8;
        const int c8 = idx - tap * Cin8;
        const int kt = tap / (Kh * Kw);
        const int rem_k = tap - kt * (Kh * Kw);
        const int ky = rem_k / Kw;
        const int kx = rem_k - ky * Kw;
        const int it = ot - pad_t + kt;
        const int iy = oy - pad_h + ky;
        const int ix = ox - pad_w + kx;
        if (it >= 0 && it < T && iy >= 0 && iy < H && ix >= 0 && ix < W) {
            dst[idx] = in_n[(((int64_t(it) * H + iy) * W + ix) * Cin8) + c8];
        } else {
            dst[idx] = uint4{};
        }
    }
    (void)taps;
}

// ---- Conv2D NHWC im2col (BF16 or FP16): [chunk_p, Kh * Kw * Cin] ----
template <typename T>
__global__ void im2col_2d_nhwc_kernel(const T* __restrict__ in, T* __restrict__ col,
                                      int H, int W, int Cin, int Kh, int Kw,
                                      int stride, int pad_t, int pad_l,
                                      int out_H, int out_W, int p0, int chunk_p) {
    const int K_col = Kh * Kw * Cin;
    const int64_t total = int64_t(chunk_p) * K_col;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int p_local = static_cast<int>(idx / K_col);
    const int rem = static_cast<int>(idx % K_col);
    const int c = rem % Cin;
    const int khw = rem / Cin;
    const int ky = khw / Kw;
    const int kx = khw % Kw;
    const int p = p0 + p_local;
    const int n = p / (out_H * out_W);
    const int rem_p = p % (out_H * out_W);
    const int oy = rem_p / out_W;
    const int ox = rem_p % out_W;
    const int iy = oy * stride - pad_t + ky;
    const int ix = ox * stride - pad_l + kx;
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
        col[idx] = in[(((int64_t(n) * H + iy) * W + ix) * Cin) + c];
    } else {
        col[idx] = T(0);
    }
}

// ---- Conv3D NDHWC im2col (BF16): [chunk_v, Kt * Kh * Kw * Cin] ----
__global__ void im2col_3d_ndhwc_bf16_kernel(const BF16* __restrict__ in, BF16* __restrict__ col,
                                            int T, int H, int W, int Cin, int Kt, int Kh, int Kw,
                                            int pad_t, int pad_h, int pad_w,
                                            int out_T, int out_H, int out_W, int v0, int chunk_v) {
    const int K_col = Kt * Kh * Kw * Cin;
    const int64_t total = int64_t(chunk_v) * K_col;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int v_local = static_cast<int>(idx / K_col);
    const int rem = static_cast<int>(idx % K_col);
    const int c = rem % Cin;
    const int tap = rem / Cin;
    const int kx = tap % Kw;
    const int ky = (tap / Kw) % Kh;
    const int kt = tap / (Kh * Kw);
    const int v = v0 + v_local;
    const int vol = out_T * out_H * out_W;
    const int n = v / vol;
    const int rem_v = v % vol;
    const int ox = rem_v % out_W;
    const int oy = (rem_v / out_W) % out_H;
    const int ot = rem_v / (out_H * out_W);
    const int it = ot - pad_t + kt;
    const int iy = oy - pad_h + ky;
    const int ix = ox - pad_w + kx;
    if (it >= 0 && it < T && iy >= 0 && iy < H && ix >= 0 && ix < W) {
        col[idx] = in[((((int64_t(n) * T + it) * H + iy) * W + ix) * Cin) + c];
    } else {
        col[idx] = BF16(0);
    }
}

__global__ void bias_lrelu_fp16_kernel(FP16* __restrict__ y, const FP16* __restrict__ bias,
                                       int64_t total, int Cout, bool apply_lrelu, float slope) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float v = __half2float(y[idx]) + (bias ? __half2float(bias[idx % Cout]) : 0.f);
    if (apply_lrelu && v < 0.f) v *= slope;
    y[idx] = __float2half(v);
}

__global__ void bias_bf16_cl_kernel(BF16* __restrict__ y, const BF16* __restrict__ bias,
                                    int64_t total, int Cout) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __bfloat162float(bias[idx % Cout]));
}

// ---- Weight layout transposes (run once at model load) ----
template <typename T>
__global__ void transpose_oihw_ohwi_kernel(const T* in, T* out, int64_t total, int Cin, int Kh, int Kw) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % Cin);
    int64_t t = idx / Cin;
    const int kw = static_cast<int>(t % Kw);
    t /= Kw;
    const int kh = static_cast<int>(t % Kh);
    const int64_t co = t / Kh;
    out[idx] = in[((co * Cin + c) * Kh + kh) * Kw + kw];
}

template <typename T>
__global__ void transpose_oithw_othwi_kernel(const T* in, T* out, int64_t total, int Cin, int Kt, int Kh, int Kw) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % Cin);
    int64_t t = idx / Cin;
    const int kw = static_cast<int>(t % Kw);
    t /= Kw;
    const int kh = static_cast<int>(t % Kh);
    t /= Kh;
    const int kt = static_cast<int>(t % Kt);
    const int64_t co = t / Kt;
    out[idx] = in[(((co * Cin + c) * Kt + kt) * Kh + kh) * Kw + kw];
}

// ---- Snake1d & Volume GroupNorm + SiLU ----
__global__ void snake1d_kernel(const float* x, const float* a, float* y, int64_t count, int channels, int length) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float alpha = a[(i / length) % channels];
    float s = sinf(alpha * x[i]);
    y[i] = x[i] + s * s / (alpha + 1e-9f);
}

__global__ void volume_norm_kernel(const float* input, const float* weight, const float* bias,
                                   const float* residual, float* output, int channels, int volume) {
    __shared__ double reduce[256];
    const int lane = threadIdx.x, group_channels = channels / 32;
    const int count = group_channels * volume;
    const int64_t base = int64_t(blockIdx.x) * count;
    double sum = 0.0;
    for (int index = lane; index < count; index += 256) sum += input[base + index];
    reduce[lane] = sum;
    __syncthreads();
    for (int offset = 128; offset; offset /= 2) {
        if (lane < offset) reduce[lane] += reduce[lane + offset];
        __syncthreads();
    }
    const float mean = float(reduce[0] / count);
    __syncthreads();
    sum = 0.0;
    for (int index = lane; index < count; index += 256) {
        const double delta = double(input[base + index]) - mean;
        sum += delta * delta;
    }
    reduce[lane] = sum;
    __syncthreads();
    for (int offset = 128; offset; offset /= 2) {
        if (lane < offset) reduce[lane] += reduce[lane + offset];
        __syncthreads();
    }
    const float inv = rsqrtf(float(reduce[0] / count) + 1e-5f);
    for (int index = lane; index < count; index += 256) {
        const int channel = (blockIdx.x % 32) * group_channels + index / volume;
        const int64_t at = base + index;
        float normalized = fmaf(input[at], inv * weight[channel], fmaf(-mean, inv * weight[channel], bias[channel]));
        if (residual) normalized += residual[at];
        output[at] = normalized / (1.f + expf(-normalized));
    }
}

// ---- Video VAE helpers ----
__global__ void vae_encode_patchify_kernel(const float* __restrict__ in, BF16* __restrict__ out,
                                           int H2, int W2) {
    const int H = H2 * 2, W = W2 * 2;
    const int64_t plane = int64_t(H) * W;
    const int64_t total = int64_t(H2) * W2 * 12;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int oc = static_cast<int>(idx % 12);
    const int64_t p = idx / 12;
    const int ox = static_cast<int>(p % W2);
    const int oy = static_cast<int>(p / W2);
    const int c = oc / 4;
    const int wx = (oc >> 1) & 1;
    const int hy = oc & 1;
    const int iy = oy * 2 + hy;
    const int ix = ox * 2 + wx;
    out[idx] = __float2bfloat16(in[c * plane + int64_t(iy) * W + ix]);
}

__global__ void vae_encode_shortcut_kernel(const BF16* __restrict__ in, BF16* __restrict__ out,
                                           int Cin, int Cout, int out_H, int out_W,
                                           int spatial, int temporal) {
    // in: [1, 1, in_H, in_W, Cin] NDHWC (T_in == 1)
    // out: [1, 1, out_H, out_W, Cout] NDHWC
    const int in_H = out_H * spatial, in_W = out_W * spatial;
    const int group_size = (Cin * temporal * spatial * spatial) / Cout;
    const int64_t total = int64_t(out_H) * out_W * Cout;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int oc = static_cast<int>(idx % Cout);
    const int64_t p = idx / Cout;
    const int ox = static_cast<int>(p % out_W);
    const int oy = static_cast<int>(p / out_W);
    const int ss = spatial * spatial;
    const int tss = temporal * ss;
    float sum = 0.f;
    const int base_flat = oc * group_size;
    for (int g = 0; g < group_size; ++g) {
        const int flat = base_flat + g;
        const int ic = flat / tss;
        const int rem = flat % tss;
        const int tr = rem / ss;
        const int rem2 = rem % ss;
        const int sy = rem2 / spatial;
        const int sx = rem2 % spatial;
        // When temporal == 2, tr == 0 is the zero-padded front frame, tr == 1 is the real frame.
        if (temporal == 1 || tr == 1) {
            const int iy = oy * spatial + sy;
            const int ix = ox * spatial + sx;
            sum += __bfloat162float(in[(int64_t(iy) * in_W + ix) * Cin + ic]);
        }
    }
    out[idx] = __float2bfloat16(sum / float(group_size));
}

__global__ void vae_encode_finish_kernel(const BF16* __restrict__ in_ndhwc, const BF16* __restrict__ mean,
                                         const BF16* __restrict__ inv_std, float* __restrict__ out_ncthw,
                                         int in_C, int out_C, int plane) {
    const int64_t total = int64_t(out_C) * plane;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx / plane);
    const int p = static_cast<int>(idx % plane);
    float v = __bfloat162float(in_ndhwc[int64_t(p) * in_C + c]);
    float m = __bfloat162float(mean[c]);
    float is = __bfloat162float(inv_std[c]);
    out_ncthw[idx] = __bfloat162float(__float2bfloat16((v - m) * is));
}

template <typename InT>
__global__ void vae_decode_prep_kernel(const InT* __restrict__ in_ncthw, const BF16* __restrict__ mean,
                                       const BF16* __restrict__ std_v, BF16* __restrict__ out_ndhwc,
                                       int C, int T, int plane) {
    const int64_t vol = int64_t(T) * plane;
    const int64_t total = int64_t(C) * vol;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % C);
    const int64_t v_idx = idx / C;
    float x;
    if constexpr (std::is_same_v<InT, float>) x = __bfloat162float(__float2bfloat16(in_ncthw[int64_t(c) * vol + v_idx]));
    else x = __bfloat162float(in_ncthw[int64_t(c) * vol + v_idx]);
    float res = x * __bfloat162float(std_v[c]) + __bfloat162float(mean[c]);
    out_ndhwc[idx] = __float2bfloat16(res);
}

__global__ void upsample_nearest_2x_nhwc_bf16_kernel(const BF16* __restrict__ in, BF16* __restrict__ out,
                                                     int N, int H, int W, int C) {
    const int out_H = H * 2, out_W = W * 2;
    const int64_t total = int64_t(N) * out_H * out_W * C;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % C);
    const int64_t p = idx / C;
    const int ox = static_cast<int>(p % out_W);
    const int64_t p2 = p / out_W;
    const int oy = static_cast<int>(p2 % out_H);
    const int n = static_cast<int>(p2 / out_H);
    const int iy = oy >> 1, ix = ox >> 1;
    out[idx] = in[(((int64_t(n) * H + iy) * W + ix) * C) + c];
}

__global__ void nanovsr_prep_kernel(const float* __restrict__ src_nchw,
                                    FP16* __restrict__ dst_nchw, FP16* __restrict__ dst_nhwc,
                                    int F, int H, int W) {
    const int64_t plane = int64_t(H) * W;
    const int64_t total = int64_t(F) * 3 * plane;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float v = (fminf(1.f, fmaxf(-1.f, src_nchw[idx])) + 1.f) * 0.5f;
    const FP16 h = __float2half(v);
    dst_nchw[idx] = h;
    const int64_t p = idx % plane;
    const int64_t fc = idx / plane;
    const int c = static_cast<int>(fc % 3);
    const int64_t f = fc / 3;
    dst_nhwc[(f * plane + p) * 3 + c] = h;
}

__global__ void nanovsr_finalize_4x_kernel(const FP16* __restrict__ conv_nhwc, const FP16* __restrict__ in_nchw,
                                           float* __restrict__ out_nchw, int in_h, int in_w) {
    const int out_h = in_h * 4, out_w = in_w * 4;
    const int64_t plane_out = int64_t(out_h) * out_w;
    const int64_t plane_in = int64_t(in_h) * in_w;
    const int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= plane_out) return;
    const int oh = static_cast<int>(p / out_w);
    const int ow = static_cast<int>(p % out_w);
    const float sy = fmaxf(0.f, fminf(float(in_h - 1), (oh + 0.5f) * 0.25f - 0.5f));
    const float sx = fmaxf(0.f, fminf(float(in_w - 1), (ow + 0.5f) * 0.25f - 0.5f));
    const int y0 = int(sy), x0 = int(sx);
    const int y1 = min(y0 + 1, in_h - 1), x1 = min(x0 + 1, in_w - 1);
    const float wy = sy - y0, wx = sx - x0;
    const float w00 = (1.f - wy) * (1.f - wx), w01 = (1.f - wy) * wx;
    const float w10 = wy * (1.f - wx), w11 = wy * wx;
    const int64_t i00 = int64_t(y0) * in_w + x0;
    const int64_t i01 = int64_t(y0) * in_w + x1;
    const int64_t i10 = int64_t(y1) * in_w + x0;
    const int64_t i11 = int64_t(y1) * in_w + x1;
    const FP16* cptr = conv_nhwc + p * 3;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const FP16* ch = in_nchw + c * plane_in;
        float bil = w00 * __half2float(ch[i00]) + w01 * __half2float(ch[i01]) +
                    w10 * __half2float(ch[i10]) + w11 * __half2float(ch[i11]);
        float v = __half2float(cptr[c]) + bil;
        out_nchw[c * plane_out + p] = v * 2.f - 1.f;
    }
}

} // namespace

Tensor conv1d_fp32(const Tensor& x, const Tensor& w, const Tensor& bias,
                   int stride, int padding, int dilation) {
    const int N = static_cast<int>(x.size(0));
    const int Cin = static_cast<int>(x.size(1));
    const int L = static_cast<int>(x.size(2));
    const int Cout = static_cast<int>(w.size(0));
    const int K = static_cast<int>(w.size(2));
    const int out_L = (L + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    if (out_L <= 0) throw std::invalid_argument("conv1d_fp32 invalid output length");
    Tensor out({N, Cout, out_L}, DataType::FP32, Backend::HIP);

    const int K_col = Cin * K;
    const size_t bytes_per_l = size_t(K_col + Cout) * sizeof(float);
    const int max_chunk = std::max(1, std::min(out_L, static_cast<int>(kMaxIm2ColBytes / std::max<size_t>(1, bytes_per_l))));
    const size_t col_bytes = size_t(max_chunk) * K_col * sizeof(float);
    const size_t mat_bytes = size_t(max_chunk) * Cout * sizeof(float);
    auto* scratch = static_cast<char*>(gpu_im2col_scratch(col_bytes + mat_bytes));
    auto* col_ptr = reinterpret_cast<float*>(scratch);
    auto* mat_ptr = reinterpret_cast<float*>(scratch + col_bytes);

    const float one = 1.f, zero = 0.f;
    const auto* w_ptr = static_cast<const float*>(w.data());
    const auto* b_ptr = bias.defined() ? static_cast<const float*>(bias.data()) : nullptr;

    for (int n = 0; n < N; ++n) {
        const auto* x_n = static_cast<const float*>(x.data()) + int64_t(n) * Cin * L;
        auto* y_n = static_cast<float*>(out.data()) + int64_t(n) * Cout * out_L;
        for (int l0 = 0; l0 < out_L; l0 += max_chunk) {
            const int cl = std::min(max_chunk, out_L - l0);
            im2col_1d_ncl_kernel<float><<<blocks_for(int64_t(cl) * K_col), kThreads>>>(
                x_n, col_ptr, Cin, L, K, stride, padding, dilation, l0, cl, Cin, 0);
            check_launch("im2col_1d_fp32");
            // mat[cl, Cout] = col[cl, K_col] * w[Cout, K_col]^T
            hipblas_check(hipblasSgemm(
                hipblas_handle(), HIPBLAS_OP_T, HIPBLAS_OP_N,
                Cout, cl, K_col,
                &one, w_ptr, K_col, col_ptr, K_col, &zero, mat_ptr, Cout), "conv1d_fp32 Sgemm");
            scatter_1d_ncl_kernel<float><<<blocks_for(int64_t(cl) * Cout), kThreads>>>(
                mat_ptr, b_ptr, y_n, out_L, l0, cl, Cout, 0);
            check_launch("scatter_1d_fp32");
        }
    }
    return out;
}

Tensor conv1d_bf16(const Tensor& x, const Tensor& w, const Tensor& bias,
                   int stride, int padding, int dilation, int groups) {
    const int N = static_cast<int>(x.size(0));
    const int Cin = static_cast<int>(x.size(1));
    const int L = static_cast<int>(x.size(2));
    const int Cout = static_cast<int>(w.size(0));
    const int K = static_cast<int>(w.size(2));
    const int out_L = (L + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    if (out_L <= 0 || Cin % groups != 0 || Cout % groups != 0)
        throw std::invalid_argument("conv1d_bf16 invalid shape or groups");
    Tensor out({N, Cout, out_L}, DataType::BF16, Backend::HIP);

    const int g_cin = Cin / groups;
    const int g_cout = Cout / groups;
    const int K_col = g_cin * K;
    const size_t bytes_per_l = size_t(K_col + g_cout) * sizeof(BF16);
    const int max_chunk = std::max(1, std::min(out_L, static_cast<int>(kMaxIm2ColBytes / std::max<size_t>(1, bytes_per_l))));
    const size_t col_bytes = ((size_t(max_chunk) * K_col * sizeof(BF16)) + 255) & ~size_t(255);
    const size_t mat_bytes = size_t(max_chunk) * g_cout * sizeof(BF16);
    auto* scratch = static_cast<char*>(gpu_im2col_scratch(col_bytes + mat_bytes));
    auto* col_ptr = reinterpret_cast<BF16*>(scratch);
    auto* mat_ptr = reinterpret_cast<BF16*>(scratch + col_bytes);

    const float one = 1.f, zero = 0.f;
    const auto* w_base = static_cast<const BF16*>(w.data());
    const auto* b_ptr = bias.defined() ? static_cast<const BF16*>(bias.data()) : nullptr;

    for (int n = 0; n < N; ++n) {
        const auto* x_n = static_cast<const BF16*>(x.data()) + int64_t(n) * Cin * L;
        auto* y_n = static_cast<BF16*>(out.data()) + int64_t(n) * Cout * out_L;
        for (int g = 0; g < groups; ++g) {
            const auto* w_g = w_base + int64_t(g) * g_cout * K_col;
            for (int l0 = 0; l0 < out_L; l0 += max_chunk) {
                const int cl = std::min(max_chunk, out_L - l0);
                im2col_1d_ncl_kernel<BF16><<<blocks_for(int64_t(cl) * K_col), kThreads>>>(
                    x_n, col_ptr, Cin, L, K, stride, padding, dilation, l0, cl, g_cin, g * g_cin);
                check_launch("im2col_1d_bf16");
                if (wmma::supported() && K_col >= 16 && int64_t(cl) * g_cout >= 256) {
                    wmma::bf16_gemm_nt(col_ptr, w_g, nullptr, mat_ptr, cl, g_cout, K_col);
                } else {
                    hipblas_check(hipblasGemmEx(
                        hipblas_handle(), HIPBLAS_OP_T, HIPBLAS_OP_N,
                        g_cout, cl, K_col,
                        &one, w_g, HIP_R_16BF, K_col, col_ptr, HIP_R_16BF, K_col,
                        &zero, mat_ptr, HIP_R_16BF, g_cout,
                        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "conv1d_bf16 GemmEx");
                }
                scatter_1d_ncl_kernel<BF16><<<blocks_for(int64_t(cl) * g_cout), kThreads>>>(
                    mat_ptr, b_ptr, y_n, out_L, l0, cl, g_cout, g * g_cout);
                check_launch("scatter_1d_bf16");
            }
        }
    }
    return out;
}

Tensor conv2d_fp32_nchw(const Tensor& x, const Tensor& w, const Tensor& bias, int stride, int pad) {
    const int N = static_cast<int>(x.size(0));
    const int Cin = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int Cout = static_cast<int>(w.size(0));
    const int Kh = static_cast<int>(w.size(2));
    const int Kw = static_cast<int>(w.size(3));
    const int out_H = (H + 2 * pad - Kh) / stride + 1;
    const int out_W = (W + 2 * pad - Kw) / stride + 1;
    const int plane = out_H * out_W;
    Tensor out({N, Cout, out_H, out_W}, DataType::FP32, Backend::HIP);

    const int K_col = Cin * Kh * Kw;
    const size_t bytes_per_p = size_t(K_col + Cout) * sizeof(float);
    const int max_chunk = std::max(1, std::min(plane, static_cast<int>(kMaxIm2ColBytes / std::max<size_t>(1, bytes_per_p))));
    const size_t col_bytes = size_t(max_chunk) * K_col * sizeof(float);
    const size_t mat_bytes = size_t(max_chunk) * Cout * sizeof(float);
    auto* scratch = static_cast<char*>(gpu_im2col_scratch(col_bytes + mat_bytes));
    auto* col_ptr = reinterpret_cast<float*>(scratch);
    auto* mat_ptr = reinterpret_cast<float*>(scratch + col_bytes);

    const float one = 1.f, zero = 0.f;
    const auto* w_ptr = static_cast<const float*>(w.data());
    const auto* b_ptr = bias.defined() ? static_cast<const float*>(bias.data()) : nullptr;

    for (int n = 0; n < N; ++n) {
        const auto* x_n = static_cast<const float*>(x.data()) + int64_t(n) * Cin * H * W;
        auto* y_n = static_cast<float*>(out.data()) + int64_t(n) * Cout * plane;
        for (int p0 = 0; p0 < plane; p0 += max_chunk) {
            const int cp = std::min(max_chunk, plane - p0);
            im2col_2d_nchw_f32_kernel<<<blocks_for(int64_t(cp) * K_col), kThreads>>>(
                x_n, col_ptr, Cin, H, W, Kh, Kw, stride, pad, out_H, out_W, p0, cp);
            check_launch("im2col_2d_f32");
            hipblas_check(hipblasSgemm(
                hipblas_handle(), HIPBLAS_OP_T, HIPBLAS_OP_N,
                Cout, cp, K_col,
                &one, w_ptr, K_col, col_ptr, K_col, &zero, mat_ptr, Cout), "conv2d_f32 Sgemm");
            scatter_2d_nchw_f32_kernel<<<blocks_for(int64_t(cp) * Cout), kThreads>>>(
                mat_ptr, b_ptr, y_n, Cout, plane, p0, cp);
            check_launch("scatter_2d_f32");
        }
    }
    return out;
}

Tensor conv3d_fp32_ncdhw(const Tensor& x, const Tensor& w, const Tensor& bias, int pad) {
    const int N = static_cast<int>(x.size(0));
    const int Cin = static_cast<int>(x.size(1));
    const int T = static_cast<int>(x.size(2));
    const int H = static_cast<int>(x.size(3));
    const int W = static_cast<int>(x.size(4));
    const int Cout = static_cast<int>(w.size(0));
    const int Kt = static_cast<int>(w.size(2));
    const int Kh = static_cast<int>(w.size(3));
    const int Kw = static_cast<int>(w.size(4));
    const int out_T = T + 2 * pad - Kt + 1;
    const int out_H = H + 2 * pad - Kh + 1;
    const int out_W = W + 2 * pad - Kw + 1;
    const int vol = out_T * out_H * out_W;
    Tensor out({N, Cout, out_T, out_H, out_W}, DataType::FP32, Backend::HIP);

    const int K_col = Cin * Kt * Kh * Kw;
    const size_t bytes_per_v = size_t(K_col + Cout) * sizeof(float);
    const int max_chunk = std::max(1, std::min(vol, static_cast<int>(kMaxIm2ColBytes / std::max<size_t>(1, bytes_per_v))));
    const size_t col_bytes = size_t(max_chunk) * K_col * sizeof(float);
    const size_t mat_bytes = size_t(max_chunk) * Cout * sizeof(float);
    auto* scratch = static_cast<char*>(gpu_im2col_scratch(col_bytes + mat_bytes));
    auto* col_ptr = reinterpret_cast<float*>(scratch);
    auto* mat_ptr = reinterpret_cast<float*>(scratch + col_bytes);

    const float one = 1.f, zero = 0.f;
    const auto* w_ptr = static_cast<const float*>(w.data());
    const auto* b_ptr = bias.defined() ? static_cast<const float*>(bias.data()) : nullptr;

    for (int n = 0; n < N; ++n) {
        const auto* x_n = static_cast<const float*>(x.data()) + int64_t(n) * Cin * T * H * W;
        auto* y_n = static_cast<float*>(out.data()) + int64_t(n) * Cout * vol;
        for (int v0 = 0; v0 < vol; v0 += max_chunk) {
            const int cv = std::min(max_chunk, vol - v0);
            im2col_3d_ncdhw_f32_kernel<<<blocks_for(int64_t(cv) * K_col), kThreads>>>(
                x_n, col_ptr, Cin, T, H, W, Kt, Kh, Kw, pad, out_T, out_H, out_W, v0, cv);
            check_launch("im2col_3d_f32");
            hipblas_check(hipblasSgemm(
                hipblas_handle(), HIPBLAS_OP_T, HIPBLAS_OP_N,
                Cout, cv, K_col,
                &one, w_ptr, K_col, col_ptr, K_col, &zero, mat_ptr, Cout), "conv3d_f32 Sgemm");
            scatter_3d_ncdhw_f32_kernel<<<blocks_for(int64_t(cv) * Cout), kThreads>>>(
                mat_ptr, b_ptr, y_n, Cout, vol, v0, cv);
            check_launch("scatter_3d_f32");
        }
    }
    return out;
}

Tensor conv2d_bf16_nhwc(const Tensor& x, const Tensor& w_nhwc, const Tensor& bias,
                        int stride, int pad_top, int pad_bottom, int pad_left, int pad_right,
                        bool packed_w) {
    // x: [N, H, W, Cin], w_nhwc: [Cout, Kh, Kw, Cin]
    const int N = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    const int W = static_cast<int>(x.size(2));
    const int Cin = static_cast<int>(x.size(3));
    const int Cout = static_cast<int>(w_nhwc.size(0));
    const int Kh = static_cast<int>(w_nhwc.size(1));
    const int Kw = static_cast<int>(w_nhwc.size(2));
    const int out_H = (H + pad_top + pad_bottom - Kh) / stride + 1;
    const int out_W = (W + pad_left + pad_right - Kw) / stride + 1;
    Tensor out({N, out_H, out_W, Cout}, DataType::BF16, Backend::HIP);

    const int64_t total_p = int64_t(N) * out_H * out_W;
    // Fast path for 1x1 stride-1 unpadded conv: direct GEMM!
    if (Kh == 1 && Kw == 1 && stride == 1 && pad_top == 0 && pad_bottom == 0 && pad_left == 0 && pad_right == 0) {
        bf16_linear_raw(x.data(), w_nhwc.data(), bias.data(), out.data(), static_cast<int>(total_p), Cout, Cin);
        return out;
    }
    // Fast path for 3x3 stride-1 pad=1 conv: zero-im2col direct BF16 WMMA!
    if (Kh == 3 && Kw == 3 && stride == 1 && pad_top == 1 && pad_bottom == 1 && pad_left == 1 && pad_right == 1 &&
        wmma::supported() && Cin >= 32 && (Cin % 32 == 0)) {
        if (wmma::direct_conv3d_bf16_ndhwc(x.data(), w_nhwc.data(), bias.data(), out.data(),
                                           N, 1, H, W, Cin, Cout, 1, packed_w, 0)) {
            return out;
        }
    }

    const int K_col = Kh * Kw * Cin;
    const int max_chunk = std::max(1, static_cast<int>(std::min<int64_t>(total_p, kMaxIm2ColBytes / std::max<size_t>(1, size_t(K_col) * sizeof(BF16)))));
    auto* col_ptr = static_cast<BF16*>(gpu_im2col_scratch(size_t(max_chunk) * K_col * sizeof(BF16)));
    const float one = 1.f, zero = 0.f;

    const bool use_wmma = wmma::supported() && K_col >= 16;
    for (int64_t p0 = 0; p0 < total_p; p0 += max_chunk) {
        const int cp = static_cast<int>(std::min<int64_t>(max_chunk, total_p - p0));
        if (Cin % 8 == 0) {
            im2col_2d_nhwc_vec8_kernel<<<blocks_for(int64_t(cp) * (K_col / 8)), kThreads>>>(
                reinterpret_cast<const uint4*>(x.data()), reinterpret_cast<uint4*>(col_ptr),
                H, W, Cin / 8, Kh, Kw, stride, pad_top, pad_left, out_H, out_W, static_cast<int>(p0), cp);
        } else {
            im2col_2d_nhwc_kernel<BF16><<<blocks_for(int64_t(cp) * K_col), kThreads>>>(
                static_cast<const BF16*>(x.data()), col_ptr,
                H, W, Cin, Kh, Kw, stride, pad_top, pad_left, out_H, out_W, static_cast<int>(p0), cp);
        }
        check_launch("im2col_2d_bf16_nhwc");
        if (use_wmma) {
            wmma::bf16_gemm_nt(col_ptr, w_nhwc.data(), bias.data(),
                               static_cast<BF16*>(out.data()) + p0 * Cout, cp, Cout, K_col);
        } else {
            hipblas_check(hipblasGemmEx(
                hipblas_handle(), HIPBLAS_OP_T, HIPBLAS_OP_N,
                Cout, cp, K_col,
                &one, w_nhwc.data(), HIP_R_16BF, K_col,
                col_ptr, HIP_R_16BF, K_col,
                &zero, static_cast<BF16*>(out.data()) + p0 * Cout, HIP_R_16BF, Cout,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "conv2d_bf16_nhwc GemmEx");
        }
    }
    if (!use_wmma && bias.defined()) {
        bias_bf16_cl_kernel<<<blocks_for(out.numel()), kThreads>>>(
            static_cast<BF16*>(out.data()), static_cast<const BF16*>(bias.data()), out.numel(), Cout);
        check_launch("conv2d_bf16_nhwc bias");
    }
    return out;
}

Tensor conv3d_bf16_ndhwc(const Tensor& x, const Tensor& w_ndhwc, const Tensor& bias,
                         int pad_t, int pad_h, int pad_w, bool packed_w) {
    // x: [N, T, H, W, Cin], w_ndhwc: [Cout, Kt, Kh, Kw, Cin]
    const int N = static_cast<int>(x.size(0));
    const int T = static_cast<int>(x.size(1));
    const int H = static_cast<int>(x.size(2));
    const int W = static_cast<int>(x.size(3));
    const int Cin = static_cast<int>(x.size(4));
    const int Cout = static_cast<int>(w_ndhwc.size(0));
    const int Kt = static_cast<int>(w_ndhwc.size(1));
    const int Kh = static_cast<int>(w_ndhwc.size(2));
    const int Kw = static_cast<int>(w_ndhwc.size(3));
    const int out_T = T + 2 * pad_t - Kt + 1;
    const int out_H = H + 2 * pad_h - Kh + 1;
    const int out_W = W + 2 * pad_w - Kw + 1;
    if (out_T <= 0 || out_H <= 0 || out_W <= 0)
        throw std::invalid_argument("conv3d_bf16_ndhwc invalid output dims");
    Tensor out({N, out_T, out_H, out_W, Cout}, DataType::BF16, Backend::HIP);

    const int64_t total_v = int64_t(N) * out_T * out_H * out_W;
    if (Kt == 1 && Kh == 1 && Kw == 1 && pad_t == 0 && pad_h == 0 && pad_w == 0) {
        bf16_linear_raw(x.data(), w_ndhwc.data(), bias.data(), out.data(), static_cast<int>(total_v), Cout, Cin);
        return out;
    }
    if ((Kt == 1 || Kt == 3) && Kh == 3 && Kw == 3 && (pad_t == 0 || (Kt == 3 && pad_t == 1)) &&
        pad_h == 1 && pad_w == 1 && wmma::supported() && Cin >= 32 && (Cin % 32 == 0)) {
        if (wmma::direct_conv3d_bf16_ndhwc(x.data(), w_ndhwc.data(), bias.data(), out.data(),
                                           N, T, H, W, Cin, Cout, Kt, packed_w, pad_t)) {
            return out;
        }
    }

    const int K_col = Kt * Kh * Kw * Cin;
    const int max_chunk = std::max(1, static_cast<int>(std::min<int64_t>(total_v, kMaxIm2ColBytes / std::max<size_t>(1, size_t(K_col) * sizeof(BF16)))));
    auto* col_ptr = static_cast<BF16*>(gpu_im2col_scratch(size_t(max_chunk) * K_col * sizeof(BF16)));
    const float one = 1.f, zero = 0.f;

    const bool use_wmma = wmma::supported() && K_col >= 16;
    for (int64_t v0 = 0; v0 < total_v; v0 += max_chunk) {
        const int cv = static_cast<int>(std::min<int64_t>(max_chunk, total_v - v0));
        if (Cin % 8 == 0) {
            im2col_3d_ndhwc_vec8_kernel<<<cv, kThreads>>>(
                reinterpret_cast<const uint4*>(x.data()), reinterpret_cast<uint4*>(col_ptr),
                T, H, W, Cin / 8, Kt, Kh, Kw, pad_t, pad_h, pad_w,
                out_T, out_H, out_W, static_cast<int>(v0), cv);
        } else {
            im2col_3d_ndhwc_bf16_kernel<<<blocks_for(int64_t(cv) * K_col), kThreads>>>(
                static_cast<const BF16*>(x.data()), col_ptr,
                T, H, W, Cin, Kt, Kh, Kw, pad_t, pad_h, pad_w,
                out_T, out_H, out_W, static_cast<int>(v0), cv);
        }
        check_launch("im2col_3d_bf16_ndhwc");
        if (use_wmma) {
            wmma::bf16_gemm_nt(col_ptr, w_ndhwc.data(), bias.data(),
                               static_cast<BF16*>(out.data()) + v0 * Cout, cv, Cout, K_col);
        } else {
            hipblas_check(hipblasGemmEx(
                hipblas_handle(), HIPBLAS_OP_T, HIPBLAS_OP_N,
                Cout, cv, K_col,
                &one, w_ndhwc.data(), HIP_R_16BF, K_col,
                col_ptr, HIP_R_16BF, K_col,
                &zero, static_cast<BF16*>(out.data()) + v0 * Cout, HIP_R_16BF, Cout,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "conv3d_bf16_ndhwc GemmEx");
        }
    }
    if (!use_wmma && bias.defined()) {
        bias_bf16_cl_kernel<<<blocks_for(out.numel()), kThreads>>>(
            static_cast<BF16*>(out.data()), static_cast<const BF16*>(bias.data()), out.numel(), Cout);
        check_launch("conv3d_bf16_ndhwc bias");
    }
    return out;
}

void conv2d_fp16_nhwc_into(const Tensor& x, const Tensor& w_nhwc, const Tensor& bias,
                           Tensor& out, int pad, bool apply_lrelu, float slope, bool packed_w) {
    const int N = static_cast<int>(x.size(0));
    const int H = static_cast<int>(x.size(1));
    const int W = static_cast<int>(x.size(2));
    const int Cin = static_cast<int>(x.size(3));
    const int Cout = static_cast<int>(w_nhwc.size(0));
    const int Kh = static_cast<int>(w_nhwc.size(1));
    const int Kw = static_cast<int>(w_nhwc.size(2));
    const int out_H = H + 2 * pad - Kh + 1;
    const int out_W = W + 2 * pad - Kw + 1;
    const int64_t total_p = int64_t(N) * out_H * out_W;
    const float one = 1.f, zero = 0.f;

    if (Kh == 3 && Kw == 3 && pad == 1 && wmma::supported() &&
        ((Cin == 3 && Cout == 48) || Cin == 16 || Cin == 48 || (Cin >= 32 && Cin % 32 == 0))) {
        if (wmma::direct_conv3x3_fp16_nhwc(x.data(), w_nhwc.data(), bias.data(), out.data(),
                                           N, H, W, Cin, Cout, apply_lrelu, slope, packed_w)) {
            return;
        }
    }

    if (Kh == 1 && Kw == 1 && pad == 0) {
        if (wmma::supported() && Cin >= 16) {
            wmma::fp16_gemm_nt(x.data(), w_nhwc.data(), bias.data(), out.data(),
                               static_cast<int>(total_p), Cout, Cin, apply_lrelu, slope);
            return;
        }
        hipblas_check(hipblasGemmEx(
            hipblas_handle(), HIPBLAS_OP_T, HIPBLAS_OP_N,
            Cout, static_cast<int>(total_p), Cin,
            &one, w_nhwc.data(), HIP_R_16F, Cin,
            x.data(), HIP_R_16F, Cin,
            &zero, out.data(), HIP_R_16F, Cout,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "conv2d_fp16_1x1");
    } else {
        const int K_col = Kh * Kw * Cin;
        const bool use_wmma = wmma::supported() && K_col >= 16;
        const int max_chunk = std::max(1, static_cast<int>(std::min<int64_t>(total_p, kMaxIm2ColBytes / std::max<size_t>(1, size_t(K_col) * sizeof(FP16)))));
        auto* col_ptr = static_cast<FP16*>(gpu_im2col_scratch(size_t(max_chunk) * K_col * sizeof(FP16)));
        for (int64_t p0 = 0; p0 < total_p; p0 += max_chunk) {
            const int cp = static_cast<int>(std::min<int64_t>(max_chunk, total_p - p0));
            if (Cin % 8 == 0) {
                im2col_2d_nhwc_vec8_kernel<<<blocks_for(int64_t(cp) * (K_col / 8)), kThreads>>>(
                    reinterpret_cast<const uint4*>(x.data()), reinterpret_cast<uint4*>(col_ptr),
                    H, W, Cin / 8, Kh, Kw, 1, pad, pad, out_H, out_W, static_cast<int>(p0), cp);
            } else {
                im2col_2d_nhwc_kernel<FP16><<<blocks_for(int64_t(cp) * K_col), kThreads>>>(
                    static_cast<const FP16*>(x.data()), col_ptr,
                    H, W, Cin, Kh, Kw, 1, pad, pad, out_H, out_W, static_cast<int>(p0), cp);
            }
            check_launch("im2col_2d_fp16_nhwc");
            if (use_wmma) {
                wmma::fp16_gemm_nt(col_ptr, w_nhwc.data(), bias.data(),
                                   static_cast<FP16*>(out.data()) + p0 * Cout, cp, Cout, K_col, apply_lrelu, slope);
            } else {
                hipblas_check(hipblasGemmEx(
                    hipblas_handle(), HIPBLAS_OP_T, HIPBLAS_OP_N,
                    Cout, cp, K_col,
                    &one, w_nhwc.data(), HIP_R_16F, K_col,
                    col_ptr, HIP_R_16F, K_col,
                    &zero, static_cast<FP16*>(out.data()) + p0 * Cout, HIP_R_16F, Cout,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "conv2d_fp16_nhwc GemmEx");
            }
        }
        if (use_wmma) return;
    }
    if (bias.defined() || apply_lrelu) {
        bias_lrelu_fp16_kernel<<<blocks_for(out.numel()), kThreads>>>(
            static_cast<FP16*>(out.data()),
            bias.defined() ? static_cast<const FP16*>(bias.data()) : nullptr,
            out.numel(), Cout, apply_lrelu, slope);
        check_launch("conv2d_fp16_nhwc epilogue");
    }
}

Tensor conv2d_fp16_nhwc(const Tensor& x, const Tensor& w_nhwc, const Tensor& bias,
                        int pad, bool apply_lrelu, float slope, bool packed_w) {
    const int out_H = static_cast<int>(x.size(1)) + 2 * pad - static_cast<int>(w_nhwc.size(1)) + 1;
    const int out_W = static_cast<int>(x.size(2)) + 2 * pad - static_cast<int>(w_nhwc.size(2)) + 1;
    Tensor out({x.size(0), out_H, out_W, w_nhwc.size(0)}, DataType::FP16, Backend::HIP);
    conv2d_fp16_nhwc_into(x, w_nhwc, bias, out, pad, apply_lrelu, slope, packed_w);
    return out;
}

Tensor snake1d_fp32(const Tensor& x, const Tensor& alpha) {
    Tensor y(x.shape(), DataType::FP32, Backend::HIP);
    snake1d_kernel<<<blocks_for(x.numel()), kThreads>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(alpha.data()),
        static_cast<float*>(y.data()), x.numel(), static_cast<int>(x.size(1)), static_cast<int>(x.size(2)));
    check_launch("snake1d_fp32");
    return y;
}

Tensor volume_groupnorm_silu_fp32(const Tensor& x, const Tensor& weight, const Tensor& bias,
                                  const Tensor& residual) {
    Tensor out(x.shape(), DataType::FP32, Backend::HIP);
    const int vol = static_cast<int>(x.size(2) * x.size(3) * x.size(4));
    volume_norm_kernel<<<static_cast<int>(x.size(0)) * 32, 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(weight.data()),
        static_cast<const float*>(bias.data()),
        residual.defined() ? static_cast<const float*>(residual.data()) : nullptr,
        static_cast<float*>(out.data()), static_cast<int>(x.size(1)), vol);
    check_launch("volume_groupnorm_silu_fp32");
    return out;
}

Tensor transpose_weight_oihw_to_ohwi(const Tensor& w) {
    Tensor out({w.size(0), w.size(2), w.size(3), w.size(1)}, w.dtype(), Backend::HIP);
    if (w.dtype() == DataType::BF16) {
        transpose_oihw_ohwi_kernel<BF16><<<blocks_for(w.numel()), kThreads>>>(
            static_cast<const BF16*>(w.data()), static_cast<BF16*>(out.data()),
            w.numel(), static_cast<int>(w.size(1)), static_cast<int>(w.size(2)), static_cast<int>(w.size(3)));
    } else if (w.dtype() == DataType::FP16) {
        transpose_oihw_ohwi_kernel<FP16><<<blocks_for(w.numel()), kThreads>>>(
            static_cast<const FP16*>(w.data()), static_cast<FP16*>(out.data()),
            w.numel(), static_cast<int>(w.size(1)), static_cast<int>(w.size(2)), static_cast<int>(w.size(3)));
    } else {
        throw std::invalid_argument("transpose_weight_oihw_to_ohwi expects BF16 or FP16");
    }
    check_launch("transpose_oihw_ohwi");
    return out;
}

Tensor transpose_weight_oithw_to_othwi(const Tensor& w) {
    Tensor out({w.size(0), w.size(2), w.size(3), w.size(4), w.size(1)}, w.dtype(), Backend::HIP);
    if (w.dtype() == DataType::BF16) {
        transpose_oithw_othwi_kernel<BF16><<<blocks_for(w.numel()), kThreads>>>(
            static_cast<const BF16*>(w.data()), static_cast<BF16*>(out.data()),
            w.numel(), static_cast<int>(w.size(1)), static_cast<int>(w.size(2)),
            static_cast<int>(w.size(3)), static_cast<int>(w.size(4)));
    } else {
        throw std::invalid_argument("transpose_weight_oithw_to_othwi expects BF16");
    }
    check_launch("transpose_oithw_othwi");
    return out;
}

Tensor vae_encode_patchify_bf16_ndhwc(const Tensor& pixels_fp32_ncthw) {
    const int H2 = static_cast<int>(pixels_fp32_ncthw.size(3) / 2);
    const int W2 = static_cast<int>(pixels_fp32_ncthw.size(4) / 2);
    Tensor out({1, 1, H2, W2, 12}, DataType::BF16, Backend::HIP);
    vae_encode_patchify_kernel<<<blocks_for(out.numel()), kThreads>>>(
        static_cast<const float*>(pixels_fp32_ncthw.data()), static_cast<BF16*>(out.data()), H2, W2);
    check_launch("vae_encode_patchify");
    return out;
}

Tensor vae_encode_shortcut_bf16_ndhwc(const Tensor& input_ndhwc, int out_channels, int spatial, int temporal) {
    const int in_H = static_cast<int>(input_ndhwc.size(2));
    const int in_W = static_cast<int>(input_ndhwc.size(3));
    const int Cin = static_cast<int>(input_ndhwc.size(4));
    const int out_H = in_H / spatial;
    const int out_W = in_W / spatial;
    Tensor out({1, 1, out_H, out_W, out_channels}, DataType::BF16, Backend::HIP);
    vae_encode_shortcut_kernel<<<blocks_for(out.numel()), kThreads>>>(
        static_cast<const BF16*>(input_ndhwc.data()), static_cast<BF16*>(out.data()),
        Cin, out_channels, out_H, out_W, spatial, temporal);
    check_launch("vae_encode_shortcut");
    return out;
}

Tensor vae_encode_finish_ndhwc_to_ncthw_fp32(const Tensor& x_ndhwc, const Tensor& mean_bf16,
                                             const Tensor& inv_std_bf16, int out_channels) {
    const int H = static_cast<int>(x_ndhwc.size(2));
    const int W = static_cast<int>(x_ndhwc.size(3));
    const int in_C = static_cast<int>(x_ndhwc.size(4));
    Tensor out({1, out_channels, 1, H, W}, DataType::FP32, Backend::HIP);
    vae_encode_finish_kernel<<<blocks_for(out.numel()), kThreads>>>(
        static_cast<const BF16*>(x_ndhwc.data()), static_cast<const BF16*>(mean_bf16.data()),
        static_cast<const BF16*>(inv_std_bf16.data()), static_cast<float*>(out.data()),
        in_C, out_channels, H * W);
    check_launch("vae_encode_finish");
    return out;
}

Tensor vae_decode_prep_ncthw_to_ndhwc_bf16(const Tensor& latent, const Tensor& mean_bf16,
                                           const Tensor& std_bf16) {
    const int C = static_cast<int>(latent.size(1));
    const int T = static_cast<int>(latent.size(2));
    const int H = static_cast<int>(latent.size(3));
    const int W = static_cast<int>(latent.size(4));
    Tensor out({1, T, H, W, C}, DataType::BF16, Backend::HIP);
    if (latent.dtype() == DataType::FP32) {
        vae_decode_prep_kernel<float><<<blocks_for(out.numel()), kThreads>>>(
            static_cast<const float*>(latent.data()), static_cast<const BF16*>(mean_bf16.data()),
            static_cast<const BF16*>(std_bf16.data()), static_cast<BF16*>(out.data()), C, T, H * W);
    } else {
        vae_decode_prep_kernel<BF16><<<blocks_for(out.numel()), kThreads>>>(
            static_cast<const BF16*>(latent.data()), static_cast<const BF16*>(mean_bf16.data()),
            static_cast<const BF16*>(std_bf16.data()), static_cast<BF16*>(out.data()), C, T, H * W);
    }
    check_launch("vae_decode_prep");
    return out;
}

Tensor upsample_nearest_2x_nhwc_bf16(const Tensor& x_nhwc) {
    const int N = static_cast<int>(x_nhwc.size(0));
    const int H = static_cast<int>(x_nhwc.size(1));
    const int W = static_cast<int>(x_nhwc.size(2));
    const int C = static_cast<int>(x_nhwc.size(3));
    Tensor out({N, H * 2, W * 2, C}, DataType::BF16, Backend::HIP);
    upsample_nearest_2x_nhwc_bf16_kernel<<<blocks_for(out.numel()), kThreads>>>(
        static_cast<const BF16*>(x_nhwc.data()), static_cast<BF16*>(out.data()), N, H, W, C);
    check_launch("upsample_nearest_2x_nhwc_bf16");
    return out;
}

void nanovsr_prep_input(const Tensor& frames_fp32_nchw, Tensor& out_nchw_fp16, Tensor& out_nhwc_fp16) {
    const int F = static_cast<int>(frames_fp32_nchw.size(0));
    const int H = static_cast<int>(frames_fp32_nchw.size(2));
    const int W = static_cast<int>(frames_fp32_nchw.size(3));
    out_nchw_fp16 = Tensor({F, 3, H, W}, DataType::FP16, Backend::HIP);
    out_nhwc_fp16 = Tensor({F, H, W, 3}, DataType::FP16, Backend::HIP);
    nanovsr_prep_kernel<<<blocks_for(frames_fp32_nchw.numel()), kThreads>>>(
        static_cast<const float*>(frames_fp32_nchw.data()),
        static_cast<FP16*>(out_nchw_fp16.data()), static_cast<FP16*>(out_nhwc_fp16.data()), F, H, W);
    check_launch("nanovsr_prep");
}

void nanovsr_finalize_4x_fp16_to_fp32_nchw(const Tensor& conv_nhwc_fp16, const Tensor& in_nchw_fp16,
                                           Tensor& out_fp32_nchw) {
    const int in_h = static_cast<int>(in_nchw_fp16.size(2));
    const int in_w = static_cast<int>(in_nchw_fp16.size(3));
    const int64_t plane_out = int64_t(in_h * 4) * (in_w * 4);
    nanovsr_finalize_4x_kernel<<<blocks_for(plane_out), kThreads>>>(
        static_cast<const FP16*>(conv_nhwc_fp16.data()),
        static_cast<const FP16*>(in_nchw_fp16.data()),
        static_cast<float*>(out_fp32_nchw.data()), in_h, in_w);
    check_launch("nanovsr_finalize_4x");
}

} // namespace h3::hip
