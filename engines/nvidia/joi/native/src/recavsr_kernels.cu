#include "recavsr_kernels.h"
#include "cuda_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace joi {

namespace {

inline void ck_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_reduce_sum(v);
    __syncthreads();
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_reduce_max(v);
    __syncthreads();
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void atomic_max_float_u32(uint32_t* addr, float val) {
    uint32_t bits = __float_as_uint(fabsf(val));
    atomicMax(addr, bits);
}

__device__ __forceinline__ int reflect_idx(int i, int n) {
    if (i < 0) i = -i;
    if (i >= n) i = (n > 1) ? (2 * n - 2 - i) : 0;
    return max(0, min(n - 1, i));
}

// ---------------- 1. LQ Block Prep (Bilinear + Pad + [-1, 1]) ----------------

__global__ void prep_lq_block_kernel(
    const uint8_t* __restrict__ src_u8,
    __nv_bfloat16* __restrict__ dst_bf16,
    int T_valid, int T_blk,
    int H_in, int W_in,
    int H_out, int W_out,
    int H_pad, int W_pad) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(3) * T_blk * H_pad * W_pad;
    if (idx >= total) return;

    int pw = static_cast<int>(idx % W_pad);
    int64_t tmp = idx / W_pad;
    int ph = static_cast<int>(tmp % H_pad);
    tmp /= H_pad;
    int t = static_cast<int>(tmp % T_blk);
    int c = static_cast<int>(tmp / T_blk);

    int t_src = min(t, T_valid - 1);
    int y_out = (ph < H_out) ? ph : ((H_pad - H_out < H_out) ? reflect_idx(ph, H_out) : (H_out - 1));
    int x_out = (pw < W_out) ? pw : ((W_pad - W_out < W_out) ? reflect_idx(pw, W_out) : (W_out - 1));

    // PyTorch bilinear align_corners=False
    float sy = (static_cast<float>(y_out) + 0.5f) * (static_cast<float>(H_in) / static_cast<float>(H_out)) - 0.5f;
    float sx = (static_cast<float>(x_out) + 0.5f) * (static_cast<float>(W_in) / static_cast<float>(W_out)) - 0.5f;
    int y0 = static_cast<int>(floorf(sy));
    int x0 = static_cast<int>(floorf(sx));
    float fy = sy - static_cast<float>(y0);
    float fx = sx - static_cast<float>(x0);
    int y0c = max(0, min(H_in - 1, y0));
    int y1c = max(0, min(H_in - 1, y0 + 1));
    int x0c = max(0, min(W_in - 1, x0));
    int x1c = max(0, min(W_in - 1, x0 + 1));

    const uint8_t* frame = src_u8 + static_cast<int64_t>(t_src) * H_in * W_in * 3;
    float v00 = static_cast<float>(frame[(y0c * W_in + x0c) * 3 + c]);
    float v01 = static_cast<float>(frame[(y0c * W_in + x1c) * 3 + c]);
    float v10 = static_cast<float>(frame[(y1c * W_in + x0c) * 3 + c]);
    float v11 = static_cast<float>(frame[(y1c * W_in + x1c) * 3 + c]);
    float val = (1.0f - fy) * ((1.0f - fx) * v00 + fx * v01) + fy * ((1.0f - fx) * v10 + fx * v11);
    float norm = val * (1.0f / 127.5f) - 1.0f;
    dst_bf16[idx] = __float2bfloat16(norm);
}

// ---------------- 2. Pixel Unshuffle 16x16 & Conv3d im2col ----------------

__global__ void pixel_unshuffle16_cthw_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int W) {
    int H_lat = H / 16;
    int W_lat = W / 16;
    int64_t total = static_cast<int64_t>(768) * T * H_lat * W_lat;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int wl = static_cast<int>(idx % W_lat);
    int64_t tmp = idx / W_lat;
    int hl = static_cast<int>(tmp % H_lat);
    tmp /= H_lat;
    int t = static_cast<int>(tmp % T);
    int c_out = static_cast<int>(tmp / T);

    int c_in = c_out >> 8;
    int sub = c_out & 255;
    int py = sub >> 4;
    int px = sub & 15;
    int y = hl * 16 + py;
    int x = wl * 16 + px;
    out[idx] = in[((static_cast<int64_t>(c_in) * T + t) * H + y) * W + x];
}

__global__ void causal_conv3d_build_comb_kernel(
    const __nv_bfloat16* __restrict__ hist,
    const __nv_bfloat16* __restrict__ in_cthw,
    __nv_bfloat16* __restrict__ comb,
    int C_in, int hist_len, int T_in, int left_pad, int local_start, int T_conv_in, int HW) {
    int64_t total = static_cast<int64_t>(C_in) * T_conv_in * HW;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int hw = static_cast<int>(idx % HW);
    int64_t tmp = idx / HW;
    int dst_t = static_cast<int>(tmp % T_conv_in);
    int c = static_cast<int>(tmp / T_conv_in);

    __nv_bfloat16 val;
    if (dst_t < left_pad) {
        if (hist_len > 0) {
            val = hist[static_cast<int64_t>(c) * hist_len * HW + hw];
        } else {
            val = in_cthw[static_cast<int64_t>(c) * T_in * HW + hw];
        }
    } else {
        int lt = local_start + (dst_t - left_pad);
        if (lt < hist_len) {
            val = hist[(static_cast<int64_t>(c) * hist_len + lt) * HW + hw];
        } else {
            val = in_cthw[(static_cast<int64_t>(c) * T_in + (lt - hist_len)) * HW + hw];
        }
    }
    comb[idx] = val;
}

__global__ void cthw_scatter_frame_kernel(
    const __nv_bfloat16* __restrict__ src_cm,
    __nv_bfloat16* __restrict__ dst_cthw,
    int C_out, int T_out, int to, int M_1f) {
    int64_t total = static_cast<int64_t>(C_out) * M_1f;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = static_cast<int>(idx % M_1f);
    int c = static_cast<int>(idx / M_1f);
    dst_cthw[(static_cast<int64_t>(c) * T_out + to) * M_1f + m] = src_cm[idx];
}

__global__ void causal_conv3d_save_hist_kernel(
    const __nv_bfloat16* __restrict__ hist,
    const __nv_bfloat16* __restrict__ in_cthw,
    __nv_bfloat16* __restrict__ tmp_hist,
    int C_in, int hist_len, int T_in, int tail_start, int new_hist, int HW) {
    int64_t total = static_cast<int64_t>(C_in) * new_hist * HW;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int hw = static_cast<int>(idx % HW);
    int64_t tmp = idx / HW;
    int k = static_cast<int>(tmp % new_hist);
    int c = static_cast<int>(tmp / new_hist);
    int lt = tail_start + k;
    if (lt < hist_len) {
        tmp_hist[idx] = hist[(static_cast<int64_t>(c) * hist_len + lt) * HW + hw];
    } else {
        tmp_hist[idx] = in_cthw[(static_cast<int64_t>(c) * T_in + (lt - hist_len)) * HW + hw];
    }
}

__global__ void conv3d_im2col_kernel(
    const __nv_bfloat16* __restrict__ comb,
    __nv_bfloat16* __restrict__ col,
    int C_in, int T_comb, int H_in, int W_in,
    int T_out, int H_out, int W_out,
    int stride_t, int stride_s) {
    int K_per_c = 36;  // 4 * 3 * 3
    int K = C_in * K_per_c;
    int M = T_out * H_out * W_out;
    int64_t total = static_cast<int64_t>(M) * K;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int k = static_cast<int>(idx % K);
    int m = static_cast<int>(idx / K);

    int ci = k / 36;
    int rem = k % 36;
    int dt = rem / 9;
    int dhw = rem % 9;
    int dy = dhw / 3;
    int dx = dhw % 3;

    int wo = m % W_out;
    int tmp = m / W_out;
    int ho = tmp % H_out;
    int to = tmp / H_out;

    int ti = to * stride_t + dt;
    int hi = ho * stride_s + dy - 1;
    int wi = wo * stride_s + dx - 1;

    __nv_bfloat16 v = __float2bfloat16(0.0f);
    if (ti >= 0 && ti < T_comb && hi >= 0 && hi < H_in && wi >= 0 && wi < W_in) {
        v = comb[((static_cast<int64_t>(ci) * T_comb + ti) * H_in + hi) * W_in + wi];
    }
    col[idx] = v;
}

__global__ void cthw_channel_rmsnorm_silu_kernel(
    const __nv_bfloat16* __restrict__ gemm_out,  // [M, C_out]
    const float* __restrict__ norm_w,            // [C_out]
    __nv_bfloat16* __restrict__ out_cthw,        // [C_out, M]
    int M, int C_out, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* row = gemm_out + static_cast<int64_t>(m) * C_out;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < C_out; c += blockDim.x) {
        float v = __bfloat162float(row[c]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(C_out) + eps);

    for (int c = threadIdx.x; c < C_out; c += blockDim.x) {
        float v = __bfloat162float(row[c]) * inv_rms * norm_w[c];
        // Cast to BF16 before SiLU or keep FP32 (norm returns BF16 then SiLU)
        float vb = __bfloat162float(__float2bfloat16(v));
        float s = vb / (1.0f + expf(-vb));
        out_cthw[static_cast<int64_t>(c) * M + m] = __float2bfloat16(s);
    }
}

__global__ void transpose_cm_to_mc_kernel(
    const __nv_bfloat16* __restrict__ in_cm,
    __nv_bfloat16* __restrict__ out_mc,
    int C, int M) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(C) * M;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    int m = static_cast<int>(idx / C);
    out_mc[idx] = in_cm[static_cast<int64_t>(c) * M + m];
}

__global__ void add_inplace_bf16_kernel(__nv_bfloat16* a, const __nv_bfloat16* b, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

// Deterministic Philox-like Box-Muller Gaussian PRNG
__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void fill_normal_kernel(float* out_f32, __nv_bfloat16* out_bf16, int64_t numel, uint64_t seed, uint64_t offset) {
    int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t i0 = pair * 2;
    if (i0 >= numel) return;
    uint64_t h1 = splitmix64(seed ^ ((offset + static_cast<uint64_t>(pair)) * 0x9e3779b97f4a7c15ULL));
    uint64_t h2 = splitmix64(h1);
    float u1 = (static_cast<float>((h1 >> 40) & 0xFFFFFF) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = (static_cast<float>((h2 >> 40) & 0xFFFFFF) + 0.5f) * (1.0f / 16777216.0f);
    float r = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f)));
    float theta = 6.2831853071795864769f * u2;
    float z0 = r * cosf(theta);
    float z1 = r * sinf(theta);
    out_f32[i0] = z0;
    if (out_bf16) out_bf16[i0] = __float2bfloat16(z0);
    if (i0 + 1 < numel) {
        out_f32[i0 + 1] = z1;
        if (out_bf16) out_bf16[i0 + 1] = __float2bfloat16(z1);
    }
}

// ---------------- 3. ReCaVSR DiT Norms, Modulations, FP8 Quant ----------------

__global__ void fp8_scale_from_amax_kernel(const uint32_t* amax_u32, float* scale_out) {
    float amax = __uint_as_float(*amax_u32);
    *scale_out = fmaxf(amax / 448.0f, 1e-12f);
}

__global__ void bf16_to_fp8_pad_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_fp8_e4m3* __restrict__ out,
    const float* __restrict__ scale_ptr,
    int M, int M_pad, int K) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(M_pad) * K;
    if (idx >= total) return;
    int row = static_cast<int>(idx / K);
    if (row >= M) {
        out[idx] = __nv_fp8_e4m3(0.0f);
        return;
    }
    float inv_s = 1.0f / (*scale_ptr);
    float v = fminf(fmaxf(__bfloat162float(in[idx]) * inv_s, -448.0f), 448.0f);
    out[idx] = __nv_fp8_e4m3(v);
}

__global__ void recavsr_ln_mod_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ mod6,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t* __restrict__ amax_u32,
    int M, int C, int slot_shift, int slot_scale) {
    int row = blockIdx.x;
    if (row >= M) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * C;
    __nv_bfloat16* yr = out_bf16 + static_cast<int64_t>(row) * C;
    const float* shift = mod6 + static_cast<int64_t>(slot_shift) * C;
    const float* scale = mod6 + static_cast<int64_t>(slot_scale) * C;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += __bfloat162float(xr[c]);
    float mean = block_reduce_sum(sum) / static_cast<float>(C);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = __bfloat162float(xr[c]) - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(var_sum) / static_cast<float>(C) + 1e-6f);

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = (__bfloat162float(xr[c]) - mean) * inv_std;
        v = v * (1.0f + scale[c]) + shift[c];
        yr[c] = __float2bfloat16(v);
        local_max = fmaxf(local_max, fabsf(v));
    }
    float bmax = block_reduce_max(local_max);
    if (threadIdx.x == 0 && amax_u32) atomic_max_float_u32(amax_u32, bmax);
}

__global__ void recavsr_res_gate_ln2_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ mod6,
    const __nv_bfloat16* __restrict__ n2_w,
    const __nv_bfloat16* __restrict__ n2_b,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t* __restrict__ amax_u32,
    int M, int C, int slot_gate) {
    int row = blockIdx.x;
    if (row >= M) return;
    __nv_bfloat16* xr = x + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* yr = y + static_cast<int64_t>(row) * C;
    __nv_bfloat16* orow = out_bf16 + static_cast<int64_t>(row) * C;
    const float* gate = mod6 + static_cast<int64_t>(slot_gate) * C;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float nv = __bfloat162float(xr[c]) + __bfloat162float(yr[c]) * gate[c];
        __nv_bfloat16 nvb = __float2bfloat16(nv);
        xr[c] = nvb;
        sum += __bfloat162float(nvb);
    }
    float mean = block_reduce_sum(sum) / static_cast<float>(C);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = __bfloat162float(xr[c]) - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(var_sum) / static_cast<float>(C) + 1e-6f);

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = (__bfloat162float(xr[c]) - mean) * inv_std * __bfloat162float(n2_w[c]) + __bfloat162float(n2_b[c]);
        orow[c] = __float2bfloat16(v);
        local_max = fmaxf(local_max, fabsf(v));
    }
    float bmax = block_reduce_max(local_max);
    if (threadIdx.x == 0 && amax_u32) atomic_max_float_u32(amax_u32, bmax);
}

__global__ void recavsr_res_ln_mod_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ mod6,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t* __restrict__ amax_u32,
    int M, int C, int slot_shift, int slot_scale) {
    int row = blockIdx.x;
    if (row >= M) return;
    __nv_bfloat16* xr = x + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* yr = y + static_cast<int64_t>(row) * C;
    __nv_bfloat16* orow = out_bf16 + static_cast<int64_t>(row) * C;
    const float* shift = mod6 + static_cast<int64_t>(slot_shift) * C;
    const float* scale = mod6 + static_cast<int64_t>(slot_scale) * C;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(xr[c]) + __bfloat162float(yr[c]));
        xr[c] = nv;
        sum += __bfloat162float(nv);
    }
    float mean = block_reduce_sum(sum) / static_cast<float>(C);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = __bfloat162float(xr[c]) - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(var_sum) / static_cast<float>(C) + 1e-6f);

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = (__bfloat162float(xr[c]) - mean) * inv_std;
        v = v * (1.0f + scale[c]) + shift[c];
        orow[c] = __float2bfloat16(v);
        local_max = fmaxf(local_max, fabsf(v));
    }
    float bmax = block_reduce_max(local_max);
    if (threadIdx.x == 0 && amax_u32) atomic_max_float_u32(amax_u32, bmax);
}

__global__ void recavsr_res_gate_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ gate,
    int M, int C) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(M) * C;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    float v = __bfloat162float(x[idx]) + __bfloat162float(y[idx]) * gate[c];
    x[idx] = __float2bfloat16(v);
}

__global__ void recavsr_final_ln_mod_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ shift,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int M, int C) {
    int row = blockIdx.x;
    if (row >= M) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * C;
    __nv_bfloat16* orow = out + static_cast<int64_t>(row) * C;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += __bfloat162float(xr[c]);
    float mean = block_reduce_sum(sum) / static_cast<float>(C);

    float var_sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = __bfloat162float(xr[c]) - mean;
        var_sum += d * d;
    }
    float inv_std = rsqrtf(block_reduce_sum(var_sum) / static_cast<float>(C) + 1e-6f);

    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = (__bfloat162float(xr[c]) - mean) * inv_std;
        v = v * (1.0f + scale[c]) + shift[c];
        orow[c] = __float2bfloat16(v);
    }
}

// ---------------- 4. Split QKV + Full-C RMSNorm + Spatial 2D RoPE ----------------

__global__ void recavsr_split_qkv_rmsnorm_srope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ nq_w,
    const __nv_bfloat16* __restrict__ nk_w,
    const float* __restrict__ sp_cos,  // [H_tok*W_tok, 64]
    const float* __restrict__ sp_sin,  // [H_tok*W_tok, 64]
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int S, int span, int C, int H_heads) {
    int s = blockIdx.x;
    if (s >= S) return;
    int sp = s % span;
    const __nv_bfloat16* row = qkv + static_cast<int64_t>(s) * (3 * C);
    const __nv_bfloat16* q_in = row;
    const __nv_bfloat16* k_in = row + C;
    const __nv_bfloat16* v_in = row + 2 * C;

    float q_sq = 0.0f, k_sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float qv = __bfloat162float(q_in[c]);
        float kv = __bfloat162float(k_in[c]);
        q_sq += qv * qv;
        k_sq += kv * kv;
    }
    float q_inv = rsqrtf(block_reduce_sum(q_sq) / static_cast<float>(C) + 1e-6f);
    float k_inv = rsqrtf(block_reduce_sum(k_sq) / static_cast<float>(C) + 1e-6f);

    const float* cos_r = sp_cos + static_cast<int64_t>(sp) * 64;
    const float* sin_r = sp_sin + static_cast<int64_t>(sp) * 64;
    __nv_bfloat16* qo = q_out + static_cast<int64_t>(s) * C;
    __nv_bfloat16* ko = k_out + static_cast<int64_t>(s) * C;
    __nv_bfloat16* vo = v_out + static_cast<int64_t>(s) * C;

    // Pairwise spatial RoPE (even/odd within each 128-dim head)
    int half_C = C / 2;
    for (int p = threadIdx.x; p < half_C; p += blockDim.x) {
        int c0 = p * 2;
        int c1 = c0 + 1;
        int dpair = (c0 & 127) >> 1;
        float cc = cos_r[dpair];
        float ss = sin_r[dpair];

        float q0 = __bfloat162float(q_in[c0]) * q_inv * __bfloat162float(nq_w[c0]);
        float q1 = __bfloat162float(q_in[c1]) * q_inv * __bfloat162float(nq_w[c1]);
        // Preserve BF16 boundary after RMSNorm before RoPE (matches PyTorch)
        q0 = __bfloat162float(__float2bfloat16(q0));
        q1 = __bfloat162float(__float2bfloat16(q1));
        qo[c0] = __float2bfloat16(q0 * cc - q1 * ss);
        qo[c1] = __float2bfloat16(q0 * ss + q1 * cc);

        float k0 = __bfloat162float(k_in[c0]) * k_inv * __bfloat162float(nk_w[c0]);
        float k1 = __bfloat162float(k_in[c1]) * k_inv * __bfloat162float(nk_w[c1]);
        k0 = __bfloat162float(__float2bfloat16(k0));
        k1 = __bfloat162float(__float2bfloat16(k1));
        ko[c0] = __float2bfloat16(k0 * cc - k1 * ss);
        ko[c1] = __float2bfloat16(k0 * ss + k1 * cc);

        vo[c0] = v_in[c0];
        vo[c1] = v_in[c1];
    }
}

// ---------------- 5. ReCaVSR Temporal-RoPE Slice Gather + FlashAttention-2 ----------------

// Gather & apply temporal RoPE to a sub-grid [y0..y0+bh, x0..x0+bw] of planes for Tensor Core FA2!
__global__ void gather_q_trope_subgrid_kernel(
    const __nv_bfloat16* __restrict__ q_in,   // [F_q * H * W, H_heads, 128]
    const int32_t* __restrict__ q_pos,        // [F_q]
    const float* __restrict__ t_cos,          // [22, t_pairs]
    const float* __restrict__ t_sin,          // [22, t_pairs]
    __nv_bfloat16* __restrict__ q_out,        // [F_q * bh * bw, H_heads, 128]
    int F_q, int H, int W, int y0, int x0, int bh, int bw,
    int H_heads, int t_pairs) {
    int64_t total_pairs = static_cast<int64_t>(F_q) * bh * bw * H_heads * 64;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    int dp = static_cast<int>(idx % 64);
    int64_t tmp = idx / 64;
    int h = static_cast<int>(tmp % H_heads);
    tmp /= H_heads;
    int lx = static_cast<int>(tmp % bw);
    tmp /= bw;
    int ly = static_cast<int>(tmp % bh);
    int f = static_cast<int>(tmp / bh);

    int y = y0 + ly;
    int x = x0 + lx;
    int64_t src_tok = (static_cast<int64_t>(f) * H + y) * W + x;
    int64_t src_base = (src_tok * H_heads + h) * 128 + dp * 2;
    int64_t dst_base = idx * 2;

    float v0 = __bfloat162float(q_in[src_base]);
    float v1 = __bfloat162float(q_in[src_base + 1]);
    if (dp < t_pairs) {
        int pos = q_pos[f];
        float c = t_cos[pos * t_pairs + dp];
        float s = t_sin[pos * t_pairs + dp];
        q_out[dst_base] = __float2bfloat16(v0 * c - v1 * s);
        q_out[dst_base + 1] = __float2bfloat16(v0 * s + v1 * c);
    } else {
        q_out[dst_base] = q_in[src_base];
        q_out[dst_base + 1] = q_in[src_base + 1];
    }
}

__global__ void gather_kv_trope_subgrid_kernel(
    const __nv_bfloat16* __restrict__ ck,
    const __nv_bfloat16* __restrict__ cv,
    const __nv_bfloat16* __restrict__ pk,
    const __nv_bfloat16* __restrict__ pv,
    const int32_t* __restrict__ valid_slots,  // [n_past_valid] (all >= 0)
    const int32_t* __restrict__ valid_ppos,   // [n_past_valid]
    const int32_t* __restrict__ q_pos,        // [F_q]
    const float* __restrict__ t_cos,
    const float* __restrict__ t_sin,
    __nv_bfloat16* __restrict__ k_out,        // [(n_past_valid + F_q) * kh * kw, H_heads, 128]
    __nv_bfloat16* __restrict__ v_out,
    int n_past, int F_q, int H, int W, int ky0, int kx0, int kh, int kw,
    int H_heads, int t_pairs) {
    int n_planes = n_past + F_q;
    int64_t total_pairs = static_cast<int64_t>(n_planes) * kh * kw * H_heads * 64;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    int dp = static_cast<int>(idx % 64);
    int64_t tmp = idx / 64;
    int h = static_cast<int>(tmp % H_heads);
    tmp /= H_heads;
    int lx = static_cast<int>(tmp % kw);
    tmp /= kw;
    int ly = static_cast<int>(tmp % kh);
    int pl = static_cast<int>(tmp / kh);

    int y = ky0 + ly;
    int x = kx0 + lx;
    const __nv_bfloat16* kp;
    const __nv_bfloat16* vp;
    int slot, pos;
    if (pl < n_past) {
        slot = valid_slots[pl];
        pos = valid_ppos[pl];
        kp = pk;
        vp = pv;
    } else {
        slot = pl - n_past;
        pos = q_pos[slot];
        kp = ck;
        vp = cv;
    }
    int64_t src_tok = (static_cast<int64_t>(slot) * H + y) * W + x;
    int64_t src_base = (src_tok * H_heads + h) * 128 + dp * 2;
    int64_t dst_base = idx * 2;

    if (dp < t_pairs) {
        float k0 = __bfloat162float(kp[src_base]);
        float k1 = __bfloat162float(kp[src_base + 1]);
        float c = t_cos[pos * t_pairs + dp];
        float s = t_sin[pos * t_pairs + dp];
        k_out[dst_base] = __float2bfloat16(k0 * c - k1 * s);
        k_out[dst_base + 1] = __float2bfloat16(k0 * s + k1 * c);
    } else {
        k_out[dst_base] = kp[src_base];
        k_out[dst_base + 1] = kp[src_base + 1];
    }
    v_out[dst_base] = vp[src_base];
    v_out[dst_base + 1] = vp[src_base + 1];
}

__global__ void scatter_out_subgrid_kernel(
    const __nv_bfloat16* __restrict__ sub_out,  // [F_q * bh * bw, H_heads, 128]
    __nv_bfloat16* __restrict__ dst_out,        // [F_q * H * W, H_heads, 128]
    int F_q, int H, int W, int y0, int x0, int bh, int bw, int H_heads) {
    int64_t total = static_cast<int64_t>(F_q) * bh * bw * H_heads * 128;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = static_cast<int>(idx % 128);
    int64_t tmp = idx / 128;
    int h = static_cast<int>(tmp % H_heads);
    tmp /= H_heads;
    int lx = static_cast<int>(tmp % bw);
    tmp /= bw;
    int ly = static_cast<int>(tmp % bh);
    int f = static_cast<int>(tmp / bh);
    int64_t dst_tok = (static_cast<int64_t>(f) * H + (y0 + ly)) * W + (x0 + lx);
    dst_out[(dst_tok * H_heads + h) * 128 + d] = sub_out[idx];
}

// General fallback exact 2D-window attention kernel (used only if H_tok > win_h + 1 or W_tok > win_w + 1)
__global__ void recavsr_window_attn_fallback_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ ck,
    const __nv_bfloat16* __restrict__ cv,
    const __nv_bfloat16* __restrict__ pk,
    const __nv_bfloat16* __restrict__ pv,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ past_pos,
    const int32_t* __restrict__ q_pos,
    const float* __restrict__ t_cos,
    const float* __restrict__ t_sin,
    __nv_bfloat16* __restrict__ out,
    int F_q, int cap, int H, int W, int H_heads, int t_pairs, int win_h, int win_w) {
    int q_tok = blockIdx.x;
    int head = blockIdx.y;
    int lane = threadIdx.x;  // 32 threads per warp, 4 dims/thread = 128
    int span = H * W;
    int f = q_tok / span;
    int rem = q_tok % span;
    int qy = rem / W;
    int qx = rem % W;

    int q_p = q_pos[f];
    const __nv_bfloat16* qp = q + (static_cast<int64_t>(q_tok) * H_heads + head) * 128;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int dp = lane * 2 + i;
        float a = __bfloat162float(qp[dp * 2]);
        float b = __bfloat162float(qp[dp * 2 + 1]);
        if (dp < t_pairs) {
            float c = t_cos[q_p * t_pairs + dp];
            float s = t_sin[q_p * t_pairs + dp];
            qv[i * 2] = __bfloat162float(__float2bfloat16(a * c - b * s));
            qv[i * 2 + 1] = __bfloat162float(__float2bfloat16(a * s + b * c));
        } else {
            qv[i * 2] = a;
            qv[i * 2 + 1] = b;
        }
    }

    int wh = min(H, win_h);
    int ww = min(W, win_w);
    int top = min(max(qy - wh / 2, 0), H - wh);
    int left = min(max(qx - ww / 2, 0), W - ww);

    float m_max = -1e30f;
    float denom = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    constexpr float scale = 0.08838834764831845f;  // 1/sqrt(128)

    for (int pl = 0; pl < cap + F_q; ++pl) {
        int slot, tpos;
        const __nv_bfloat16* kp_base;
        const __nv_bfloat16* vp_base;
        if (pl < cap) {
            slot = slots[pl];
            if (slot < 0) continue;
            tpos = past_pos[pl];
            kp_base = pk;
            vp_base = pv;
        } else {
            slot = pl - cap;
            tpos = q_pos[slot];
            kp_base = ck;
            vp_base = cv;
        }
        float tc0 = (lane * 2 < t_pairs) ? t_cos[tpos * t_pairs + lane * 2] : 1.0f;
        float ts0 = (lane * 2 < t_pairs) ? t_sin[tpos * t_pairs + lane * 2] : 0.0f;
        float tc1 = (lane * 2 + 1 < t_pairs) ? t_cos[tpos * t_pairs + lane * 2 + 1] : 1.0f;
        float ts1 = (lane * 2 + 1 < t_pairs) ? t_sin[tpos * t_pairs + lane * 2 + 1] : 0.0f;

        for (int ky = top; ky < top + wh; ++ky) {
            for (int kx = left; kx < left + ww; ++kx) {
                int64_t k_tok = (static_cast<int64_t>(slot) * H + ky) * W + kx;
                const __nv_bfloat16* kp = kp_base + (k_tok * H_heads + head) * 128;
                const __nv_bfloat16* vp = vp_base + (k_tok * H_heads + head) * 128;

                float dot = 0.0f;
                int d0 = lane * 4;
                float ka0 = __bfloat162float(kp[d0]);
                float kb0 = __bfloat162float(kp[d0 + 1]);
                float kr0 = __bfloat162float(__float2bfloat16(ka0 * tc0 - kb0 * ts0));
                float kr1 = __bfloat162float(__float2bfloat16(ka0 * ts0 + kb0 * tc0));
                float ka1 = __bfloat162float(kp[d0 + 2]);
                float kb1 = __bfloat162float(kp[d0 + 3]);
                float kr2 = __bfloat162float(__float2bfloat16(ka1 * tc1 - kb1 * ts1));
                float kr3 = __bfloat162float(__float2bfloat16(ka1 * ts1 + kb1 * tc1));
                dot = qv[0] * kr0 + qv[1] * kr1 + qv[2] * kr2 + qv[3] * kr3;
                float score = warp_reduce_sum(dot) * scale;

                float new_max = fmaxf(m_max, score);
                float exp_s = expf(score - new_max);
                float corr = expf(m_max - new_max);
                denom = denom * corr + exp_s;
                acc[0] = acc[0] * corr + exp_s * __bfloat162float(vp[d0]);
                acc[1] = acc[1] * corr + exp_s * __bfloat162float(vp[d0 + 1]);
                acc[2] = acc[2] * corr + exp_s * __bfloat162float(vp[d0 + 2]);
                acc[3] = acc[3] * corr + exp_s * __bfloat162float(vp[d0 + 3]);
                m_max = new_max;
            }
        }
    }
    float inv_d = 1.0f / fmaxf(denom, 1e-20f);
    __nv_bfloat16* op = out + (static_cast<int64_t>(q_tok) * H_heads + head) * 128;
    int d0 = lane * 4;
    op[d0] = __float2bfloat16(acc[0] * inv_d);
    op[d0 + 1] = __float2bfloat16(acc[1] * inv_d);
    op[d0 + 2] = __float2bfloat16(acc[2] * inv_d);
    op[d0 + 3] = __float2bfloat16(acc[3] * inv_d);
}

// ---------------- 6. Unpatchify + Flow x0 + Denorm ----------------

__global__ void recavsr_unpatchify_denorm_kernel(
    const __nv_bfloat16* __restrict__ proj_out,
    const float* __restrict__ noise_f32,
    const float* __restrict__ latents_mean,
    const float* __restrict__ latents_std,
    float* __restrict__ result_f32,
    __nv_bfloat16* __restrict__ result_bf16,
    __nv_bfloat16* __restrict__ dec_in_bf16,
    int F, int H_lat, int W_lat) {
    int H_tok = H_lat / 2;
    int W_tok = W_lat / 2;
    int64_t total = static_cast<int64_t>(48) * F * H_lat * W_lat;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    // idx in [F, 48, H_lat, W_lat] (matches wearact::launch_patchify_1x2x2!)
    int wl = static_cast<int>(idx % W_lat);
    int64_t tmp = idx / W_lat;
    int hl = static_cast<int>(tmp % H_lat);
    tmp /= H_lat;
    int c = static_cast<int>(tmp % 48);
    int f = static_cast<int>(tmp / 48);

    int ht = hl >> 1;
    int wt = wl >> 1;
    int ph = hl & 1;
    int pw = wl & 1;

    // proj_out layout: [F * H_tok * W_tok, ph(2) * pw(2) * c(48)]
    int64_t tok = (static_cast<int64_t>(f) * H_tok + ht) * W_tok + wt;
    int patch_c = (ph * 2 + pw) * 48 + c;
    float pred = __bfloat162float(proj_out[tok * 192 + patch_c]);
    float res = noise_f32[idx] - pred;
    result_f32[idx] = res;
    result_bf16[idx] = __float2bfloat16(res);

    // Denormalized token-last for FlashDecoder: [F, H_lat * W_lat, 48]
    float denorm = __bfloat162float(__float2bfloat16(res)) * latents_std[c] + latents_mean[c];
    int64_t dec_idx = ((static_cast<int64_t>(f) * H_lat + hl) * W_lat + wl) * 48 + c;
    dec_in_bf16[dec_idx] = __float2bfloat16(denorm);
}

// ---------------- 7. FlashDecoder-S Kernels ----------------

__global__ void rmsnorm_eps_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows, int C, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * C;
    __nv_bfloat16* orow = out + static_cast<int64_t>(r) * C;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = __bfloat162float(xr[c]);
        sq += v * v;
    }
    float inv = rsqrtf(block_reduce_sum(sq) / static_cast<float>(C) + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        orow[c] = __float2bfloat16(__bfloat162float(xr[c]) * inv * __bfloat162float(w[c]));
    }
}

__global__ void fd_lr_unshuffle16_kernel(
    const __nv_bfloat16* __restrict__ lq_cthw,
    int t_offset, int F_rgb, int T_blk, int H_pad, int W_pad,
    __nv_bfloat16* __restrict__ out_tokens) {
    int H_lat = H_pad / 16;
    int W_lat = W_pad / 16;
    int64_t total = static_cast<int64_t>(F_rgb) * H_lat * W_lat * 768;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int ch = static_cast<int>(idx % 768);
    int64_t tmp = idx / 768;
    int wl = static_cast<int>(tmp % W_lat);
    tmp /= W_lat;
    int hl = static_cast<int>(tmp % H_lat);
    int f = static_cast<int>(tmp / H_lat);

    int c = ch >> 8;
    int sub = ch & 255;
    int py = sub >> 4;
    int px = sub & 15;
    int y = hl * 16 + py;
    int x = wl * 16 + px;
    int t = t_offset + f;
    out_tokens[idx] = lq_cthw[((static_cast<int64_t>(c) * T_blk + t) * H_pad + y) * W_pad + x];
}

__global__ void fd_lr_group4_kernel(
    const __nv_bfloat16* __restrict__ feat48,
    __nv_bfloat16* __restrict__ early192,
    __nv_bfloat16* __restrict__ late48,
    int HW, bool first_chunk) {
    int64_t total = static_cast<int64_t>(4) * HW * 48;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = static_cast<int>(idx % 48);
    int64_t tmp = idx / 48;
    int hw = static_cast<int>(tmp % HW);
    int f = static_cast<int>(tmp / HW);

    int src_f = first_chunk ? 0 : f;
    __nv_bfloat16 val = feat48[(static_cast<int64_t>(src_f) * HW + hw) * 48 + c];
    late48[idx] = val;
    early192[static_cast<int64_t>(hw) * 192 + f * 48 + c] = val;
}

__global__ void fd_temporal_reorder_kernel(
    const __nv_bfloat16* __restrict__ in,   // [HW, 4 * dim]
    __nv_bfloat16* __restrict__ out,        // [4 * HW, dim]
    int HW, int dim) {
    int64_t total = static_cast<int64_t>(4) * HW * dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = static_cast<int>(idx % dim);
    int64_t tmp = idx / dim;
    int hw = static_cast<int>(tmp % HW);
    int f = static_cast<int>(tmp / HW);
    out[idx] = in[(static_cast<int64_t>(hw) * 4 + f) * dim + c];
}

__global__ void swiglu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(gate[i]);
    float s = g / (1.0f + expf(-g));
    out[i] = __float2bfloat16(s * __bfloat162float(up[i]));
}

// FlashDecoder 3D-RoPE (16/24/24) + GQA Local 2D-Window Attention (head_dim=64, 1 warp per (q_tok, head))
__device__ __forceinline__ void fd_rope3d_pair(int dp, int t, int y, int x, float& c, float& s) {
    float angle;
    if (dp < 8) {
        // temporal_dim = 16 -> 8 pairs
        float inv_f = powf(10000.0f, -static_cast<float>(dp * 2) / 16.0f);
        angle = static_cast<float>(t) * inv_f;
    } else if (dp < 20) {
        // height_dim = 24 -> 12 pairs
        int k = dp - 8;
        float inv_f = powf(10000.0f, -static_cast<float>(k * 2) / 24.0f);
        angle = static_cast<float>(y) * inv_f;
    } else {
        // width_dim = 24 -> 12 pairs
        int k = dp - 20;
        float inv_f = powf(10000.0f, -static_cast<float>(k * 2) / 24.0f);
        angle = static_cast<float>(x) * inv_f;
    }
    __sincosf(angle, &s, &c);
}

// Pre-rotate Q or K with FlashDecoder 3D-RoPE (16/24/24, head_dim=64 -> 32 pairs) ONCE before attention!
__global__ void fd_rope3d_prerotate_kernel(
    const __nv_bfloat16* __restrict__ in,   // [F * H * W, num_h, 64]
    __nv_bfloat16* __restrict__ out,        // [F * H * W, num_h, 64]
    int F, int H, int W, int num_h, int t_offset) {
    int64_t total_pairs = static_cast<int64_t>(F) * H * W * num_h * 32;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;
    int dp = static_cast<int>(idx & 31);
    int64_t tmp = idx >> 5;
    int64_t tok = tmp / num_h;
    int span = H * W;
    int f = static_cast<int>(tok / span);
    int rem = static_cast<int>(tok % span);
    int y = rem / W;
    int x = rem % W;
    int t = t_offset + f;

    float c, s;
    fd_rope3d_pair(dp, t, y, x, c, s);
    int64_t base = idx * 2;
    float v0 = __bfloat162float(in[base]);
    float v1 = __bfloat162float(in[base + 1]);
    out[base] = __float2bfloat16(v0 * c - v1 * s);
    out[base + 1] = __float2bfloat16(v0 * s + v1 * c);
}

// SM89 BF16 Tensor Core WMMA (16x16x16) GQA Local 2D-Window Attention for FlashDecoder-S (num_heads=8, num_kv=2, G=4, hd=64)!
// Each warp processes 1 tile of (4 consecutive x pixels x 4 Q-heads sharing 1 KV-head) = 16 queries (M=16) against BN=16 KV tiles!
__global__ void fd_gqa_local_attn_wmma_kernel(
    const __nv_bfloat16* __restrict__ q_rot, // [qf * H * W, 8, 64]
    const __nv_bfloat16* __restrict__ k_rot, // [nf * H * W, 2, 64]
    const __nv_bfloat16* __restrict__ v,     // [nf * H * W, 2, 64]
    __nv_bfloat16* __restrict__ out,         // [qf * H * W, 8, 64]
    int qf, int nf, int H, int W,
    int win_h, int win_w,
    int group_size, int temporal_window) {
    using namespace nvcuda;
    constexpr int NUM_HEADS = 8;
    constexpr int NUM_KV = 2;
    constexpr int WARPS = 4;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_xtiles = (W + 3) >> 2;
    int tile_id = blockIdx.x * WARPS + warp;
    int total_tiles = qf * H * n_xtiles;
    if (tile_id >= total_tiles) return;

    int kv_head = blockIdx.y;
    int q_frame_local = tile_id / (H * n_xtiles);
    int rem = tile_id % (H * n_xtiles);
    int qy = rem / n_xtiles;
    int qx0 = (rem % n_xtiles) * 4;

    // Per-warp shared memory (4 warps x 5.6 KB = ~22.5 KB/block -> 4 blocks/SM!)
    __shared__ __align__(16) __nv_bfloat16 smem_k[WARPS][16 * 64];
    __shared__ __align__(16) __nv_bfloat16 smem_v[WARPS][16 * 64];
    __shared__ __align__(16) float smem_s[WARPS][16 * 16];
    __shared__ __align__(16) __nv_bfloat16 smem_p[WARPS][16 * 16];
    __shared__ int smem_kx[WARPS][16];

    __nv_bfloat16* sk = smem_k[warp];
    __nv_bfloat16* sv = smem_v[warp];
    float* ss = smem_s[warp];
    __nv_bfloat16* sp = smem_p[warp];
    int* skx = smem_kx[warp];

    // 1. Load Q[16][64] into sk using vectorized uint4 (8 bf16 per uint4 -> 128 uint4 = 4 per lane)
    int64_t q_row_base = (static_cast<int64_t>(q_frame_local) * H + qy) * W;
    #pragma unroll
    for (int u = lane; u < 128; u += 32) {
        int r = u >> 3;        // 0..15
        int vec = u & 7;       // 0..7
        int dx = r >> 2;       // 0..3
        int gh = r & 3;        // 0..3
        int qx = min(W - 1, qx0 + dx);
        int head = kv_head * 4 + gh;
        const uint4* src = reinterpret_cast<const uint4*>(q_rot + ((q_row_base + qx) * NUM_HEADS + head) * 64);
        reinterpret_cast<uint4*>(sk)[u] = src[vec];
    }
    __syncwarp();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag[4];
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        wmma::load_matrix_sync(q_frag[ch], sk + ch * 16, 64);
    }
    __syncwarp();

    // 2. Exact window bounds (union over qx0..min(W-1, qx0+3))
    int prev_f = nf - qf;
    int q_t = prev_f + q_frame_local;
    int qg = q_t / group_size;
    int t_start = max(0, (qg - temporal_window + 1) * group_size);
    int t_end = min(nf, (qg + 1) * group_size);
    int y_start = max(0, qy - win_h / 2);
    int y_end = min(H, qy + win_h / 2);
    int x_min = max(0, qx0 - win_w / 2);
    int x_max = min(W, min(W - 1, qx0 + 3) + win_w / 2);

    int nx = x_max - x_min;
    int ny = y_end - y_start;
    int nt = t_end - t_start;
    int total_kv = nt * ny * nx;

    // Each lane owns ONE query row `my_r = lane >> 1` (0..15) and 8 columns `my_c0 = (lane & 1) * 8` (0 or 8)
    int my_r = lane >> 1;
    int my_c0 = (lane & 1) * 8;
    int my_qx = qx0 + (my_r >> 2);
    int my_xs = max(0, my_qx - win_w / 2);
    int my_xe = min(W, my_qx + win_w / 2);

    float row_max = -1e30f;
    float row_sum = 0.0f;
    float o_acc[4][8];
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) o_acc[ch][j] = 0.0f;
    }

    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);

    // 3. Stream KV in tiles of BN = 16
    for (int kv_base = 0; kv_base < total_kv; kv_base += 16) {
        int tile_n = min(16, total_kv - kv_base);

        if (lane < 16) {
            if (lane < tile_n) {
                int kv_idx = kv_base + lane;
                skx[lane] = x_min + (kv_idx % nx);
            } else {
                skx[lane] = -1;
            }
        }

        // Vectorized 128-bit loads of K and V into sk/sv
        #pragma unroll
        for (int u = lane; u < 128; u += 32) {
            int j = u >> 3;
            int vec = u & 7;
            if (j < tile_n) {
                int kv_idx = kv_base + j;
                int kx = x_min + (kv_idx % nx);
                int tmp = kv_idx / nx;
                int ky = y_start + (tmp % ny);
                int kt = t_start + (tmp / ny);
                int64_t k_tok = (static_cast<int64_t>(kt) * H + ky) * W + kx;
                int64_t off = (k_tok * NUM_KV + kv_head) * 64;
                reinterpret_cast<uint4*>(sk)[u] = reinterpret_cast<const uint4*>(k_rot + off)[vec];
                reinterpret_cast<uint4*>(sv)[u] = reinterpret_cast<const uint4*>(v + off)[vec];
            } else {
                reinterpret_cast<uint4*>(sk)[u] = zero_u4;
                reinterpret_cast<uint4*>(sv)[u] = zero_u4;
            }
        }
        __syncwarp();

        // S = Q @ K^T [16, 16] on Tensor Cores
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag;
            wmma::load_matrix_sync(k_frag, sk + ch * 16, 64);
            wmma::mma_sync(s_frag, q_frag[ch], k_frag, s_frag);
        }
        wmma::store_matrix_sync(ss, s_frag, 16, wmma::mem_row_major);
        __syncwarp();

        // Online softmax over 16 keys (2 lanes cooperate per row)
        float vals[8];
        float lmax = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col = my_c0 + j;
            int kx = skx[col];
            float v_sc = (kx >= my_xs && kx < my_xe) ? (ss[my_r * 16 + col] * 0.125f) : -1e30f;
            vals[j] = v_sc;
            lmax = fmaxf(lmax, v_sc);
        }
        float tile_max = fmaxf(lmax, __shfl_xor_sync(0xffffffff, lmax, 1));
        float new_max = fmaxf(row_max, tile_max);
        float corr = (row_max > -1e29f) ? expf(row_max - new_max) : 0.0f;

        float lsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p = (vals[j] > -1e29f) ? expf(vals[j] - new_max) : 0.0f;
            lsum += p;
            sp[my_r * 16 + my_c0 + j] = __float2bfloat16(p);
        }
        float tile_sum = lsum + __shfl_xor_sync(0xffffffff, lsum, 1);
        row_sum = row_sum * corr + tile_sum;
        row_max = new_max;
        __syncwarp();

        // O = O * corr + P @ V [16, 64] on Tensor Cores (4 chunks of 16 cols)
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag;
        wmma::load_matrix_sync(p_frag, sp, 16);
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_frag;
            wmma::load_matrix_sync(v_frag, sv + ch * 16, 64);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
            wmma::fill_fragment(o_frag, 0.0f);
            wmma::mma_sync(o_frag, p_frag, v_frag, o_frag);
            wmma::store_matrix_sync(ss, o_frag, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[ch][j] = o_acc[ch][j] * corr + ss[my_r * 16 + my_c0 + j];
            }
            __syncwarp();
        }
    }

    // 4. Final normalize & write output
    if (my_qx < W) {
        float inv_d = 1.0f / fmaxf(row_sum, 1e-20f);
        int my_head = kv_head * 4 + (my_r & 3);
        int64_t q_tok = q_row_base + my_qx;
        __nv_bfloat16* op = out + (q_tok * NUM_HEADS + my_head) * 64;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                op[ch * 16 + my_c0 + j] = __float2bfloat16(o_acc[ch][j] * inv_d);
            }
        }
    }
}

// 1 warp (32 lanes) handles 1 query token & 1 head (head_dim=64 -> 1 pair per lane!) - general fallback
__global__ void fd_gqa_local_attn_kernel(
    const __nv_bfloat16* __restrict__ q,    // [qf * H * W, H_heads, 64]
    const __nv_bfloat16* __restrict__ k,    // [nf * H * W, H_kv, 64]
    const __nv_bfloat16* __restrict__ v,    // [nf * H * W, H_kv, 64]
    __nv_bfloat16* __restrict__ out,        // [qf * H * W, H_heads, 64]
    int qf, int nf, int H, int W,
    int num_heads, int num_kv,
    int win_h, int win_w,
    int group_size, int temporal_window) {
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;  // 32 lanes -> 1 pair (2 dims) per lane!
    int q_tok = blockIdx.x * 4 + warp_in_blk;
    int head = blockIdx.y;
    int span = H * W;
    if (q_tok >= qf * span) return;

    int kv_head = head / (num_heads / num_kv);
    int q_frame_local = q_tok / span;
    int rem = q_tok % span;
    int qy = rem / W;
    int qx = rem % W;
    int prev_f = nf - qf;
    int q_t = prev_f + q_frame_local;
    int qg = q_t / group_size;

    // Load & rotate Q (pair lane -> dims [2*lane, 2*lane+1])
    const __nv_bfloat16* qp = q + (static_cast<int64_t>(q_tok) * num_heads + head) * 64;
    float q0_raw = __bfloat162float(qp[lane * 2]);
    float q1_raw = __bfloat162float(qp[lane * 2 + 1]);
    float qc, qs;
    fd_rope3d_pair(lane, q_t, qy, qx, qc, qs);
    float q0 = __bfloat162float(__float2bfloat16(q0_raw * qc - q1_raw * qs));
    float q1 = __bfloat162float(__float2bfloat16(q0_raw * qs + q1_raw * qc));

    // Exact bounds from flashdecoder_wan22.py: dy in [-wh/2, wh/2), dx in [-ww/2, ww/2)
    int y_start = max(0, qy - win_h / 2);
    int y_end = min(H, qy + win_h / 2);
    int x_start = max(0, qx - win_w / 2);
    int x_end = min(W, qx + win_w / 2);

    int t_start = max(0, (qg - temporal_window + 1) * group_size);
    int t_end = min(nf, (qg + 1) * group_size);

    // Precompute inv_freq for this lane
    float inv_f;
    int coord_kind;  // 0=t, 1=y, 2=x
    if (lane < 8) {
        coord_kind = 0;
        inv_f = powf(10000.0f, -static_cast<float>(lane * 2) / 16.0f);
    } else if (lane < 20) {
        coord_kind = 1;
        inv_f = powf(10000.0f, -static_cast<float>((lane - 8) * 2) / 24.0f);
    } else {
        coord_kind = 2;
        inv_f = powf(10000.0f, -static_cast<float>((lane - 20) * 2) / 24.0f);
    }

    float m_max = -1e30f;
    float denom = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    constexpr float scale = 0.125f;  // 1 / sqrt(64)

    for (int kt = t_start; kt < t_end; ++kt) {
        float kc_t = 1.0f, ks_t = 0.0f;
        if (coord_kind == 0) __sincosf(static_cast<float>(kt) * inv_f, &ks_t, &kc_t);
        for (int ky = y_start; ky < y_end; ++ky) {
            float kc_y = kc_t, ks_y = ks_t;
            if (coord_kind == 1) __sincosf(static_cast<float>(ky) * inv_f, &ks_y, &kc_y);
            int64_t row_base = (static_cast<int64_t>(kt) * H + ky) * W;
            for (int kx = x_start; kx < x_end; ++kx) {
                float kc = kc_y, ks = ks_y;
                if (coord_kind == 2) __sincosf(static_cast<float>(kx) * inv_f, &ks, &kc);
                int64_t k_tok = row_base + kx;
                const __nv_bfloat16* kp = k + (k_tok * num_kv + kv_head) * 64;
                const __nv_bfloat16* vp = v + (k_tok * num_kv + kv_head) * 64;

                float k0_raw = __bfloat162float(kp[lane * 2]);
                float k1_raw = __bfloat162float(kp[lane * 2 + 1]);
                float k0 = __bfloat162float(__float2bfloat16(k0_raw * kc - k1_raw * ks));
                float k1 = __bfloat162float(__float2bfloat16(k0_raw * ks + k1_raw * kc));

                float score = warp_reduce_sum(q0 * k0 + q1 * k1) * scale;
                float new_max = fmaxf(m_max, score);
                float exp_s = expf(score - new_max);
                float corr = expf(m_max - new_max);
                denom = denom * corr + exp_s;
                acc0 = acc0 * corr + exp_s * __bfloat162float(vp[lane * 2]);
                acc1 = acc1 * corr + exp_s * __bfloat162float(vp[lane * 2 + 1]);
                m_max = new_max;
            }
        }
    }
    float inv_d = 1.0f / fmaxf(denom, 1e-20f);
    __nv_bfloat16* op = out + (static_cast<int64_t>(q_tok) * num_heads + head) * 64;
    op[lane * 2] = __float2bfloat16(acc0 * inv_d);
    op[lane * 2 + 1] = __float2bfloat16(acc1 * inv_d);
}

__global__ void fd_pixel_shuffle16_crop_f32_kernel(
    const __nv_bfloat16* __restrict__ pixels,  // [4 * H_lat * W_lat, 768]
    float* __restrict__ out_f32,               // [F_take, 3, H_out, W_out]
    int H_lat, int W_lat, int H_out, int W_out,
    bool first_frame) {
    int F_take = first_frame ? 1 : 4;
    int64_t total = static_cast<int64_t>(F_take) * 3 * H_out * W_out;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int x = static_cast<int>(idx % W_out);
    int64_t tmp = idx / W_out;
    int y = static_cast<int>(tmp % H_out);
    tmp /= H_out;
    int c = static_cast<int>(tmp % 3);
    int f_out = static_cast<int>(tmp / 3);
    int f_src = first_frame ? 3 : f_out;

    int hl = y >> 4;
    int wl = x >> 4;
    int py = y & 15;
    int px = x & 15;
    int ch = (c << 8) | (py << 4) | px;
    int64_t src_tok = (static_cast<int64_t>(f_src) * H_lat + hl) * W_lat + wl;
    float v = __bfloat162float(pixels[src_tok * 768 + ch]);
    v = fminf(fmaxf(v, -1.0f), 1.0f) * 0.5f + 0.5f;
    out_f32[idx] = v;
}

// ---------------- 8. Bicubic + Wavelet-EMA Color Fix ----------------

__device__ __forceinline__ float cubic_w(float x) {
    x = fabsf(x);
    constexpr float a = -0.75f;  // PyTorch bicubic uses a = -0.75
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

__global__ void bicubic_u8_to_f32_nchw_kernel(
    const uint8_t* __restrict__ src_u8,
    float* __restrict__ dst_f32,
    int N, int H_in, int W_in, int H_out, int W_out) {
    int64_t total = static_cast<int64_t>(N) * 3 * H_out * W_out;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int x = static_cast<int>(idx % W_out);
    int64_t tmp = idx / W_out;
    int y = static_cast<int>(tmp % H_out);
    tmp /= H_out;
    int c = static_cast<int>(tmp % 3);
    int n = static_cast<int>(tmp / 3);

    float sy = (static_cast<float>(y) + 0.5f) * (static_cast<float>(H_in) / static_cast<float>(H_out)) - 0.5f;
    float sx = (static_cast<float>(x) + 0.5f) * (static_cast<float>(W_in) / static_cast<float>(W_out)) - 0.5f;
    int iy = static_cast<int>(floorf(sy));
    int ix = static_cast<int>(floorf(sx));
    float fy = sy - static_cast<float>(iy);
    float fx = sx - static_cast<float>(ix);

    const uint8_t* frame = src_u8 + static_cast<int64_t>(n) * H_in * W_in * 3;
    float sum = 0.0f;
    float wsum = 0.0f;
    #pragma unroll
    for (int dy = -1; dy <= 2; ++dy) {
        float wy = cubic_w(fy - static_cast<float>(dy));
        int yy = max(0, min(H_in - 1, iy + dy));
        #pragma unroll
        for (int dx = -1; dx <= 2; ++dx) {
            float wx = cubic_w(fx - static_cast<float>(dx));
            int xx = max(0, min(W_in - 1, ix + dx));
            float w = wy * wx;
            sum += w * static_cast<float>(frame[(yy * W_in + xx) * 3 + c]);
            wsum += w;
        }
    }
    float v = (sum / fmaxf(wsum, 1e-6f)) * (1.0f / 255.0f);
    dst_f32[idx] = fminf(fmaxf(v, 0.0f), 1.0f);
}

// 2D a-trous [1, 2, 1] x [1, 2, 1] / 16 blur with replicate padding and dilation = radius
__global__ void atrous_blur_2d_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    float* __restrict__ high_accum,  // optional: high_accum += in - out
    int NC, int H, int W, int radius) {
    int64_t total = static_cast<int64_t>(NC) * H * W;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int x = static_cast<int>(idx % W);
    int64_t tmp = idx / W;
    int y = static_cast<int>(tmp % H);
    int nc = static_cast<int>(tmp / H);

    const float* plane = in + static_cast<int64_t>(nc) * H * W;
    int ym = max(0, y - radius);
    int yp = min(H - 1, y + radius);
    int xm = max(0, x - radius);
    int xp = min(W - 1, x + radius);

    float s =
        1.0f * plane[ym * W + xm] + 2.0f * plane[ym * W + x] + 1.0f * plane[ym * W + xp] +
        2.0f * plane[y  * W + xm] + 4.0f * plane[y  * W + x] + 2.0f * plane[y  * W + xp] +
        1.0f * plane[yp * W + xm] + 2.0f * plane[yp * W + x] + 1.0f * plane[yp * W + xp];
    float blurred = s * 0.0625f;
    out[idx] = blurred;
    if (high_accum) {
        high_accum[idx] += (plane[y * W + x] - blurred);
    }
}

__global__ void wavelet_ema_finalize_frame_kernel(
    const float* __restrict__ content,     // [3, H, W]
    const float* __restrict__ high_detail, // [3, H, W]
    const float* __restrict__ low_ref,     // [3, H, W]
    float* __restrict__ ema_state,         // [3, H, W]
    uint8_t* __restrict__ out_u8_hwc,      // [H, W, 3]
    int H, int W, float alpha, bool init_ema) {
    int64_t total = static_cast<int64_t>(3) * H * W;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int x = static_cast<int>(idx % W);
    int64_t tmp = idx / W;
    int y = static_cast<int>(tmp % H);
    int c = static_cast<int>(tmp / H);

    float cont = content[idx];
    float fixed = fminf(fmaxf(high_detail[idx] + low_ref[idx], 0.0f), 1.0f);
    float delta = fixed - cont;
    float ema = init_ema ? delta : (ema_state[idx] * (1.0f - alpha) + delta * alpha);
    ema_state[idx] = ema;
    float out_f = fminf(fmaxf(cont + ema, 0.0f), 1.0f);
    out_u8_hwc[(y * W + x) * 3 + c] = static_cast<uint8_t>(rintf(out_f * 255.0f));
}

}  // namespace

// ================= Public Launchers =================

void launch_prep_lq_block_bf16(
    const uint8_t* src_u8, __nv_bfloat16* dst_bf16,
    int T_valid, int T_blk, int H_in, int W_in,
    int H_out, int W_out, int H_pad, int W_pad, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(3) * T_blk * H_pad * W_pad;
    int blocks = static_cast<int>((total + 255) / 256);
    prep_lq_block_kernel<<<blocks, 256, 0, stream>>>(
        src_u8, dst_bf16, T_valid, T_blk, H_in, W_in, H_out, W_out, H_pad, W_pad);
}

void launch_pixel_unshuffle16_cthw(const __nv_bfloat16* in, __nv_bfloat16* out, int T, int H, int W, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(768) * T * (H / 16) * (W / 16);
    int blocks = static_cast<int>((total + 255) / 256);
    pixel_unshuffle16_cthw_kernel<<<blocks, 256, 0, stream>>>(in, out, T, H, W);
}

void launch_causal_conv3d_build_comb(
    const __nv_bfloat16* hist, const __nv_bfloat16* in_cthw, __nv_bfloat16* comb,
    int C_in, int hist_len, int T_in, int left_pad, int local_start, int T_conv_in, int HW,
    cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(C_in) * T_conv_in * HW;
    causal_conv3d_build_comb_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        hist, in_cthw, comb, C_in, hist_len, T_in, left_pad, local_start, T_conv_in, HW);
}

void launch_cthw_scatter_frame(
    const __nv_bfloat16* src_cm, __nv_bfloat16* dst_cthw,
    int C_out, int T_out, int to, int M_1f, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(C_out) * M_1f;
    cthw_scatter_frame_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        src_cm, dst_cthw, C_out, T_out, to, M_1f);
}

void launch_causal_conv3d_save_hist(
    const __nv_bfloat16* hist, const __nv_bfloat16* in_cthw, __nv_bfloat16* tmp_hist, __nv_bfloat16* dst_hist,
    int C_in, int hist_len, int T_in, int tail_start, int new_hist, int HW,
    cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(C_in) * new_hist * HW;
    causal_conv3d_save_hist_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        hist, in_cthw, tmp_hist, C_in, hist_len, T_in, tail_start, new_hist, HW);
    cudaMemcpyAsync(dst_hist, tmp_hist, static_cast<size_t>(total) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
}

void launch_conv3d_im2col_bf16(
    const __nv_bfloat16* comb, __nv_bfloat16* col,
    int C_in, int T_comb, int H_in, int W_in,
    int T_out, int H_out, int W_out, int stride_t, int stride_s, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(T_out) * H_out * W_out * C_in * 36;
    int blocks = static_cast<int>((total + 255) / 256);
    conv3d_im2col_kernel<<<blocks, 256, 0, stream>>>(
        comb, col, C_in, T_comb, H_in, W_in, T_out, H_out, W_out, stride_t, stride_s);
}

void launch_cthw_channel_rmsnorm_silu(
    const __nv_bfloat16* gemm_out, const float* norm_w, __nv_bfloat16* out_cthw,
    int M, int C_out, float eps, cudaStream_t stream) {
    cthw_channel_rmsnorm_silu_kernel<<<M, 256, 0, stream>>>(gemm_out, norm_w, out_cthw, M, C_out, eps);
}

void launch_transpose_cm_to_mc_bf16(const __nv_bfloat16* in_cm, __nv_bfloat16* out_mc, int C, int M, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(C) * M;
    int blocks = static_cast<int>((total + 255) / 256);
    transpose_cm_to_mc_kernel<<<blocks, 256, 0, stream>>>(in_cm, out_mc, C, M);
}

void launch_add_inplace_bf16(__nv_bfloat16* a, const __nv_bfloat16* b, int64_t numel, cudaStream_t stream) {
    int blocks = static_cast<int>((numel + 255) / 256);
    add_inplace_bf16_kernel<<<blocks, 256, 0, stream>>>(a, b, numel);
}

void launch_fill_normal_f32_bf16(float* out_f32, __nv_bfloat16* out_bf16, int64_t numel, uint64_t seed, uint64_t offset, cudaStream_t stream) {
    int64_t pairs = (numel + 1) / 2;
    int blocks = static_cast<int>((pairs + 255) / 256);
    fill_normal_kernel<<<blocks, 256, 0, stream>>>(out_f32, out_bf16, numel, seed, offset);
}

void launch_recavsr_ln_mod_to_fp8(
    const __nv_bfloat16* x, const float* mod6, __nv_bfloat16* tmp_bf16,
    __nv_fp8_e4m3* q_out, uint32_t* amax_u32, float* scale_out,
    int M, int M_pad, int C, int slot_shift, int slot_scale, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32, 0, sizeof(uint32_t), stream);
    recavsr_ln_mod_kernel<<<M, 256, 0, stream>>>(x, mod6, tmp_bf16, amax_u32, M, C, slot_shift, slot_scale);
    fp8_scale_from_amax_kernel<<<1, 1, 0, stream>>>(amax_u32, scale_out);
    int64_t total = static_cast<int64_t>(M_pad) * C;
    bf16_to_fp8_pad_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(tmp_bf16, q_out, scale_out, M, M_pad, C);
}

void launch_recavsr_res_gate_ln2_to_fp8(
    __nv_bfloat16* x, const __nv_bfloat16* y, const float* mod6,
    const __nv_bfloat16* norm2_w, const __nv_bfloat16* norm2_b,
    __nv_bfloat16* tmp_bf16, __nv_fp8_e4m3* q_out, uint32_t* amax_u32, float* scale_out,
    int M, int M_pad, int C, int slot_gate, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32, 0, sizeof(uint32_t), stream);
    recavsr_res_gate_ln2_kernel<<<M, 256, 0, stream>>>(x, y, mod6, norm2_w, norm2_b, tmp_bf16, amax_u32, M, C, slot_gate);
    fp8_scale_from_amax_kernel<<<1, 1, 0, stream>>>(amax_u32, scale_out);
    int64_t total = static_cast<int64_t>(M_pad) * C;
    bf16_to_fp8_pad_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(tmp_bf16, q_out, scale_out, M, M_pad, C);
}

void launch_recavsr_res_ln_mod_to_fp8(
    __nv_bfloat16* x, const __nv_bfloat16* y, const float* mod6,
    __nv_bfloat16* tmp_bf16, __nv_fp8_e4m3* q_out, uint32_t* amax_u32, float* scale_out,
    int M, int M_pad, int C, int slot_shift, int slot_scale, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32, 0, sizeof(uint32_t), stream);
    recavsr_res_ln_mod_kernel<<<M, 256, 0, stream>>>(x, y, mod6, tmp_bf16, amax_u32, M, C, slot_shift, slot_scale);
    fp8_scale_from_amax_kernel<<<1, 1, 0, stream>>>(amax_u32, scale_out);
    int64_t total = static_cast<int64_t>(M_pad) * C;
    bf16_to_fp8_pad_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(tmp_bf16, q_out, scale_out, M, M_pad, C);
}

void launch_recavsr_res_gate_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, const float* mod6, int M, int C, int slot_gate, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(M) * C;
    recavsr_res_gate_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(x, y, mod6 + static_cast<int64_t>(slot_gate) * C, M, C);
}

void launch_recavsr_final_ln_mod_bf16(
    const __nv_bfloat16* x, const float* final_shift, const float* final_scale,
    __nv_bfloat16* out, int M, int C, cudaStream_t stream) {
    recavsr_final_ln_mod_kernel<<<M, 256, 0, stream>>>(x, final_shift, final_scale, out, M, C);
}

void launch_recavsr_split_qkv_rmsnorm_srope(
    const __nv_bfloat16* qkv, const __nv_bfloat16* norm_q_w, const __nv_bfloat16* norm_k_w,
    const float* spatial_cos, const float* spatial_sin,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    int F, int H_tok, int W_tok, int H_heads, cudaStream_t stream) {
    int span = H_tok * W_tok;
    int S = F * span;
    int C = H_heads * 128;
    recavsr_split_qkv_rmsnorm_srope_kernel<<<S, 256, 0, stream>>>(
        qkv, norm_q_w, norm_k_w, spatial_cos, spatial_sin, q_out, k_out, v_out, S, span, C, H_heads);
}

// Fast Tensor-Core FlashAttention-2 dispatcher for 720p (0 or 1 extra row/col over window!)
struct Fa2Scratch {
    __nv_bfloat16* q_buf = nullptr;
    __nv_bfloat16* k_buf = nullptr;
    __nv_bfloat16* v_buf = nullptr;
    __nv_bfloat16* o_buf = nullptr;
    float* lse_buf = nullptr;
    int32_t* d_valid_slots = nullptr;
    int32_t* d_valid_ppos = nullptr;
    size_t cap_q_elems = 0;
    size_t cap_kv_elems = 0;
    size_t cap_lse = 0;

    void ensure(size_t q_elems, size_t kv_elems, size_t lse_elems) {
        if (q_elems > cap_q_elems) {
            if (q_buf) cudaFree(q_buf);
            if (o_buf) cudaFree(o_buf);
            ck_cuda(cudaMalloc(&q_buf, q_elems * sizeof(__nv_bfloat16)), "fa2 q_buf");
            ck_cuda(cudaMalloc(&o_buf, q_elems * sizeof(__nv_bfloat16)), "fa2 o_buf");
            cap_q_elems = q_elems;
        }
        if (kv_elems > cap_kv_elems) {
            if (k_buf) cudaFree(k_buf);
            if (v_buf) cudaFree(v_buf);
            ck_cuda(cudaMalloc(&k_buf, kv_elems * sizeof(__nv_bfloat16)), "fa2 k_buf");
            ck_cuda(cudaMalloc(&v_buf, kv_elems * sizeof(__nv_bfloat16)), "fa2 v_buf");
            cap_kv_elems = kv_elems;
        }
        if (lse_elems > cap_lse) {
            if (lse_buf) cudaFree(lse_buf);
            ck_cuda(cudaMalloc(&lse_buf, lse_elems * sizeof(float)), "fa2 lse_buf");
            cap_lse = lse_elems;
        }
        if (!d_valid_slots) {
            ck_cuda(cudaMalloc(&d_valid_slots, 32 * sizeof(int32_t)), "fa2 slots");
            ck_cuda(cudaMalloc(&d_valid_ppos, 32 * sizeof(int32_t)), "fa2 ppos");
        }
    }
};

static Fa2Scratch g_fa2_scratch;

void launch_recavsr_window_attn_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* ck, const __nv_bfloat16* cv,
    const __nv_bfloat16* pk, const __nv_bfloat16* pv,
    const int32_t* slots_host, const int32_t* past_pos_host, const int32_t* q_pos_dev,
    const float* temp_cos, const float* temp_sin,
    __nv_bfloat16* out,
    int F_q, int cap, int H_tok, int W_tok, int H_heads, int t_pairs,
    int win_h, int win_w, cudaStream_t stream) {
    // Compact valid slots directly on host (zero D2H readback, zero cudaStreamSynchronize!)
    int n_past = 0;
    int32_t vs[16], vp[16];
    if (cap > 0 && slots_host && past_pos_host) {
        for (int i = 0; i < cap; ++i) {
            if (slots_host[i] >= 0) {
                vs[n_past] = slots_host[i];
                vp[n_past] = past_pos_host[i];
                ++n_past;
            }
        }
    }
    g_fa2_scratch.ensure(
        static_cast<size_t>(F_q) * H_tok * W_tok * H_heads * 128,
        static_cast<size_t>(n_past + F_q) * H_tok * W_tok * H_heads * 128,
        static_cast<size_t>(H_heads) * ((F_q * H_tok * W_tok + 127) / 128 * 128));
    if (n_past > 0) {
        cudaMemcpyAsync(g_fa2_scratch.d_valid_slots, vs, n_past * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(g_fa2_scratch.d_valid_ppos, vp, n_past * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    }

    auto run_fa2_box = [&](int qy0, int qx0, int qbh, int qbw, int ky0, int kx0, int kh, int kw) {
        int S_q = F_q * qbh * qbw;
        int S_kv = (n_past + F_q) * kh * kw;
        int64_t q_pairs = static_cast<int64_t>(S_q) * H_heads * 64;
        gather_q_trope_subgrid_kernel<<<static_cast<int>((q_pairs + 255) / 256), 256, 0, stream>>>(
            q, q_pos_dev, temp_cos, temp_sin, g_fa2_scratch.q_buf,
            F_q, H_tok, W_tok, qy0, qx0, qbh, qbw, H_heads, t_pairs);
        int64_t kv_pairs = static_cast<int64_t>(S_kv) * H_heads * 64;
        gather_kv_trope_subgrid_kernel<<<static_cast<int>((kv_pairs + 255) / 256), 256, 0, stream>>>(
            ck, cv, pk, pv, g_fa2_scratch.d_valid_slots, g_fa2_scratch.d_valid_ppos, q_pos_dev,
            temp_cos, temp_sin, g_fa2_scratch.k_buf, g_fa2_scratch.v_buf,
            n_past, F_q, H_tok, W_tok, ky0, kx0, kh, kw, H_heads, t_pairs);
        wearact::launch_flash_attn_bf16_shd(
            g_fa2_scratch.q_buf, g_fa2_scratch.k_buf, g_fa2_scratch.v_buf,
            g_fa2_scratch.o_buf, g_fa2_scratch.lse_buf, S_q, S_kv, H_heads, stream);
        int64_t o_elems = static_cast<int64_t>(S_q) * H_heads * 128;
        scatter_out_subgrid_kernel<<<static_cast<int>((o_elems + 255) / 256), 256, 0, stream>>>(
            g_fa2_scratch.o_buf, out, F_q, H_tok, W_tok, qy0, qx0, qbh, qbw, H_heads);
    };

    int extra_h = max(0, H_tok - win_h);
    int extra_w = max(0, W_tok - win_w);
    if (extra_h == 0 && extra_w == 0) {
        // Full grid covered: single Tensor Core FA2 pass!
        run_fa2_box(0, 0, H_tok, W_tok, 0, 0, H_tok, W_tok);
        return;
    }
    if (extra_h == 0 && extra_w == 1) {
        // Exact 2-box split along W (e.g. 720x1280 portrait: 40x23 with window 40x22!)
        int split_x = win_w / 2 + 1;  // qx < split_x -> left=0; qx >= split_x -> left=1
        run_fa2_box(0, 0, H_tok, split_x, 0, 0, H_tok, win_w);
        run_fa2_box(0, split_x, H_tok, W_tok - split_x, 0, 1, H_tok, win_w);
        return;
    }
    if (extra_h == 1 && extra_w == 0) {
        // Exact 2-box split along H (e.g. 1280x720 landscape 23x40 or 720x720 square 23x23 with window 22x40!)
        int split_y = win_h / 2 + 1;  // qy < split_y -> top=0; qy >= split_y -> top=1
        run_fa2_box(0, 0, split_y, W_tok, 0, 0, win_h, W_tok);
        run_fa2_box(split_y, 0, H_tok - split_y, W_tok, 1, 0, win_h, W_tok);
        return;
    }
    // General exact fallback
    dim3 grid(F_q * H_tok * W_tok, H_heads);
    recavsr_window_attn_fallback_kernel<<<grid, 32, 0, stream>>>(
        q, ck, cv, pk, pv,
        n_past > 0 ? g_fa2_scratch.d_valid_slots : nullptr,
        n_past > 0 ? g_fa2_scratch.d_valid_ppos : nullptr,
        q_pos_dev,
        temp_cos, temp_sin, out, F_q, n_past, H_tok, W_tok, H_heads, t_pairs, win_h, win_w);
}

void launch_recavsr_unpatchify_and_denorm(
    const __nv_bfloat16* proj_out, const float* noise_f32,
    const float* latents_mean, const float* latents_std,
    float* result_f32, __nv_bfloat16* result_bf16, __nv_bfloat16* dec_in_bf16,
    int F, int H_lat, int W_lat, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(48) * F * H_lat * W_lat;
    recavsr_unpatchify_denorm_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        proj_out, noise_f32, latents_mean, latents_std, result_f32, result_bf16, dec_in_bf16, F, H_lat, W_lat);
}

void launch_rmsnorm_eps_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int C, float eps, cudaStream_t stream) {
    int threads = (C <= 64) ? 64 : 256;
    rmsnorm_eps_bf16_kernel<<<rows, threads, 0, stream>>>(x, w, out, rows, C, eps);
}

void launch_fd_lr_unshuffle16(
    const __nv_bfloat16* lq_cthw, int t_offset, int F_rgb, int T_blk, int H_pad, int W_pad,
    __nv_bfloat16* out_tokens, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(F_rgb) * (H_pad / 16) * (W_pad / 16) * 768;
    fd_lr_unshuffle16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        lq_cthw, t_offset, F_rgb, T_blk, H_pad, W_pad, out_tokens);
}

void launch_fd_lr_group4(
    const __nv_bfloat16* feat48, __nv_bfloat16* early192, __nv_bfloat16* late48,
    int H_lat, int W_lat, bool first_chunk, cudaStream_t stream) {
    int HW = H_lat * W_lat;
    int64_t total = static_cast<int64_t>(4) * HW * 48;
    fd_lr_group4_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        feat48, early192, late48, HW, first_chunk);
}

void launch_fd_temporal_reorder(const __nv_bfloat16* in, __nv_bfloat16* out, int HW, int dim, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(4) * HW * dim;
    fd_temporal_reorder_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, HW, dim);
}

void launch_swiglu_mul_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, int64_t numel, cudaStream_t stream) {
    swiglu_mul_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(gate, up, out, numel);
}

struct FdAttnScratch {
    __nv_bfloat16* q_rot = nullptr;
    __nv_bfloat16* k_rot = nullptr;
    size_t cap_q = 0;
    size_t cap_k = 0;

    void ensure(size_t q_elems, size_t k_elems) {
        if (q_elems > cap_q) {
            if (q_rot) cudaFree(q_rot);
            ck_cuda(cudaMalloc(&q_rot, q_elems * sizeof(__nv_bfloat16)), "fd q_rot");
            cap_q = q_elems;
        }
        if (k_elems > cap_k) {
            if (k_rot) cudaFree(k_rot);
            ck_cuda(cudaMalloc(&k_rot, k_elems * sizeof(__nv_bfloat16)), "fd k_rot");
            cap_k = k_elems;
        }
    }
};

static FdAttnScratch g_fd_scratch;

void launch_fd_gqa_local_attn_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out,
    int qf, int nf, int H, int W, int num_heads, int num_kv,
    int win_h, int win_w, int group_size, int temporal_window, cudaStream_t stream) {
    if (num_heads == 8 && num_kv == 2) {
        size_t q_elems = static_cast<size_t>(qf) * H * W * num_heads * 64;
        size_t k_elems = static_cast<size_t>(nf) * H * W * num_kv * 64;
        g_fd_scratch.ensure(q_elems, k_elems);
        int64_t q_pairs = static_cast<int64_t>(qf) * H * W * num_heads * 32;
        int64_t k_pairs = static_cast<int64_t>(nf) * H * W * num_kv * 32;
        fd_rope3d_prerotate_kernel<<<static_cast<int>((q_pairs + 255) / 256), 256, 0, stream>>>(
            q, g_fd_scratch.q_rot, qf, H, W, num_heads, nf - qf);
        fd_rope3d_prerotate_kernel<<<static_cast<int>((k_pairs + 255) / 256), 256, 0, stream>>>(
            k, g_fd_scratch.k_rot, nf, H, W, num_kv, 0);
        int n_xtiles = (W + 3) >> 2;
        int total_tiles = qf * H * n_xtiles;
        dim3 grid((total_tiles + 3) / 4, num_kv);
        fd_gqa_local_attn_wmma_kernel<<<grid, 128, 0, stream>>>(
            g_fd_scratch.q_rot, g_fd_scratch.k_rot, v, out,
            qf, nf, H, W, win_h, win_w, group_size, temporal_window);
        return;
    }
    int total_q = qf * H * W;
    dim3 grid((total_q + 3) / 4, num_heads);
    fd_gqa_local_attn_kernel<<<grid, 128, 0, stream>>>(
        q, k, v, out, qf, nf, H, W, num_heads, num_kv, win_h, win_w, group_size, temporal_window);
}

void launch_fd_pixel_shuffle16_crop_f32(
    const __nv_bfloat16* pixels, float* out_f32_nchw,
    int H_lat, int W_lat, int H_out, int W_out, bool first_frame, cudaStream_t stream) {
    int F_take = first_frame ? 1 : 4;
    int64_t total = static_cast<int64_t>(F_take) * 3 * H_out * W_out;
    fd_pixel_shuffle16_crop_f32_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        pixels, out_f32_nchw, H_lat, W_lat, H_out, W_out, first_frame);
}

void launch_bicubic_u8_to_f32_nchw(
    const uint8_t* src_u8, float* dst_f32,
    int N, int H_in, int W_in, int H_out, int W_out, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(N) * 3 * H_out * W_out;
    bicubic_u8_to_f32_nchw_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        src_u8, dst_f32, N, H_in, W_in, H_out, W_out);
}

void launch_wavelet_ema_to_u8(
    const float* content_f32, const float* ref_f32,
    float* tmp_a, float* tmp_b, float* tmp_c, float* high_detail,
    float* ema_state, bool* has_ema_state,
    uint8_t* out_u8_nhwc, int N, int H, int W, float alpha, cudaStream_t stream) {
    int NC = N * 3;
    int64_t total = static_cast<int64_t>(NC) * H * W;
    int blocks = static_cast<int>((total + 255) / 256);
    cudaMemsetAsync(high_detail, 0, total * sizeof(float), stream);

    const int radii[5] = {1, 2, 4, 8, 16};
    const float* cur_c = content_f32;
    float* nxt_c = tmp_a;
    const float* cur_r = ref_f32;
    float* nxt_r = tmp_c;

    // 5-level a-trous B3-spline decomposition for content (accumulating high_detail) and reference
    for (int lv = 0; lv < 5; ++lv) {
        int r = radii[lv];
        // Content blur
        atrous_blur_2d_kernel<<<blocks, 256, 0, stream>>>(cur_c, nxt_c, high_detail, NC, H, W, r);
        // Swap content ping-pong (tmp_a <-> tmp_b)
        cur_c = nxt_c;
        nxt_c = (nxt_c == tmp_a) ? tmp_b : tmp_a;
    }
    // Reference 5-level blur (reuse tmp_a/tmp_b now that high_detail is finished!)
    cur_r = ref_f32;
    nxt_r = tmp_a;
    for (int lv = 0; lv < 5; ++lv) {
        int r = radii[lv];
        atrous_blur_2d_kernel<<<blocks, 256, 0, stream>>>(cur_r, nxt_r, nullptr, NC, H, W, r);
        cur_r = nxt_r;
        nxt_r = (nxt_r == tmp_a) ? tmp_b : tmp_a;
    }
    // Causal per-frame EMA + uint8 NHWC output
    int64_t frame_elems = static_cast<int64_t>(3) * H * W;
    int fblocks = static_cast<int>((frame_elems + 255) / 256);
    for (int f = 0; f < N; ++f) {
        bool init_ema = !(*has_ema_state);
        wavelet_ema_finalize_frame_kernel<<<fblocks, 256, 0, stream>>>(
            content_f32 + f * frame_elems,
            high_detail + f * frame_elems,
            cur_r + f * frame_elems,
            ema_state,
            out_u8_nhwc + static_cast<int64_t>(f) * H * W * 3,
            H, W, alpha, init_ema);
        *has_ema_state = true;
    }
}

}  // namespace joi
