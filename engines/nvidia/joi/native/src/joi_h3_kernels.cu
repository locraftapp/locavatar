#include "joi_h3_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace joi {

namespace {

inline void ck_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

__constant__ float c_joi_codebook[16];

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

__device__ __forceinline__ float block256_reduce_sum(float v, float* smem8) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem8[wid] = v;
    __syncthreads();
    v = (threadIdx.x < 8) ? smem8[threadIdx.x] : 0.0f;
    if (wid == 0) {
        v = warp_reduce_sum(v);
        if (lane == 0) smem8[0] = v;
    }
    __syncthreads();
    float out = smem8[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block256_reduce_max(float v, float* smem8) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem8[wid] = v;
    __syncthreads();
    v = (threadIdx.x < 8) ? smem8[threadIdx.x] : 0.0f;
    if (wid == 0) {
        v = warp_reduce_max(v);
        if (lane == 0) smem8[0] = v;
    }
    __syncthreads();
    float out = smem8[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block128_reduce_sum(float v, float* smem4) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem4[wid] = v;
    __syncthreads();
    v = (threadIdx.x < 4) ? smem4[threadIdx.x] : 0.0f;
    if (wid == 0) {
        v = warp_reduce_sum(v);
        if (lane == 0) smem4[0] = v;
    }
    __syncthreads();
    float out = smem4[0];
    __syncthreads();
    return out;
}

// Exact orthonormal Sylvester Hadamard-256 (H_256 / 16) across 256 threads in a block!
__device__ __forceinline__ float fwht256_block(float v, float* smem256, int tid) {
    // Stages 0..4 (strides 1, 2, 4, 8, 16) in registers via warp shuffle
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        float other = __shfl_xor_sync(0xffffffff, v, s);
        v = (tid & s) ? (other - v) : (v + other);
    }
    smem256[tid] = v;
    __syncthreads();
    // Stages 5..7 (strides 32, 64, 128) via SMEM
    #pragma unroll
    for (int s = 32; s <= 128; s <<= 1) {
        float other = smem256[tid ^ s];
        v = (tid & s) ? (other - v) : (v + other);
        __syncthreads();
        smem256[tid] = v;
        __syncthreads();
    }
    return v * 0.0625f;
}

__device__ __forceinline__ int8_t quant_s8_val(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    return static_cast<int8_t>(max(-127, min(127, q)));
}

__device__ __forceinline__ uint32_t pack_s8x4(float v0, float v1, float v2, float v3) {
    int i0 = max(-127, min(127, __float2int_rn(v0)));
    int i1 = max(-127, min(127, __float2int_rn(v1)));
    int i2 = max(-127, min(127, __float2int_rn(v2)));
    int i3 = max(-127, min(127, __float2int_rn(v3)));
    return (static_cast<uint32_t>(i0) & 0xFFu)
         | ((static_cast<uint32_t>(i1) & 0xFFu) << 8)
         | ((static_cast<uint32_t>(i2) & 0xFFu) << 16)
         | ((static_cast<uint32_t>(i3) & 0xFFu) << 24);
}

// ---------------- W4A8 Unpack-to-INT8 Kernel ----------------

// Each thread unpacks 1 group of 16 weights: 8 bytes qdata + 1 byte FP8 gscale -> 16 int8 (1 uint4 store!)
__global__ void w4a8_unpack_to_s8_kernel(
    const uint8_t* __restrict__ qdata,
    const __nv_fp8_e4m3* __restrict__ gscale,
    const float* __restrict__ inv_rm,
    int8_t* __restrict__ w_i8,
    int N, int K) {
    int n_groups = K >> 4;  // K / 16
    int64_t total_groups = static_cast<int64_t>(N) * n_groups;
    int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_groups) return;

    int r = static_cast<int>(gid / n_groups);

    uint2 q8 = reinterpret_cast<const uint2*>(qdata + gid * 8)[0];
    float gs = static_cast<float>(gscale[gid]);
    float factor = gs * inv_rm[r];

    uint32_t lo = q8.x;
    uint32_t hi = q8.y;
    uint4 out;
    out.x = pack_s8x4(
        c_joi_codebook[(lo >> 0) & 15u] * factor,
        c_joi_codebook[(lo >> 4) & 15u] * factor,
        c_joi_codebook[(lo >> 8) & 15u] * factor,
        c_joi_codebook[(lo >> 12) & 15u] * factor);
    out.y = pack_s8x4(
        c_joi_codebook[(lo >> 16) & 15u] * factor,
        c_joi_codebook[(lo >> 20) & 15u] * factor,
        c_joi_codebook[(lo >> 24) & 15u] * factor,
        c_joi_codebook[(lo >> 28) & 15u] * factor);
    out.z = pack_s8x4(
        c_joi_codebook[(hi >> 0) & 15u] * factor,
        c_joi_codebook[(hi >> 4) & 15u] * factor,
        c_joi_codebook[(hi >> 8) & 15u] * factor,
        c_joi_codebook[(hi >> 12) & 15u] * factor);
    out.w = pack_s8x4(
        c_joi_codebook[(hi >> 16) & 15u] * factor,
        c_joi_codebook[(hi >> 20) & 15u] * factor,
        c_joi_codebook[(hi >> 24) & 15u] * factor,
        c_joi_codebook[(hi >> 28) & 15u] * factor);
    reinterpret_cast<uint4*>(w_i8 + gid * 16)[0] = out;
}

// ---------------- Sylvester FWHT-256 + Per-Row INT8 Quantization Kernels ----------------

template <int MAX_G>
__global__ void fwht256_quant_s8_kernel(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_scale,
    int M, int M_pad, int K) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int n_g = K >> 8;
    if (row >= M_pad) return;
    int8_t* dst = x_i8 + static_cast<int64_t>(row) * K;
    if (row >= M) {
        for (int g = 0; g < n_g; ++g) dst[g * 256 + tid] = 0;
        return;
    }
    __shared__ float smem256[256];
    __shared__ float smem8[8];
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * K;

    float reg[MAX_G];
    float lmax = 0.0f;
    for (int g = 0; g < n_g; ++g) {
        float v = __bfloat162float(xr[g * 256 + tid]);
        v = fwht256_block(v, smem256, tid);
        reg[g] = v;
        lmax = fmaxf(lmax, fabsf(v));
    }
    float row_amax = block256_reduce_max(lmax, smem8);
    float scale = fmaxf(row_amax / 127.0f, 1e-8f);
    if (tid == 0) x_scale[row] = scale;
    float inv_s = 1.0f / scale;
    for (int g = 0; g < n_g; ++g) {
        dst[g * 256 + tid] = quant_s8_val(reg[g], inv_s);
    }
}

template <int MAX_G>
__global__ void rms_adaln_fwht256_quant_s8_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ scale6,
    const __nv_bfloat16* __restrict__ shift6,
    const int32_t* __restrict__ tags,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_scale,
    int M, int M_pad, int K, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int n_g = K >> 8;
    if (row >= M_pad) return;
    int8_t* dst = x_i8 + static_cast<int64_t>(row) * K;
    if (row >= M) {
        for (int g = 0; g < n_g; ++g) dst[g * 256 + tid] = 0;
        return;
    }
    __shared__ float smem256[256];
    __shared__ float smem8[8];
    const __nv_bfloat16* xr = hidden + static_cast<int64_t>(row) * K;
    int tag = tags[row];
    const __nv_bfloat16* sc_row = scale6 + static_cast<int64_t>(tag) * K;
    const __nv_bfloat16* sh_row = shift6 + static_cast<int64_t>(tag) * K;

    float reg[MAX_G];
    float sq = 0.0f;
    for (int g = 0; g < n_g; ++g) {
        float v = __bfloat162float(xr[g * 256 + tid]);
        reg[g] = v;
        sq += v * v;
    }
    float rstd = rsqrtf(block256_reduce_sum(sq, smem8) / static_cast<float>(K) + eps);

    float lmax = 0.0f;
    for (int g = 0; g < n_g; ++g) {
        int col = g * 256 + tid;
        float v = (reg[g] * rstd) * __bfloat162float(norm_w[col]);
        v = v * (1.0f + __bfloat162float(sc_row[col])) + __bfloat162float(sh_row[col]);
        v = __bfloat162float(__float2bfloat16(v));
        v = fwht256_block(v, smem256, tid);
        reg[g] = v;
        lmax = fmaxf(lmax, fabsf(v));
    }
    float row_amax = block256_reduce_max(lmax, smem8);
    float scale = fmaxf(row_amax / 127.0f, 1e-8f);
    if (tid == 0) x_scale[row] = scale;
    float inv_s = 1.0f / scale;
    for (int g = 0; g < n_g; ++g) {
        dst[g * 256 + tid] = quant_s8_val(reg[g], inv_s);
    }
}

template <int MAX_G>
__global__ void dequant_gated_res_rms_adaln_fwht256_quant_s8_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const int32_t* __restrict__ y_i32,
    const float* __restrict__ y_x_scale,
    const float* __restrict__ y_w_scale,
    const __nv_bfloat16* __restrict__ gate6,
    const __nv_bfloat16* __restrict__ norm2_w,
    const __nv_bfloat16* __restrict__ scale2_6,
    const __nv_bfloat16* __restrict__ shift2_6,
    const int32_t* __restrict__ tags,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_scale,
    int M, int M_pad, int K, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int n_g = K >> 8;
    if (row >= M_pad) return;
    int8_t* dst = x_i8 + static_cast<int64_t>(row) * K;
    if (row >= M) {
        for (int g = 0; g < n_g; ++g) dst[g * 256 + tid] = 0;
        return;
    }
    __shared__ float smem256[256];
    __shared__ float smem8[8];
    __nv_bfloat16* xr = hidden + static_cast<int64_t>(row) * K;
    const int32_t* yr = y_i32 + static_cast<int64_t>(row) * K;
    float yxs = y_x_scale[row];
    int tag = tags[row];
    const __nv_bfloat16* gt_row = gate6 + static_cast<int64_t>(tag) * K;
    const __nv_bfloat16* sc_row = scale2_6 + static_cast<int64_t>(tag) * K;
    const __nv_bfloat16* sh_row = shift2_6 + static_cast<int64_t>(tag) * K;

    float reg[MAX_G];
    float sq = 0.0f;
    for (int g = 0; g < n_g; ++g) {
        int col = g * 256 + tid;
        float sub = static_cast<float>(yr[col]) * yxs * y_w_scale[col];
        float nv = __bfloat162float(xr[col]) + __bfloat162float(gt_row[col]) * sub;
        __nv_bfloat16 nvb = __float2bfloat16(nv);
        xr[col] = nvb;
        float nvf = __bfloat162float(nvb);
        reg[g] = nvf;
        sq += nvf * nvf;
    }
    float rstd = rsqrtf(block256_reduce_sum(sq, smem8) / static_cast<float>(K) + eps);

    float lmax = 0.0f;
    for (int g = 0; g < n_g; ++g) {
        int col = g * 256 + tid;
        float v = (reg[g] * rstd) * __bfloat162float(norm2_w[col]);
        v = v * (1.0f + __bfloat162float(sc_row[col])) + __bfloat162float(sh_row[col]);
        v = __bfloat162float(__float2bfloat16(v));
        v = fwht256_block(v, smem256, tid);
        reg[g] = v;
        lmax = fmaxf(lmax, fabsf(v));
    }
    float row_amax = block256_reduce_max(lmax, smem8);
    float scale = fmaxf(row_amax / 127.0f, 1e-8f);
    if (tid == 0) x_scale[row] = scale;
    float inv_s = 1.0f / scale;
    for (int g = 0; g < n_g; ++g) {
        dst[g * 256 + tid] = quant_s8_val(reg[g], inv_s);
    }
}

template <int MAX_G>
__global__ void dequant_swiglu_fwht256_quant_s8_kernel(
    const int32_t* __restrict__ ff1_i32,
    const float* __restrict__ x_scale_in,
    const float* __restrict__ w_scale_in,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_scale_out,
    int M, int M_pad, int D) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int n_g = D >> 8;
    if (row >= M_pad) return;
    int8_t* dst = x_i8 + static_cast<int64_t>(row) * D;
    if (row >= M) {
        for (int g = 0; g < n_g; ++g) dst[g * 256 + tid] = 0;
        return;
    }
    __shared__ float smem256[256];
    __shared__ float smem8[8];
    const int32_t* rptr = ff1_i32 + static_cast<int64_t>(row) * (2 * D);
    float xs = x_scale_in[row];

    float reg[MAX_G];
    float lmax = 0.0f;
    for (int g = 0; g < n_g; ++g) {
        int col = g * 256 + tid;
        // MiniMax-H3 SwiGLU: first half = hidden (xa), second half = gate (xb) -> xa * silu(xb)
        float xa = static_cast<float>(rptr[col]) * xs * w_scale_in[col];
        float xb = static_cast<float>(rptr[D + col]) * xs * w_scale_in[D + col];
        float v = xa * (xb / (1.0f + expf(-xb)));
        v = __bfloat162float(__float2bfloat16(v));
        v = fwht256_block(v, smem256, tid);
        reg[g] = v;
        lmax = fmaxf(lmax, fabsf(v));
    }
    float row_amax = block256_reduce_max(lmax, smem8);
    float scale = fmaxf(row_amax / 127.0f, 1e-8f);
    if (tid == 0) x_scale_out[row] = scale;
    float inv_s = 1.0f / scale;
    for (int g = 0; g < n_g; ++g) {
        dst[g * 256 + tid] = quant_s8_val(reg[g], inv_s);
    }
}

template <int MAX_G>
__global__ void rms_fwht256_quant_s8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_scale,
    int M, int M_pad, int K, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int n_g = K >> 8;
    if (row >= M_pad) return;
    int8_t* dst = x_i8 + static_cast<int64_t>(row) * K;
    if (row >= M) {
        for (int g = 0; g < n_g; ++g) dst[g * 256 + tid] = 0;
        return;
    }
    __shared__ float smem256[256];
    __shared__ float smem8[8];
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * K;

    float reg[MAX_G];
    float sq = 0.0f;
    for (int g = 0; g < n_g; ++g) {
        float v = __bfloat162float(xr[g * 256 + tid]);
        reg[g] = v;
        sq += v * v;
    }
    float rstd = rsqrtf(block256_reduce_sum(sq, smem8) / static_cast<float>(K) + eps);
    float lmax = 0.0f;
    for (int g = 0; g < n_g; ++g) {
        int col = g * 256 + tid;
        float v = (reg[g] * rstd) * __bfloat162float(norm_w[col]);
        v = __bfloat162float(__float2bfloat16(v));
        v = fwht256_block(v, smem256, tid);
        reg[g] = v;
        lmax = fmaxf(lmax, fabsf(v));
    }
    float row_amax = block256_reduce_max(lmax, smem8);
    float scale = fmaxf(row_amax / 127.0f, 1e-8f);
    if (tid == 0) x_scale[row] = scale;
    float inv_s = 1.0f / scale;
    for (int g = 0; g < n_g; ++g) {
        dst[g * 256 + tid] = quant_s8_val(reg[g], inv_s);
    }
}

// ---------------- INT32 Dequant QKV + Per-Head QK-RMSNorm + 3D-MRoPE ----------------

// 1 block (128 threads) per (token m, head h) -> 1 thread per head_dim!
__global__ void dequant_i32_qkv_norm_rope_kernel(
    const int32_t* __restrict__ qkv_i32,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ norm_q_w,
    const __nv_bfloat16* __restrict__ norm_k_w,
    const float* __restrict__ rope_cos,  // [M, 96] or nullptr
    const float* __restrict__ rope_sin,  // [M, 96] or nullptr
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int M, int H_heads, float eps) {
    int m = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;  // 0..127
    if (m >= M || h >= H_heads) return;

    int inner = H_heads * 128;
    const int32_t* row = qkv_i32 + static_cast<int64_t>(m) * (3 * inner);
    float xs = x_scale[m];
    int col_q = h * 128 + d;
    int col_k = inner + col_q;
    int col_v = 2 * inner + col_q;

    float qv = static_cast<float>(row[col_q]) * xs * w_scale[col_q];
    float kv = static_cast<float>(row[col_k]) * xs * w_scale[col_k];
    float vv = static_cast<float>(row[col_v]) * xs * w_scale[col_v];

    __shared__ float smem4[4];
    __shared__ float sq[128];
    __shared__ float sk[128];

    float q_rstd = rsqrtf(block128_reduce_sum(qv * qv, smem4) * (1.0f / 128.0f) + eps);
    float k_rstd = rsqrtf(block128_reduce_sum(kv * kv, smem4) * (1.0f / 128.0f) + eps);

    float qn = __bfloat162float(__float2bfloat16(qv * q_rstd * __bfloat162float(norm_q_w[d])));
    float kn = __bfloat162float(__float2bfloat16(kv * k_rstd * __bfloat162float(norm_k_w[d])));

    int64_t out_off = (static_cast<int64_t>(m) * H_heads + h) * 128 + d;
    v_out[out_off] = __float2bfloat16(vv);

    if (!rope_cos) {
        q_out[out_off] = __float2bfloat16(qn);
        k_out[out_off] = __float2bfloat16(kn);
        return;
    }

    sq[d] = qn;
    sk[d] = kn;
    __syncthreads();

    if (d < 48) {
        float c = rope_cos[static_cast<int64_t>(m) * 96 + d];
        float s = rope_sin[static_cast<int64_t>(m) * 96 + d];
        q_out[out_off] = __float2bfloat16(sq[d] * c - sq[d + 48] * s);
        k_out[out_off] = __float2bfloat16(sk[d] * c - sk[d + 48] * s);
    } else if (d < 96) {
        float c = rope_cos[static_cast<int64_t>(m) * 96 + d];
        float s = rope_sin[static_cast<int64_t>(m) * 96 + d];
        q_out[out_off] = __float2bfloat16(sq[d] * c + sq[d - 48] * s);
        k_out[out_off] = __float2bfloat16(sk[d] * c + sk[d - 48] * s);
    } else {
        q_out[out_off] = __float2bfloat16(sq[d]);
        k_out[out_off] = __float2bfloat16(sk[d]);
    }
}

__global__ void dequant_i32_gated_add_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const int32_t* __restrict__ y_i32,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ gate6,
    const int32_t* __restrict__ tags,
    int M, int N) {
    int64_t total = static_cast<int64_t>(M) * N;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int n = static_cast<int>(idx % N);
    int m = static_cast<int>(idx / N);
    int tag = tags[m];
    float sub = static_cast<float>(y_i32[idx]) * x_scale[m] * w_scale[n];
    float g = __bfloat162float(gate6[static_cast<int64_t>(tag) * N + n]);
    hidden[idx] = __float2bfloat16(__bfloat162float(hidden[idx]) + g * sub);
}

__global__ void dequant_i32_res_add_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const int32_t* __restrict__ y_i32,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    int M, int N) {
    int64_t total = static_cast<int64_t>(M) * N;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int n = static_cast<int>(idx % N);
    int m = static_cast<int>(idx / N);
    float sub = static_cast<float>(y_i32[idx]) * x_scale[m] * w_scale[n];
    hidden[idx] = __float2bfloat16(__bfloat162float(hidden[idx]) + sub);
}

// ---------------- FP8 KV Cache Pack & Expand + Sink RoPE ----------------

// 1 block (128 threads) per (token t, head h, side 0=K/1=V)
__global__ void h3_fp8_kv_pack_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_fp8_e4m3* __restrict__ cache_fp8,
    __half* __restrict__ scales_f16,
    int M, int dst_off, int cap, int H_heads) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int side = blockIdx.z;
    int d = threadIdx.x;  // 0..127
    if (t >= M || h >= H_heads) return;

    const __nv_bfloat16* src = (side == 0) ? k : v;
    float val = __bfloat162float(src[(static_cast<int64_t>(t) * H_heads + h) * 128 + d]);

    __shared__ float smem4[4];
    int lane = d & 31;
    int wid = d >> 5;
    float wm = warp_reduce_max(fabsf(val));
    if (lane == 0) smem4[wid] = wm;
    __syncthreads();
    float amax = (d < 4) ? smem4[d] : 0.0f;
    if (wid == 0) {
        amax = warp_reduce_max(amax);
        if (lane == 0) smem4[0] = amax;
    }
    __syncthreads();
    float raw_s = fmaxf(smem4[0] / 448.0f, 1e-7f);
    // Round once to FP16 scale matching live_fp8_kv.py!
    __half hs = __float2half(raw_s);
    float s = __half2float(hs);
    float q = fminf(fmaxf(val / s, -448.0f), 448.0f);

    int64_t dst_row = (static_cast<int64_t>(side) * cap + (dst_off + t)) * H_heads + h;
    cache_fp8[dst_row * 128 + d] = __nv_fp8_e4m3(q);
    if (d == 0) scales_f16[dst_row] = hs;
}

// 1 block (128 threads) per (token t in 0..kv_len+cur_len, head h, side 0=K/1=V)
__global__ void h3_fp8_kv_expand_and_append_kernel(
    const __nv_fp8_e4m3* __restrict__ cache_fp8,
    const __half* __restrict__ scales_f16,
    const __nv_bfloat16* __restrict__ cur_k,
    const __nv_bfloat16* __restrict__ cur_v,
    const float* __restrict__ sink_cos96,
    const float* __restrict__ sink_sin96,
    __nv_bfloat16* __restrict__ scratch_bf16,
    int kv_len, int cur_len, int cap, int H_heads,
    int sink_start, int sink_end) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int side = blockIdx.z;
    int d = threadIdx.x;  // 0..127
    if (t >= kv_len + cur_len || h >= H_heads) return;

    int64_t dst_row = (static_cast<int64_t>(side) * cap + t) * H_heads + h;
    if (t >= kv_len) {
        int ct = t - kv_len;
        const __nv_bfloat16* src = (side == 0) ? cur_k : cur_v;
        scratch_bf16[dst_row * 128 + d] = src[(static_cast<int64_t>(ct) * H_heads + h) * 128 + d];
        return;
    }

    float sc = __half2float(scales_f16[dst_row]);
    float val = static_cast<float>(cache_fp8[dst_row * 128 + d]) * sc;

    if (side == 0 && sink_cos96 != nullptr && t >= sink_start && t < sink_end) {
        __shared__ float sk[128];
        sk[d] = val;
        __syncthreads();
        if (d < 48) {
            val = sk[d] * sink_cos96[d] - sk[d + 48] * sink_sin96[d];
        } else if (d < 96) {
            val = sk[d] * sink_cos96[d] + sk[d - 48] * sink_sin96[d];
        }
    }
    scratch_bf16[dst_row * 128 + d] = __float2bfloat16(val);
}

// ---------------- Patchify / Unpatchify / Scatter / Final Head ----------------

__global__ void h3_patchify_video_kernel(
    const float* __restrict__ lat,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int W) {
    int h2 = H >> 1;
    int w2 = W >> 1;
    int64_t total = static_cast<int64_t>(T) * h2 * w2 * 96;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int col = static_cast<int>(idx % 96);
    int64_t row = idx / 96;
    int wx = static_cast<int>(row % w2);
    int64_t tmp = row / w2;
    int hy = static_cast<int>(tmp % h2);
    int t = static_cast<int>(tmp / h2);

    int c = col >> 2;
    int sub = col & 3;
    int py = sub >> 1;
    int px = sub & 1;
    int y = (hy << 1) + py;
    int x = (wx << 1) + px;

    out[idx] = __float2bfloat16(lat[((static_cast<int64_t>(c) * T + t) * H + y) * W + x]);
}

__global__ void h3_gather_final_norm_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const int32_t* __restrict__ video_pos,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ out_bf16,
    int N_vid, int C, float eps) {
    int i = blockIdx.x;
    int tid = threadIdx.x;
    if (i >= N_vid) return;
    int src_row = video_pos[i];
    const __nv_bfloat16* xr = hidden + static_cast<int64_t>(src_row) * C;
    __nv_bfloat16* orow = out_bf16 + static_cast<int64_t>(i) * C;

    __shared__ float smem8[8];
    float sq = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) {
        float v = __bfloat162float(xr[c]);
        sq += v * v;
    }
    float rstd = rsqrtf(block256_reduce_sum(sq, smem8) / static_cast<float>(C) + eps);
    for (int c = tid; c < C; c += blockDim.x) {
        float v = (__bfloat162float(xr[c]) * rstd) * __bfloat162float(norm_w[c]);
        v = v * (1.0f + __bfloat162float(scale[c])) + __bfloat162float(shift[c]);
        orow[c] = __float2bfloat16(v);
    }
}

__global__ void h3_unpatchify_euler_kernel(
    const __nv_bfloat16* __restrict__ pred,
    float* __restrict__ vid,
    int T, int H, int W, float delta) {
    int h2 = H >> 1;
    int w2 = W >> 1;
    int64_t total = static_cast<int64_t>(24) * T * H * W;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int x = static_cast<int>(idx % W);
    int64_t tmp = idx / W;
    int y = static_cast<int>(tmp % H);
    tmp /= H;
    int t = static_cast<int>(tmp % T);
    int c = static_cast<int>(tmp / T);

    int hy = y >> 1, py = y & 1;
    int wx = x >> 1, px = x & 1;
    int64_t row = (static_cast<int64_t>(t) * h2 + hy) * w2 + wx;
    int col = (c << 2) | (py << 1) | px;
    float p = __bfloat162float(pred[row * 96 + col]);
    vid[idx] -= p * delta;
}

__global__ void h3_scatter_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ dst,
    int N, int C) {
    int64_t total = static_cast<int64_t>(N) * C;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    int i = static_cast<int>(idx / C);
    dst[static_cast<int64_t>(pos[i]) * C + c] = src[idx];
}

__global__ void sub_bf16_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(__bfloat162float(a[i]) - __bfloat162float(b[i]));
}

// ---------------- TAEH3 2D Conv & PixelShuffle Kernels ----------------

__global__ void taeh3_clamp_f32_to_bf16_kernel(
    const float* __restrict__ in_cthw, __nv_bfloat16* __restrict__ out_tchw, int T, int C, int HW) {
    int64_t total = static_cast<int64_t>(T) * C * HW;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int hw = static_cast<int>(idx % HW);
    int64_t tmp = idx / HW;
    int c = static_cast<int>(tmp % C);
    int t = static_cast<int>(tmp / C);
    float v = in_cthw[(static_cast<int64_t>(c) * T + t) * HW + hw];
    out_tchw[idx] = __float2bfloat16(tanhf(v * (1.0f / 3.0f)) * 3.0f);
}

__global__ void conv2d_3x3_im2col_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_tchw,
    __nv_bfloat16* __restrict__ col,
    int T, int C_in, int H, int W) {
    int K = C_in * 9;
    int64_t M = static_cast<int64_t>(T) * H * W;
    int64_t total = M * K;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int k = static_cast<int>(idx % K);
    int64_t m = idx / K;
    int x = static_cast<int>(m % W);
    int64_t tmp = m / W;
    int y = static_cast<int>(tmp % H);
    int t = static_cast<int>(tmp / H);

    int c = k / 9;
    int sub = k % 9;
    int dy = (sub / 3) - 1;
    int dx = (sub % 3) - 1;
    int iy = y + dy;
    int ix = x + dx;
    if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
        col[idx] = __float2bfloat16(0.0f);
    } else {
        col[idx] = in_tchw[((static_cast<int64_t>(t) * C_in + c) * H + iy) * W + ix];
    }
}

__global__ void tchw_from_mc_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_mc,
    const __nv_bfloat16* __restrict__ skip_tchw,
    __nv_bfloat16* __restrict__ out_tchw,
    int T, int C_out, int HW, bool apply_relu) {
    int64_t total = static_cast<int64_t>(T) * C_out * HW;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int hw = static_cast<int>(idx % HW);
    int64_t tmp = idx / HW;
    int c = static_cast<int>(tmp % C_out);
    int t = static_cast<int>(tmp / C_out);

    int64_t m = static_cast<int64_t>(t) * HW + hw;
    float v = __bfloat162float(in_mc[m * C_out + c]);
    if (skip_tchw) v += __bfloat162float(skip_tchw[idx]);
    if (apply_relu && v < 0.0f) v = 0.0f;
    out_tchw[idx] = __float2bfloat16(v);
}

__global__ void taeh3_mem_concat_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ prev_last,
    __nv_bfloat16* __restrict__ out_2c,
    int T, int C, int HW) {
    int64_t total = static_cast<int64_t>(T) * (2 * C) * HW;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int hw = static_cast<int>(idx % HW);
    int64_t tmp = idx / HW;
    int c = static_cast<int>(tmp % (2 * C));
    int t = static_cast<int>(tmp / (2 * C));

    if (c < C) {
        out_2c[idx] = x[(static_cast<int64_t>(t) * C + c) * HW + hw];
    } else {
        int cp = c - C;
        if (t == 0) {
            out_2c[idx] = prev_last ? prev_last[static_cast<int64_t>(cp) * HW + hw] : __float2bfloat16(0.0f);
        } else {
            out_2c[idx] = x[(static_cast<int64_t>(t - 1) * C + cp) * HW + hw];
        }
    }
}

__global__ void upsample2x_nearest_bf16_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int T, int C, int H, int W) {
    int H2 = H << 1;
    int W2 = W << 1;
    int64_t total = static_cast<int64_t>(T) * C * H2 * W2;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int x2 = static_cast<int>(idx % W2);
    int64_t tmp = idx / W2;
    int y2 = static_cast<int>(tmp % H2);
    tmp /= H2;
    int c = static_cast<int>(tmp % C);
    int t = static_cast<int>(tmp / C);

    out[idx] = in[((static_cast<int64_t>(t) * C + c) * H + (y2 >> 1)) * W + (x2 >> 1)];
}

__global__ void taeh3_tgrow_reorder_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_mc,
    __nv_bfloat16* __restrict__ out_tchw,
    int T, int stride, int C, int HW) {
    int64_t total = static_cast<int64_t>(T) * stride * C * HW;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int hw = static_cast<int>(idx % HW);
    int64_t tmp = idx / HW;
    int c = static_cast<int>(tmp % C);
    int t_out = static_cast<int>(tmp / C);
    int t_in = t_out / stride;
    int s = t_out % stride;
    int64_t m = static_cast<int64_t>(t_in) * HW + hw;
    out_tchw[idx] = in_mc[m * (stride * C) + s * C + c];
}

__global__ void taeh3_pixel_shuffle2_u8_kernel(
    const __nv_bfloat16* __restrict__ in_tchw12,
    uint8_t* __restrict__ out_u8_nhwc,
    int T_out, int trim_t, int H, int W) {
    int H2 = H << 1;
    int W2 = W << 1;
    int64_t total = static_cast<int64_t>(T_out) * H2 * W2 * 3;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = static_cast<int>(idx % 3);
    int64_t tmp = idx / 3;
    int x2 = static_cast<int>(tmp % W2);
    tmp /= W2;
    int y2 = static_cast<int>(tmp % H2);
    int f = static_cast<int>(tmp / H2);

    int t_src = f + trim_t;
    int py = y2 & 1;
    int px = x2 & 1;
    int ch = (c << 2) | (py << 1) | px;
    float v = __bfloat162float(in_tchw12[((static_cast<int64_t>(t_src) * 12 + ch) * H + (y2 >> 1)) * W + (x2 >> 1)]);
    v = fminf(fmaxf(v, 0.0f), 1.0f);
    out_u8_nhwc[idx] = static_cast<uint8_t>(rintf(v * 255.0f));
}

__global__ void relu_inplace_bf16_kernel(__nv_bfloat16* x, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(x[i]);
    if (v < 0.0f) x[i] = __float2bfloat16(0.0f);
}

// ---------------- Pure CUDA NanoVSR 2x + FidelityFX CAS Kernels ----------------

__global__ void u8_nhwc_to_bf16_01_kernel(const uint8_t* __restrict__ in_u8, __nv_bfloat16* __restrict__ out_bf16, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out_bf16[i] = __float2bfloat16(static_cast<float>(in_u8[i]) * (1.0f / 255.0f));
}

__global__ void im2col_nhwc_3x3_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_hwc,
    __nv_bfloat16* __restrict__ col,
    int H, int W, int C_in,
    int y_start, int y_rows) {
    int K = C_in * 9;
    int64_t total = static_cast<int64_t>(y_rows) * W * K;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int k = static_cast<int>(idx % K);
    int64_t m = idx / K;
    int x = static_cast<int>(m % W);
    int y = y_start + static_cast<int>(m / W);
    int c = k % C_in;
    int sub = k / C_in;
    int dy = (sub / 3) - 1;
    int dx = (sub % 3) - 1;
    int iy = y + dy;
    int ix = x + dx;
    if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
        col[idx] = __float2bfloat16(0.0f);
    } else {
        col[idx] = in_hwc[(static_cast<int64_t>(iy) * W + ix) * C_in + c];
    }
}

__global__ void leaky_relu_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t n, float slope) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(x[i]);
    if (v < 0.0f) x[i] = __float2bfloat16(v * slope);
}

__global__ void add_bf16_out_kernel(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

__global__ void concat_nhwc_bf16_kernel(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out, int HW, int C) {
    int64_t total = static_cast<int64_t>(HW) * (2 * C);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int col = static_cast<int>(idx % (2 * C));
    int64_t m = idx / (2 * C);
    out[idx] = (col < C) ? a[m * C + col] : b[m * C + (col - C)];
}

__global__ void pixel_shuffle_2x_lrelu_nhwc_bf16_kernel(
    const __nv_bfloat16* __restrict__ in_hw_4c,
    __nv_bfloat16* __restrict__ out_2h2w_c,
    int H, int W, int C_out, float slope) {
    int H2 = H << 1;
    int W2 = W << 1;
    int64_t total = static_cast<int64_t>(H2) * W2 * C_out;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C_out);
    int64_t tmp = idx / C_out;
    int x2 = static_cast<int>(tmp % W2);
    int y2 = static_cast<int>(tmp / W2);
    int src_ch = (c << 2) | ((y2 & 1) << 1) | (x2 & 1);
    float v = __bfloat162float(in_hw_4c[(static_cast<int64_t>(y2 >> 1) * W + (x2 >> 1)) * (C_out * 4) + src_ch]);
    if (v < 0.0f) v *= slope;
    out_2h2w_c[idx] = __float2bfloat16(v);
}

__global__ void nanovsr_bilinear_res_u8_nhwc_kernel(
    const __nv_bfloat16* __restrict__ res_2h2w_3,
    const uint8_t* __restrict__ in_hw_3_u8,
    uint8_t* __restrict__ out_2h2w_3_u8,
    int H, int W) {
    int H2 = H << 1;
    int W2 = W << 1;
    int64_t total = static_cast<int64_t>(H2) * W2 * 3;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = static_cast<int>(idx % 3);
    int64_t pix = idx / 3;
    int x2 = static_cast<int>(pix % W2);
    int y2 = static_cast<int>(pix / W2);

    float sy = (static_cast<float>(y2) + 0.5f) * 0.5f - 0.5f;
    float sx = (static_cast<float>(x2) + 0.5f) * 0.5f - 0.5f;
    int y0 = max(0, min(H - 1, static_cast<int>(floorf(sy))));
    int x0 = max(0, min(W - 1, static_cast<int>(floorf(sx))));
    int y1 = min(H - 1, y0 + 1);
    int x1 = min(W - 1, x0 + 1);
    float wy = fminf(fmaxf(sy - static_cast<float>(y0), 0.0f), 1.0f);
    float wx = fminf(fmaxf(sx - static_cast<float>(x0), 0.0f), 1.0f);

    float p00 = static_cast<float>(in_hw_3_u8[(static_cast<int64_t>(y0) * W + x0) * 3 + c]);
    float p01 = static_cast<float>(in_hw_3_u8[(static_cast<int64_t>(y0) * W + x1) * 3 + c]);
    float p10 = static_cast<float>(in_hw_3_u8[(static_cast<int64_t>(y1) * W + x0) * 3 + c]);
    float p11 = static_cast<float>(in_hw_3_u8[(static_cast<int64_t>(y1) * W + x1) * 3 + c]);
    float base = ((p00 * (1.0f - wx) + p01 * wx) * (1.0f - wy) +
                  (p10 * (1.0f - wx) + p11 * wx) * wy) * (1.0f / 255.0f);
    float v = base + __bfloat162float(res_2h2w_3[idx]);
    v = fminf(fmaxf(v, 0.0f), 1.0f);
    out_2h2w_3_u8[idx] = static_cast<uint8_t>(rintf(v * 255.0f));
}

// Direct fused 3x3 conv (C_in=128 -> C_out=3) + exact bilinear 2x input residual -> u8 RGB24.
// Weight layout matches upload_conv3x3_nhwc_bf16: [3, 9, 128].
// Avoids 2.07 GB/frame im2col traffic and tiny N=3 GEMM inefficiency!
__global__ void nanovsr_conv3x3_128to3_bilinear_res_u8_kernel(
    const __nv_bfloat16* __restrict__ in_2h2w_128,
    const __nv_bfloat16* __restrict__ weight_3_9_128,
    const __nv_bfloat16* __restrict__ bias_3,
    const uint8_t* __restrict__ in_hw_3_u8,
    uint8_t* __restrict__ out_2h2w_3_u8,
    int H, int W) {
    int H2 = H << 1;
    int W2 = W << 1;
    int64_t total = static_cast<int64_t>(H2) * W2;
    int64_t pix = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pix >= total) return;

    int x2 = static_cast<int>(pix % W2);
    int y2 = static_cast<int>(pix / W2);

    float acc0 = __bfloat162float(bias_3[0]);
    float acc1 = __bfloat162float(bias_3[1]);
    float acc2 = __bfloat162float(bias_3[2]);

    const __nv_bfloat16* w0_base = weight_3_9_128;
    const __nv_bfloat16* w1_base = weight_3_9_128 + 1152;
    const __nv_bfloat16* w2_base = weight_3_9_128 + 2304;

    for (int ky = 0; ky < 3; ++ky) {
        int iy = y2 + ky - 1;
        if (iy < 0 || iy >= H2) continue;
        for (int kx = 0; kx < 3; ++kx) {
            int ix = x2 + kx - 1;
            if (ix < 0 || ix >= W2) continue;
            int w_off = (ky * 3 + kx) * 128;
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(
                in_2h2w_128 + (static_cast<int64_t>(iy) * W2 + ix) * 128);
            const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(w0_base + w_off);
            const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(w1_base + w_off);
            const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(w2_base + w_off);
            #pragma unroll 8
            for (int k = 0; k < 64; ++k) {
                float2 xv = __bfloat1622float2(xp[k]);
                float2 v0 = __bfloat1622float2(wp0[k]);
                float2 v1 = __bfloat1622float2(wp1[k]);
                float2 v2 = __bfloat1622float2(wp2[k]);
                acc0 += xv.x * v0.x + xv.y * v0.y;
                acc1 += xv.x * v1.x + xv.y * v1.y;
                acc2 += xv.x * v2.x + xv.y * v2.y;
            }
        }
    }

    float sy = (static_cast<float>(y2) + 0.5f) * 0.5f - 0.5f;
    float sx = (static_cast<float>(x2) + 0.5f) * 0.5f - 0.5f;
    int y0 = max(0, min(H - 1, static_cast<int>(floorf(sy))));
    int x0 = max(0, min(W - 1, static_cast<int>(floorf(sx))));
    int y1 = min(H - 1, y0 + 1);
    int x1 = min(W - 1, x0 + 1);
    float wy = fminf(fmaxf(sy - static_cast<float>(y0), 0.0f), 1.0f);
    float wx = fminf(fmaxf(sx - static_cast<float>(x0), 0.0f), 1.0f);

    float acc[3] = {acc0, acc1, acc2};
    uint8_t* dst = out_2h2w_3_u8 + pix * 3;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float p00 = static_cast<float>(in_hw_3_u8[(static_cast<int64_t>(y0) * W + x0) * 3 + c]);
        float p01 = static_cast<float>(in_hw_3_u8[(static_cast<int64_t>(y0) * W + x1) * 3 + c]);
        float p10 = static_cast<float>(in_hw_3_u8[(static_cast<int64_t>(y1) * W + x0) * 3 + c]);
        float p11 = static_cast<float>(in_hw_3_u8[(static_cast<int64_t>(y1) * W + x1) * 3 + c]);
        float base = ((p00 * (1.0f - wx) + p01 * wx) * (1.0f - wy) +
                      (p10 * (1.0f - wx) + p11 * wx) * wy) * (1.0f / 255.0f);
        float v = fminf(fmaxf(base + acc[c], 0.0f), 1.0f);
        dst[c] = static_cast<uint8_t>(rintf(v * 255.0f));
    }
}

__global__ void cas_u8_nhwc_kernel(
    const uint8_t* __restrict__ in_nhwc,
    uint8_t* __restrict__ out_nhwc,
    int N, int H, int W, float strength) {
    int64_t total = static_cast<int64_t>(N) * H * W;
    int64_t pix = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pix >= total) return;
    int x = static_cast<int>(pix % W);
    int64_t tmp = pix / W;
    int y = static_cast<int>(tmp % H);
    int n = static_cast<int>(tmp / H);

    int ym = max(0, y - 1), yp = min(H - 1, y + 1);
    int xm = max(0, x - 1), xp = min(W - 1, x + 1);
    int64_t base = static_cast<int64_t>(n) * H * W;
    const uint8_t* pc = in_nhwc + (base + static_cast<int64_t>(y) * W + x) * 3;
    const uint8_t* pt = in_nhwc + (base + static_cast<int64_t>(ym) * W + x) * 3;
    const uint8_t* pb = in_nhwc + (base + static_cast<int64_t>(yp) * W + x) * 3;
    const uint8_t* pl = in_nhwc + (base + static_cast<int64_t>(y) * W + xm) * 3;
    const uint8_t* pr = in_nhwc + (base + static_cast<int64_t>(y) * W + xp) * 3;

    float peak = -1.0f / (8.0f - 3.0f * fminf(fmaxf(strength, 0.0f), 1.0f));
    constexpr float inv255 = 1.0f / 255.0f;
    uint8_t* dst = out_nhwc + (base + static_cast<int64_t>(y) * W + x) * 3;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float vc = static_cast<float>(pc[c]) * inv255;
        float vt = static_cast<float>(pt[c]) * inv255;
        float vb = static_cast<float>(pb[c]) * inv255;
        float vl = static_cast<float>(pl[c]) * inv255;
        float vr = static_cast<float>(pr[c]) * inv255;
        float mn = fminf(vc, fminf(fminf(vt, vb), fminf(vl, vr)));
        float mx = fmaxf(vc, fmaxf(fmaxf(vt, vb), fmaxf(vl, vr)));
        float amp = sqrtf(fminf(fmaxf(fminf(mn, 1.0f - mx) / fmaxf(mx, 1e-5f), 0.0f), 1.0f));
        float w = amp * peak;
        float out = (vc + w * (vt + vb + vl + vr)) / (1.0f + 4.0f * w);
        out = fminf(fmaxf(out, 0.0f), 1.0f);
        dst[c] = static_cast<uint8_t>(rintf(out * 255.0f));
    }
}

}  // namespace

// ================= Int8BlasContext =================

struct Int8BlasContext::Plan {
    int M_pad = 0, N = 0, K = 0;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulAlgo_t algo{};
    ~Plan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op) cublasLtMatmulDescDestroy(op);
    }
};

Int8BlasContext::Int8BlasContext() {
    if (cublasLtCreate(&handle_) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtCreate failed for Int8BlasContext");
    }
    ck_cuda(cudaMalloc(&workspace_, workspace_bytes_), "int8 lt workspace");
}

Int8BlasContext::~Int8BlasContext() {
    plans_.clear();
    if (workspace_) cudaFree(workspace_);
    if (handle_) cublasLtDestroy(handle_);
}

void Int8BlasContext::int8_gemm(
    const int8_t* x_i8, const int8_t* w_i8, int32_t* y_i32,
    int M_pad, int N, int K, cudaStream_t stream) {
    Plan* plan = nullptr;
    for (auto& p : plans_) {
        if (p->M_pad == M_pad && p->N == N && p->K == K) {
            plan = p.get();
            break;
        }
    }
    if (!plan) {
        auto np = std::make_unique<Plan>();
        np->M_pad = M_pad;
        np->N = N;
        np->K = K;
        cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        bool ok =
            cublasLtMatmulDescCreate(&np->op, CUBLAS_COMPUTE_32I, CUDA_R_32I) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(np->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(np->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&np->la, CUDA_R_8I, K, N, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&np->lb, CUDA_R_8I, K, M_pad, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&np->lc, CUDA_R_32I, N, M_pad, N) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&np->pref) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(np->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &workspace_bytes_, sizeof(workspace_bytes_)) == CUBLAS_STATUS_SUCCESS;
        cublasLtMatmulHeuristicResult_t algos[16];
        int count = 0;
        if (ok) {
            ok = cublasLtMatmulAlgoGetHeuristic(handle_, np->op, np->la, np->lb, np->lc, np->lc,
                                                np->pref, 16, algos, &count) == CUBLAS_STATUS_SUCCESS && count > 0;
        }
        if (!ok) {
            throw std::runtime_error("cuBLASLt INT8 heuristic failed for " +
                std::to_string(M_pad) + "x" + std::to_string(N) + "x" + std::to_string(K));
        }
        np->algo = algos[0].algo;
        if (count > 1) {
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            const int32_t one = 1, zero = 0;
            float best_ms = 1e9f;
            for (int a = 0; a < count; ++a) {
                if (cublasLtMatmul(handle_, np->op, &one, w_i8, np->la, x_i8, np->lb,
                                   &zero, y_i32, np->lc, y_i32, np->lc,
                                   &algos[a].algo, workspace_, workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                cudaEventRecord(e0, stream);
                for (int it = 0; it < 3; ++it) {
                    cublasLtMatmul(handle_, np->op, &one, w_i8, np->la, x_i8, np->lb,
                                   &zero, y_i32, np->lc, y_i32, np->lc,
                                   &algos[a].algo, workspace_, workspace_bytes_, stream);
                }
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 1e9f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) {
                    best_ms = ms;
                    np->algo = algos[a].algo;
                }
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        plan = np.get();
        plans_.push_back(std::move(np));
    }

    const int32_t one = 1, zero = 0;
    cublasStatus_t st = cublasLtMatmul(
        handle_, plan->op, &one, w_i8, plan->la, x_i8, plan->lb,
        &zero, y_i32, plan->lc, y_i32, plan->lc,
        &plan->algo, workspace_, workspace_bytes_, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLASLt INT8 matmul failed: status=" + std::to_string(st));
    }
}

// ================= Public Launchers =================

void joi_upload_w4a8_codebook(const float* h_codebook16) {
    ck_cuda(cudaMemcpyToSymbol(c_joi_codebook, h_codebook16, 16 * sizeof(float)), "upload codebook");
}

void launch_w4a8_unpack_to_s8(
    const uint8_t* qdata, const __nv_fp8_e4m3* gscale, const float* inv_rm,
    int8_t* w_i8, int N, int K, cudaStream_t stream) {
    int64_t total_groups = static_cast<int64_t>(N) * (K >> 4);
    w4a8_unpack_to_s8_kernel<<<static_cast<int>((total_groups + 255) / 256), 256, 0, stream>>>(
        qdata, gscale, inv_rm, w_i8, N, K);
}

void launch_fwht256_quant_s8(
    const __nv_bfloat16* x, int8_t* x_i8, float* x_scale,
    int M, int M_pad, int K, cudaStream_t stream) {
    if (K <= 7168) {
        fwht256_quant_s8_kernel<28><<<M_pad, 256, 0, stream>>>(x, x_i8, x_scale, M, M_pad, K);
    } else {
        fwht256_quant_s8_kernel<56><<<M_pad, 256, 0, stream>>>(x, x_i8, x_scale, M, M_pad, K);
    }
}

void launch_rms_adaln_fwht256_quant_s8(
    const __nv_bfloat16* hidden, const __nv_bfloat16* norm_w,
    const __nv_bfloat16* scale6, const __nv_bfloat16* shift6, const int32_t* tags,
    int8_t* x_i8, float* x_scale, int M, int M_pad, int K, float eps, cudaStream_t stream) {
    rms_adaln_fwht256_quant_s8_kernel<21><<<M_pad, 256, 0, stream>>>(
        hidden, norm_w, scale6, shift6, tags, x_i8, x_scale, M, M_pad, K, eps);
}

void launch_dequant_gated_res_rms_adaln_fwht256_quant_s8(
    __nv_bfloat16* hidden, const int32_t* y_i32, const float* y_x_scale, const float* y_w_scale,
    const __nv_bfloat16* gate6, const __nv_bfloat16* norm2_w,
    const __nv_bfloat16* scale2_6, const __nv_bfloat16* shift2_6, const int32_t* tags,
    int8_t* x_i8, float* x_scale, int M, int M_pad, int K, float eps, cudaStream_t stream) {
    dequant_gated_res_rms_adaln_fwht256_quant_s8_kernel<21><<<M_pad, 256, 0, stream>>>(
        hidden, y_i32, y_x_scale, y_w_scale, gate6, norm2_w, scale2_6, shift2_6, tags,
        x_i8, x_scale, M, M_pad, K, eps);
}

void launch_dequant_swiglu_fwht256_quant_s8(
    const int32_t* ff1_i32, const float* x_scale_in, const float* w_scale_in,
    int8_t* x_i8, float* x_scale_out, int M, int M_pad, int D, cudaStream_t stream) {
    dequant_swiglu_fwht256_quant_s8_kernel<56><<<M_pad, 256, 0, stream>>>(
        ff1_i32, x_scale_in, w_scale_in, x_i8, x_scale_out, M, M_pad, D);
}

void launch_rms_fwht256_quant_s8(
    const __nv_bfloat16* x, const __nv_bfloat16* norm_w,
    int8_t* x_i8, float* x_scale, int M, int M_pad, int K, float eps, cudaStream_t stream) {
    rms_fwht256_quant_s8_kernel<21><<<M_pad, 256, 0, stream>>>(
        x, norm_w, x_i8, x_scale, M, M_pad, K, eps);
}

void launch_dequant_i32_qkv_norm_rope(
    const int32_t* qkv_i32, const float* x_scale, const float* w_scale,
    const __nv_bfloat16* norm_q_w, const __nv_bfloat16* norm_k_w,
    const float* rope_cos, const float* rope_sin,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    int M, int H_heads, float eps, cudaStream_t stream) {
    dim3 grid(M, H_heads);
    dequant_i32_qkv_norm_rope_kernel<<<grid, 128, 0, stream>>>(
        qkv_i32, x_scale, w_scale, norm_q_w, norm_k_w, rope_cos, rope_sin,
        q_out, k_out, v_out, M, H_heads, eps);
}

void launch_dequant_i32_gated_add(
    __nv_bfloat16* hidden, const int32_t* y_i32, const float* x_scale, const float* w_scale,
    const __nv_bfloat16* gate6, const int32_t* tags, int M, int N, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(M) * N;
    dequant_i32_gated_add_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        hidden, y_i32, x_scale, w_scale, gate6, tags, M, N);
}

void launch_dequant_i32_res_add(
    __nv_bfloat16* hidden, const int32_t* y_i32, const float* x_scale, const float* w_scale,
    int M, int N, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(M) * N;
    dequant_i32_res_add_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        hidden, y_i32, x_scale, w_scale, M, N);
}

void launch_h3_fp8_kv_pack(
    const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_fp8_e4m3* cache_fp8, __half* scales_f16,
    int M, int dst_off, int cap, int H_heads, cudaStream_t stream) {
    dim3 grid(M, H_heads, 2);
    h3_fp8_kv_pack_kernel<<<grid, 128, 0, stream>>>(k, v, cache_fp8, scales_f16, M, dst_off, cap, H_heads);
}

void launch_h3_fp8_kv_expand_and_append(
    const __nv_fp8_e4m3* cache_fp8, const __half* scales_f16,
    const __nv_bfloat16* cur_k, const __nv_bfloat16* cur_v,
    const float* sink_cos96, const float* sink_sin96,
    __nv_bfloat16* scratch_bf16,
    int kv_len, int cur_len, int cap, int H_heads,
    int sink_start, int sink_end, cudaStream_t stream) {
    dim3 grid(kv_len + cur_len, H_heads, 2);
    h3_fp8_kv_expand_and_append_kernel<<<grid, 128, 0, stream>>>(
        cache_fp8, scales_f16, cur_k, cur_v, sink_cos96, sink_sin96,
        scratch_bf16, kv_len, cur_len, cap, H_heads, sink_start, sink_end);
}

void launch_h3_patchify_video_f32_to_bf16(
    const float* latent_cthw, __nv_bfloat16* patches_bf16, int T, int H, int W, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(T) * (H >> 1) * (W >> 1) * 96;
    h3_patchify_video_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        latent_cthw, patches_bf16, T, H, W);
}

void launch_h3_gather_final_norm_bf16(
    const __nv_bfloat16* hidden, const int32_t* video_pos,
    const __nv_bfloat16* norm_w, const __nv_bfloat16* scale, const __nv_bfloat16* shift,
    __nv_bfloat16* out_bf16, int N_vid, int C, float eps, cudaStream_t stream) {
    h3_gather_final_norm_kernel<<<N_vid, 256, 0, stream>>>(
        hidden, video_pos, norm_w, scale, shift, out_bf16, N_vid, C, eps);
}

void launch_h3_unpatchify_euler_step(
    const __nv_bfloat16* pred_patches, float* video_cthw_f32,
    int T, int H, int W, float delta, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(24) * T * H * W;
    h3_unpatchify_euler_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        pred_patches, video_cthw_f32, T, H, W, delta);
}

void launch_h3_scatter_rows_bf16(
    const __nv_bfloat16* src, const int32_t* pos, __nv_bfloat16* dst, int N, int C, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(N) * C;
    h3_scatter_rows_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(src, pos, dst, N, C);
}

void launch_sub_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t numel, cudaStream_t stream) {
    sub_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(a, b, out, numel);
}

void launch_taeh3_clamp_f32_to_bf16(const float* in_cthw, __nv_bfloat16* out_tchw, int T, int C, int HW, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(T) * C * HW;
    taeh3_clamp_f32_to_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in_cthw, out_tchw, T, C, HW);
}

void launch_conv2d_3x3_im2col_bf16(
    const __nv_bfloat16* in_tchw, __nv_bfloat16* col, int T, int C_in, int H, int W, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(T) * H * W * C_in * 9;
    conv2d_3x3_im2col_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in_tchw, col, T, C_in, H, W);
}

void launch_tchw_from_mc_bf16(
    const __nv_bfloat16* in_mc, const __nv_bfloat16* skip_tchw, __nv_bfloat16* out_tchw,
    int T, int C_out, int HW, bool apply_relu, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(T) * C_out * HW;
    tchw_from_mc_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in_mc, skip_tchw, out_tchw, T, C_out, HW, apply_relu);
}

void launch_taeh3_mem_concat_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* prev_last, __nv_bfloat16* out_2c,
    int T, int C, int HW, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(T) * (2 * C) * HW;
    taeh3_mem_concat_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(x, prev_last, out_2c, T, C, HW);
}

void launch_upsample2x_nearest_bf16(
    const __nv_bfloat16* in, __nv_bfloat16* out, int T, int C, int H, int W, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(T) * C * (H << 1) * (W << 1);
    upsample2x_nearest_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(in, out, T, C, H, W);
}

void launch_taeh3_tgrow_reorder_bf16(
    const __nv_bfloat16* in_mc, __nv_bfloat16* out_tchw, int T, int stride, int C, int HW, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(T) * stride * C * HW;
    taeh3_tgrow_reorder_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in_mc, out_tchw, T, stride, C, HW);
}

void launch_taeh3_pixel_shuffle2_u8(
    const __nv_bfloat16* in_tchw12, uint8_t* out_u8_nhwc,
    int T, int trim_t, int H, int W, cudaStream_t stream) {
    int T_out = T - trim_t;
    int64_t total = static_cast<int64_t>(T_out) * (H << 1) * (W << 1) * 3;
    taeh3_pixel_shuffle2_u8_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in_tchw12, out_u8_nhwc, T_out, trim_t, H, W);
}

void launch_relu_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream) {
    relu_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(x, numel);
}

void launch_u8_nhwc_to_bf16_01(const uint8_t* in_u8, __nv_bfloat16* out_bf16, int64_t numel, cudaStream_t stream) {
    u8_nhwc_to_bf16_01_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(in_u8, out_bf16, numel);
}

void launch_im2col_nhwc_3x3_bf16(
    const __nv_bfloat16* in_hwc, __nv_bfloat16* col_hw_9c,
    int H, int W, int C_in, int y_start, int y_rows, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(y_rows) * W * C_in * 9;
    im2col_nhwc_3x3_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in_hwc, col_hw_9c, H, W, C_in, y_start, y_rows);
}

void launch_leaky_relu_inplace_bf16(__nv_bfloat16* x, int64_t numel, float slope, cudaStream_t stream) {
    leaky_relu_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(x, numel, slope);
}

void launch_add_bf16_out(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t numel, cudaStream_t stream) {
    add_bf16_out_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(a, b, out, numel);
}

void launch_concat_nhwc_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out_2c, int HW, int C, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(HW) * (2 * C);
    concat_nhwc_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(a, b, out_2c, HW, C);
}

void launch_pixel_shuffle_2x_lrelu_nhwc_bf16(
    const __nv_bfloat16* in_hw_4c, __nv_bfloat16* out_2h2w_c,
    int H, int W, int C_out, float slope, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(H << 1) * (W << 1) * C_out;
    pixel_shuffle_2x_lrelu_nhwc_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in_hw_4c, out_2h2w_c, H, W, C_out, slope);
}

void launch_nanovsr_bilinear_res_u8_nhwc(
    const __nv_bfloat16* res_2h2w_3, const uint8_t* in_hw_3_u8, uint8_t* out_2h2w_3_u8,
    int H, int W, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(H << 1) * (W << 1) * 3;
    nanovsr_bilinear_res_u8_nhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        res_2h2w_3, in_hw_3_u8, out_2h2w_3_u8, H, W);
}

void launch_nanovsr_conv3x3_128to3_bilinear_res_u8(
    const __nv_bfloat16* in_2h2w_128, const __nv_bfloat16* weight_3_9_128, const __nv_bfloat16* bias_3,
    const uint8_t* in_hw_3_u8, uint8_t* out_2h2w_3_u8, int H, int W, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(H << 1) * (W << 1);
    nanovsr_conv3x3_128to3_bilinear_res_u8_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in_2h2w_128, weight_3_9_128, bias_3, in_hw_3_u8, out_2h2w_3_u8, H, W);
}

void launch_cas_u8_nhwc(
    const uint8_t* in_nhwc, uint8_t* out_nhwc, int N, int H, int W, float strength, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(N) * H * W;
    cas_u8_nhwc_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        in_nhwc, out_nhwc, N, H, W, strength);
}

}  // namespace joi
