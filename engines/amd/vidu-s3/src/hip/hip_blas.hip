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

inline int blocks_for(int64_t n) { return static_cast<int>((n + kThreads - 1) / kThreads); }

inline void check_launch(const char* name) {
    hip_check(hipGetLastError(), name);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__global__ void add_bias_bf16_kernel(BF16* __restrict__ y, const BF16* __restrict__ b, int64_t total, int N) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + __bfloat162float(b[idx % N]));
    }
}

__global__ void add_bias_fp16_kernel(FP16* __restrict__ y, const FP16* __restrict__ b, int64_t total, int N) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        y[idx] = __float2half(__half2float(y[idx]) + __half2float(b[idx % N]));
    }
}

__global__ void add_bias_fp32_kernel(float* __restrict__ y, const float* __restrict__ b, int64_t total, int N) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        y[idx] += b[idx % N];
    }
}

// Softmax over rows of [total_rows, K] FP32 -> BF16 with optional key_mask [B, K]
__global__ void sdpa_softmax_kernel(const float* __restrict__ scores, BF16* __restrict__ probs,
                                    const uint8_t* __restrict__ key_mask,
                                    int rows_per_batch, int total_rows, int K, float scale) {
    const int row = blockIdx.x;
    if (row >= total_rows) return;
    const int batch = row / rows_per_batch;
    const int lane = threadIdx.x;
    const float* src = scores + int64_t(row) * K;
    BF16* dst = probs + int64_t(row) * K;
    const uint8_t* mask = key_mask ? (key_mask + int64_t(batch) * K) : nullptr;

    __shared__ float shared[kThreads / 32];

    float local_max = -INFINITY;
    for (int k = lane; k < K; k += kThreads) {
        if (!mask || mask[k]) {
            local_max = fmaxf(local_max, src[k] * scale);
        }
    }
    local_max = warp_max(local_max);
    if ((lane & 31) == 0) shared[lane >> 5] = local_max;
    __syncthreads();
    if (lane < 32) {
        float v = (lane < kThreads / 32) ? shared[lane] : -INFINITY;
        v = warp_max(v);
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    const float row_max = shared[0];

    float local_sum = 0.f;
    for (int k = lane; k < K; k += kThreads) {
        if (!mask || mask[k]) {
            local_sum += expf(src[k] * scale - row_max);
        }
    }
    local_sum = warp_sum(local_sum);
    if ((lane & 31) == 0) shared[lane >> 5] = local_sum;
    __syncthreads();
    if (lane < 32) {
        float v = (lane < kThreads / 32) ? shared[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    const float inv_sum = (shared[0] > 0.f) ? (1.f / shared[0]) : 0.f;

    for (int k = lane; k < K; k += kThreads) {
        float p = (!mask || mask[k]) ? (expf(src[k] * scale - row_max) * inv_sum) : 0.f;
        dst[k] = __float2bfloat16(p);
    }
}

__global__ void transpose_0123_to_0213_kernel(const BF16* __restrict__ in, BF16* __restrict__ out,
                                              int64_t total, int D1, int D2, int D3) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d3 = static_cast<int>(idx % D3);
    int64_t t = idx / D3;
    int d1 = static_cast<int>(t % D1);
    t /= D1;
    int d2 = static_cast<int>(t % D2);
    int64_t b = t / D2;
    out[idx] = in[(((b * D1 + d1) * D2 + d2) * D3) + d3];
}

__global__ void transpose_ncl_to_nlc_kernel(const BF16* __restrict__ in, BF16* __restrict__ out,
                                            int64_t total, int C, int L) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = static_cast<int>(idx % C);
    int64_t t = idx / C;
    int l = static_cast<int>(t % L);
    int64_t n = t / L;
    out[idx] = in[(n * C + c) * L + l];
}

__global__ void transpose_nlc_to_ncl_kernel(const BF16* __restrict__ in, BF16* __restrict__ out,
                                            int64_t total, int C, int L) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int l = static_cast<int>(idx % L);
    int64_t t = idx / L;
    int c = static_cast<int>(t % C);
    int64_t n = t / C;
    out[idx] = in[(n * L + l) * C + c];
}

__global__ void add_fp32_kernel(const float* a, const float* b, float* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

__global__ void add_bf16_kernel(const BF16* a, const BF16* b, BF16* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

__global__ void add_fp16_kernel(const FP16* a, const FP16* b, FP16* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
}

__global__ void cast_f32_bf16_kernel(const float* a, BF16* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(a[i]);
}

__global__ void cast_bf16_f32_kernel(const BF16* a, float* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(a[i]);
}

__global__ void cast_f32_fp16_kernel(const float* a, FP16* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(a[i]);
}

__global__ void cast_fp16_f32_kernel(const FP16* a, float* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(a[i]);
}

__global__ void cast_fp16_bf16_kernel(const FP16* a, BF16* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(__half2float(a[i]));
}

__global__ void rms_norm_bf16_kernel(const BF16* __restrict__ x, const BF16* __restrict__ w,
                                     BF16* __restrict__ y, int width, float eps) {
    const int64_t base = int64_t(blockIdx.x) * width;
    const int lane = threadIdx.x;
    __shared__ float shared[kThreads / 32], inv;
    float sum = 0.f;
    for (int c = lane; c < width; c += kThreads) {
        float v = __bfloat162float(x[base + c]);
        sum += v * v;
    }
    sum = warp_sum(sum);
    if ((lane & 31) == 0) shared[lane >> 5] = sum;
    __syncthreads();
    if (lane < 32) {
        float v = (lane < kThreads / 32) ? shared[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) inv = rsqrtf(v / float(width) + eps);
    }
    __syncthreads();
    const float f = inv;
    for (int c = lane; c < width; c += kThreads) {
        float v = __bfloat162float(x[base + c]) * f * __bfloat162float(w[c]);
        y[base + c] = __float2bfloat16(v);
    }
}

__global__ void layer_norm_bf16_kernel(const BF16* __restrict__ x, const BF16* __restrict__ w,
                                       const BF16* __restrict__ b, BF16* __restrict__ y, int width, float eps) {
    const int64_t base = int64_t(blockIdx.x) * width;
    const int lane = threadIdx.x;
    __shared__ float shared[kThreads / 32], mean_s, inv_s;
    float sum = 0.f;
    for (int c = lane; c < width; c += kThreads) sum += __bfloat162float(x[base + c]);
    sum = warp_sum(sum);
    if ((lane & 31) == 0) shared[lane >> 5] = sum;
    __syncthreads();
    if (lane < 32) {
        float v = (lane < kThreads / 32) ? shared[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) mean_s = v / float(width);
    }
    __syncthreads();
    const float m = mean_s;
    float var = 0.f;
    for (int c = lane; c < width; c += kThreads) {
        float d = __bfloat162float(x[base + c]) - m;
        var += d * d;
    }
    var = warp_sum(var);
    if ((lane & 31) == 0) shared[lane >> 5] = var;
    __syncthreads();
    if (lane < 32) {
        float v = (lane < kThreads / 32) ? shared[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) inv_s = rsqrtf(v / float(width) + eps);
    }
    __syncthreads();
    const float inv = inv_s;
    for (int c = lane; c < width; c += kThreads) {
        float v = (__bfloat162float(x[base + c]) - m) * inv * __bfloat162float(w[c]) + __bfloat162float(b[c]);
        y[base + c] = __float2bfloat16(v);
    }
}

__global__ void group_norm_ncl_bf16_kernel(const BF16* __restrict__ x, const BF16* __restrict__ w,
                                           const BF16* __restrict__ b, BF16* __restrict__ y,
                                           int C, int L, float eps) {
    const int nc = blockIdx.x;
    const int c = nc % C;
    const int lane = threadIdx.x;
    const int64_t base = int64_t(nc) * L;
    __shared__ float shared[kThreads / 32], mean_s, inv_s;
    float sum = 0.f;
    for (int l = lane; l < L; l += kThreads) sum += __bfloat162float(x[base + l]);
    sum = warp_sum(sum);
    if ((lane & 31) == 0) shared[lane >> 5] = sum;
    __syncthreads();
    if (lane < 32) {
        float v = (lane < kThreads / 32) ? shared[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) mean_s = v / float(L);
    }
    __syncthreads();
    const float m = mean_s;
    float var = 0.f;
    for (int l = lane; l < L; l += kThreads) {
        float d = __bfloat162float(x[base + l]) - m;
        var += d * d;
    }
    var = warp_sum(var);
    if ((lane & 31) == 0) shared[lane >> 5] = var;
    __syncthreads();
    if (lane < 32) {
        float v = (lane < kThreads / 32) ? shared[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) inv_s = rsqrtf(v / float(L) + eps);
    }
    __syncthreads();
    const float inv = inv_s;
    const float wc = __bfloat162float(w[c]);
    const float bc = __bfloat162float(b[c]);
    for (int l = lane; l < L; l += kThreads) {
        float v = (__bfloat162float(x[base + l]) - m) * inv * wc + bc;
        y[base + l] = __float2bfloat16(v);
    }
}

__global__ void gelu_erf_bf16_kernel(const BF16* x, BF16* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __bfloat162float(x[i]);
        y[i] = __float2bfloat16(0.5f * v * (1.f + erff(v * 0.7071067811865475f)));
    }
}

__global__ void gelu_tanh_mul_bf16_kernel(const BF16* gate, const BF16* up, BF16* y, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __bfloat162float(gate[i]);
        float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        float gelu_g = __bfloat162float(__float2bfloat16(0.5f * g * (1.f + tanhf(inner))));
        y[i] = __float2bfloat16(gelu_g * __bfloat162float(up[i]));
    }
}

__global__ void embedding_scale_bf16_kernel(const BF16* __restrict__ table, const int64_t* __restrict__ ids,
                                            BF16* __restrict__ out, int64_t num_tokens, int hidden, BF16 scale_bf16) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_tokens * hidden) return;
    int64_t tok = idx / hidden;
    int c = static_cast<int>(idx % hidden);
    int64_t id = ids[tok];
    float v = __bfloat162float(table[id * hidden + c]) * __bfloat162float(scale_bf16);
    out[idx] = __float2bfloat16(v);
}

__global__ void t5_rotary_bf16_kernel(const BF16* __restrict__ x, const BF16* __restrict__ cos_t,
                                      const BF16* __restrict__ sin_t, BF16* __restrict__ out,
                                      int64_t total, int T, int D) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = static_cast<int>(idx % D);
    int half = D / 2;
    int t = static_cast<int>((idx / D) % T);
    int64_t row_base = idx - d;
    float xv = __bfloat162float(x[idx]);
    float partner = (d < half) ? -__bfloat162float(x[row_base + d + half])
                               :  __bfloat162float(x[row_base + d - half]);
    float c = __bfloat162float(cos_t[int64_t(t) * D + d]);
    float s = __bfloat162float(sin_t[int64_t(t) * D + d]);
    out[idx] = __float2bfloat16(xv * c + partner * s);
}

__global__ void weight_norm_dim2_bf16_kernel(const BF16* __restrict__ wv, const BF16* __restrict__ wg,
                                             BF16* __restrict__ out, int64_t outer, int K) {
    // One block per k in [0, K)
    const int k = blockIdx.x;
    const int lane = threadIdx.x;
    __shared__ float shared[kThreads / 32], scale_s;
    float sum = 0.f;
    for (int64_t o = lane; o < outer; o += kThreads) {
        float v = __bfloat162float(wv[o * K + k]);
        sum += v * v;
    }
    sum = warp_sum(sum);
    if ((lane & 31) == 0) shared[lane >> 5] = sum;
    __syncthreads();
    if (lane < 32) {
        float v = (lane < kThreads / 32) ? shared[lane] : 0.f;
        v = warp_sum(v);
        if (lane == 0) scale_s = __bfloat162float(wg[k]) / sqrtf(v);
    }
    __syncthreads();
    const float sc = scale_s;
    for (int64_t o = lane; o < outer; o += kThreads) {
        out[o * K + k] = __float2bfloat16(__bfloat162float(wv[o * K + k]) * sc);
    }
}

__global__ void slice_dim2_bf16_kernel(const BF16* in, BF16* out, int64_t total, int in_L, int out_L, int start) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int l = static_cast<int>(i % out_L);
    int64_t row = i / out_L;
    out[i] = in[row * in_L + start + l];
}

__global__ void slice_dim1_bf16_kernel(const BF16* in, BF16* out, int64_t total, int in_L, int out_L, int C, int start) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int c = static_cast<int>(i % C);
    int64_t t = i / C;
    int l = static_cast<int>(t % out_L);
    int64_t b = t / out_L;
    out[i] = in[(b * in_L + start + l) * C + c];
}

__global__ void split_qkv_nhwc_bf16_kernel(const BF16* __restrict__ qkv, BF16* __restrict__ q,
                                           BF16* __restrict__ k, BF16* __restrict__ v,
                                           int64_t total_per, int C) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_per) return;
    int c = static_cast<int>(i % C);
    int64_t row = i / C;
    const BF16* src = qkv + row * (3 * C);
    q[i] = src[c];
    k[i] = src[C + c];
    v[i] = src[2 * C + c];
}

__global__ void fp32_nchw_to_rgb24_kernel(const float* __restrict__ src, uint8_t* __restrict__ dst,
                                          int64_t total_px, int plane) {
    int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p >= total_px) return;
    int64_t f = p / plane;
    int64_t pix = p % plane;
    const float* frame = src + f * 3 * plane + pix;
    uint8_t* out = dst + p * 3;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = fminf(1.f, fmaxf(-1.f, frame[c * plane]));
        int iv = static_cast<int>(rintf((v + 1.f) * 127.5f));
        out[c] = static_cast<uint8_t>(max(0, min(255, iv)));
    }
}

} // namespace

void bf16_linear_raw(const void* input, const void* weight, const void* bias,
                     void* output, int M, int N, int K) {
    if (wmma::supported() && K >= 16 && int64_t(M) * N >= 256) {
        wmma::bf16_gemm_nt(input, weight, bias, output, M, N, K);
        return;
    }
    const float alpha = 1.f, beta = 0.f;
    // Row-major: Out[M, N] = In[M, K] * W[N, K]^T
    // Col-major: Out^T[N, M] = W^T[N, K] * In^T[K, M]
    // W stored row-major [N, K] == col-major [K, N], so OP_T gives [N, K].
    // In stored row-major [M, K] == col-major [K, M], so OP_N gives [K, M].
    hipblas_check(hipblasGemmEx(
        hipblas_handle(),
        HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        weight, HIP_R_16BF, K,
        input,  HIP_R_16BF, K,
        &beta,
        output, HIP_R_16BF, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "bf16_linear GemmEx");
    if (bias) {
        const int64_t total = int64_t(M) * N;
        add_bias_bf16_kernel<<<blocks_for(total), kThreads>>>(
            static_cast<BF16*>(output), static_cast<const BF16*>(bias), total, N);
        check_launch("add_bias_bf16");
    }
}

Tensor bf16_linear(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    const int K = static_cast<int>(weight.size(1));
    const int N = static_cast<int>(weight.size(0));
    const int M = static_cast<int>(input.numel() / K);
    std::vector<int64_t> out_shape = input.shape();
    out_shape.back() = N;
    Tensor out(out_shape, DataType::BF16, Backend::HIP);
    bf16_linear_raw(input.data(), weight.data(), bias.data(), out.data(), M, N, K);
    return out;
}

Tensor fp16_linear(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    const int K = static_cast<int>(weight.size(1));
    const int N = static_cast<int>(weight.size(0));
    const int M = static_cast<int>(input.numel() / K);
    std::vector<int64_t> out_shape = input.shape();
    out_shape.back() = N;
    Tensor out(out_shape, DataType::FP16, Backend::HIP);
    if (wmma::supported() && K >= 16 && int64_t(M) * N >= 256) {
        wmma::fp16_gemm_nt(input.data(), weight.data(), bias.data(), out.data(), M, N, K, false, 0.f);
        return out;
    }
    const float alpha = 1.f, beta = 0.f;
    hipblas_check(hipblasGemmEx(
        hipblas_handle(),
        HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        weight.data(), HIP_R_16F, K,
        input.data(),  HIP_R_16F, K,
        &beta,
        out.data(),    HIP_R_16F, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "fp16_linear GemmEx");
    if (bias.defined()) {
        const int64_t total = int64_t(M) * N;
        add_bias_fp16_kernel<<<blocks_for(total), kThreads>>>(
            static_cast<FP16*>(out.data()), static_cast<const FP16*>(bias.data()), total, N);
        check_launch("add_bias_fp16");
    }
    return out;
}

void fp16_addmm_pair(const Tensor& a, const Tensor& w0_nk, const Tensor& b, const Tensor& w1_nk,
                     const Tensor& bias, Tensor& out) {
    // a: [M, K], w0_nk: [N, K], b: [M, K], w1_nk: [N, K], out: [M, N] (all row-major FP16)
    const int M = static_cast<int>(a.size(0));
    const int K = static_cast<int>(a.size(1));
    const int N = static_cast<int>(w0_nk.size(0));
    if (wmma::supported() && K % 8 == 0 && N <= 64) {
        wmma::fp16_addmm_pair_nt(a.data(), w0_nk.data(), b.data(), w1_nk.data(), bias.data(), out.data(), M, N, K);
        return;
    }
    const float one = 1.f, zero = 0.f;
    hipblas_check(hipblasGemmEx(
        hipblas_handle(),
        HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &one,
        w0_nk.data(), HIP_R_16F, K,
        a.data(),     HIP_R_16F, K,
        &zero,
        out.data(),   HIP_R_16F, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "fp16_addmm_pair 0");
    hipblas_check(hipblasGemmEx(
        hipblas_handle(),
        HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &one,
        w1_nk.data(), HIP_R_16F, K,
        b.data(),     HIP_R_16F, K,
        &one,
        out.data(),   HIP_R_16F, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "fp16_addmm_pair 1");
    if (bias.defined()) {
        const int64_t total = int64_t(M) * N;
        add_bias_fp16_kernel<<<blocks_for(total), kThreads>>>(
            static_cast<FP16*>(out.data()), static_cast<const FP16*>(bias.data()), total, N);
        check_launch("fp16_addmm_pair bias");
    }
}

Tensor fp32_linear(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    const int K = static_cast<int>(weight.size(1));
    const int N = static_cast<int>(weight.size(0));
    const int M = static_cast<int>(input.numel() / K);
    std::vector<int64_t> out_shape = input.shape();
    out_shape.back() = N;
    Tensor out(out_shape, DataType::FP32, Backend::HIP);
    const float alpha = 1.f, beta = 0.f;
    hipblas_check(hipblasSgemm(
        hipblas_handle(),
        HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        static_cast<const float*>(weight.data()), K,
        static_cast<const float*>(input.data()),  K,
        &beta,
        static_cast<float*>(out.data()), N), "fp32_linear Sgemm");
    if (bias.defined()) {
        const int64_t total = int64_t(M) * N;
        add_bias_fp32_kernel<<<blocks_for(total), kThreads>>>(
            static_cast<float*>(out.data()), static_cast<const float*>(bias.data()), total, N);
        check_launch("add_bias_fp32");
    }
    return out;
}

Tensor sdpa_bf16(const Tensor& q, const Tensor& k, const Tensor& v,
                 float scale, const Tensor& key_mask) {
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4)
        throw std::invalid_argument("sdpa_bf16 expects 4D [B, H, L, D] tensors");
    const int B = static_cast<int>(q.size(0));
    const int H = static_cast<int>(q.size(1));
    const int Q = static_cast<int>(q.size(2));
    const int D = static_cast<int>(q.size(3));
    const int H_kv = static_cast<int>(k.size(1));
    const int K = static_cast<int>(k.size(2));
    if (H % H_kv != 0 || k.size(0) != B || v.size(0) != B || v.size(1) != H_kv ||
        v.size(2) != K || k.size(3) != D || v.size(3) != D) {
        throw std::invalid_argument("sdpa_bf16 shape mismatch");
    }
    const int gqa = H / H_kv;
    const float attn_scale = (scale > 0.f) ? scale : (1.f / std::sqrt(static_cast<float>(D)));

    Tensor out({B, H, Q, D}, DataType::BF16, Backend::HIP);

    // Choose Q-chunk size so FP32 scores buffer stays <= 64 MiB.
    const int64_t max_scores_elems = (int64_t{64} << 20) / sizeof(float);
    const int64_t bh = int64_t(B) * H;
    int q_chunk = static_cast<int>(std::max<int64_t>(16, std::min<int64_t>(Q, max_scores_elems / std::max<int64_t>(1, bh * K))));
    q_chunk = std::min(q_chunk, Q);

    // Allocate reusable scores [B, H, q_chunk, K] FP32 and probs [B, H, q_chunk, K] BF16.
    Tensor scores({B, H, q_chunk, K}, DataType::FP32, Backend::HIP);
    Tensor probs({B, H, q_chunk, K}, DataType::BF16, Backend::HIP);

    const float one = 1.f, zero = 0.f;
    const auto* q_ptr = static_cast<const BF16*>(q.data());
    const auto* k_ptr = static_cast<const BF16*>(k.data());
    const auto* v_ptr = static_cast<const BF16*>(v.data());
    auto* out_ptr = static_cast<BF16*>(out.data());
    const auto* mask_ptr = key_mask.defined() ? static_cast<const uint8_t*>(key_mask.data()) : nullptr;

    for (int q0 = 0; q0 < Q; q0 += q_chunk) {
        const int qc = std::min(q_chunk, Q - q0);
        // 1) Scores = Q_chunk * K^T -> [B, H, qc, K] FP32
        // In col-major: S^T[K, qc] = K^T[K, D] * Q^T[D, qc]
        // K is row-major [K, D] == col-major [D, K] -> OP_T gives [K, D], lda=D
        // Q is row-major [qc, D] == col-major [D, qc] -> OP_N gives [D, qc], ldb=D
        if (gqa == 1) {
            const int batch_count = B * H;
            const long long stride_q = static_cast<long long>(Q) * D;
            const long long stride_k = static_cast<long long>(K) * D;
            const long long stride_s = static_cast<long long>(qc) * K;
            hipblas_check(hipblasGemmStridedBatchedEx(
                hipblas_handle(),
                HIPBLAS_OP_T, HIPBLAS_OP_N,
                K, qc, D,
                &one,
                k_ptr, HIP_R_16BF, D, stride_k,
                q_ptr + int64_t(q0) * D, HIP_R_16BF, D, stride_q,
                &zero,
                scores.data(), HIP_R_32F, K, stride_s,
                batch_count,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "sdpa QK^T");
        } else {
            // GQA: iterate over group offset g in [0, gqa), stride over B*H_kv
            for (int g = 0; g < gqa; ++g) {
                for (int b = 0; b < B; ++b) {
                    const long long stride_q = static_cast<long long>(gqa) * Q * D;
                    const long long stride_k = static_cast<long long>(K) * D;
                    const long long stride_s = static_cast<long long>(gqa) * qc * K;
                    const BF16* qb = q_ptr + (int64_t(b) * H + g) * Q * D + int64_t(q0) * D;
                    const BF16* kb = k_ptr + int64_t(b) * H_kv * K * D;
                    float* sb = static_cast<float*>(scores.data()) + (int64_t(b) * H + g) * qc * K;
                    hipblas_check(hipblasGemmStridedBatchedEx(
                        hipblas_handle(),
                        HIPBLAS_OP_T, HIPBLAS_OP_N,
                        K, qc, D,
                        &one,
                        kb, HIP_R_16BF, D, stride_k,
                        qb, HIP_R_16BF, D, stride_q,
                        &zero,
                        sb, HIP_R_32F, K, stride_s,
                        H_kv,
                        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "sdpa GQA QK^T");
                }
            }
        }

        // 2) Masked FP32 Softmax -> BF16 probs [B, H, qc, K]
        const int total_rows = B * H * qc;
        sdpa_softmax_kernel<<<total_rows, kThreads>>>(
            static_cast<const float*>(scores.data()), static_cast<BF16*>(probs.data()),
            mask_ptr, H * qc, total_rows, K, attn_scale);
        check_launch("sdpa_softmax");

        // 3) Out_chunk = Probs * V -> [B, H, qc, D] BF16
        // Row-major: O[qc, D] = P[qc, K] * V[K, D]
        // Col-major: O^T[D, qc] = V^T[D, K] * P^T[K, qc]
        // V row-major [K, D] == col-major [D, K] -> OP_N, lda=D
        // P row-major [qc, K] == col-major [K, qc] -> OP_N, ldb=K
        if (gqa == 1) {
            const int batch_count = B * H;
            const long long stride_v = static_cast<long long>(K) * D;
            const long long stride_p = static_cast<long long>(qc) * K;
            const long long stride_o = static_cast<long long>(Q) * D;
            hipblas_check(hipblasGemmStridedBatchedEx(
                hipblas_handle(),
                HIPBLAS_OP_N, HIPBLAS_OP_N,
                D, qc, K,
                &one,
                v_ptr, HIP_R_16BF, D, stride_v,
                probs.data(), HIP_R_16BF, K, stride_p,
                &zero,
                out_ptr + int64_t(q0) * D, HIP_R_16BF, D, stride_o,
                batch_count,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "sdpa PV");
        } else {
            for (int g = 0; g < gqa; ++g) {
                for (int b = 0; b < B; ++b) {
                    const long long stride_v = static_cast<long long>(K) * D;
                    const long long stride_p = static_cast<long long>(gqa) * qc * K;
                    const long long stride_o = static_cast<long long>(gqa) * Q * D;
                    const BF16* vb = v_ptr + int64_t(b) * H_kv * K * D;
                    const BF16* pb = static_cast<const BF16*>(probs.data()) + (int64_t(b) * H + g) * qc * K;
                    BF16* ob = out_ptr + (int64_t(b) * H + g) * Q * D + int64_t(q0) * D;
                    hipblas_check(hipblasGemmStridedBatchedEx(
                        hipblas_handle(),
                        HIPBLAS_OP_N, HIPBLAS_OP_N,
                        D, qc, K,
                        &one,
                        vb, HIP_R_16BF, D, stride_v,
                        pb, HIP_R_16BF, K, stride_p,
                        &zero,
                        ob, HIP_R_16BF, D, stride_o,
                        H_kv,
                        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "sdpa GQA PV");
                }
            }
        }
    }
    return out;
}

Tensor sdpa_rect_bf16_to_tokens(const Tensor& q, const Tensor& k, const Tensor& v) {
    // q: [H, Q, D], k: [H, K, D], v: [H, K, D] -> [Q, H * D]
    const int64_t H = q.size(0), Q = q.size(1), D = q.size(2);
    if (wmma::supported() && D == 128) {
        Tensor out({Q, H * D}, DataType::BF16, Backend::HIP);
        wmma::flash_attn_bf16_h128(q.data(), k.data(), v.data(), out.data(),
                                   static_cast<int>(H), static_cast<int>(Q), static_cast<int>(k.size(1)));
        return out;
    }
    auto attended = sdpa_bf16(q.reshape({1, H, Q, D}), k.reshape({1, H, k.size(1), D}), v.reshape({1, H, v.size(1), D}));
    auto transposed = transpose_0123_to_0213_bf16(attended); // [1, Q, H, D]
    return transposed.reshape({Q, H * D});
}

Tensor add_fp32(const Tensor& a, const Tensor& b) {
    Tensor y(a.shape(), DataType::FP32, Backend::HIP);
    add_fp32_kernel<<<blocks_for(a.numel()), kThreads>>>(
        static_cast<const float*>(a.data()), static_cast<const float*>(b.data()),
        static_cast<float*>(y.data()), a.numel());
    check_launch("add_fp32");
    return y;
}

Tensor add_bf16(const Tensor& a, const Tensor& b) {
    Tensor y(a.shape(), DataType::BF16, Backend::HIP);
    add_bf16_kernel<<<blocks_for(a.numel()), kThreads>>>(
        static_cast<const BF16*>(a.data()), static_cast<const BF16*>(b.data()),
        static_cast<BF16*>(y.data()), a.numel());
    check_launch("add_bf16");
    return y;
}

void add_inplace_bf16(Tensor& dst, const Tensor& src) {
    add_bf16_kernel<<<blocks_for(dst.numel()), kThreads>>>(
        static_cast<const BF16*>(dst.data()), static_cast<const BF16*>(src.data()),
        static_cast<BF16*>(dst.data()), dst.numel());
    check_launch("add_inplace_bf16");
}

void add_fp16_into(const Tensor& a, const Tensor& b, Tensor& out) {
    add_fp16_kernel<<<blocks_for(a.numel()), kThreads>>>(
        static_cast<const FP16*>(a.data()), static_cast<const FP16*>(b.data()),
        static_cast<FP16*>(out.data()), a.numel());
    check_launch("add_fp16_into");
}

Tensor cast_fp32_to_bf16(const Tensor& x) {
    Tensor y(x.shape(), DataType::BF16, Backend::HIP);
    cast_f32_bf16_kernel<<<blocks_for(x.numel()), kThreads>>>(
        static_cast<const float*>(x.data()), static_cast<BF16*>(y.data()), x.numel());
    check_launch("cast_fp32_to_bf16");
    return y;
}

Tensor cast_bf16_to_fp32(const Tensor& x) {
    Tensor y(x.shape(), DataType::FP32, Backend::HIP);
    cast_bf16_f32_kernel<<<blocks_for(x.numel()), kThreads>>>(
        static_cast<const BF16*>(x.data()), static_cast<float*>(y.data()), x.numel());
    check_launch("cast_bf16_to_fp32");
    return y;
}

Tensor cast_fp32_to_fp16(const Tensor& x) {
    Tensor y(x.shape(), DataType::FP16, Backend::HIP);
    cast_f32_fp16_kernel<<<blocks_for(x.numel()), kThreads>>>(
        static_cast<const float*>(x.data()), static_cast<FP16*>(y.data()), x.numel());
    check_launch("cast_fp32_to_fp16");
    return y;
}

Tensor cast_fp16_to_fp32(const Tensor& x) {
    Tensor y(x.shape(), DataType::FP32, Backend::HIP);
    cast_fp16_f32_kernel<<<blocks_for(x.numel()), kThreads>>>(
        static_cast<const FP16*>(x.data()), static_cast<float*>(y.data()), x.numel());
    check_launch("cast_fp16_to_fp32");
    return y;
}

Tensor cast_fp16_to_bf16(const Tensor& x) {
    Tensor y(x.shape(), DataType::BF16, Backend::HIP);
    cast_fp16_bf16_kernel<<<blocks_for(x.numel()), kThreads>>>(
        static_cast<const FP16*>(x.data()), static_cast<BF16*>(y.data()), x.numel());
    check_launch("cast_fp16_to_bf16");
    return y;
}

Tensor rms_norm_bf16(const Tensor& x, const Tensor& weight, float eps) {
    const int width = static_cast<int>(x.size(x.ndim() - 1));
    const int rows = static_cast<int>(x.numel() / width);
    Tensor y(x.shape(), DataType::BF16, Backend::HIP);
    rms_norm_bf16_kernel<<<rows, kThreads>>>(
        static_cast<const BF16*>(x.data()), static_cast<const BF16*>(weight.data()),
        static_cast<BF16*>(y.data()), width, eps);
    check_launch("rms_norm_bf16");
    return y;
}

Tensor layer_norm_bf16(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps) {
    const int width = static_cast<int>(x.size(x.ndim() - 1));
    const int rows = static_cast<int>(x.numel() / width);
    Tensor y(x.shape(), DataType::BF16, Backend::HIP);
    layer_norm_bf16_kernel<<<rows, kThreads>>>(
        static_cast<const BF16*>(x.data()), static_cast<const BF16*>(weight.data()),
        static_cast<const BF16*>(bias.data()), static_cast<BF16*>(y.data()), width, eps);
    check_launch("layer_norm_bf16");
    return y;
}

Tensor group_norm_ncl_bf16(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps) {
    const int N = static_cast<int>(x.size(0));
    const int C = static_cast<int>(x.size(1));
    const int L = static_cast<int>(x.size(2));
    Tensor y(x.shape(), DataType::BF16, Backend::HIP);
    group_norm_ncl_bf16_kernel<<<N * C, kThreads>>>(
        static_cast<const BF16*>(x.data()), static_cast<const BF16*>(weight.data()),
        static_cast<const BF16*>(bias.data()), static_cast<BF16*>(y.data()), C, L, eps);
    check_launch("group_norm_ncl_bf16");
    return y;
}

Tensor gelu_erf_bf16(const Tensor& x) {
    Tensor y(x.shape(), DataType::BF16, Backend::HIP);
    gelu_erf_bf16_kernel<<<blocks_for(x.numel()), kThreads>>>(
        static_cast<const BF16*>(x.data()), static_cast<BF16*>(y.data()), x.numel());
    check_launch("gelu_erf_bf16");
    return y;
}

Tensor gelu_tanh_mul_bf16(const Tensor& gate, const Tensor& up) {
    Tensor y(gate.shape(), DataType::BF16, Backend::HIP);
    gelu_tanh_mul_bf16_kernel<<<blocks_for(gate.numel()), kThreads>>>(
        static_cast<const BF16*>(gate.data()), static_cast<const BF16*>(up.data()),
        static_cast<BF16*>(y.data()), gate.numel());
    check_launch("gelu_tanh_mul_bf16");
    return y;
}

Tensor embedding_scale_bf16(const Tensor& table, const Tensor& ids_i64, float scale) {
    const int hidden = static_cast<int>(table.size(1));
    std::vector<int64_t> out_shape = ids_i64.shape();
    out_shape.push_back(hidden);
    Tensor out(out_shape, DataType::BF16, Backend::HIP);
    const BF16 scale_bf = __float2bfloat16(scale);
    embedding_scale_bf16_kernel<<<blocks_for(out.numel()), kThreads>>>(
        static_cast<const BF16*>(table.data()), static_cast<const int64_t*>(ids_i64.data()),
        static_cast<BF16*>(out.data()), ids_i64.numel(), hidden, scale_bf);
    check_launch("embedding_scale_bf16");
    return out;
}

Tensor t5_rotary_bf16(const Tensor& x, const Tensor& cos_bf16, const Tensor& sin_bf16) {
    Tensor out(x.shape(), DataType::BF16, Backend::HIP);
    t5_rotary_bf16_kernel<<<blocks_for(x.numel()), kThreads>>>(
        static_cast<const BF16*>(x.data()), static_cast<const BF16*>(cos_bf16.data()),
        static_cast<const BF16*>(sin_bf16.data()), static_cast<BF16*>(out.data()),
        x.numel(), static_cast<int>(x.size(2)), static_cast<int>(x.size(3)));
    check_launch("t5_rotary_bf16");
    return out;
}

Tensor transpose_0123_to_0213_bf16(const Tensor& x) {
    Tensor out({x.size(0), x.size(2), x.size(1), x.size(3)}, DataType::BF16, Backend::HIP);
    transpose_0123_to_0213_kernel<<<blocks_for(x.numel()), kThreads>>>(
        static_cast<const BF16*>(x.data()), static_cast<BF16*>(out.data()),
        x.numel(), static_cast<int>(x.size(1)), static_cast<int>(x.size(2)), static_cast<int>(x.size(3)));
    check_launch("transpose_0123_to_0213_bf16");
    return out;
}

Tensor transpose_ncl_to_nlc_bf16(const Tensor& x) {
    Tensor out({x.size(0), x.size(2), x.size(1)}, DataType::BF16, Backend::HIP);
    transpose_ncl_to_nlc_kernel<<<blocks_for(x.numel()), kThreads>>>(
        static_cast<const BF16*>(x.data()), static_cast<BF16*>(out.data()),
        x.numel(), static_cast<int>(x.size(1)), static_cast<int>(x.size(2)));
    check_launch("transpose_ncl_to_nlc_bf16");
    return out;
}

Tensor transpose_nlc_to_ncl_bf16(const Tensor& x) {
    Tensor out({x.size(0), x.size(2), x.size(1)}, DataType::BF16, Backend::HIP);
    transpose_nlc_to_ncl_kernel<<<blocks_for(x.numel()), kThreads>>>(
        static_cast<const BF16*>(x.data()), static_cast<BF16*>(out.data()),
        x.numel(), static_cast<int>(x.size(2)), static_cast<int>(x.size(1)));
    check_launch("transpose_nlc_to_ncl_bf16");
    return out;
}

Tensor weight_norm_dim2_bf16(const Tensor& weight_v, const Tensor& weight_g) {
    const int K = static_cast<int>(weight_v.size(2));
    const int64_t outer = weight_v.size(0) * weight_v.size(1);
    Tensor out(weight_v.shape(), DataType::BF16, Backend::HIP);
    weight_norm_dim2_bf16_kernel<<<K, kThreads>>>(
        static_cast<const BF16*>(weight_v.data()), static_cast<const BF16*>(weight_g.data()),
        static_cast<BF16*>(out.data()), outer, K);
    check_launch("weight_norm_dim2_bf16");
    return out;
}

Tensor slice_dim2_bf16(const Tensor& x, int64_t start, int64_t len) {
    Tensor out({x.size(0), x.size(1), len}, DataType::BF16, Backend::HIP);
    slice_dim2_bf16_kernel<<<blocks_for(out.numel()), kThreads>>>(
        static_cast<const BF16*>(x.data()), static_cast<BF16*>(out.data()),
        out.numel(), static_cast<int>(x.size(2)), static_cast<int>(len), static_cast<int>(start));
    check_launch("slice_dim2_bf16");
    return out;
}

Tensor slice_dim1_bf16(const Tensor& x, int64_t start, int64_t len) {
    Tensor out({x.size(0), len, x.size(2)}, DataType::BF16, Backend::HIP);
    slice_dim1_bf16_kernel<<<blocks_for(out.numel()), kThreads>>>(
        static_cast<const BF16*>(x.data()), static_cast<BF16*>(out.data()),
        out.numel(), static_cast<int>(x.size(1)), static_cast<int>(len),
        static_cast<int>(x.size(2)), static_cast<int>(start));
    check_launch("slice_dim1_bf16");
    return out;
}

void split_qkv_nhwc_bf16(const Tensor& qkv, Tensor& q, Tensor& k, Tensor& v) {
    // qkv: [F, S, 3*C] -> q, k, v: [F, 1, S, C]
    const int64_t F = qkv.size(0), S = qkv.size(1), C = qkv.size(2) / 3;
    q = Tensor({F, 1, S, C}, DataType::BF16, Backend::HIP);
    k = Tensor({F, 1, S, C}, DataType::BF16, Backend::HIP);
    v = Tensor({F, 1, S, C}, DataType::BF16, Backend::HIP);
    const int64_t total_per = F * S * C;
    split_qkv_nhwc_bf16_kernel<<<blocks_for(total_per), kThreads>>>(
        static_cast<const BF16*>(qkv.data()),
        static_cast<BF16*>(q.data()), static_cast<BF16*>(k.data()), static_cast<BF16*>(v.data()),
        total_per, static_cast<int>(C));
    check_launch("split_qkv_nhwc_bf16");
}

Tensor fp32_nchw_to_rgb24_nhwc(const Tensor& frames_fp32_nchw) {
    const int64_t F = frames_fp32_nchw.size(0);
    const int64_t H = frames_fp32_nchw.size(2);
    const int64_t W = frames_fp32_nchw.size(3);
    Tensor out({F, H, W, 3}, DataType::UINT8, Backend::HIP);
    const int64_t total_px = F * H * W;
    fp32_nchw_to_rgb24_kernel<<<blocks_for(total_px), kThreads>>>(
        static_cast<const float*>(frames_fp32_nchw.data()),
        static_cast<uint8_t*>(out.data()), total_px, static_cast<int>(H * W));
    check_launch("fp32_nchw_to_rgb24_nhwc");
    return out;
}

} // namespace h3::hip
