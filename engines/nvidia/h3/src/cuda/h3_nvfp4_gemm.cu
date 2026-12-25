#include "cuda/h3_nvfp4_gemm.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace h3::cuda {
namespace {

inline void cuda_check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("h3_nvfp4_gemm CUDA error: ") + cudaGetErrorString(status));
}

// ============================================================================
// Persistent cuBLASLt handle, autotuned INT8 plan cache, and scratch workspace
// ============================================================================

struct Int8LtHandle {
    cublasLtHandle_t value = nullptr;
    Int8LtHandle() = default;
    ~Int8LtHandle() { if (value) cublasLtDestroy(value); }
    cublasLtHandle_t get() {
        if (!value && cublasLtCreate(&value) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLASLt INT8 create failed");
        return value;
    }
};
thread_local Int8LtHandle int8_lt;

struct Int8Scratch {
    Tensor w_i8;
    int64_t w_i8_elems = 0;
    Tensor out_i32;
    int64_t out_i32_elems = 0;
    Tensor out_bf16;
    int64_t out_bf16_elems = 0;
    Tensor x_i8;
    int64_t x_i8_elems = 0;
    Tensor x_row_scale;
    int64_t x_row_scale_elems = 0;
    Tensor x_bf16;
    int64_t x_bf16_elems = 0;
    Tensor lora_tmp;
    int64_t lora_tmp_elems = 0;
    Tensor tmp_inv_rm;
    Tensor tmp_w_scale;
    int64_t tmp_n = 0;
    Tensor lt_ws;
};
thread_local Int8Scratch int8_ws;

struct SvqCublasHandle {
    cublasHandle_t value = nullptr;
    SvqCublasHandle() = default;
    ~SvqCublasHandle() { if (value) cublasDestroy(value); }
    cublasHandle_t get() {
        if (!value && cublasCreate(&value) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLAS handle create failed in h3_nvfp4_gemm");
        return value;
    }
};
thread_local SvqCublasHandle svq_blas;

constexpr size_t kLtWsBytes = size_t(32) << 20;

void ensure_lt_ws() {
    if (!int8_ws.lt_ws.data())
        int8_ws.lt_ws = Tensor({int64_t(kLtWsBytes)}, DataType::UINT8, Backend::CUDA);
}

struct Int8LtPlan {
    int m_pad = 0, k = 0, n = 0;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
    Int8LtPlan() = default;
    ~Int8LtPlan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op) cublasLtMatmulDescDestroy(op);
    }
    Int8LtPlan(const Int8LtPlan&) = delete;
    Int8LtPlan& operator=(const Int8LtPlan&) = delete;
};
thread_local std::vector<std::unique_ptr<Int8LtPlan>> int8_plans;

Int8LtPlan& get_int8_plan(int m_pad, int k, int n, const void* sample_w, const void* sample_x, void* sample_out) {
    for (const auto& p : int8_plans) {
        if (p->m_pad == m_pad && p->k == k && p->n == n) return *p;
    }
    ensure_lt_ws();
    auto plan = std::make_unique<Int8LtPlan>();
    plan->m_pad = m_pad;
    plan->k = k;
    plan->n = n;
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok =
        cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32I, CUDA_R_32I) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->la, CUDA_R_8I, k, n, k) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->lb, CUDA_R_8I, k, m_pad, k) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->lc, CUDA_R_32I, n, m_pad, n) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceCreate(&plan->pref) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceSetAttribute(plan->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &kLtWsBytes, sizeof(kLtWsBytes)) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t algos[16];
    int count = 0;
    if (ok) {
        ok = cublasLtMatmulAlgoGetHeuristic(int8_lt.get(), plan->op, plan->la, plan->lb,
                                            plan->lc, plan->lc, plan->pref, 16, algos, &count) == CUBLAS_STATUS_SUCCESS && count > 0;
    }
    if (!ok) {
        throw std::runtime_error("cuBLASLt INT8 heuristic failed for " +
            std::to_string(m_pad) + "x" + std::to_string(k) + "x" + std::to_string(n));
    }
    plan->algo = algos[0].algo;
    plan->valid = true;
    // Lightweight one-time autotune across returned heuristics when > 1 candidate exists.
    if (count > 1 && sample_w && sample_x && sample_out) {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        const int32_t one = 1, zero = 0;
        float best_ms = 1e9f;
        for (int a = 0; a < count; ++a) {
            if (cublasLtMatmul(int8_lt.get(), plan->op, &one, sample_w, plan->la, sample_x, plan->lb,
                               &zero, sample_out, plan->lc, sample_out, plan->lc,
                               &algos[a].algo, int8_ws.lt_ws.data(), kLtWsBytes, nullptr) != CUBLAS_STATUS_SUCCESS)
                continue;
            cudaEventRecord(e0, nullptr);
            for (int it = 0; it < 3; ++it) {
                cublasLtMatmul(int8_lt.get(), plan->op, &one, sample_w, plan->la, sample_x, plan->lb,
                               &zero, sample_out, plan->lc, sample_out, plan->lc,
                               &algos[a].algo, int8_ws.lt_ws.data(), kLtWsBytes, nullptr);
            }
            cudaEventRecord(e1, nullptr);
            cudaEventSynchronize(e1);
            float ms = 1e9f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best_ms) {
                best_ms = ms;
                plan->algo = algos[a].algo;
            }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    int8_plans.emplace_back(std::move(plan));
    return *int8_plans.back();
}

// ============================================================================
// Device primitives: branchless E2M1 -> FP32, INT8 pack, hybrid ConvRot-256
// ============================================================================

__device__ __forceinline__ float e2m1_nib_to_f32(uint32_t nib) {
    const uint32_t s = (nib & 8u) << 28;
    const uint32_t m = nib & 7u;
    const uint32_t bits = (m == 0u) ? 0u : ((m == 1u) ? 0x3f000000u : ((m + 252u) << 22));
    return __uint_as_float(s | bits);
}

__device__ __forceinline__ uint32_t pack_s8x4_clamped(float v0, float v1, float v2, float v3) {
    const int i0 = max(-127, min(127, __float2int_rn(v0)));
    const int i1 = max(-127, min(127, __float2int_rn(v1)));
    const int i2 = max(-127, min(127, __float2int_rn(v2)));
    const int i3 = max(-127, min(127, __float2int_rn(v3)));
    return (static_cast<uint32_t>(i0) & 0xFFu)
         | ((static_cast<uint32_t>(i1) & 0xFFu) << 8)
         | ((static_cast<uint32_t>(i2) & 0xFFu) << 16)
         | ((static_cast<uint32_t>(i3) & 0xFFu) << 24);
}

__device__ __forceinline__ uint32_t pack_s8x4_fast(float v0, float v1, float v2, float v3) {
    return (static_cast<uint32_t>(__float2int_rn(v0)) & 0xFFu)
         | ((static_cast<uint32_t>(__float2int_rn(v1)) & 0xFFu) << 8)
         | ((static_cast<uint32_t>(__float2int_rn(v2)) & 0xFFu) << 16)
         | ((static_cast<uint32_t>(__float2int_rn(v3)) & 0xFFu) << 24);
}

// Fast hybrid warp-shuffle + SMEM radix-4 ConvRot-256 (exact parity with convrot_input).
__device__ __forceinline__ float convrot256_hybrid(float v, float* smem256, int tid) {
    const int lane = tid & 31;
    {
        const int part = lane & 3;
        const int base = lane & ~3;
        const float a = __shfl_sync(0xFFFFFFFFu, v, base);
        const float b = __shfl_sync(0xFFFFFFFFu, v, base + 1);
        const float c = __shfl_sync(0xFFFFFFFFu, v, base + 2);
        const float d = __shfl_sync(0xFFFFFFFFu, v, base + 3);
        v = ((part == 3 ? -a : a) + (part == 2 ? -b : b)) + (part == 1 ? -c : c) + (part == 0 ? -d : d);
    }
    {
        const int part = (lane >> 2) & 3;
        const int base = lane - (part << 2);
        const float a = __shfl_sync(0xFFFFFFFFu, v, base);
        const float b = __shfl_sync(0xFFFFFFFFu, v, base + 4);
        const float c = __shfl_sync(0xFFFFFFFFu, v, base + 8);
        const float d = __shfl_sync(0xFFFFFFFFu, v, base + 12);
        v = ((part == 3 ? -a : a) + (part == 2 ? -b : b)) + (part == 1 ? -c : c) + (part == 0 ? -d : d);
    }
    smem256[tid] = v;
    __syncthreads();
    {
        const int part = (tid >> 4) & 3;
        const int base = tid - (part << 4);
        const float a = smem256[base];
        const float b = smem256[base + 16];
        const float c = smem256[base + 32];
        const float d = smem256[base + 48];
        v = ((part == 3 ? -a : a) + (part == 2 ? -b : b)) + (part == 1 ? -c : c) + (part == 0 ? -d : d);
    }
    __syncthreads();
    smem256[tid] = v;
    __syncthreads();
    {
        const int part = (tid >> 6) & 3;
        const int base = tid - (part << 6);
        const float a = smem256[base];
        const float b = smem256[base + 64];
        const float c = smem256[base + 128];
        const float d = smem256[base + 192];
        v = ((part == 3 ? -a : a) + (part == 2 ? -b : b)) + (part == 1 ? -c : c) + (part == 0 ? -d : d);
    }
    __syncthreads();
    return v * 0.0625f;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* warp_buf, int tid) {
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    if ((tid & 31) == 0) warp_buf[tid >> 5] = val;
    __syncthreads();
    if (tid < 8) {
        float s = warp_buf[tid];
        for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xFFu, s, off);
        if (tid == 0) warp_buf[0] = s;
    }
    __syncthreads();
    return warp_buf[0];
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* warp_buf, int tid) {
    for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, off));
    if ((tid & 31) == 0) warp_buf[tid >> 5] = val;
    __syncthreads();
    if (tid < 8) {
        float m = warp_buf[tid];
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xFFu, m, off));
        if (tid == 0) warp_buf[0] = m;
    }
    __syncthreads();
    return warp_buf[0];
}

// ============================================================================
// Kernel 1: Precompute per-row max block scale for NVFP4 -> INT8 conversion
// ============================================================================

__global__ void nvfp4_prepare_row_scales_kernel(
    const uint8_t* __restrict__ block_scales_fp8,
    int n, int num_groups, float global_scale,
    float* __restrict__ inv_row_max_out,
    float* __restrict__ w_row_scale_out) {
    __shared__ float warp_buf[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= n) return;
    const uint8_t* src = block_scales_fp8 + int64_t(row) * num_groups;
    float mx = 0.0f;
    for (int g = tid; g < num_groups; g += 256) {
        __nv_fp8_e4m3 s8;
        s8.__x = src[g];
        mx = fmaxf(mx, fabsf(static_cast<float>(s8)));
    }
    const float row_max = block_reduce_max_256(mx, warp_buf, tid);
    if (tid == 0) {
        const float safe_max = fmaxf(row_max, 1e-12f);
        inv_row_max_out[row] = (127.0f / 6.0f) / safe_max;
        w_row_scale_out[row] = safe_max * (6.0f / 127.0f) * global_scale;
    }
}

// ============================================================================
// Kernel 2: 1D-flattened vectorized 128-bit NVFP4 -> per-row INT8 unpack
// (100% thread utilization across arbitrary num_groups, zero tail waste)
// ============================================================================

__global__ void unpack_nvfp4_to_s8_1d_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ block_scales_fp8,
    const float* __restrict__ inv_row_max,
    int8_t* __restrict__ out_i8,
    int64_t total_groups, int num_groups) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_groups) return;
    const int r = static_cast<int>(idx / num_groups);
    __nv_fp8_e4m3 s8;
    s8.__x = block_scales_fp8[idx];
    const float qs = static_cast<float>(s8) * inv_row_max[r];
    const uint2 p8 = reinterpret_cast<const uint2*>(packed)[idx];
    auto unpack_u32 = [qs](uint32_t w) -> uint2 {
        return make_uint2(
            pack_s8x4_fast(e2m1_nib_to_f32(w & 0xFu) * qs,
                           e2m1_nib_to_f32((w >> 4) & 0xFu) * qs,
                           e2m1_nib_to_f32((w >> 8) & 0xFu) * qs,
                           e2m1_nib_to_f32((w >> 12) & 0xFu) * qs),
            pack_s8x4_fast(e2m1_nib_to_f32((w >> 16) & 0xFu) * qs,
                           e2m1_nib_to_f32((w >> 20) & 0xFu) * qs,
                           e2m1_nib_to_f32((w >> 24) & 0xFu) * qs,
                           e2m1_nib_to_f32((w >> 28) & 0xFu) * qs));
    };
    const uint2 a = unpack_u32(p8.x);
    const uint2 b = unpack_u32(p8.y);
    reinterpret_cast<uint4*>(out_i8)[idx] = make_uint4(a.x, a.y, b.x, b.y);
}

// ============================================================================
// Kernel 10: GPU-native streaming FAST8 VAE overlap blend + ImageNet denorm -> RGB24
// ============================================================================

__global__ void vae_stream_blend_rgb24_kernel(
    const float* __restrict__ decoded_28,
    const float* __restrict__ prev_overlap, // nullable on first window
    uint8_t* __restrict__ out_rgb24,
    int emit_frames, int64_t frame_elems) {
    const int64_t total = int64_t(emit_frames) * frame_elems;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int f = static_cast<int>(idx / frame_elems);
    const int64_t p = idx - int64_t(f) * frame_elems;
    // Decoded 28-frame window emits take=17 frames from [3..19] (blending [0..4] with prev_overlap)
    // and, on the final window, tail=5 frames from overlap [23..27] (matching CPU H3VideoVAE::decode_streaming_window).
    const int src_f = (f < 17) ? (f + 3) : (f + 6);
    float v = decoded_28[int64_t(src_f) * frame_elems + p];
    if (prev_overlap && f < 5) {
        const float w = float(f) * 0.2f;
        v = prev_overlap[int64_t(f) * frame_elems + p] * (1.0f - w) + v * w;
    }
    const int c = static_cast<int>(p % 3);
    const float mean = (c == 0) ? 0.485f : (c == 1 ? 0.456f : 0.406f);
    const float stdv = (c == 0) ? 0.229f : (c == 1 ? 0.224f : 0.225f);
    const float norm = fminf(1.0f, fmaxf(0.0f, v * stdv + mean));
    out_rgb24[idx] = static_cast<uint8_t>(__float2int_rn(norm * 255.0f));
}

// ============================================================================
// Kernel 3: Single-pass ConvRot-256 + Per-Row INT8 activation quantization
// ============================================================================

template <typename InT>
__global__ void convrot_quantize_s8_rowwise_kernel(
    const InT* __restrict__ input,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_row_scale,
    int M, int K) {
    extern __shared__ uint8_t dyn_smem[];
    __nv_bfloat16* row_bf16 = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    __shared__ float smem256[256];
    __shared__ float warp_buf[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_i8 + int64_t(row) * K);
    const int vec4_count = K >> 2;
    if (row >= M) {
        for (int i = tid; i < vec4_count; i += 256) dst_u32[i] = 0u;
        return;
    }

    const int groups = K >> 8;
    const InT* src = input + int64_t(row) * K;
    float amax = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        float v;
        if constexpr (std::is_same_v<InT, float>) v = src[col];
        else v = __bfloat162float(src[col]);
        const float r = convrot256_hybrid(v, smem256, tid);
        row_bf16[col] = __float2bfloat16_rn(r);
        amax = fmaxf(amax, fabsf(r));
    }

    const float row_max = block_reduce_max_256(amax, warp_buf, tid);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-8f);
    if (tid == 0) x_row_scale[row] = scale;
    const float inv_scale = 1.0f / scale;

    for (int i = tid; i < vec4_count; i += 256) {
        const int c = i << 2;
        dst_u32[i] = pack_s8x4_clamped(
            __bfloat162float(row_bf16[c]) * inv_scale,
            __bfloat162float(row_bf16[c + 1]) * inv_scale,
            __bfloat162float(row_bf16[c + 2]) * inv_scale,
            __bfloat162float(row_bf16[c + 3]) * inv_scale);
    }
}

// ============================================================================
// Kernel 4: Fused RMSNorm + AdaLN Modulate + ConvRot-256 + Per-Row INT8
// ============================================================================

__global__ void rms_modulate_convrot_s8_rowwise_kernel(
    const float* __restrict__ input,
    const float* __restrict__ norm_weight,
    const float* __restrict__ mods,
    const int* __restrict__ indices,
    int mod_offset,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_row_scale,
    int M, int K) {
    extern __shared__ uint8_t dyn_smem[];
    __nv_bfloat16* row_bf16 = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    __shared__ float smem256[256];
    __shared__ float warp_buf[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_i8 + int64_t(row) * K);
    const int vec4_count = K >> 2;
    if (row >= M) {
        for (int i = tid; i < vec4_count; i += 256) dst_u32[i] = 0u;
        return;
    }

    const int groups = K >> 8;
    const float* src = input + int64_t(row) * K;
    const int mod_row = indices[row];
    const float* shift_ptr = mods + (int64_t(mod_row) * 6 + mod_offset) * K;
    const float* scale_ptr = mods + (int64_t(mod_row) * 6 + mod_offset + 1) * K;

    float sq = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const float x = src[(g << 8) + tid];
        sq += x * x;
    }
    const float inv_rms = rsqrtf(block_reduce_sum_256(sq, warp_buf, tid) / float(K) + 1e-5f);

    float amax = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        const float normed = src[col] * inv_rms * norm_weight[col];
        const float moded = normed * (1.0f + scale_ptr[col]) + shift_ptr[col];
        const float r = convrot256_hybrid(moded, smem256, tid);
        row_bf16[col] = __float2bfloat16_rn(r);
        amax = fmaxf(amax, fabsf(r));
    }

    const float row_max = block_reduce_max_256(amax, warp_buf, tid);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-8f);
    if (tid == 0) x_row_scale[row] = scale;
    const float inv_scale = 1.0f / scale;

    for (int i = tid; i < vec4_count; i += 256) {
        const int c = i << 2;
        dst_u32[i] = pack_s8x4_clamped(
            __bfloat162float(row_bf16[c]) * inv_scale,
            __bfloat162float(row_bf16[c + 1]) * inv_scale,
            __bfloat162float(row_bf16[c + 2]) * inv_scale,
            __bfloat162float(row_bf16[c + 3]) * inv_scale);
    }
}

// ============================================================================
// Kernel 5: Fused Epilogue 1 — INT32 -> FP32 [M, N] (+ optional bias)
// ============================================================================

__global__ void dequant_i32_to_fp32_kernel(
    const int32_t* __restrict__ src,
    const float* __restrict__ xs,
    const float* __restrict__ ws,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    int m, int n) {
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    const int c = col4 * 4;
    if (row >= m || c >= n) return;
    const float xr = xs[row];
    const int64_t off = int64_t(row) * n + c;
    if (c + 3 < n) {
        const int4 iv = *reinterpret_cast<const int4*>(src + off);
        const float4 wv = *reinterpret_cast<const float4*>(ws + c);
        const float4 bv = bias ? *reinterpret_cast<const float4*>(bias + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(dst + off) = make_float4(
            float(iv.x) * xr * wv.x + bv.x,
            float(iv.y) * xr * wv.y + bv.y,
            float(iv.z) * xr * wv.z + bv.z,
            float(iv.w) * xr * wv.w + bv.w);
    } else {
        for (int j = 0; c + j < n; ++j) {
            dst[off + j] = float(src[off + j]) * xr * ws[c + j] + (bias ? bias[c + j] : 0.f);
        }
    }
}

// ============================================================================
// Kernel 6: Fused Epilogue 2 — INT32 + Bias + Gated Residual Add into FP32
// ============================================================================

__global__ void dequant_i32_gated_residual_kernel(
    const int32_t* __restrict__ src,
    const float* __restrict__ xs,
    const float* __restrict__ ws,
    const float* __restrict__ bias,
    float* __restrict__ residual,
    const float* __restrict__ mods,
    const int* __restrict__ indices,
    int mod_offset, int m, int n) {
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    const int c = col4 * 4;
    if (row >= m || c >= n) return;
    const float xr = xs[row];
    const int mod_row = indices[row];
    const float* gptr = mods + (int64_t(mod_row) * 6 + mod_offset) * n + c;
    const int64_t off = int64_t(row) * n + c;
    const int4 iv = *reinterpret_cast<const int4*>(src + off);
    const float4 wv = *reinterpret_cast<const float4*>(ws + c);
    const float4 bv = bias ? *reinterpret_cast<const float4*>(bias + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 gv = *reinterpret_cast<const float4*>(gptr);
    float4 rv = *reinterpret_cast<const float4*>(residual + off);
    rv.x += gv.x * (float(iv.x) * xr * wv.x + bv.x);
    rv.y += gv.y * (float(iv.y) * xr * wv.y + bv.y);
    rv.z += gv.z * (float(iv.z) * xr * wv.z + bv.z);
    rv.w += gv.w * (float(iv.w) * xr * wv.w + bv.w);
    *reinterpret_cast<float4*>(residual + off) = rv;
}

// ============================================================================
// Kernel 7: Fused Epilogue 3 — INT32 QKV [M, 21504] -> QK-RMSNorm + MRoPE + FP8 KV
// ============================================================================

__global__ void dequant_i32_prepare_qkv_kvcache_kernel(
    const int32_t* __restrict__ qkv_i32,
    const float* __restrict__ xs,
    const float* __restrict__ ws,
    const float* __restrict__ bias,
    const float* __restrict__ qnorm,
    const float* __restrict__ knorm,
    const float* __restrict__ inv,
    const float* __restrict__ q_positions,
    __nv_bfloat16* __restrict__ q_rot,
    __nv_fp8_e4m3* __restrict__ k_out,
    __nv_fp8_e4m3* __restrict__ v_out,
    int tokens, bool rope_k) {
    __shared__ float q_vals[128], k_vals[128], q_sq[128], k_sq[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const float xr = xs[row];
    const int col_q = head * 128 + d;
    const int col_k = col_q + 7168;
    const int col_v = col_q + 14336;
    const int64_t base = int64_t(row) * 21504;

    const float qv = float(qkv_i32[base + col_q]) * xr * ws[col_q] + (bias ? bias[col_q] : 0.0f);
    const float kv = float(qkv_i32[base + col_k]) * xr * ws[col_k] + (bias ? bias[col_k] : 0.0f);
    const float vv = float(qkv_i32[base + col_v]) * xr * ws[col_v] + (bias ? bias[col_v] : 0.0f);

    q_sq[d] = qv * qv;
    k_sq[d] = kv * kv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (d < s) { q_sq[d] += q_sq[d + s]; k_sq[d] += k_sq[d + s]; }
        __syncthreads();
    }
    const float qn_val = qv * rsqrtf(q_sq[0] / 128.0f + 1e-5f) * qnorm[d];
    const float kn_val = kv * rsqrtf(k_sq[0] / 128.0f + 1e-5f) * knorm[d];
    q_vals[d] = qn_val;
    k_vals[d] = kn_val;
    __syncthreads();

    float qr = qn_val;
    float kr = kn_val;
    if (d < 96) {
        const int half_index = d < 48 ? d : d - 48;
        const float angle = q_positions[row * 3 + half_index / 16] * inv[half_index % 16];
        float s, c;
        sincosf(angle, &s, &c);
        const int other = d < 48 ? d + 48 : d - 48;
        const float sign = d < 48 ? -1.0f : 1.0f;
        qr = qr * c + sign * q_vals[other] * s;
        if (rope_k) kr = kr * c + sign * k_vals[other] * s;
    }
    const int64_t dst = (int64_t(head) * tokens + row) * 128 + d;
    q_rot[dst] = __float2bfloat16_rn(qr);
    k_out[dst] = __nv_fp8_e4m3(fmaxf(-448.f, fminf(448.f, kr)));
    v_out[dst] = __nv_fp8_e4m3(fmaxf(-448.f, fminf(448.f, vv)));
}

// ============================================================================
// Kernel 8: Fused Epilogue 4 — INT32 FC1 -> Dequant + Bias + SwiGLU + ConvRot + INT8
// ============================================================================

__global__ void dequant_i32_swiglu_convrot_s8_rowwise_kernel(
    const int32_t* __restrict__ fc1_i32,
    const float* __restrict__ fc1_xs,
    const float* __restrict__ fc1_ws,
    const float* __restrict__ fc1_bias,
    int M, int K,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scale_out) {
    extern __shared__ uint8_t dyn_smem[];
    __nv_bfloat16* row_bf16 = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    __shared__ float smem256[256];
    __shared__ float warp_buf[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_i8_out + int64_t(row) * K);
    const int vec4_count = K >> 2;
    if (row >= M) {
        for (int i = tid; i < vec4_count; i += 256) dst_u32[i] = 0u;
        return;
    }

    const int groups = K >> 8;
    const float xr = fc1_xs[row];
    const int32_t* gate_i32 = fc1_i32 + int64_t(row) * (2 * K);
    const int32_t* val_i32 = gate_i32 + K;
    float amax = 0.0f;

    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        const float gate = float(gate_i32[col]) * xr * fc1_ws[col] + (fc1_bias ? fc1_bias[col] : 0.0f);
        const float val = float(val_i32[col]) * xr * fc1_ws[K + col] + (fc1_bias ? fc1_bias[K + col] : 0.0f);
        const float act = (gate / (1.0f + __expf(-gate))) * val;
        const float r = convrot256_hybrid(act, smem256, tid);
        row_bf16[col] = __float2bfloat16_rn(r);
        amax = fmaxf(amax, fabsf(r));
    }

    const float row_max = block_reduce_max_256(amax, warp_buf, tid);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-8f);
    if (tid == 0) x_scale_out[row] = scale;
    const float inv_scale = 1.0f / scale;

    for (int i = tid; i < vec4_count; i += 256) {
        const int c = i << 2;
        dst_u32[i] = pack_s8x4_clamped(
            __bfloat162float(row_bf16[c]) * inv_scale,
            __bfloat162float(row_bf16[c + 1]) * inv_scale,
            __bfloat162float(row_bf16[c + 2]) * inv_scale,
            __bfloat162float(row_bf16[c + 3]) * inv_scale);
    }
}

// ============================================================================
// Kernel 9: GPU-native Philox4x32-10 Box-Muller Renoise (zero CPU sync!)
// ============================================================================

__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(kM0, ctr.x);
        const uint32_t lo0 = kM0 * ctr.x;
        const uint32_t hi1 = __umulhi(kM1, ctr.z);
        const uint32_t lo1 = kM1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

__global__ void renoise_inplace_gpu_kernel(
    float* __restrict__ x,
    const float* __restrict__ vel,
    int64_t count,
    float sigma,
    float sigma_next,
    uint64_t seed,
    uint64_t step_salt) {
    const int64_t idx = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (idx >= count) return;
    if (sigma_next <= 0.0f) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (idx + j < count) x[idx + j] = x[idx + j] + sigma * vel[idx + j];
        }
        return;
    }
    const uint4 r = philox4x32_10(
        make_uint4(static_cast<uint32_t>(idx), static_cast<uint32_t>(idx >> 32),
                   static_cast<uint32_t>(step_salt), static_cast<uint32_t>(step_salt >> 32)),
        make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)));
    constexpr float kScale = 2.3283064365386963e-10f;
    constexpr float kTwoPi = 6.2831853071795864769f;
    const float u0 = fmaxf((float(r.x) + 0.5f) * kScale, 1e-7f);
    const float u1 = (float(r.y) + 0.5f) * kScale;
    const float u2 = fmaxf((float(r.z) + 0.5f) * kScale, 1e-7f);
    const float u3 = (float(r.w) + 0.5f) * kScale;
    const float rad0 = sqrtf(-2.0f * logf(u0));
    const float rad1 = sqrtf(-2.0f * logf(u2));
    float s0, c0, s1, c1;
    sincosf(kTwoPi * u1, &s0, &c0);
    sincosf(kTwoPi * u3, &s1, &c1);
    const float z[4] = {rad0 * c0, rad0 * s0, rad1 * c1, rad1 * s1};
    const float one_minus = 1.0f - sigma_next;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (idx + j < count) {
            const float x0 = x[idx + j] + sigma * vel[idx + j];
            x[idx + j] = one_minus * x0 + sigma_next * z[j];
        }
    }
}

__global__ void vae_gather_tile_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int t, int h, int w, int th, int tw, int y0, int x0) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(t) * th * tw * 24;
    if (idx >= total) return;
    const int c = int(idx % 24);
    const int64_t pix = idx / 24;
    const int tx = int(pix % tw);
    const int ty = int((pix / tw) % th);
    const int ft = int(pix / (int64_t(th) * tw));
    dst[idx] = src[(((int64_t(ft) * h + (y0 + ty)) * w) + (x0 + tx)) * 24 + c];
}

__global__ void vae_tile_blend_accumulate_kernel(
    const float* __restrict__ tile,
    float* __restrict__ out,
    float* __restrict__ wsum_2d,
    int ot, int ph, int pw, int oh, int ow,
    int oy, int ox, int ov_top, int ov_bot, int ov_left, int ov_right) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(ot) * ph * pw * 3;
    if (idx >= total) return;
    const int c = int(idx % 3);
    const int64_t p = idx / 3;
    const int x = int(p % pw);
    const int y = int((p / pw) % ph);
    const int f = int(p / (int64_t(ph) * pw));

    float wy = 1.0f;
    if (ov_top > 0 && y < ov_top) wy *= (float(y) + 0.5f) / float(ov_top);
    if (ov_bot > 0 && y >= ph - ov_bot) wy *= (float(ph - y) - 0.5f) / float(ov_bot);
    float wx = 1.0f;
    if (ov_left > 0 && x < ov_left) wx *= (float(x) + 0.5f) / float(ov_left);
    if (ov_right > 0 && x >= pw - ov_right) wx *= (float(pw - x) - 0.5f) / float(ov_right);
    const float w = wy * wx;

    const int gy = oy + y;
    const int gx = ox + x;
    out[((int64_t(f) * oh + gy) * ow + gx) * 3 + c] += w * tile[idx];
    if (wsum_2d && f == 0 && c == 0) {
        wsum_2d[int64_t(gy) * ow + gx] += w;
    }
}

__global__ void vae_normalize_wsum_kernel(
    float* __restrict__ out,
    const float* __restrict__ wsum_2d,
    int ot, int oh, int ow) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(ot) * oh * ow * 3;
    if (idx >= total) return;
    const int64_t p = idx / 3;
    const int64_t sp = p % (int64_t(oh) * ow);
    const float ws = wsum_2d[sp];
    if (ws > 1e-6f) out[idx] /= ws;
}

// Halo-free AMD FidelityFX Contrast-Adaptive Sharpening (CAS) in RGB24 GPU memory (<0.05 ms/frame).
// Restores micro-edge detail (hair, eyelashes, fabric) from 16x spatial VAE without ringing or noise boost.
__global__ void cas_sharpen_rgb24_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int frames, int oh, int ow, float peak_neg_weight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int f = blockIdx.z;
    if (x >= ow || y >= oh || f >= frames) return;
    const int ym = (y > 0) ? (y - 1) : 0;
    const int yp = (y + 1 < oh) ? (y + 1) : (oh - 1);
    const int xm = (x > 0) ? (x - 1) : 0;
    const int xp = (x + 1 < ow) ? (x + 1) : (ow - 1);
    const int64_t f_off = int64_t(f) * oh * ow;
    const int64_t i_c = (f_off + int64_t(y) * ow + x) * 3;
    const int64_t i_u = (f_off + int64_t(ym) * ow + x) * 3;
    const int64_t i_d = (f_off + int64_t(yp) * ow + x) * 3;
    const int64_t i_l = (f_off + int64_t(y) * ow + xm) * 3;
    const int64_t i_r = (f_off + int64_t(y) * ow + xp) * 3;
    #pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
        const float c = float(src[i_c + ch]) * (1.0f / 255.0f);
        const float u = float(src[i_u + ch]) * (1.0f / 255.0f);
        const float d = float(src[i_d + ch]) * (1.0f / 255.0f);
        const float l = float(src[i_l + ch]) * (1.0f / 255.0f);
        const float r = float(src[i_r + ch]) * (1.0f / 255.0f);
        const float mn = fminf(fminf(fminf(u, d), fminf(l, r)), c);
        const float mx = fmaxf(fmaxf(fmaxf(u, d), fmaxf(l, r)), c);
        const float amp = sqrtf(fminf(fmaxf(fminf(mn, 1.0f - mx) / fmaxf(mx, 1e-4f), 0.0f), 1.0f));
        const float w = amp * peak_neg_weight;
        const float v = (c + w * (u + d + l + r)) / (1.0f + 4.0f * w);
        const float clamped = fminf(fmaxf(v, 0.0f), 1.0f);
        dst[i_c + ch] = static_cast<uint8_t>(clamped * 255.0f + 0.5f);
    }
}

} // namespace

bool nvfp4_int8_tc_available() {
    static int sm = -1;
    if (sm < 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            sm = prop.major * 10 + prop.minor;
        else
            sm = 0;
    }
    return sm >= 80;
}

void h3_nvfp4_prepare_row_scales(const Tensor& block_scales_fp8, float global_scale,
                                 Tensor& inv_row_max_out, Tensor& w_row_scale_out) {
    const int n = static_cast<int>(block_scales_fp8.size(0));
    const int num_groups = static_cast<int>(block_scales_fp8.size(1));
    if (!inv_row_max_out.data() || inv_row_max_out.numel() != n)
        inv_row_max_out = Tensor({n}, DataType::FP32, Backend::CUDA);
    if (!w_row_scale_out.data() || w_row_scale_out.numel() != n)
        w_row_scale_out = Tensor({n}, DataType::FP32, Backend::CUDA);
    nvfp4_prepare_row_scales_kernel<<<n, 256>>>(
        static_cast<const uint8_t*>(block_scales_fp8.data()),
        n, num_groups, global_scale,
        static_cast<float*>(inv_row_max_out.data()),
        static_cast<float*>(w_row_scale_out.data()));
    cuda_check(cudaGetLastError());
}

void h3_convrot_quantize_s8_rowwise(const Tensor& input, Tensor& x_i8, Tensor& x_row_scale) {
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int m_pad = (m + 15) & ~15;
    if (k % 256 != 0 || k > 32768)
        throw std::invalid_argument("h3_convrot_quantize_s8_rowwise requires K%256==0 and K<=32768");
    const size_t smem = size_t(k) * sizeof(__nv_bfloat16);
    if (input.dtype() == DataType::FP32) {
        if (smem > 48 * 1024)
            cuda_check(cudaFuncSetAttribute(convrot_quantize_s8_rowwise_kernel<float>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
        convrot_quantize_s8_rowwise_kernel<float><<<m_pad, 256, smem>>>(
            static_cast<const float*>(input.data()),
            static_cast<int8_t*>(x_i8.data()),
            static_cast<float*>(x_row_scale.data()), m, k);
    } else if (input.dtype() == DataType::BF16) {
        if (smem > 48 * 1024)
            cuda_check(cudaFuncSetAttribute(convrot_quantize_s8_rowwise_kernel<__nv_bfloat16>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
        convrot_quantize_s8_rowwise_kernel<__nv_bfloat16><<<m_pad, 256, smem>>>(
            static_cast<const __nv_bfloat16*>(input.data()),
            static_cast<int8_t*>(x_i8.data()),
            static_cast<float*>(x_row_scale.data()), m, k);
    } else {
        throw std::invalid_argument("h3_convrot_quantize_s8_rowwise supports FP32 or BF16");
    }
    cuda_check(cudaGetLastError());
}

void h3_rms_modulate_convrot_s8_rowwise(const Tensor& input, const Tensor& norm_weight,
                                        const Tensor& mods, const Tensor& indices, int mod_offset,
                                        Tensor& x_i8, Tensor& x_row_scale) {
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int m_pad = (m + 15) & ~15;
    if (input.dtype() != DataType::FP32 || k % 256 != 0 || k > 16384)
        throw std::invalid_argument("Invalid h3_rms_modulate_convrot_s8_rowwise inputs");
    const size_t smem = size_t(k) * sizeof(__nv_bfloat16);
    rms_modulate_convrot_s8_rowwise_kernel<<<m_pad, 256, smem>>>(
        static_cast<const float*>(input.data()),
        static_cast<const float*>(norm_weight.data()),
        static_cast<const float*>(mods.data()),
        static_cast<const int*>(indices.data()),
        mod_offset,
        static_cast<int8_t*>(x_i8.data()),
        static_cast<float*>(x_row_scale.data()), m, k);
    cuda_check(cudaGetLastError());
}

void h3_nvfp4_unpack_to_int8(const Tensor& packed_weight, const Tensor& block_scales_fp8,
                             const Tensor& inv_row_max, Tensor& out_i8) {
    const int n = static_cast<int>(packed_weight.size(0));
    const int k = static_cast<int>(packed_weight.size(1) * 2);
    const int num_groups = k / 16;
    const int64_t total_groups = int64_t(n) * num_groups;
    unpack_nvfp4_to_s8_1d_kernel<<<(total_groups + 255) / 256, 256>>>(
        static_cast<const uint8_t*>(packed_weight.data()),
        static_cast<const uint8_t*>(block_scales_fp8.data()),
        static_cast<const float*>(inv_row_max.data()),
        static_cast<int8_t*>(out_i8.data()),
        total_groups, num_groups);
    cuda_check(cudaGetLastError());
}

const int32_t* h3_nvfp4_gemm_int8_raw(const Tensor& x_i8, int m,
                                      const Tensor& packed_weight,
                                      const Tensor& block_scales_fp8,
                                      const Tensor& inv_row_max,
                                      const Tensor* cached_w_i8) {
    const int m_pad = (m + 15) & ~15;
    const int n = cached_w_i8 && cached_w_i8->data()
        ? static_cast<int>(cached_w_i8->size(0))
        : static_cast<int>(packed_weight.size(0));
    const int k = cached_w_i8 && cached_w_i8->data()
        ? static_cast<int>(cached_w_i8->size(1))
        : static_cast<int>(packed_weight.size(1) * 2);

    const void* w_ptr = nullptr;
    if (cached_w_i8 && cached_w_i8->data()) {
        w_ptr = cached_w_i8->data();
    } else {
        const int64_t w_elems = int64_t(n) * k;
        if (int8_ws.w_i8_elems < w_elems) {
            int8_ws.w_i8 = Tensor({w_elems}, DataType::INT8, Backend::CUDA);
            int8_ws.w_i8_elems = w_elems;
        }
        h3_nvfp4_unpack_to_int8(packed_weight, block_scales_fp8, inv_row_max, int8_ws.w_i8);
        w_ptr = int8_ws.w_i8.data();
    }

    const int64_t out_elems = int64_t(m_pad) * n;
    if (int8_ws.out_i32_elems < out_elems) {
        int8_ws.out_i32 = Tensor({out_elems}, DataType::FP32, Backend::CUDA); // 4 bytes/elem (INT32)
        int8_ws.out_i32_elems = out_elems;
    }

    Int8LtPlan& plan = get_int8_plan(m_pad, k, n, w_ptr, x_i8.data(), int8_ws.out_i32.data());
    const int32_t one = 1, zero = 0;
    if (cublasLtMatmul(int8_lt.get(), plan.op, &one,
                       w_ptr, plan.la,
                       x_i8.data(), plan.lb,
                       &zero, int8_ws.out_i32.data(), plan.lc,
                       int8_ws.out_i32.data(), plan.lc,
                       &plan.algo, int8_ws.lt_ws.data(), kLtWsBytes, nullptr) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLASLt INT8 Tensor Core GEMM failed");
    return static_cast<const int32_t*>(int8_ws.out_i32.data());
}

Tensor h3_vae_stream_blend_rgb24(const Tensor& decoded_28_gpu, Tensor& overlap_gpu,
                                 bool is_last, int max_frames, float sharpen_strength) {
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    const int oh = static_cast<int>(decoded_28_gpu.size(1));
    const int ow = static_cast<int>(decoded_28_gpu.size(2));
    const int64_t frame_elems = int64_t(oh) * ow * 3;
    const int take = std::min(17, max_frames);
    const int tail = (is_last && take < max_frames) ? std::min(5, max_frames - take) : 0;
    const int emit_frames = take + tail;
    Tensor rgb_gpu({emit_frames, oh, ow, 3}, DataType::UINT8, Backend::CUDA);
    const int64_t total = int64_t(emit_frames) * frame_elems;
    vae_stream_blend_rgb24_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const float*>(decoded_28_gpu.data()),
        overlap_gpu.data() ? static_cast<const float*>(overlap_gpu.data()) : nullptr,
        static_cast<uint8_t*>(rgb_gpu.data()),
        emit_frames, frame_elems);
    cuda_check(cudaGetLastError());
    if (!overlap_gpu.data() || overlap_gpu.size(1) != oh || overlap_gpu.size(2) != ow) {
        overlap_gpu = Tensor({5, oh, ow, 3}, DataType::FP32, Backend::CUDA);
    }
    cuda_check(cudaMemcpyAsync(overlap_gpu.data(),
                               static_cast<const float*>(decoded_28_gpu.data()) + 23 * frame_elems,
                               5 * frame_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    if (sharpen_strength > 1e-3f) {
        const float s = std::min(std::max(sharpen_strength, 0.0f), 0.85f);
        const float peak_neg_weight = -s / (5.0f + 3.0f * (1.0f - s));
        Tensor sharp_gpu({emit_frames, oh, ow, 3}, DataType::UINT8, Backend::CUDA);
        dim3 block(16, 16, 1);
        dim3 grid((ow + 15) / 16, (oh + 15) / 16, emit_frames);
        cas_sharpen_rgb24_kernel<<<grid, block, 0, stream>>>(
            static_cast<const uint8_t*>(rgb_gpu.data()),
            static_cast<uint8_t*>(sharp_gpu.data()),
            emit_frames, oh, ow, peak_neg_weight);
        cuda_check(cudaGetLastError());
        return sharp_gpu;
    }
    return rgb_gpu;
}

void h3_vae_gather_tile_gpu(const Tensor& latents_gpu, Tensor& tile_gpu, int y0, int x0) {
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    const int t = static_cast<int>(latents_gpu.size(0));
    const int h = static_cast<int>(latents_gpu.size(1));
    const int w = static_cast<int>(latents_gpu.size(2));
    const int th = static_cast<int>(tile_gpu.size(1));
    const int tw = static_cast<int>(tile_gpu.size(2));
    const int64_t total = int64_t(t) * th * tw * 24;
    vae_gather_tile_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const float*>(latents_gpu.data()),
        static_cast<float*>(tile_gpu.data()),
        t, h, w, th, tw, y0, x0);
    cuda_check(cudaGetLastError());
}

void h3_vae_tile_blend_accumulate_gpu(const Tensor& tile_px_gpu, Tensor& out_px_gpu,
                                      Tensor* wsum_2d_gpu,
                                      int oy, int ox,
                                      int ov_top, int ov_bot, int ov_left, int ov_right) {
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    const int ot = static_cast<int>(tile_px_gpu.size(0));
    const int ph = static_cast<int>(tile_px_gpu.size(1));
    const int pw = static_cast<int>(tile_px_gpu.size(2));
    const int oh = static_cast<int>(out_px_gpu.size(1));
    const int ow = static_cast<int>(out_px_gpu.size(2));
    const int64_t total = int64_t(ot) * ph * pw * 3;
    vae_tile_blend_accumulate_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<const float*>(tile_px_gpu.data()),
        static_cast<float*>(out_px_gpu.data()),
        wsum_2d_gpu && wsum_2d_gpu->data() ? static_cast<float*>(wsum_2d_gpu->data()) : nullptr,
        ot, ph, pw, oh, ow, oy, ox, ov_top, ov_bot, ov_left, ov_right);
    cuda_check(cudaGetLastError());
}

void h3_vae_normalize_wsum_gpu(Tensor& out_px_gpu, const Tensor& wsum_2d_gpu) {
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    const int ot = static_cast<int>(out_px_gpu.size(0));
    const int oh = static_cast<int>(out_px_gpu.size(1));
    const int ow = static_cast<int>(out_px_gpu.size(2));
    const int64_t total = int64_t(ot) * oh * ow * 3;
    vae_normalize_wsum_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        static_cast<float*>(out_px_gpu.data()),
        static_cast<const float*>(wsum_2d_gpu.data()),
        ot, oh, ow);
    cuda_check(cudaGetLastError());
}

void h3_dequant_i32_to_fp32(const int32_t* src_i32, const Tensor& x_row_scale,
                            const Tensor& w_row_scale, const Tensor& bias,
                            Tensor& out_fp32, int m, int n) {
    dim3 grid(((n + 3) / 4 + 255) / 256, m);
    dequant_i32_to_fp32_kernel<<<grid, 256>>>(
        src_i32,
        static_cast<const float*>(x_row_scale.data()),
        static_cast<const float*>(w_row_scale.data()),
        bias.data() ? static_cast<const float*>(bias.data()) : nullptr,
        static_cast<float*>(out_fp32.data()), m, n);
    cuda_check(cudaGetLastError());
}

void h3_dequant_i32_gated_residual_inplace(const int32_t* src_i32, const Tensor& x_row_scale,
                                           const Tensor& w_row_scale, const Tensor& bias,
                                           Tensor& residual, const Tensor& mods,
                                           const Tensor& indices, int mod_offset) {
    const int m = static_cast<int>(residual.size(0));
    const int n = static_cast<int>(residual.size(1));
    dim3 grid((n / 4 + 255) / 256, m);
    dequant_i32_gated_residual_kernel<<<grid, 256>>>(
        src_i32,
        static_cast<const float*>(x_row_scale.data()),
        static_cast<const float*>(w_row_scale.data()),
        bias.data() ? static_cast<const float*>(bias.data()) : nullptr,
        static_cast<float*>(residual.data()),
        static_cast<const float*>(mods.data()),
        static_cast<const int*>(indices.data()),
        mod_offset, m, n);
    cuda_check(cudaGetLastError());
}

void h3_dequant_i32_prepare_qkv_kvcache(const int32_t* qkv_i32, const Tensor& x_row_scale,
                                        const Tensor& w_row_scale, const Tensor& bias,
                                        const Tensor& qnorm, const Tensor& knorm,
                                        const Tensor& inv_freq, const Tensor& query_positions,
                                        Tensor& q_rot_out, Tensor& k_out, Tensor& v_out,
                                        int tokens, bool rope_k) {
    dequant_i32_prepare_qkv_kvcache_kernel<<<dim3(tokens, 56), 128>>>(
        qkv_i32,
        static_cast<const float*>(x_row_scale.data()),
        static_cast<const float*>(w_row_scale.data()),
        bias.data() ? static_cast<const float*>(bias.data()) : nullptr,
        static_cast<const float*>(qnorm.data()),
        static_cast<const float*>(knorm.data()),
        static_cast<const float*>(inv_freq.data()),
        static_cast<const float*>(query_positions.data()),
        static_cast<__nv_bfloat16*>(q_rot_out.data()),
        static_cast<__nv_fp8_e4m3*>(k_out.data()),
        static_cast<__nv_fp8_e4m3*>(v_out.data()),
        tokens, rope_k);
    cuda_check(cudaGetLastError());
}

void h3_dequant_i32_swiglu_convrot_s8_rowwise(const int32_t* fc1_i32, const Tensor& fc1_x_scale,
                                              const Tensor& fc1_w_scale, const Tensor& fc1_bias,
                                              int m, int inner_k,
                                              Tensor& x_i8_out, Tensor& x_row_scale_out) {
    const int m_pad = (m + 15) & ~15;
    const size_t smem = size_t(inner_k) * sizeof(__nv_bfloat16);
    dequant_i32_swiglu_convrot_s8_rowwise_kernel<<<m_pad, 256, smem>>>(
        fc1_i32,
        static_cast<const float*>(fc1_x_scale.data()),
        static_cast<const float*>(fc1_w_scale.data()),
        fc1_bias.data() ? static_cast<const float*>(fc1_bias.data()) : nullptr,
        m, inner_k,
        static_cast<int8_t*>(x_i8_out.data()),
        static_cast<float*>(x_row_scale_out.data()));
    cuda_check(cudaGetLastError());
}

Tensor h3_convrot_linear_nvfp4_int8_tc(const Tensor& input, const Tensor& packed_weight,
                                       const Tensor& block_scales_fp8, float global_scale,
                                       const Tensor& bias,
                                       const Tensor* cached_inv_row_max,
                                       const Tensor* cached_w_row_scale) {
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int n = static_cast<int>(packed_weight.size(0));
    const int m_pad = (m + 15) & ~15;
    const int64_t x_elems = int64_t(m_pad) * k;
    if (int8_ws.x_i8_elems < x_elems) {
        int8_ws.x_i8 = Tensor({x_elems}, DataType::INT8, Backend::CUDA);
        int8_ws.x_i8_elems = x_elems;
    }
    if (int8_ws.x_row_scale_elems < m) {
        int8_ws.x_row_scale = Tensor({m}, DataType::FP32, Backend::CUDA);
        int8_ws.x_row_scale_elems = m;
    }
    Tensor x_view = int8_ws.x_i8.slice_first_dim(0, x_elems).reshape({m_pad, k});
    Tensor xs_view = int8_ws.x_row_scale.slice_first_dim(0, m);
    h3_convrot_quantize_s8_rowwise(input, x_view, xs_view);

    const Tensor* inv_rm = cached_inv_row_max;
    const Tensor* w_sc = cached_w_row_scale;
    if (!inv_rm || !w_sc) {
        if (int8_ws.tmp_n < n) {
            int8_ws.tmp_inv_rm = Tensor({n}, DataType::FP32, Backend::CUDA);
            int8_ws.tmp_w_scale = Tensor({n}, DataType::FP32, Backend::CUDA);
            int8_ws.tmp_n = n;
        }
        Tensor inv_v = int8_ws.tmp_inv_rm.slice_first_dim(0, n);
        Tensor ws_v = int8_ws.tmp_w_scale.slice_first_dim(0, n);
        h3_nvfp4_prepare_row_scales(block_scales_fp8, global_scale, inv_v, ws_v);
        const int32_t* out_i32 = h3_nvfp4_gemm_int8_raw(x_view, m, packed_weight, block_scales_fp8, inv_v);
        Tensor out({m, n}, DataType::FP32, Backend::CUDA);
        h3_dequant_i32_to_fp32(out_i32, xs_view, ws_v, bias, out, m, n);
        return out;
    }
    const int32_t* out_i32 = h3_nvfp4_gemm_int8_raw(x_view, m, packed_weight, block_scales_fp8, *inv_rm);
    Tensor out({m, n}, DataType::FP32, Backend::CUDA);
    h3_dequant_i32_to_fp32(out_i32, xs_view, *w_sc, bias, out, m, n);
    return out;
}

void h3_renoise_inplace_gpu(Tensor& x, const Tensor& velocity,
                            float sigma, float sigma_next, uint64_t seed, uint64_t step_salt) {
    const int64_t count = x.numel();
    const int64_t quads = (count + 3) / 4;
    renoise_inplace_gpu_kernel<<<(quads + 255) / 256, 256>>>(
        static_cast<float*>(x.data()),
        static_cast<const float*>(velocity.data()),
        count, sigma, sigma_next, seed, step_salt);
    cuda_check(cudaGetLastError());
}

// ============================================================================
// Blackwell SM 12.0+ Native Hardware NVFP4 (CUDA_R_4F_E2M1 + SWIZZLE_32_4_4)
// ============================================================================

namespace {

__device__ __forceinline__ uint8_t pack_e2m1_pair_hw(float even, float odd) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL)
    uint32_t out = 0;
    asm("{ .reg .b8 pair; cvt.rn.satfinite.e2m1x2.f32 pair, %2, %1; cvt.u32.u8 %0, pair; }"
        : "=r"(out) : "f"(even), "f"(odd));
    return static_cast<uint8_t>(out);
#else
    auto enc = [](float v) -> uint8_t {
        const uint8_t sign = signbit(v) ? 8u : 0u;
        const float m = fabsf(v);
        uint8_t c = 0;
        if (m > 5.0f) c = 7;
        else if (m >= 3.5f) c = 6;
        else if (m > 2.5f) c = 5;
        else if (m >= 1.75f) c = 4;
        else if (m > 1.25f) c = 3;
        else if (m >= 0.75f) c = 2;
        else if (m > 0.25f) c = 1;
        return static_cast<uint8_t>(sign | c);
    };
    return static_cast<uint8_t>(enc(even) | (enc(odd) << 4));
#endif
}

__device__ __forceinline__ void emit_group256_nvfp4_swizzled(
    float r, int row, int g, int tid, int blocks, float inv_act_gscale,
    uint8_t* __restrict__ x_fp4, uint8_t* __restrict__ x_scales) {
    const int lane16 = tid & 15;
    const int block = (g << 4) + (tid >> 4);
    const float norm = r * inv_act_gscale;
    float amax = fabsf(norm);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float clamped = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0e-6f), 448.0f);
    const __nv_fp8_e4m3 bscale_fp8(clamped);
    const float decoded = static_cast<float>(bscale_fp8);
    const float scaled = (decoded > 0.0f) ? (norm / decoded) : 0.0f;
    const float odd = __shfl_down_sync(0xFFFFFFFFu, scaled, 1);
    if (lane16 == 0) {
        const int tile = (row >> 7) * (blocks >> 2) + (block >> 2);
        const int offset = ((row & 31) << 4) + (((row & 127) >> 5) << 2) + (block & 3);
        x_scales[tile * 512 + offset] = bscale_fp8.__x;
    }
    if ((tid & 1) == 0) {
        x_fp4[int64_t(row) * (blocks << 3) + (g << 7) + (tid >> 1)] = pack_e2m1_pair_hw(scaled, odd);
    }
}

__device__ __forceinline__ float quantize_e2m1_val_f32(float v) {
    const float a = fabsf(v);
    float q = 0.0f;
    if (a > 5.0f) q = 6.0f;
    else if (a >= 3.5f) q = 4.0f;
    else if (a > 2.5f) q = 3.0f;
    else if (a >= 1.75f) q = 2.0f;
    else if (a > 1.25f) q = 1.5f;
    else if (a >= 0.75f) q = 1.0f;
    else if (a > 0.25f) q = 0.5f;
    return copysignf(q, v);
}

// Activation-side Four-Over-Six (4/6) NVFP4 blockwise scale selection in warp registers.
// Evaluates both 6.0-scaled and 4.0-scaled E2M1 quantization MSE across the 16-element block
// with zero shared memory and zero extra global traffic, cutting activation MSE by ~15-20%.
__device__ __forceinline__ void emit_group256_nvfp4_swizzled_46(
    float r, int row, int g, int tid, int blocks, float inv_act_gscale,
    uint8_t* __restrict__ x_fp4, uint8_t* __restrict__ x_scales) {
    const int lane16 = tid & 15;
    const int block = (g << 4) + (tid >> 4);
    const float norm = r * inv_act_gscale;
    float amax = fabsf(norm);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    const __nv_fp8_e4m3 sf6_fp8(fminf(fmaxf(amax * (1.0f / 6.0f), 1.0e-6f), 448.0f));
    const float d6 = static_cast<float>(sf6_fp8);
    const float s6 = (d6 > 0.0f) ? (norm * __frcp_rn(d6)) : 0.0f;
    const float diff6 = norm - quantize_e2m1_val_f32(s6) * d6;
    float err6 = diff6 * diff6;

    const __nv_fp8_e4m3 sf4_fp8(fminf(fmaxf(amax * 0.25f, 1.0e-6f), 448.0f));
    const float d4 = static_cast<float>(sf4_fp8);
    const float s4 = (d4 > 0.0f) ? (norm * __frcp_rn(d4)) : 0.0f;
    const float diff4 = norm - quantize_e2m1_val_f32(s4) * d4;
    float err4 = diff4 * diff4;

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        err6 += __shfl_xor_sync(0xFFFFFFFFu, err6, off);
        err4 += __shfl_xor_sync(0xFFFFFFFFu, err4, off);
    }
    const bool pick4 = (amax <= 4.0f * 448.0f) && (err4 < err6);
    const __nv_fp8_e4m3 bscale_fp8 = pick4 ? sf4_fp8 : sf6_fp8;
    const float scaled = pick4 ? s4 : s6;
    const float odd = __shfl_down_sync(0xFFFFFFFFu, scaled, 1);
    if (lane16 == 0) {
        const int tile = (row >> 7) * (blocks >> 2) + (block >> 2);
        const int offset = ((row & 31) << 4) + (((row & 127) >> 5) << 2) + (block & 3);
        x_scales[tile * 512 + offset] = bscale_fp8.__x;
    }
    if ((tid & 1) == 0) {
        x_fp4[int64_t(row) * (blocks << 3) + (g << 7) + (tid >> 1)] = pack_e2m1_pair_hw(scaled, odd);
    }
}

__device__ __forceinline__ void zero_nvfp4_pad_row(
    int row, int m_pad, int blocks, int tid,
    uint8_t* __restrict__ x_fp4, uint8_t* __restrict__ x_scales) {
    if (row < m_pad) {
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_fp4 + int64_t(row) * (blocks << 3));
        const int u32_count = blocks << 1; // (K/2)/4 = (K/16)*2
        for (int i = tid; i < u32_count; i += 256) dst_u32[i] = 0u;
    }
    const int tile_row = (row >> 7) * (blocks >> 2);
    const int row_off = ((row & 31) << 4) + (((row & 127) >> 5) << 2);
    for (int b = tid; b < blocks; b += 256) {
        const int tile = tile_row + (b >> 2);
        x_scales[tile * 512 + row_off + (b & 3)] = 0u;
    }
}

__global__ void swizzle_weight_scales_kernel(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int n, int n_sc, int num_groups, int pad_groups) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(n_sc) * pad_groups;
    if (idx >= total) return;
    const int row = static_cast<int>(idx / pad_groups);
    const int g = static_cast<int>(idx - int64_t(row) * pad_groups);
    const int tile = (row >> 7) * (pad_groups >> 2) + (g >> 2);
    const int offset = ((row & 31) << 4) + (((row & 127) >> 5) << 2) + (g & 3);
    dst[tile * 512 + offset] = (row < n && g < num_groups) ? src[int64_t(row) * num_groups + g] : 0u;
}

template <typename InT>
__global__ void convrot_quantize_nvfp4_swizzled_kernel(
    const InT* __restrict__ input,
    uint8_t* __restrict__ x_fp4,
    uint8_t* __restrict__ x_scales,
    int M, int m_pad, int K, float inv_act_gscale) {
    __shared__ float smem256[256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int blocks = K >> 4;
    if (row >= M) {
        zero_nvfp4_pad_row(row, m_pad, blocks, tid, x_fp4, x_scales);
        return;
    }
    const int groups = K >> 8;
    const InT* src = input + int64_t(row) * K;
    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        float v;
        if constexpr (std::is_same_v<InT, float>) v = src[col];
        else v = __bfloat162float(src[col]);
        const float r = convrot256_hybrid(v, smem256, tid);
        emit_group256_nvfp4_swizzled(r, row, g, tid, blocks, inv_act_gscale, x_fp4, x_scales);
    }
}

__global__ void rms_modulate_convrot_nvfp4_swizzled_kernel(
    const float* __restrict__ input,
    const float* __restrict__ norm_weight,
    const float* __restrict__ mods,
    const int* __restrict__ indices,
    int mod_offset,
    uint8_t* __restrict__ x_fp4,
    uint8_t* __restrict__ x_scales,
    int M, int m_pad, int K, float inv_act_gscale) {
    __shared__ float smem256[256];
    __shared__ float warp_buf[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int blocks = K >> 4;
    if (row >= M) {
        zero_nvfp4_pad_row(row, m_pad, blocks, tid, x_fp4, x_scales);
        return;
    }
    const int groups = K >> 8;
    const float* src = input + int64_t(row) * K;
    const int mod_row = indices[row];
    const float* shift_ptr = mods + (int64_t(mod_row) * 6 + mod_offset) * K;
    const float* scale_ptr = mods + (int64_t(mod_row) * 6 + mod_offset + 1) * K;

    float sq = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const float x = src[(g << 8) + tid];
        sq += x * x;
    }
    const float inv_rms = rsqrtf(block_reduce_sum_256(sq, warp_buf, tid) / float(K) + 1e-5f);

    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        const float normed = src[col] * inv_rms * norm_weight[col];
        const float moded = normed * (1.0f + scale_ptr[col]) + shift_ptr[col];
        const float r = convrot256_hybrid(moded, smem256, tid);
        emit_group256_nvfp4_swizzled(r, row, g, tid, blocks, inv_act_gscale, x_fp4, x_scales);
    }
}

__global__ void bf16_to_fp32_bias_kernel(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    int m, int n) {
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    const int c = col4 * 4;
    if (row >= m || c >= n) return;
    const int64_t off = int64_t(row) * n + c;
    if (c + 3 < n) {
        const uint2 raw = *reinterpret_cast<const uint2*>(src + off);
        const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const float2 f01 = __bfloat1622float2(b01);
        const float2 f23 = __bfloat1622float2(b23);
        const float4 bv = bias ? *reinterpret_cast<const float4*>(bias + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        *reinterpret_cast<float4*>(dst + off) = make_float4(f01.x + bv.x, f01.y + bv.y, f23.x + bv.z, f23.y + bv.w);
    } else {
        for (int j = 0; c + j < n; ++j)
            dst[off + j] = __bfloat162float(src[off + j]) + (bias ? bias[c + j] : 0.f);
    }
}

__global__ void bf16_gated_residual_kernel(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ bias,
    float* __restrict__ residual,
    const float* __restrict__ mods,
    const int* __restrict__ indices,
    int mod_offset, int m, int n) {
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    const int c = col4 * 4;
    if (row >= m || c >= n) return;
    const int mod_row = indices[row];
    const float* gptr = mods + (int64_t(mod_row) * 6 + mod_offset) * n + c;
    const int64_t off = int64_t(row) * n + c;
    const uint2 raw = *reinterpret_cast<const uint2*>(src + off);
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float4 bv = bias ? *reinterpret_cast<const float4*>(bias + c) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 gv = *reinterpret_cast<const float4*>(gptr);
    float4 rv = *reinterpret_cast<float4*>(residual + off);
    rv.x += gv.x * (f01.x + bv.x);
    rv.y += gv.y * (f01.y + bv.y);
    rv.z += gv.z * (f23.x + bv.z);
    rv.w += gv.w * (f23.y + bv.w);
    *reinterpret_cast<float4*>(residual + off) = rv;
}

__global__ void bf16_prepare_qkv_kvcache_kernel(
    const __nv_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ bias,
    const float* __restrict__ qnorm,
    const float* __restrict__ knorm,
    const float* __restrict__ inv,
    const float* __restrict__ q_positions,
    __nv_bfloat16* __restrict__ q_rot,
    __nv_fp8_e4m3* __restrict__ k_out,
    __nv_fp8_e4m3* __restrict__ v_out,
    int tokens, bool rope_k) {
    __shared__ float q_vals[128], k_vals[128], q_sq[128], k_sq[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int col_q = head * 128 + d;
    const int col_k = col_q + 7168;
    const int col_v = col_q + 14336;
    const int64_t base = int64_t(row) * 21504;

    const float qv = __bfloat162float(qkv_bf16[base + col_q]) + (bias ? bias[col_q] : 0.0f);
    const float kv = __bfloat162float(qkv_bf16[base + col_k]) + (bias ? bias[col_k] : 0.0f);
    const float vv = __bfloat162float(qkv_bf16[base + col_v]) + (bias ? bias[col_v] : 0.0f);

    q_sq[d] = qv * qv;
    k_sq[d] = kv * kv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (d < s) { q_sq[d] += q_sq[d + s]; k_sq[d] += k_sq[d + s]; }
        __syncthreads();
    }
    const float qn_val = qv * rsqrtf(q_sq[0] / 128.0f + 1e-5f) * qnorm[d];
    const float kn_val = kv * rsqrtf(k_sq[0] / 128.0f + 1e-5f) * knorm[d];
    q_vals[d] = qn_val;
    k_vals[d] = kn_val;
    __syncthreads();

    float qr = qn_val;
    float kr = kn_val;
    if (d < 96) {
        const int half_index = d < 48 ? d : d - 48;
        const float angle = q_positions[row * 3 + half_index / 16] * inv[half_index % 16];
        float s, c;
        sincosf(angle, &s, &c);
        const int other = d < 48 ? d + 48 : d - 48;
        const float sign = d < 48 ? -1.0f : 1.0f;
        qr = qr * c + sign * q_vals[other] * s;
        if (rope_k) kr = kr * c + sign * k_vals[other] * s;
    }
    const int64_t dst = (int64_t(head) * tokens + row) * 128 + d;
    q_rot[dst] = __float2bfloat16_rn(qr);
    k_out[dst] = __nv_fp8_e4m3(fmaxf(-448.f, fminf(448.f, kr)));
    v_out[dst] = __nv_fp8_e4m3(fmaxf(-448.f, fminf(448.f, vv)));
}

__global__ void bf16_swiglu_convrot_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ fc1_bf16,
    const float* __restrict__ fc1_bias,
    int M, int m_pad, int K, float inv_act_gscale,
    uint8_t* __restrict__ x_fp4_out,
    uint8_t* __restrict__ x_scales_out) {
    __shared__ float smem256[256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int blocks = K >> 4;
    if (row >= M) {
        zero_nvfp4_pad_row(row, m_pad, blocks, tid, x_fp4_out, x_scales_out);
        return;
    }
    const int groups = K >> 8;
    const __nv_bfloat16* gate_ptr = fc1_bf16 + int64_t(row) * (2 * K);
    const __nv_bfloat16* val_ptr = gate_ptr + K;
    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        const float gate = __bfloat162float(gate_ptr[col]) + (fc1_bias ? fc1_bias[col] : 0.0f);
        const float val = __bfloat162float(val_ptr[col]) + (fc1_bias ? fc1_bias[K + col] : 0.0f);
        const float act = (gate / (1.0f + __expf(-gate))) * val;
        const float r = convrot256_hybrid(act, smem256, tid);
        emit_group256_nvfp4_swizzled(r, row, g, tid, blocks, inv_act_gscale, x_fp4_out, x_scales_out);
    }
}

__global__ void set_device_scalar_kernel(float* dst, float val) {
    *dst = val;
}

__global__ void invert_bf16_kernel(const __nv_bfloat16* __restrict__ src,
                                   __nv_bfloat16* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = __bfloat162float(src[i]);
        dst[i] = __float2bfloat16((fabsf(v) > 1e-8f) ? (1.0f / v) : 1.0f);
    }
}

__device__ __forceinline__ float hadamard16_warp(float v) {
    #pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = (threadIdx.x & mask) ? (other - v) : (v + other);
    }
    return v * 0.25f;
}

template <typename InT, bool UseH16>
__global__ void smooth_quantize_s8_rowwise_kernel(
    const InT* __restrict__ input,
    const __nv_bfloat16* __restrict__ inv_smooth,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_row_scale,
    __nv_bfloat16* __restrict__ x_bf16_out,
    int M, int K) {
    extern __shared__ uint8_t dyn_smem[];
    __nv_bfloat16* row_bf16 = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    __shared__ float warp_buf[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_i8 + int64_t(row) * K);
    const int vec4_count = K >> 2;
    if (row >= M) {
        for (int i = tid; i < vec4_count; i += 256) dst_u32[i] = 0u;
        return;
    }
    const int groups = K >> 8;
    const InT* src = input + int64_t(row) * K;
    __nv_bfloat16* dst_bf16 = x_bf16_out ? (x_bf16_out + int64_t(row) * K) : nullptr;
    float amax = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        float v;
        if constexpr (std::is_same_v<InT, float>) v = src[col];
        else v = __bfloat162float(src[col]);
        if (dst_bf16) dst_bf16[col] = __float2bfloat16_rn(v);
        float r = inv_smooth ? (v * __bfloat162float(inv_smooth[col])) : v;
        if constexpr (UseH16) r = hadamard16_warp(r);
        row_bf16[col] = __float2bfloat16_rn(r);
        amax = fmaxf(amax, fabsf(r));
    }
    const float row_max = block_reduce_max_256(amax, warp_buf, tid);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-8f);
    if (tid == 0) x_row_scale[row] = scale;
    const float inv_scale = 1.0f / scale;
    for (int i = tid; i < vec4_count; i += 256) {
        const int c = i << 2;
        dst_u32[i] = pack_s8x4_clamped(
            __bfloat162float(row_bf16[c]) * inv_scale,
            __bfloat162float(row_bf16[c + 1]) * inv_scale,
            __bfloat162float(row_bf16[c + 2]) * inv_scale,
            __bfloat162float(row_bf16[c + 3]) * inv_scale);
    }
}

template <bool UseH16>
__global__ void rms_modulate_smooth_s8_rowwise_kernel(
    const float* __restrict__ input,
    const float* __restrict__ norm_weight,
    const float* __restrict__ mods,
    const int* __restrict__ indices,
    int mod_offset,
    const __nv_bfloat16* __restrict__ inv_smooth,
    int8_t* __restrict__ x_i8,
    float* __restrict__ x_row_scale,
    __nv_bfloat16* __restrict__ x_bf16_out,
    int M, int K) {
    extern __shared__ uint8_t dyn_smem[];
    __nv_bfloat16* row_bf16 = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    __shared__ float warp_buf[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_i8 + int64_t(row) * K);
    const int vec4_count = K >> 2;
    if (row >= M) {
        for (int i = tid; i < vec4_count; i += 256) dst_u32[i] = 0u;
        return;
    }
    const int groups = K >> 8;
    const float* src = input + int64_t(row) * K;
    const int mod_row = indices[row];
    const float* shift_ptr = mods + (int64_t(mod_row) * 6 + mod_offset) * K;
    const float* scale_ptr = mods + (int64_t(mod_row) * 6 + mod_offset + 1) * K;
    __nv_bfloat16* dst_bf16 = x_bf16_out + int64_t(row) * K;
    float sq = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const float x = src[(g << 8) + tid];
        sq += x * x;
    }
    const float inv_rms = rsqrtf(block_reduce_sum_256(sq, warp_buf, tid) / float(K) + 1e-5f);
    float amax = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        const float normed = src[col] * inv_rms * norm_weight[col];
        const float moded = normed * (1.0f + scale_ptr[col]) + shift_ptr[col];
        dst_bf16[col] = __float2bfloat16_rn(moded);
        float r = inv_smooth ? (moded * __bfloat162float(inv_smooth[col])) : moded;
        if constexpr (UseH16) r = hadamard16_warp(r);
        row_bf16[col] = __float2bfloat16_rn(r);
        amax = fmaxf(amax, fabsf(r));
    }
    const float row_max = block_reduce_max_256(amax, warp_buf, tid);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-8f);
    if (tid == 0) x_row_scale[row] = scale;
    const float inv_scale = 1.0f / scale;
    for (int i = tid; i < vec4_count; i += 256) {
        const int c = i << 2;
        dst_u32[i] = pack_s8x4_clamped(
            __bfloat162float(row_bf16[c]) * inv_scale,
            __bfloat162float(row_bf16[c + 1]) * inv_scale,
            __bfloat162float(row_bf16[c + 2]) * inv_scale,
            __bfloat162float(row_bf16[c + 3]) * inv_scale);
    }
}

template <bool UseH16>
__global__ void bf16_swiglu_smooth_s8_rowwise_kernel(
    const __nv_bfloat16* __restrict__ fc1_bf16,
    const float* __restrict__ fc1_bias,
    const __nv_bfloat16* __restrict__ inv_smooth,
    int M, int K,
    int8_t* __restrict__ x_i8_out,
    float* __restrict__ x_scale_out,
    __nv_bfloat16* __restrict__ x_bf16_out) {
    extern __shared__ uint8_t dyn_smem[];
    __nv_bfloat16* row_bf16 = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    __shared__ float warp_buf[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(x_i8_out + int64_t(row) * K);
    const int vec4_count = K >> 2;
    if (row >= M) {
        for (int i = tid; i < vec4_count; i += 256) dst_u32[i] = 0u;
        return;
    }
    const int groups = K >> 8;
    const __nv_bfloat16* gate_ptr = fc1_bf16 + int64_t(row) * (2 * K);
    const __nv_bfloat16* val_ptr = gate_ptr + K;
    __nv_bfloat16* dst_bf16 = x_bf16_out + int64_t(row) * K;
    float amax = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        const float gate = __bfloat162float(gate_ptr[col]) + (fc1_bias ? fc1_bias[col] : 0.0f);
        const float val = __bfloat162float(val_ptr[col]) + (fc1_bias ? fc1_bias[K + col] : 0.0f);
        const float act = (gate / (1.0f + __expf(-gate))) * val;
        dst_bf16[col] = __float2bfloat16_rn(act);
        float r = inv_smooth ? (act * __bfloat162float(inv_smooth[col])) : act;
        if constexpr (UseH16) r = hadamard16_warp(r);
        row_bf16[col] = __float2bfloat16_rn(r);
        amax = fmaxf(amax, fabsf(r));
    }
    const float row_max = block_reduce_max_256(amax, warp_buf, tid);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-8f);
    if (tid == 0) x_scale_out[row] = scale;
    const float inv_scale = 1.0f / scale;
    for (int i = tid; i < vec4_count; i += 256) {
        const int c = i << 2;
        dst_u32[i] = pack_s8x4_clamped(
            __bfloat162float(row_bf16[c]) * inv_scale,
            __bfloat162float(row_bf16[c + 1]) * inv_scale,
            __bfloat162float(row_bf16[c + 2]) * inv_scale,
            __bfloat162float(row_bf16[c + 3]) * inv_scale);
    }
}

__global__ void dequant_i32_to_bf16_kernel(
    const int32_t* __restrict__ src,
    const float* __restrict__ xs,
    const float* __restrict__ ws,
    __nv_bfloat16* __restrict__ dst,
    int m, int n) {
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    const int c = col4 * 4;
    if (row >= m || c >= n) return;
    const float xr = xs[row];
    const int64_t off = int64_t(row) * n + c;
    if (c + 3 < n) {
        const int4 iv = *reinterpret_cast<const int4*>(src + off);
        const float4 wv = *reinterpret_cast<const float4*>(ws + c);
        __nv_bfloat162 b01 = __floats2bfloat162_rn(float(iv.x) * xr * wv.x, float(iv.y) * xr * wv.y);
        __nv_bfloat162 b23 = __floats2bfloat162_rn(float(iv.z) * xr * wv.z, float(iv.w) * xr * wv.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&b01);
        packed.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(dst + off) = packed;
    } else {
        for (int j = 0; c + j < n; ++j)
            dst[off + j] = __float2bfloat16_rn(float(src[off + j]) * xr * ws[c + j]);
    }
}

// Sol-H3-VAE (24-layer non-causal shifted-window ViT decoder) kernels
__global__ void sol_gather_window_qkv_kernel(
    const uint4* __restrict__ q_all,
    const uint4* __restrict__ k_all,
    const uint4* __restrict__ v_all,
    uint4* __restrict__ q_win,
    uint4* __restrict__ k_win,
    uint4* __restrict__ v_win,
    int n_tokens, int H, int W, int count,
    int t0, int t_len, int y0, int y_len, int x0, int x_len,
    int b0, int b1, int global_S, int n_win, int n_seq) {
    // 64 BF16 elems/row = 8 uint4s -> 8 threads per row, 32 rows per block (256 threads).
    const int head = blockIdx.y;
    const int lane = threadIdx.x & 7;
    const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
    if (r >= n_seq) return;
    int src_row;
    if (r < n_win) {
        const int lx = r % x_len;
        const int tmp = r / x_len;
        const int ly = tmp % y_len;
        const int lt = tmp / y_len;
        src_row = ((t0 + lt) * H + (y0 + ly)) * W + (x0 + lx);
    } else {
        const int g = r - n_win;
        if (g < global_S) src_row = count + b0 * global_S + g;
        else src_row = count + b1 * global_S + (g - global_S);
    }
    const int64_t s_idx = (int64_t(head) * n_tokens + src_row) * 8 + lane;
    const int64_t d_idx = (int64_t(head) * n_seq + r) * 8 + lane;
    q_win[d_idx] = q_all[s_idx];
    k_win[d_idx] = k_all[s_idx];
    v_win[d_idx] = v_all[s_idx];
}

__global__ void sol_scatter_window_out_kernel(
    const uint4* __restrict__ win_out,
    uint4* __restrict__ attended_all,
    int H, int W,
    int t0, int y0, int y_len, int x0, int x_len, int n_win) {
    // 2048 BF16 elems/row = 256 uint4s -> 1 block (256 threads) per row!
    const int r = blockIdx.x;
    const int c = threadIdx.x;
    if (r >= n_win) return;
    const int lx = r % x_len;
    const int tmp = r / x_len;
    const int ly = tmp % y_len;
    const int lt = tmp / y_len;
    const int dst_row = ((t0 + lt) * H + (y0 + ly)) * W + (x0 + lx);
    attended_all[int64_t(dst_row) * 256 + c] = win_out[int64_t(r) * 256 + c];
}

__global__ void sol_global_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_all,
    const __nv_bfloat16* __restrict__ k_all,
    const __nv_bfloat16* __restrict__ v_all,
    __nv_bfloat16* __restrict__ attended_all,
    int n_tokens, int b_tok_start, int b_tok_count, int g_start, int global_S) {
    // 8 warps (256 threads) split keys in parallel; each warp's 32 lanes hold 2 dims (lane, lane+32)
    // using zero __syncthreads() inside the entire K-loop, then 1 single final 8-warp LSE merge.
    constexpr int kWarps = 8;
    __shared__ float sm_max[kWarps];
    __shared__ float sm_l[kWarps];
    __shared__ float sm_acc[kWarps][64];

    const int q_idx = blockIdx.x;
    const int head = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_k = b_tok_count + global_S;
    const int64_t h_base = int64_t(head) * n_tokens * 64;
    const __nv_bfloat16* q_row = q_all + h_base + int64_t(g_start + q_idx) * 64;
    const float q0 = __bfloat162float(q_row[lane]) * 0.125f;
    const float q1 = __bfloat162float(q_row[lane + 32]) * 0.125f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;

    for (int ki = warp; ki < total_k; ki += kWarps) {
        const int k_row = (ki < b_tok_count) ? (b_tok_start + ki) : (g_start + (ki - b_tok_count));
        const int64_t k_off = h_base + int64_t(k_row) * 64;
        float dot = q0 * __bfloat162float(k_all[k_off + lane])
                  + q1 * __bfloat162float(k_all[k_off + lane + 32]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float new_max = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - new_max);
        const float w = __expf(dot - new_max);
        a0 = a0 * alpha + w * __bfloat162float(v_all[k_off + lane]);
        a1 = a1 * alpha + w * __bfloat162float(v_all[k_off + lane + 32]);
        l_sum = l_sum * alpha + w;
        m_max = new_max;
    }

    if (lane == 0) {
        sm_max[warp] = m_max;
        sm_l[warp] = l_sum;
    }
    sm_acc[warp][lane] = a0;
    sm_acc[warp][lane + 32] = a1;
    __syncthreads();

    if (warp == 0) {
        float g_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) g_max = fmaxf(g_max, sm_max[w]);
        float g_l = 0.0f, g_a0 = 0.0f, g_a1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                const float sc = __expf(sm_max[w] - g_max);
                g_l += sm_l[w] * sc;
                g_a0 += sm_acc[w][lane] * sc;
                g_a1 += sm_acc[w][lane + 32] * sc;
            }
        }
        const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        const int64_t out_off = int64_t(g_start + q_idx) * 2048 + head * 64;
        attended_all[out_off + lane] = __float2bfloat16_rn(g_a0 * inv_l);
        attended_all[out_off + lane + 32] = __float2bfloat16_rn(g_a1 * inv_l);
    }
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
struct Sm120Scratch {
    Tensor out_bf16;
    int64_t out_bf16_elems = 0;
    Tensor x_fp4;
    int64_t x_fp4_bytes = 0;
    Tensor x_scales;
    int64_t x_scales_bytes = 0;
    Tensor x_bf16;
    int64_t x_bf16_elems = 0;
    Tensor scalars; // [0]=alpha, [1]=beta(0)
    Tensor alpha_pool; // cached unique device alpha floats to eliminate per-GEMM 1-thread launches
    std::unordered_map<uint32_t, int> alpha_slots;
    int alpha_count = 0;
};
thread_local Sm120Scratch sm120_ws;

template <typename InT, bool UseH16>
__global__ void smooth_quantize_nvfp4_swizzled_kernel(
    const InT* __restrict__ input,
    const __nv_bfloat16* __restrict__ inv_smooth,
    uint8_t* __restrict__ x_fp4,
    uint8_t* __restrict__ x_scales,
    __nv_bfloat16* __restrict__ x_bf16_out,
    int M, int m_pad, int K, float inv_act_gscale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int blocks = K >> 4;
    if (row >= M) {
        zero_nvfp4_pad_row(row, m_pad, blocks, tid, x_fp4, x_scales);
        return;
    }
    const int groups = K >> 8;
    const InT* src = input + int64_t(row) * K;
    __nv_bfloat16* dst_bf16 = x_bf16_out ? (x_bf16_out + int64_t(row) * K) : nullptr;
    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        float v;
        if constexpr (std::is_same_v<InT, float>) v = src[col];
        else v = __bfloat162float(src[col]);
        if (dst_bf16) dst_bf16[col] = __float2bfloat16(v);
        float r = inv_smooth ? (v * __bfloat162float(inv_smooth[col])) : v;
        if constexpr (UseH16) r = hadamard16_warp(r);
        emit_group256_nvfp4_swizzled_46(r, row, g, tid, blocks, inv_act_gscale, x_fp4, x_scales);
    }
}

template <bool UseH16>
__global__ void rms_modulate_smooth_nvfp4_swizzled_kernel(
    const float* __restrict__ input,
    const float* __restrict__ norm_weight,
    const float* __restrict__ mods,
    const int* __restrict__ indices,
    int mod_offset,
    const __nv_bfloat16* __restrict__ inv_smooth,
    uint8_t* __restrict__ x_fp4,
    uint8_t* __restrict__ x_scales,
    __nv_bfloat16* __restrict__ x_bf16_out,
    int M, int m_pad, int K, float inv_act_gscale) {
    __shared__ float warp_buf[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int blocks = K >> 4;
    if (row >= M) {
        zero_nvfp4_pad_row(row, m_pad, blocks, tid, x_fp4, x_scales);
        return;
    }
    const int groups = K >> 8;
    const float* src = input + int64_t(row) * K;
    const int mod_row = indices[row];
    const float* shift_ptr = mods + (int64_t(mod_row) * 6 + mod_offset) * K;
    const float* scale_ptr = mods + (int64_t(mod_row) * 6 + mod_offset + 1) * K;
    __nv_bfloat16* dst_bf16 = x_bf16_out + int64_t(row) * K;

    float sq = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const float x = src[(g << 8) + tid];
        sq += x * x;
    }
    const float inv_rms = rsqrtf(block_reduce_sum_256(sq, warp_buf, tid) / float(K) + 1e-5f);

    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        const float normed = src[col] * inv_rms * norm_weight[col];
        const float moded = normed * (1.0f + scale_ptr[col]) + shift_ptr[col];
        dst_bf16[col] = __float2bfloat16(moded);
        float r = inv_smooth ? (moded * __bfloat162float(inv_smooth[col])) : moded;
        if constexpr (UseH16) r = hadamard16_warp(r);
        emit_group256_nvfp4_swizzled_46(r, row, g, tid, blocks, inv_act_gscale, x_fp4, x_scales);
    }
}

template <bool UseH16>
__global__ void bf16_swiglu_smooth_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ fc1_bf16,
    const float* __restrict__ fc1_bias,
    const __nv_bfloat16* __restrict__ inv_smooth,
    int M, int m_pad, int K, float inv_act_gscale,
    uint8_t* __restrict__ x_fp4_out,
    uint8_t* __restrict__ x_scales_out,
    __nv_bfloat16* __restrict__ x_bf16_out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int blocks = K >> 4;
    if (row >= M) {
        zero_nvfp4_pad_row(row, m_pad, blocks, tid, x_fp4_out, x_scales_out);
        return;
    }
    const int groups = K >> 8;
    const __nv_bfloat16* gate_ptr = fc1_bf16 + int64_t(row) * (2 * K);
    const __nv_bfloat16* val_ptr = gate_ptr + K;
    __nv_bfloat16* dst_bf16 = x_bf16_out + int64_t(row) * K;
    for (int g = 0; g < groups; ++g) {
        const int col = (g << 8) + tid;
        const float gate = __bfloat162float(gate_ptr[col]) + (fc1_bias ? fc1_bias[col] : 0.0f);
        const float val = __bfloat162float(val_ptr[col]) + (fc1_bias ? fc1_bias[K + col] : 0.0f);
        const float act = (gate / (1.0f + __expf(-gate))) * val;
        dst_bf16[col] = __float2bfloat16(act);
        float r = inv_smooth ? (act * __bfloat162float(inv_smooth[col])) : act;
        if constexpr (UseH16) r = hadamard16_warp(r);
        emit_group256_nvfp4_swizzled_46(r, row, g, tid, blocks, inv_act_gscale, x_fp4_out, x_scales_out);
    }
}

struct Nvfp4LtPlan {
    int m_pad = 0, k = 0, n = 0;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulAlgo_t algo{};
    Nvfp4LtPlan() = default;
    ~Nvfp4LtPlan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op) cublasLtMatmulDescDestroy(op);
    }
    Nvfp4LtPlan(const Nvfp4LtPlan&) = delete;
    Nvfp4LtPlan& operator=(const Nvfp4LtPlan&) = delete;
};
thread_local std::vector<std::unique_ptr<Nvfp4LtPlan>> sm120_plans;

Nvfp4LtPlan& get_sm120_nvfp4_plan(int m_pad, int k, int n,
                                  const void* sample_w, const void* sample_x, void* sample_out,
                                  const void* sample_sa, const void* sample_sb,
                                  const float* alpha_d, const float* beta_d) {
    for (const auto& p : sm120_plans) {
        if (p->m_pad == m_pad && p->k == k && p->n == n) return *p;
    }
    ensure_lt_ws();
    auto plan = std::make_unique<Nvfp4LtPlan>();
    plan->m_pad = m_pad;
    plan->k = k;
    plan->n = n;
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
    auto sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    bool ok =
        cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sample_sa, sizeof(sample_sa)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sample_sb, sizeof(sample_sb)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->la, CUDA_R_4F_E2M1, k, n, k) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->lb, CUDA_R_4F_E2M1, k, m_pad, k) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->lc, CUDA_R_16BF, n, m_pad, n) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceCreate(&plan->pref) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceSetAttribute(plan->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &kLtWsBytes, sizeof(kLtWsBytes)) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t algos[16];
    int count = 0;
    if (ok) {
        ok = cublasLtMatmulAlgoGetHeuristic(int8_lt.get(), plan->op, plan->la, plan->lb,
                                            plan->lc, plan->lc, plan->pref, 16, algos, &count) == CUBLAS_STATUS_SUCCESS && count > 0;
    }
    if (!ok) {
        throw std::runtime_error("cuBLASLt SM120 NVFP4 heuristic failed for " +
            std::to_string(m_pad) + "x" + std::to_string(k) + "x" + std::to_string(n));
    }
    plan->algo = algos[0].algo;
    if (count > 1 && sample_w && sample_x && sample_out) {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        float best_ms = 1e9f;
        for (int a = 0; a < count; ++a) {
            if (cublasLtMatmul(int8_lt.get(), plan->op, alpha_d, sample_w, plan->la, sample_x, plan->lb,
                               beta_d, sample_out, plan->lc, sample_out, plan->lc,
                               &algos[a].algo, int8_ws.lt_ws.data(), kLtWsBytes, nullptr) != CUBLAS_STATUS_SUCCESS)
                continue;
            cudaEventRecord(e0, nullptr);
            for (int it = 0; it < 3; ++it) {
                cublasLtMatmul(int8_lt.get(), plan->op, alpha_d, sample_w, plan->la, sample_x, plan->lb,
                               beta_d, sample_out, plan->lc, sample_out, plan->lc,
                               &algos[a].algo, int8_ws.lt_ws.data(), kLtWsBytes, nullptr);
            }
            cudaEventRecord(e1, nullptr);
            cudaEventSynchronize(e1);
            float ms = 1e9f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best_ms) {
                best_ms = ms;
                plan->algo = algos[a].algo;
            }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    sm120_plans.emplace_back(std::move(plan));
    return *sm120_plans.back();
}
#endif

} // namespace

bool nvfp4_sm120_tc_available() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    static int avail = -1;
    if (avail < 0) {
        // 4-bit E2M1 activation quantization introduces ~9.9% per-layer relative L2 error
        // (vs ~1.2% for 8-bit INT8 activations on sm89_nvfp4_int8_tc), which compounds across
        // 50 DiT blocks into visible overexposure/color drift on weight-only NVFP4 checkpoints.
        // Keep hardware W4A4 opt-in (H3_ENABLE_SM120_NVFP4=1) so default SM120 runs lossless W4A8.
        const char* ena = std::getenv("H3_ENABLE_SM120_NVFP4");
        if (!ena || ena[0] != '1') {
            avail = 0;
        } else {
            int dev = 0, major = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                major >= 12) {
                avail = 1;
            } else {
                avail = 0;
            }
        }
    }
    return avail == 1;
#else
    return false;
#endif
}

Tensor h3_nvfp4_swizzle_weight_scales(const Tensor& block_scales_fp8) {
    if (block_scales_fp8.ndim() != 2 || block_scales_fp8.dtype() != DataType::FP8_E4M3 ||
        block_scales_fp8.backend() != Backend::CUDA)
        throw std::invalid_argument("h3_nvfp4_swizzle_weight_scales expects CUDA FP8_E4M3 [N, K/16]");
    const int n = static_cast<int>(block_scales_fp8.size(0));
    const int num_groups = static_cast<int>(block_scales_fp8.size(1));
    const int n_sc = (n + 127) & ~127;
    const int pad_groups = (num_groups + 3) & ~3;
    Tensor out({int64_t(n_sc) * pad_groups}, DataType::FP8_E4M3, Backend::CUDA);
    const int64_t total = int64_t(n_sc) * pad_groups;
    swizzle_weight_scales_kernel<<<(total + 255) / 256, 256>>>(
        static_cast<const uint8_t*>(block_scales_fp8.data()),
        static_cast<uint8_t*>(out.data()),
        n, n_sc, num_groups, pad_groups);
    cuda_check(cudaGetLastError());
    return out;
}

void h3_convrot_quantize_nvfp4_swizzled(const Tensor& input, Tensor& x_fp4, Tensor& x_scales, float act_gscale) {
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int m_pad = (m + 15) & ~15;
    const int m_scale = (m_pad + 127) & ~127;
    const float inv_gs = 1.0f / act_gscale;
    if (input.dtype() == DataType::FP32) {
        convrot_quantize_nvfp4_swizzled_kernel<float><<<m_scale, 256>>>(
            static_cast<const float*>(input.data()),
            static_cast<uint8_t*>(x_fp4.data()),
            static_cast<uint8_t*>(x_scales.data()),
            m, m_pad, k, inv_gs);
    } else if (input.dtype() == DataType::BF16) {
        convrot_quantize_nvfp4_swizzled_kernel<__nv_bfloat16><<<m_scale, 256>>>(
            static_cast<const __nv_bfloat16*>(input.data()),
            static_cast<uint8_t*>(x_fp4.data()),
            static_cast<uint8_t*>(x_scales.data()),
            m, m_pad, k, inv_gs);
    } else {
        throw std::invalid_argument("h3_convrot_quantize_nvfp4_swizzled expects FP32 or BF16 input");
    }
    cuda_check(cudaGetLastError());
}

void h3_rms_modulate_convrot_nvfp4_swizzled(const Tensor& input, const Tensor& norm_weight,
                                            const Tensor& mods, const Tensor& indices, int mod_offset,
                                            Tensor& x_fp4, Tensor& x_scales, float act_gscale) {
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int m_pad = (m + 15) & ~15;
    const int m_scale = (m_pad + 127) & ~127;
    rms_modulate_convrot_nvfp4_swizzled_kernel<<<m_scale, 256>>>(
        static_cast<const float*>(input.data()),
        static_cast<const float*>(norm_weight.data()),
        static_cast<const float*>(mods.data()),
        static_cast<const int*>(indices.data()),
        mod_offset,
        static_cast<uint8_t*>(x_fp4.data()),
        static_cast<uint8_t*>(x_scales.data()),
        m, m_pad, k, 1.0f / act_gscale);
    cuda_check(cudaGetLastError());
}

const void* h3_nvfp4_gemm_sm120_raw(const Tensor& x_fp4, const Tensor& x_scales, int m,
                                    const Tensor& packed_weight,
                                    const Tensor& swizzled_weight_scales,
                                    float alpha) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const int n = static_cast<int>(packed_weight.size(0));
    const int k = static_cast<int>(packed_weight.size(1)) * 2;
    const int m_pad = (m + 15) & ~15;
    const int64_t out_elems = int64_t(m_pad) * n;
    if (sm120_ws.out_bf16_elems < out_elems) {
        sm120_ws.out_bf16 = Tensor({out_elems}, DataType::BF16, Backend::CUDA);
        sm120_ws.out_bf16_elems = out_elems;
    }
    if (!sm120_ws.scalars.data()) {
        sm120_ws.scalars = Tensor({2}, DataType::FP32, Backend::CUDA);
        cuda_check(cudaMemsetAsync(sm120_ws.scalars.data(), 0, 8, nullptr));
    }
    constexpr int kMaxAlphaSlots = 1024;
    if (!sm120_ws.alpha_pool.data()) {
        sm120_ws.alpha_pool = Tensor({kMaxAlphaSlots}, DataType::FP32, Backend::CUDA);
        sm120_ws.alpha_slots.clear();
        sm120_ws.alpha_count = 0;
    }
    const float* beta_d = static_cast<const float*>(sm120_ws.scalars.data()) + 1;
    uint32_t alpha_bits = 0;
    std::memcpy(&alpha_bits, &alpha, sizeof(alpha_bits));
    float* alpha_d = nullptr;
    auto ait = sm120_ws.alpha_slots.find(alpha_bits);
    if (ait != sm120_ws.alpha_slots.end()) {
        alpha_d = static_cast<float*>(sm120_ws.alpha_pool.data()) + ait->second;
    } else if (sm120_ws.alpha_count < kMaxAlphaSlots) {
        const int slot = sm120_ws.alpha_count++;
        alpha_d = static_cast<float*>(sm120_ws.alpha_pool.data()) + slot;
        cuda_check(cudaMemcpyAsync(alpha_d, &alpha, sizeof(float), cudaMemcpyHostToDevice, nullptr));
        sm120_ws.alpha_slots.emplace(alpha_bits, slot);
    } else {
        alpha_d = static_cast<float*>(sm120_ws.scalars.data());
        set_device_scalar_kernel<<<1, 1>>>(alpha_d, alpha);
    }

    const void* sa_ptr = swizzled_weight_scales.data();
    const void* sb_ptr = x_scales.data();
    Nvfp4LtPlan& plan = get_sm120_nvfp4_plan(
        m_pad, k, n, packed_weight.data(), x_fp4.data(), sm120_ws.out_bf16.data(),
        sa_ptr, sb_ptr, alpha_d, beta_d);
    if (cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa_ptr, sizeof(sa_ptr)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb_ptr, sizeof(sb_ptr)) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLASLt SM120 NVFP4 scale pointer update failed");
    }
    if (cublasLtMatmul(int8_lt.get(), plan.op, alpha_d,
                       packed_weight.data(), plan.la,
                       x_fp4.data(), plan.lb,
                       beta_d, sm120_ws.out_bf16.data(), plan.lc,
                       sm120_ws.out_bf16.data(), plan.lc,
                       &plan.algo, int8_ws.lt_ws.data(), kLtWsBytes, nullptr) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLASLt SM120 NVFP4 GEMM failed");
    }
    return sm120_ws.out_bf16.data();
#else
    (void)x_fp4; (void)x_scales; (void)m; (void)packed_weight; (void)swizzled_weight_scales; (void)alpha;
    throw std::runtime_error("SM120 NVFP4 GEMM requires CUDA 12.8+");
#endif
}

void h3_bf16_gated_residual_inplace(const void* src_bf16, const Tensor& bias,
                                    Tensor& residual, const Tensor& mods,
                                    const Tensor& indices, int mod_offset) {
    const int m = static_cast<int>(residual.size(0));
    const int n = static_cast<int>(residual.size(1));
    dim3 block(128, 1);
    dim3 grid(((n / 4) + 127) / 128, m);
    bf16_gated_residual_kernel<<<grid, block>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        bias.data() ? static_cast<const float*>(bias.data()) : nullptr,
        static_cast<float*>(residual.data()),
        static_cast<const float*>(mods.data()),
        static_cast<const int*>(indices.data()),
        mod_offset, m, n);
    cuda_check(cudaGetLastError());
}

void h3_bf16_prepare_qkv_kvcache(const void* qkv_bf16, const Tensor& bias,
                                 const Tensor& qnorm, const Tensor& knorm,
                                 const Tensor& inv_freq, const Tensor& query_positions,
                                 Tensor& q_rot_out, Tensor& k_out, Tensor& v_out,
                                 int tokens, bool rope_k) {
    bf16_prepare_qkv_kvcache_kernel<<<dim3(tokens, 56), 128>>>(
        static_cast<const __nv_bfloat16*>(qkv_bf16),
        bias.data() ? static_cast<const float*>(bias.data()) : nullptr,
        static_cast<const float*>(qnorm.data()),
        static_cast<const float*>(knorm.data()),
        static_cast<const float*>(inv_freq.data()),
        static_cast<const float*>(query_positions.data()),
        static_cast<__nv_bfloat16*>(q_rot_out.data()),
        static_cast<__nv_fp8_e4m3*>(k_out.data()),
        static_cast<__nv_fp8_e4m3*>(v_out.data()),
        tokens, rope_k);
    cuda_check(cudaGetLastError());
}

void h3_bf16_swiglu_convrot_nvfp4_swizzled(const void* fc1_bf16, const Tensor& fc1_bias,
                                           int m, int inner_k,
                                           Tensor& x_fp4_out, Tensor& x_scales_out, float act_gscale) {
    const int m_pad = (m + 15) & ~15;
    const int m_scale = (m_pad + 127) & ~127;
    bf16_swiglu_convrot_nvfp4_swizzled_kernel<<<m_scale, 256>>>(
        static_cast<const __nv_bfloat16*>(fc1_bf16),
        fc1_bias.data() ? static_cast<const float*>(fc1_bias.data()) : nullptr,
        m, m_pad, inner_k, 1.0f / act_gscale,
        static_cast<uint8_t*>(x_fp4_out.data()),
        static_cast<uint8_t*>(x_scales_out.data()));
    cuda_check(cudaGetLastError());
}

Tensor h3_convrot_linear_nvfp4_sm120_tc(const Tensor& input, const Tensor& packed_weight,
                                        const Tensor& swizzled_weight_scales, float global_scale,
                                        const Tensor& bias) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int n = static_cast<int>(packed_weight.size(0));
    const int m_pad = (m + 15) & ~15;
    const int m_scale = (m_pad + 127) & ~127;
    const int64_t fp4_bytes = int64_t(m_pad) * (k / 2);
    const int64_t sc_bytes = int64_t(m_scale) * (k / 16);
    if (sm120_ws.x_fp4_bytes < fp4_bytes) {
        sm120_ws.x_fp4 = Tensor({fp4_bytes}, DataType::UINT8, Backend::CUDA);
        sm120_ws.x_fp4_bytes = fp4_bytes;
    }
    if (sm120_ws.x_scales_bytes < sc_bytes) {
        sm120_ws.x_scales = Tensor({sc_bytes}, DataType::FP8_E4M3, Backend::CUDA);
        sm120_ws.x_scales_bytes = sc_bytes;
    }
    Tensor x_fp4_v = sm120_ws.x_fp4.slice_first_dim(0, fp4_bytes);
    Tensor x_sc_v = sm120_ws.x_scales.slice_first_dim(0, sc_bytes);
    constexpr float act_gscale = 1.0f / 16.0f;
    h3_convrot_quantize_nvfp4_swizzled(input, x_fp4_v, x_sc_v, act_gscale);
    const void* out_bf16 = h3_nvfp4_gemm_sm120_raw(
        x_fp4_v, x_sc_v, m, packed_weight, swizzled_weight_scales, global_scale * act_gscale);
    Tensor out({m, n}, DataType::FP32, Backend::CUDA);
    dim3 block(128, 1);
    dim3 grid(((n + 3) / 4 + 127) / 128, m);
    bf16_to_fp32_bias_kernel<<<grid, block>>>(
        static_cast<const __nv_bfloat16*>(out_bf16),
        bias.data() ? static_cast<const float*>(bias.data()) : nullptr,
        static_cast<float*>(out.data()), m, n);
    cuda_check(cudaGetLastError());
    return out;
#else
    (void)input; (void)packed_weight; (void)swizzled_weight_scales; (void)global_scale; (void)bias;
    throw std::runtime_error("SM120 NVFP4 linear requires CUDA 12.8+");
#endif
}

bool nvfp4_sm120_hw_supported() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    static int supp = -1;
    if (supp < 0) {
        const char* dis = std::getenv("H3_DISABLE_SM120_NVFP4");
        if (dis && dis[0] == '1') {
            supp = 0;
        } else {
            int dev = 0, major = 0;
            supp = (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    major >= 12) ? 1 : 0;
        }
    }
    return supp == 1;
#else
    return false;
#endif
}

Tensor h3_invert_smooth_scale_bf16(const Tensor& smooth_scale_bf16) {
    if (smooth_scale_bf16.dtype() != DataType::BF16 || smooth_scale_bf16.backend() != Backend::CUDA)
        throw std::invalid_argument("h3_invert_smooth_scale_bf16 expects CUDA BF16");
    const int n = static_cast<int>(smooth_scale_bf16.numel());
    Tensor out(smooth_scale_bf16.shape(), DataType::BF16, Backend::CUDA);
    invert_bf16_kernel<<<(n + 255) / 256, 256>>>(
        static_cast<const __nv_bfloat16*>(smooth_scale_bf16.data()),
        static_cast<__nv_bfloat16*>(out.data()), n);
    cuda_check(cudaGetLastError());
    return out;
}

void h3_smooth_quantize_nvfp4_swizzled(const Tensor& input, const Tensor& inv_smooth_bf16,
                                       Tensor& x_fp4, Tensor& x_scales, float act_gscale,
                                       bool use_h16, Tensor* x_bf16_out) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int m_pad = (m + 15) & ~15;
    const int m_scale = (m_pad + 127) & ~127;
    const float inv_gs = 1.0f / act_gscale;
    const __nv_bfloat16* inv_sm = inv_smooth_bf16.data()
        ? static_cast<const __nv_bfloat16*>(inv_smooth_bf16.data()) : nullptr;
    __nv_bfloat16* x_bf16 = (x_bf16_out && x_bf16_out->data())
        ? static_cast<__nv_bfloat16*>(x_bf16_out->data()) : nullptr;
    if (input.dtype() == DataType::FP32) {
        if (use_h16)
            smooth_quantize_nvfp4_swizzled_kernel<float, true><<<m_scale, 256>>>(
                static_cast<const float*>(input.data()), inv_sm,
                static_cast<uint8_t*>(x_fp4.data()), static_cast<uint8_t*>(x_scales.data()),
                x_bf16, m, m_pad, k, inv_gs);
        else
            smooth_quantize_nvfp4_swizzled_kernel<float, false><<<m_scale, 256>>>(
                static_cast<const float*>(input.data()), inv_sm,
                static_cast<uint8_t*>(x_fp4.data()), static_cast<uint8_t*>(x_scales.data()),
                x_bf16, m, m_pad, k, inv_gs);
    } else if (input.dtype() == DataType::BF16) {
        if (use_h16)
            smooth_quantize_nvfp4_swizzled_kernel<__nv_bfloat16, true><<<m_scale, 256>>>(
                static_cast<const __nv_bfloat16*>(input.data()), inv_sm,
                static_cast<uint8_t*>(x_fp4.data()), static_cast<uint8_t*>(x_scales.data()),
                x_bf16, m, m_pad, k, inv_gs);
        else
            smooth_quantize_nvfp4_swizzled_kernel<__nv_bfloat16, false><<<m_scale, 256>>>(
                static_cast<const __nv_bfloat16*>(input.data()), inv_sm,
                static_cast<uint8_t*>(x_fp4.data()), static_cast<uint8_t*>(x_scales.data()),
                x_bf16, m, m_pad, k, inv_gs);
    } else {
        throw std::invalid_argument("h3_smooth_quantize_nvfp4_swizzled expects FP32 or BF16 input");
    }
    cuda_check(cudaGetLastError());
#else
    (void)input; (void)inv_smooth_bf16; (void)x_fp4; (void)x_scales; (void)act_gscale; (void)use_h16; (void)x_bf16_out;
    throw std::runtime_error("SM120 SVDQuant NVFP4 requires CUDA 12.8+");
#endif
}

void h3_rms_modulate_smooth_nvfp4_swizzled(const Tensor& input, const Tensor& norm_weight,
                                           const Tensor& mods, const Tensor& indices, int mod_offset,
                                           const Tensor& inv_smooth_bf16,
                                           Tensor& x_fp4, Tensor& x_scales, float act_gscale,
                                           bool use_h16, Tensor& x_bf16_out) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int m_pad = (m + 15) & ~15;
    const int m_scale = (m_pad + 127) & ~127;
    const __nv_bfloat16* inv_sm = inv_smooth_bf16.data()
        ? static_cast<const __nv_bfloat16*>(inv_smooth_bf16.data()) : nullptr;
    if (use_h16)
        rms_modulate_smooth_nvfp4_swizzled_kernel<true><<<m_scale, 256>>>(
            static_cast<const float*>(input.data()), static_cast<const float*>(norm_weight.data()),
            static_cast<const float*>(mods.data()), static_cast<const int*>(indices.data()),
            mod_offset, inv_sm,
            static_cast<uint8_t*>(x_fp4.data()), static_cast<uint8_t*>(x_scales.data()),
            static_cast<__nv_bfloat16*>(x_bf16_out.data()), m, m_pad, k, 1.0f / act_gscale);
    else
        rms_modulate_smooth_nvfp4_swizzled_kernel<false><<<m_scale, 256>>>(
            static_cast<const float*>(input.data()), static_cast<const float*>(norm_weight.data()),
            static_cast<const float*>(mods.data()), static_cast<const int*>(indices.data()),
            mod_offset, inv_sm,
            static_cast<uint8_t*>(x_fp4.data()), static_cast<uint8_t*>(x_scales.data()),
            static_cast<__nv_bfloat16*>(x_bf16_out.data()), m, m_pad, k, 1.0f / act_gscale);
    cuda_check(cudaGetLastError());
#else
    (void)input; (void)norm_weight; (void)mods; (void)indices; (void)mod_offset;
    (void)inv_smooth_bf16; (void)x_fp4; (void)x_scales; (void)act_gscale; (void)use_h16; (void)x_bf16_out;
    throw std::runtime_error("SM120 SVDQuant NVFP4 requires CUDA 12.8+");
#endif
}

void h3_bf16_swiglu_smooth_nvfp4_swizzled(const void* fc1_bf16, const Tensor& fc1_bias,
                                          int m, int inner_k,
                                          const Tensor& inv_smooth_bf16,
                                          Tensor& x_fp4_out, Tensor& x_scales_out, float act_gscale,
                                          bool use_h16, Tensor& x_bf16_out) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const int m_pad = (m + 15) & ~15;
    const int m_scale = (m_pad + 127) & ~127;
    const __nv_bfloat16* inv_sm = inv_smooth_bf16.data()
        ? static_cast<const __nv_bfloat16*>(inv_smooth_bf16.data()) : nullptr;
    if (use_h16)
        bf16_swiglu_smooth_nvfp4_swizzled_kernel<true><<<m_scale, 256>>>(
            static_cast<const __nv_bfloat16*>(fc1_bf16),
            fc1_bias.data() ? static_cast<const float*>(fc1_bias.data()) : nullptr,
            inv_sm, m, m_pad, inner_k, 1.0f / act_gscale,
            static_cast<uint8_t*>(x_fp4_out.data()), static_cast<uint8_t*>(x_scales_out.data()),
            static_cast<__nv_bfloat16*>(x_bf16_out.data()));
    else
        bf16_swiglu_smooth_nvfp4_swizzled_kernel<false><<<m_scale, 256>>>(
            static_cast<const __nv_bfloat16*>(fc1_bf16),
            fc1_bias.data() ? static_cast<const float*>(fc1_bias.data()) : nullptr,
            inv_sm, m, m_pad, inner_k, 1.0f / act_gscale,
            static_cast<uint8_t*>(x_fp4_out.data()), static_cast<uint8_t*>(x_scales_out.data()),
            static_cast<__nv_bfloat16*>(x_bf16_out.data()));
    cuda_check(cudaGetLastError());
#else
    (void)fc1_bf16; (void)fc1_bias; (void)m; (void)inner_k; (void)inv_smooth_bf16;
    (void)x_fp4_out; (void)x_scales_out; (void)act_gscale; (void)use_h16; (void)x_bf16_out;
    throw std::runtime_error("SM120 SVDQuant NVFP4 requires CUDA 12.8+");
#endif
}

void h3_nvfp4_add_lora_r32_bf16_inplace(const void* x_bf16, int m,
                                        const Tensor& lora_down_bf16,
                                        const Tensor& lora_up_bf16,
                                        void* out_bf16_raw) {
    if (!lora_down_bf16.data() || !lora_up_bf16.data() || m <= 0) return;
    const int r = static_cast<int>(lora_down_bf16.size(0));
    const int k = static_cast<int>(lora_down_bf16.size(1));
    const int n = static_cast<int>(lora_up_bf16.size(0));
    const int64_t tmp_elems = int64_t(m) * r;
    if (int8_ws.lora_tmp_elems < tmp_elems) {
        int8_ws.lora_tmp = Tensor({tmp_elems}, DataType::BF16, Backend::CUDA);
        int8_ws.lora_tmp_elems = tmp_elems;
    }
    const float one = 1.0f, zero = 0.0f;
    // T [m, r] = X [m, k] @ L_down^T [k, r]  (col-major: T^T [r, m] = L_down [r, k] @ X^T [k, m])
    if (cublasGemmEx(svq_blas.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                     r, m, k, &one,
                     lora_down_bf16.data(), CUDA_R_16BF, k,
                     x_bf16, CUDA_R_16BF, k,
                     &zero, int8_ws.lora_tmp.data(), CUDA_R_16BF, r,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS SVDQuant lora_down GEMM failed");
    }
    // out [m, n] += T [m, r] @ L_up^T [r, n] (col-major: out^T [n, m] += L_up [n, r] @ T^T [r, m])
    if (cublasGemmEx(svq_blas.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                     n, m, r, &one,
                     lora_up_bf16.data(), CUDA_R_16BF, r,
                     int8_ws.lora_tmp.data(), CUDA_R_16BF, r,
                     &one, out_bf16_raw, CUDA_R_16BF, n,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS SVDQuant lora_up GEMM failed");
    }
}

Tensor h3_svdquant_linear_nvfp4_sm120_tc(const Tensor& input,
                                         const Tensor& inv_smooth_bf16,
                                         const Tensor& lora_down_bf16,
                                         const Tensor& lora_up_bf16,
                                         const Tensor& packed_weight,
                                         const Tensor& swizzled_weight_scales,
                                         float global_scale,
                                         const Tensor& bias,
                                         bool use_h16) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int n = static_cast<int>(packed_weight.size(0));
    const int m_pad = (m + 15) & ~15;
    const int m_scale = (m_pad + 127) & ~127;
    const int64_t fp4_bytes = int64_t(m_pad) * (k / 2);
    const int64_t sc_bytes = int64_t(m_scale) * (k / 16);
    const int64_t x_elems = int64_t(m) * k;
    if (sm120_ws.x_fp4_bytes < fp4_bytes) {
        sm120_ws.x_fp4 = Tensor({fp4_bytes}, DataType::UINT8, Backend::CUDA);
        sm120_ws.x_fp4_bytes = fp4_bytes;
    }
    if (sm120_ws.x_scales_bytes < sc_bytes) {
        sm120_ws.x_scales = Tensor({sc_bytes}, DataType::FP8_E4M3, Backend::CUDA);
        sm120_ws.x_scales_bytes = sc_bytes;
    }
    if (input.dtype() != DataType::BF16 && sm120_ws.x_bf16_elems < x_elems) {
        sm120_ws.x_bf16 = Tensor({x_elems}, DataType::BF16, Backend::CUDA);
        sm120_ws.x_bf16_elems = x_elems;
    }
    Tensor x_fp4_v = sm120_ws.x_fp4.slice_first_dim(0, fp4_bytes);
    Tensor x_sc_v = sm120_ws.x_scales.slice_first_dim(0, sc_bytes);
    Tensor x_bf16_v = (input.dtype() == DataType::BF16)
        ? Tensor() : sm120_ws.x_bf16.slice_first_dim(0, x_elems);
    constexpr float act_gscale = 1.0f / 16.0f;
    h3_smooth_quantize_nvfp4_swizzled(
        input, inv_smooth_bf16, x_fp4_v, x_sc_v, act_gscale, use_h16,
        input.dtype() == DataType::BF16 ? nullptr : &x_bf16_v);
    void* out_bf16 = const_cast<void*>(h3_nvfp4_gemm_sm120_raw(
        x_fp4_v, x_sc_v, m, packed_weight, swizzled_weight_scales, global_scale * act_gscale));
    const void* x_for_lora = (input.dtype() == DataType::BF16) ? input.data() : x_bf16_v.data();
    h3_nvfp4_add_lora_r32_bf16_inplace(x_for_lora, m, lora_down_bf16, lora_up_bf16, out_bf16);
    Tensor out({m, n}, DataType::FP32, Backend::CUDA);
    dim3 block(128, 1);
    dim3 grid(((n + 3) / 4 + 127) / 128, m);
    bf16_to_fp32_bias_kernel<<<grid, block>>>(
        static_cast<const __nv_bfloat16*>(out_bf16),
        bias.data() ? static_cast<const float*>(bias.data()) : nullptr,
        static_cast<float*>(out.data()), m, n);
    cuda_check(cudaGetLastError());
    return out;
#else
    (void)input; (void)inv_smooth_bf16; (void)lora_down_bf16; (void)lora_up_bf16;
    (void)packed_weight; (void)swizzled_weight_scales; (void)global_scale; (void)bias; (void)use_h16;
    throw std::runtime_error("SM120 SVDQuant NVFP4 linear requires CUDA 12.8+");
#endif
}

// ============================================================================
// SM 8.0 / SM 8.9 (RTX 4090) SVDQuant-r32 W4A8 INT8 Tensor Core wrappers
// ============================================================================

void h3_smooth_quantize_s8_rowwise(const Tensor& input, const Tensor& inv_smooth_bf16,
                                   Tensor& x_i8, Tensor& x_row_scale,
                                   bool use_h16, Tensor* x_bf16_out) {
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int m_pad = (m + 15) & ~15;
    const size_t smem = size_t(k) * sizeof(__nv_bfloat16);
    const __nv_bfloat16* inv_sm = inv_smooth_bf16.data()
        ? static_cast<const __nv_bfloat16*>(inv_smooth_bf16.data()) : nullptr;
    __nv_bfloat16* x_bf16 = (x_bf16_out && x_bf16_out->data())
        ? static_cast<__nv_bfloat16*>(x_bf16_out->data()) : nullptr;
    if (input.dtype() == DataType::FP32) {
        if (use_h16) {
            if (smem > 48 * 1024)
                cuda_check(cudaFuncSetAttribute(smooth_quantize_s8_rowwise_kernel<float, true>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
            smooth_quantize_s8_rowwise_kernel<float, true><<<m_pad, 256, smem>>>(
                static_cast<const float*>(input.data()), inv_sm,
                static_cast<int8_t*>(x_i8.data()), static_cast<float*>(x_row_scale.data()), x_bf16, m, k);
        } else {
            if (smem > 48 * 1024)
                cuda_check(cudaFuncSetAttribute(smooth_quantize_s8_rowwise_kernel<float, false>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
            smooth_quantize_s8_rowwise_kernel<float, false><<<m_pad, 256, smem>>>(
                static_cast<const float*>(input.data()), inv_sm,
                static_cast<int8_t*>(x_i8.data()), static_cast<float*>(x_row_scale.data()), x_bf16, m, k);
        }
    } else if (input.dtype() == DataType::BF16) {
        if (use_h16) {
            if (smem > 48 * 1024)
                cuda_check(cudaFuncSetAttribute(smooth_quantize_s8_rowwise_kernel<__nv_bfloat16, true>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
            smooth_quantize_s8_rowwise_kernel<__nv_bfloat16, true><<<m_pad, 256, smem>>>(
                static_cast<const __nv_bfloat16*>(input.data()), inv_sm,
                static_cast<int8_t*>(x_i8.data()), static_cast<float*>(x_row_scale.data()), x_bf16, m, k);
        } else {
            if (smem > 48 * 1024)
                cuda_check(cudaFuncSetAttribute(smooth_quantize_s8_rowwise_kernel<__nv_bfloat16, false>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
            smooth_quantize_s8_rowwise_kernel<__nv_bfloat16, false><<<m_pad, 256, smem>>>(
                static_cast<const __nv_bfloat16*>(input.data()), inv_sm,
                static_cast<int8_t*>(x_i8.data()), static_cast<float*>(x_row_scale.data()), x_bf16, m, k);
        }
    } else {
        throw std::invalid_argument("h3_smooth_quantize_s8_rowwise expects FP32 or BF16 input");
    }
    cuda_check(cudaGetLastError());
}

void h3_rms_modulate_smooth_s8_rowwise(const Tensor& input, const Tensor& norm_weight,
                                       const Tensor& mods, const Tensor& indices, int mod_offset,
                                       const Tensor& inv_smooth_bf16,
                                       Tensor& x_i8, Tensor& x_row_scale,
                                       bool use_h16, Tensor& x_bf16_out) {
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int m_pad = (m + 15) & ~15;
    const size_t smem = size_t(k) * sizeof(__nv_bfloat16);
    const __nv_bfloat16* inv_sm = inv_smooth_bf16.data()
        ? static_cast<const __nv_bfloat16*>(inv_smooth_bf16.data()) : nullptr;
    if (use_h16)
        rms_modulate_smooth_s8_rowwise_kernel<true><<<m_pad, 256, smem>>>(
            static_cast<const float*>(input.data()), static_cast<const float*>(norm_weight.data()),
            static_cast<const float*>(mods.data()), static_cast<const int*>(indices.data()),
            mod_offset, inv_sm,
            static_cast<int8_t*>(x_i8.data()), static_cast<float*>(x_row_scale.data()),
            static_cast<__nv_bfloat16*>(x_bf16_out.data()), m, k);
    else
        rms_modulate_smooth_s8_rowwise_kernel<false><<<m_pad, 256, smem>>>(
            static_cast<const float*>(input.data()), static_cast<const float*>(norm_weight.data()),
            static_cast<const float*>(mods.data()), static_cast<const int*>(indices.data()),
            mod_offset, inv_sm,
            static_cast<int8_t*>(x_i8.data()), static_cast<float*>(x_row_scale.data()),
            static_cast<__nv_bfloat16*>(x_bf16_out.data()), m, k);
    cuda_check(cudaGetLastError());
}

void h3_bf16_swiglu_smooth_s8_rowwise(const void* fc1_bf16, const Tensor& fc1_bias,
                                      int m, int inner_k,
                                      const Tensor& inv_smooth_bf16,
                                      Tensor& x_i8_out, Tensor& x_row_scale_out,
                                      bool use_h16, Tensor& x_bf16_out) {
    const int m_pad = (m + 15) & ~15;
    const size_t smem = size_t(inner_k) * sizeof(__nv_bfloat16);
    const __nv_bfloat16* inv_sm = inv_smooth_bf16.data()
        ? static_cast<const __nv_bfloat16*>(inv_smooth_bf16.data()) : nullptr;
    if (use_h16)
        bf16_swiglu_smooth_s8_rowwise_kernel<true><<<m_pad, 256, smem>>>(
            static_cast<const __nv_bfloat16*>(fc1_bf16),
            fc1_bias.data() ? static_cast<const float*>(fc1_bias.data()) : nullptr,
            inv_sm, m, inner_k,
            static_cast<int8_t*>(x_i8_out.data()), static_cast<float*>(x_row_scale_out.data()),
            static_cast<__nv_bfloat16*>(x_bf16_out.data()));
    else
        bf16_swiglu_smooth_s8_rowwise_kernel<false><<<m_pad, 256, smem>>>(
            static_cast<const __nv_bfloat16*>(fc1_bf16),
            fc1_bias.data() ? static_cast<const float*>(fc1_bias.data()) : nullptr,
            inv_sm, m, inner_k,
            static_cast<int8_t*>(x_i8_out.data()), static_cast<float*>(x_row_scale_out.data()),
            static_cast<__nv_bfloat16*>(x_bf16_out.data()));
    cuda_check(cudaGetLastError());
}

void* h3_dequant_i32_to_bf16_raw(const int32_t* src_i32, const Tensor& x_row_scale,
                                 const Tensor& w_row_scale, int m, int n) {
    const int m_pad = (m + 15) & ~15;
    const int64_t out_elems = int64_t(m_pad) * n;
    if (int8_ws.out_bf16_elems < out_elems) {
        int8_ws.out_bf16 = Tensor({out_elems}, DataType::BF16, Backend::CUDA);
        int8_ws.out_bf16_elems = out_elems;
    }
    dim3 grid(((n + 3) / 4 + 255) / 256, m);
    dequant_i32_to_bf16_kernel<<<grid, 256>>>(
        src_i32,
        static_cast<const float*>(x_row_scale.data()),
        static_cast<const float*>(w_row_scale.data()),
        static_cast<__nv_bfloat16*>(int8_ws.out_bf16.data()), m, n);
    cuda_check(cudaGetLastError());
    return int8_ws.out_bf16.data();
}

Tensor h3_svdquant_linear_nvfp4_int8_tc(const Tensor& input,
                                        const Tensor& inv_smooth_bf16,
                                        const Tensor& lora_down_bf16,
                                        const Tensor& lora_up_bf16,
                                        const Tensor& packed_weight,
                                        const Tensor& block_scales_fp8,
                                        float global_scale,
                                        const Tensor& bias,
                                        bool use_h16,
                                        const Tensor* cached_inv_row_max,
                                        const Tensor* cached_w_row_scale) {
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int n = static_cast<int>(packed_weight.size(0));
    const int m_pad = (m + 15) & ~15;
    const int64_t x_elems = int64_t(m_pad) * k;
    if (int8_ws.x_i8_elems < x_elems) {
        int8_ws.x_i8 = Tensor({x_elems}, DataType::INT8, Backend::CUDA);
        int8_ws.x_i8_elems = x_elems;
    }
    if (int8_ws.x_row_scale_elems < m) {
        int8_ws.x_row_scale = Tensor({m}, DataType::FP32, Backend::CUDA);
        int8_ws.x_row_scale_elems = m;
    }
    const int64_t x_bf16_need = int64_t(m) * k;
    if (input.dtype() != DataType::BF16 && int8_ws.x_bf16_elems < x_bf16_need) {
        int8_ws.x_bf16 = Tensor({x_bf16_need}, DataType::BF16, Backend::CUDA);
        int8_ws.x_bf16_elems = x_bf16_need;
    }
    Tensor x_view = int8_ws.x_i8.slice_first_dim(0, x_elems).reshape({m_pad, k});
    Tensor xs_view = int8_ws.x_row_scale.slice_first_dim(0, m);
    Tensor x_bf16_v = (input.dtype() == DataType::BF16)
        ? Tensor() : int8_ws.x_bf16.slice_first_dim(0, x_bf16_need);
    h3_smooth_quantize_s8_rowwise(
        input, inv_smooth_bf16, x_view, xs_view, use_h16,
        input.dtype() == DataType::BF16 ? nullptr : &x_bf16_v);

    const Tensor* inv_rm = cached_inv_row_max;
    const Tensor* w_sc = cached_w_row_scale;
    Tensor inv_v, ws_v;
    if (!inv_rm || !w_sc) {
        if (int8_ws.tmp_n < n) {
            int8_ws.tmp_inv_rm = Tensor({n}, DataType::FP32, Backend::CUDA);
            int8_ws.tmp_w_scale = Tensor({n}, DataType::FP32, Backend::CUDA);
            int8_ws.tmp_n = n;
        }
        inv_v = int8_ws.tmp_inv_rm.slice_first_dim(0, n);
        ws_v = int8_ws.tmp_w_scale.slice_first_dim(0, n);
        h3_nvfp4_prepare_row_scales(block_scales_fp8, global_scale, inv_v, ws_v);
        inv_rm = &inv_v;
        w_sc = &ws_v;
    }
    const int32_t* out_i32 = h3_nvfp4_gemm_int8_raw(x_view, m, packed_weight, block_scales_fp8, *inv_rm);
    void* out_bf16 = h3_dequant_i32_to_bf16_raw(out_i32, xs_view, *w_sc, m, n);
    const void* x_for_lora = (input.dtype() == DataType::BF16) ? input.data() : x_bf16_v.data();
    h3_nvfp4_add_lora_r32_bf16_inplace(x_for_lora, m, lora_down_bf16, lora_up_bf16, out_bf16);
    Tensor out({m, n}, DataType::FP32, Backend::CUDA);
    dim3 block(128, 1);
    dim3 grid(((n + 3) / 4 + 127) / 128, m);
    bf16_to_fp32_bias_kernel<<<grid, block>>>(
        static_cast<const __nv_bfloat16*>(out_bf16),
        bias.data() ? static_cast<const float*>(bias.data()) : nullptr,
        static_cast<float*>(out.data()), m, n);
    cuda_check(cudaGetLastError());
    return out;
}

// ============================================================================
// Sol-H3-VAE (24-layer non-causal shifted-window ViT decoder) GPU wrappers
// ============================================================================

void h3_sol_gather_window_qkv(const Tensor& q_all, const Tensor& k_all, const Tensor& v_all,
                              Tensor& q_win, Tensor& k_win, Tensor& v_win,
                              int H, int W, int count,
                              int t0, int t_len, int y0, int y_len, int x0, int x_len,
                              int b0, int b1, int global_S) {
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    const int n_tokens = static_cast<int>(q_all.size(1));
    const int n_win = t_len * y_len * x_len;
    const int n_glob = (b1 == b0) ? global_S : (2 * global_S);
    const int n_seq = n_win + n_glob;
    dim3 grid((n_seq + 31) / 32, 32);
    sol_gather_window_qkv_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint4*>(q_all.data()),
        static_cast<const uint4*>(k_all.data()),
        static_cast<const uint4*>(v_all.data()),
        static_cast<uint4*>(q_win.data()),
        static_cast<uint4*>(k_win.data()),
        static_cast<uint4*>(v_win.data()),
        n_tokens, H, W, count,
        t0, t_len, y0, y_len, x0, x_len,
        b0, b1, global_S, n_win, n_seq);
    cuda_check(cudaGetLastError());
}

void h3_sol_scatter_window_out(const Tensor& win_out, Tensor& attended_all,
                               int H, int W,
                               int t0, int t_len, int y0, int y_len, int x0, int x_len) {
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    const int n_win = t_len * y_len * x_len;
    sol_scatter_window_out_kernel<<<n_win, 256, 0, stream>>>(
        static_cast<const uint4*>(win_out.data()),
        static_cast<uint4*>(attended_all.data()),
        H, W, t0, y0, y_len, x0, x_len, n_win);
    cuda_check(cudaGetLastError());
}

void h3_sol_global_attn_bf16(const Tensor& q_all, const Tensor& k_all, const Tensor& v_all,
                             Tensor& attended_all,
                             int b_tok_start, int b_tok_count,
                             int g_start, int global_S) {
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    const int n_tokens = static_cast<int>(q_all.size(1));
    dim3 grid(global_S, 32);
    sol_global_attn_bf16_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_all.data()),
        static_cast<const __nv_bfloat16*>(k_all.data()),
        static_cast<const __nv_bfloat16*>(v_all.data()),
        static_cast<__nv_bfloat16*>(attended_all.data()),
        n_tokens, b_tok_start, b_tok_count, g_start, global_S);
    cuda_check(cudaGetLastError());
}

} // namespace h3::cuda
