#include "cuda_ops.h"

#include <cutlass/bfloat16.h>
#include "flash.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace joyai {

namespace {

constexpr float kFp8E4M3Max = 448.0f;

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

inline void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed with cublasStatus=" + std::to_string(int(st)));
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_reduce_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : -1e30f;
    if (wid == 0) v = warp_reduce_max(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float gelu_tanh_f(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

// ============================================================================
// FP8 Raw Post-Scale Epilogues (supports both FP32 and BF16 raw outputs)
// ============================================================================

template <typename RawT>
__device__ __forceinline__ float read_raw(const RawT* ptr, int64_t idx);

template <>
__device__ __forceinline__ float read_raw<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float read_raw<__nv_bfloat16>(const __nv_bfloat16* ptr, int64_t idx) {
    return __bfloat162float(ptr[idx]);
}

template <typename RawT>
__global__ void fp8_postscale_bias_bf16_kernel(
    const RawT* __restrict__ raw,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int M, int N) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(M) * N;
    if (idx >= total) return;
    const int m = static_cast<int>(idx / N);
    const int n = static_cast<int>(idx - int64_t(m) * N);
    float v = read_raw(raw, idx) * x_scale[m] * w_scale[n];
    if (bias) v += __bfloat162float(bias[n]);
    out[idx] = __float2bfloat16(v);
}

template <typename RawT>
__global__ void fp8_postscale_bias_add_gate_bf16_kernel(
    const RawT* __restrict__ raw,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ residual,
    int M, int N) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(M) * N;
    if (idx >= total) return;
    const int m = static_cast<int>(idx / N);
    const int n = static_cast<int>(idx - int64_t(m) * N);
    float v = read_raw(raw, idx) * x_scale[m] * w_scale[n];
    if (bias) v += __bfloat162float(bias[n]);
    float r = __bfloat162float(residual[idx]) + v * __bfloat162float(gate[n]);
    residual[idx] = __float2bfloat16(r);
}

// 1 block per row m in [0, M_pad): computes gelu_tanh(raw*sx*sw + bias), row amax, and quantizes to FP8 + scale!
template <typename RawT>
__global__ void fp8_postscale_bias_gelu_quant_kernel(
    const RawT* __restrict__ raw,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    __nv_fp8_e4m3* __restrict__ q_out,
    float* __restrict__ scale_out,
    int M, int M_pad, int N) {
    const int m = blockIdx.x;
    if (m >= M_pad) return;
    if (m >= M) {
        if (threadIdx.x == 0) scale_out[m] = 1.0f / kFp8E4M3Max;
        for (int n = threadIdx.x; n < N; n += blockDim.x) {
            q_out[int64_t(m) * N + n] = __nv_fp8_e4m3(0.0f);
        }
        return;
    }

    __shared__ float smem[32];
    const float sx = x_scale[m];
    const int64_t base = int64_t(m) * N;
    float local_max = 0.0f;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float v = read_raw(raw, base + n) * sx * w_scale[n];
        if (bias) v += __bfloat162float(bias[n]);
        float g = gelu_tanh_f(v);
        local_max = fmaxf(local_max, fabsf(g));
    }
    const float row_max = block_reduce_max(local_max, smem);
    const float s = fmaxf(row_max, 1e-8f) / kFp8E4M3Max;
    const float inv_s = 1.0f / s;
    if (threadIdx.x == 0) scale_out[m] = s;

    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        float v = read_raw(raw, base + n) * sx * w_scale[n];
        if (bias) v += __bfloat162float(bias[n]);
        float g = gelu_tanh_f(v) * inv_s;
        g = fminf(fmaxf(g, -kFp8E4M3Max), kFp8E4M3Max);
        q_out[base + n] = __nv_fp8_e4m3(g);
    }
}

// ============================================================================
// INT4 Group-128 Unpack & Fused GEMV (M==1)
// ============================================================================

// Vectorized unpack: each thread unpacks 4 packed bytes (8 signed int4 weights) in same group-128!
__global__ void unpack_int4_g128_to_bf16_vec4_kernel(
    const uint32_t* __restrict__ packed_u32,
    const __half* __restrict__ scales,
    __nv_bfloat162* __restrict__ out_bf162,
    int64_t num_u32) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_u32) return;
    // 1 u32 = 4 bytes = 8 weights; 1 group = 128 weights = 16 u32
    const uint32_t word = packed_u32[idx];
    const float s = __half2float(scales[idx >> 4]);
    __nv_bfloat162* dst = out_bf162 + idx * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (word >> (i * 8)) & 0xFFu;
        const int lo = static_cast<int>((b & 0x0Fu) ^ 8u) - 8;
        const int hi = static_cast<int>(((b >> 4) & 0x0Fu) ^ 8u) - 8;
        dst[i] = __floats2bfloat162_rn(float(lo) * s, float(hi) * s);
    }
}

// Fused INT4 g128 GEMV for M == 1 (1 warp computes 1 output row N): zero unpack scratch!
__global__ void int4_g128_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ w_packed_u32,
    const __half* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y,
    int N, int K) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= N) return;

    const int n = warp_id;
    const int k_u32 = K >> 3;  // K / 8
    const uint32_t* w_row = w_packed_u32 + int64_t(n) * k_u32;
    const __half* s_row = w_scale + int64_t(n) * (K >> 7);

    float acc = 0.0f;
    for (int u = lane; u < k_u32; u += 32) {
        const uint32_t word = w_row[u];
        const float s = __half2float(s_row[u >> 4]);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + u * 8);
        float local = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t b = (word >> (i * 8)) & 0xFFu;
            const int lo = static_cast<int>((b & 0x0Fu) ^ 8u) - 8;
            const int hi = static_cast<int>(((b >> 4) & 0x0Fu) ^ 8u) - 8;
            const float2 xf = __bfloat1622float2(x2[i]);
            local += xf.x * float(lo) + xf.y * float(hi);
        }
        acc += local * s;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias) acc += __bfloat162float(bias[n]);
        y[n] = __float2bfloat16(acc);
    }
}

struct Fp8Key {
    int M, N, K;
    bool operator==(const Fp8Key& o) const {
        return M == o.M && N == o.N && K == o.K;
    }
};

struct Fp8KeyHash {
    size_t operator()(const Fp8Key& k) const {
        size_t h = static_cast<size_t>(k.M) * 73856093ULL;
        h ^= static_cast<size_t>(k.N) * 19349663ULL;
        h ^= static_cast<size_t>(k.K) * 83492791ULL;
        return h;
    }
};

struct Fp8Plan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool raw_is_fp32 = true;

    ~Fp8Plan() {
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    }
};

}  // namespace

struct BlasContext::Impl {
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 32ULL * 1024ULL * 1024ULL;
    float* d_one = nullptr;

    void* raw_out_buf = nullptr;
    size_t raw_out_bytes = 0;

    __nv_bfloat16* int4_unpack_buf = nullptr;
    size_t int4_unpack_elems = 0;

    std::unordered_map<Fp8Key, Fp8Plan*, Fp8KeyHash> fp8_plans;

    Impl() {
        cublas_check(cublasCreate(&cublas), "cublasCreate");
        cublas_check(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
        cublas_check(cublasLtCreate(&cublas_lt), "cublasLtCreate");
        cuda_check(cudaMalloc(&workspace, workspace_bytes), "cudaMalloc cublasLt workspace");
        cuda_check(cudaMalloc(&d_one, sizeof(float)), "cudaMalloc d_one");
        const float one = 1.0f;
        cuda_check(cudaMemcpy(d_one, &one, sizeof(float), cudaMemcpyHostToDevice), "H2D d_one");
    }

    ~Impl() {
        for (auto& kv : fp8_plans) delete kv.second;
        if (int4_unpack_buf) cudaFree(int4_unpack_buf);
        if (raw_out_buf) cudaFree(raw_out_buf);
        if (d_one) cudaFree(d_one);
        if (workspace) cudaFree(workspace);
        if (cublas_lt) cublasLtDestroy(cublas_lt);
        if (cublas) cublasDestroy(cublas);
    }

    void ensure_raw_out(size_t bytes) {
        if (bytes <= raw_out_bytes && raw_out_buf) return;
        if (raw_out_buf) cudaFree(raw_out_buf);
        cuda_check(cudaMalloc(&raw_out_buf, bytes), "cudaMalloc raw_out_buf");
        raw_out_bytes = bytes;
    }

    void ensure_int4_unpack(size_t elems) {
        if (elems <= int4_unpack_elems && int4_unpack_buf) return;
        if (int4_unpack_buf) cudaFree(int4_unpack_buf);
        cuda_check(cudaMalloc(&int4_unpack_buf, elems * sizeof(__nv_bfloat16)), "cudaMalloc int4_unpack_buf");
        int4_unpack_elems = elems;
    }

    Fp8Plan* get_or_create_plan(int M_pad, int N, int K) {
        Fp8Key key{M_pad, N, K};
        auto it = fp8_plans.find(key);
        if (it != fp8_plans.end()) return it->second;

        auto* plan = new Fp8Plan();
        cublas_check(cublasLtMatrixLayoutCreate(&plan->a_desc, CUDA_R_8F_E4M3, K, N, K), "Layout A");
        cublas_check(cublasLtMatrixLayoutCreate(&plan->b_desc, CUDA_R_8F_E4M3, K, M_pad, K), "Layout B");

        cublasLtMatmulPreference_t pref = nullptr;
        cublas_check(cublasLtMatmulPreferenceCreate(&pref), "PrefCreate");
        cublas_check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                          &workspace_bytes, sizeof(workspace_bytes)), "PrefWS");

        struct Attempt {
            cudaDataType_t out_type;
            int8_t fast_accum;
        };
        // Prefer FP32 raw output (zero precision loss before row*col scaling), fallback to BF16 raw output if unavailable.
        const Attempt attempts[] = {
            {CUDA_R_32F, 1},
            {CUDA_R_32F, 0},
            {CUDA_R_16BF, 1},
            {CUDA_R_16BF, 0},
        };

        bool found = false;
        for (const auto& att : attempts) {
            cublasLtMatrixLayout_t c_desc = nullptr;
            if (cublasLtMatrixLayoutCreate(&c_desc, att.out_type, N, M_pad, N) != CUBLAS_STATUS_SUCCESS) continue;
            cublasLtMatmulDesc_t desc = nullptr;
            if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
                cublasLtMatrixLayoutDestroy(c_desc);
                continue;
            }
            cublasOperation_t op_t = CUBLAS_OP_T;
            cublasOperation_t op_n = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &att.fast_accum, sizeof(att.fast_accum));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_one, sizeof(d_one));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_one, sizeof(d_one));

            cublasLtMatmulHeuristicResult_t heurs[8]{};
            int returned = 0;
            cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
                cublas_lt, desc, plan->a_desc, plan->b_desc, c_desc, c_desc,
                pref, 8, heurs, &returned);
            if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
                plan->op_desc = desc;
                plan->c_desc = c_desc;
                plan->algo = heurs[0].algo;
                plan->raw_is_fp32 = (att.out_type == CUDA_R_32F);
                found = true;
                break;
            }
            cublasLtMatmulDescDestroy(desc);
            cublasLtMatrixLayoutDestroy(c_desc);
        }
        cublasLtMatmulPreferenceDestroy(pref);

        if (!found) {
            delete plan;
            throw std::runtime_error("cuBLASLt returned no FP8 heuristic for M=" + std::to_string(M_pad) +
                                     " N=" + std::to_string(N) + " K=" + std::to_string(K));
        }
        fp8_plans.emplace(key, plan);
        return plan;
    }

    Fp8Plan* run_fp8_raw(
        const __nv_fp8_e4m3* x_fp8,
        const __nv_fp8_e4m3* w_fp8,
        int M_pad, int N, int K,
        cudaStream_t stream) {
        Fp8Plan* plan = get_or_create_plan(M_pad, N, K);
        const size_t elem_sz = plan->raw_is_fp32 ? sizeof(float) : sizeof(__nv_bfloat16);
        ensure_raw_out(static_cast<size_t>(M_pad) * N * elem_sz);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cublas_check(cublasLtMatmul(
            cublas_lt,
            plan->op_desc,
            &alpha,
            w_fp8, plan->a_desc,
            x_fp8, plan->b_desc,
            &beta,
            raw_out_buf, plan->c_desc,
            raw_out_buf, plan->c_desc,
            &plan->algo,
            workspace,
            workspace_bytes,
            stream), "cublasLtMatmul FP8");
        return plan;
    }
};

BlasContext::BlasContext() : impl_(new Impl()) {}
BlasContext::~BlasContext() { delete impl_; }
cublasHandle_t BlasContext::cublas_handle() const { return impl_->cublas; }
void BlasContext::release_scratch() {
    if (impl_->raw_out_buf) { cudaFree(impl_->raw_out_buf); impl_->raw_out_buf = nullptr; impl_->raw_out_bytes = 0; }
    if (impl_->int4_unpack_buf) { cudaFree(impl_->int4_unpack_buf); impl_->int4_unpack_buf = nullptr; impl_->int4_unpack_elems = 0; }
}

void BlasContext::fp8_gemm_rowcol_bf16(
    const __nv_fp8_e4m3* x_fp8,
    const float* x_scale,
    const __nv_fp8_e4m3* w_fp8,
    const float* w_scale,
    const __nv_bfloat16* bias,
    __nv_bfloat16* y_bf16,
    int M, int M_pad, int N, int K,
    cudaStream_t stream) {
    Fp8Plan* plan = impl_->run_fp8_raw(x_fp8, w_fp8, M_pad, N, K, stream);
    const int64_t total = int64_t(M) * N;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    if (plan->raw_is_fp32) {
        fp8_postscale_bias_bf16_kernel<float><<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(impl_->raw_out_buf), x_scale, w_scale, bias, y_bf16, M, N);
    } else {
        fp8_postscale_bias_bf16_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(impl_->raw_out_buf), x_scale, w_scale, bias, y_bf16, M, N);
    }
    cuda_check(cudaGetLastError(), "fp8_postscale_bias_bf16_kernel");
}

void BlasContext::fp8_gemm_rowcol_gelu_to_fp8(
    const __nv_fp8_e4m3* x_fp8,
    const float* x_scale,
    const __nv_fp8_e4m3* w_fp8,
    const float* w_scale,
    const __nv_bfloat16* bias,
    __nv_fp8_e4m3* y_fp8_out,
    float* y_scale_out,
    int M, int M_pad, int N, int K,
    cudaStream_t stream) {
    Fp8Plan* plan = impl_->run_fp8_raw(x_fp8, w_fp8, M_pad, N, K, stream);
    const int threads = 256;
    if (plan->raw_is_fp32) {
        fp8_postscale_bias_gelu_quant_kernel<float><<<M_pad, threads, 0, stream>>>(
            static_cast<const float*>(impl_->raw_out_buf), x_scale, w_scale, bias, y_fp8_out, y_scale_out, M, M_pad, N);
    } else {
        fp8_postscale_bias_gelu_quant_kernel<__nv_bfloat16><<<M_pad, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(impl_->raw_out_buf), x_scale, w_scale, bias, y_fp8_out, y_scale_out, M, M_pad, N);
    }
    cuda_check(cudaGetLastError(), "fp8_postscale_bias_gelu_quant_kernel");
}

void BlasContext::fp8_gemm_rowcol_add_gate_bf16(
    const __nv_fp8_e4m3* x_fp8,
    const float* x_scale,
    const __nv_fp8_e4m3* w_fp8,
    const float* w_scale,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* gate,
    __nv_bfloat16* residual_io,
    int M, int M_pad, int N, int K,
    cudaStream_t stream) {
    Fp8Plan* plan = impl_->run_fp8_raw(x_fp8, w_fp8, M_pad, N, K, stream);
    const int64_t total = int64_t(M) * N;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    if (plan->raw_is_fp32) {
        fp8_postscale_bias_add_gate_bf16_kernel<float><<<blocks, threads, 0, stream>>>(
            static_cast<const float*>(impl_->raw_out_buf), x_scale, w_scale, bias, gate, residual_io, M, N);
    } else {
        fp8_postscale_bias_add_gate_bf16_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(impl_->raw_out_buf), x_scale, w_scale, bias, gate, residual_io, M, N);
    }
    cuda_check(cudaGetLastError(), "fp8_postscale_bias_add_gate_bf16_kernel");
}

void BlasContext::int4_gemm_bf16(
    const __nv_bfloat16* x,
    const uint8_t* w_packed,
    const __half* w_scale,
    const __nv_bfloat16* bias,
    __nv_bfloat16* y,
    int M, int N, int K,
    cudaStream_t stream) {
    if (M == 1) {
        constexpr int kWarpsPerBlock = 8;
        const int blocks = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
        int4_g128_gemv_bf16_kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
            x,
            reinterpret_cast<const uint32_t*>(w_packed),
            w_scale,
            bias,
            y,
            N, K);
        cuda_check(cudaGetLastError(), "int4_g128_gemv_bf16_kernel");
        return;
    }
    const size_t elems = static_cast<size_t>(N) * K;
    impl_->ensure_int4_unpack(elems);
    const int64_t num_u32 = static_cast<int64_t>(elems) >> 3;
    const int threads = 256;
    const int blocks = static_cast<int>((num_u32 + threads - 1) / threads);
    unpack_int4_g128_to_bf16_vec4_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(w_packed),
        w_scale,
        reinterpret_cast<__nv_bfloat162*>(impl_->int4_unpack_buf),
        num_u32);
    cuda_check(cudaGetLastError(), "unpack_int4_g128_to_bf16_vec4_kernel");
    bf16_gemm(x, impl_->int4_unpack_buf, bias, y, M, N, K, stream);
}

void BlasContext::bf16_gemm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* bias,
    __nv_bfloat16* y,
    int M, int N, int K,
    cudaStream_t stream) {
    cublas_check(cublasSetStream(impl_->cublas, stream), "cublasSetStream");
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublas_check(cublasGemmEx(
        impl_->cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta,
        y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP), "cublasGemmEx BF16");
    if (bias != nullptr) {
        launch_add_bias_bf16(y, bias, M, N, stream);
    }
}

// ============================================================================
// FlashAttention-2 (head_dim=128 BF16, supports non-causal + causal + GQA)
// ============================================================================

void launch_flash_attn_bf16_shd(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    float* lse_buf,
    int S_q, int S_kv, int H, int H_k,
    bool is_causal,
    cudaStream_t stream) {
    constexpr int D = 128;
    const int64_t q_row_stride = static_cast<int64_t>(H) * D;
    const int64_t kv_row_stride = static_cast<int64_t>(H_k) * D;

    Flash_fwd_params p{};
    p.q_ptr = const_cast<__nv_bfloat16*>(q);
    p.k_ptr = const_cast<__nv_bfloat16*>(k);
    p.v_ptr = const_cast<__nv_bfloat16*>(v);
    p.o_ptr = out;
    p.softmax_lse_ptr = lse_buf;

    p.q_batch_stride = static_cast<int64_t>(S_q) * q_row_stride;
    p.k_batch_stride = static_cast<int64_t>(S_kv) * kv_row_stride;
    p.v_batch_stride = static_cast<int64_t>(S_kv) * kv_row_stride;
    p.o_batch_stride = static_cast<int64_t>(S_q) * q_row_stride;

    p.q_row_stride = q_row_stride;
    p.k_row_stride = kv_row_stride;
    p.v_row_stride = kv_row_stride;
    p.o_row_stride = q_row_stride;

    p.q_head_stride = D;
    p.k_head_stride = D;
    p.v_head_stride = D;
    p.o_head_stride = D;

    p.b = 1;
    p.h = H;
    p.h_k = H_k;
    p.h_h_k_ratio = H / H_k;
    p.seqlen_q = S_q;
    p.seqlen_k = S_kv;
    p.seqlen_q_rounded = ((S_q + 127) / 128) * 128;
    p.seqlen_k_rounded = ((S_kv + 127) / 128) * 128;
    p.total_q = S_q;
    p.d = D;
    p.d_rounded = D;

    p.scale_softmax = 1.0f / std::sqrt(float(D));
    p.scale_softmax_log2 = p.scale_softmax * 1.4426950408889634f;
    p.p_dropout = 1.0f;
    p.p_dropout_in_uint8_t = 255;
    p.rp_dropout = 1.0f;
    p.scale_softmax_rp_dropout = p.scale_softmax;
    p.is_bf16 = true;
    p.is_causal = is_causal;
    p.window_size_left = -1;
    p.window_size_right = is_causal ? 0 : -1;
    p.is_seqlens_k_cumulative = true;
    p.num_splits = 1;

    if (is_causal) {
        run_mha_fwd_<cutlass::bfloat16_t, 128, true>(p, stream);
    } else {
        run_mha_fwd_<cutlass::bfloat16_t, 128, false>(p, stream);
    }
    cuda_check(cudaGetLastError(), "run_mha_fwd_ hdim128");
}

// ============================================================================
// Elementwise, Norm, Modulation, Quant, RoPE, Scheduler Kernels
// ============================================================================

namespace {

__global__ void add_bias_bf16_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int M, int N) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(M) * N;
    if (idx >= total) return;
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[idx % N]));
}

__global__ void add_inplace_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int64_t numel) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

__global__ void silu_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t numel) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float v = __bfloat162float(x[idx]);
    x[idx] = __float2bfloat16(v / (1.0f + expf(-v)));
}

__global__ void gelu_tanh_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t numel) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    x[idx] = __float2bfloat16(gelu_tanh_f(__bfloat162float(x[idx])));
}

__global__ void swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t numel) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float g = __bfloat162float(gate[idx]);
    float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int C, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float smem[32];
    const __nv_bfloat16* row = x + int64_t(m) * C;
    __nv_bfloat16* dst = out + int64_t(m) * C;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = __bfloat162float(row[c]);
        ss += v * v;
    }
    float inv = rsqrtf(block_reduce_sum(ss, smem) / float(C) + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float y = __bfloat162float(__float2bfloat16(__bfloat162float(row[c]) * inv)) * __bfloat162float(w[c]);
        dst[c] = __float2bfloat16(y);
    }
}

__global__ void layernorm_noaffine_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int M, int C, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float smem[32];
    const __nv_bfloat16* row = x + int64_t(m) * C;
    __nv_bfloat16* dst = out + int64_t(m) * C;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += __bfloat162float(row[c]);
    float mean = block_reduce_sum(sum, smem) / float(C);
    float var = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = __bfloat162float(row[c]) - mean;
        var += d * d;
    }
    float inv = rsqrtf(block_reduce_sum(var, smem) / float(C) + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        dst[c] = __float2bfloat16((__bfloat162float(row[c]) - mean) * inv);
    }
}

__global__ void per_token_quant_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_e4m3* __restrict__ q_out,
    float* __restrict__ scale_out,
    int M, int M_pad, int K) {
    const int m = blockIdx.x;
    if (m >= M_pad) return;
    if (m >= M) {
        if (threadIdx.x == 0) scale_out[m] = 1.0f / kFp8E4M3Max;
        for (int k = threadIdx.x; k < K; k += blockDim.x) q_out[int64_t(m) * K + k] = __nv_fp8_e4m3(0.0f);
        return;
    }
    __shared__ float smem[32];
    const __nv_bfloat16* row = x + int64_t(m) * K;
    float local_max = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(row[k])));
    }
    float s = fmaxf(block_reduce_max(local_max, smem), 1e-8f) / kFp8E4M3Max;
    float inv_s = 1.0f / s;
    if (threadIdx.x == 0) scale_out[m] = s;
    __nv_fp8_e4m3* dst = q_out + int64_t(m) * K;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float q = fminf(fmaxf(__bfloat162float(row[k]) * inv_s, -kFp8E4M3Max), kFp8E4M3Max);
        dst[k] = __nv_fp8_e4m3(q);
    }
}

__global__ void fused_ln_mod_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_fp8_e4m3* __restrict__ q_out,
    float* __restrict__ scale_out,
    int M, int M_pad, int C, float eps) {
    const int m = blockIdx.x;
    if (m >= M_pad) return;
    if (m >= M) {
        if (threadIdx.x == 0) scale_out[m] = 1.0f / kFp8E4M3Max;
        for (int c = threadIdx.x; c < C; c += blockDim.x) q_out[int64_t(m) * C + c] = __nv_fp8_e4m3(0.0f);
        return;
    }
    __shared__ float smem[32];
    const __nv_bfloat16* row = x + int64_t(m) * C;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += __bfloat162float(row[c]);
    float mean = block_reduce_sum(sum, smem) / float(C);
    float var = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = __bfloat162float(row[c]) - mean;
        var += d * d;
    }
    float inv = rsqrtf(block_reduce_sum(var, smem) / float(C) + eps);
    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float y = ((__bfloat162float(row[c]) - mean) * inv) * (1.0f + __bfloat162float(scale[c])) + __bfloat162float(shift[c]);
        local_max = fmaxf(local_max, fabsf(y));
    }
    float s = fmaxf(block_reduce_max(local_max, smem), 1e-8f) / kFp8E4M3Max;
    float inv_s = 1.0f / s;
    if (threadIdx.x == 0) scale_out[m] = s;
    __nv_fp8_e4m3* dst = q_out + int64_t(m) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float y = ((__bfloat162float(row[c]) - mean) * inv) * (1.0f + __bfloat162float(scale[c])) + __bfloat162float(shift[c]);
        float q = fminf(fmaxf(y * inv_s, -kFp8E4M3Max), kFp8E4M3Max);
        dst[c] = __nv_fp8_e4m3(q);
    }
}

__global__ void fused_ln_mod_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ shift,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int M, int C, float eps) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ float smem[32];
    const __nv_bfloat16* row = x + int64_t(m) * C;
    __nv_bfloat16* dst = out + int64_t(m) * C;
    float sum = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += __bfloat162float(row[c]);
    float mean = block_reduce_sum(sum, smem) / float(C);
    float var = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float d = __bfloat162float(row[c]) - mean;
        var += d * d;
    }
    float inv = rsqrtf(block_reduce_sum(var, smem) / float(C) + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float y = ((__bfloat162float(row[c]) - mean) * inv) * (1.0f + __bfloat162float(scale[c])) + __bfloat162float(shift[c]);
        dst[c] = __float2bfloat16(y);
    }
}

__global__ void modulate_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ table,
    const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out,
    int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    out[idx] = __float2bfloat16(__bfloat162float(table[idx]) + __bfloat162float(vec[idx]));
}

__global__ void fused_add_gate_bf16_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ gate,
    int M, int C) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(M) * C;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % C);
    float r = __bfloat162float(residual[idx]) + __bfloat162float(y[idx]) * __bfloat162float(gate[c]);
    residual[idx] = __float2bfloat16(r);
}

// 1 block of 64 threads per (s, h): each thread handles a pair (2*tid, 2*tid+1) of D=128!
__global__ void fused_split_qkv_rmsnorm_rope3d_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ kv_save_k,
    __nv_bfloat16* __restrict__ kv_save_v,
    bool save_pre_rope,
    int S, int H, float eps) {
    const int sh = blockIdx.x;
    if (sh >= S * H) return;
    const int s = sh / H;
    const int h = sh - s * H;
    const int p = threadIdx.x;  // 0..63
    const int d0 = p * 2;
    const int d1 = d0 + 1;
    const int64_t C = int64_t(H) * 128;

    const __nv_bfloat16* q_src = qkv + int64_t(s) * 3 * C + int64_t(h) * 128;
    const __nv_bfloat16* k_src = qkv + (int64_t(s) * 3 + 1) * C + int64_t(h) * 128;
    const __nv_bfloat16* v_src = qkv + (int64_t(s) * 3 + 2) * C + int64_t(h) * 128;

    float q0 = __bfloat162float(q_src[d0]);
    float q1 = __bfloat162float(q_src[d1]);
    float k0 = __bfloat162float(k_src[d0]);
    float k1 = __bfloat162float(k_src[d1]);

    __shared__ float sq[2], sk[2];
    const int wid = p >> 5;
    const int lane = p & 31;
    float q_ss = warp_reduce_sum(q0 * q0 + q1 * q1);
    float k_ss = warp_reduce_sum(k0 * k0 + k1 * k1);
    if (lane == 0) {
        sq[wid] = q_ss;
        sk[wid] = k_ss;
    }
    __syncthreads();
    const float q_inv = rsqrtf((sq[0] + sq[1]) * (1.0f / 128.0f) + eps);
    const float k_inv = rsqrtf((sk[0] + sk[1]) * (1.0f / 128.0f) + eps);

    // Match rmsnorm_qk: (xf * inv).to(bf16) * weight
    float qn0 = __bfloat162float(__float2bfloat16(q0 * q_inv)) * __bfloat162float(q_norm_w[d0]);
    float qn1 = __bfloat162float(__float2bfloat16(q1 * q_inv)) * __bfloat162float(q_norm_w[d1]);
    float kn0 = __bfloat162float(__float2bfloat16(k0 * k_inv)) * __bfloat162float(k_norm_w[d0]);
    float kn1 = __bfloat162float(__float2bfloat16(k1 * k_inv)) * __bfloat162float(k_norm_w[d1]);

    const int64_t out_off = int64_t(sh) * 128;
    if (kv_save_k && save_pre_rope) {
        kv_save_k[out_off + d0] = __float2bfloat16(kn0);
        kv_save_k[out_off + d1] = __float2bfloat16(kn1);
    }

    const float c0 = cos_tbl[int64_t(s) * 128 + d0];
    const float s0 = sin_tbl[int64_t(s) * 128 + d0];
    const float c1 = cos_tbl[int64_t(s) * 128 + d1];
    const float s1 = sin_tbl[int64_t(s) * 128 + d1];

    const __nv_bfloat16 qr0 = __float2bfloat16(qn0 * c0 - qn1 * s0);
    const __nv_bfloat16 qr1 = __float2bfloat16(qn1 * c1 + qn0 * s1);
    const __nv_bfloat16 kr0 = __float2bfloat16(kn0 * c0 - kn1 * s0);
    const __nv_bfloat16 kr1 = __float2bfloat16(kn1 * c1 + kn0 * s1);

    q_out[out_off + d0] = qr0;
    q_out[out_off + d1] = qr1;
    k_out[out_off + d0] = kr0;
    k_out[out_off + d1] = kr1;
    v_out[out_off + d0] = v_src[d0];
    v_out[out_off + d1] = v_src[d1];

    if (kv_save_k && !save_pre_rope) {
        kv_save_k[out_off + d0] = kr0;
        kv_save_k[out_off + d1] = kr1;
    }
    if (kv_save_v) {
        kv_save_v[out_off + d0] = v_src[d0];
        kv_save_v[out_off + d1] = v_src[d1];
    }
}

__global__ void fused_split_qkv_rmsnorm_txt_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int S, int H, float eps) {
    const int sh = blockIdx.x;
    if (sh >= S * H) return;
    const int s = sh / H;
    const int h = sh - s * H;
    const int p = threadIdx.x;  // 0..63
    const int d0 = p * 2;
    const int d1 = d0 + 1;
    const int64_t C = int64_t(H) * 128;

    const __nv_bfloat16* q_src = qkv + int64_t(s) * 3 * C + int64_t(h) * 128;
    const __nv_bfloat16* k_src = qkv + (int64_t(s) * 3 + 1) * C + int64_t(h) * 128;
    const __nv_bfloat16* v_src = qkv + (int64_t(s) * 3 + 2) * C + int64_t(h) * 128;

    float q0 = __bfloat162float(q_src[d0]);
    float q1 = __bfloat162float(q_src[d1]);
    float k0 = __bfloat162float(k_src[d0]);
    float k1 = __bfloat162float(k_src[d1]);

    __shared__ float sq[2], sk[2];
    const int wid = p >> 5;
    const int lane = p & 31;
    float q_ss = warp_reduce_sum(q0 * q0 + q1 * q1);
    float k_ss = warp_reduce_sum(k0 * k0 + k1 * k1);
    if (lane == 0) {
        sq[wid] = q_ss;
        sk[wid] = k_ss;
    }
    __syncthreads();
    const float q_inv = rsqrtf((sq[0] + sq[1]) * (1.0f / 128.0f) + eps);
    const float k_inv = rsqrtf((sk[0] + sk[1]) * (1.0f / 128.0f) + eps);

    const int64_t out_off = int64_t(sh) * 128;
    q_out[out_off + d0] = __float2bfloat16(__bfloat162float(__float2bfloat16(q0 * q_inv)) * __bfloat162float(q_norm_w[d0]));
    q_out[out_off + d1] = __float2bfloat16(__bfloat162float(__float2bfloat16(q1 * q_inv)) * __bfloat162float(q_norm_w[d1]));
    k_out[out_off + d0] = __float2bfloat16(__bfloat162float(__float2bfloat16(k0 * k_inv)) * __bfloat162float(k_norm_w[d0]));
    k_out[out_off + d1] = __float2bfloat16(__bfloat162float(__float2bfloat16(k1 * k_inv)) * __bfloat162float(k_norm_w[d1]));
    v_out[out_off + d0] = v_src[d0];
    v_out[out_off + d1] = v_src[d1];
}

__global__ void apply_rope3d_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    __nv_bfloat16* __restrict__ out,
    int S, int H) {
    const int64_t pair_idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total_pairs = int64_t(S) * H * 64;
    if (pair_idx >= total_pairs) return;
    const int p = static_cast<int>(pair_idx & 63);
    const int sh = static_cast<int>(pair_idx >> 6);
    const int s = sh / H;
    const int d0 = p * 2;
    const int d1 = d0 + 1;
    const int64_t off = int64_t(sh) * 128;
    float x0 = __bfloat162float(x[off + d0]);
    float x1 = __bfloat162float(x[off + d1]);
    float c0 = cos_tbl[int64_t(s) * 128 + d0];
    float s0 = sin_tbl[int64_t(s) * 128 + d0];
    float c1 = cos_tbl[int64_t(s) * 128 + d1];
    float s1 = sin_tbl[int64_t(s) * 128 + d1];
    out[off + d0] = __float2bfloat16(x0 * c0 - x1 * s0);
    out[off + d1] = __float2bfloat16(x1 * c1 + x0 * s1);
}

__global__ void sinusoidal_t_emb_kernel(float t, __nv_bfloat16* out_256) {
    const int i = threadIdx.x;
    if (i >= 128) return;
    const float exponent = -logf(10000.0f) * float(i) / 128.0f;
    const float angle = t * expf(exponent);
    out_256[i] = __float2bfloat16(cosf(angle));
    out_256[i + 128] = __float2bfloat16(sinf(angle));
}

__global__ void euler_step_f32_kernel(
    float* __restrict__ lat_f32,
    const __nv_bfloat16* __restrict__ pred_bf16,
    __nv_bfloat16* __restrict__ lat_bf16_out,
    float dt, int64_t numel) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float v = lat_f32[idx] + __bfloat162float(pred_bf16[idx]) * dt;
    lat_f32[idx] = v;
    if (lat_bf16_out) lat_bf16_out[idx] = __float2bfloat16(v);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t numel) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    dst[idx] = __float2bfloat16(src[idx]);
}

__global__ void transpose_2d_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int rows, int cols) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(rows) * cols;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx - int64_t(r) * cols);
    dst[int64_t(c) * rows + r] = src[idx];
}

// Qwen2.5-VL half-split RoPE: x[0..D/2-1], x[D/2..D-1] rotated with cos/sin [S, D/2]
__global__ void qwen_mrope_bf16_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int S, int H_q, int H_k, int D) {
    const int half = D >> 1;
    const int64_t total_q = int64_t(S) * H_q * half;
    const int64_t total_k = int64_t(S) * H_k * half;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_q) {
        const int d = static_cast<int>(idx % half);
        const int sh = static_cast<int>(idx / half);
        const int s = sh / H_q;
        const int64_t off = int64_t(sh) * D;
        const float x0 = __bfloat162float(q[off + d]);
        const float x1 = __bfloat162float(q[off + d + half]);
        const float c = cos_tbl[int64_t(s) * half + d];
        const float sn = sin_tbl[int64_t(s) * half + d];
        q[off + d] = __float2bfloat16(x0 * c - x1 * sn);
        q[off + d + half] = __float2bfloat16(x1 * c + x0 * sn);
    }
    if (idx < total_k) {
        const int d = static_cast<int>(idx % half);
        const int sh = static_cast<int>(idx / half);
        const int s = sh / H_k;
        const int64_t off = int64_t(sh) * D;
        const float x0 = __bfloat162float(k[off + d]);
        const float x1 = __bfloat162float(k[off + d + half]);
        const float c = cos_tbl[int64_t(s) * half + d];
        const float sn = sin_tbl[int64_t(s) * half + d];
        k[off + d] = __float2bfloat16(x0 * c - x1 * sn);
        k[off + d + half] = __float2bfloat16(x1 * c + x0 * sn);
    }
}

__global__ void softmax_f32_to_bf16_kernel(
    const float* __restrict__ scores,
    __nv_bfloat16* __restrict__ probs,
    int rows, int cols, float scale) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem[32];
    const float* row = scores + int64_t(r) * cols;
    __nv_bfloat16* dst = probs + int64_t(r) * cols;
    float mx = -1e30f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        mx = fmaxf(mx, row[c] * scale);
    }
    mx = block_reduce_max(mx, smem);
    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        sum += expf(row[c] * scale - mx);
    }
    float inv = 1.0f / block_reduce_sum(sum, smem);
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        dst[c] = __float2bfloat16(expf(row[c] * scale - mx) * inv);
    }
}

}  // namespace

void launch_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, int M, int N, cudaStream_t stream) {
    const int64_t total = int64_t(M) * N;
    add_bias_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(x, bias, M, N);
    cuda_check(cudaGetLastError(), "add_bias_bf16");
}

void launch_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream) {
    add_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(dst, src, numel);
    cuda_check(cudaGetLastError(), "add_inplace_bf16");
}

void launch_silu_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream) {
    silu_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(x, numel);
    cuda_check(cudaGetLastError(), "silu_inplace_bf16");
}

void launch_gelu_tanh_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream) {
    gelu_tanh_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(x, numel);
    cuda_check(cudaGetLastError(), "gelu_tanh_inplace_bf16");
}

void launch_swiglu_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, int64_t numel, cudaStream_t stream) {
    swiglu_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(gate, up, out, numel);
    cuda_check(cudaGetLastError(), "swiglu_bf16");
}

void launch_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int M, int C, float eps, cudaStream_t stream) {
    rmsnorm_bf16_kernel<<<M, 256, 0, stream>>>(x, w, out, M, C, eps);
    cuda_check(cudaGetLastError(), "rmsnorm_bf16");
}

void launch_layernorm_noaffine_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, int M, int C, float eps, cudaStream_t stream) {
    layernorm_noaffine_bf16_kernel<<<M, 256, 0, stream>>>(x, out, M, C, eps);
    cuda_check(cudaGetLastError(), "layernorm_noaffine_bf16");
}

void launch_per_token_quant_fp8(const __nv_bfloat16* x, __nv_fp8_e4m3* q_out, float* scale_out, int M, int M_pad, int K, cudaStream_t stream) {
    per_token_quant_fp8_kernel<<<M_pad, 256, 0, stream>>>(x, q_out, scale_out, M, M_pad, K);
    cuda_check(cudaGetLastError(), "per_token_quant_fp8");
}

void launch_fused_ln_mod_to_fp8(
    const __nv_bfloat16* x, const __nv_bfloat16* shift, const __nv_bfloat16* scale,
    __nv_fp8_e4m3* q_out, float* scale_out, int M, int M_pad, int C, float eps, cudaStream_t stream) {
    fused_ln_mod_to_fp8_kernel<<<M_pad, 256, 0, stream>>>(x, shift, scale, q_out, scale_out, M, M_pad, C, eps);
    cuda_check(cudaGetLastError(), "fused_ln_mod_to_fp8");
}

void launch_fused_ln_mod_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* shift, const __nv_bfloat16* scale,
    __nv_bfloat16* out, int M, int C, float eps, cudaStream_t stream) {
    fused_ln_mod_bf16_kernel<<<M, 256, 0, stream>>>(x, shift, scale, out, M, C, eps);
    cuda_check(cudaGetLastError(), "fused_ln_mod_bf16");
}

void launch_modulate_add_bf16(const __nv_bfloat16* table, const __nv_bfloat16* vec, __nv_bfloat16* out, int C, cudaStream_t stream) {
    const int total = 6 * C;
    modulate_add_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(table, vec, out, total);
    cuda_check(cudaGetLastError(), "modulate_add_bf16");
}

void launch_fused_add_gate_bf16(__nv_bfloat16* residual, const __nv_bfloat16* y, const __nv_bfloat16* gate, int M, int C, cudaStream_t stream) {
    const int64_t total = int64_t(M) * C;
    fused_add_gate_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(residual, y, gate, M, C);
    cuda_check(cudaGetLastError(), "fused_add_gate_bf16");
}

void launch_fused_split_qkv_rmsnorm_rope3d(
    const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    const float* cos_tbl, const float* sin_tbl,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    __nv_bfloat16* kv_save_k, __nv_bfloat16* kv_save_v,
    bool save_pre_rope, int S, int H, float eps, cudaStream_t stream) {
    fused_split_qkv_rmsnorm_rope3d_kernel<<<S * H, 64, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, cos_tbl, sin_tbl, q_out, k_out, v_out, kv_save_k, kv_save_v, save_pre_rope, S, H, eps);
    cuda_check(cudaGetLastError(), "fused_split_qkv_rmsnorm_rope3d");
}

void launch_fused_split_qkv_rmsnorm_txt(
    const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
    int S, int H, float eps, cudaStream_t stream) {
    fused_split_qkv_rmsnorm_txt_kernel<<<S * H, 64, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, q_out, k_out, v_out, S, H, eps);
    cuda_check(cudaGetLastError(), "fused_split_qkv_rmsnorm_txt");
}

void launch_apply_rope3d_bf16(const __nv_bfloat16* x, const float* cos_tbl, const float* sin_tbl, __nv_bfloat16* out, int S, int H, cudaStream_t stream) {
    const int64_t total_pairs = int64_t(S) * H * 64;
    apply_rope3d_bf16_kernel<<<static_cast<int>((total_pairs + 255) / 256), 256, 0, stream>>>(x, cos_tbl, sin_tbl, out, S, H);
    cuda_check(cudaGetLastError(), "apply_rope3d_bf16");
}

void launch_sinusoidal_t_emb(float timestep, __nv_bfloat16* out_256, cudaStream_t stream) {
    sinusoidal_t_emb_kernel<<<1, 128, 0, stream>>>(timestep, out_256);
    cuda_check(cudaGetLastError(), "sinusoidal_t_emb");
}

void launch_euler_step_f32(float* lat_f32, const __nv_bfloat16* pred_bf16, __nv_bfloat16* lat_bf16_out, float dt, int64_t numel, cudaStream_t stream) {
    euler_step_f32_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(lat_f32, pred_bf16, lat_bf16_out, dt, numel);
    cuda_check(cudaGetLastError(), "euler_step_f32");
}

void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, int64_t numel, cudaStream_t stream) {
    f32_to_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(src, dst, numel);
    cuda_check(cudaGetLastError(), "f32_to_bf16");
}

void launch_transpose_2d_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int rows, int cols, cudaStream_t stream) {
    const int64_t total = int64_t(rows) * cols;
    transpose_2d_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(src, dst, rows, cols);
    cuda_check(cudaGetLastError(), "transpose_2d_bf16");
}

void launch_qwen_mrope_bf16(
    __nv_bfloat16* q, __nv_bfloat16* k,
    const float* cos_tbl, const float* sin_tbl,
    int S, int H_q, int H_k, int D, cudaStream_t stream) {
    const int half = D >> 1;
    const int64_t total = int64_t(S) * std::max(H_q, H_k) * half;
    qwen_mrope_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        q, k, cos_tbl, sin_tbl, S, H_q, H_k, D);
    cuda_check(cudaGetLastError(), "qwen_mrope_bf16");
}

void launch_softmax_f32_to_bf16(const float* scores_f32, __nv_bfloat16* probs_bf16, int rows, int cols, float scale, cudaStream_t stream) {
    softmax_f32_to_bf16_kernel<<<rows, 256, 0, stream>>>(scores_f32, probs_bf16, rows, cols, scale);
    cuda_check(cudaGetLastError(), "softmax_f32_to_bf16");
}

}  // namespace joyai
