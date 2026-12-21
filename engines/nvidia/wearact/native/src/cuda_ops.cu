#include "cuda_ops.h"

#include <cutlass/bfloat16.h>
#include "flash.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

namespace wearact {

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

struct Fp8Key {
    int M, N, K;
    bool has_bias;
    bool operator==(const Fp8Key& o) const {
        return M == o.M && N == o.N && K == o.K && has_bias == o.has_bias;
    }
};

struct Fp8KeyHash {
    size_t operator()(const Fp8Key& k) const {
        size_t h = static_cast<size_t>(k.M) * 73856093ULL;
        h ^= static_cast<size_t>(k.N) * 19349663ULL;
        h ^= static_cast<size_t>(k.K) * 83492791ULL;
        h ^= k.has_bias ? 1ULL : 0ULL;
        return h;
    }
};

struct Fp8Plan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool fused_bias = false;
    bool valid = false;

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
    std::unordered_map<Fp8Key, Fp8Plan*, Fp8KeyHash> fp8_plans;

    Impl() {
        cublas_check(cublasCreate(&cublas), "cublasCreate");
        cublas_check(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
        cublas_check(cublasLtCreate(&cublas_lt), "cublasLtCreate");
        cuda_check(cudaMalloc(&workspace, workspace_bytes), "cudaMalloc cublasLt workspace");
    }

    ~Impl() {
        for (auto& kv : fp8_plans) delete kv.second;
        if (workspace) cudaFree(workspace);
        if (cublas_lt) cublasLtDestroy(cublas_lt);
        if (cublas) cublasDestroy(cublas);
    }

    Fp8Plan* get_or_create_plan(int M_pad, int N, int K, bool has_bias) {
        Fp8Key key{M_pad, N, K, has_bias};
        auto it = fp8_plans.find(key);
        if (it != fp8_plans.end()) return it->second;

        // Column-major view of row-major Y[M_pad, N] = X[M_pad, K] @ W[N, K]^T:
        // A = W stored as col-major [K, N], opA = T -> [N, K]
        // B = X stored as col-major [K, M_pad], opB = N -> [K, M_pad]
        // C/D = Y stored as col-major [N, M_pad]
        // On Ada Lovelace (sm_89, RTX 4090), some cuBLASLt versions / shapes lack a fused
        // CUBLASLT_EPILOGUE_BIAS heuristic for FP8->BF16; automatically fall back to
        // CUBLASLT_EPILOGUE_DEFAULT + separate BF16 bias-add kernel (and FAST_ACCUM=0 if needed).
        struct Attempt {
            int8_t fast_accum;
            bool try_fused_bias;
        };
        const Attempt attempts[] = {
            {1, has_bias},
            {1, false},
            {0, has_bias},
            {0, false},
        };

        auto* plan = new Fp8Plan();
        cublas_check(cublasLtMatrixLayoutCreate(&plan->a_desc, CUDA_R_8F_E4M3, K, N, K), "Layout A");
        cublas_check(cublasLtMatrixLayoutCreate(&plan->b_desc, CUDA_R_8F_E4M3, K, M_pad, K), "Layout B");
        cublas_check(cublasLtMatrixLayoutCreate(&plan->c_desc, CUDA_R_16BF, N, M_pad, N), "Layout C");

        cublasLtMatmulPreference_t pref = nullptr;
        cublas_check(cublasLtMatmulPreferenceCreate(&pref), "PrefCreate");
        cublas_check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                          &workspace_bytes, sizeof(workspace_bytes)), "PrefWS");

        bool found = false;
        for (const auto& att : attempts) {
            if (!has_bias && att.try_fused_bias) continue;
            cublasLtMatmulDesc_t desc = nullptr;
            if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) continue;
            cublasOperation_t op_t = CUBLAS_OP_T;
            cublasOperation_t op_n = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &att.fast_accum, sizeof(att.fast_accum));
            if (att.try_fused_bias) {
                cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
                cudaDataType_t bias_type = CUDA_R_16BF;
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type, sizeof(bias_type));
            }
            cublasLtMatmulHeuristicResult_t heurs[8]{};
            int returned = 0;
            cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
                cublas_lt, desc, plan->a_desc, plan->b_desc, plan->c_desc, plan->c_desc,
                pref, 8, heurs, &returned);
            if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
                plan->op_desc = desc;
                plan->algo = heurs[0].algo;
                plan->fused_bias = att.try_fused_bias;
                plan->valid = true;
                found = true;
                break;
            }
            cublasLtMatmulDescDestroy(desc);
        }
        cublasLtMatmulPreferenceDestroy(pref);

        if (!found) {
            delete plan;
            throw std::runtime_error("cuBLASLt returned no FP8 heuristic for M=" + std::to_string(M_pad) +
                                     " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                                     " (requires Ada sm_89+ / Hopper sm_90+ / Blackwell sm_120+)");
        }
        fp8_plans.emplace(key, plan);
        return plan;
    }
};

BlasContext::BlasContext() : impl_(new Impl()) {}
BlasContext::~BlasContext() { delete impl_; }

void BlasContext::fp8_gemm(
    const __nv_fp8_e4m3* x_fp8,
    const float* x_scale,
    const __nv_fp8_e4m3* w_fp8,
    const float* w_scale,
    const __nv_bfloat16* bias,
    __nv_bfloat16* y_bf16,
    int M_pad,
    int N,
    int K,
    cudaStream_t stream) {
    Fp8Plan* plan = impl_->get_or_create_plan(M_pad, N, K, bias != nullptr);
    cublas_check(cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale, sizeof(w_scale)), "A_SCALE");
    cublas_check(cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale, sizeof(x_scale)), "B_SCALE");
    if (bias != nullptr && plan->fused_bias) {
        cublas_check(cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)), "BIAS_PTR");
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublas_check(cublasLtMatmul(
        impl_->cublas_lt,
        plan->op_desc,
        &alpha,
        w_fp8, plan->a_desc,
        x_fp8, plan->b_desc,
        &beta,
        y_bf16, plan->c_desc,
        y_bf16, plan->c_desc,
        &plan->algo,
        impl_->workspace,
        impl_->workspace_bytes,
        stream), "cublasLtMatmul FP8");
    if (bias != nullptr && !plan->fused_bias) {
        launch_add_bias_bf16(y_bf16, bias, M_pad, N, stream);
    }
}

void BlasContext::bf16_gemm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* bias,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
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
// FlashAttention-2 (head_dim=128 BF16, zero-transpose [S, H, 128] layout)
// ============================================================================

void launch_flash_attn_bf16_shd(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* out,
    float* lse_buf,
    int S_q,
    int S_kv,
    int H,
    cudaStream_t stream) {
    constexpr int D = 128;
    const int64_t row_stride = static_cast<int64_t>(H) * D;
    Flash_fwd_params p{};
    p.q_ptr = const_cast<__nv_bfloat16*>(q);
    p.k_ptr = const_cast<__nv_bfloat16*>(k);
    p.v_ptr = const_cast<__nv_bfloat16*>(v);
    p.o_ptr = out;
    p.softmax_lse_ptr = lse_buf;

    p.q_batch_stride = static_cast<int64_t>(S_q) * row_stride;
    p.k_batch_stride = static_cast<int64_t>(S_kv) * row_stride;
    p.v_batch_stride = static_cast<int64_t>(S_kv) * row_stride;
    p.o_batch_stride = static_cast<int64_t>(S_q) * row_stride;

    p.q_row_stride = row_stride;
    p.k_row_stride = row_stride;
    p.v_row_stride = row_stride;
    p.o_row_stride = row_stride;

    p.q_head_stride = D;
    p.k_head_stride = D;
    p.v_head_stride = D;
    p.o_head_stride = D;

    p.b = 1;
    p.h = H;
    p.h_k = H;
    p.h_h_k_ratio = 1;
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
    p.is_causal = false;
    p.window_size_left = -1;
    p.window_size_right = -1;
    p.is_seqlens_k_cumulative = true;
    p.num_splits = 1;

    run_mha_fwd_<cutlass::bfloat16_t, 128, false>(p, stream);
    cuda_check(cudaGetLastError(), "run_mha_fwd_ hdim128");
}

// ============================================================================
// Device Helpers & Custom Fused Kernels
// ============================================================================

namespace {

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
    __syncthreads();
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
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ void atomic_max_pos_float(uint32_t* addr, float val) {
    // For val >= 0.0f, IEEE-754 float32 bits are strictly monotonic as uint32_t!
    const uint32_t bits = __float_as_uint(val);
    atomicMax(addr, bits);
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2 / pi)
    const float c = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k * (x + c * x * x * x)));
}

// --- Patchify & Unpatchify ---

__global__ void patchify_1x2x2_kernel(
    const __nv_bfloat16* __restrict__ latent,  // [F, C, H_lat, W_lat]
    __nv_bfloat16* __restrict__ patches,       // [F * H_p * W_p, C * 4] (inner layout c*4 + q*2 + r)
    int F, int C, int H_lat, int W_lat) {
    const int H_p = H_lat >> 1;
    const int W_p = W_lat >> 1;
    const int tok = blockIdx.x;
    const int f = tok / (H_p * W_p);
    const int rem = tok - f * (H_p * W_p);
    const int hp = rem / W_p;
    const int wp = rem - hp * W_p;
    const int idx = threadIdx.x;
    if (idx >= C * 4) return;
    const int c = idx >> 2;
    const int qr = idx & 3;
    const int q = qr >> 1;
    const int r = qr & 1;
    const int y = (hp << 1) + q;
    const int x = (wp << 1) + r;
    const int64_t src_off = ((static_cast<int64_t>(f) * C + c) * H_lat + y) * W_lat + x;
    patches[static_cast<int64_t>(tok) * (C * 4) + idx] = latent[src_off];
}

__global__ void unpatchify_flow_to_x0_kernel(
    const __nv_bfloat16* __restrict__ head_out,  // [F * H_p * W_p, 4 * C] (inner layout (q*2 + r)*C + c)
    const __nv_bfloat16* __restrict__ xt,        // [F, C, H_lat, W_lat]
    __nv_bfloat16* __restrict__ x0_out,          // [F, C, H_lat, W_lat]
    float sigma_t,
    int F, int C, int H_lat, int W_lat) {
    const int H_p = H_lat >> 1;
    const int W_p = W_lat >> 1;
    const int tok = blockIdx.x;
    const int f = tok / (H_p * W_p);
    const int rem = tok - f * (H_p * W_p);
    const int hp = rem / W_p;
    const int wp = rem - hp * W_p;
    const int idx = threadIdx.x;
    if (idx >= C * 4) return;
    const int qr = idx / C;
    const int c = idx - qr * C;
    const int q = qr >> 1;
    const int r = qr & 1;
    const int y = (hp << 1) + q;
    const int x = (wp << 1) + r;
    const int64_t lat_off = ((static_cast<int64_t>(f) * C + c) * H_lat + y) * W_lat + x;
    const float flow = __bfloat162float(head_out[static_cast<int64_t>(tok) * (C * 4) + idx]);
    const float xv = __bfloat162float(xt[lat_off]);
    x0_out[lat_off] = __float2bfloat16(xv - sigma_t * flow);
}

__global__ void add_noise_kernel(
    const __nv_bfloat16* __restrict__ clean,
    const __nv_bfloat16* __restrict__ noise,
    __nv_bfloat16* __restrict__ out,
    float one_minus_sigma,
    float sigma,
    int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        const float c = __bfloat162float(clean[i]);
        const float n = __bfloat162float(noise[i]);
        out[i] = __float2bfloat16(one_minus_sigma * c + sigma * n);
    }
}

__global__ void add_bias_bf16_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int M, int N) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * N;
    if (i < total) {
        const int col = static_cast<int>(i % N);
        x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(bias[col]));
    }
}

__global__ void silu_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        const float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16(v / (1.0f + expf(-v)));
    }
}

__global__ void gelu_tanh_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        x[i] = __float2bfloat16(gelu_tanh_f32(__bfloat162float(x[i])));
    }
}

// --- Vectorized FP8 Quantize + 16-Align Pad + Scale ---

__global__ void absmax_bf16_vec8_kernel(const __nv_bfloat16* __restrict__ x, uint32_t* __restrict__ amax_u32, int64_t numel) {
    __shared__ float smem[32];
    float local_max = 0.0f;
    const int64_t vec_n = numel >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vec_n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint4 v = x8[i];
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(b[k])));
        }
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void quant_bf16_to_fp8_pad_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ amax_u32,
    __nv_fp8_e4m3* __restrict__ q_out,
    float* __restrict__ scale_out,
    int M, int M_pad, int K) {
    const float amax = fmaxf(__uint_as_float(*amax_u32), 1e-12f);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *scale_out = amax * (1.0f / kFp8E4M3Max);
    }
    const float inv_scale = kFp8E4M3Max / amax;
    const int64_t valid_vec = (static_cast<int64_t>(M) * K) >> 3;
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * K) >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    uint2* q8 = reinterpret_cast<uint2*>(q_out);

    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total_vec;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (i < valid_vec) {
            const uint4 v = x8[i];
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
            __nv_fp8_e4m3 packed[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float val = __bfloat162float(b[k]) * inv_scale;
                val = fminf(fmaxf(val, -kFp8E4M3Max), kFp8E4M3Max);
                packed[k] = __nv_fp8_e4m3(val);
            }
            q8[i] = *reinterpret_cast<const uint2*>(packed);
        } else {
            q8[i] = make_uint2(0u, 0u);
        }
    }
}

// --- Fused LayerNorm(no-affine) + Modulation -> tmp_bf16 + absmax ---

__global__ void fused_ln_mod_absmax_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ e_frame,    // [num_frames, 6, C]
    const __nv_bfloat16* __restrict__ block_mod,  // [6, C]
    __nv_bfloat16* __restrict__ tmp_bf16,
    uint32_t* __restrict__ amax_u32,
    int C, int frame_seqlen, int slot_shift, int slot_scale) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int f = row / frame_seqlen;
    const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * C;
    __nv_bfloat16* o_row = tmp_bf16 + static_cast<int64_t>(row) * C;

    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = __bfloat162float(x_row[c]);
        sum += v;
        sum2 += v * v;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    const __nv_bfloat16* ef_sh = e_frame + (static_cast<int64_t>(f) * 6 + slot_shift) * C;
    const __nv_bfloat16* ef_sc = e_frame + (static_cast<int64_t>(f) * 6 + slot_scale) * C;
    const __nv_bfloat16* bm_sh = block_mod + static_cast<int64_t>(slot_shift) * C;
    const __nv_bfloat16* bm_sc = block_mod + static_cast<int64_t>(slot_scale) * C;

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = __bfloat162float(__float2bfloat16((__bfloat162float(x_row[c]) - mean) * inv_std));
        const float sh = __bfloat162float(ef_sh[c]) + __bfloat162float(bm_sh[c]);
        const float sc = __bfloat162float(ef_sc[c]) + __bfloat162float(bm_sc[c]);
        const float y = xn * (1.0f + sc) + sh;
        o_row[c] = __float2bfloat16(y);
        local_max = fmaxf(local_max, fabsf(y));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

// --- Fused Residual-Gate (x += y * gate) ---

__global__ void fused_res_gate_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ e_frame,
    const __nv_bfloat16* __restrict__ block_mod,
    int C, int frame_seqlen, int slot_gate) {
    const int row = blockIdx.x;
    const int f = row / frame_seqlen;
    __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* y_row = y + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* ef_g = e_frame + (static_cast<int64_t>(f) * 6 + slot_gate) * C;
    const __nv_bfloat16* bm_g = block_mod + static_cast<int64_t>(slot_gate) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float g = __bfloat162float(ef_g[c]) + __bfloat162float(bm_g[c]);
        x_row[c] = __float2bfloat16(__bfloat162float(x_row[c]) + __bfloat162float(y_row[c]) * g);
    }
}

// --- Fused Residual-Gate + Affine LayerNorm3 -> tmp_bf16 + absmax ---

__global__ void fused_res_gate_ln3_absmax_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ e_frame,
    const __nv_bfloat16* __restrict__ block_mod,
    const __nv_bfloat16* __restrict__ norm3_w,
    const __nv_bfloat16* __restrict__ norm3_b,
    __nv_bfloat16* __restrict__ tmp_bf16,
    uint32_t* __restrict__ amax_u32,
    int C, int frame_seqlen, int slot_gate) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int f = row / frame_seqlen;
    __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* y_row = y + static_cast<int64_t>(row) * C;
    __nv_bfloat16* o_row = tmp_bf16 + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* ef_g = e_frame + (static_cast<int64_t>(f) * 6 + slot_gate) * C;
    const __nv_bfloat16* bm_g = block_mod + static_cast<int64_t>(slot_gate) * C;

    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float g = __bfloat162float(ef_g[c]) + __bfloat162float(bm_g[c]);
        const float xv = __bfloat162float(__float2bfloat16(__bfloat162float(x_row[c]) + __bfloat162float(y_row[c]) * g));
        x_row[c] = __float2bfloat16(xv);
        sum += xv;
        sum2 += xv * xv;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = (__bfloat162float(x_row[c]) - mean) * inv_std;
        const float out_v = xn * __bfloat162float(norm3_w[c]) + __bfloat162float(norm3_b[c]);
        o_row[c] = __float2bfloat16(out_v);
        local_max = fmaxf(local_max, fabsf(out_v));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

// --- Fused Plain Residual (x += y) + LayerNorm(no-affine) + Modulation -> tmp_bf16 + absmax ---

__global__ void fused_res_ln_mod_absmax_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ e_frame,
    const __nv_bfloat16* __restrict__ block_mod,
    __nv_bfloat16* __restrict__ tmp_bf16,
    uint32_t* __restrict__ amax_u32,
    int C, int frame_seqlen, int slot_shift, int slot_scale) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int f = row / frame_seqlen;
    __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* y_row = y + static_cast<int64_t>(row) * C;
    __nv_bfloat16* o_row = tmp_bf16 + static_cast<int64_t>(row) * C;

    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xv = __bfloat162float(__float2bfloat16(__bfloat162float(x_row[c]) + __bfloat162float(y_row[c])));
        x_row[c] = __float2bfloat16(xv);
        sum += xv;
        sum2 += xv * xv;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    const __nv_bfloat16* ef_sh = e_frame + (static_cast<int64_t>(f) * 6 + slot_shift) * C;
    const __nv_bfloat16* ef_sc = e_frame + (static_cast<int64_t>(f) * 6 + slot_scale) * C;
    const __nv_bfloat16* bm_sh = block_mod + static_cast<int64_t>(slot_shift) * C;
    const __nv_bfloat16* bm_sc = block_mod + static_cast<int64_t>(slot_scale) * C;

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = __bfloat162float(__float2bfloat16((__bfloat162float(x_row[c]) - mean) * inv_std));
        const float sh = __bfloat162float(ef_sh[c]) + __bfloat162float(bm_sh[c]);
        const float sc = __bfloat162float(ef_sc[c]) + __bfloat162float(bm_sc[c]);
        const float out_v = xn * (1.0f + sc) + sh;
        o_row[c] = __float2bfloat16(out_v);
        local_max = fmaxf(local_max, fabsf(out_v));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

// --- Fused GELU(tanh) in-place + absmax ---

__global__ void fused_gelu_absmax_vec8_kernel(__nv_bfloat16* __restrict__ x, uint32_t* __restrict__ amax_u32, int64_t numel) {
    __shared__ float smem[32];
    float local_max = 0.0f;
    const int64_t vec_n = numel >> 3;
    uint4* x8 = reinterpret_cast<uint4*>(x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vec_n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 v = x8[i];
        __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float g = gelu_tanh_f32(__bfloat162float(b[k]));
            b[k] = __float2bfloat16(g);
            local_max = fmaxf(local_max, fabsf(g));
        }
        x8[i] = v;
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

// --- Fused Split-QKV + Full-C RMSNorm(q, k) + Real-RoPE(q, k) directly into FlashAttn buffers ---

__global__ void fused_split_qkv_rmsnorm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,  // [S, 3*C]
    const __nv_bfloat16* __restrict__ norm_q_w,
    const __nv_bfloat16* __restrict__ norm_k_w,
    const float* __restrict__ cos_tbl,      // [S, 64]
    const float* __restrict__ sin_tbl,      // [S, 64]
    __nv_bfloat16* __restrict__ q_out,      // [S, C]
    __nv_bfloat16* __restrict__ k_attn_tail,// [S, C]
    __nv_bfloat16* __restrict__ v_attn_tail,// [S, C]
    __nv_bfloat16* __restrict__ kv_raw_k,   // optional [S, C]
    __nv_bfloat16* __restrict__ kv_raw_v,   // optional [S, C]
    int C) {
    __shared__ float smem[32];
    const int s = blockIdx.x;
    const __nv_bfloat16* q_in = qkv + static_cast<int64_t>(s) * (3 * C);
    const __nv_bfloat16* k_in = q_in + C;
    const __nv_bfloat16* v_in = k_in + C;

    // 1. Compute full-C RMS for Q and K
    float q_ss = 0.0f;
    float k_ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float qv = __bfloat162float(q_in[c]);
        const float kv = __bfloat162float(k_in[c]);
        q_ss += qv * qv;
        k_ss += kv * kv;
    }
    const float q_rms = rsqrtf(block_reduce_sum(q_ss, smem) / float(C) + 1e-6f);
    const float k_rms = rsqrtf(block_reduce_sum(k_ss, smem) / float(C) + 1e-6f);

    const float* cos_row = cos_tbl + static_cast<int64_t>(s) * 64;
    const float* sin_row = sin_tbl + static_cast<int64_t>(s) * 64;
    __nv_bfloat16* qo = q_out + static_cast<int64_t>(s) * C;
    __nv_bfloat16* ko = k_attn_tail + static_cast<int64_t>(s) * C;
    __nv_bfloat16* vo = v_attn_tail + static_cast<int64_t>(s) * C;
    __nv_bfloat16* kr = kv_raw_k ? (kv_raw_k + static_cast<int64_t>(s) * C) : nullptr;
    __nv_bfloat16* vr = kv_raw_v ? (kv_raw_v + static_cast<int64_t>(s) * C) : nullptr;

    // 2. Process (even, odd) pairs across C/2 = 1536 pairs (each head has 64 pairs)
    const int half_c = C >> 1;
    for (int p = threadIdx.x; p < half_c; p += blockDim.x) {
        const int c0 = p << 1;
        const int c1 = c0 + 1;
        const int pair_in_head = p & 63;
        const float cs = cos_row[pair_in_head];
        const float sn = sin_row[pair_in_head];

        const float q0 = __bfloat162float(q_in[c0]) * q_rms * __bfloat162float(norm_q_w[c0]);
        const float q1 = __bfloat162float(q_in[c1]) * q_rms * __bfloat162float(norm_q_w[c1]);
        qo[c0] = __float2bfloat16(q0 * cs - q1 * sn);
        qo[c1] = __float2bfloat16(q0 * sn + q1 * cs);

        const float k0 = __bfloat162float(k_in[c0]) * k_rms * __bfloat162float(norm_k_w[c0]);
        const float k1 = __bfloat162float(k_in[c1]) * k_rms * __bfloat162float(norm_k_w[c1]);
        if (kr) {
            kr[c0] = __float2bfloat16(k0);
            kr[c1] = __float2bfloat16(k1);
        }
        ko[c0] = __float2bfloat16(k0 * cs - k1 * sn);
        ko[c1] = __float2bfloat16(k0 * sn + k1 * cs);

        const __nv_bfloat16 v0 = v_in[c0];
        const __nv_bfloat16 v1 = v_in[c1];
        vo[c0] = v0;
        vo[c1] = v1;
        if (vr) {
            vr[c0] = v0;
            vr[c1] = v1;
        }
    }
}

__global__ void apply_rope_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,  // [S, H, 128]
    const float* __restrict__ cos_tbl,    // [S, 64]
    const float* __restrict__ sin_tbl,    // [S, 64]
    __nv_bfloat16* __restrict__ out,      // [S, H, 128]
    int H) {
    const int s = blockIdx.x;
    const int h = blockIdx.y;
    const int p = threadIdx.x;  // 0..63
    const int64_t base = (static_cast<int64_t>(s) * H + h) * 128 + (p << 1);
    const float x0 = __bfloat162float(x[base]);
    const float x1 = __bfloat162float(x[base + 1]);
    const float cs = cos_tbl[static_cast<int64_t>(s) * 64 + p];
    const float sn = sin_tbl[static_cast<int64_t>(s) * 64 + p];
    out[base] = __float2bfloat16(x0 * cs - x1 * sn);
    out[base + 1] = __float2bfloat16(x0 * sn + x1 * cs);
}

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int C) {
    __shared__ float smem[32];
    const int s = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(s) * C;
    __nv_bfloat16* orow = out + static_cast<int64_t>(s) * C;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss += v * v;
    }
    const float rms = rsqrtf(block_reduce_sum(ss, smem) / float(C) + 1e-6f);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        orow[c] = __float2bfloat16(__bfloat162float(xr[c]) * rms * __bfloat162float(w[c]));
    }
}

__global__ void head_ln_mod_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ e_head,    // [F, C]
    const __nv_bfloat16* __restrict__ head_mod,  // [2, C]
    __nv_bfloat16* __restrict__ out,
    int C, int frame_seqlen) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int f = row / frame_seqlen;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * C;
    __nv_bfloat16* orow = out + static_cast<int64_t>(row) * C;

    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        sum += v;
        sum2 += v * v;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    const __nv_bfloat16* ef = e_head + static_cast<int64_t>(f) * C;
    const __nv_bfloat16* hm0 = head_mod;
    const __nv_bfloat16* hm1 = head_mod + C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = __bfloat162float(__float2bfloat16((__bfloat162float(xr[c]) - mean) * inv_std));
        const float eh = __bfloat162float(ef[c]);
        const float e0 = __bfloat162float(hm0[c]) + eh;
        const float e1 = __bfloat162float(hm1[c]) + eh;
        orow[c] = __float2bfloat16(xn * (1.0f + e1) + e0);
    }
}

}  // namespace

// ============================================================================
// Public Launchers
// ============================================================================

void launch_patchify_1x2x2(const __nv_bfloat16* latent, __nv_bfloat16* patches, int F, int C, int H_lat, int W_lat, cudaStream_t stream) {
    const int n_tok = F * (H_lat >> 1) * (W_lat >> 1);
    patchify_1x2x2_kernel<<<n_tok, 256, 0, stream>>>(latent, patches, F, C, H_lat, W_lat);
}

void launch_unpatchify_and_flow_to_x0(
    const __nv_bfloat16* head_out, const __nv_bfloat16* xt, __nv_bfloat16* x0_out,
    float sigma_t, int F, int C, int H_lat, int W_lat, cudaStream_t stream) {
    const int n_tok = F * (H_lat >> 1) * (W_lat >> 1);
    unpatchify_flow_to_x0_kernel<<<n_tok, 256, 0, stream>>>(head_out, xt, x0_out, sigma_t, F, C, H_lat, W_lat);
}

void launch_add_noise(const __nv_bfloat16* clean, const __nv_bfloat16* noise, __nv_bfloat16* out, float sigma, int64_t numel, cudaStream_t stream) {
    const int blocks = static_cast<int>((numel + 255) / 256);
    add_noise_kernel<<<blocks, 256, 0, stream>>>(clean, noise, out, 1.0f - sigma, sigma, numel);
}

void launch_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, int M, int N, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(M) * N;
    add_bias_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(x, bias, M, N);
}

void launch_silu_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream) {
    silu_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(x, numel);
}

void launch_gelu_tanh_inplace_bf16(__nv_bfloat16* x, int64_t numel, cudaStream_t stream) {
    gelu_tanh_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(x, numel);
}

void launch_quant_bf16_to_fp8_pad(
    const __nv_bfloat16* x, __nv_fp8_e4m3* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int K, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32_buf, 0, sizeof(uint32_t), stream);
    const int64_t valid_vec = (static_cast<int64_t>(M) * K) >> 3;
    const int red_blocks = std::min<int>(512, static_cast<int>((valid_vec + 255) / 256));
    absmax_bf16_vec8_kernel<<<red_blocks, 256, 0, stream>>>(x, amax_u32_buf, static_cast<int64_t>(M) * K);

    const int64_t total_vec = (static_cast<int64_t>(M_pad) * K) >> 3;
    const int q_blocks = std::min<int>(1024, static_cast<int>((total_vec + 255) / 256));
    quant_bf16_to_fp8_pad_vec8_kernel<<<q_blocks, 256, 0, stream>>>(x, amax_u32_buf, q_out, scale_out, M, M_pad, K);
}

void launch_fused_ln_mod_to_fp8(
    const __nv_bfloat16* x, const __nv_bfloat16* e_frame, const __nv_bfloat16* block_mod,
    __nv_bfloat16* tmp_bf16, __nv_fp8_e4m3* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int frame_seqlen, int slot_shift, int slot_scale, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32_buf, 0, sizeof(uint32_t), stream);
    fused_ln_mod_absmax_kernel<<<M, 256, 0, stream>>>(
        x, e_frame, block_mod, tmp_bf16, amax_u32_buf, C, frame_seqlen, slot_shift, slot_scale);
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    const int q_blocks = std::min<int>(1024, static_cast<int>((total_vec + 255) / 256));
    quant_bf16_to_fp8_pad_vec8_kernel<<<q_blocks, 256, 0, stream>>>(tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_res_gate_bf16(
    __nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* e_frame, const __nv_bfloat16* block_mod,
    int M, int C, int frame_seqlen, int slot_gate, cudaStream_t stream) {
    fused_res_gate_bf16_kernel<<<M, 256, 0, stream>>>(x, y, e_frame, block_mod, C, frame_seqlen, slot_gate);
}

void launch_fused_res_gate_ln3_to_fp8(
    __nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* e_frame, const __nv_bfloat16* block_mod,
    const __nv_bfloat16* norm3_w, const __nv_bfloat16* norm3_b,
    __nv_bfloat16* tmp_bf16, __nv_fp8_e4m3* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int frame_seqlen, int slot_gate, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32_buf, 0, sizeof(uint32_t), stream);
    fused_res_gate_ln3_absmax_kernel<<<M, 256, 0, stream>>>(
        x, y, e_frame, block_mod, norm3_w, norm3_b, tmp_bf16, amax_u32_buf, C, frame_seqlen, slot_gate);
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    const int q_blocks = std::min<int>(1024, static_cast<int>((total_vec + 255) / 256));
    quant_bf16_to_fp8_pad_vec8_kernel<<<q_blocks, 256, 0, stream>>>(tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_res_ln_mod_to_fp8(
    __nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* e_frame, const __nv_bfloat16* block_mod,
    __nv_bfloat16* tmp_bf16, __nv_fp8_e4m3* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int frame_seqlen, int slot_shift, int slot_scale, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32_buf, 0, sizeof(uint32_t), stream);
    fused_res_ln_mod_absmax_kernel<<<M, 256, 0, stream>>>(
        x, y, e_frame, block_mod, tmp_bf16, amax_u32_buf, C, frame_seqlen, slot_shift, slot_scale);
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    const int q_blocks = std::min<int>(1024, static_cast<int>((total_vec + 255) / 256));
    quant_bf16_to_fp8_pad_vec8_kernel<<<q_blocks, 256, 0, stream>>>(tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_gelu_to_fp8(
    __nv_bfloat16* x, __nv_fp8_e4m3* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int K, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32_buf, 0, sizeof(uint32_t), stream);
    const int64_t valid_vec = (static_cast<int64_t>(M) * K) >> 3;
    const int g_blocks = std::min<int>(1024, static_cast<int>((valid_vec + 255) / 256));
    fused_gelu_absmax_vec8_kernel<<<g_blocks, 256, 0, stream>>>(x, amax_u32_buf, static_cast<int64_t>(M) * K);

    const int64_t total_vec = (static_cast<int64_t>(M_pad) * K) >> 3;
    const int q_blocks = std::min<int>(1024, static_cast<int>((total_vec + 255) / 256));
    quant_bf16_to_fp8_pad_vec8_kernel<<<q_blocks, 256, 0, stream>>>(x, amax_u32_buf, q_out, scale_out, M, M_pad, K);
}

void launch_fused_split_qkv_rmsnorm_rope(
    const __nv_bfloat16* qkv, const __nv_bfloat16* norm_q_w, const __nv_bfloat16* norm_k_w,
    const float* cos_tbl, const float* sin_tbl,
    __nv_bfloat16* q_out, __nv_bfloat16* k_attn_tail, __nv_bfloat16* v_attn_tail,
    __nv_bfloat16* kv_raw_k, __nv_bfloat16* kv_raw_v,
    int S, int C, int /*H*/, cudaStream_t stream) {
    fused_split_qkv_rmsnorm_rope_kernel<<<S, 256, 0, stream>>>(
        qkv, norm_q_w, norm_k_w, cos_tbl, sin_tbl, q_out, k_attn_tail, v_attn_tail, kv_raw_k, kv_raw_v, C);
}

void launch_apply_rope_bf16(
    const __nv_bfloat16* x, const float* cos_tbl, const float* sin_tbl, __nv_bfloat16* out,
    int S, int H, cudaStream_t stream) {
    apply_rope_bf16_kernel<<<dim3(S, H), 64, 0, stream>>>(x, cos_tbl, sin_tbl, out, H);
}

void launch_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int S, int C, cudaStream_t stream) {
    rmsnorm_bf16_kernel<<<S, 256, 0, stream>>>(x, w, out, C);
}

void launch_head_ln_mod_bf16(
    const __nv_bfloat16* x, const __nv_bfloat16* e_head, const __nv_bfloat16* head_mod,
    __nv_bfloat16* out, int M, int C, int frame_seqlen, cudaStream_t stream) {
    head_ln_mod_bf16_kernel<<<M, 256, 0, stream>>>(x, e_head, head_mod, out, C, frame_seqlen);
}

}  // namespace wearact
