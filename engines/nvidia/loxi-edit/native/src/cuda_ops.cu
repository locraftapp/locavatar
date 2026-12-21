#include "cuda_ops.h"

#include <cutlass/bfloat16.h>
#include "flash.h"
#include "launchers.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace loxi {

namespace {

constexpr float kFp8E4M3Max = 448.0f;

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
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

    Fp8Plan* get_or_create_plan(
        int M_pad, int N, int K, bool has_bias,
        const void* sample_w, const float* sample_w_scale,
        const void* sample_x, const float* sample_x_scale,
        const void* sample_bias, void* sample_y,
        cudaStream_t stream) {
        Fp8Key key{M_pad, N, K, has_bias};
        auto it = fp8_plans.find(key);
        if (it != fp8_plans.end()) return it->second;

        struct Attempt { int8_t fast_accum; bool try_fused_bias; };
        const Attempt attempts[] = {{1, has_bias}, {1, false}, {0, has_bias}, {0, false}};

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
                                     " N=" + std::to_string(N) + " K=" + std::to_string(K));
        }
        fp8_plans.emplace(key, plan);
        return plan;
    }
};

BlasContext::BlasContext() : impl_(new Impl()) {}
BlasContext::~BlasContext() { delete impl_; }

void BlasContext::fp8_gemm(
    const __nv_fp8_e4m3* x_fp8, const float* x_scale,
    const __nv_fp8_e4m3* w_fp8, const float* w_scale,
    const __nv_bfloat16* bias, __nv_bfloat16* y_bf16,
    int M_pad, int N, int K, cudaStream_t stream) {
    Fp8Plan* plan = impl_->get_or_create_plan(
        M_pad, N, K, bias != nullptr, w_fp8, w_scale, x_fp8, x_scale, bias, y_bf16, stream);
    cublas_check(cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale, sizeof(w_scale)), "A_SCALE");
    cublas_check(cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale, sizeof(x_scale)), "B_SCALE");
    if (bias != nullptr && plan->fused_bias) {
        cublas_check(cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)), "BIAS_PTR");
    }
    const float alpha = 1.0f, beta = 0.0f;
    cublas_check(cublasLtMatmul(
        impl_->cublas_lt, plan->op_desc, &alpha,
        w_fp8, plan->a_desc, x_fp8, plan->b_desc, &beta,
        y_bf16, plan->c_desc, y_bf16, plan->c_desc,
        &plan->algo, impl_->workspace, impl_->workspace_bytes, stream), "cublasLtMatmul FP8");
    if (bias != nullptr && !plan->fused_bias) {
        launch_add_bias_bf16(y_bf16, bias, M_pad, N, stream);
    }
}

void BlasContext::bf16_gemm(
    const __nv_bfloat16* x, const __nv_bfloat16* w, const __nv_bfloat16* bias,
    __nv_bfloat16* y, int M, int N, int K, cudaStream_t stream) {
    cublas_check(cublasSetStream(impl_->cublas, stream), "cublasSetStream");
    const float alpha = 1.0f, beta = 0.0f;
    cublas_check(cublasGemmEx(
        impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        w, CUDA_R_16BF, K, x, CUDA_R_16BF, K, &beta,
        y, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "cublasGemmEx BF16");
    if (bias != nullptr) {
        launch_add_bias_bf16(y, bias, M, N, stream);
    }
}

// ============================================================================
// Attention: FlashAttention-2 BF16 & Pure C++/CUDA SageAttention INT8
// ============================================================================

void launch_flash_attn_bf16_shd(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_bfloat16* out, float* lse_buf,
    int S_q, int S_kv, int H, cudaStream_t stream) {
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

namespace {

__device__ __forceinline__ int sage_inv_perm16(int w) {
    return (w & 1) | (((w >> 3) & 1) << 1) | (((w >> 1) & 1) << 2) | (((w >> 2) & 1) << 3);
}

// 100%-coalesced 128-bit uint4 NHD V -> per-channel absmax across [S_kv, H, 128]
__global__ void quant_v_absmax_nhd_kernel(
    const __nv_bfloat16* __restrict__ v,
    uint32_t* __restrict__ v_amax_u32,
    int S_kv, int H, int num_splits) {
    __shared__ float sm[16][128];
    const int h = blockIdx.x;
    const int split = blockIdx.y;
    const int tx = threadIdx.x;  // 0..15 -> 8 channels (d0 = tx*8)
    const int ty = threadIdx.y;  // 0..15 -> row stride 16
    const int s_start = (S_kv * split) / num_splits;
    const int s_end = (S_kv * (split + 1)) / num_splits;
    const int row_vec8 = H * 16;  // (H * 128) / 8
    const uint4* v8 = reinterpret_cast<const uint4*>(v) + h * 16 + tx;

    float mx[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = s_start + ty; s < s_end; s += 16) {
        const uint4 raw = v8[static_cast<int64_t>(s) * row_vec8];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(b2[k]);
            mx[k * 2] = fmaxf(mx[k * 2], fabsf(f.x));
            mx[k * 2 + 1] = fmaxf(mx[k * 2 + 1], fabsf(f.y));
        }
    }
    const int d0 = tx * 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) sm[ty][d0 + k] = mx[k];
    __syncthreads();

    if (ty == 0) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float m = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) m = fmaxf(m, sm[r][d0 + k]);
            if (m > 0.0f) atomicMax(&v_amax_u32[h * 128 + d0 + k], __float_as_uint(m));
        }
    }
}

// 100%-coalesced 128-bit read + shared-mem MMA inv_perm16 transpose + 128-bit coalesced write!
__global__ void quant_v_pack_nhd_kernel(
    const __nv_bfloat16* __restrict__ v,
    const uint32_t* __restrict__ v_amax_u32,
    int8_t* __restrict__ v8_out,
    float* __restrict__ v_scale_out,
    int S_kv, int padded_kv, int H) {
    __shared__ int8_t tile[128][20];  // padded stride 20 -> zero bank conflicts!
    const int blk16 = blockIdx.x * 16;
    const int h = blockIdx.y;
    const int tx = threadIdx.x;  // 0..15 -> 8 channels
    const int ty = threadIdx.y;  // 0..15 -> 16 tokens in tile
    const int d0 = tx * 8;

    float inv_sc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float am = __uint_as_float(v_amax_u32[h * 128 + d0 + k]);
        const float sc = fmaxf(am * (1.0f / 127.0f), 1e-12f);
        if (blockIdx.x == 0 && ty == 0) v_scale_out[h * 128 + d0 + k] = sc;
        inv_sc[k] = 1.0f / sc;
    }

    const int src = blk16 + ty;
    const int pcol = sage_inv_perm16(ty);
    if (src < S_kv) {
        const uint4 raw = reinterpret_cast<const uint4*>(v + static_cast<int64_t>(src) * (H * 128) + h * 128)[tx];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(b2[k]);
            int q0 = __float2int_rn(f.x * inv_sc[k * 2]);
            int q1 = __float2int_rn(f.y * inv_sc[k * 2 + 1]);
            tile[d0 + k * 2][pcol] = static_cast<int8_t>(max(-128, min(127, q0)));
            tile[d0 + k * 2 + 1][pcol] = static_cast<int8_t>(max(-128, min(127, q1)));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) tile[d0 + k][pcol] = 0;
    }
    __syncthreads();

    const int tid = ty * 16 + tx;  // 0..255
    if (tid < 128) {
        // Pack 16 contiguous int8 bytes into one 128-bit coalesced uint4 write!
        uint4 packed;
        uint32_t* pw = reinterpret_cast<uint32_t*>(&packed);
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(&tile[tid][0]);
        pw[0] = sw[0];
        pw[1] = sw[1];
        pw[2] = sw[2];
        pw[3] = sw[3];
        int8_t* dst = v8_out + static_cast<int64_t>(h * 128 + tid) * padded_kv + blk16;
        *reinterpret_cast<uint4*>(dst) = packed;
    }
}

}  // namespace

void SageWorkspace::free_all() {
    if (q8) cudaFree(q8);
    if (k8) cudaFree(k8);
    if (v8) cudaFree(v8);
    if (q_scale) cudaFree(q_scale);
    if (k_scale) cudaFree(k_scale);
    if (v_scale) cudaFree(v_scale);
    if (v_amax_u32) cudaFree(v_amax_u32);
    if (anchors) cudaFree(anchors);
    q8 = k8 = v8 = nullptr;
    q_scale = k_scale = v_scale = nullptr;
    v_amax_u32 = nullptr;
    anchors = nullptr;
    cap_sq = cap_skv = cap_h = 0;
}

void SageWorkspace::ensure(int H, int max_sq, int max_skv) {
    if (H <= cap_h && max_sq <= cap_sq && max_skv <= cap_skv && q8 != nullptr) return;
    free_all();
    constexpr int D = 128;
    constexpr int cta_k = 128;
    const int pad_skv = ((max_skv + cta_k - 1) / cta_k) * cta_k;
    cuda_check(cudaMalloc(&q8, static_cast<size_t>(H) * max_sq * D), "sage q8");
    cuda_check(cudaMalloc(&k8, static_cast<size_t>(H) * max_skv * D), "sage k8");
    cuda_check(cudaMalloc(&v8, static_cast<size_t>(H) * D * pad_skv), "sage v8");
    cuda_check(cudaMalloc(&q_scale, static_cast<size_t>(H) * ((max_sq + 127) / 128) * 32 * sizeof(float)), "sage q_scale");
    cuda_check(cudaMalloc(&k_scale, static_cast<size_t>(H) * ((max_skv + cta_k - 1) / cta_k) * 4 * sizeof(float)), "sage k_scale");
    cuda_check(cudaMalloc(&v_scale, static_cast<size_t>(H) * D * sizeof(float)), "sage v_scale");
    cuda_check(cudaMalloc(&v_amax_u32, static_cast<size_t>(H) * D * sizeof(uint32_t)), "sage v_amax_u32");
    cuda_check(cudaMalloc(&anchors, static_cast<size_t>(H) * sizeof(int)), "sage anchors");
    cap_h = H;
    cap_sq = max_sq;
    cap_skv = max_skv;
}

void launch_sage_attn_bf16_shd(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_bfloat16* out, SageWorkspace& ws,
    int S_q, int S_kv, int H, cudaStream_t stream) {
    constexpr int D = 128;
    constexpr int cta_k = 128;
    ws.ensure(H, S_q, S_kv);
    const int padded_kv = ((S_kv + cta_k - 1) / cta_k) * cta_k;
    const int64_t row_stride = static_cast<int64_t>(H) * D;
    constexpr int dtype_bf16 = jasna_ltx::sage_attention::kBFloat16;

    // Input Q/K/V are [S, H, 128] (NHD): stride_h = 128, stride_n = H * 128
    jasna_ltx::sage_attention::launch_quant_qk_per_thread_int8(
        q, ws.q8, ws.q_scale,
        k, ws.k8, ws.k_scale,
        1, H, S_q, H, S_kv, D,
        128, 32, cta_k, cta_k,
        static_cast<int64_t>(S_q) * row_stride, D, row_stride,
        static_cast<int64_t>(S_kv) * row_stride, D, row_stride,
        dtype_bf16, ws.anchors, stream);

    // 100%-coalesced NHD V -> INT8 quantization (replaces strided generic quant_v_int8!)
    cudaMemsetAsync(ws.v_amax_u32, 0, static_cast<size_t>(H) * D * sizeof(uint32_t), stream);
    constexpr int kVSplits = 16;
    quant_v_absmax_nhd_kernel<<<dim3(H, kVSplits), dim3(16, 16), 0, stream>>>(v, ws.v_amax_u32, S_kv, H, kVSplits);
    quant_v_pack_nhd_kernel<<<dim3(padded_kv / 16, H), dim3(16, 16), 0, stream>>>(
        v, ws.v_amax_u32, ws.v8, ws.v_scale, S_kv, padded_kv, H);

    // q8 is [H, S_q, 128] (HND), k8 is [H, S_kv, 128] (HND), v8 is [H*128, padded_kv], out is [S_q, H, 128] (NHD)!
    jasna_ltx::sage_attention::launch_sage_attn_kernel(
        ws.q8, ws.k8, ws.v8, out,
        ws.q_scale, ws.k_scale, ws.v_scale,
        nullptr, 0, 0, 0, 0, -1,
        cta_k, 1, S_q, S_kv, H, H, D,
        static_cast<int64_t>(H) * S_q * D, D, static_cast<int64_t>(S_q) * D,
        static_cast<int64_t>(H) * S_kv * D, D, static_cast<int64_t>(S_kv) * D,
        static_cast<int64_t>(H) * D * padded_kv, static_cast<int64_t>(D) * padded_kv, padded_kv,
        static_cast<int64_t>(S_q) * row_stride, static_cast<int>(row_stride), D,
        1.0f / std::sqrt(float(D)), dtype_bf16, stream, nullptr);
    cuda_check(cudaGetLastError(), "launch_sage_attn_bf16_shd");
}

// ============================================================================
// Fused DiT Kernels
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
    const float out = smem[0];
    __syncthreads();
    return out;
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
    __syncthreads();
    return v;
}

__device__ __forceinline__ void atomic_max_pos_float(uint32_t* addr, float val) {
    atomicMax(addr, __float_as_uint(val));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// Input [C, F, H_lat, W_lat] -> patches [F * H_p * W_p, C * 4] (inner layout c*4 + q*2 + r)
__global__ void patchify_1x2x2_cfhw_kernel(
    const __nv_bfloat16* __restrict__ lat, __nv_bfloat16* __restrict__ patches,
    int C, int F, int H_lat, int W_lat) {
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
    const int y = (hp << 1) + (qr >> 1);
    const int x = (wp << 1) + (qr & 1);
    const int64_t src_off = ((static_cast<int64_t>(c) * F + f) * H_lat + y) * W_lat + x;
    patches[static_cast<int64_t>(tok) * (C * 4) + idx] = lat[src_off];
}

// Head out [F * H_p * W_p, 4 * C] (inner layout (q*2 + r)*C + c) -> [C, F, H_lat, W_lat]
__global__ void unpatchify_1x2x2_cfhw_kernel(
    const __nv_bfloat16* __restrict__ head_out, __nv_bfloat16* __restrict__ lat,
    int C, int F, int H_lat, int W_lat) {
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
    const int y = (hp << 1) + (qr >> 1);
    const int x = (wp << 1) + (qr & 1);
    const int64_t dst_off = ((static_cast<int64_t>(c) * F + f) * H_lat + y) * W_lat + x;
    lat[dst_off] = head_out[static_cast<int64_t>(tok) * (C * 4) + idx];
}

__global__ void flow_step_bf16_kernel(
    const __nv_bfloat16* __restrict__ lat,
    const __nv_bfloat16* __restrict__ npred,
    const __nv_bfloat16* __restrict__ eps,
    __nv_bfloat16* __restrict__ out,
    float sigma, float one_minus_next, float sigma_next, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        const float x0 = __bfloat162float(lat[i]) - __bfloat162float(npred[i]) * sigma;
        const float nxt = (sigma_next > 0.0f) ? (one_minus_next * x0 + sigma_next * __bfloat162float(eps[i])) : x0;
        out[i] = __float2bfloat16(nxt);
    }
}

__global__ void add_bias_bf16_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int M, int N) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * N;
    if (i < total) {
        x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(bias[i % N]));
    }
}

__global__ void add_bias_bf16_vec8_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, int M, int N8) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * N8;
    if (i < total) {
        uint4* x8 = reinterpret_cast<uint4*>(x);
        const uint4* b8 = reinterpret_cast<const uint4*>(bias);
        uint4 xv = x8[i];
        const uint4 bv = b8[i % N8];
        __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xv);
        const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(&bv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            xb[k] = __float2bfloat16(__bfloat162float(xb[k]) + __bfloat162float(bb[k]));
        }
        x8[i] = xv;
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
    if (i < numel) x[i] = __float2bfloat16(gelu_tanh_f32(__bfloat162float(x[i])));
}

__global__ void absmax_bf16_vec8_kernel(const __nv_bfloat16* __restrict__ x, uint32_t* __restrict__ amax_u32, int64_t numel) {
    __shared__ float smem[32];
    float local_max = 0.0f;
    const int64_t vec_n = numel >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < vec_n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint4 v = x8[i];
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(__bfloat162float(b[k])));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void quant_bf16_to_fp8_pad_vec8_kernel(
    const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ amax_u32,
    __nv_fp8_e4m3* __restrict__ q_out, float* __restrict__ scale_out,
    int M, int M_pad, int K) {
    const float amax = fmaxf(__uint_as_float(*amax_u32), 1e-12f);
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = amax * (1.0f / kFp8E4M3Max);
    const float inv_scale = kFp8E4M3Max / amax;
    const int64_t valid_vec = (static_cast<int64_t>(M) * K) >> 3;
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * K) >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    uint2* q8 = reinterpret_cast<uint2*>(q_out);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total_vec; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (i < valid_vec) {
            const uint4 v = x8[i];
            const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
            __nv_fp8_e4m3 packed[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float val = fminf(fmaxf(__bfloat162float(b[k]) * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
                packed[k] = __nv_fp8_e4m3(val);
            }
            q8[i] = *reinterpret_cast<const uint2*>(packed);
        } else {
            q8[i] = make_uint2(0u, 0u);
        }
    }
}

// Register-resident 1-pass uint4 (8 BF16/thread, 192 threads = 1536 channels) fast paths!
__global__ void fused_ln_mod_absmax_c1536_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ e6,
    const __nv_bfloat16* __restrict__ block_mod, __nv_bfloat16* __restrict__ tmp_bf16,
    uint32_t* __restrict__ amax_u32, int slot_shift, int slot_scale) {
    __shared__ float smem[8];
    const int row = blockIdx.x;
    const int t = threadIdx.x;  // 0..191 (each handles 8 BF16s)
    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * 1536)[t];
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    float xf[8];
    float sum = 0.0f, sum2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        xf[k] = __bfloat162float(xb[k]);
        sum += xf[k];
        sum2 += xf[k] * xf[k];
    }
    const float mean = block_reduce_sum(sum, smem) * (1.0f / 1536.0f);
    const float var = fmaxf(block_reduce_sum(sum2, smem) * (1.0f / 1536.0f) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    const uint4 esh_v = reinterpret_cast<const uint4*>(e6 + static_cast<int64_t>(slot_shift) * 1536)[t];
    const uint4 esc_v = reinterpret_cast<const uint4*>(e6 + static_cast<int64_t>(slot_scale) * 1536)[t];
    const uint4 bsh_v = reinterpret_cast<const uint4*>(block_mod + static_cast<int64_t>(slot_shift) * 1536)[t];
    const uint4 bsc_v = reinterpret_cast<const uint4*>(block_mod + static_cast<int64_t>(slot_scale) * 1536)[t];
    const __nv_bfloat16* esh = reinterpret_cast<const __nv_bfloat16*>(&esh_v);
    const __nv_bfloat16* esc = reinterpret_cast<const __nv_bfloat16*>(&esc_v);
    const __nv_bfloat16* bsh = reinterpret_cast<const __nv_bfloat16*>(&bsh_v);
    const __nv_bfloat16* bsc = reinterpret_cast<const __nv_bfloat16*>(&bsc_v);

    uint4 ov;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float xn = __bfloat162float(__float2bfloat16((xf[k] - mean) * inv_std));
        const float sh = __bfloat162float(esh[k]) + __bfloat162float(bsh[k]);
        const float sc = __bfloat162float(esc[k]) + __bfloat162float(bsc[k]);
        const float y = xn * (1.0f + sc) + sh;
        ob[k] = __float2bfloat16(y);
        local_max = fmaxf(local_max, fabsf(y));
    }
    reinterpret_cast<uint4*>(tmp_bf16 + static_cast<int64_t>(row) * 1536)[t] = ov;
    const float bmax = block_reduce_max(local_max, smem);
    if (t == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_res_gate_bf16_c1536_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ e6, const __nv_bfloat16* __restrict__ block_mod,
    int slot_gate) {
    const int row = blockIdx.x;
    const int t = threadIdx.x;  // 0..191
    uint4* x_row = reinterpret_cast<uint4*>(x + static_cast<int64_t>(row) * 1536);
    uint4 xv = x_row[t];
    const uint4 yv = reinterpret_cast<const uint4*>(y + static_cast<int64_t>(row) * 1536)[t];
    const uint4 eg_v = reinterpret_cast<const uint4*>(e6 + static_cast<int64_t>(slot_gate) * 1536)[t];
    const uint4 bg_v = reinterpret_cast<const uint4*>(block_mod + static_cast<int64_t>(slot_gate) * 1536)[t];
    __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xv);
    const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(&yv);
    const __nv_bfloat16* eg = reinterpret_cast<const __nv_bfloat16*>(&eg_v);
    const __nv_bfloat16* bg = reinterpret_cast<const __nv_bfloat16*>(&bg_v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float g = __bfloat162float(eg[k]) + __bfloat162float(bg[k]);
        xb[k] = __float2bfloat16(__bfloat162float(xb[k]) + __bfloat162float(yb[k]) * g);
    }
    x_row[t] = xv;
}

__global__ void fused_res_gate_ln3_absmax_c1536_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ e6, const __nv_bfloat16* __restrict__ block_mod,
    const __nv_bfloat16* __restrict__ norm3_w, const __nv_bfloat16* __restrict__ norm3_b,
    __nv_bfloat16* __restrict__ tmp_bf16, uint32_t* __restrict__ amax_u32, int slot_gate) {
    __shared__ float smem[8];
    const int row = blockIdx.x;
    const int t = threadIdx.x;  // 0..191
    uint4* x_row = reinterpret_cast<uint4*>(x + static_cast<int64_t>(row) * 1536);
    uint4 xv = x_row[t];
    const uint4 yv = reinterpret_cast<const uint4*>(y + static_cast<int64_t>(row) * 1536)[t];
    const uint4 eg_v = reinterpret_cast<const uint4*>(e6 + static_cast<int64_t>(slot_gate) * 1536)[t];
    const uint4 bg_v = reinterpret_cast<const uint4*>(block_mod + static_cast<int64_t>(slot_gate) * 1536)[t];
    __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xv);
    const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(&yv);
    const __nv_bfloat16* eg = reinterpret_cast<const __nv_bfloat16*>(&eg_v);
    const __nv_bfloat16* bg = reinterpret_cast<const __nv_bfloat16*>(&bg_v);

    float xf[8];
    float sum = 0.0f, sum2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float g = __bfloat162float(eg[k]) + __bfloat162float(bg[k]);
        const __nv_bfloat16 nb = __float2bfloat16(__bfloat162float(xb[k]) + __bfloat162float(yb[k]) * g);
        xb[k] = nb;
        xf[k] = __bfloat162float(nb);
        sum += xf[k];
        sum2 += xf[k] * xf[k];
    }
    x_row[t] = xv;
    const float mean = block_reduce_sum(sum, smem) * (1.0f / 1536.0f);
    const float var = fmaxf(block_reduce_sum(sum2, smem) * (1.0f / 1536.0f) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    const uint4 nw_v = reinterpret_cast<const uint4*>(norm3_w)[t];
    const uint4 nb_v = reinterpret_cast<const uint4*>(norm3_b)[t];
    const __nv_bfloat16* nw = reinterpret_cast<const __nv_bfloat16*>(&nw_v);
    const __nv_bfloat16* nb = reinterpret_cast<const __nv_bfloat16*>(&nb_v);

    uint4 ov;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v = (xf[k] - mean) * inv_std * __bfloat162float(nw[k]) + __bfloat162float(nb[k]);
        ob[k] = __float2bfloat16(v);
        local_max = fmaxf(local_max, fabsf(v));
    }
    reinterpret_cast<uint4*>(tmp_bf16 + static_cast<int64_t>(row) * 1536)[t] = ov;
    const float bmax = block_reduce_max(local_max, smem);
    if (t == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_res_ln_mod_absmax_c1536_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ e6, const __nv_bfloat16* __restrict__ block_mod,
    __nv_bfloat16* __restrict__ tmp_bf16, uint32_t* __restrict__ amax_u32,
    int slot_shift, int slot_scale) {
    __shared__ float smem[8];
    const int row = blockIdx.x;
    const int t = threadIdx.x;  // 0..191
    uint4* x_row = reinterpret_cast<uint4*>(x + static_cast<int64_t>(row) * 1536);
    uint4 xv = x_row[t];
    const uint4 yv = reinterpret_cast<const uint4*>(y + static_cast<int64_t>(row) * 1536)[t];
    __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xv);
    const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(&yv);

    float xf[8];
    float sum = 0.0f, sum2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const __nv_bfloat16 nb = __float2bfloat16(__bfloat162float(xb[k]) + __bfloat162float(yb[k]));
        xb[k] = nb;
        xf[k] = __bfloat162float(nb);
        sum += xf[k];
        sum2 += xf[k] * xf[k];
    }
    x_row[t] = xv;
    const float mean = block_reduce_sum(sum, smem) * (1.0f / 1536.0f);
    const float var = fmaxf(block_reduce_sum(sum2, smem) * (1.0f / 1536.0f) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    const uint4 esh_v = reinterpret_cast<const uint4*>(e6 + static_cast<int64_t>(slot_shift) * 1536)[t];
    const uint4 esc_v = reinterpret_cast<const uint4*>(e6 + static_cast<int64_t>(slot_scale) * 1536)[t];
    const uint4 bsh_v = reinterpret_cast<const uint4*>(block_mod + static_cast<int64_t>(slot_shift) * 1536)[t];
    const uint4 bsc_v = reinterpret_cast<const uint4*>(block_mod + static_cast<int64_t>(slot_scale) * 1536)[t];
    const __nv_bfloat16* esh = reinterpret_cast<const __nv_bfloat16*>(&esh_v);
    const __nv_bfloat16* esc = reinterpret_cast<const __nv_bfloat16*>(&esc_v);
    const __nv_bfloat16* bsh = reinterpret_cast<const __nv_bfloat16*>(&bsh_v);
    const __nv_bfloat16* bsc = reinterpret_cast<const __nv_bfloat16*>(&bsc_v);

    uint4 ov;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float xn = __bfloat162float(__float2bfloat16((xf[k] - mean) * inv_std));
        const float sh = __bfloat162float(esh[k]) + __bfloat162float(bsh[k]);
        const float sc = __bfloat162float(esc[k]) + __bfloat162float(bsc[k]);
        const float v = xn * (1.0f + sc) + sh;
        ob[k] = __float2bfloat16(v);
        local_max = fmaxf(local_max, fabsf(v));
    }
    reinterpret_cast<uint4*>(tmp_bf16 + static_cast<int64_t>(row) * 1536)[t] = ov;
    const float bmax = block_reduce_max(local_max, smem);
    if (t == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_split_qkv_rmsnorm_qrope_c1536_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ norm_q_w,
    const __nv_bfloat16* __restrict__ norm_k_w,
    const float* __restrict__ cos_q,
    const float* __restrict__ sin_q,
    __nv_bfloat16* __restrict__ q_roped_out,
    __nv_bfloat16* __restrict__ k_raw_out,
    __nv_bfloat16* __restrict__ v_raw_out) {
    __shared__ float smem[8];
    const int s = blockIdx.x;
    const int t = threadIdx.x;  // 0..191 (each handles 4 complex pairs = 8 BF16s)
    const uint4* qkv_row = reinterpret_cast<const uint4*>(qkv + static_cast<int64_t>(s) * (3 * 1536));
    const uint4 qv = qkv_row[t];
    const uint4 kv = qkv_row[192 + t];
    const uint4 vv = qkv_row[384 + t];
    // Directly write V with coalesced 128-bit store!
    reinterpret_cast<uint4*>(v_raw_out + static_cast<int64_t>(s) * 1536)[t] = vv;

    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qv);
    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
    float qf[8], kf[8];
    float q_sq = 0.0f, k_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k] = __bfloat162float(qb[k]);
        kf[k] = __bfloat162float(kb[k]);
        q_sq += qf[k] * qf[k];
        k_sq += kf[k] * kf[k];
    }
    const float q_inv = rsqrtf(block_reduce_sum(q_sq, smem) * (1.0f / 1536.0f) + 1e-6f);
    const float k_inv = rsqrtf(block_reduce_sum(k_sq, smem) * (1.0f / 1536.0f) + 1e-6f);

    const uint4 nqw_v = reinterpret_cast<const uint4*>(norm_q_w)[t];
    const uint4 nkw_v = reinterpret_cast<const uint4*>(norm_k_w)[t];
    const __nv_bfloat16* nqw = reinterpret_cast<const __nv_bfloat16*>(&nqw_v);
    const __nv_bfloat16* nkw = reinterpret_cast<const __nv_bfloat16*>(&nkw_v);

    // 16 threads per head (head_dim=128 -> 64 pairs -> 4 pairs per thread)
    const int fp4 = t & 15;
    const float4 cs4 = reinterpret_cast<const float4*>(cos_q + static_cast<int64_t>(s) * 64)[fp4];
    const float4 sn4 = reinterpret_cast<const float4*>(sin_q + static_cast<int64_t>(s) * 64)[fp4];
    const float cs[4] = {cs4.x, cs4.y, cs4.z, cs4.w};
    const float sn[4] = {sn4.x, sn4.y, sn4.z, sn4.w};

    uint4 qov, kov;
    __nv_bfloat16* qob = reinterpret_cast<__nv_bfloat16*>(&qov);
    __nv_bfloat16* kob = reinterpret_cast<__nv_bfloat16*>(&kov);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int c0 = p << 1;
        const int c1 = c0 + 1;
        const float qr = __bfloat162float(__float2bfloat16(qf[c0] * q_inv)) * __bfloat162float(nqw[c0]);
        const float qi = __bfloat162float(__float2bfloat16(qf[c1] * q_inv)) * __bfloat162float(nqw[c1]);
        qob[c0] = __float2bfloat16(qr * cs[p] - qi * sn[p]);
        qob[c1] = __float2bfloat16(qr * sn[p] + qi * cs[p]);

        kob[c0] = __float2bfloat16(__bfloat162float(__float2bfloat16(kf[c0] * k_inv)) * __bfloat162float(nkw[c0]));
        kob[c1] = __float2bfloat16(__bfloat162float(__float2bfloat16(kf[c1] * k_inv)) * __bfloat162float(nkw[c1]));
    }
    reinterpret_cast<uint4*>(q_roped_out + static_cast<int64_t>(s) * 1536)[t] = qov;
    reinterpret_cast<uint4*>(k_raw_out + static_cast<int64_t>(s) * 1536)[t] = kov;
}

__global__ void apply_rope_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    __nv_bfloat16* __restrict__ out, int H) {
    const int s = blockIdx.x;
    const int t = threadIdx.x;  // 0 .. H*16 - 1 (each thread handles 4 complex pairs = 8 BF16s)
    const int fp4 = t & 15;
    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(s) * H * 128)[t];
    const float4 cs4 = reinterpret_cast<const float4*>(cos_tbl + static_cast<int64_t>(s) * 64)[fp4];
    const float4 sn4 = reinterpret_cast<const float4*>(sin_tbl + static_cast<int64_t>(s) * 64)[fp4];
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const float cs[4] = {cs4.x, cs4.y, cs4.z, cs4.w};
    const float sn[4] = {sn4.x, sn4.y, sn4.z, sn4.w};
    uint4 ov;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float xr = __bfloat162float(xb[p << 1]);
        const float xi = __bfloat162float(xb[(p << 1) + 1]);
        ob[p << 1] = __float2bfloat16(xr * cs[p] - xi * sn[p]);
        ob[(p << 1) + 1] = __float2bfloat16(xr * sn[p] + xi * cs[p]);
    }
    reinterpret_cast<uint4*>(out + static_cast<int64_t>(s) * H * 128)[t] = ov;
}

__global__ void rmsnorm_bf16_c1536_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out) {
    __shared__ float smem[8];
    const int s = blockIdx.x;
    const int t = threadIdx.x;  // 0..191
    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(s) * 1536)[t];
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        xf[k] = __bfloat162float(xb[k]);
        sq += xf[k] * xf[k];
    }
    const float inv = rsqrtf(block_reduce_sum(sq, smem) * (1.0f / 1536.0f) + 1e-6f);
    const uint4 wv = reinterpret_cast<const uint4*>(w)[t];
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    uint4 ov;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ob[k] = __float2bfloat16(__bfloat162float(__float2bfloat16(xf[k] * inv)) * __bfloat162float(wb[k]));
    }
    reinterpret_cast<uint4*>(out + static_cast<int64_t>(s) * 1536)[t] = ov;
}

__global__ void fused_ln_mod_absmax_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ e6,
    const __nv_bfloat16* __restrict__ block_mod, __nv_bfloat16* __restrict__ tmp_bf16,
    uint32_t* __restrict__ amax_u32, int C, int slot_shift, int slot_scale) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * C;
    __nv_bfloat16* o_row = tmp_bf16 + static_cast<int64_t>(row) * C;
    float sum = 0.0f, sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = __bfloat162float(x_row[c]);
        sum += v;
        sum2 += v * v;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);
    const __nv_bfloat16* e_sh = e6 + static_cast<int64_t>(slot_shift) * C;
    const __nv_bfloat16* e_sc = e6 + static_cast<int64_t>(slot_scale) * C;
    const __nv_bfloat16* bm_sh = block_mod + static_cast<int64_t>(slot_shift) * C;
    const __nv_bfloat16* bm_sc = block_mod + static_cast<int64_t>(slot_scale) * C;
    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = __bfloat162float(__float2bfloat16((__bfloat162float(x_row[c]) - mean) * inv_std));
        const float sh = __bfloat162float(e_sh[c]) + __bfloat162float(bm_sh[c]);
        const float sc = __bfloat162float(e_sc[c]) + __bfloat162float(bm_sc[c]);
        const float y = xn * (1.0f + sc) + sh;
        o_row[c] = __float2bfloat16(y);
        local_max = fmaxf(local_max, fabsf(y));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_res_gate_bf16_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ e6, const __nv_bfloat16* __restrict__ block_mod,
    int C, int slot_gate) {
    const int row = blockIdx.x;
    __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* y_row = y + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* e_g = e6 + static_cast<int64_t>(slot_gate) * C;
    const __nv_bfloat16* bm_g = block_mod + static_cast<int64_t>(slot_gate) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float g = __bfloat162float(e_g[c]) + __bfloat162float(bm_g[c]);
        x_row[c] = __float2bfloat16(__bfloat162float(x_row[c]) + __bfloat162float(y_row[c]) * g);
    }
}

__global__ void fused_res_gate_ln3_absmax_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ e6, const __nv_bfloat16* __restrict__ block_mod,
    const __nv_bfloat16* __restrict__ norm3_w, const __nv_bfloat16* __restrict__ norm3_b,
    __nv_bfloat16* __restrict__ tmp_bf16, uint32_t* __restrict__ amax_u32, int C, int slot_gate) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* y_row = y + static_cast<int64_t>(row) * C;
    __nv_bfloat16* o_row = tmp_bf16 + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* e_g = e6 + static_cast<int64_t>(slot_gate) * C;
    const __nv_bfloat16* bm_g = block_mod + static_cast<int64_t>(slot_gate) * C;
    float sum = 0.0f, sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float g = __bfloat162float(e_g[c]) + __bfloat162float(bm_g[c]);
        const float xv = __bfloat162float(x_row[c]) + __bfloat162float(y_row[c]) * g;
        const __nv_bfloat16 xb = __float2bfloat16(xv);
        x_row[c] = xb;
        const float xf = __bfloat162float(xb);
        sum += xf;
        sum2 += xf * xf;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);
    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = (__bfloat162float(x_row[c]) - mean) * inv_std * __bfloat162float(norm3_w[c]) + __bfloat162float(norm3_b[c]);
        o_row[c] = __float2bfloat16(v);
        local_max = fmaxf(local_max, fabsf(v));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_res_ln_mod_absmax_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ e6, const __nv_bfloat16* __restrict__ block_mod,
    __nv_bfloat16* __restrict__ tmp_bf16, uint32_t* __restrict__ amax_u32,
    int C, int slot_shift, int slot_scale) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * C;
    const __nv_bfloat16* y_row = y + static_cast<int64_t>(row) * C;
    __nv_bfloat16* o_row = tmp_bf16 + static_cast<int64_t>(row) * C;
    float sum = 0.0f, sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const __nv_bfloat16 xb = __float2bfloat16(__bfloat162float(x_row[c]) + __bfloat162float(y_row[c]));
        x_row[c] = xb;
        const float xf = __bfloat162float(xb);
        sum += xf;
        sum2 += xf * xf;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);
    const __nv_bfloat16* e_sh = e6 + static_cast<int64_t>(slot_shift) * C;
    const __nv_bfloat16* e_sc = e6 + static_cast<int64_t>(slot_scale) * C;
    const __nv_bfloat16* bm_sh = block_mod + static_cast<int64_t>(slot_shift) * C;
    const __nv_bfloat16* bm_sc = block_mod + static_cast<int64_t>(slot_scale) * C;
    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = __bfloat162float(__float2bfloat16((__bfloat162float(x_row[c]) - mean) * inv_std));
        const float sh = __bfloat162float(e_sh[c]) + __bfloat162float(bm_sh[c]);
        const float sc = __bfloat162float(e_sc[c]) + __bfloat162float(bm_sc[c]);
        const float v = xn * (1.0f + sc) + sh;
        o_row[c] = __float2bfloat16(v);
        local_max = fmaxf(local_max, fabsf(v));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_gelu_absmax_vec8_kernel(__nv_bfloat16* __restrict__ x, uint32_t* __restrict__ amax_u32, int64_t numel) {
    __shared__ float smem[32];
    float local_max = 0.0f;
    const int64_t vec_n = numel >> 3;
    uint4* x8 = reinterpret_cast<uint4*>(x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < vec_n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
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

__global__ void fused_split_qkv_rmsnorm_qrope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ norm_q_w,
    const __nv_bfloat16* __restrict__ norm_k_w,
    const float* __restrict__ cos_q,
    const float* __restrict__ sin_q,
    __nv_bfloat16* __restrict__ q_roped_out,
    __nv_bfloat16* __restrict__ k_raw_out,
    __nv_bfloat16* __restrict__ v_raw_out,
    int C) {
    __shared__ float smem[32];
    const int s = blockIdx.x;
    const __nv_bfloat16* q_in = qkv + static_cast<int64_t>(s) * (3 * C);
    const __nv_bfloat16* k_in = q_in + C;
    const __nv_bfloat16* v_in = k_in + C;

    float q_sq = 0.0f, k_sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float qv = __bfloat162float(q_in[c]);
        const float kv = __bfloat162float(k_in[c]);
        q_sq += qv * qv;
        k_sq += kv * kv;
    }
    const float q_inv = rsqrtf(block_reduce_sum(q_sq, smem) / float(C) + 1e-6f);
    const float k_inv = rsqrtf(block_reduce_sum(k_sq, smem) / float(C) + 1e-6f);

    const float* c_row = cos_q + static_cast<int64_t>(s) * 64;
    const float* s_row = sin_q + static_cast<int64_t>(s) * 64;
    __nv_bfloat16* q_o = q_roped_out + static_cast<int64_t>(s) * C;
    __nv_bfloat16* k_o = k_raw_out + static_cast<int64_t>(s) * C;
    __nv_bfloat16* v_o = v_raw_out + static_cast<int64_t>(s) * C;

    const int pairs = C >> 1;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int c0 = p << 1;
        const int c1 = c0 + 1;
        const int fp = p & 63;
        const float cs = c_row[fp];
        const float sn = s_row[fp];

        const float qr = __bfloat162float(__float2bfloat16(__bfloat162float(q_in[c0]) * q_inv)) * __bfloat162float(norm_q_w[c0]);
        const float qi = __bfloat162float(__float2bfloat16(__bfloat162float(q_in[c1]) * q_inv)) * __bfloat162float(norm_q_w[c1]);
        q_o[c0] = __float2bfloat16(qr * cs - qi * sn);
        q_o[c1] = __float2bfloat16(qr * sn + qi * cs);

        const float kr = __bfloat162float(__float2bfloat16(__bfloat162float(k_in[c0]) * k_inv)) * __bfloat162float(norm_k_w[c0]);
        const float ki = __bfloat162float(__float2bfloat16(__bfloat162float(k_in[c1]) * k_inv)) * __bfloat162float(norm_k_w[c1]);
        k_o[c0] = __float2bfloat16(kr);
        k_o[c1] = __float2bfloat16(ki);

        v_o[c0] = v_in[c0];
        v_o[c1] = v_in[c1];
    }
}

__global__ void apply_rope_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    __nv_bfloat16* __restrict__ out, int H) {
    const int s = blockIdx.x;
    const int h = blockIdx.y;
    const int p = threadIdx.x;  // 0..63
    const int64_t base = (static_cast<int64_t>(s) * H + h) * 128 + (p << 1);
    const float xr = __bfloat162float(x[base]);
    const float xi = __bfloat162float(x[base + 1]);
    const float cs = cos_tbl[static_cast<int64_t>(s) * 64 + p];
    const float sn = sin_tbl[static_cast<int64_t>(s) * 64 + p];
    out[base] = __float2bfloat16(xr * cs - xi * sn);
    out[base + 1] = __float2bfloat16(xr * sn + xi * cs);
}

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int C) {
    __shared__ float smem[32];
    const int s = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(s) * C;
    __nv_bfloat16* orow = out + static_cast<int64_t>(s) * C;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        sq += v * v;
    }
    const float inv = rsqrtf(block_reduce_sum(sq, smem) / float(C) + 1e-6f);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        orow[c] = __float2bfloat16(__bfloat162float(__float2bfloat16(__bfloat162float(xr[c]) * inv)) * __bfloat162float(w[c]));
    }
}

__global__ void head_ln_mod_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ e_head,
    const __nv_bfloat16* __restrict__ head_mod, __nv_bfloat16* __restrict__ out, int C) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<int64_t>(row) * C;
    __nv_bfloat16* orow = out + static_cast<int64_t>(row) * C;
    float sum = 0.0f, sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        sum += v;
        sum2 += v * v;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = __bfloat162float(__float2bfloat16((__bfloat162float(xr[c]) - mean) * inv_std));
        const float ev = __bfloat162float(e_head[c]);
        const float sh = ev + __bfloat162float(head_mod[c]);
        const float sc = ev + __bfloat162float(head_mod[C + c]);
        orow[c] = __float2bfloat16(xn * (1.0f + sc) + sh);
    }
}

// ============================================================================
// Exact Lossless Compressed Cross-Attention (Fused RMSNorm + Exact CA + Absmax)
// 12 warps (384 threads) per token -> 1 warp per head (4 channels/lane = 128)!
// Last KV token carries +pad_logw = ln(pad_count) -> mathematically bit-exact!
// ============================================================================

__global__ void fused_rmsnorm_compact_ca_absmax_c1536_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const __nv_bfloat16* __restrict__ norm_q_w,
    const __nv_bfloat16* __restrict__ k_hnd,   // [12, K_len, 128]
    const __nv_bfloat16* __restrict__ v_hnd,   // [12, K_len, 128]
    __nv_bfloat16* __restrict__ out_bf16,      // [S_q, 1536]
    uint32_t* __restrict__ amax_u32,
    int K_len, float pad_logw) {
    __shared__ float smem[12];
    const int s = blockIdx.x;
    const int h = threadIdx.x >> 5;       // 0..11
    const int lane = threadIdx.x & 31;    // 0..31 (4 BF16s = uint2)
    const int col4 = h * 32 + lane;       // 0..383

    const uint2 qv = reinterpret_cast<const uint2*>(q_raw + static_cast<int64_t>(s) * 1536)[col4];
    const __nv_bfloat162* qb2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const float2 q01 = __bfloat1622float2(qb2[0]);
    const float2 q23 = __bfloat1622float2(qb2[1]);
    float sq = q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y;
    sq = warp_reduce_sum(sq);
    if (lane == 0) smem[h] = sq;
    __syncthreads();
    float tot_sq = (lane < 12) ? smem[lane] : 0.0f;
    if (h == 0) {
        tot_sq = warp_reduce_sum(tot_sq);
        if (lane == 0) smem[0] = rsqrtf(tot_sq * (1.0f / 1536.0f) + 1e-6f);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const uint2 wv = reinterpret_cast<const uint2*>(norm_q_w)[col4];
    const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 w01 = __bfloat1622float2(wb2[0]);
    const float2 w23 = __bfloat1622float2(wb2[1]);
    const float qf0 = __bfloat162float(__float2bfloat16(q01.x * inv_rms)) * w01.x;
    const float qf1 = __bfloat162float(__float2bfloat16(q01.y * inv_rms)) * w01.y;
    const float qf2 = __bfloat162float(__float2bfloat16(q23.x * inv_rms)) * w23.x;
    const float qf3 = __bfloat162float(__float2bfloat16(q23.y * inv_rms)) * w23.y;

    const uint2* kh = reinterpret_cast<const uint2*>(k_hnd + static_cast<int64_t>(h) * K_len * 128);
    const uint2* vh = reinterpret_cast<const uint2*>(v_hnd + static_cast<int64_t>(h) * K_len * 128);

    constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)
    float m_val = -1.0e30f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int j = 0; j < K_len; ++j) {
        const uint2 kv = kh[j * 32 + lane];
        const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const float2 k01 = __bfloat1622float2(kb2[0]);
        const float2 k23 = __bfloat1622float2(kb2[1]);
        float dot = qf0 * k01.x + qf1 * k01.y + qf2 * k23.x + qf3 * k23.y;
        float score = warp_reduce_sum(dot) * kScale;
        if (j == K_len - 1) score += pad_logw;

        const float new_m = fmaxf(m_val, score);
        const float alpha = __expf(m_val - new_m);
        const float p = __expf(score - new_m);
        l_val = l_val * alpha + p;

        const uint2 vv = vh[j * 32 + lane];
        const __nv_bfloat162* vb2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        const float2 v01 = __bfloat1622float2(vb2[0]);
        const float2 v23 = __bfloat1622float2(vb2[1]);
        acc0 = acc0 * alpha + p * v01.x;
        acc1 = acc1 * alpha + p * v01.y;
        acc2 = acc2 * alpha + p * v23.x;
        acc3 = acc3 * alpha + p * v23.y;
        m_val = new_m;
    }

    const float inv_l = 1.0f / l_val;
    const float o0 = acc0 * inv_l;
    const float o1 = acc1 * inv_l;
    const float o2 = acc2 * inv_l;
    const float o3 = acc3 * inv_l;
    uint2 ov;
    __nv_bfloat162* ob2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    ob2[0] = __floats2bfloat162_rn(o0, o1);
    ob2[1] = __floats2bfloat162_rn(o2, o3);
    reinterpret_cast<uint2*>(out_bf16 + static_cast<int64_t>(s) * 1536)[col4] = ov;

    float lmax = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
    lmax = warp_reduce_max(lmax);
    if (lane == 0) smem[h] = lmax;
    __syncthreads();
    if (h == 0) {
        float bmax = (lane < 12) ? smem[lane] : 0.0f;
        bmax = warp_reduce_max(bmax);
        if (lane == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
    }
}

// ============================================================================
// Fused Zero-Double-Copy Steady-State KV Shift + Sink Select + RoPE (start_idx == 6)
// Replaces up to 8 cudaMemcpyAsync + buf_kv_shift_ + apply_rope_bf16 with 1 kernel!
// ============================================================================

__device__ __forceinline__ uint4 rope_vec8(uint4 xv, float4 cs4, float4 sn4) {
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const float cs[4] = {cs4.x, cs4.y, cs4.z, cs4.w};
    const float sn[4] = {sn4.x, sn4.y, sn4.z, sn4.w};
    uint4 ov;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float xr = __bfloat162float(xb[p << 1]);
        const float xi = __bfloat162float(xb[(p << 1) + 1]);
        ob[p << 1] = __float2bfloat16(xr * cs[p] - xi * sn[p]);
        ob[(p << 1) + 1] = __float2bfloat16(xr * sn[p] + xi * cs[p]);
    }
    return ov;
}

template <bool IsEven>
__global__ void fused_kv_update_rope_steady_c1536_kernel(
    __nv_bfloat16* __restrict__ sk,
    __nv_bfloat16* __restrict__ sv,
    const __nv_bfloat16* __restrict__ sink_k,
    const __nv_bfloat16* __restrict__ sink_v,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    const float* __restrict__ cos_k,
    const float* __restrict__ sin_k,
    __nv_bfloat16* __restrict__ k_roped_out,
    int FL) {
    const int tok = blockIdx.x;   // 0 .. FL-1
    const int t = threadIdx.x;    // 0 .. 191 (each handles 8 BF16s = 4 complex pairs)
    const int64_t f_stride = static_cast<int64_t>(FL) * 192;  // in uint4s

    if (blockIdx.y == 0) {
        // Branch 0: K shift + append + RoPE
        const int fp4 = t & 15;
        uint4* sk8 = reinterpret_cast<uint4*>(sk) + static_cast<int64_t>(tok) * 192 + t;
        const uint4* ek8 = reinterpret_cast<const uint4*>(sink_k) + static_cast<int64_t>(tok) * 192 + t;
        const uint4* kr8 = reinterpret_cast<const uint4*>(k_raw) + static_cast<int64_t>(tok) * 192 + t;
        uint4* kro8 = reinterpret_cast<uint4*>(k_roped_out) + static_cast<int64_t>(tok) * 192 + t;
        const float4* cs = reinterpret_cast<const float4*>(cos_k) + static_cast<int64_t>(tok) * 16 + fp4;
        const float4* sn = reinterpret_cast<const float4*>(sin_k) + static_cast<int64_t>(tok) * 16 + fp4;
        const int64_t r_stride = static_cast<int64_t>(FL) * 16;

        if constexpr (IsEven) {
            kro8[0 * f_stride] = ek8[0 * f_stride];
            kro8[1 * f_stride] = ek8[1 * f_stride];
        } else {
            kro8[0 * f_stride] = sk8[0 * f_stride];
            kro8[1 * f_stride] = sk8[1 * f_stride];
        }
        #pragma unroll
        for (int f = 2; f < 6; ++f) {
            uint4 kv;
            if constexpr (IsEven) {
                kv = sk8[(f + 1) * f_stride];
                sk8[f * f_stride] = kv;
            } else {
                kv = sk8[f * f_stride];
            }
            kro8[f * f_stride] = rope_vec8(kv, cs[f * r_stride], sn[f * r_stride]);
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint4 kv = kr8[j * f_stride];
            sk8[(6 + j) * f_stride] = kv;
            kro8[(6 + j) * f_stride] = rope_vec8(kv, cs[(6 + j) * r_stride], sn[(6 + j) * r_stride]);
        }
    } else {
        // Branch 1: V sink + shift + append (runs concurrently with K on separate blocks!)
        uint4* sv8 = reinterpret_cast<uint4*>(sv) + static_cast<int64_t>(tok) * 192 + t;
        const uint4* ev8 = reinterpret_cast<const uint4*>(sink_v) + static_cast<int64_t>(tok) * 192 + t;
        const uint4* vr8 = reinterpret_cast<const uint4*>(v_raw) + static_cast<int64_t>(tok) * 192 + t;
        sv8[0 * f_stride] = ev8[0 * f_stride];
        sv8[1 * f_stride] = ev8[1 * f_stride];
        if constexpr (IsEven) {
            #pragma unroll
            for (int f = 2; f < 6; ++f) {
                sv8[f * f_stride] = sv8[(f + 1) * f_stride];
            }
        }
        sv8[6 * f_stride] = vr8[0 * f_stride];
        sv8[7 * f_stride] = vr8[1 * f_stride];
    }
}

}  // namespace

void launch_patchify_1x2x2_cfhw(const __nv_bfloat16* lat, __nv_bfloat16* patches, int C, int F, int H_lat, int W_lat, cudaStream_t stream) {
    const int n_tok = F * (H_lat >> 1) * (W_lat >> 1);
    patchify_1x2x2_cfhw_kernel<<<n_tok, C * 4, 0, stream>>>(lat, patches, C, F, H_lat, W_lat);
}

void launch_unpatchify_1x2x2_cfhw(const __nv_bfloat16* head_out, __nv_bfloat16* lat, int C, int F, int H_lat, int W_lat, cudaStream_t stream) {
    const int n_tok = F * (H_lat >> 1) * (W_lat >> 1);
    unpatchify_1x2x2_cfhw_kernel<<<n_tok, C * 4, 0, stream>>>(head_out, lat, C, F, H_lat, W_lat);
}

void launch_flow_step_bf16(const __nv_bfloat16* lat, const __nv_bfloat16* npred, const __nv_bfloat16* eps,
                           __nv_bfloat16* out, float sigma, float sigma_next, int64_t numel, cudaStream_t stream) {
    flow_step_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(
        lat, npred, eps, out, sigma, 1.0f - sigma_next, sigma_next, numel);
}

void launch_add_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, int M, int N, cudaStream_t stream) {
    if ((N & 7) == 0) {
        const int N8 = N >> 3;
        const int64_t total = static_cast<int64_t>(M) * N8;
        add_bias_bf16_vec8_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(x, bias, M, N8);
    } else {
        const int64_t total = static_cast<int64_t>(M) * N;
        add_bias_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(x, bias, M, N);
    }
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
    const __nv_bfloat16* x, const __nv_bfloat16* e6, const __nv_bfloat16* block_mod,
    __nv_bfloat16* tmp_bf16, __nv_fp8_e4m3* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int slot_shift, int slot_scale, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32_buf, 0, sizeof(uint32_t), stream);
    if (C == 1536) {
        fused_ln_mod_absmax_c1536_kernel<<<M, 192, 0, stream>>>(x, e6, block_mod, tmp_bf16, amax_u32_buf, slot_shift, slot_scale);
    } else {
        fused_ln_mod_absmax_kernel<<<M, 256, 0, stream>>>(x, e6, block_mod, tmp_bf16, amax_u32_buf, C, slot_shift, slot_scale);
    }
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    quant_bf16_to_fp8_pad_vec8_kernel<<<std::min<int>(1024, static_cast<int>((total_vec + 255) / 256)), 256, 0, stream>>>(
        tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_res_gate_bf16(
    __nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* e6, const __nv_bfloat16* block_mod,
    int M, int C, int slot_gate, cudaStream_t stream) {
    if (C == 1536) {
        fused_res_gate_bf16_c1536_kernel<<<M, 192, 0, stream>>>(x, y, e6, block_mod, slot_gate);
    } else {
        fused_res_gate_bf16_kernel<<<M, 256, 0, stream>>>(x, y, e6, block_mod, C, slot_gate);
    }
}

void launch_fused_res_gate_ln3_to_fp8(
    __nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* e6, const __nv_bfloat16* block_mod,
    const __nv_bfloat16* norm3_w, const __nv_bfloat16* norm3_b,
    __nv_bfloat16* tmp_bf16, __nv_fp8_e4m3* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int slot_gate, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32_buf, 0, sizeof(uint32_t), stream);
    if (C == 1536) {
        fused_res_gate_ln3_absmax_c1536_kernel<<<M, 192, 0, stream>>>(
            x, y, e6, block_mod, norm3_w, norm3_b, tmp_bf16, amax_u32_buf, slot_gate);
    } else {
        fused_res_gate_ln3_absmax_kernel<<<M, 256, 0, stream>>>(
            x, y, e6, block_mod, norm3_w, norm3_b, tmp_bf16, amax_u32_buf, C, slot_gate);
    }
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    quant_bf16_to_fp8_pad_vec8_kernel<<<std::min<int>(1024, static_cast<int>((total_vec + 255) / 256)), 256, 0, stream>>>(
        tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_res_ln_mod_to_fp8(
    __nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* e6, const __nv_bfloat16* block_mod,
    __nv_bfloat16* tmp_bf16, __nv_fp8_e4m3* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int slot_shift, int slot_scale, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32_buf, 0, sizeof(uint32_t), stream);
    if (C == 1536) {
        fused_res_ln_mod_absmax_c1536_kernel<<<M, 192, 0, stream>>>(
            x, y, e6, block_mod, tmp_bf16, amax_u32_buf, slot_shift, slot_scale);
    } else {
        fused_res_ln_mod_absmax_kernel<<<M, 256, 0, stream>>>(x, y, e6, block_mod, tmp_bf16, amax_u32_buf, C, slot_shift, slot_scale);
    }
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    quant_bf16_to_fp8_pad_vec8_kernel<<<std::min<int>(1024, static_cast<int>((total_vec + 255) / 256)), 256, 0, stream>>>(
        tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_gelu_to_fp8(
    __nv_bfloat16* x, __nv_fp8_e4m3* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int K, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32_buf, 0, sizeof(uint32_t), stream);
    const int64_t valid_vec = (static_cast<int64_t>(M) * K) >> 3;
    fused_gelu_absmax_vec8_kernel<<<std::min<int>(1024, static_cast<int>((valid_vec + 255) / 256)), 256, 0, stream>>>(
        x, amax_u32_buf, static_cast<int64_t>(M) * K);
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * K) >> 3;
    quant_bf16_to_fp8_pad_vec8_kernel<<<std::min<int>(1024, static_cast<int>((total_vec + 255) / 256)), 256, 0, stream>>>(
        x, amax_u32_buf, q_out, scale_out, M, M_pad, K);
}

void launch_fused_split_qkv_rmsnorm_qrope(
    const __nv_bfloat16* qkv, const __nv_bfloat16* norm_q_w, const __nv_bfloat16* norm_k_w,
    const float* cos_q, const float* sin_q,
    __nv_bfloat16* q_roped_out, __nv_bfloat16* k_raw_out, __nv_bfloat16* v_raw_out,
    int S, int C, cudaStream_t stream) {
    if (C == 1536) {
        fused_split_qkv_rmsnorm_qrope_c1536_kernel<<<S, 192, 0, stream>>>(
            qkv, norm_q_w, norm_k_w, cos_q, sin_q, q_roped_out, k_raw_out, v_raw_out);
    } else {
        fused_split_qkv_rmsnorm_qrope_kernel<<<S, 256, 0, stream>>>(
            qkv, norm_q_w, norm_k_w, cos_q, sin_q, q_roped_out, k_raw_out, v_raw_out, C);
    }
}

void launch_apply_rope_bf16(const __nv_bfloat16* x, const float* cos_tbl, const float* sin_tbl,
                            __nv_bfloat16* out, int S, int H, cudaStream_t stream) {
    if (H * 16 <= 1024) {
        apply_rope_bf16_vec8_kernel<<<S, H * 16, 0, stream>>>(x, cos_tbl, sin_tbl, out, H);
    } else {
        apply_rope_bf16_kernel<<<dim3(S, H), 64, 0, stream>>>(x, cos_tbl, sin_tbl, out, H);
    }
}

void launch_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out, int S, int C, cudaStream_t stream) {
    if (C == 1536) {
        rmsnorm_bf16_c1536_kernel<<<S, 192, 0, stream>>>(x, w, out);
    } else {
        rmsnorm_bf16_kernel<<<S, 256, 0, stream>>>(x, w, out, C);
    }
}

void launch_head_ln_mod_bf16(const __nv_bfloat16* x, const __nv_bfloat16* e_head, const __nv_bfloat16* head_mod,
                             __nv_bfloat16* out, int M, int C, cudaStream_t stream) {
    head_ln_mod_bf16_kernel<<<M, 256, 0, stream>>>(x, e_head, head_mod, out, C);
}

void launch_fused_rmsnorm_compact_ca_to_fp8(
    const __nv_bfloat16* q_raw, const __nv_bfloat16* norm_q_w,
    const __nv_bfloat16* k_hnd, const __nv_bfloat16* v_hnd,
    __nv_bfloat16* attn_out_bf16, __nv_fp8_e4m3* q_out_fp8,
    uint32_t* amax_u32_buf, float* scale_out,
    int S_q, int S_pad, int K_len, float pad_logw, cudaStream_t stream) {
    cudaMemsetAsync(amax_u32_buf, 0, sizeof(uint32_t), stream);
    fused_rmsnorm_compact_ca_absmax_c1536_kernel<<<S_q, 384, 0, stream>>>(
        q_raw, norm_q_w, k_hnd, v_hnd, attn_out_bf16, amax_u32_buf, K_len, pad_logw);
    const int64_t total_vec = (static_cast<int64_t>(S_pad) * 1536) >> 3;
    quant_bf16_to_fp8_pad_vec8_kernel<<<std::min<int>(1024, static_cast<int>((total_vec + 255) / 256)), 256, 0, stream>>>(
        attn_out_bf16, amax_u32_buf, q_out_fp8, scale_out, S_q, S_pad, 1536);
}

void launch_fused_kv_update_rope_steady_c1536(
    __nv_bfloat16* sk, __nv_bfloat16* sv,
    const __nv_bfloat16* sink_k, const __nv_bfloat16* sink_v,
    const __nv_bfloat16* k_raw, const __nv_bfloat16* v_raw,
    const float* cos_k, const float* sin_k,
    __nv_bfloat16* k_roped_out, int frame_len, bool is_even, cudaStream_t stream) {
    dim3 grid(frame_len, 2);
    if (is_even) {
        fused_kv_update_rope_steady_c1536_kernel<true><<<grid, 192, 0, stream>>>(
            sk, sv, sink_k, sink_v, k_raw, v_raw, cos_k, sin_k, k_roped_out, frame_len);
    } else {
        fused_kv_update_rope_steady_c1536_kernel<false><<<grid, 192, 0, stream>>>(
            sk, sv, sink_k, sink_v, k_raw, v_raw, cos_k, sin_k, k_roped_out, frame_len);
    }
}

}  // namespace loxi
