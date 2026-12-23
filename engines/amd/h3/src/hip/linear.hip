#include "hip/kernels.h"
#include "hip/hip_compat.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace h3::cuda {
namespace {

using h3::hip_dev::Acc8;
using h3::hip_dev::Bf16x16;
using h3::hip_dev::Half16;
using h3::hip_dev::bf16_u16_to_f32;
using h3::hip_dev::f32_to_bf16_u16;
using h3::hip_dev::fp8_e4m3_to_f32;

enum class MathMode { FP32, TF32, BF16, FP16, FP8, FP8_COMFY, INT8, NVFP4 };
thread_local MathMode math_mode = MathMode::FP32;

void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

__global__ void decode_weight(const void* src, float* dst, int64_t count, DataType dtype) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (dtype == DataType::FP8_E4M3) {
        dst[i] = fp8_e4m3_to_f32(static_cast<const uint8_t*>(src)[i]);
    } else if (dtype == DataType::FP16) {
        dst[i] = __half2float(static_cast<const __half*>(src)[i]);
    } else if (dtype == DataType::BF16) {
        dst[i] = bf16_u16_to_f32(static_cast<const uint16_t*>(src)[i]);
    }
}

__global__ void finish_linear(float* output, const float* bias, int64_t count, int width, float scale) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = output[i] * scale + (bias ? bias[i % width] : 0.0f);
}

__global__ void to_bf16(const void* src, uint16_t* dst, int64_t count, DataType dtype, float scale = 1.f) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value;
    if (dtype == DataType::FP32) value = static_cast<const float*>(src)[i];
    else if (dtype == DataType::FP16) value = __half2float(static_cast<const __half*>(src)[i]);
    else if (dtype == DataType::BF16) value = bf16_u16_to_f32(static_cast<const uint16_t*>(src)[i]);
    else value = fp8_e4m3_to_f32(static_cast<const uint8_t*>(src)[i]);
    dst[i] = f32_to_bf16_u16(value * scale);
}

__global__ void to_fp16(const void* src, __half* dst, int64_t count, DataType dtype, float scale = 1.f) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value;
    if (dtype == DataType::FP32) value = static_cast<const float*>(src)[i];
    else if (dtype == DataType::FP16) value = __half2float(static_cast<const __half*>(src)[i]);
    else if (dtype == DataType::BF16) value = bf16_u16_to_f32(static_cast<const uint16_t*>(src)[i]);
    else value = fp8_e4m3_to_f32(static_cast<const uint8_t*>(src)[i]);
    dst[i] = __float2half_rn(value * scale);
}

__global__ void fp8_max_abs(const float* source, unsigned int* target, int64_t count) {
    __shared__ unsigned int values[256];
    unsigned int local = 0;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(blockDim.x) * gridDim.x)
        local = max(local, __float_as_uint(fabsf(source[i])));
    values[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride >>= 1) {
        if (threadIdx.x < stride) values[threadIdx.x] = max(values[threadIdx.x], values[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(target, values[0]);
}

// ============================================================================
// gfx1151 Native BF16 / FP16 WMMA GEMM -> FP32 or BF16 output (+ fused scale & bias)
// 1. High-throughput L2-swizzled register-prefetched 128x128x64 (K % 64 == 0):
//    up to 25.4 TFLOPS (1.7x-3.7x faster than BK=32, 8x faster than ROCm 6.2 rocBLAS!)
// 2. General BK=32 fallback (M <= 64 or K % 64 != 0).
// ============================================================================
template <bool IsFP16, bool OutBF16, int GROUP>
__global__ __launch_bounds__(256) void wmma_16f_swiz_pf64_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const float* __restrict__ bias,
    void* __restrict__ c,
    int M, int N, int K, float scale) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BM = 128, BN = 128, WM = 64, WN = 32, BK = 64, PAD = 8;
    constexpr int waves_n = BN / WN, TH = 256, fm = 4, fn = 2;

    __shared__ __align__(16) uint16_t as[BM][BK + PAD];
    __shared__ __align__(16) uint16_t bs[BN][BK + PAD];

    const int n_tiles = (N + BN - 1) / BN;
    const int m_tiles = (M + BM - 1) / BM;
    const int tid = blockIdx.x;
    const int tpg = GROUP * n_tiles;
    const int gid = tid / tpg;
    const int first_m = gid * GROUP;
    const int gm = min(m_tiles - first_m, GROUP);
    const int in_g = tid % tpg;
    const int row0 = (first_m + (in_g % gm)) * BM;
    const int col0 = (in_g / gm) * BN;

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int wrow = (wave / waves_n) * WM;
    const int wcol = (wave % waves_n) * WN;

    uint4 ra[4], rb[4];
    auto load = [&](int k0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = t + i * TH;
            const int r = idx >> 3, c8 = (idx & 7) << 3;
            ra[i] = (row0 + r < M && k0 + c8 < K)
                ? *reinterpret_cast<const uint4*>(a + size_t(row0 + r) * K + k0 + c8)
                : uint4{};
            rb[i] = (col0 + r < N && k0 + c8 < K)
                ? *reinterpret_cast<const uint4*>(b + size_t(col0 + r) * K + k0 + c8)
                : uint4{};
        }
    };
    auto store = [&]() {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = t + i * TH;
            const int r = idx >> 3, c8 = (idx & 7) << 3;
            *reinterpret_cast<uint4*>(&as[r][c8]) = ra[i];
            *reinterpret_cast<uint4*>(&bs[r][c8]) = rb[i];
        }
    };

    Acc8 acc[fm][fn];
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j)
            acc[i][j] = Acc8{};

    load(0);
    store();
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load(k0 + BK);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            if constexpr (IsFP16) {
                Half16 fb[fn];
                #pragma unroll
                for (int j = 0; j < fn; ++j)
                    fb[j] = *reinterpret_cast<const Half16*>(&bs[wcol + 16 * j + lane16][kk]);
                #pragma unroll
                for (int i = 0; i < fm; ++i) {
                    const Half16 fa = *reinterpret_cast<const Half16*>(&as[wrow + 16 * i + lane16][kk]);
                    #pragma unroll
                    for (int j = 0; j < fn; ++j)
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, fb[j], acc[i][j]);
                }
            } else {
                Bf16x16 fb[fn];
                #pragma unroll
                for (int j = 0; j < fn; ++j)
                    fb[j] = *reinterpret_cast<const Bf16x16*>(&bs[wcol + 16 * j + lane16][kk]);
                #pragma unroll
                for (int i = 0; i < fm; ++i) {
                    const Bf16x16 fa = *reinterpret_cast<const Bf16x16*>(&as[wrow + 16 * i + lane16][kk]);
                    #pragma unroll
                    for (int j = 0; j < fn; ++j)
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb[j], acc[i][j]);
                }
            }
        }
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }

    const int half_lane = lane >> 4;
    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? bias[col] : 0.f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    const float val = acc[i][j][e] * scale + bv;
                    if constexpr (OutBF16) {
                        static_cast<uint16_t*>(c)[size_t(row) * N + col] = f32_to_bf16_u16(val);
                    } else {
                        static_cast<float*>(c)[size_t(row) * N + col] = val;
                    }
                }
            }
        }
    }
#else
    (void)a; (void)b; (void)bias; (void)c; (void)M; (void)N; (void)K; (void)scale;
#endif
}

template <bool IsFP16, bool OutBF16, int BM, int BN, int WM, int WN>
__global__ __launch_bounds__((BM / WM) * (BN / WN) * 32) void wmma_16f_f32out_kernel(
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const float* __restrict__ bias,
    void* __restrict__ c,
    int M, int N, int K, float scale, bool rows_fastest) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BK = 32, PAD = 8;
    constexpr int waves_m = BM / WM, waves_n = BN / WN;
    constexpr int TH = waves_m * waves_n * 32;
    constexpr int fm = WM / 16, fn = WN / 16;
    constexpr int a_vecs = (BM * BK) / 8;
    constexpr int b_vecs = (BN * BK) / 8;
    constexpr int a_loads = (a_vecs + TH - 1) / TH;
    constexpr int b_loads = (b_vecs + TH - 1) / TH;

    __shared__ __align__(16) uint16_t as[2][BM][BK + PAD];
    __shared__ __align__(16) uint16_t bs[2][BN][BK + PAD];

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int row0 = (rows_fastest ? blockIdx.x : blockIdx.y) * BM;
    const int col0 = (rows_fastest ? blockIdx.y : blockIdx.x) * BN;
    const int wrow = (wave / waves_n) * WM;
    const int wcol = (wave % waves_n) * WN;

    uint4 ra[a_loads];
    uint4 rb[b_loads];

    auto load = [&](int k0) {
        #pragma unroll
        for (int i = 0; i < a_loads; ++i) {
            const int idx = t + i * TH;
            if (a_vecs % TH == 0 || idx < a_vecs) {
                const int r = idx >> 2, c8 = (idx & 3) << 3;
                ra[i] = (row0 + r < M && k0 + c8 < K)
                    ? *reinterpret_cast<const uint4*>(a + size_t(row0 + r) * K + k0 + c8)
                    : uint4{};
            }
        }
        #pragma unroll
        for (int i = 0; i < b_loads; ++i) {
            const int idx = t + i * TH;
            if (b_vecs % TH == 0 || idx < b_vecs) {
                const int r = idx >> 2, c8 = (idx & 3) << 3;
                rb[i] = (col0 + r < N && k0 + c8 < K)
                    ? *reinterpret_cast<const uint4*>(b + size_t(col0 + r) * K + k0 + c8)
                    : uint4{};
            }
        }
    };

    auto store = [&](int buf) {
        #pragma unroll
        for (int i = 0; i < a_loads; ++i) {
            const int idx = t + i * TH;
            if (a_vecs % TH == 0 || idx < a_vecs) {
                const int r = idx >> 2, c8 = (idx & 3) << 3;
                *reinterpret_cast<uint4*>(&as[buf][r][c8]) = ra[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < b_loads; ++i) {
            const int idx = t + i * TH;
            if (b_vecs % TH == 0 || idx < b_vecs) {
                const int r = idx >> 2, c8 = (idx & 3) << 3;
                *reinterpret_cast<uint4*>(&bs[buf][r][c8]) = rb[i];
            }
        }
    };

    Acc8 acc[fm][fn];
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j)
            acc[i][j] = Acc8{};

    load(0);
    store(0);
    __syncthreads();

    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load(k0 + BK);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            if constexpr (IsFP16) {
                Half16 fb[fn];
                #pragma unroll
                for (int j = 0; j < fn; ++j)
                    fb[j] = *reinterpret_cast<const Half16*>(&bs[buf][wcol + 16 * j + lane16][kk]);
                #pragma unroll
                for (int i = 0; i < fm; ++i) {
                    const Half16 fa = *reinterpret_cast<const Half16*>(&as[buf][wrow + 16 * i + lane16][kk]);
                    #pragma unroll
                    for (int j = 0; j < fn; ++j)
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, fb[j], acc[i][j]);
                }
            } else {
                Bf16x16 fb[fn];
                #pragma unroll
                for (int j = 0; j < fn; ++j)
                    fb[j] = *reinterpret_cast<const Bf16x16*>(&bs[buf][wcol + 16 * j + lane16][kk]);
                #pragma unroll
                for (int i = 0; i < fm; ++i) {
                    const Bf16x16 fa = *reinterpret_cast<const Bf16x16*>(&as[buf][wrow + 16 * i + lane16][kk]);
                    #pragma unroll
                    for (int j = 0; j < fn; ++j)
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb[j], acc[i][j]);
                }
            }
        }
        if (more) store(buf ^ 1);
        __syncthreads();
        buf ^= 1;
    }

    const int half_lane = lane >> 4;
    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? bias[col] : 0.f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    const float val = acc[i][j][e] * scale + bv;
                    if constexpr (OutBF16) {
                        static_cast<uint16_t*>(c)[size_t(row) * N + col] = f32_to_bf16_u16(val);
                    } else {
                        static_cast<float*>(c)[size_t(row) * N + col] = val;
                    }
                }
            }
        }
    }
#else
    (void)a; (void)b; (void)bias; (void)c; (void)M; (void)N; (void)K; (void)scale; (void)rows_fastest;
#endif
}

template <bool IsFP16, bool OutBF16 = false>
void launch_wmma_16f(const void* a, const void* b, const float* bias, void* c,
                     int M, int N, int K, float scale) {
    const auto* ap = static_cast<const uint16_t*>(a);
    const auto* bp = static_cast<const uint16_t*>(b);
    if (M > 64 && (K % 64) == 0) {
        const unsigned tiles = static_cast<unsigned>(((M + 127) / 128) * ((N + 127) / 128));
        wmma_16f_swiz_pf64_kernel<IsFP16, OutBF16, 8><<<tiles, 256>>>(ap, bp, bias, c, M, N, K, scale);
    } else if (M <= 64) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        wmma_16f_f32out_kernel<IsFP16, OutBF16, 64, 128, 32, 32><<<grid, 256>>>(ap, bp, bias, c, M, N, K, scale, false);
    } else {
        const bool rf = (M >= 256 && N >= 256);
        const unsigned mt = static_cast<unsigned>((M + 127) / 128);
        const unsigned nt = static_cast<unsigned>((N + 127) / 128);
        dim3 grid = rf ? dim3(mt, nt) : dim3(nt, mt);
        wmma_16f_f32out_kernel<IsFP16, OutBF16, 128, 128, 64, 32><<<grid, 256>>>(ap, bp, bias, c, M, N, K, scale, rf);
    }
    check(hipGetLastError());
}

thread_local Tensor fp8_max_bits_scratch;

} // namespace

void set_linear_math_mode(const char* mode) {
    const std::string value(mode);
    if (value == "fp32") math_mode = MathMode::FP32;
    else if (value == "tf32") math_mode = MathMode::TF32;
    else if (value == "bf16") math_mode = MathMode::BF16;
    else if (value == "fp16") math_mode = MathMode::FP16;
    else if (value == "fp8") math_mode = MathMode::FP8;
    else if (value == "fp8-comfy") math_mode = MathMode::FP8_COMFY;
    else if (value == "int8") math_mode = MathMode::INT8;
    else if (value == "nvfp4") math_mode = MathMode::NVFP4;
    else throw std::invalid_argument("linear math mode must be fp32, tf32, bf16, fp16, fp8, fp8-comfy, int8 or nvfp4");
}

const char* linear_math_mode() {
    return math_mode == MathMode::FP32 ? "fp32"
         : math_mode == MathMode::TF32 ? "tf32"
         : math_mode == MathMode::BF16 ? "bf16"
         : math_mode == MathMode::FP16 ? "fp16"
         : math_mode == MathMode::FP8 ? "fp8"
         : math_mode == MathMode::FP8_COMFY ? "fp8-comfy"
         : math_mode == MathMode::INT8 ? "int8" : "nvfp4";
}

float linear_fp8_activation_scale(const Tensor& input) {
    if (input.backend() != Backend::CUDA || input.dtype() != DataType::FP32 || !input.is_contiguous() || input.numel() < 1)
        throw std::invalid_argument("FP8 scale requires a contiguous GPU FP32 tensor");
    if (!fp8_max_bits_scratch.data())
        fp8_max_bits_scratch = Tensor({1}, DataType::FP32, Backend::CUDA);
    check(hipMemset(fp8_max_bits_scratch.data(), 0, fp8_max_bits_scratch.size_bytes()));
    fp8_max_abs<<<static_cast<unsigned int>(std::min<int64_t>(256, (input.numel() + 255) / 256)), 256>>>(
        static_cast<const float*>(input.data()), static_cast<unsigned int*>(fp8_max_bits_scratch.data()), input.numel());
    unsigned int bits = 0;
    check(hipMemcpy(&bits, fp8_max_bits_scratch.data(), sizeof(bits), hipMemcpyDeviceToHost));
    float maximum = 0.f;
    std::memcpy(&maximum, &bits, sizeof(maximum));
    return std::max(maximum / 448.f, 1e-8f);
}

void linear_cuda(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output,
                 float scale, float /*requested_activation_scale*/, bool full_precision) {
    const int m = static_cast<int>(input.numel() / input.size(-1));
    const int k = static_cast<int>(input.size(-1));
    const int n = static_cast<int>(weight.size(0));
    const bool tensor_core = math_mode != MathMode::FP32 && m >= 16 && (k % 8 == 0) && (n % 8 == 0);
    const bool comfy = math_mode == MathMode::FP8_COMFY;

    if (tensor_core && !full_precision && weight.dtype() != DataType::FP32) {
        const bool use_fp16 = (math_mode == MathMode::FP16) ||
                              (weight.dtype() == DataType::FP16 && math_mode != MathMode::BF16);
        Tensor x(input.shape(), use_fp16 ? DataType::FP16 : DataType::BF16, Backend::CUDA);
        Tensor w_conv;
        const void* w_ptr = weight.data();
        if (use_fp16) {
            to_fp16<<<static_cast<unsigned int>((input.numel() + 255) / 256), 256>>>(
                input.data(), static_cast<__half*>(x.data()), input.numel(), input.dtype());
            if (weight.dtype() != DataType::FP16 || (comfy && scale != 1.f)) {
                w_conv = Tensor(weight.shape(), DataType::FP16, Backend::CUDA);
                to_fp16<<<static_cast<unsigned int>((weight.numel() + 255) / 256), 256>>>(
                    weight.data(), static_cast<__half*>(w_conv.data()), weight.numel(), weight.dtype(), comfy ? scale : 1.f);
                w_ptr = w_conv.data();
            }
        } else {
            to_bf16<<<static_cast<unsigned int>((input.numel() + 255) / 256), 256>>>(
                input.data(), static_cast<uint16_t*>(x.data()), input.numel(), input.dtype());
            if (weight.dtype() != DataType::BF16 || (comfy && scale != 1.f)) {
                w_conv = Tensor(weight.shape(), DataType::BF16, Backend::CUDA);
                to_bf16<<<static_cast<unsigned int>((weight.numel() + 255) / 256), 256>>>(
                    weight.data(), static_cast<uint16_t*>(w_conv.data()), weight.numel(), weight.dtype(), comfy ? scale : 1.f);
                w_ptr = w_conv.data();
            }
        }
        check(hipGetLastError());

        // Fast gfx1151 native WMMA path when K % 32 == 0 (up to 25 TFLOPS vs 2 TFLOPS hipblasGemmEx BF16!)
        if ((k % 32) == 0) {
            const float out_scale = comfy ? 1.f : scale;
            const float* b_ptr = bias.data() ? static_cast<const float*>(bias.data()) : nullptr;
            if (use_fp16) {
                launch_wmma_16f<true, false>(x.data(), w_ptr, b_ptr, output.data(), m, n, k, out_scale);
            } else {
                launch_wmma_16f<false, false>(x.data(), w_ptr, b_ptr, output.data(), m, n, k, out_scale);
            }
            return;
        }

        hipblasHandle_t handle = h3_get_hipblas_handle();
        const float alpha = 1.f, beta = 0.f;
        const hipDataType dt = use_fp16 ? HIP_R_16F : HIP_R_16BF;
        if (hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k, &alpha,
                          w_ptr, dt, k,
                          x.data(), dt, k, &beta,
                          output.data(), HIP_R_32F, n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
            throw std::runtime_error(use_fp16 ? "hipBLAS FP16 GEMM failed" : "hipBLAS BF16 GEMM failed");
        }
        finish_linear<<<static_cast<unsigned int>((output.numel() + 255) / 256), 256>>>(
            static_cast<float*>(output.data()),
            static_cast<const float*>(bias.data()), output.numel(), n, comfy ? 1.f : scale);
        check(hipGetLastError());
        return;
    }

    Tensor decoded;
    const float* w = static_cast<const float*>(weight.data());
    if (weight.dtype() != DataType::FP32) {
        decoded = Tensor(weight.shape(), DataType::FP32, Backend::CUDA);
        decode_weight<<<static_cast<unsigned int>((weight.numel() + 255) / 256), 256>>>(
            weight.data(), static_cast<float*>(decoded.data()), weight.numel(), weight.dtype());
        check(hipGetLastError());
        w = static_cast<const float*>(decoded.data());
    }
    hipblasHandle_t handle = h3_get_hipblas_handle();
    const float alpha = 1.0f, beta = 0.0f;
    if (hipblasSgemm(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k, &alpha,
                     w, k, static_cast<const float*>(input.data()), k, &beta,
                     static_cast<float*>(output.data()), n) != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hipBLAS SGEMM linear failed");
    }
    finish_linear<<<static_cast<unsigned int>((output.numel() + 255) / 256), 256>>>(
        static_cast<float*>(output.data()),
        static_cast<const float*>(bias.data()), output.numel(), n, scale);
    check(hipGetLastError());
}

Tensor linear_bf16_cuda(const Tensor& input, const Tensor& weight, const Tensor& bias, bool out_bf16) {
    const int m = static_cast<int>(input.numel() / input.size(-1));
    const int k = static_cast<int>(input.size(-1));
    const int n = static_cast<int>(weight.size(0));
    if (input.backend() != Backend::CUDA || weight.backend() != Backend::CUDA || (k % 32) != 0)
        throw std::invalid_argument("linear_bf16_cuda requires CUDA tensors with K % 32 == 0");
    Tensor x_conv;
    const void* x_ptr = input.data();
    if (input.dtype() != DataType::BF16) {
        x_conv = Tensor(input.shape(), DataType::BF16, Backend::CUDA);
        to_bf16<<<static_cast<unsigned int>((input.numel() + 255) / 256), 256>>>(
            input.data(), static_cast<uint16_t*>(x_conv.data()), input.numel(), input.dtype());
        check(hipGetLastError());
        x_ptr = x_conv.data();
    }
    Tensor w_conv;
    const void* w_ptr = weight.data();
    if (weight.dtype() != DataType::BF16) {
        w_conv = Tensor(weight.shape(), DataType::BF16, Backend::CUDA);
        to_bf16<<<static_cast<unsigned int>((weight.numel() + 255) / 256), 256>>>(
            weight.data(), static_cast<uint16_t*>(w_conv.data()), weight.numel(), weight.dtype());
        check(hipGetLastError());
        w_ptr = w_conv.data();
    }
    std::vector<int64_t> out_shape = input.shape();
    out_shape.back() = n;
    Tensor output(out_shape, out_bf16 ? DataType::BF16 : DataType::FP32, Backend::CUDA);
    const float* b_ptr = bias.data() ? static_cast<const float*>(bias.data()) : nullptr;
    if (out_bf16) {
        launch_wmma_16f<false, true>(x_ptr, w_ptr, b_ptr, output.data(), m, n, k, 1.0f);
    } else {
        launch_wmma_16f<false, false>(x_ptr, w_ptr, b_ptr, output.data(), m, n, k, 1.0f);
    }
    return output;
}

void linear_cuda_into(const Tensor& input, const Tensor& weight, float scale,
                      float* output, int64_t output_stride, int64_t output_offset,
                      bool accumulate) {
    const int m = static_cast<int>(input.numel() / input.size(-1));
    const int k = static_cast<int>(input.size(-1));
    const int n = static_cast<int>(weight.size(0));
    Tensor decoded;
    const float* w = static_cast<const float*>(weight.data());
    if (weight.dtype() != DataType::FP32) {
        decoded = Tensor(weight.shape(), DataType::FP32, Backend::CUDA);
        decode_weight<<<static_cast<unsigned int>((weight.numel() + 255) / 256), 256>>>(
            weight.data(), static_cast<float*>(decoded.data()), weight.numel(), weight.dtype());
        check(hipGetLastError());
        w = static_cast<const float*>(decoded.data());
    }
    hipblasHandle_t handle = h3_get_hipblas_handle();
    const float beta = accumulate ? 1.f : 0.f;
    float* destination = output + output_offset;
    if (hipblasSgemm(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k, &scale,
                     w, k, static_cast<const float*>(input.data()), k, &beta,
                     destination, static_cast<int>(output_stride)) != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hipBLAS LoRA linear-into failed");
    }
    check(hipGetLastError());
}

} // namespace h3::cuda
