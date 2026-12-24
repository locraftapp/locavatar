#include "hip/h3_nvfp4_gemm.h"
#include "hip/hip_compat.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace h3::cuda {
namespace {

using h3::hip_dev::I32x4;
using h3::hip_dev::IAcc8;
using h3::hip_dev::bf16_u16_to_f32;
using h3::hip_dev::f32_to_bf16_u16;
using h3::hip_dev::f32_to_fp8_e4m3;
using h3::hip_dev::fp8_e4m3_to_f32;

inline void hip_check(hipError_t status) {
    if (status != hipSuccess)
        throw std::runtime_error(std::string("h3_nvfp4_gemm HIP error: ") + hipGetErrorString(status));
}

struct Int8Scratch {
    Tensor w_i8;
    int64_t w_i8_elems = 0;
    Tensor out_i32;
    int64_t out_i32_elems = 0;
    Tensor x_i8;
    int64_t x_i8_elems = 0;
    Tensor x_row_scale;
    int64_t x_row_scale_elems = 0;
    Tensor tmp_inv_rm;
    Tensor tmp_w_scale;
    int64_t tmp_n = 0;
};
thread_local Int8Scratch int8_ws;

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

// Fast hybrid wave32-shuffle + LDS radix-4 ConvRot-256 (exact parity with convrot_input).
__device__ __forceinline__ float convrot256_hybrid(float v, float* smem256, int tid) {
    const int lane = tid & 31;
    {
        const int part = lane & 3;
        const int base = lane & ~3;
        const float a = __shfl(v, base, 32);
        const float b = __shfl(v, base + 1, 32);
        const float c = __shfl(v, base + 2, 32);
        const float d = __shfl(v, base + 3, 32);
        v = ((part == 3 ? -a : a) + (part == 2 ? -b : b)) + (part == 1 ? -c : c) + (part == 0 ? -d : d);
    }
    {
        const int part = (lane >> 2) & 3;
        const int base = lane - (part << 2);
        const float a = __shfl(v, base, 32);
        const float b = __shfl(v, base + 4, 32);
        const float c = __shfl(v, base + 8, 32);
        const float d = __shfl(v, base + 12, 32);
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
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down(val, off, 32);
    if ((tid & 31) == 0) warp_buf[tid >> 5] = val;
    __syncthreads();
    if (tid == 0) {
        float s = warp_buf[0] + warp_buf[1] + warp_buf[2] + warp_buf[3]
                + warp_buf[4] + warp_buf[5] + warp_buf[6] + warp_buf[7];
        warp_buf[0] = s;
    }
    __syncthreads();
    return warp_buf[0];
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* warp_buf, int tid) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_down(val, off, 32));
    if ((tid & 31) == 0) warp_buf[tid >> 5] = val;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(fmaxf(warp_buf[0], warp_buf[1]), fmaxf(warp_buf[2], warp_buf[3])),
                        fmaxf(fmaxf(warp_buf[4], warp_buf[5]), fmaxf(warp_buf[6], warp_buf[7])));
        warp_buf[0] = m;
    }
    __syncthreads();
    return warp_buf[0];
}

// ============================================================================
// gfx1151 Native iu8 INT8 x INT8 -> INT32 WMMA GEMM Kernels (0 VGPR spills!)
// Pure integer K-loop (per-row scales applied in epilogue -> half the VGPRs!).
// Supports both K64-packed B ([K/64, N, 64]) and row-major B ([N, K]).
// ============================================================================

template <bool BPackedK64, int BM, int BN, int WM, int WN>
__global__ __launch_bounds__((BM / WM) * (BN / WN) * 32) void wmma_i8_i32_kernel(
    const I32x4* __restrict__ a_i8,
    const I32x4* __restrict__ b_i8,
    int32_t* __restrict__ c_i32,
    int M, int N, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int KW = 4; // 64 INT8 elements = 4 I32x4 words
    constexpr int waves_m = BM / WM;
    constexpr int waves_n = BN / WN;
    constexpr int TH = waves_m * waves_n * 32;
    constexpr int fm = WM / 16;
    constexpr int fn = WN / 16;
    constexpr int a_vecs = BM * KW;
    constexpr int b_vecs = BN * KW;
    constexpr int a_loads = (a_vecs + TH - 1) / TH;
    constexpr int b_loads = (b_vecs + TH - 1) / TH;

    __shared__ __align__(16) I32x4 as[BM][KW + 1];
    __shared__ __align__(16) I32x4 bs[BN][KW + 1];

    const int t = threadIdx.x;
    const int wave = t >> 5;
    const int lane = t & 31;
    const int lane16 = lane & 15;
    const int half_lane = lane >> 4;

    // 4-tile M-swizzle for L2/MALL B-matrix reuse
    constexpr uint32_t grp = 4;
    const uint32_t tile = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first_row_tile = (tile / (grp * gridDim.x)) * grp;
    const uint32_t tiles_in_group = min(grp, gridDim.y - first_row_tile);
    const uint32_t in_group = tile % (grp * gridDim.x);
    const int row0 = static_cast<int>(first_row_tile + in_group % tiles_in_group) * BM;
    const int col0 = static_cast<int>(in_group / tiles_in_group) * BN;

    const int wrow = (wave / waves_n) * WM;
    const int wcol = (wave % waves_n) * WN;
    const int stride_k4 = K >> 4; // K / 16 I32x4 words per row
    const int num_kg = K >> 6;    // K / 64

    I32x4 ra[a_loads];
    I32x4 rb[b_loads];

    auto load = [&](int kg) {
        #pragma unroll
        for (int i = 0; i < a_loads; ++i) {
            const int idx = t + i * TH;
            if (a_vecs % TH == 0 || idx < a_vecs) {
                const int r = idx >> 2, k4 = idx & 3;
                const int row = row0 + r;
                ra[i] = (row < M) ? a_i8[size_t(row) * stride_k4 + kg * 4 + k4] : I32x4{};
            }
        }
        #pragma unroll
        for (int i = 0; i < b_loads; ++i) {
            const int idx = t + i * TH;
            if (b_vecs % TH == 0 || idx < b_vecs) {
                const int r = idx >> 2, k4 = idx & 3;
                const int col = col0 + r;
                if constexpr (BPackedK64) {
                    rb[i] = (col < N) ? b_i8[((size_t(kg) * N + col) << 2) + k4] : I32x4{};
                } else {
                    rb[i] = (col < N) ? b_i8[size_t(col) * stride_k4 + kg * 4 + k4] : I32x4{};
                }
            }
        }
    };

    auto store = [&]() {
        #pragma unroll
        for (int i = 0; i < a_loads; ++i) {
            const int idx = t + i * TH;
            if (a_vecs % TH == 0 || idx < a_vecs) {
                const int r = idx >> 2, k4 = idx & 3;
                as[r][k4] = ra[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < b_loads; ++i) {
            const int idx = t + i * TH;
            if (b_vecs % TH == 0 || idx < b_vecs) {
                const int r = idx >> 2, k4 = idx & 3;
                bs[r][k4] = rb[i];
            }
        }
    };

    IAcc8 iacc[fm][fn];
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j)
            iacc[i][j] = IAcc8{};

    load(0);
    store();
    __syncthreads();

    for (int kg = 0; kg < num_kg; ++kg) {
        const bool more = (kg + 1 < num_kg);
        if (more) load(kg + 1);

        #pragma unroll 1
        for (int k = 0; k < KW; ++k) {
            I32x4 fb[fn];
            #pragma unroll
            for (int j = 0; j < fn; ++j)
                fb[j] = bs[wcol + 16 * j + lane16][k];
            #pragma unroll
            for (int i = 0; i < fm; ++i) {
                const I32x4 fa = as[wrow + 16 * i + lane16][k];
                #pragma unroll
                for (int j = 0; j < fn; ++j) {
                    iacc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, fa, true, fb[j], iacc[i][j], false);
                }
            }
        }

        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    c_i32[size_t(row) * N + col] = iacc[i][j][e];
                }
            }
        }
    }
#else
    (void)a_i8; (void)b_i8; (void)c_i32; (void)M; (void)N; (void)K;
#endif
}

// K-parallel small-M INT8 WMMA kernel (M <= 32, K % 64 == 0, 8 waves split K, 0 K-loop barriers!)
template <bool BPackedK64, int BM, int BN, int KWAVES>
__global__ __launch_bounds__(KWAVES * 32) void wmma_i8_i32_smallm_kpar_kernel(
    const I32x4* __restrict__ a_i8,
    const I32x4* __restrict__ b_i8,
    int32_t* __restrict__ c_i32,
    int M, int N, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int fm = BM / 16, fn = BN / 16;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lane16 = lane & 15;
    const int half_lane = lane >> 4;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int stride_k4 = K >> 4;
    const int num_kg = K >> 6;

    IAcc8 iacc[fm][fn];
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j)
            iacc[i][j] = IAcc8{};

    for (int kg = wave; kg < num_kg; kg += KWAVES) {
        #pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            I32x4 fb[fn];
            #pragma unroll
            for (int j = 0; j < fn; ++j) {
                const int col = col0 + 16 * j + lane16;
                if (col < N) {
                    if constexpr (BPackedK64)
                        fb[j] = b_i8[((size_t(kg) * N + col) << 2) + k4];
                    else
                        fb[j] = b_i8[size_t(col) * stride_k4 + kg * 4 + k4];
                } else {
                    fb[j] = I32x4{};
                }
            }
            #pragma unroll
            for (int i = 0; i < fm; ++i) {
                const int row = row0 + 16 * i + lane16;
                const I32x4 fa = (row < M) ? a_i8[size_t(row) * stride_k4 + kg * 4 + k4] : I32x4{};
                #pragma unroll
                for (int j = 0; j < fn; ++j) {
                    iacc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, fa, true, fb[j], iacc[i][j], false);
                }
            }
        }
    }

    __shared__ int32_t red[KWAVES][BM][BN];
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j)
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                red[wave][16 * i + 2 * e + half_lane][16 * j + lane16] = iacc[i][j][e];
    __syncthreads();

    for (int idx = threadIdx.x; idx < BM * BN; idx += KWAVES * 32) {
        const int r = idx / BN, col_l = idx % BN;
        const int row = row0 + r, col = col0 + col_l;
        if (row < M && col < N) {
            int32_t sum = 0;
            #pragma unroll
            for (int w = 0; w < KWAVES; ++w) sum += red[w][r][col_l];
            c_i32[size_t(row) * N + col] = sum;
        }
    }
#else
    (void)a_i8; (void)b_i8; (void)c_i32; (void)M; (void)N; (void)K;
#endif
}

template <bool BPackedK64>
void dispatch_wmma_i8_i32(const int8_t* a_i8, const int8_t* b_i8, int32_t* c_i32,
                          int M, int N, int K) {
    const auto* ap = reinterpret_cast<const I32x4*>(a_i8);
    const auto* bp = reinterpret_cast<const I32x4*>(b_i8);
    if (M <= 32 && K >= 512) {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        wmma_i8_i32_smallm_kpar_kernel<BPackedK64, 32, 32, 8><<<grid, 256>>>(ap, bp, c_i32, M, N, K);
    } else if (M <= 64) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        wmma_i8_i32_kernel<BPackedK64, 64, 128, 32, 32><<<grid, 256>>>(ap, bp, c_i32, M, N, K);
    } else {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        wmma_i8_i32_kernel<BPackedK64, 128, 128, 64, 32><<<grid, 256>>>(ap, bp, c_i32, M, N, K);
    }
    hip_check(hipGetLastError());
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
        mx = fmaxf(mx, fabsf(fp8_e4m3_to_f32(src[g])));
    }
    const float row_max = block_reduce_max_256(mx, warp_buf, tid);
    if (tid == 0) {
        const float safe_max = fmaxf(row_max, 1e-12f);
        inv_row_max_out[row] = (127.0f / 6.0f) / safe_max;
        w_row_scale_out[row] = safe_max * (6.0f / 127.0f) * global_scale;
    }
}

// ============================================================================
// Kernel 2: Direct NVFP4 -> K64-Packed INT8 Unpack ([K/64, N, 64] as uint4)
// 1 thread per 16-element group (8 packed bytes -> 16 INT8 bytes = 1 uint4)
// Written straight into K64-major layout for 100% coalesced WMMA B-loads!
// ============================================================================

__global__ void unpack_nvfp4_to_s8_k64_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ block_scales_fp8,
    const float* __restrict__ inv_row_max,
    uint4* __restrict__ out_k64_u4,
    int64_t total_groups, int n, int num_groups) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_groups) return;
    const int r = static_cast<int>(idx / num_groups);
    const int g = static_cast<int>(idx - int64_t(r) * num_groups); // group of 16 elems along K
    const float qs = fp8_e4m3_to_f32(block_scales_fp8[idx]) * inv_row_max[r];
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
    const int kg = g >> 2;
    const int k4 = g & 3;
    const int64_t dst_idx = ((int64_t(kg) * n + r) << 2) + k4;
    out_k64_u4[dst_idx] = make_uint4(a.x, a.y, b.x, b.y);
}

// ============================================================================
// Kernel 10: GPU-native streaming FAST8 VAE overlap blend + ImageNet denorm -> RGB24
// ============================================================================

__global__ void vae_stream_blend_rgb24_kernel(
    const float* __restrict__ decoded_28,
    const float* __restrict__ prev_overlap,
    uint8_t* __restrict__ out_rgb24,
    int emit_frames, int64_t frame_elems) {
    const int64_t total = int64_t(emit_frames) * frame_elems;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int f = static_cast<int>(idx / frame_elems);
    const int64_t p = idx - int64_t(f) * frame_elems;
    float v = decoded_28[int64_t(f + 3) * frame_elems + p];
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
    HIP_DYNAMIC_SHARED(uint8_t, dyn_smem);
    uint16_t* row_bf16 = reinterpret_cast<uint16_t*>(dyn_smem);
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
        else v = bf16_u16_to_f32(src[col]);
        const float r = convrot256_hybrid(v, smem256, tid);
        row_bf16[col] = f32_to_bf16_u16(r);
        amax = fmaxf(amax, fabsf(r));
    }

    const float row_max = block_reduce_max_256(amax, warp_buf, tid);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-8f);
    if (tid == 0) x_row_scale[row] = scale;
    const float inv_scale = 1.0f / scale;

    for (int i = tid; i < vec4_count; i += 256) {
        const int c = i << 2;
        dst_u32[i] = pack_s8x4_clamped(
            bf16_u16_to_f32(row_bf16[c]) * inv_scale,
            bf16_u16_to_f32(row_bf16[c + 1]) * inv_scale,
            bf16_u16_to_f32(row_bf16[c + 2]) * inv_scale,
            bf16_u16_to_f32(row_bf16[c + 3]) * inv_scale);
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
    HIP_DYNAMIC_SHARED(uint8_t, dyn_smem);
    uint16_t* row_bf16 = reinterpret_cast<uint16_t*>(dyn_smem);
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
        row_bf16[col] = f32_to_bf16_u16(r);
        amax = fmaxf(amax, fabsf(r));
    }

    const float row_max = block_reduce_max_256(amax, warp_buf, tid);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-8f);
    if (tid == 0) x_row_scale[row] = scale;
    const float inv_scale = 1.0f / scale;

    for (int i = tid; i < vec4_count; i += 256) {
        const int c = i << 2;
        dst_u32[i] = pack_s8x4_clamped(
            bf16_u16_to_f32(row_bf16[c]) * inv_scale,
            bf16_u16_to_f32(row_bf16[c + 1]) * inv_scale,
            bf16_u16_to_f32(row_bf16[c + 2]) * inv_scale,
            bf16_u16_to_f32(row_bf16[c + 3]) * inv_scale);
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
    uint16_t* __restrict__ q_rot,
    uint8_t* __restrict__ k_out,
    uint8_t* __restrict__ v_out,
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
    q_rot[dst] = f32_to_bf16_u16(qr);
    k_out[dst] = f32_to_fp8_e4m3(fmaxf(-448.f, fminf(448.f, kr)));
    v_out[dst] = f32_to_fp8_e4m3(fmaxf(-448.f, fminf(448.f, vv)));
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
    HIP_DYNAMIC_SHARED(uint8_t, dyn_smem);
    uint16_t* row_bf16 = reinterpret_cast<uint16_t*>(dyn_smem);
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
        const float act = (gate / (1.0f + expf(-gate))) * val;
        const float r = convrot256_hybrid(act, smem256, tid);
        row_bf16[col] = f32_to_bf16_u16(r);
        amax = fmaxf(amax, fabsf(r));
    }

    const float row_max = block_reduce_max_256(amax, warp_buf, tid);
    const float scale = fmaxf(row_max * (1.0f / 127.0f), 1e-8f);
    if (tid == 0) x_scale_out[row] = scale;
    const float inv_scale = 1.0f / scale;

    for (int i = tid; i < vec4_count; i += 256) {
        const int c = i << 2;
        dst_u32[i] = pack_s8x4_clamped(
            bf16_u16_to_f32(row_bf16[c]) * inv_scale,
            bf16_u16_to_f32(row_bf16[c + 1]) * inv_scale,
            bf16_u16_to_f32(row_bf16[c + 2]) * inv_scale,
            bf16_u16_to_f32(row_bf16[c + 3]) * inv_scale);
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

} // namespace

bool nvfp4_int8_tc_available() {
    return true;
}

void h3_int8_gemm_i32_rowmajor(const int8_t* a_i8, const int8_t* b_i8, int32_t* c_i32,
                               int M, int N, int K) {
    if (K % 64 != 0) throw std::invalid_argument("h3_int8_gemm_i32_rowmajor requires K % 64 == 0");
    dispatch_wmma_i8_i32<false>(a_i8, b_i8, c_i32, M, N, K);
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
    hip_check(hipGetLastError());
}

void h3_convrot_quantize_s8_rowwise(const Tensor& input, Tensor& x_i8, Tensor& x_row_scale) {
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int m_pad = (m + 15) & ~15;
    if (k % 256 != 0 || k > 28672)
        throw std::invalid_argument("h3_convrot_quantize_s8_rowwise requires K%256==0 and K<=28672");
    const size_t smem = size_t(k) * sizeof(uint16_t);
    if (input.dtype() == DataType::FP32) {
        convrot_quantize_s8_rowwise_kernel<float><<<m_pad, 256, smem>>>(
            static_cast<const float*>(input.data()),
            static_cast<int8_t*>(x_i8.data()),
            static_cast<float*>(x_row_scale.data()), m, k);
    } else if (input.dtype() == DataType::BF16) {
        convrot_quantize_s8_rowwise_kernel<uint16_t><<<m_pad, 256, smem>>>(
            static_cast<const uint16_t*>(input.data()),
            static_cast<int8_t*>(x_i8.data()),
            static_cast<float*>(x_row_scale.data()), m, k);
    } else {
        throw std::invalid_argument("h3_convrot_quantize_s8_rowwise supports FP32 or BF16");
    }
    hip_check(hipGetLastError());
}

void h3_rms_modulate_convrot_s8_rowwise(const Tensor& input, const Tensor& norm_weight,
                                        const Tensor& mods, const Tensor& indices, int mod_offset,
                                        Tensor& x_i8, Tensor& x_row_scale) {
    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int m_pad = (m + 15) & ~15;
    if (input.dtype() != DataType::FP32 || k % 256 != 0 || k > 16384)
        throw std::invalid_argument("Invalid h3_rms_modulate_convrot_s8_rowwise inputs");
    const size_t smem = size_t(k) * sizeof(uint16_t);
    rms_modulate_convrot_s8_rowwise_kernel<<<m_pad, 256, smem>>>(
        static_cast<const float*>(input.data()),
        static_cast<const float*>(norm_weight.data()),
        static_cast<const float*>(mods.data()),
        static_cast<const int*>(indices.data()),
        mod_offset,
        static_cast<int8_t*>(x_i8.data()),
        static_cast<float*>(x_row_scale.data()), m, k);
    hip_check(hipGetLastError());
}

void h3_nvfp4_unpack_to_int8(const Tensor& packed_weight, const Tensor& block_scales_fp8,
                             const Tensor& inv_row_max, Tensor& out_i8) {
    const int n = static_cast<int>(packed_weight.size(0));
    const int k = static_cast<int>(packed_weight.size(1) * 2);
    const int num_groups = k / 16;
    const int64_t total_groups = int64_t(n) * num_groups;
    unpack_nvfp4_to_s8_k64_kernel<<<static_cast<unsigned int>((total_groups + 255) / 256), 256>>>(
        static_cast<const uint8_t*>(packed_weight.data()),
        static_cast<const uint8_t*>(block_scales_fp8.data()),
        static_cast<const float*>(inv_row_max.data()),
        static_cast<uint4*>(out_i8.data()),
        total_groups, n, num_groups);
    hip_check(hipGetLastError());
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

    const int8_t* w_ptr = nullptr;
    if (cached_w_i8 && cached_w_i8->data()) {
        w_ptr = static_cast<const int8_t*>(cached_w_i8->data());
    } else {
        const int64_t w_elems = int64_t(n) * k;
        if (int8_ws.w_i8_elems < w_elems) {
            int8_ws.w_i8 = Tensor({w_elems}, DataType::INT8, Backend::CUDA);
            int8_ws.w_i8_elems = w_elems;
        }
        h3_nvfp4_unpack_to_int8(packed_weight, block_scales_fp8, inv_row_max, int8_ws.w_i8);
        w_ptr = static_cast<const int8_t*>(int8_ws.w_i8.data());
    }

    const int64_t out_elems = int64_t(m_pad) * n;
    if (int8_ws.out_i32_elems < out_elems) {
        int8_ws.out_i32 = Tensor({out_elems}, DataType::FP32, Backend::CUDA);
        int8_ws.out_i32_elems = out_elems;
    }

    dispatch_wmma_i8_i32<true>(
        static_cast<const int8_t*>(x_i8.data()),
        w_ptr,
        static_cast<int32_t*>(int8_ws.out_i32.data()),
        m, n, k);
    return static_cast<const int32_t*>(int8_ws.out_i32.data());
}

Tensor h3_vae_stream_blend_rgb24(const Tensor& decoded_28_gpu, Tensor& overlap_gpu,
                                 bool is_last, int max_frames) {
    const int oh = static_cast<int>(decoded_28_gpu.size(1));
    const int ow = static_cast<int>(decoded_28_gpu.size(2));
    const int64_t frame_elems = int64_t(oh) * ow * 3;
    const int take = std::min(17, max_frames);
    const int tail = (is_last && take < max_frames) ? std::min(5, max_frames - take) : 0;
    const int emit_frames = take + tail;
    Tensor rgb_gpu({emit_frames, oh, ow, 3}, DataType::UINT8, Backend::CUDA);
    const int64_t total = int64_t(emit_frames) * frame_elems;
    vae_stream_blend_rgb24_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256>>>(
        static_cast<const float*>(decoded_28_gpu.data()),
        overlap_gpu.data() ? static_cast<const float*>(overlap_gpu.data()) : nullptr,
        static_cast<uint8_t*>(rgb_gpu.data()),
        emit_frames, frame_elems);
    hip_check(hipGetLastError());
    if (!overlap_gpu.data() || overlap_gpu.size(1) != oh || overlap_gpu.size(2) != ow) {
        overlap_gpu = Tensor({5, oh, ow, 3}, DataType::FP32, Backend::CUDA);
    }
    hip_check(hipMemcpyAsync(overlap_gpu.data(),
                             static_cast<const float*>(decoded_28_gpu.data()) + 23 * frame_elems,
                             5 * frame_elems * sizeof(float), hipMemcpyDeviceToDevice, nullptr));
    return rgb_gpu;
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
    hip_check(hipGetLastError());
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
    hip_check(hipGetLastError());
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
        static_cast<uint16_t*>(q_rot_out.data()),
        static_cast<uint8_t*>(k_out.data()),
        static_cast<uint8_t*>(v_out.data()),
        tokens, rope_k);
    hip_check(hipGetLastError());
}

void h3_dequant_i32_swiglu_convrot_s8_rowwise(const int32_t* fc1_i32, const Tensor& fc1_x_scale,
                                              const Tensor& fc1_w_scale, const Tensor& fc1_bias,
                                              int m, int inner_k,
                                              Tensor& x_i8_out, Tensor& x_row_scale_out) {
    const int m_pad = (m + 15) & ~15;
    const size_t smem = size_t(inner_k) * sizeof(uint16_t);
    dequant_i32_swiglu_convrot_s8_rowwise_kernel<<<m_pad, 256, smem>>>(
        fc1_i32,
        static_cast<const float*>(fc1_x_scale.data()),
        static_cast<const float*>(fc1_w_scale.data()),
        fc1_bias.data() ? static_cast<const float*>(fc1_bias.data()) : nullptr,
        m, inner_k,
        static_cast<int8_t*>(x_i8_out.data()),
        static_cast<float*>(x_row_scale_out.data()));
    hip_check(hipGetLastError());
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
    renoise_inplace_gpu_kernel<<<static_cast<unsigned int>((quads + 255) / 256), 256>>>(
        static_cast<float*>(x.data()),
        static_cast<const float*>(velocity.data()),
        count, sigma, sigma_next, seed, step_salt);
    hip_check(hipGetLastError());
}

} // namespace h3::cuda
