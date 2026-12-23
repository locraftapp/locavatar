#include "hip/gfx1151_wmma.h"
#include "core/hip_runtime_ctx.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace h3::hip::wmma {
namespace {

using Bf16x16 = short __attribute__((ext_vector_type(16), aligned(16)));
using Half16  = _Float16 __attribute__((ext_vector_type(16), aligned(16)));
using Acc8    = float __attribute__((ext_vector_type(8)));
using I32x4   = int32_t __attribute__((ext_vector_type(4), aligned(16)));
using I32x2   = int32_t __attribute__((ext_vector_type(2), aligned(8)));
using IAcc8   = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t unpack4_i4_to_i8(uint16_t two_bytes) {
    // Low nibble -> even element, high nibble -> odd element; 4-bit two's complement [-8, 7].
    const uint32_t tb = static_cast<uint32_t>(two_bytes);
    const uint32_t u = (tb & 0x000Fu) | ((tb & 0x00F0u) << 4) | ((tb & 0x0F00u) << 8) | ((tb & 0xF000u) << 12);
    const uint32_t m = (u & 0x08080808u) >> 3;
    return u | (m * 0xF0u);
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ uint16_t f32_to_bf16(float v) {
    uint32_t u = __float_as_uint(v);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

inline void check_launch(const char* name) {
    h3::hip_check(hipGetLastError(), name);
}

// ============================================================================
// Templated BF16 / W8A16 / W4A16 WMMA GEMM (K % 32 == 0 fast path)
// Mode: 0 = BF16, 1 = W8A16 (INT8 + FP32 scale), 2 = W4A16 (UINT8 + FP16 scale)
// Tile sizes:
//   Large M: BM=128, BN=128, WM=64, WN=32 (8 waves = 256 threads)
//   Med   M: BM=64,  BN=128, WM=32, WN=32 (8 waves = 256 threads)
//   Small M: BM=32,  BN=128, WM=16, WN=32 (8 waves = 256 threads)
// ============================================================================
template <int Mode, int BM, int BN, int WM, int WN>
__global__ __launch_bounds__((BM / WM) * (BN / WN) * 32) void wmma_bf16_kernel(
    const uint16_t* __restrict__ a, const void* __restrict__ b, const void* __restrict__ b_sc,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ c,
    int M, int N, int K, int group_shift, bool rows_fastest) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BK = 32, PAD = 8;
    constexpr int waves_m = BM / WM, waves_n = BN / WN;
    constexpr int TH = waves_m * waves_n * 32;
    constexpr int fm = WM / 16, fn = WN / 16;
    constexpr int a_vecs = (BM * BK) / 8; // number of 8-element chunks in A tile
    constexpr int b_vecs = (BN * BK) / 8; // number of 8-element chunks in B tile
    constexpr int a_loads = (a_vecs + TH - 1) / TH;
    constexpr int b_loads = (b_vecs + TH - 1) / TH;

    __shared__ __align__(16) uint16_t as[2][BM][BK + PAD];
    __shared__ __align__(16) uint16_t bs[2][BN][BK + PAD];

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int row0 = (rows_fastest ? blockIdx.x : blockIdx.y) * BM;
    const int col0 = (rows_fastest ? blockIdx.y : blockIdx.x) * BN;
    const int wrow = (wave / waves_n) * WM;
    const int wcol = (wave % waves_n) * WN;
    const int num_g = K >> group_shift;
    const int k_half = K >> 1;

    uint4 ra[a_loads];
    uint4 rb0[b_loads];
    uint2 rb1[b_loads];
    uint32_t rb2[b_loads];
    float rsc[b_loads];

    auto load = [&](int k0) {
        const int g = k0 >> group_shift;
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
                if constexpr (Mode == 0) {
                    rb0[i] = (col0 + r < N && k0 + c8 < K)
                        ? *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(b) + size_t(col0 + r) * K + k0 + c8)
                        : uint4{};
                } else if constexpr (Mode == 1) {
                    if (col0 + r < N && k0 + c8 < K) {
                        rb1[i] = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(b) + size_t(col0 + r) * K + k0 + c8);
                        rsc[i] = static_cast<const float*>(b_sc)[size_t(col0 + r) * num_g + g];
                    } else {
                        rb1[i] = uint2{};
                        rsc[i] = 0.f;
                    }
                } else {
                    if (col0 + r < N && k0 + c8 < K) {
                        rb2[i] = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(b) + size_t(col0 + r) * k_half + ((k0 + c8) >> 1));
                        rsc[i] = __half2float(static_cast<const __half*>(b_sc)[size_t(col0 + r) * num_g + g]);
                    } else {
                        rb2[i] = 0u;
                        rsc[i] = 0.f;
                    }
                }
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
                if constexpr (Mode == 0) {
                    *reinterpret_cast<uint4*>(&bs[buf][r][c8]) = rb0[i];
                } else if constexpr (Mode == 1) {
                    const int8_t* bytes = reinterpret_cast<const int8_t*>(&rb1[i]);
                    const float sc = rsc[i];
                    uint16_t up[8];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) up[u] = f32_to_bf16(float(bytes[u]) * sc);
                    *reinterpret_cast<uint4*>(&bs[buf][r][c8]) = *reinterpret_cast<const uint4*>(up);
                } else {
                    const uint32_t word = rb2[i];
                    const float sc = rsc[i];
                    uint16_t up[8];
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t byte = (word >> (u * 8)) & 0xffu;
                        up[2 * u]     = f32_to_bf16((int((byte & 15u) ^ 8u) - 8) * sc);
                        up[2 * u + 1] = f32_to_bf16((int((byte >> 4) ^ 8u) - 8) * sc);
                    }
                    *reinterpret_cast<uint4*>(&bs[buf][r][c8]) = *reinterpret_cast<const uint4*>(up);
                }
            }
        }
    };

    Acc8 acc[fm][fn];
    for (auto& r : acc) for (auto& x : r) x = Acc8{};
    load(0);
    store(0);
    __syncthreads();

    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load(k0 + BK);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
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
        if (more) store(buf ^ 1);
        __syncthreads();
        buf ^= 1;
    }

    const int half_lane = lane >> 4;
    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? bf16_to_f32(bias[col]) : 0.f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    float val = acc[i][j][e];
                    if (bias) val = bf16_to_f32(f32_to_bf16(val)) + bv;
                    c[size_t(row) * N + col] = f32_to_bf16(val);
                }
            }
        }
    }
#endif
}

// General-K BF16 WMMA (handles arbitrary K not divisible by 32, e.g., VAE conv3d K=324 or patch_embed K=48)
template <int BM, int BN, int WM, int WN>
__global__ __launch_bounds__((BM / WM) * (BN / WN) * 32) void wmma_bf16_anyk_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ c, int M, int N, int K, bool rows_fastest) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BK = 32, PAD = 8;
    constexpr int waves_m = BM / WM, waves_n = BN / WN;
    constexpr int TH = waves_m * waves_n * 32;
    constexpr int fm = WM / 16, fn = WN / 16;

    __shared__ __align__(16) uint16_t as[BM][BK + PAD];
    __shared__ __align__(16) uint16_t bs[BN][BK + PAD];

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int row0 = (rows_fastest ? blockIdx.x : blockIdx.y) * BM;
    const int col0 = (rows_fastest ? blockIdx.y : blockIdx.x) * BN;
    const int wrow = (wave / waves_n) * WM;
    const int wcol = (wave % waves_n) * WN;

    Acc8 acc[fm][fn];
    for (auto& r : acc) for (auto& x : r) x = Acc8{};

    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int idx = t; idx < BM * BK; idx += TH) {
            const int r = idx / BK, kk = idx % BK;
            as[r][kk] = (row0 + r < M && k0 + kk < K) ? a[size_t(row0 + r) * K + k0 + kk] : 0u;
        }
        for (int idx = t; idx < BN * BK; idx += TH) {
            const int r = idx / BK, kk = idx % BK;
            bs[r][kk] = (col0 + r < N && k0 + kk < K) ? b[size_t(col0 + r) * K + k0 + kk] : 0u;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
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
        __syncthreads();
    }

    const int half_lane = lane >> 4;
    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? bf16_to_f32(bias[col]) : 0.f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    float val = acc[i][j][e];
                    if (bias) val = bf16_to_f32(f32_to_bf16(val)) + bv;
                    c[size_t(row) * N + col] = f32_to_bf16(val);
                }
            }
        }
    }
#endif
}

// ============================================================================
// FP16 WMMA GEMM with Fused Bias + LeakyReLU (NanoVSR)
// ============================================================================
template <int BM, int BN, int WM, int WN, bool FastK32>
__global__ __launch_bounds__((BM / WM) * (BN / WN) * 32) void wmma_fp16_kernel(
    const _Float16* __restrict__ a, const _Float16* __restrict__ b, const _Float16* __restrict__ bias,
    _Float16* __restrict__ c, int M, int N, int K, bool apply_lrelu, float slope, bool rows_fastest) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BK = 32, PAD = 8;
    constexpr int waves_m = BM / WM, waves_n = BN / WN;
    constexpr int TH = waves_m * waves_n * 32;
    constexpr int fm = WM / 16, fn = WN / 16;

    __shared__ __align__(16) _Float16 as[2][BM][BK + PAD];
    __shared__ __align__(16) _Float16 bs[2][BN][BK + PAD];

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int row0 = (rows_fastest ? blockIdx.x : blockIdx.y) * BM;
    const int col0 = (rows_fastest ? blockIdx.y : blockIdx.x) * BN;
    const int wrow = (wave / waves_n) * WM;
    const int wcol = (wave % waves_n) * WN;

    Acc8 acc[fm][fn];
    for (auto& r : acc) for (auto& x : r) x = Acc8{};

    if constexpr (FastK32) {
        constexpr int a_vecs = (BM * BK) / 8, b_vecs = (BN * BK) / 8;
        constexpr int a_loads = (a_vecs + TH - 1) / TH, b_loads = (b_vecs + TH - 1) / TH;
        uint4 ra[a_loads], rb[b_loads];
        auto load = [&](int k0) {
            #pragma unroll
            for (int i = 0; i < a_loads; ++i) {
                const int idx = t + i * TH;
                if (a_vecs % TH == 0 || idx < a_vecs) {
                    const int r = idx >> 2, c8 = (idx & 3) << 3;
                    ra[i] = (row0 + r < M && k0 + c8 < K) ? *reinterpret_cast<const uint4*>(a + size_t(row0 + r) * K + k0 + c8) : uint4{};
                }
            }
            #pragma unroll
            for (int i = 0; i < b_loads; ++i) {
                const int idx = t + i * TH;
                if (b_vecs % TH == 0 || idx < b_vecs) {
                    const int r = idx >> 2, c8 = (idx & 3) << 3;
                    rb[i] = (col0 + r < N && k0 + c8 < K) ? *reinterpret_cast<const uint4*>(b + size_t(col0 + r) * K + k0 + c8) : uint4{};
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
        load(0); store(0); __syncthreads();
        int buf = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool more = (k0 + BK < K);
            if (more) load(k0 + BK);
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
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
            }
            if (more) store(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += BK) {
            for (int idx = t; idx < BM * BK; idx += TH) {
                const int r = idx / BK, kk = idx % BK;
                as[0][r][kk] = (row0 + r < M && k0 + kk < K) ? a[size_t(row0 + r) * K + k0 + kk] : static_cast<_Float16>(0.f);
            }
            for (int idx = t; idx < BN * BK; idx += TH) {
                const int r = idx / BK, kk = idx % BK;
                bs[0][r][kk] = (col0 + r < N && k0 + kk < K) ? b[size_t(col0 + r) * K + k0 + kk] : static_cast<_Float16>(0.f);
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                Half16 fb[fn];
                #pragma unroll
                for (int j = 0; j < fn; ++j)
                    fb[j] = *reinterpret_cast<const Half16*>(&bs[0][wcol + 16 * j + lane16][kk]);
                #pragma unroll
                for (int i = 0; i < fm; ++i) {
                    const Half16 fa = *reinterpret_cast<const Half16*>(&as[0][wrow + 16 * i + lane16][kk]);
                    #pragma unroll
                    for (int j = 0; j < fn; ++j)
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, fb[j], acc[i][j]);
                }
            }
            __syncthreads();
        }
    }

    const int half_lane = lane >> 4;
    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? static_cast<float>(bias[col]) : 0.f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    float v = acc[i][j][e] + bv;
                    if (apply_lrelu && v < 0.f) v *= slope;
                    c[size_t(row) * N + col] = static_cast<_Float16>(v);
                }
            }
        }
    }
#endif
}

// ============================================================================
// BF16 WMMA FlashAttention (head_dim == 128, rectangular Q != K)
// Inputs: Q [H, Q, 128], K [H, K, 128], V [H, K, 128] (all BF16)
// Output: Out [Q, H * 128] (BF16, token-major!)
// ============================================================================
template <int WAVES, int KC>
__global__ __launch_bounds__(WAVES * 32) void flash_attn_bf16_h128_kernel(
    const uint16_t* __restrict__ q_ptr, const uint16_t* __restrict__ k_ptr,
    const uint16_t* __restrict__ v_ptr, uint16_t* __restrict__ out_ptr,
    int H, int Q_len, int K_len) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int D = 128, TILES = D / 16, KEY_TILES = KC / 16;
    constexpr int TH = WAVES * 32;
    __shared__ __align__(16) uint16_t sk[KC][D + 8];
    __shared__ __align__(16) uint16_t sv[D][KC + 8];
    __shared__ __align__(16) uint16_t sp[WAVES][16][KC + 8];

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = lane & 15;
    const int odd = lane >> 4;
    const int head = blockIdx.y;
    const int q0 = blockIdx.x * WAVES * 16 + wave * 16;

    const size_t q_base = size_t(head) * Q_len * D;
    const size_t kv_base = size_t(head) * K_len * D;
    const float scale_log2 = rsqrtf(float(D)) * 1.4426950408889634f;

    Bf16x16 q[TILES];
    #pragma unroll
    for (int d = 0; d < TILES; ++d) {
        q[d] = (q0 + col < Q_len)
            ? *reinterpret_cast<const Bf16x16*>(q_ptr + q_base + size_t(q0 + col) * D + d * 16)
            : Bf16x16{};
    }

    Acc8 acc[TILES];
    #pragma unroll
    for (int d = 0; d < TILES; ++d) acc[d] = Acc8{};
    Acc8 peak, mass{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) peak[i] = -INFINITY;

    for (int first = 0; first < K_len; first += KC) {
        __syncthreads();
        // Load K tile [KC, 128] using uint4 (8 BF16s per load)
        for (int i = threadIdx.x; i < KC * (D / 8); i += TH) {
            const int r = i / (D / 8), c8 = (i % (D / 8)) * 8;
            *reinterpret_cast<uint4*>(&sk[r][c8]) = (first + r < K_len)
                ? *reinterpret_cast<const uint4*>(k_ptr + kv_base + size_t(first + r) * D + c8)
                : uint4{};
        }
        // Load V tile [KC, 128] and transpose into sv[128][KC + 8] on-the-fly
        for (int i = threadIdx.x; i < KC * (D / 4); i += TH) {
            const int r = i / (D / 4), c4 = (i % (D / 4)) * 4;
            uint2 v4 = (first + r < K_len)
                ? *reinterpret_cast<const uint2*>(v_ptr + kv_base + size_t(first + r) * D + c4)
                : uint2{};
            const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v4);
            #pragma unroll
            for (int u = 0; u < 4; ++u) sv[c4 + u][r] = vp[u];
        }
        __syncthreads();

        // S = Q * K^T -> [16, KC]
        Acc8 s[KEY_TILES];
        #pragma unroll
        for (int t = 0; t < KEY_TILES; ++t) {
            s[t] = Acc8{};
            #pragma unroll
            for (int d = 0; d < TILES; ++d) {
                const Bf16x16 kb = *reinterpret_cast<const Bf16x16*>(&sk[t * 16 + col][d * 16]);
                s[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q[d], kb, s[t]);
            }
        }

        // Online FP32 softmax using single-instruction hardware exp2f
        Acc8 factor;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x[KEY_TILES];
            float largest = peak[i];
            #pragma unroll
            for (int t = 0; t < KEY_TILES; ++t) {
                x[t] = (first + t * 16 + col < K_len) ? (s[t][i] * scale_log2) : -INFINITY;
                float m = x[t];
                #pragma unroll
                for (int o = 1; o < 16; o <<= 1) m = fmaxf(m, __shfl_xor(m, o, 16));
                largest = fmaxf(largest, m);
            }
            factor[i] = exp2f(peak[i] - largest);
            peak[i] = largest;
            float sum = 0.f;
            #pragma unroll
            for (int t = 0; t < KEY_TILES; ++t) {
                const float p = (first + t * 16 + col < K_len) ? exp2f(x[t] - largest) : 0.f;
                sp[wave][2 * i + odd][t * 16 + col] = f32_to_bf16(p);
                sum += p;
            }
            #pragma unroll
            for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor(sum, o, 16);
            mass[i] = mass[i] * factor[i] + sum;
        }
        __builtin_amdgcn_wave_barrier();

        // O = O * factor + P * V
        #pragma unroll
        for (int d = 0; d < TILES; ++d) {
            Acc8 a = acc[d] * factor;
            #pragma unroll
            for (int t = 0; t < KEY_TILES; ++t) {
                const Bf16x16 pf = *reinterpret_cast<const Bf16x16*>(&sp[wave][col][t * 16]);
                const Bf16x16 vf = *reinterpret_cast<const Bf16x16*>(&sv[d * 16 + col][t * 16]);
                a = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf, vf, a);
            }
            acc[d] = a;
        }
    }

    // Store directly to [Q, H * 128] BF16
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = q0 + 2 * i + odd;
        if (row >= Q_len) continue;
        const float inv = (mass[i] > 0.f) ? (1.f / mass[i]) : 0.f;
        uint16_t* dst = out_ptr + (size_t(row) * H + head) * D;
        #pragma unroll
        for (int d = 0; d < TILES; ++d) {
            dst[d * 16 + col] = f32_to_bf16(acc[d][i] * inv);
        }
    }
#endif
}

template <int Mode, int BM, int BN, int KWAVES>
__global__ __launch_bounds__(KWAVES * 32) void wmma_smallm_kpar_kernel(
    const uint16_t* __restrict__ a, const void* __restrict__ b, const void* __restrict__ b_sc,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ c,
    int M, int N, int K, int group_shift);

template <int Mode>
void dispatch_bf16_fast(const void* a, const void* b, const void* b_sc, const void* bias,
                        void* c, int M, int N, int K, int group_shift) {
    const auto* ap = static_cast<const uint16_t*>(a);
    const auto* bp = static_cast<const uint16_t*>(bias);
    auto* cp = static_cast<uint16_t*>(c);
    if (M <= 32) {
        if (K >= 512 && (K % 16 == 0)) {
            dim3 grid((N + 31) / 32, (M + 31) / 32);
            wmma_smallm_kpar_kernel<Mode, 32, 32, 8><<<grid, 256>>>(ap, b, b_sc, bp, cp, M, N, K, group_shift);
        } else {
            const bool rf = false;
            dim3 grid((N + 63) / 64, (M + 31) / 32);
            wmma_bf16_kernel<Mode, 32, 64, 16, 16><<<grid, 256>>>(ap, b, b_sc, bp, cp, M, N, K, group_shift, rf);
        }
    } else if (M <= 64) {
        const bool rf = false;
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        wmma_bf16_kernel<Mode, 64, 128, 32, 32><<<grid, 256>>>(ap, b, b_sc, bp, cp, M, N, K, group_shift, rf);
    } else if (Mode == 0 && N <= 64) {
        dim3 grid((M + 127) / 128, (N + 63) / 64);
        wmma_bf16_kernel<Mode, 128, 64, 32, 32><<<grid, 256>>>(ap, b, b_sc, bp, cp, M, N, K, group_shift, true);
    } else {
        // rows_fastest lets all M-tiles share the same B column tile in L2/MALL cache!
        const bool rf = (M >= 256 && N >= 256);
        const unsigned mt = static_cast<unsigned>((M + 127) / 128);
        const unsigned nt = static_cast<unsigned>((N + 127) / 128);
        dim3 grid = rf ? dim3(mt, nt) : dim3(nt, mt);
        wmma_bf16_kernel<Mode, 128, 128, 64, 32><<<grid, 256>>>(ap, b, b_sc, bp, cp, M, N, K, group_shift, rf);
    }
    check_launch("wmma_bf16_fast");
}

// ============================================================================
// K-Parallel Small-M WMMA Kernel (M <= 32, K % 16 == 0, K >= 512)
// Zero barriers inside the K-loop! 8 waves split K, single LDS reduction at end.
// 5x faster than standard tiled GEMM for audio_prep / a_qkv / a_mlp / T5-Gemma!
// ============================================================================
template <int Mode, int BM, int BN, int KWAVES>
__global__ __launch_bounds__(KWAVES * 32) void wmma_smallm_kpar_kernel(
    const uint16_t* __restrict__ a, const void* __restrict__ b, const void* __restrict__ b_sc,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ c,
    int M, int N, int K, int group_shift) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int fm = BM / 16, fn = BN / 16;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lane16 = lane & 15;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int num_g = K >> group_shift, k_half = K >> 1;

    Acc8 acc[fm][fn];
    for (auto& r : acc) for (auto& x : r) x = Acc8{};

    for (int k0 = wave * 16; k0 < K; k0 += KWAVES * 16) {
        const int g = k0 >> group_shift;
        Bf16x16 fb[fn];
        #pragma unroll
        for (int j = 0; j < fn; ++j) {
            const int col = col0 + 16 * j + lane16;
            if (col < N) {
                if constexpr (Mode == 0) {
                    fb[j] = *reinterpret_cast<const Bf16x16*>(static_cast<const uint16_t*>(b) + size_t(col) * K + k0);
                } else if constexpr (Mode == 1) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(static_cast<const int8_t*>(b) + size_t(col) * K + k0);
                    const int8_t* bp = reinterpret_cast<const int8_t*>(&raw);
                    const float sc = static_cast<const float*>(b_sc)[size_t(col) * num_g + g];
                    uint16_t up[16];
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) up[u] = f32_to_bf16(float(bp[u]) * sc);
                    fb[j] = *reinterpret_cast<const Bf16x16*>(up);
                } else {
                    const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(b) + size_t(col) * k_half + (k0 >> 1));
                    const uint8_t* bp = reinterpret_cast<const uint8_t*>(&raw);
                    const float sc = __half2float(static_cast<const __half*>(b_sc)[size_t(col) * num_g + g]);
                    uint16_t up[16];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const uint32_t byte = bp[u];
                        up[2 * u]     = f32_to_bf16((int((byte & 15u) ^ 8u) - 8) * sc);
                        up[2 * u + 1] = f32_to_bf16((int((byte >> 4) ^ 8u) - 8) * sc);
                    }
                    fb[j] = *reinterpret_cast<const Bf16x16*>(up);
                }
            } else {
                fb[j] = Bf16x16{};
            }
        }
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            const int row = row0 + 16 * i + lane16;
            const Bf16x16 fa = (row < M)
                ? *reinterpret_cast<const Bf16x16*>(a + size_t(row) * K + k0)
                : Bf16x16{};
            #pragma unroll
            for (int j = 0; j < fn; ++j)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb[j], acc[i][j]);
        }
    }

    __shared__ float red[KWAVES][BM][BN];
    const int half_lane = lane >> 4;
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j)
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                red[wave][16 * i + 2 * e + half_lane][16 * j + lane16] = acc[i][j][e];
    __syncthreads();

    for (int idx = threadIdx.x; idx < BM * BN; idx += KWAVES * 32) {
        const int r = idx / BN, col_l = idx % BN;
        const int row = row0 + r, col = col0 + col_l;
        if (row < M && col < N) {
            float sum = 0.f;
            #pragma unroll
            for (int w = 0; w < KWAVES; ++w) sum += red[w][r][col_l];
            if (bias) sum = bf16_to_f32(f32_to_bf16(sum)) + bf16_to_f32(bias[col]);
            c[size_t(row) * N + col] = f32_to_bf16(sum);
        }
    }
#endif
}

// ============================================================================
// Direct 3x3 pad=1 FP16 WMMA Conv2D (Zero im2col DRAM traffic!)
// ============================================================================
__global__ void pack_conv3x3_fp16_48to48_kernel(const Half16* __restrict__ src, Half16* __restrict__ dst) {
    // src: [48, 9, 3] Half16 (48 Cout, 9 taps, 3 chunks of 16 Cin)
    // dst: [9, 3, 48] Half16 (coalesced across co=0..47 for each (tap, kc_idx)!)
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 9 * 3 * 48) return;
    const int co = idx % 48;
    const int rem = idx / 48;
    const int kc = rem % 3;
    const int tap = rem / 3;
    dst[idx] = src[(co * 9 + tap) * 3 + kc];
}

template <bool PackedW>
__global__ __launch_bounds__(128) void direct_conv3x3_fp16_48to48_kernel(
    const _Float16* __restrict__ x, const _Float16* __restrict__ w,
    const _Float16* __restrict__ bias, _Float16* __restrict__ out,
    int B, int H, int W, bool apply_lrelu, float slope) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int CIN = 48, COUT = 48, TY = 8, TX = 16;
    constexpr int HY = TY + 2, HX = TX + 2, C_STRIDE = CIN + 8;
    constexpr int VEC_PER_PX = CIN / 8, TOTAL_VECS = HY * HX * VEC_PER_PX;

    __shared__ __align__(16) _Float16 sx[HY][HX][C_STRIDE];

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int tiles_y = (H + TY - 1) / TY;
    const int tx0 = blockIdx.x * TX;
    const int ty0 = (blockIdx.y % tiles_y) * TY;
    const int b   = blockIdx.y / tiles_y;
    const _Float16* x_batch = x + size_t(b) * H * W * CIN;

    for (int idx = t; idx < TOTAL_VECS; idx += 128) {
        const int c8 = (idx % VEC_PER_PX) << 3;
        const int px = idx / VEC_PER_PX;
        const int hy = px / HX, hx = px % HX;
        const int iy = ty0 + hy - 1, ix = tx0 + hx - 1;
        uint4 v{};
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
            v = *reinterpret_cast<const uint4*>(x_batch + (size_t(iy) * W + ix) * CIN + c8);
        }
        *reinterpret_cast<uint4*>(&sx[hy][hx][c8]) = v;
    }
    __syncthreads();

    // 4 waves cover 128 pixels (32 px each) x all 48 output channels (3 tiles of 16)
    const int wrow = wave * 32;
    const int p0 = wrow + lane16, p1 = wrow + 16 + lane16;
    const int py0 = p0 >> 4, px0 = p0 & 15;
    const int py1 = p1 >> 4, px1 = p1 & 15;
    const _Float16* wc0 = w + size_t(lane16) * (9 * CIN);
    const _Float16* wc1 = w + size_t(16 + lane16) * (9 * CIN);
    const _Float16* wc2 = w + size_t(32 + lane16) * (9 * CIN);
    const Half16* w_packed = reinterpret_cast<const Half16*>(w);

    Acc8 a00{}, a01{}, a02{}, a10{}, a11{}, a12{};
    #pragma unroll 1
    for (int tap_i = 0; tap_i < 9; ++tap_i) {
        const int ky = tap_i / 3, kx = tap_i % 3;
        const int tap = tap_i * CIN;
        #pragma unroll
        for (int kc_idx = 0; kc_idx < 3; ++kc_idx) {
            const int kc = kc_idx * 16;
            const Half16 fa0 = *reinterpret_cast<const Half16*>(&sx[py0 + ky][px0 + kx][kc]);
            const Half16 fa1 = *reinterpret_cast<const Half16*>(&sx[py1 + ky][px1 + kx][kc]);
            Half16 fb0, fb1, fb2;
            if constexpr (PackedW) {
                const Half16* wp = w_packed + (tap_i * 3 + kc_idx) * 48;
                fb0 = wp[lane16];
                fb1 = wp[16 + lane16];
                fb2 = wp[32 + lane16];
            } else {
                fb0 = *reinterpret_cast<const Half16*>(wc0 + tap + kc);
                fb1 = *reinterpret_cast<const Half16*>(wc1 + tap + kc);
                fb2 = *reinterpret_cast<const Half16*>(wc2 + tap + kc);
            }
            a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb0, a00);
            a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb1, a01);
            a02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb2, a02);
            a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb0, a10);
            a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb1, a11);
            a12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb2, a12);
        }
    }

    _Float16* out_batch = out + size_t(b) * H * W * COUT;
    const int half_lane = lane >> 4;
    const float bv0 = bias ? static_cast<float>(bias[lane16]) : 0.f;
    const float bv1 = bias ? static_cast<float>(bias[16 + lane16]) : 0.f;
    const float bv2 = bias ? static_cast<float>(bias[32 + lane16]) : 0.f;

    auto write_tile = [&](int p_base, const Acc8& r0, const Acc8& r1, const Acc8& r2) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int p = p_base + 2 * e + half_lane;
            const int oy = ty0 + (p >> 4), ox = tx0 + (p & 15);
            if (oy < H && ox < W) {
                _Float16* dst = out_batch + (size_t(oy) * W + ox) * COUT;
                float v0 = r0[e] + bv0, v1 = r1[e] + bv1, v2 = r2[e] + bv2;
                if (apply_lrelu) {
                    if (v0 < 0.f) v0 *= slope;
                    if (v1 < 0.f) v1 *= slope;
                    if (v2 < 0.f) v2 *= slope;
                }
                dst[lane16]      = static_cast<_Float16>(v0);
                dst[16 + lane16] = static_cast<_Float16>(v1);
                dst[32 + lane16] = static_cast<_Float16>(v2);
            }
        }
    };
    write_tile(wrow, a00, a01, a02);
    write_tile(wrow + 16, a10, a11, a12);
#endif
}

template <int CIN>
__global__ __launch_bounds__(256) void direct_conv3x3_fp16_gen_kernel(
    const _Float16* __restrict__ x, const _Float16* __restrict__ w,
    const _Float16* __restrict__ bias, _Float16* __restrict__ out,
    int B, int H, int W, int Cout, bool apply_lrelu, float slope) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int TY = 8, TX = 16;
    constexpr int HY = TY + 2, HX = TX + 2, C_STRIDE = CIN + 8;
    constexpr int VEC_PER_PX = CIN / 8, TOTAL_VECS = HY * HX * VEC_PER_PX;

    __shared__ __align__(16) _Float16 sx[HY][HX][C_STRIDE];

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int tiles_y = (H + TY - 1) / TY;
    const int tx0 = blockIdx.x * TX;
    const int ty0 = (blockIdx.y % tiles_y) * TY;
    const int b   = blockIdx.y / tiles_y;
    const int co0 = blockIdx.z * 64;
    const _Float16* x_batch = x + size_t(b) * H * W * CIN;

    for (int idx = t; idx < TOTAL_VECS; idx += 256) {
        const int c8 = (idx % VEC_PER_PX) << 3;
        const int px = idx / VEC_PER_PX;
        const int hy = px / HX, hx = px % HX;
        const int iy = ty0 + hy - 1, ix = tx0 + hx - 1;
        uint4 v{};
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
            v = *reinterpret_cast<const uint4*>(x_batch + (size_t(iy) * W + ix) * CIN + c8);
        }
        *reinterpret_cast<uint4*>(&sx[hy][hx][c8]) = v;
    }
    __syncthreads();

    const int wrow = (wave >> 1) * 32, wcol = (wave & 1) * 32;
    const int col0_l = co0 + wcol + lane16, col1_l = col0_l + 16;
    const int p0 = wrow + lane16, p1 = wrow + 16 + lane16;
    const int py0 = p0 >> 4, px0 = p0 & 15;
    const int py1 = p1 >> 4, px1 = p1 & 15;

    const bool valid_c0 = (col0_l < Cout), valid_c1 = (col1_l < Cout);
    // Cache each tap's [64, CIN] weights in LDS across all 8 waves (27.3 KB total LDS for CIN=48 -> 2 WG/CU!)
    __shared__ __align__(16) _Float16 sw[64][C_STRIDE];
    constexpr int W_VECS = 64 * (CIN / 8);

    Acc8 acc00{}, acc01{}, acc10{}, acc11{};
    #pragma unroll 1
    for (int tap_i = 0; tap_i < 9; ++tap_i) {
        const int ky = tap_i / 3, kx = tap_i % 3;
        const int tap = tap_i * CIN;
        for (int idx = t; idx < W_VECS; idx += 256) {
            const int wr = idx / (CIN / 8);
            const int wc8 = (idx % (CIN / 8)) << 3;
            const int co = co0 + wr;
            *reinterpret_cast<uint4*>(&sw[wr][wc8]) = (co < Cout)
                ? *reinterpret_cast<const uint4*>(w + size_t(co) * (9 * CIN) + tap + wc8)
                : uint4{};
        }
        __syncthreads();
        #pragma unroll
        for (int kc = 0; kc < CIN; kc += 16) {
            const Half16 fa0 = *reinterpret_cast<const Half16*>(&sx[py0 + ky][px0 + kx][kc]);
            const Half16 fa1 = *reinterpret_cast<const Half16*>(&sx[py1 + ky][px1 + kx][kc]);
            const Half16 fb0 = *reinterpret_cast<const Half16*>(&sw[wcol + lane16][kc]);
            const Half16 fb1 = *reinterpret_cast<const Half16*>(&sw[wcol + 16 + lane16][kc]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb1, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb1, acc11);
        }
        __syncthreads();
    }

    _Float16* out_batch = out + size_t(b) * H * W * Cout;
    const int half_lane = lane >> 4;
    const float bv0 = (valid_c0 && bias) ? static_cast<float>(bias[col0_l]) : 0.f;
    const float bv1 = (valid_c1 && bias) ? static_cast<float>(bias[col1_l]) : 0.f;

    auto write_tile = [&](int p_base, const Acc8& r0, const Acc8& r1) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int p = p_base + 2 * e + half_lane;
            const int oy = ty0 + (p >> 4), ox = tx0 + (p & 15);
            if (oy < H && ox < W) {
                _Float16* dst = out_batch + (size_t(oy) * W + ox) * Cout;
                if (valid_c0) {
                    float v = r0[e] + bv0;
                    if (apply_lrelu && v < 0.f) v *= slope;
                    dst[col0_l] = static_cast<_Float16>(v);
                }
                if (valid_c1) {
                    float v = r1[e] + bv1;
                    if (apply_lrelu && v < 0.f) v *= slope;
                    dst[col1_l] = static_cast<_Float16>(v);
                }
            }
        }
    };
    write_tile(wrow, acc00, acc01);
    write_tile(wrow + 16, acc10, acc11);
#endif
}

// ============================================================================
// K64-Major Weight Packing & Scale Transpose (One-time at Model Load)
// ============================================================================
template <int WordsPerChunk>
__global__ void pack_k64_words_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                      int N, int row_words) {
    const int64_t total = int64_t(N) * row_words;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int n = static_cast<int>(idx / row_words);
    const int kw = static_cast<int>(idx % row_words);
    const int kg = kw / WordsPerChunk;
    const int sub = kw % WordsPerChunk;
    dst[(size_t(kg) * N + n) * WordsPerChunk + sub] = src[idx];
}

template <typename T>
__global__ void transpose_2d_kernel(const T* __restrict__ src, T* __restrict__ dst, int rows, int cols) {
    const int64_t total = int64_t(rows) * cols;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    dst[size_t(c) * rows + r] = src[idx];
}

__global__ void swiglu_bf16_simple_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                          int64_t count, int K) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const int64_t row = idx / K;
    const int c = static_cast<int>(idx % K);
    const float g = bf16_to_f32(src[row * (2 * K) + c]);
    const float u = bf16_to_f32(src[row * (2 * K) + K + c]);
    const float v = (g / (1.f + expf(-g))) * u;
    dst[idx] = f32_to_bf16(v);
}

// ============================================================================
// Fused Refiner RMSNorm + Per-Group INT8 Quantizer (hidden == 4096, G in {64, 128})
// Eliminates [M, 4096] BF16 intermediate write + re-read (3.4 GB/s saved!).
// 1 block of 256 threads handles 1 row (each thread processes two uint4s = 16 BF16s).
// ============================================================================
template <int G>
__global__ __launch_bounds__(256) void rms_quantize_bf16_4096_kernel(
    const uint16_t* __restrict__ input, const float* __restrict__ scale_f32,
    int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc_t,
    int M, int prefix, int start) {
    __shared__ float sums[8], inverse;
    const int lane = threadIdx.x;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= M) return;
    const auto* in_u4 = reinterpret_cast<const uint4*>(input + size_t(row) * 4096);
    const uint4 v0 = in_u4[lane];
    const uint4 v1 = in_u4[lane + 256];
    const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&v0);
    const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&v1);
    float c0[8], c1[8];
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        c0[i] = bf16_to_f32(p0[i]);
        c1[i] = bf16_to_f32(p1[i]);
        sum += c0[i] * c0[i] + c1[i] * c1[i];
    }
    #pragma unroll
    for (int off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if ((lane & 31) == 0) sums[lane >> 5] = sum;
    __syncthreads();
    if (lane < 32) {
        float s = (lane < 8) ? sums[lane] : 0.f;
        #pragma unroll
        for (int off = 4; off; off >>= 1) s += __shfl_xor(s, off, 32);
        if (lane == 0) inverse = rsqrtf(s * (1.f / 4096.f) + 1e-6f);
    }
    __syncthreads();

    const float inv = inverse;
    const int sc_row = (prefix && (row + start >= prefix)) ? 1 : 0;
    const float* fscale = scale_f32 + sc_row * 4096;
    const int ch0 = lane * 8, ch1 = (lane + 256) * 8;
    float amax0 = 0.f, amax1 = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        c0[i] = bf16_to_f32(f32_to_bf16(c0[i] * inv * fscale[ch0 + i]));
        c1[i] = bf16_to_f32(f32_to_bf16(c1[i] * inv * fscale[ch1 + i]));
        amax0 = fmaxf(amax0, fabsf(c0[i]));
        amax1 = fmaxf(amax1, fabsf(c1[i]));
    }
    constexpr int kSubLanes = G / 8; // 8 lanes for G=64, 16 lanes for G=128
    #pragma unroll
    for (int off = kSubLanes >> 1; off; off >>= 1) {
        amax0 = fmaxf(amax0, __shfl_xor(amax0, off, 32));
        amax1 = fmaxf(amax1, __shfl_xor(amax1, off, 32));
    }
    const float inv0 = (amax0 > 0.f) ? (127.f / amax0) : 0.f;
    const float inv1 = (amax1 > 0.f) ? (127.f / amax1) : 0.f;
    if ((lane & (kSubLanes - 1)) == 0) {
        const int g0 = ch0 / G;
        const int g1 = ch1 / G;
        dst_sc_t[size_t(g0) * M + row] = amax0 * (1.f / 127.f);
        dst_sc_t[size_t(g1) * M + row] = amax1 * (1.f / 127.f);
    }
    auto pack8_i8 = [](const float* vals, float inv_s) -> uint2 {
        uint32_t w0 = 0, w1 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q0 = max(-127, min(127, __float2int_rn(vals[i] * inv_s)));
            const int q1 = max(-127, min(127, __float2int_rn(vals[i + 4] * inv_s)));
            w0 |= static_cast<uint32_t>(q0 & 0xff) << (i * 8);
            w1 |= static_cast<uint32_t>(q1 & 0xff) << (i * 8);
        }
        return make_uint2(w0, w1);
    };
    auto* dst_u2 = reinterpret_cast<uint2*>(dst_i8 + size_t(row) * 4096);
    dst_u2[lane]       = pack8_i8(c0, inv0);
    dst_u2[lane + 256] = pack8_i8(c1, inv1);
}

// ============================================================================
// Dynamic Per-Group INT8 Activation Quantizer (Plain BF16 or Fused SwiGLU)
// Writes A_i8 [M, K] and transposed A_scales [K/G, M] FP32.
// 1 warp (32 lanes) handles 1 group of G elements (G = 64 or 128).
// ============================================================================
template <int G, bool SwiGLU>
__global__ __launch_bounds__(256) void quantize_bf16_group_kernel(
    const uint16_t* __restrict__ src, int8_t* __restrict__ dst_i8, float* __restrict__ dst_sc_t,
    int M, int K) {
    const int num_g = K / G;
    const int64_t total_groups = int64_t(M) * num_g;
    const int64_t warp_id = int64_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (warp_id >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(warp_id / num_g);
    const int g = static_cast<int>(warp_id % num_g);
    const int k_base = g * G;

    if constexpr (G == 64) {
        float v0, v1;
        if constexpr (!SwiGLU) {
            const uint32_t pair = *reinterpret_cast<const uint32_t*>(src + size_t(row) * K + k_base + lane * 2);
            v0 = bf16_to_f32(pair & 0xffffu);
            v1 = bf16_to_f32(pair >> 16);
        } else {
            const size_t row2 = size_t(row) * (2 * K) + k_base + lane * 2;
            const uint32_t gp = *reinterpret_cast<const uint32_t*>(src + row2);
            const uint32_t up = *reinterpret_cast<const uint32_t*>(src + row2 + K);
            const float g0 = bf16_to_f32(gp & 0xffffu), g1 = bf16_to_f32(gp >> 16);
            const float u0 = bf16_to_f32(up & 0xffffu), u1 = bf16_to_f32(up >> 16);
            v0 = (g0 / (1.f + expf(-g0))) * u0;
            v1 = (g1 / (1.f + expf(-g1))) * u1;
        }
        const float amax = warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
        const float sc = amax * (1.f / 127.f);
        const float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        if (lane == 0) dst_sc_t[size_t(g) * M + row] = sc;
        const int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
        const uint16_t packed = static_cast<uint16_t>((q0 & 0xff) | ((q1 & 0xff) << 8));
        *reinterpret_cast<uint16_t*>(dst_i8 + size_t(row) * K + k_base + lane * 2) = packed;
    } else {
        float v[4];
        if constexpr (!SwiGLU) {
            const uint2 quad = *reinterpret_cast<const uint2*>(src + size_t(row) * K + k_base + lane * 4);
            v[0] = bf16_to_f32(quad.x & 0xffffu);
            v[1] = bf16_to_f32(quad.x >> 16);
            v[2] = bf16_to_f32(quad.y & 0xffffu);
            v[3] = bf16_to_f32(quad.y >> 16);
        } else {
            const size_t row2 = size_t(row) * (2 * K) + k_base + lane * 4;
            const uint2 gq = *reinterpret_cast<const uint2*>(src + row2);
            const uint2 uq = *reinterpret_cast<const uint2*>(src + row2 + K);
            const float gf[4] = {bf16_to_f32(gq.x & 0xffffu), bf16_to_f32(gq.x >> 16),
                                 bf16_to_f32(gq.y & 0xffffu), bf16_to_f32(gq.y >> 16)};
            const float uf[4] = {bf16_to_f32(uq.x & 0xffffu), bf16_to_f32(uq.x >> 16),
                                 bf16_to_f32(uq.y & 0xffffu), bf16_to_f32(uq.y >> 16)};
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = (gf[i] / (1.f + expf(-gf[i]))) * uf[i];
        }
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = warp_max_f32(amax);
        const float sc = amax * (1.f / 127.f);
        const float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        if (lane == 0) dst_sc_t[size_t(g) * M + row] = sc;
        uint32_t packed = 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = max(-127, min(127, __float2int_rn(v[i] * inv)));
            packed |= static_cast<uint32_t>(q & 0xff) << (i * 8);
        }
        *reinterpret_cast<uint32_t*>(dst_i8 + size_t(row) * K + k_base + lane * 4) = packed;
    }
}

// ============================================================================
// K-Parallel Small-M WMMA Kernel for K64-Packed Weights (M <= 32)
// ============================================================================
template <bool IsInt4, int BM, int BN, int KWAVES>
__global__ __launch_bounds__(KWAVES * 32) void wmma_smallm_kpar_packed_kernel(
    const uint16_t* __restrict__ a, const void* __restrict__ b_packed, const void* __restrict__ b_sc_t,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ c,
    int M, int N, int K, int group_shift) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int fm = BM / 16, fn = BN / 16;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, lane16 = lane & 15;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    Acc8 acc[fm][fn];
    for (auto& r : acc) for (auto& x : r) x = Acc8{};

    for (int k0 = wave * 16; k0 < K; k0 += KWAVES * 16) {
        const int g = k0 >> group_shift;
        const int kg = k0 >> 6;
        const int k_sub = k0 & 63;
        Bf16x16 fb[fn];
        #pragma unroll
        for (int j = 0; j < fn; ++j) {
            const int col = col0 + 16 * j + lane16;
            if (col < N) {
                if constexpr (!IsInt4) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(
                        static_cast<const int8_t*>(b_packed) + ((size_t(kg) * N + col) << 6) + k_sub);
                    const int8_t* bp = reinterpret_cast<const int8_t*>(&raw);
                    const float sc = static_cast<const float*>(b_sc_t)[size_t(g) * N + col];
                    uint16_t up[16];
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) up[u] = f32_to_bf16(float(bp[u]) * sc);
                    fb[j] = *reinterpret_cast<const Bf16x16*>(up);
                } else {
                    const int kg128 = k0 >> 7;
                    const int k_sub128 = k0 & 127;
                    const uint2 raw = *reinterpret_cast<const uint2*>(
                        static_cast<const uint8_t*>(b_packed) + ((size_t(kg128) * N + col) << 6) + (k_sub128 >> 1));
                    const uint8_t* bp = reinterpret_cast<const uint8_t*>(&raw);
                    const float sc = __half2float(static_cast<const __half*>(b_sc_t)[size_t(g) * N + col]);
                    uint16_t up[16];
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const uint32_t byte = bp[u];
                        up[2 * u]     = f32_to_bf16((int((byte & 15u) ^ 8u) - 8) * sc);
                        up[2 * u + 1] = f32_to_bf16((int((byte >> 4) ^ 8u) - 8) * sc);
                    }
                    fb[j] = *reinterpret_cast<const Bf16x16*>(up);
                }
            } else {
                fb[j] = Bf16x16{};
            }
        }
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            const int row = row0 + 16 * i + lane16;
            const Bf16x16 fa = (row < M)
                ? *reinterpret_cast<const Bf16x16*>(a + size_t(row) * K + k0)
                : Bf16x16{};
            #pragma unroll
            for (int j = 0; j < fn; ++j)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa, fb[j], acc[i][j]);
        }
    }

    __shared__ float red[KWAVES][BM][BN];
    const int half_lane = lane >> 4;
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j)
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                red[wave][16 * i + 2 * e + half_lane][16 * j + lane16] = acc[i][j][e];
    __syncthreads();

    for (int idx = threadIdx.x; idx < BM * BN; idx += KWAVES * 32) {
        const int r = idx / BN, col_l = idx % BN;
        const int row = row0 + r, col = col0 + col_l;
        if (row < M && col < N) {
            float sum = 0.f;
            #pragma unroll
            for (int w = 0; w < KWAVES; ++w) sum += red[w][r][col_l];
            if (bias) sum = bf16_to_f32(f32_to_bf16(sum)) + bf16_to_f32(bias[col]);
            c[size_t(row) * N + col] = f32_to_bf16(sum);
        }
    }
#endif
}

// ============================================================================
// High-Occupancy Native gfx1151 iu8 Group-Wise WMMA GEMM (W8A8 & W4A8)
// BM=64, BN=128, WM=32, WN=32, BK=64 (KW=4), 8 waves = 256 threads.
// Double-buffered LDS = 32,256 bytes (< 32 KB -> 2 workgroups/CU = 16 waves/CU!)
// Zero float/BF16 dequant inside K-loop; folds INT32 -> FP32 once per G elements.
// ============================================================================
template <bool IsInt4, int G>
__global__ __launch_bounds__(256) void wmma_i8_group_kernel(
    const I32x4* __restrict__ a_i8, const float* __restrict__ a_sc_t,
    const void* __restrict__ b_packed, const void* __restrict__ b_sc_t,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ c_bf16,
    int M, int N, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 128, WM = 32, WN = 32, KW = 4, TH = 256;
    constexpr int waves_n = BN / WN;
    constexpr int fm = WM / 16, fn = WN / 16;

    __shared__ __align__(16) I32x4 as[2][BM][KW + 1];
    __shared__ __align__(16) I32x4 bs[2][BN][KW + 1];
    __shared__ float a_sc_s[2][BM];
    __shared__ float b_sc_s[2][BN];

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int half_lane = lane >> 4;

    // 2D L2 swizzling: group 4 M-tiles together (aligns with 4 Shader Arrays on gfx1151!)
    constexpr uint32_t grp = 4;
    const uint32_t tile = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first_row_tile = (tile / (grp * gridDim.x)) * grp;
    const uint32_t tiles_in_group = min(grp, gridDim.y - first_row_tile);
    const uint32_t in_group = tile % (grp * gridDim.x);
    const int row0 = static_cast<int>(first_row_tile + in_group % tiles_in_group) * BM;
    const int col0 = static_cast<int>(in_group / tiles_in_group) * BN;

    const int wrow = (wave / waves_n) * WM;
    const int wcol = (wave % waves_n) * WN;
    const int stride_a = K >> 4; // number of 16-byte I32x4 words per row of A
    const int num_kg = K >> 6;   // number of 64-element K-tiles

    // Thread mapping for A (64 * 4 = 256 words -> 1 load/thread)
    const int ra_r = t >> 2, ra_k = t & 3;
    const int a_row = row0 + ra_r;
    const bool a_valid = (a_row < M);

    // Thread mapping for B
    const auto* b_i8_u4 = static_cast<const I32x4*>(b_packed);
    const auto* b_u4_u4 = static_cast<const uint4*>(b_packed);

    I32x4 ra_reg;
    I32x4 rb_reg[2];
    uint4 rb4_reg;
    float a_sc_reg = 0.f;
    float b_sc_reg = 0.f;

    auto load = [&](int kg) {
        ra_reg = a_valid ? a_i8[size_t(a_row) * stride_a + kg * 4 + ra_k] : I32x4{};
        if constexpr (!IsInt4) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = t + i * TH;
                const int rb_r = idx >> 2, rb_k = idx & 3;
                const int col = col0 + rb_r;
                rb_reg[i] = (col < N) ? b_i8_u4[((size_t(kg) * N + col) << 2) + rb_k] : I32x4{};
            }
        } else {
            const int rb_r = t >> 1, rb_k2 = t & 1;
            const int col = col0 + rb_r;
            const int kg128 = kg >> 1, half128 = kg & 1;
            rb4_reg = (col < N) ? b_u4_u4[((size_t(kg128) * N + col) << 2) + half128 * 2 + rb_k2] : uint4{};
        }
        // Load scales only on the K-tile where we fold (every kg for G=64, odd kg for G=128).
        if constexpr (G == 64) {
            if (t < BM) a_sc_reg = (row0 + t < M) ? a_sc_t[size_t(kg) * M + row0 + t] : 0.f;
            if (t >= 128) {
                const int c = t - 128;
                if constexpr (!IsInt4) {
                    b_sc_reg = (col0 + c < N) ? static_cast<const float*>(b_sc_t)[size_t(kg) * N + col0 + c] : 0.f;
                } else {
                    b_sc_reg = (col0 + c < N) ? __half2float(static_cast<const __half*>(b_sc_t)[size_t(kg) * N + col0 + c]) : 0.f;
                }
            }
        } else {
            if (kg & 1) {
                const int g = kg >> 1;
                if (t < BM) a_sc_reg = (row0 + t < M) ? a_sc_t[size_t(g) * M + row0 + t] : 0.f;
                if (t >= 128) {
                    const int c = t - 128;
                    if constexpr (!IsInt4) {
                        b_sc_reg = (col0 + c < N) ? static_cast<const float*>(b_sc_t)[size_t(g) * N + col0 + c] : 0.f;
                    } else {
                        b_sc_reg = (col0 + c < N) ? __half2float(static_cast<const __half*>(b_sc_t)[size_t(g) * N + col0 + c]) : 0.f;
                    }
                }
            }
        }
    };

    auto store = [&](int buf, int kg) {
        as[buf][ra_r][ra_k] = ra_reg;
        if constexpr (!IsInt4) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = t + i * TH;
                bs[buf][idx >> 2][idx & 3] = rb_reg[i];
            }
        } else {
            const int rb_r = t >> 1, rb_k2 = t & 1;
            I32x4 w0, w1;
            w0[0] = static_cast<int32_t>(unpack4_i4_to_i8(static_cast<uint16_t>(rb4_reg.x & 0xffffu)));
            w0[1] = static_cast<int32_t>(unpack4_i4_to_i8(static_cast<uint16_t>(rb4_reg.x >> 16)));
            w0[2] = static_cast<int32_t>(unpack4_i4_to_i8(static_cast<uint16_t>(rb4_reg.y & 0xffffu)));
            w0[3] = static_cast<int32_t>(unpack4_i4_to_i8(static_cast<uint16_t>(rb4_reg.y >> 16)));
            w1[0] = static_cast<int32_t>(unpack4_i4_to_i8(static_cast<uint16_t>(rb4_reg.z & 0xffffu)));
            w1[1] = static_cast<int32_t>(unpack4_i4_to_i8(static_cast<uint16_t>(rb4_reg.z >> 16)));
            w1[2] = static_cast<int32_t>(unpack4_i4_to_i8(static_cast<uint16_t>(rb4_reg.w & 0xffffu)));
            w1[3] = static_cast<int32_t>(unpack4_i4_to_i8(static_cast<uint16_t>(rb4_reg.w >> 16)));
            bs[buf][rb_r][rb_k2 * 2]     = w0;
            bs[buf][rb_r][rb_k2 * 2 + 1] = w1;
        }
        if constexpr (G == 64) {
            if (t < BM) a_sc_s[buf][t] = a_sc_reg;
            if (t >= 128) b_sc_s[buf][t - 128] = b_sc_reg;
        } else {
            if (kg & 1) {
                if (t < BM) a_sc_s[buf][t] = a_sc_reg;
                if (t >= 128) b_sc_s[buf][t - 128] = b_sc_reg;
            }
        }
    };

    Acc8 facc[fm][fn];
    IAcc8 iacc[fm][fn];
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j) {
            facc[i][j] = Acc8{};
            iacc[i][j] = IAcc8{};
        }

    load(0);
    store(0, 0);
    __syncthreads();

    int buf = 0;
    for (int kg = 0; kg < num_kg; ++kg) {
        const bool more = (kg + 1 < num_kg);
        if (more) load(kg + 1);

        #pragma unroll
        for (int k = 0; k < KW; ++k) {
            const I32x4 fa0 = as[buf][wrow + lane16][k];
            const I32x4 fa1 = as[buf][wrow + 16 + lane16][k];
            const I32x4 fb0 = bs[buf][wcol + lane16][k];
            const I32x4 fb1 = bs[buf][wcol + 16 + lane16][k];
            iacc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0, true, fb0, iacc[0][0], false);
            iacc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa0, true, fb1, iacc[0][1], false);
            iacc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1, true, fb0, iacc[1][0], false);
            iacc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa1, true, fb1, iacc[1][1], false);
        }

        if ((G == 64) || ((kg & 1) != 0)) {
            const float sb0 = b_sc_s[buf][wcol + lane16];
            const float sb1 = b_sc_s[buf][wcol + 16 + lane16];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sa0 = a_sc_s[buf][wrow + 2 * e + half_lane];
                const float sa1 = a_sc_s[buf][wrow + 16 + 2 * e + half_lane];
                facc[0][0][e] = fmaf(static_cast<float>(iacc[0][0][e]), sa0 * sb0, facc[0][0][e]);
                facc[0][1][e] = fmaf(static_cast<float>(iacc[0][1][e]), sa0 * sb1, facc[0][1][e]);
                facc[1][0][e] = fmaf(static_cast<float>(iacc[1][0][e]), sa1 * sb0, facc[1][0][e]);
                facc[1][1][e] = fmaf(static_cast<float>(iacc[1][1][e]), sa1 * sb1, facc[1][1][e]);
            }
            iacc[0][0] = IAcc8{};
            iacc[0][1] = IAcc8{};
            iacc[1][0] = IAcc8{};
            iacc[1][1] = IAcc8{};
        }

        if (more) store(buf ^ 1, kg + 1);
        __syncthreads();
        buf ^= 1;
    }

    // Coalesced uint4 epilogue via bs LDS (20,480 B >= 64 * 136 * 2 = 17,408 B, zero extra LDS!)
    if ((N & 7) == 0 && col0 + BN <= N) {
        constexpr int C_STRIDE = BN + 8;
        uint16_t* cs = reinterpret_cast<uint16_t*>(&bs[0][0][0]);
        #pragma unroll
        for (int j = 0; j < fn; ++j) {
            const int lc = wcol + 16 * j + lane16;
            const float bv = bias ? bf16_to_f32(bias[col0 + lc]) : 0.f;
            #pragma unroll
            for (int i = 0; i < fm; ++i) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int lr = wrow + 16 * i + 2 * e + half_lane;
                    float val = facc[i][j][e];
                    if (bias) val += bv;
                    cs[lr * C_STRIDE + lc] = f32_to_bf16(val);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = t + iter * TH; // 0..1023 -> 64 rows x 16 uint4s/row
            const int lr = idx >> 4, lc8 = (idx & 15) << 3;
            const int row = row0 + lr;
            if (row < M) {
                *reinterpret_cast<uint4*>(c_bf16 + size_t(row) * N + col0 + lc8) =
                    *reinterpret_cast<const uint4*>(&cs[lr * C_STRIDE + lc8]);
            }
        }
        return;
    }

    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? bf16_to_f32(bias[col]) : 0.f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    float val = facc[i][j][e];
                    if (bias) val += bv;
                    c_bf16[size_t(row) * N + col] = f32_to_bf16(val);
                }
            }
        }
    }
#endif
}

// ============================================================================
// High-Reuse Large-M BM=128, BN=128 Native iu8 W8A8 WMMA Kernel (Lossless!)
// Single-buffered LDS (21.5 KB < 32 KB -> 2 WG/CU!) + register prefetch
// 128 ops/byte (+50% arithmetic intensity, 2x fewer B DRAM reads vs BM=64!)
// #pragma unroll 1 on k=0..3 + on-the-fly sa loads -> ZERO VGPR spills!
// ============================================================================
template <int G>
__global__ __launch_bounds__(256) void wmma_i8_group_bm128_kernel(
    const I32x4* __restrict__ a_i8, const float* __restrict__ a_sc_t,
    const I32x4* __restrict__ b_packed, const float* __restrict__ b_sc_t,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ c_bf16,
    int M, int N, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BM = 128, BN = 128, WM = 64, WN = 32, KW = 4, TH = 256;
    constexpr int waves_n = BN / WN, fm = WM / 16, fn = WN / 16;

    __shared__ __align__(16) I32x4 as[BM][KW + 1]; // 10,240 B
    __shared__ __align__(16) I32x4 bs[BN][KW + 1]; // 10,240 B
    __shared__ float a_sc_s[BM];                   //    512 B
    __shared__ float b_sc_s[BN];                   //    512 B (Total = 21,504 B -> 2 WG/CU!)

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int half_lane = lane >> 4;

    constexpr uint32_t grp = 4;
    const uint32_t tile = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first_row_tile = (tile / (grp * gridDim.x)) * grp;
    const uint32_t tiles_in_group = min(grp, gridDim.y - first_row_tile);
    const uint32_t in_group = tile % (grp * gridDim.x);
    const int row0 = static_cast<int>(first_row_tile + in_group % tiles_in_group) * BM;
    const int col0 = static_cast<int>(in_group / tiles_in_group) * BN;

    const int wrow = (wave / waves_n) * WM;
    const int wcol = (wave % waves_n) * WN;
    const int stride_a = K >> 4;
    const int num_kg = K >> 6;

    I32x4 ra_reg[2], rb_reg[2];
    float sc_reg = 0.f;

    auto load = [&](int kg) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = t + i * TH;
            const int r = idx >> 2, k4 = idx & 3;
            const int row = row0 + r, col = col0 + r;
            ra_reg[i] = (row < M) ? a_i8[size_t(row) * stride_a + kg * 4 + k4] : I32x4{};
            rb_reg[i] = (col < N) ? b_packed[((size_t(kg) * N + col) << 2) + k4] : I32x4{};
        }
        if constexpr (G == 64) {
            if (t < 128) sc_reg = (row0 + t < M) ? a_sc_t[size_t(kg) * M + row0 + t] : 0.f;
            else         sc_reg = (col0 + (t - 128) < N) ? b_sc_t[size_t(kg) * N + col0 + (t - 128)] : 0.f;
        } else if (kg & 1) {
            const int g = kg >> 1;
            if (t < 128) sc_reg = (row0 + t < M) ? a_sc_t[size_t(g) * M + row0 + t] : 0.f;
            else         sc_reg = (col0 + (t - 128) < N) ? b_sc_t[size_t(g) * N + col0 + (t - 128)] : 0.f;
        }
    };

    auto store = [&](int kg) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = t + i * TH;
            const int r = idx >> 2, k4 = idx & 3;
            as[r][k4] = ra_reg[i];
            bs[r][k4] = rb_reg[i];
        }
        if constexpr (G == 64) {
            if (t < 128) a_sc_s[t] = sc_reg;
            else         b_sc_s[t - 128] = sc_reg;
        } else if (kg & 1) {
            if (t < 128) a_sc_s[t] = sc_reg;
            else         b_sc_s[t - 128] = sc_reg;
        }
    };

    Acc8 facc[fm][fn];
    IAcc8 iacc[fm][fn];
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j) {
            facc[i][j] = Acc8{};
            iacc[i][j] = IAcc8{};
        }

    load(0);
    store(0);
    __syncthreads();

    for (int kg = 0; kg < num_kg; ++kg) {
        const bool more = (kg + 1 < num_kg);
        if (more) load(kg + 1);

        #pragma unroll 1
        for (int k = 0; k < KW; ++k) {
            const I32x4 fb0 = bs[wcol + lane16][k];
            const I32x4 fb1 = bs[wcol + 16 + lane16][k];
            #pragma unroll
            for (int i = 0; i < fm; ++i) {
                const I32x4 fa = as[wrow + 16 * i + lane16][k];
                iacc[i][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, true, fb0, iacc[i][0], false);
                iacc[i][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, fa, true, fb1, iacc[i][1], false);
            }
        }

        if ((G == 64) || ((kg & 1) != 0)) {
            const float sb0 = b_sc_s[wcol + lane16];
            const float sb1 = b_sc_s[wcol + 16 + lane16];
            #pragma unroll
            for (int i = 0; i < fm; ++i) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float sa = a_sc_s[wrow + 16 * i + 2 * e + half_lane];
                    facc[i][0][e] = fmaf(static_cast<float>(iacc[i][0][e]), sa * sb0, facc[i][0][e]);
                    facc[i][1][e] = fmaf(static_cast<float>(iacc[i][1][e]), sa * sb1, facc[i][1][e]);
                }
                iacc[i][0] = IAcc8{};
                iacc[i][1] = IAcc8{};
            }
        }

        if (more) {
            __syncthreads();
            store(kg + 1);
            __syncthreads();
        }
    }

    if ((N & 7) == 0 && col0 + BN <= N) {
        constexpr int C_STRIDE = BN + 8;
        uint16_t* cs = reinterpret_cast<uint16_t*>(&as[0][0]); // as+bs = 20,480 B >= 64*136*2 = 17,408 B
        const int col_a = col0 + wcol + lane16;
        const int col_b = col0 + wcol + 16 + lane16;
        const float bv0 = bias ? bf16_to_f32(bias[col_a]) : 0.f;
        const float bv1 = bias ? bf16_to_f32(bias[col_b]) : 0.f;
        const int wave_m = wave / waves_n; // 0 for rows 0..63, 1 for rows 64..127
        #pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            __syncthreads();
            if (wave_m == half) {
                #pragma unroll
                for (int i = 0; i < fm; ++i) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int lr = 16 * i + 2 * e + half_lane;
                        cs[lr * C_STRIDE + wcol + lane16]      = f32_to_bf16(facc[i][0][e] + bv0);
                        cs[lr * C_STRIDE + wcol + 16 + lane16] = f32_to_bf16(facc[i][1][e] + bv1);
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = t + iter * TH;
                const int lr = idx >> 4, lc8 = (idx & 15) << 3;
                const int row = row0 + half * 64 + lr;
                if (row < M) {
                    *reinterpret_cast<uint4*>(c_bf16 + size_t(row) * N + col0 + lc8) =
                        *reinterpret_cast<const uint4*>(&cs[lr * C_STRIDE + lc8]);
                }
            }
        }
        return;
    }

    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? bf16_to_f32(bias[col]) : 0.f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) c_bf16[size_t(row) * N + col] = f32_to_bf16(facc[i][j][e] + bv);
            }
        }
    }
#endif
}

// ============================================================================
// Native gfx1151 iu4 W4A4 Group-Wise WMMA (1,024 ops/cycle/CU = 118.8 TOPS!)
// Supports GA=64 (two folds/128K) and GA=128 (one fold/128K, +50% throughput!).
// ============================================================================
template <int GA, bool SwiGLU>
__global__ __launch_bounds__(256) void quantize_bf16_to_i4_kernel(
    const uint16_t* __restrict__ src, uint8_t* __restrict__ dst_u4, float* __restrict__ dst_sc_t,
    int M, int K) {
    const int num_g = K / GA;
    const int64_t total_groups = int64_t(M) * num_g;
    const int64_t warp_id = int64_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (warp_id >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(warp_id / num_g);
    const int g = static_cast<int>(warp_id % num_g);
    const int k_base = g * GA;

    if constexpr (GA == 64) {
        float v0, v1;
        if constexpr (!SwiGLU) {
            const uint32_t pair = *reinterpret_cast<const uint32_t*>(src + size_t(row) * K + k_base + lane * 2);
            v0 = bf16_to_f32(pair & 0xffffu);
            v1 = bf16_to_f32(pair >> 16);
        } else {
            const size_t row2 = size_t(row) * (2 * K) + k_base + lane * 2;
            const uint32_t gp = *reinterpret_cast<const uint32_t*>(src + row2);
            const uint32_t up = *reinterpret_cast<const uint32_t*>(src + row2 + K);
            const float g0 = bf16_to_f32(gp & 0xffffu), g1 = bf16_to_f32(gp >> 16);
            const float u0 = bf16_to_f32(up & 0xffffu), u1 = bf16_to_f32(up >> 16);
            v0 = (g0 / (1.f + expf(-g0))) * u0;
            v1 = (g1 / (1.f + expf(-g1))) * u1;
        }
        const float amax = warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
        const float sc = amax * (1.f / 7.f);
        const float inv = (amax > 0.f) ? (7.f / amax) : 0.f;
        if (lane == 0) dst_sc_t[size_t(g) * M + row] = sc;
        const int q0 = max(-7, min(7, __float2int_rn(v0 * inv)));
        const int q1 = max(-7, min(7, __float2int_rn(v1 * inv)));
        dst_u4[size_t(row) * (K >> 1) + (g << 5) + lane] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    } else {
        float v[4];
        if constexpr (!SwiGLU) {
            const uint2 quad = *reinterpret_cast<const uint2*>(src + size_t(row) * K + k_base + lane * 4);
            v[0] = bf16_to_f32(quad.x & 0xffffu);
            v[1] = bf16_to_f32(quad.x >> 16);
            v[2] = bf16_to_f32(quad.y & 0xffffu);
            v[3] = bf16_to_f32(quad.y >> 16);
        } else {
            const size_t row2 = size_t(row) * (2 * K) + k_base + lane * 4;
            const uint2 gq = *reinterpret_cast<const uint2*>(src + row2);
            const uint2 uq = *reinterpret_cast<const uint2*>(src + row2 + K);
            const float g0 = bf16_to_f32(gq.x & 0xffffu), g1 = bf16_to_f32(gq.x >> 16);
            const float g2 = bf16_to_f32(gq.y & 0xffffu), g3 = bf16_to_f32(gq.y >> 16);
            v[0] = (g0 / (1.f + expf(-g0))) * bf16_to_f32(uq.x & 0xffffu);
            v[1] = (g1 / (1.f + expf(-g1))) * bf16_to_f32(uq.x >> 16);
            v[2] = (g2 / (1.f + expf(-g2))) * bf16_to_f32(uq.y & 0xffffu);
            v[3] = (g3 / (1.f + expf(-g3))) * bf16_to_f32(uq.y >> 16);
        }
        const float amax = warp_max_f32(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
        const float sc = amax * (1.f / 7.f);
        const float inv = (amax > 0.f) ? (7.f / amax) : 0.f;
        if (lane == 0) dst_sc_t[size_t(g) * M + row] = sc;
        int q[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = max(-7, min(7, __float2int_rn(v[i] * inv)));
        const uint16_t packed = static_cast<uint16_t>(
            (q[0] & 0xF) | ((q[1] & 0xF) << 4) | ((q[2] & 0xF) << 8) | ((q[3] & 0xF) << 12));
        *reinterpret_cast<uint16_t*>(dst_u4 + size_t(row) * (K >> 1) + (g << 6) + lane * 2) = packed;
    }
}

template <int GA>
__global__ __launch_bounds__(256) void wmma_i4_group_kernel(
    const uint4* __restrict__ a_u4, const float* __restrict__ a_sc_t,
    const uint4* __restrict__ b_u4_k128, const __half* __restrict__ b_sc_t,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ c_bf16,
    int M, int N, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 128, WM = 32, WN = 32, TH = 256;
    constexpr int waves_n = BN / WN, fm = WM / 16, fn = WN / 16;
    constexpr int kSub = (GA == 64) ? 2 : 1;

    // BK = 128 INT4 elems = 64 bytes = 4 uint4 words per row!
    // Double-buffered LDS <= 32,768 B (exact 32 KB -> 2 WG/CU!)
    __shared__ __align__(16) uint4 as[2][BM][5];
    __shared__ __align__(16) uint4 bs[2][BN][5];
    __shared__ float a_sc_s[2][kSub][BM];
    __shared__ float b_sc_s[2][BN];

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int half_lane = lane >> 4;

    // Group 8 M-tiles (covers all 7 M-tiles of Backbone M=405 -> 1x B DRAM pass instead of 2x!)
    constexpr uint32_t grp = 8;
    const uint32_t tile = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first_row_tile = (tile / (grp * gridDim.x)) * grp;
    const uint32_t tiles_in_group = min(grp, gridDim.y - first_row_tile);
    const uint32_t in_group = tile % (grp * gridDim.x);
    const int row0 = static_cast<int>(first_row_tile + in_group % tiles_in_group) * BM;
    const int col0 = static_cast<int>(in_group / tiles_in_group) * BN;

    const int wrow = (wave / waves_n) * WM;
    const int wcol = (wave % waves_n) * WN;
    const int stride_a = K >> 5; // number of 16-byte uint4 words per row of A (32 INT4s/uint4)
    const int num_g128 = K >> 7; // number of 128-element groups

    const int ra_r = t >> 2, ra_k = t & 3;
    const int a_row = row0 + ra_r;
    const bool a_valid = (a_row < M);

    uint4 ra_reg, rb_reg[2];
    float a_sc_reg = 0.f, b_sc_reg = 0.f;

    auto load = [&](int g128) {
        ra_reg = a_valid ? a_u4[size_t(a_row) * stride_a + g128 * 4 + ra_k] : uint4{};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = t + i * TH;
            const int rb_r = idx >> 2, rb_k = idx & 3;
            const int col = col0 + rb_r;
            rb_reg[i] = (col < N) ? b_u4_k128[((size_t(g128) * N + col) << 2) + rb_k] : uint4{};
        }
        if constexpr (GA == 64) {
            if (t < 128) {
                const int sub = t >> 6;
                const int r = t & 63;
                a_sc_reg = (row0 + r < M) ? a_sc_t[size_t(g128 * 2 + sub) * M + row0 + r] : 0.f;
            } else {
                const int c = t - 128;
                b_sc_reg = (col0 + c < N) ? __half2float(b_sc_t[size_t(g128) * N + col0 + c]) : 0.f;
            }
        } else {
            if (t < 64) a_sc_reg = (row0 + t < M) ? a_sc_t[size_t(g128) * M + row0 + t] : 0.f;
            else if (t >= 128) {
                const int c = t - 128;
                b_sc_reg = (col0 + c < N) ? __half2float(b_sc_t[size_t(g128) * N + col0 + c]) : 0.f;
            }
        }
    };

    auto store = [&](int buf) {
        as[buf][ra_r][ra_k] = ra_reg;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = t + i * TH;
            bs[buf][idx >> 2][idx & 3] = rb_reg[i];
        }
        if constexpr (GA == 64) {
            if (t < 128) a_sc_s[buf][t >> 6][t & 63] = a_sc_reg;
            else         b_sc_s[buf][t - 128] = b_sc_reg;
        } else {
            if (t < 64) a_sc_s[buf][0][t] = a_sc_reg;
            else if (t >= 128) b_sc_s[buf][t - 128] = b_sc_reg;
        }
    };

    Acc8 facc[fm][fn];
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j) facc[i][j] = Acc8{};

    load(0);
    store(0);
    __syncthreads();

    auto wmma_pair = [&](const uint4& ua0, const uint4& ua1, const uint4& ub0, const uint4& ub1,
                         IAcc8& i00, IAcc8& i01, IAcc8& i10, IAcc8& i11) {
        const I32x2 fa0_lo{static_cast<int32_t>(ua0.x), static_cast<int32_t>(ua0.y)};
        const I32x2 fa1_lo{static_cast<int32_t>(ua1.x), static_cast<int32_t>(ua1.y)};
        const I32x2 fb0_lo{static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y)};
        const I32x2 fb1_lo{static_cast<int32_t>(ub1.x), static_cast<int32_t>(ub1.y)};
        i00 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0_lo, true, fb0_lo, i00, false);
        i01 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0_lo, true, fb1_lo, i01, false);
        i10 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1_lo, true, fb0_lo, i10, false);
        i11 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1_lo, true, fb1_lo, i11, false);
        const I32x2 fa0_hi{static_cast<int32_t>(ua0.z), static_cast<int32_t>(ua0.w)};
        const I32x2 fa1_hi{static_cast<int32_t>(ua1.z), static_cast<int32_t>(ua1.w)};
        const I32x2 fb0_hi{static_cast<int32_t>(ub0.z), static_cast<int32_t>(ub0.w)};
        const I32x2 fb1_hi{static_cast<int32_t>(ub1.z), static_cast<int32_t>(ub1.w)};
        i00 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0_hi, true, fb0_hi, i00, false);
        i01 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa0_hi, true, fb1_hi, i01, false);
        i10 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1_hi, true, fb0_hi, i10, false);
        i11 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa1_hi, true, fb1_hi, i11, false);
    };

    int buf = 0;
    for (int g128 = 0; g128 < num_g128; ++g128) {
        const bool more = (g128 + 1 < num_g128);
        if (more) load(g128 + 1);

        const float sb0 = b_sc_s[buf][wcol + lane16];
        const float sb1 = b_sc_s[buf][wcol + 16 + lane16];

        if constexpr (GA == 64) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                IAcc8 i00{}, i01{}, i10{}, i11{};
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int kw = sub * 2 + k;
                    wmma_pair(as[buf][wrow + lane16][kw], as[buf][wrow + 16 + lane16][kw],
                              bs[buf][wcol + lane16][kw], bs[buf][wcol + 16 + lane16][kw],
                              i00, i01, i10, i11);
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float sa0 = a_sc_s[buf][sub][wrow + 2 * e + half_lane];
                    const float sa1 = a_sc_s[buf][sub][wrow + 16 + 2 * e + half_lane];
                    facc[0][0][e] = fmaf(static_cast<float>(i00[e]), sa0 * sb0, facc[0][0][e]);
                    facc[0][1][e] = fmaf(static_cast<float>(i01[e]), sa0 * sb1, facc[0][1][e]);
                    facc[1][0][e] = fmaf(static_cast<float>(i10[e]), sa1 * sb0, facc[1][0][e]);
                    facc[1][1][e] = fmaf(static_cast<float>(i11[e]), sa1 * sb1, facc[1][1][e]);
                }
            }
        } else {
            IAcc8 i00{}, i01{}, i10{}, i11{};
            #pragma unroll
            for (int kw = 0; kw < 4; ++kw) {
                wmma_pair(as[buf][wrow + lane16][kw], as[buf][wrow + 16 + lane16][kw],
                          bs[buf][wcol + lane16][kw], bs[buf][wcol + 16 + lane16][kw],
                          i00, i01, i10, i11);
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sa0 = a_sc_s[buf][0][wrow + 2 * e + half_lane];
                const float sa1 = a_sc_s[buf][0][wrow + 16 + 2 * e + half_lane];
                facc[0][0][e] = fmaf(static_cast<float>(i00[e]), sa0 * sb0, facc[0][0][e]);
                facc[0][1][e] = fmaf(static_cast<float>(i01[e]), sa0 * sb1, facc[0][1][e]);
                facc[1][0][e] = fmaf(static_cast<float>(i10[e]), sa1 * sb0, facc[1][0][e]);
                facc[1][1][e] = fmaf(static_cast<float>(i11[e]), sa1 * sb1, facc[1][1][e]);
            }
        }

        if (more) store(buf ^ 1);
        __syncthreads();
        buf ^= 1;
    }

    // Coalesced uint4 epilogue via bs LDS (20,480 B >= 64 * 136 * 2 = 17,408 B, zero extra LDS!)
    if ((N & 7) == 0 && col0 + BN <= N) {
        constexpr int C_STRIDE = BN + 8;
        uint16_t* cs = reinterpret_cast<uint16_t*>(&bs[0][0][0]);
        #pragma unroll
        for (int j = 0; j < fn; ++j) {
            const int lc = wcol + 16 * j + lane16;
            const float bv = bias ? bf16_to_f32(bias[col0 + lc]) : 0.f;
            #pragma unroll
            for (int i = 0; i < fm; ++i) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int lr = wrow + 16 * i + 2 * e + half_lane;
                    float val = facc[i][j][e];
                    if (bias) val += bv;
                    cs[lr * C_STRIDE + lc] = f32_to_bf16(val);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            const int idx = t + iter * TH; // 0..1023 -> 64 rows x 16 uint4s/row
            const int lr = idx >> 4, lc8 = (idx & 15) << 3;
            const int row = row0 + lr;
            if (row < M) {
                *reinterpret_cast<uint4*>(c_bf16 + size_t(row) * N + col0 + lc8) =
                    *reinterpret_cast<const uint4*>(&cs[lr * C_STRIDE + lc8]);
            }
        }
        return;
    }

    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? bf16_to_f32(bias[col]) : 0.f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    float val = facc[i][j][e];
                    if (bias) val += bv;
                    c_bf16[size_t(row) * N + col] = f32_to_bf16(val);
                }
            }
        }
    }
#endif
}

// ============================================================================
// High-Reuse BM=128, BN=128 Native iu4 W4A4 WMMA Kernel (GA=128, GB=128)
// Single-buffered LDS (21.5 KB < 32 KB -> 2 WG/CU!), 64 WMMAs/barrier, 2x fewer B reads!
// ============================================================================
__global__ __launch_bounds__(256) void wmma_i4_group_bm128_kernel(
    const uint4* __restrict__ a_u4, const float* __restrict__ a_sc_t,
    const uint4* __restrict__ b_u4_k128, const __half* __restrict__ b_sc_t,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ c_bf16,
    int M, int N, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BM = 128, BN = 128, WM = 64, WN = 32, TH = 256;
    constexpr int waves_n = BN / WN, fm = WM / 16, fn = WN / 16;

    __shared__ __align__(16) uint4 as[BM][5]; // 10,240 B
    __shared__ __align__(16) uint4 bs[BN][5]; // 10,240 B
    __shared__ float a_sc_s[BM];              //    512 B
    __shared__ float b_sc_s[BN];              //    512 B (Total = 21,504 B -> 2 WG/CU!)

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int half_lane = lane >> 4;

    constexpr uint32_t grp = 4; // covers all 4 M-tiles of Backbone M=405 -> 1x B DRAM pass!
    const uint32_t tile = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t first_row_tile = (tile / (grp * gridDim.x)) * grp;
    const uint32_t tiles_in_group = min(grp, gridDim.y - first_row_tile);
    const uint32_t in_group = tile % (grp * gridDim.x);
    const int row0 = static_cast<int>(first_row_tile + in_group % tiles_in_group) * BM;
    const int col0 = static_cast<int>(in_group / tiles_in_group) * BN;

    const int wrow = (wave / waves_n) * WM;
    const int wcol = (wave % waves_n) * WN;
    const int stride_a = K >> 5;
    const int num_g128 = K >> 7;

    uint4 ra_reg[2], rb_reg[2];
    float sc_reg = 0.f;

    auto load = [&](int g128) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = t + i * TH;
            const int r = idx >> 2, k4 = idx & 3;
            const int row = row0 + r, col = col0 + r;
            ra_reg[i] = (row < M) ? a_u4[size_t(row) * stride_a + g128 * 4 + k4] : uint4{};
            rb_reg[i] = (col < N) ? b_u4_k128[((size_t(g128) * N + col) << 2) + k4] : uint4{};
        }
        if (t < 128) sc_reg = (row0 + t < M) ? a_sc_t[size_t(g128) * M + row0 + t] : 0.f;
        else         sc_reg = (col0 + (t - 128) < N) ? __half2float(b_sc_t[size_t(g128) * N + col0 + (t - 128)]) : 0.f;
    };

    auto store = [&]() {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = t + i * TH;
            const int r = idx >> 2, k4 = idx & 3;
            as[r][k4] = ra_reg[i];
            bs[r][k4] = rb_reg[i];
        }
        if (t < 128) a_sc_s[t] = sc_reg;
        else         b_sc_s[t - 128] = sc_reg;
    };

    Acc8 facc[fm][fn];
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j) facc[i][j] = Acc8{};

    load(0);
    store();
    __syncthreads();

    for (int g128 = 0; g128 < num_g128; ++g128) {
        const bool more = (g128 + 1 < num_g128);
        if (more) load(g128 + 1);

        IAcc8 iacc[fm][fn];
        #pragma unroll
        for (int i = 0; i < fm; ++i) { iacc[i][0] = IAcc8{}; iacc[i][1] = IAcc8{}; }

        #pragma unroll 1
        for (int kw = 0; kw < 4; ++kw) {
            const uint4 ub0 = bs[wcol + lane16][kw];
            const uint4 ub1 = bs[wcol + 16 + lane16][kw];
            const I32x2 fb0_lo{static_cast<int32_t>(ub0.x), static_cast<int32_t>(ub0.y)};
            const I32x2 fb1_lo{static_cast<int32_t>(ub1.x), static_cast<int32_t>(ub1.y)};
            const I32x2 fb0_hi{static_cast<int32_t>(ub0.z), static_cast<int32_t>(ub0.w)};
            const I32x2 fb1_hi{static_cast<int32_t>(ub1.z), static_cast<int32_t>(ub1.w)};
            #pragma unroll
            for (int i = 0; i < fm; ++i) {
                const uint4 ua = as[wrow + 16 * i + lane16][kw];
                const I32x2 fa_lo{static_cast<int32_t>(ua.x), static_cast<int32_t>(ua.y)};
                const I32x2 fa_hi{static_cast<int32_t>(ua.z), static_cast<int32_t>(ua.w)};
                iacc[i][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa_lo, true, fb0_lo, iacc[i][0], false);
                iacc[i][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa_lo, true, fb1_lo, iacc[i][1], false);
                iacc[i][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa_hi, true, fb0_hi, iacc[i][0], false);
                iacc[i][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, fa_hi, true, fb1_hi, iacc[i][1], false);
            }
        }

        const float sb0 = b_sc_s[wcol + lane16];
        const float sb1 = b_sc_s[wcol + 16 + lane16];
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sa = a_sc_s[wrow + 16 * i + 2 * e + half_lane];
                facc[i][0][e] = fmaf(static_cast<float>(iacc[i][0][e]), sa * sb0, facc[i][0][e]);
                facc[i][1][e] = fmaf(static_cast<float>(iacc[i][1][e]), sa * sb1, facc[i][1][e]);
            }
        }

        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }

    if ((N & 7) == 0 && col0 + BN <= N) {
        constexpr int C_STRIDE = BN + 8;
        uint16_t* cs = reinterpret_cast<uint16_t*>(&as[0][0]);
        const int col_a = col0 + wcol + lane16;
        const int col_b = col0 + wcol + 16 + lane16;
        const float bv0 = bias ? bf16_to_f32(bias[col_a]) : 0.f;
        const float bv1 = bias ? bf16_to_f32(bias[col_b]) : 0.f;
        const int wave_m = wave / waves_n;
        #pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            __syncthreads();
            if (wave_m == half) {
                #pragma unroll
                for (int i = 0; i < fm; ++i) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int lr = 16 * i + 2 * e + half_lane;
                        cs[lr * C_STRIDE + wcol + lane16]      = f32_to_bf16(facc[i][0][e] + bv0);
                        cs[lr * C_STRIDE + wcol + 16 + lane16] = f32_to_bf16(facc[i][1][e] + bv1);
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = t + iter * TH;
                const int lr = idx >> 4, lc8 = (idx & 15) << 3;
                const int row = row0 + half * 64 + lr;
                if (row < M) {
                    *reinterpret_cast<uint4*>(c_bf16 + size_t(row) * N + col0 + lc8) =
                        *reinterpret_cast<const uint4*>(&cs[lr * C_STRIDE + lc8]);
                }
            }
        }
        return;
    }

    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? bf16_to_f32(bias[col]) : 0.f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) c_bf16[size_t(row) * N + col] = f32_to_bf16(facc[i][j][e] + bv);
            }
        }
    }
#endif
}

} // namespace

bool supported() {
    static const bool ok = [] {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) != hipSuccess) return false;
        return std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0 &&
               (prop.gcnArchName[7] == '\0' || prop.gcnArchName[7] == ':');
    }();
    return ok;
}

void bf16_gemm_nt(const void* a_bf16, const void* b_bf16, const void* bias_bf16,
                  void* c_bf16, int M, int N, int K) {
    if (K % 8 == 0) {
        dispatch_bf16_fast<0>(a_bf16, b_bf16, nullptr, bias_bf16, c_bf16, M, N, K, 0);
        return;
    }
    const auto* ap = static_cast<const uint16_t*>(a_bf16);
    const auto* bp = static_cast<const uint16_t*>(b_bf16);
    const auto* biasp = static_cast<const uint16_t*>(bias_bf16);
    auto* cp = static_cast<uint16_t*>(c_bf16);
    if (M <= 32) {
        dim3 grid((N + 127) / 128, (M + 31) / 32);
        wmma_bf16_anyk_kernel<32, 128, 16, 32><<<grid, 256>>>(ap, bp, biasp, cp, M, N, K, false);
    } else if (M <= 64) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        wmma_bf16_anyk_kernel<64, 128, 32, 32><<<grid, 256>>>(ap, bp, biasp, cp, M, N, K, false);
    } else {
        const bool rf = (M >= 256 && N >= 256);
        const unsigned mt = static_cast<unsigned>((M + 127) / 128);
        const unsigned nt = static_cast<unsigned>((N + 127) / 128);
        dim3 grid = rf ? dim3(mt, nt) : dim3(nt, mt);
        wmma_bf16_anyk_kernel<128, 128, 64, 32><<<grid, 256>>>(ap, bp, biasp, cp, M, N, K, rf);
    }
    check_launch("wmma_bf16_anyk");
}

void w4a16_bf16_gemm(const void* a_bf16, const void* w_u4, const void* s_fp16,
                     const void* bias_bf16, void* c_bf16, int M, int N, int K) {
    dispatch_bf16_fast<2>(a_bf16, w_u4, s_fp16, bias_bf16, c_bf16, M, N, K, 7);
}

void w8a16_bf16_gemm(const void* a_bf16, const void* w_i8, const void* s_fp32,
                     const void* bias_bf16, void* c_bf16, int M, int N, int K, int group_size) {
    const int shift = (group_size == 64) ? 6 : 7;
    dispatch_bf16_fast<1>(a_bf16, w_i8, s_fp32, bias_bf16, c_bf16, M, N, K, shift);
}

void pack_i8_k64_inplace(void* w_i8, void* s_f32, int N, int K, int group_size) {
    const size_t w_bytes = size_t(N) * K;
    const int num_g = K / group_size;
    const size_t s_bytes = size_t(N) * num_g * sizeof(float);
    void* scratch = h3::gpu_unpack_scratch(std::max(w_bytes, s_bytes));

    const int row_words = K / 16;
    const int64_t total_w = int64_t(N) * row_words;
    pack_k64_words_kernel<4><<<static_cast<int>((total_w + 255) / 256), 256>>>(
        static_cast<const uint4*>(w_i8), static_cast<uint4*>(scratch), N, row_words);
    check_launch("pack_i8_k64");
    h3::hip_check(hipMemcpyAsync(w_i8, scratch, w_bytes, hipMemcpyDeviceToDevice, nullptr), "pack_i8_k64 copy");

    const int64_t total_s = int64_t(N) * num_g;
    transpose_2d_kernel<float><<<static_cast<int>((total_s + 255) / 256), 256>>>(
        static_cast<const float*>(s_f32), static_cast<float*>(scratch), N, num_g);
    check_launch("transpose_s_f32");
    h3::hip_check(hipMemcpyAsync(s_f32, scratch, s_bytes, hipMemcpyDeviceToDevice, nullptr), "transpose_s_f32 copy");
}

__global__ __launch_bounds__(256) void requant_i8_to_u4_k128_kernel(
    const int8_t* __restrict__ w_i8, const float* __restrict__ s_f32,
    uint8_t* __restrict__ dst_u4_k128, __half* __restrict__ dst_s_f16_t,
    int N, int K, int group_size) {
    // 1 warp (32 lanes) handles 1 group of 128 weights for row n, g128!
    const int num_g128 = K >> 7;
    const int64_t total_g = int64_t(N) * num_g128;
    const int64_t warp_id = int64_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (warp_id >= total_g) return;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(warp_id / num_g128);
    const int g128 = static_cast<int>(warp_id % num_g128);
    const int k_base = g128 << 7;

    const int num_gs = K / group_size;
    const float sc_lo = (group_size == 64)
        ? s_f32[size_t(n) * num_gs + (g128 * 2 + (lane >> 4))]
        : s_f32[size_t(n) * num_gs + g128];

    const int8_t* sp = w_i8 + size_t(n) * K + k_base + lane * 4;
    float v[4];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = static_cast<float>(sp[i]) * sc_lo;
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = warp_max_f32(amax);
    const float sc = amax * (1.f / 7.f);
    const float inv = (amax > 0.f) ? (7.f / amax) : 0.f;
    if (lane == 0) dst_s_f16_t[size_t(g128) * N + n] = __float2half(sc);

    int q[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = max(-7, min(7, __float2int_rn(v[i] * inv)));
    uint8_t* dp = dst_u4_k128 + (size_t(g128) * N + n) * 64 + lane * 2;
    dp[0] = static_cast<uint8_t>((q[0] & 0xF) | ((q[1] & 0xF) << 4));
    dp[1] = static_cast<uint8_t>((q[2] & 0xF) | ((q[3] & 0xF) << 4));
}

void pack_u4_k64_inplace(void* w_u4, void* s_f16, int N, int K) {
    // Pack INT4 weights into K128-major [K/128, N, 64B] (4 uint4 words per 128 elems)
    // so both native iu4 W4A4 (BK=128) and W4A8/smallm_kpar read 100% coalesced tiles.
    const size_t w_bytes = size_t(N) * (K / 2);
    const int num_g = K / 128;
    const size_t s_bytes = size_t(N) * num_g * sizeof(uint16_t);
    void* scratch = h3::gpu_unpack_scratch(std::max(w_bytes, s_bytes));

    const int row_words = K / 32;
    const int64_t total_w = int64_t(N) * row_words;
    pack_k64_words_kernel<4><<<static_cast<int>((total_w + 255) / 256), 256>>>(
        static_cast<const uint4*>(w_u4), static_cast<uint4*>(scratch), N, row_words);
    check_launch("pack_u4_k128");
    h3::hip_check(hipMemcpyAsync(w_u4, scratch, w_bytes, hipMemcpyDeviceToDevice, nullptr), "pack_u4_k128 copy");

    const int64_t total_s = int64_t(N) * num_g;
    transpose_2d_kernel<uint16_t><<<static_cast<int>((total_s + 255) / 256), 256>>>(
        static_cast<const uint16_t*>(s_f16), static_cast<uint16_t*>(scratch), N, num_g);
    check_launch("transpose_s_f16");
    h3::hip_check(hipMemcpyAsync(s_f16, scratch, s_bytes, hipMemcpyDeviceToDevice, nullptr), "transpose_s_f16 copy");
}

void requant_i8_to_u4_k128(const void* w_i8, const void* s_f32, void* dst_u4_k128, void* dst_s_f16_t,
                           int N, int K, int group_size) {
    const int64_t total_g = int64_t(N) * (K / 128);
    const int blocks = static_cast<int>((total_g + 7) / 8);
    requant_i8_to_u4_k128_kernel<<<blocks, 256>>>(
        static_cast<const int8_t*>(w_i8), static_cast<const float*>(s_f32),
        static_cast<uint8_t*>(dst_u4_k128), static_cast<__half*>(dst_s_f16_t),
        N, K, group_size);
    check_launch("requant_i8_to_u4_k128");
}

void w8a8_packed_gemm(const void* a_bf16, const void* w_i8_packed, const void* s_f32_t,
                      const void* bias_bf16, void* c_bf16, int M, int N, int K, int group_size) {
    const auto* ap = static_cast<const uint16_t*>(a_bf16);
    const auto* bp = static_cast<const uint16_t*>(bias_bf16);
    auto* cp = static_cast<uint16_t*>(c_bf16);
    const int shift = (group_size == 64) ? 6 : 7;
    if (M <= 32) {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        wmma_smallm_kpar_packed_kernel<false, 32, 32, 8><<<grid, 256>>>(
            ap, w_i8_packed, s_f32_t, bp, cp, M, N, K, shift);
        check_launch("w8a8_smallm_kpar");
        return;
    }
    const int num_g = K / group_size;
    const size_t a_i8_bytes = (size_t(M) * K + 255u) & ~size_t{255u};
    const size_t a_sc_bytes = size_t(num_g) * M * sizeof(float);
    auto* scratch = static_cast<char*>(h3::gpu_unpack_scratch(a_i8_bytes + a_sc_bytes));
    auto* a_i8 = reinterpret_cast<int8_t*>(scratch);
    auto* a_sc = reinterpret_cast<float*>(scratch + a_i8_bytes);

    const int64_t total_groups = int64_t(M) * num_g;
    const int q_blocks = static_cast<int>((total_groups + 7) / 8);
    const bool use_bm128 = (M >= 512) && (std::getenv("LOCAVATAR_NO_BM128") == nullptr);
    dim3 grid(static_cast<unsigned>((N + 127) / 128),
              static_cast<unsigned>(use_bm128 ? ((M + 127) / 128) : ((M + 63) / 64)));
    if (group_size == 64) {
        quantize_bf16_group_kernel<64, false><<<q_blocks, 256>>>(ap, a_i8, a_sc, M, K);
        check_launch("quantize_a_g64");
        if (use_bm128) {
            wmma_i8_group_bm128_kernel<64><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc,
                static_cast<const I32x4*>(w_i8_packed), static_cast<const float*>(s_f32_t), bp, cp, M, N, K);
        } else {
            wmma_i8_group_kernel<false, 64><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc, w_i8_packed, s_f32_t, bp, cp, M, N, K);
        }
    } else {
        quantize_bf16_group_kernel<128, false><<<q_blocks, 256>>>(ap, a_i8, a_sc, M, K);
        check_launch("quantize_a_g128");
        if (use_bm128) {
            wmma_i8_group_bm128_kernel<128><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc,
                static_cast<const I32x4*>(w_i8_packed), static_cast<const float*>(s_f32_t), bp, cp, M, N, K);
        } else {
            wmma_i8_group_kernel<false, 128><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc, w_i8_packed, s_f32_t, bp, cp, M, N, K);
        }
    }
    check_launch("wmma_i8_group_w8a8");
}

void w8a8_packed_rms_gemm(const void* a_bf16, const void* rms_scale_f32, int prefix, int start,
                          const void* w_i8_packed, const void* s_f32_t,
                          const void* bias_bf16, void* c_bf16, int M, int N, int K, int group_size) {
    const auto* ap = static_cast<const uint16_t*>(a_bf16);
    const auto* sp = static_cast<const float*>(rms_scale_f32);
    const auto* bp = static_cast<const uint16_t*>(bias_bf16);
    auto* cp = static_cast<uint16_t*>(c_bf16);
    const int num_g = K / group_size;
    const size_t a_i8_bytes = (size_t(M) * K + 255u) & ~size_t{255u};
    const size_t a_sc_bytes = size_t(num_g) * M * sizeof(float);
    auto* scratch = static_cast<char*>(h3::gpu_unpack_scratch(a_i8_bytes + a_sc_bytes));
    auto* a_i8 = reinterpret_cast<int8_t*>(scratch);
    auto* a_sc = reinterpret_cast<float*>(scratch + a_i8_bytes);

    const bool use_bm128 = (M >= 512) && (std::getenv("LOCAVATAR_NO_BM128") == nullptr);
    dim3 grid(static_cast<unsigned>((N + 127) / 128),
              static_cast<unsigned>(use_bm128 ? ((M + 127) / 128) : ((M + 63) / 64)));
    if (group_size == 64) {
        rms_quantize_bf16_4096_kernel<64><<<M, 256>>>(ap, sp, a_i8, a_sc, M, prefix, start);
        check_launch("rms_quantize_a_g64");
        if (use_bm128) {
            wmma_i8_group_bm128_kernel<64><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc,
                static_cast<const I32x4*>(w_i8_packed), static_cast<const float*>(s_f32_t), bp, cp, M, N, K);
        } else {
            wmma_i8_group_kernel<false, 64><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc, w_i8_packed, s_f32_t, bp, cp, M, N, K);
        }
    } else {
        rms_quantize_bf16_4096_kernel<128><<<M, 256>>>(ap, sp, a_i8, a_sc, M, prefix, start);
        check_launch("rms_quantize_a_g128");
        if (use_bm128) {
            wmma_i8_group_bm128_kernel<128><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc,
                static_cast<const I32x4*>(w_i8_packed), static_cast<const float*>(s_f32_t), bp, cp, M, N, K);
        } else {
            wmma_i8_group_kernel<false, 128><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc, w_i8_packed, s_f32_t, bp, cp, M, N, K);
        }
    }
    check_launch("wmma_i8_group_w8a8_rms");
}

void w8a8_packed_swiglu_gemm(const void* a_2k_bf16, const void* w_i8_packed, const void* s_f32_t,
                             const void* bias_bf16, void* c_bf16, int M, int N, int K, int group_size) {
    const auto* ap = static_cast<const uint16_t*>(a_2k_bf16);
    const auto* bp = static_cast<const uint16_t*>(bias_bf16);
    auto* cp = static_cast<uint16_t*>(c_bf16);
    const int shift = (group_size == 64) ? 6 : 7;
    if (M <= 32) {
        const int64_t count = int64_t(M) * K;
        auto* tmp = static_cast<uint16_t*>(h3::gpu_unpack_scratch(size_t(count) * sizeof(uint16_t)));
        swiglu_bf16_simple_kernel<<<static_cast<int>((count + 255) / 256), 256>>>(ap, tmp, count, K);
        check_launch("swiglu_smallm");
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        wmma_smallm_kpar_packed_kernel<false, 32, 32, 8><<<grid, 256>>>(
            tmp, w_i8_packed, s_f32_t, bp, cp, M, N, K, shift);
        check_launch("w8a8_swiglu_smallm_kpar");
        return;
    }
    const int num_g = K / group_size;
    const size_t a_i8_bytes = (size_t(M) * K + 255u) & ~size_t{255u};
    const size_t a_sc_bytes = size_t(num_g) * M * sizeof(float);
    auto* scratch = static_cast<char*>(h3::gpu_unpack_scratch(a_i8_bytes + a_sc_bytes));
    auto* a_i8 = reinterpret_cast<int8_t*>(scratch);
    auto* a_sc = reinterpret_cast<float*>(scratch + a_i8_bytes);

    const int64_t total_groups = int64_t(M) * num_g;
    const int q_blocks = static_cast<int>((total_groups + 7) / 8);
    const bool use_bm128 = (M >= 512) && (std::getenv("LOCAVATAR_NO_BM128") == nullptr);
    dim3 grid(static_cast<unsigned>((N + 127) / 128),
              static_cast<unsigned>(use_bm128 ? ((M + 127) / 128) : ((M + 63) / 64)));
    if (group_size == 64) {
        quantize_bf16_group_kernel<64, true><<<q_blocks, 256>>>(ap, a_i8, a_sc, M, K);
        check_launch("swiglu_quantize_a_g64");
        if (use_bm128) {
            wmma_i8_group_bm128_kernel<64><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc,
                static_cast<const I32x4*>(w_i8_packed), static_cast<const float*>(s_f32_t), bp, cp, M, N, K);
        } else {
            wmma_i8_group_kernel<false, 64><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc, w_i8_packed, s_f32_t, bp, cp, M, N, K);
        }
    } else {
        quantize_bf16_group_kernel<128, true><<<q_blocks, 256>>>(ap, a_i8, a_sc, M, K);
        check_launch("swiglu_quantize_a_g128");
        if (use_bm128) {
            wmma_i8_group_bm128_kernel<128><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc,
                static_cast<const I32x4*>(w_i8_packed), static_cast<const float*>(s_f32_t), bp, cp, M, N, K);
        } else {
            wmma_i8_group_kernel<false, 128><<<grid, 256>>>(
                reinterpret_cast<const I32x4*>(a_i8), a_sc, w_i8_packed, s_f32_t, bp, cp, M, N, K);
        }
    }
    check_launch("wmma_i8_group_w8a8_swiglu");
}

void w4a8_packed_gemm(const void* a_bf16, const void* w_u4_packed, const void* s_f16_t,
                      const void* bias_bf16, void* c_bf16, int M, int N, int K) {
    const auto* ap = static_cast<const uint16_t*>(a_bf16);
    const auto* bp = static_cast<const uint16_t*>(bias_bf16);
    auto* cp = static_cast<uint16_t*>(c_bf16);
    if (M <= 32) {
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        wmma_smallm_kpar_packed_kernel<true, 32, 32, 8><<<grid, 256>>>(
            ap, w_u4_packed, s_f16_t, bp, cp, M, N, K, 7);
        check_launch("w4a8_smallm_kpar");
        return;
    }
    static const bool use_w4a4 = (std::getenv("LOCAVATAR_BB_W4A8") == nullptr);
    static const bool use_ga128 = (std::getenv("LOCAVATAR_BB_GA64") == nullptr);
    if (use_w4a4) {
        const int ga = use_ga128 ? 128 : 64;
        const int num_ga = K / ga;
        const size_t a_u4_bytes = (size_t(M) * (K / 2) + 255u) & ~size_t{255u};
        const size_t a_sc_bytes = size_t(num_ga) * M * sizeof(float);
        auto* scratch = static_cast<char*>(h3::gpu_unpack_scratch(a_u4_bytes + a_sc_bytes));
        auto* a_u4 = reinterpret_cast<uint8_t*>(scratch);
        auto* a_sc = reinterpret_cast<float*>(scratch + a_u4_bytes);
        const int q_blocks = static_cast<int>((int64_t(M) * num_ga + 7) / 8);
        if (use_ga128) {
            quantize_bf16_to_i4_kernel<128, false><<<q_blocks, 256>>>(ap, a_u4, a_sc, M, K);
            check_launch("quantize_a_w4a4_g128");
            if (M >= 256 && (std::getenv("LOCAVATAR_NO_BM128") == nullptr)) {
                dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
                wmma_i4_group_bm128_kernel<<<grid, 256>>>(
                    reinterpret_cast<const uint4*>(a_u4), a_sc,
                    reinterpret_cast<const uint4*>(w_u4_packed), static_cast<const __half*>(s_f16_t),
                    bp, cp, M, N, K);
            } else {
                dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
                wmma_i4_group_kernel<128><<<grid, 256>>>(
                    reinterpret_cast<const uint4*>(a_u4), a_sc,
                    reinterpret_cast<const uint4*>(w_u4_packed), static_cast<const __half*>(s_f16_t),
                    bp, cp, M, N, K);
            }
        } else {
            quantize_bf16_to_i4_kernel<64, false><<<q_blocks, 256>>>(ap, a_u4, a_sc, M, K);
            check_launch("quantize_a_w4a4_g64");
            dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
            wmma_i4_group_kernel<64><<<grid, 256>>>(
                reinterpret_cast<const uint4*>(a_u4), a_sc,
                reinterpret_cast<const uint4*>(w_u4_packed), static_cast<const __half*>(s_f16_t),
                bp, cp, M, N, K);
        }
        check_launch("wmma_i4_group_w4a4");
        return;
    }
    const int num_g = K / 128;
    const size_t a_i8_bytes = (size_t(M) * K + 255u) & ~size_t{255u};
    const size_t a_sc_bytes = size_t(num_g) * M * sizeof(float);
    auto* scratch = static_cast<char*>(h3::gpu_unpack_scratch(a_i8_bytes + a_sc_bytes));
    auto* a_i8 = reinterpret_cast<int8_t*>(scratch);
    auto* a_sc = reinterpret_cast<float*>(scratch + a_i8_bytes);

    const int64_t total_groups = int64_t(M) * num_g;
    const int q_blocks = static_cast<int>((total_groups + 7) / 8);
    quantize_bf16_group_kernel<128, false><<<q_blocks, 256>>>(ap, a_i8, a_sc, M, K);
    check_launch("quantize_a_w4a8_g128");
    dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
    wmma_i8_group_kernel<true, 128><<<grid, 256>>>(
        reinterpret_cast<const I32x4*>(a_i8), a_sc, w_u4_packed, s_f16_t, bp, cp, M, N, K);
    check_launch("wmma_i8_group_w4a8");
}

void w4a8_packed_swiglu_gemm(const void* a_2k_bf16, const void* w_u4_packed, const void* s_f16_t,
                             const void* bias_bf16, void* c_bf16, int M, int N, int K) {
    const auto* ap = static_cast<const uint16_t*>(a_2k_bf16);
    const auto* bp = static_cast<const uint16_t*>(bias_bf16);
    auto* cp = static_cast<uint16_t*>(c_bf16);
    if (M <= 32) {
        const int64_t count = int64_t(M) * K;
        auto* tmp = static_cast<uint16_t*>(h3::gpu_unpack_scratch(size_t(count) * sizeof(uint16_t)));
        swiglu_bf16_simple_kernel<<<static_cast<int>((count + 255) / 256), 256>>>(ap, tmp, count, K);
        check_launch("swiglu_w4a8_smallm");
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        wmma_smallm_kpar_packed_kernel<true, 32, 32, 8><<<grid, 256>>>(
            tmp, w_u4_packed, s_f16_t, bp, cp, M, N, K, 7);
        check_launch("w4a8_swiglu_smallm_kpar");
        return;
    }
    static const bool use_w4a4 = (std::getenv("LOCAVATAR_BB_W4A8") == nullptr);
    static const bool use_ga128 = (std::getenv("LOCAVATAR_BB_GA64") == nullptr);
    if (use_w4a4) {
        const int ga = use_ga128 ? 128 : 64;
        const int num_ga = K / ga;
        const size_t a_u4_bytes = (size_t(M) * (K / 2) + 255u) & ~size_t{255u};
        const size_t a_sc_bytes = size_t(num_ga) * M * sizeof(float);
        auto* scratch = static_cast<char*>(h3::gpu_unpack_scratch(a_u4_bytes + a_sc_bytes));
        auto* a_u4 = reinterpret_cast<uint8_t*>(scratch);
        auto* a_sc = reinterpret_cast<float*>(scratch + a_u4_bytes);
        const int q_blocks = static_cast<int>((int64_t(M) * num_ga + 7) / 8);
        if (use_ga128) {
            quantize_bf16_to_i4_kernel<128, true><<<q_blocks, 256>>>(ap, a_u4, a_sc, M, K);
            check_launch("swiglu_quantize_w4a4_g128");
            if (M >= 256 && (std::getenv("LOCAVATAR_NO_BM128") == nullptr)) {
                dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
                wmma_i4_group_bm128_kernel<<<grid, 256>>>(
                    reinterpret_cast<const uint4*>(a_u4), a_sc,
                    reinterpret_cast<const uint4*>(w_u4_packed), static_cast<const __half*>(s_f16_t),
                    bp, cp, M, N, K);
            } else {
                dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
                wmma_i4_group_kernel<128><<<grid, 256>>>(
                    reinterpret_cast<const uint4*>(a_u4), a_sc,
                    reinterpret_cast<const uint4*>(w_u4_packed), static_cast<const __half*>(s_f16_t),
                    bp, cp, M, N, K);
            }
        } else {
            quantize_bf16_to_i4_kernel<64, true><<<q_blocks, 256>>>(ap, a_u4, a_sc, M, K);
            check_launch("swiglu_quantize_w4a4_g64");
            dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
            wmma_i4_group_kernel<64><<<grid, 256>>>(
                reinterpret_cast<const uint4*>(a_u4), a_sc,
                reinterpret_cast<const uint4*>(w_u4_packed), static_cast<const __half*>(s_f16_t),
                bp, cp, M, N, K);
        }
        check_launch("wmma_i4_group_w4a4_swiglu");
        return;
    }
    const int num_g = K / 128;
    const size_t a_i8_bytes = (size_t(M) * K + 255u) & ~size_t{255u};
    const size_t a_sc_bytes = size_t(num_g) * M * sizeof(float);
    auto* scratch = static_cast<char*>(h3::gpu_unpack_scratch(a_i8_bytes + a_sc_bytes));
    auto* a_i8 = reinterpret_cast<int8_t*>(scratch);
    auto* a_sc = reinterpret_cast<float*>(scratch + a_i8_bytes);

    const int64_t total_groups = int64_t(M) * num_g;
    const int q_blocks = static_cast<int>((total_groups + 7) / 8);
    quantize_bf16_group_kernel<128, true><<<q_blocks, 256>>>(ap, a_i8, a_sc, M, K);
    check_launch("swiglu_quantize_w4a8_g128");
    dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
    wmma_i8_group_kernel<true, 128><<<grid, 256>>>(
        reinterpret_cast<const I32x4*>(a_i8), a_sc, w_u4_packed, s_f16_t, bp, cp, M, N, K);
    check_launch("wmma_i8_group_w4a8_swiglu");
}

void fp16_gemm_nt(const void* a_fp16, const void* b_fp16, const void* bias_fp16,
                  void* c_fp16, int M, int N, int K, bool apply_lrelu, float slope) {
    const auto* ap = static_cast<const _Float16*>(a_fp16);
    const auto* bp = static_cast<const _Float16*>(b_fp16);
    const auto* biasp = static_cast<const _Float16*>(bias_fp16);
    auto* cp = static_cast<_Float16*>(c_fp16);
    const bool fast_k = (K % 8 == 0);
    if (N <= 64) {
        dim3 grid((M + 127) / 128, (N + 63) / 64);
        if (fast_k) {
            wmma_fp16_kernel<128, 64, 32, 32, true><<<grid, 256>>>(ap, bp, biasp, cp, M, N, K, apply_lrelu, slope, true);
        } else {
            wmma_fp16_kernel<128, 64, 32, 32, false><<<grid, 256>>>(ap, bp, biasp, cp, M, N, K, apply_lrelu, slope, true);
        }
    } else {
        const bool rf = (M >= 256);
        const unsigned mt = static_cast<unsigned>((M + 127) / 128);
        const unsigned nt = static_cast<unsigned>((N + 127) / 128);
        dim3 grid = rf ? dim3(mt, nt) : dim3(nt, mt);
        if (fast_k) {
            wmma_fp16_kernel<128, 128, 64, 32, true><<<grid, 256>>>(ap, bp, biasp, cp, M, N, K, apply_lrelu, slope, rf);
        } else {
            wmma_fp16_kernel<128, 128, 64, 32, false><<<grid, 256>>>(ap, bp, biasp, cp, M, N, K, apply_lrelu, slope, rf);
        }
    }
    check_launch("wmma_fp16_gemm");
}

__global__ __launch_bounds__(256) void wmma_fp16_pair_kernel(
    const _Float16* __restrict__ a, const _Float16* __restrict__ w0,
    const _Float16* __restrict__ b, const _Float16* __restrict__ w1,
    const _Float16* __restrict__ bias, _Float16* __restrict__ out,
    int M, int N, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BM = 128, BN = 64, BK = 32, WM = 32, WN = 32, PAD = 8, TH = 256;
    constexpr int fm = WM / 16, fn = WN / 16, waves_n = BN / WN;
    __shared__ __align__(16) _Float16 as[BM][BK + PAD];
    __shared__ __align__(16) _Float16 bs[BN][BK + PAD];
    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int row0 = blockIdx.x * BM;
    const int col0 = blockIdx.y * BN;
    const int wrow = (wave / waves_n) * WM, wcol = (wave % waves_n) * WN;
    Acc8 acc[fm][fn];
    for (auto& r : acc) for (auto& x : r) x = Acc8{};
    auto accum_pair = [&](const _Float16* x_ptr, const _Float16* w_ptr) {
        for (int k0 = 0; k0 < K; k0 += BK) {
            for (int idx = t; idx < (BM * BK) / 8; idx += TH) {
                const int r = idx >> 2, c8 = (idx & 3) << 3;
                *reinterpret_cast<uint4*>(&as[r][c8]) = (row0 + r < M && k0 + c8 < K)
                    ? *reinterpret_cast<const uint4*>(x_ptr + size_t(row0 + r) * K + k0 + c8) : uint4{};
            }
            for (int idx = t; idx < (BN * BK) / 8; idx += TH) {
                const int r = idx >> 2, c8 = (idx & 3) << 3;
                *reinterpret_cast<uint4*>(&bs[r][c8]) = (col0 + r < N && k0 + c8 < K)
                    ? *reinterpret_cast<const uint4*>(w_ptr + size_t(col0 + r) * K + k0 + c8) : uint4{};
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                Half16 fb[fn];
                #pragma unroll
                for (int j = 0; j < fn; ++j) fb[j] = *reinterpret_cast<const Half16*>(&bs[wcol + 16 * j + lane16][kk]);
                #pragma unroll
                for (int i = 0; i < fm; ++i) {
                    const Half16 fa = *reinterpret_cast<const Half16*>(&as[wrow + 16 * i + lane16][kk]);
                    #pragma unroll
                    for (int j = 0; j < fn; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, fb[j], acc[i][j]);
                }
            }
            __syncthreads();
        }
    };
    accum_pair(a, w0);
    accum_pair(b, w1);
    const int half_lane = lane >> 4;
    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? static_cast<float>(bias[col]) : 0.f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) out[size_t(row) * N + col] = static_cast<_Float16>(acc[i][j][e] + bv);
            }
        }
    }
#endif
}

void fp16_addmm_pair_nt(const void* a_fp16, const void* w0_nk_fp16,
                        const void* b_fp16, const void* w1_nk_fp16,
                        const void* bias_fp16, void* out_fp16, int M, int N, int K) {
    dim3 grid((M + 127) / 128, (N + 63) / 64);
    wmma_fp16_pair_kernel<<<grid, 256>>>(
        static_cast<const _Float16*>(a_fp16), static_cast<const _Float16*>(w0_nk_fp16),
        static_cast<const _Float16*>(b_fp16), static_cast<const _Float16*>(w1_nk_fp16),
        static_cast<const _Float16*>(bias_fp16), static_cast<_Float16*>(out_fp16), M, N, K);
    check_launch("wmma_fp16_pair");
}

// ============================================================================
// Pack [Cout, Kt, 3, 3, Cin] BF16 -> [Kt * 9, Cin / 32, Cout, 32] BF16 (in uint4 units)
// Gives 100% coalesced 4 KB weight bursts in direct_conv3d_chunk32_kernel!
// ============================================================================
__global__ void pack_conv3d_bf16_ck32_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst,
    int Cout, int num_taps, int num_kc) {
    const int64_t total = int64_t(Cout) * num_taps * num_kc * 4;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int w4 = static_cast<int>(idx & 3);
    int64_t rem = idx >> 2;
    const int co = static_cast<int>(rem % Cout);
    rem /= Cout;
    const int kc = static_cast<int>(rem % num_kc);
    const int tap = static_cast<int>(rem / num_kc);
    const int64_t src_idx = ((int64_t(co) * num_taps + tap) * num_kc + kc) * 4 + w4;
    dst[idx] = src[src_idx];
}

// ============================================================================
// Direct Zero-Im2Col Chunked (CK=32) 3D/2D Conv (Kt in {1,3}, 3x3, pad_h=1, pad_w=1)
// Supports BF16 (LightVAE / Feedback VAE / LatentUpscaler) and FP16 (NanoVSR).
// LDS: sx[10][18][40] (14.4 KB) + sw[2][64][40] (10.2 KB) = 24.6 KB -> 2 WG/CU!
// ============================================================================
template <bool IsFp16, int Kt, bool PackedW, bool PadT>
__global__ __launch_bounds__(256) void direct_conv3d_chunk32_kernel(
    const void* __restrict__ x_ptr, const void* __restrict__ w_ptr,
    const void* __restrict__ bias_ptr, void* __restrict__ out_ptr,
    int N, int Tin, int H, int W, int Cin, int Cout,
    bool apply_lrelu, float slope) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    using Elem = std::conditional_t<IsFp16, _Float16, uint16_t>;
    using Vec16 = std::conditional_t<IsFp16, Half16, Bf16x16>;
    constexpr int TY = 8, TX = 16, HY = TY + 2, HX = TX + 2, CK = 32, STRIDE = CK + 8;
    constexpr int CO_TILE = 64;

    __shared__ __align__(16) Elem sx[HY][HX][STRIDE];
    __shared__ __align__(16) Elem sw[2][CO_TILE][STRIDE];

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int Tout = PadT ? Tin : (Tin - Kt + 1);
    const int tiles_y = (H + TY - 1) / TY;
    const int tx0 = blockIdx.x * TX;
    const int ty_idx = blockIdx.y % tiles_y;
    const int nt = blockIdx.y / tiles_y;
    const int ot = nt % Tout;
    const int n  = nt / Tout;
    const int ty0 = ty_idx * TY;
    const int co0 = blockIdx.z * CO_TILE;

    const auto* x = static_cast<const Elem*>(x_ptr);
    const auto* w = static_cast<const Elem*>(w_ptr);
    const auto* w_u4 = static_cast<const uint4*>(w_ptr);
    const auto* bias = static_cast<const Elem*>(bias_ptr);
    auto* out = static_cast<Elem*>(out_ptr);

    const size_t w_stride = size_t(Kt) * 9 * Cin;
    const int num_kc = Cin >> 5;
    const int wr = t >> 2, w4 = t & 3, wc8 = w4 << 3;
    const int w_co = co0 + wr;
    const bool w_valid = (w_co < Cout);

    auto load_w = [&](int tap, int kc0) -> uint4 {
        if (!w_valid) return uint4{};
        if constexpr (PackedW) {
            return w_u4[((size_t(tap) * num_kc + (kc0 >> 5)) * Cout + w_co) * 4 + w4];
        } else {
            return *reinterpret_cast<const uint4*>(w + size_t(w_co) * w_stride + size_t(tap) * Cin + kc0 + wc8);
        }
    };

    const int wrow = (wave >> 1) * 32, wcol = (wave & 1) * 32;
    const int p0 = wrow + lane16, p1 = wrow + 16 + lane16;
    const int py0 = p0 >> 4, px0 = p0 & 15;
    const int py1 = p1 >> 4, px1 = p1 & 15;

    Acc8 acc00{}, acc01{}, acc10{}, acc11{};

    #pragma unroll 1
    for (int kt = 0; kt < Kt; ++kt) {
        const int it = ot + kt - (PadT ? 1 : 0);
        if constexpr (PadT) {
            if (it < 0 || it >= Tin) continue;
        }
        const Elem* x_slice = x + (size_t(n) * Tin + it) * H * W * Cin;
        for (int kc0 = 0; kc0 < Cin; kc0 += CK) {
            // 1. Load spatial halo [10][18][32]
            for (int idx = t; idx < HY * HX * (CK / 8); idx += 256) {
                const int c8 = (idx & 3) << 3;
                const int px = idx >> 2;
                const int hy = px / HX, hx = px % HX;
                const int iy = ty0 + hy - 1, ix = tx0 + hx - 1;
                uint4 v{};
                if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                    v = *reinterpret_cast<const uint4*>(x_slice + (size_t(iy) * W + ix) * Cin + kc0 + c8);
                }
                *reinterpret_cast<uint4*>(&sx[hy][hx][c8]) = v;
            }
            // Load tap 0 weights into sw[0]
            *reinterpret_cast<uint4*>(&sw[0][wr][wc8]) = load_w(kt * 9, kc0);
            __syncthreads();

            int wbuf = 0;
            #pragma unroll 1
            for (int tap_i = 0; tap_i < 9; ++tap_i) {
                const int ky = tap_i / 3, kx = tap_i % 3;
                uint4 next_w{};
                if (tap_i + 1 < 9) {
                    next_w = load_w(kt * 9 + tap_i + 1, kc0);
                }
                #pragma unroll
                for (int kk = 0; kk < CK; kk += 16) {
                    const Vec16 fa0 = *reinterpret_cast<const Vec16*>(&sx[py0 + ky][px0 + kx][kk]);
                    const Vec16 fa1 = *reinterpret_cast<const Vec16*>(&sx[py1 + ky][px1 + kx][kk]);
                    const Vec16 fb0 = *reinterpret_cast<const Vec16*>(&sw[wbuf][wcol + lane16][kk]);
                    const Vec16 fb1 = *reinterpret_cast<const Vec16*>(&sw[wbuf][wcol + 16 + lane16][kk]);
                    if constexpr (IsFp16) {
                        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb0, acc00);
                        acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb1, acc01);
                        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb0, acc10);
                        acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb1, acc11);
                    } else {
                        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb0, acc00);
                        acc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb1, acc01);
                        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb0, acc10);
                        acc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb1, acc11);
                    }
                }
                if (tap_i + 1 < 9) {
                    *reinterpret_cast<uint4*>(&sw[wbuf ^ 1][wr][wc8]) = next_w;
                }
                __syncthreads();
                wbuf ^= 1;
            }
        }
    }

    Elem* out_slice = out + (size_t(n) * Tout + ot) * H * W * Cout;
    const int half_lane = lane >> 4;
    const int col0_l = co0 + wcol + lane16, col1_l = col0_l + 16;
    const bool valid_c0 = (col0_l < Cout), valid_c1 = (col1_l < Cout);
    float bv0 = 0.f, bv1 = 0.f;
    if (bias) {
        if constexpr (IsFp16) {
            if (valid_c0) bv0 = static_cast<float>(bias[col0_l]);
            if (valid_c1) bv1 = static_cast<float>(bias[col1_l]);
        } else {
            if (valid_c0) bv0 = bf16_to_f32(bias[col0_l]);
            if (valid_c1) bv1 = bf16_to_f32(bias[col1_l]);
        }
    }
    auto write_tile = [&](int p_base, const Acc8& r0, const Acc8& r1) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int p = p_base + 2 * e + half_lane;
            const int oy = ty0 + (p >> 4), ox = tx0 + (p & 15);
            if (oy < H && ox < W) {
                Elem* dst = out_slice + (size_t(oy) * W + ox) * Cout;
                if (valid_c0) {
                    float v = r0[e] + bv0;
                    if constexpr (IsFp16) {
                        if (apply_lrelu && v < 0.f) v *= slope;
                        dst[col0_l] = static_cast<_Float16>(v);
                    } else {
                        dst[col0_l] = f32_to_bf16(v);
                    }
                }
                if (valid_c1) {
                    float v = r1[e] + bv1;
                    if constexpr (IsFp16) {
                        if (apply_lrelu && v < 0.f) v *= slope;
                        dst[col1_l] = static_cast<_Float16>(v);
                    } else {
                        dst[col1_l] = f32_to_bf16(v);
                    }
                }
            }
        }
    };
    write_tile(wrow, acc00, acc01);
    write_tile(wrow + 16, acc10, acc11);
#endif
}

// ============================================================================
// Direct 3x3 FP16 WMMA Conv2D for Cin=3 -> Cout=48 (NanoVSR feat_extract)
// Zero im2col! Pads 27 K-elements to 32 in LDS -> 2 WMMA K-steps per tile.
// ============================================================================
__global__ __launch_bounds__(128) void direct_conv3x3_fp16_3to48_kernel(
    const _Float16* __restrict__ x, const _Float16* __restrict__ w,
    const _Float16* __restrict__ bias, _Float16* __restrict__ out,
    int B, int H, int W, bool apply_lrelu, float slope) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int TY = 8, TX = 16, HY = 10, HX = 18;
    __shared__ __align__(16) _Float16 sx[HY][HX][4];
    __shared__ __align__(16) _Float16 sw[48][32];

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int tiles_y = (H + TY - 1) / TY;
    const int tx0 = blockIdx.x * TX;
    const int ty0 = (blockIdx.y % tiles_y) * TY;
    const int b   = blockIdx.y / tiles_y;
    const _Float16* x_batch = x + size_t(b) * H * W * 3;

    for (int idx = t; idx < HY * HX; idx += 128) {
        const int hy = idx / HX, hx = idx % HX;
        const int iy = ty0 + hy - 1, ix = tx0 + hx - 1;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
            const _Float16* sp = x_batch + (size_t(iy) * W + ix) * 3;
            sx[hy][hx][0] = sp[0];
            sx[hy][hx][1] = sp[1];
            sx[hy][hx][2] = sp[2];
        } else {
            sx[hy][hx][0] = static_cast<_Float16>(0.f);
            sx[hy][hx][1] = static_cast<_Float16>(0.f);
            sx[hy][hx][2] = static_cast<_Float16>(0.f);
        }
    }
    for (int idx = t; idx < 48 * 32; idx += 128) {
        const int co = idx >> 5, kk = idx & 31;
        sw[co][kk] = (kk < 27) ? w[co * 27 + kk] : static_cast<_Float16>(0.f);
    }
    __syncthreads();

    const int wrow = wave * 32;
    const int p0 = wrow + lane16, p1 = wrow + 16 + lane16;
    const int py0 = p0 >> 4, px0 = p0 & 15;
    const int py1 = p1 >> 4, px1 = p1 & 15;

    auto pack_patch = [&](int py, int px, Half16& a0, Half16& a1) {
        _Float16 buf[32];
        int k = 0;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky)
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                buf[k++] = sx[py + ky][px + kx][0];
                buf[k++] = sx[py + ky][px + kx][1];
                buf[k++] = sx[py + ky][px + kx][2];
            }
        #pragma unroll
        for (; k < 32; ++k) buf[k] = static_cast<_Float16>(0.f);
        a0 = *reinterpret_cast<const Half16*>(buf);
        a1 = *reinterpret_cast<const Half16*>(buf + 16);
    };

    Half16 fa0_0, fa0_1, fa1_0, fa1_1;
    pack_patch(py0, px0, fa0_0, fa0_1);
    pack_patch(py1, px1, fa1_0, fa1_1);

    Acc8 a00{}, a01{}, a02{}, a10{}, a11{}, a12{};
    const Half16 fb0_0 = *reinterpret_cast<const Half16*>(&sw[lane16][0]);
    const Half16 fb1_0 = *reinterpret_cast<const Half16*>(&sw[16 + lane16][0]);
    const Half16 fb2_0 = *reinterpret_cast<const Half16*>(&sw[32 + lane16][0]);
    a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0_0, fb0_0, a00);
    a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0_0, fb1_0, a01);
    a02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0_0, fb2_0, a02);
    a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1_0, fb0_0, a10);
    a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1_0, fb1_0, a11);
    a12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1_0, fb2_0, a12);

    const Half16 fb0_1 = *reinterpret_cast<const Half16*>(&sw[lane16][16]);
    const Half16 fb1_1 = *reinterpret_cast<const Half16*>(&sw[16 + lane16][16]);
    const Half16 fb2_1 = *reinterpret_cast<const Half16*>(&sw[32 + lane16][16]);
    a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0_1, fb0_1, a00);
    a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0_1, fb1_1, a01);
    a02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0_1, fb2_1, a02);
    a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1_1, fb0_1, a10);
    a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1_1, fb1_1, a11);
    a12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1_1, fb2_1, a12);

    _Float16* out_batch = out + size_t(b) * H * W * 48;
    const int half_lane = lane >> 4;
    const float bv0 = bias ? static_cast<float>(bias[lane16]) : 0.f;
    const float bv1 = bias ? static_cast<float>(bias[16 + lane16]) : 0.f;
    const float bv2 = bias ? static_cast<float>(bias[32 + lane16]) : 0.f;
    auto write_tile = [&](int p_base, const Acc8& r0, const Acc8& r1, const Acc8& r2) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int p = p_base + 2 * e + half_lane;
            const int oy = ty0 + (p >> 4), ox = tx0 + (p & 15);
            if (oy < H && ox < W) {
                _Float16* dst = out_batch + (size_t(oy) * W + ox) * 48;
                float v0 = r0[e] + bv0, v1 = r1[e] + bv1, v2 = r2[e] + bv2;
                if (apply_lrelu) {
                    if (v0 < 0.f) v0 *= slope;
                    if (v1 < 0.f) v1 *= slope;
                    if (v2 < 0.f) v2 *= slope;
                }
                dst[lane16]      = static_cast<_Float16>(v0);
                dst[16 + lane16] = static_cast<_Float16>(v1);
                dst[32 + lane16] = static_cast<_Float16>(v2);
            }
        }
    };
    write_tile(wrow, a00, a01, a02);
    write_tile(wrow + 16, a10, a11, a12);
#endif
}

// ============================================================================
// Fused NanoVSR 2x Final Stage: Direct 3x3 FP16 (Cin=128 -> Cout=3) + Bilinear Skip -> FP32 NCHW
// TY=16, TX=16 (256 px/block!), 8 waves (32 px/wave, CO_TILE=16 -> 0 wasted waves!).
// LDS: sx[18][18][40] (25.9 KB) + sw[2][16][40] (2.56 KB) = 28.5 KB (< 32 KB -> 2 WG/CU!)
// ============================================================================
__global__ __launch_bounds__(256) void direct_conv3x3_fp16_128to3_finalize_kernel(
    const _Float16* __restrict__ x, const _Float16* __restrict__ w,
    const _Float16* __restrict__ bias, const _Float16* __restrict__ in_nchw,
    float* __restrict__ out_nchw, int in_h, int in_w) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int TY = 16, TX = 16, HY = 18, HX = 18, CIN = 128, CK = 32, STRIDE = CK + 8;
    __shared__ __align__(16) _Float16 sx[HY][HX][STRIDE];
    __shared__ __align__(16) _Float16 sw[2][16][STRIDE];

    const int out_h = in_h * 2, out_w = in_w * 2;
    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int tx0 = blockIdx.x * TX, ty0 = blockIdx.y * TY;

    // 8 waves cover 256 pixels (32 px per wave: 2 rows of 16 pixels)
    const int wrow = wave * 32;
    const int p0 = wrow + lane16, p1 = wrow + 16 + lane16;
    const int py0 = p0 >> 4, px0 = p0 & 15;
    const int py1 = p1 >> 4, px1 = p1 & 15;

    Acc8 acc0{}, acc1{};
    const int wr = t >> 2, wc8 = (t & 3) << 3; // threads 0..63 cover 16 output rows x 4 uint4s

    for (int kc0 = 0; kc0 < CIN; kc0 += CK) {
        for (int idx = t; idx < HY * HX * (CK / 8); idx += 256) {
            const int c8 = (idx & 3) << 3;
            const int px = idx >> 2;
            const int hy = px / HX, hx = px % HX;
            const int iy = ty0 + hy - 1, ix = tx0 + hx - 1;
            uint4 v{};
            if (iy >= 0 && iy < out_h && ix >= 0 && ix < out_w) {
                v = *reinterpret_cast<const uint4*>(x + (size_t(iy) * out_w + ix) * CIN + kc0 + c8);
            }
            *reinterpret_cast<uint4*>(&sx[hy][hx][c8]) = v;
        }
        if (t < 64) {
            uint4 wv = (wr < 3) ? *reinterpret_cast<const uint4*>(w + size_t(wr) * (9 * CIN) + kc0 + wc8) : uint4{};
            *reinterpret_cast<uint4*>(&sw[0][wr][wc8]) = wv;
        }
        __syncthreads();

        int wbuf = 0;
        #pragma unroll 1
        for (int tap_i = 0; tap_i < 9; ++tap_i) {
            const int ky = tap_i / 3, kx = tap_i % 3;
            uint4 nw{};
            if (tap_i + 1 < 9 && t < 64 && wr < 3) {
                nw = *reinterpret_cast<const uint4*>(w + size_t(wr) * (9 * CIN) + size_t(tap_i + 1) * CIN + kc0 + wc8);
            }
            #pragma unroll
            for (int kk = 0; kk < CK; kk += 16) {
                const Half16 fa0 = *reinterpret_cast<const Half16*>(&sx[py0 + ky][px0 + kx][kk]);
                const Half16 fa1 = *reinterpret_cast<const Half16*>(&sx[py1 + ky][px1 + kx][kk]);
                const Half16 fb  = *reinterpret_cast<const Half16*>(&sw[wbuf][lane16][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb, acc1);
            }
            if (tap_i + 1 < 9 && t < 64) {
                *reinterpret_cast<uint4*>(&sw[wbuf ^ 1][wr][wc8]) = (wr < 3) ? nw : uint4{};
            }
            __syncthreads();
            wbuf ^= 1;
        }
    }

    if (lane16 < 3) {
        const int c = lane16;
        const int half_lane = lane >> 4;
        const float bv = bias ? static_cast<float>(bias[c]) : 0.f;
        const size_t plane_in = size_t(in_h) * in_w;
        const size_t plane_out = size_t(out_h) * out_w;
        const _Float16* ch_in = in_nchw + size_t(c) * plane_in;
        float* ch_out = out_nchw + size_t(c) * plane_out;

        auto write_out = [&](int p_base, const Acc8& r) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int p = p_base + 2 * e + half_lane;
                const int oh = ty0 + (p >> 4), ow = tx0 + (p & 15);
                if (oh < out_h && ow < out_w) {
                    const float sy = fmaxf(0.f, fminf(float(in_h - 1), (oh + 0.5f) * 0.5f - 0.5f));
                    const float sx_f = fmaxf(0.f, fminf(float(in_w - 1), (ow + 0.5f) * 0.5f - 0.5f));
                    const int y0 = int(sy), x0 = int(sx_f);
                    const int y1 = min(y0 + 1, in_h - 1), x1 = min(x0 + 1, in_w - 1);
                    const float wy = sy - y0, wx = sx_f - x0;
                    const float bil = (1.f - wy) * ((1.f - wx) * static_cast<float>(ch_in[size_t(y0) * in_w + x0]) +
                                                    wx * static_cast<float>(ch_in[size_t(y0) * in_w + x1])) +
                                      wy * ((1.f - wx) * static_cast<float>(ch_in[size_t(y1) * in_w + x0]) +
                                            wx * static_cast<float>(ch_in[size_t(y1) * in_w + x1]));
                    const float conv_v = static_cast<float>(static_cast<_Float16>(r[e] + bv));
                    ch_out[size_t(oh) * out_w + ow] = (conv_v + bil) * 2.f - 1.f;
                }
            }
        };
        write_out(wrow, acc0);
        write_out(wrow + 16, acc1);
    }
#endif
}

// ============================================================================
// Compact CO_TILE=16 Direct 3D BF16 Conv (for decoder.head.2 Cout=12 -> 256 px/block!)
// ============================================================================
template <int Kt, bool PackedW, bool PadT>
__global__ __launch_bounds__(256) void direct_conv3d_bf16_co16_kernel(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias, uint16_t* __restrict__ out,
    int N, int Tin, int H, int W, int Cin, int Cout) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int TY = 16, TX = 16, HY = 18, HX = 18, CK = 32, STRIDE = CK + 8;
    __shared__ __align__(16) uint16_t sx[HY][HX][STRIDE];
    __shared__ __align__(16) uint16_t sw[2][16][STRIDE];

    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int Tout = PadT ? Tin : (Tin - Kt + 1);
    const int tiles_y = (H + TY - 1) / TY;
    const int tx0 = blockIdx.x * TX;
    const int ty_idx = blockIdx.y % tiles_y;
    const int nt = blockIdx.y / tiles_y;
    const int ot = nt % Tout;
    const int n  = nt / Tout;
    const int ty0 = ty_idx * TY;

    const size_t w_stride = size_t(Kt) * 9 * Cin;
    const int num_kc = Cin >> 5;
    const auto* w_u4 = reinterpret_cast<const uint4*>(w);
    const int wr = t >> 2, w4 = t & 3, wc8 = w4 << 3;
    const int wrow = wave * 32;
    const int p0 = wrow + lane16, p1 = wrow + 16 + lane16;
    const int py0 = p0 >> 4, px0 = p0 & 15;
    const int py1 = p1 >> 4, px1 = p1 & 15;

    auto load_w = [&](int tap, int kc0) -> uint4 {
        if (wr >= Cout) return uint4{};
        if constexpr (PackedW) {
            return w_u4[((size_t(tap) * num_kc + (kc0 >> 5)) * Cout + wr) * 4 + w4];
        } else {
            return *reinterpret_cast<const uint4*>(w + size_t(wr) * w_stride + size_t(tap) * Cin + kc0 + wc8);
        }
    };

    Acc8 acc0{}, acc1{};
    #pragma unroll 1
    for (int kt = 0; kt < Kt; ++kt) {
        const int it = ot + kt - (PadT ? 1 : 0);
        if constexpr (PadT) {
            if (it < 0 || it >= Tin) continue;
        }
        const uint16_t* x_slice = x + (size_t(n) * Tin + it) * H * W * Cin;
        for (int kc0 = 0; kc0 < Cin; kc0 += CK) {
            for (int idx = t; idx < HY * HX * (CK / 8); idx += 256) {
                const int c8 = (idx & 3) << 3;
                const int px = idx >> 2;
                const int hy = px / HX, hx = px % HX;
                const int iy = ty0 + hy - 1, ix = tx0 + hx - 1;
                uint4 v{};
                if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                    v = *reinterpret_cast<const uint4*>(x_slice + (size_t(iy) * W + ix) * Cin + kc0 + c8);
                }
                *reinterpret_cast<uint4*>(&sx[hy][hx][c8]) = v;
            }
            if (t < 64) {
                *reinterpret_cast<uint4*>(&sw[0][wr][wc8]) = load_w(kt * 9, kc0);
            }
            __syncthreads();
            int wbuf = 0;
            #pragma unroll 1
            for (int tap_i = 0; tap_i < 9; ++tap_i) {
                const int ky = tap_i / 3, kx = tap_i % 3;
                uint4 nw{};
                if (tap_i + 1 < 9 && t < 64) {
                    nw = load_w(kt * 9 + tap_i + 1, kc0);
                }
                #pragma unroll
                for (int kk = 0; kk < CK; kk += 16) {
                    const Bf16x16 fa0 = *reinterpret_cast<const Bf16x16*>(&sx[py0 + ky][px0 + kx][kk]);
                    const Bf16x16 fa1 = *reinterpret_cast<const Bf16x16*>(&sx[py1 + ky][px1 + kx][kk]);
                    const Bf16x16 fb  = *reinterpret_cast<const Bf16x16*>(&sw[wbuf][lane16][kk]);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa0, fb, acc0);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(fa1, fb, acc1);
                }
                if (tap_i + 1 < 9 && t < 64) {
                    *reinterpret_cast<uint4*>(&sw[wbuf ^ 1][wr][wc8]) = nw;
                }
                __syncthreads();
                wbuf ^= 1;
            }
        }
    }
    if (lane16 < Cout) {
        uint16_t* out_slice = out + (size_t(n) * Tout + ot) * H * W * Cout;
        const int half_lane = lane >> 4;
        const float bv = bias ? bf16_to_f32(bias[lane16]) : 0.f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int p0_o = wrow + 2 * e + half_lane;
            const int oy0 = ty0 + (p0_o >> 4), ox0 = tx0 + (p0_o & 15);
            if (oy0 < H && ox0 < W) out_slice[(size_t(oy0) * W + ox0) * Cout + lane16] = f32_to_bf16(acc0[e] + bv);
            const int p1_o = wrow + 16 + 2 * e + half_lane;
            const int oy1 = ty0 + (p1_o >> 4), ox1 = tx0 + (p1_o & 15);
            if (oy1 < H && ox1 < W) out_slice[(size_t(oy1) * W + ox1) * Cout + lane16] = f32_to_bf16(acc1[e] + bv);
        }
    }
#endif
}

void pack_conv3x3_fp16_48to48_inplace(void* w_fp16) {
    constexpr size_t bytes = size_t(48) * 9 * 48 * sizeof(_Float16);
    void* scratch = h3::gpu_unpack_scratch(bytes);
    pack_conv3x3_fp16_48to48_kernel<<<(9 * 3 * 48 + 255) / 256, 256>>>(
        static_cast<const Half16*>(w_fp16), static_cast<Half16*>(scratch));
    check_launch("pack_conv3x3_fp16_48to48");
    h3::hip_check(hipMemcpyAsync(w_fp16, scratch, bytes, hipMemcpyDeviceToDevice, nullptr),
                  "pack_conv3x3_fp16_48to48 copy");
}

bool direct_conv3x3_fp16_nhwc(const void* x_fp16, const void* w_ohwi_fp16, const void* bias_fp16,
                              void* out_fp16, int B, int H, int W, int Cin, int Cout,
                              bool apply_lrelu, float slope, bool packed_w) {
    const auto* xp = static_cast<const _Float16*>(x_fp16);
    const auto* wp = static_cast<const _Float16*>(w_ohwi_fp16);
    const auto* bp = static_cast<const _Float16*>(bias_fp16);
    auto* op = static_cast<_Float16*>(out_fp16);
    const unsigned gx = static_cast<unsigned>((W + 15) / 16);
    const unsigned gy = static_cast<unsigned>(B * ((H + 7) / 8));
    if (Cin == 3 && Cout == 48) {
        dim3 grid(gx, gy, 1);
        direct_conv3x3_fp16_3to48_kernel<<<grid, 128>>>(xp, wp, bp, op, B, H, W, apply_lrelu, slope);
        check_launch("direct_conv3x3_fp16_3to48");
        return true;
    }
    if (Cin == 48 && Cout == 48) {
        dim3 grid(gx, gy, 1);
        if (packed_w) direct_conv3x3_fp16_48to48_kernel<true><<<grid, 128>>>(xp, wp, bp, op, B, H, W, apply_lrelu, slope);
        else          direct_conv3x3_fp16_48to48_kernel<false><<<grid, 128>>>(xp, wp, bp, op, B, H, W, apply_lrelu, slope);
        check_launch("direct_conv3x3_fp16_48to48");
        return true;
    }
    if (Cin == 16 || Cin == 32 || Cin == 48 || Cin == 64) {
        const unsigned gz = static_cast<unsigned>((Cout + 63) / 64);
        dim3 grid(gx, gy, gz);
        if (Cin == 16) {
            direct_conv3x3_fp16_gen_kernel<16><<<grid, 256>>>(xp, wp, bp, op, B, H, W, Cout, apply_lrelu, slope);
        } else if (Cin == 32) {
            direct_conv3x3_fp16_gen_kernel<32><<<grid, 256>>>(xp, wp, bp, op, B, H, W, Cout, apply_lrelu, slope);
        } else if (Cin == 48) {
            direct_conv3x3_fp16_gen_kernel<48><<<grid, 256>>>(xp, wp, bp, op, B, H, W, Cout, apply_lrelu, slope);
        } else {
            direct_conv3x3_fp16_gen_kernel<64><<<grid, 256>>>(xp, wp, bp, op, B, H, W, Cout, apply_lrelu, slope);
        }
        check_launch("direct_conv3x3_fp16_gen");
        return true;
    }
    if (Cin >= 32 && (Cin % 32 == 0)) {
        const unsigned gz = static_cast<unsigned>((Cout + 63) / 64);
        dim3 grid(gx, gy, gz);
        direct_conv3d_chunk32_kernel<true, 1, false, false><<<grid, 256>>>(
            x_fp16, w_ohwi_fp16, bias_fp16, out_fp16, B, 1, H, W, Cin, Cout, apply_lrelu, slope);
        check_launch("direct_conv3x3_fp16_chunk32");
        return true;
    }
    return false;
}

void direct_conv3x3_fp16_128to3_finalize_2x(const void* x_fp16, const void* w_ohwi_fp16, const void* bias_fp16,
                                            const void* in_nchw_fp16, float* out_nchw_fp32,
                                            int in_h, int in_w) {
    const int out_h = in_h * 2, out_w = in_w * 2;
    dim3 grid(static_cast<unsigned>((out_w + 15) / 16), static_cast<unsigned>((out_h + 15) / 16));
    direct_conv3x3_fp16_128to3_finalize_kernel<<<grid, 256>>>(
        static_cast<const _Float16*>(x_fp16), static_cast<const _Float16*>(w_ohwi_fp16),
        static_cast<const _Float16*>(bias_fp16), static_cast<const _Float16*>(in_nchw_fp16),
        out_nchw_fp32, in_h, in_w);
    check_launch("direct_conv3x3_fp16_128to3_finalize_2x");
}

void pack_conv3d_bf16_ck32_inplace(void* w_bf16, int Cout, int Kt, int Cin) {
    const int num_taps = Kt * 9;
    const int num_kc = Cin / 32;
    const size_t bytes = size_t(Cout) * num_taps * Cin * sizeof(uint16_t);
    void* scratch = h3::gpu_unpack_scratch(bytes);
    const int64_t total_u4 = int64_t(Cout) * num_taps * num_kc * 4;
    pack_conv3d_bf16_ck32_kernel<<<static_cast<int>((total_u4 + 255) / 256), 256>>>(
        static_cast<const uint4*>(w_bf16), static_cast<uint4*>(scratch), Cout, num_taps, num_kc);
    check_launch("pack_conv3d_bf16_ck32");
    h3::hip_check(hipMemcpyAsync(w_bf16, scratch, bytes, hipMemcpyDeviceToDevice, nullptr),
                  "pack_conv3d_bf16_ck32 copy");
}

bool direct_conv3d_bf16_ndhwc(const void* x_bf16, const void* w_othwi_bf16, const void* bias_bf16,
                              void* out_bf16, int N, int Tin, int H, int W, int Cin, int Cout, int Kt,
                              bool packed_w, int pad_t) {
    if ((Kt != 1 && Kt != 3) || Cin < 32 || (Cin % 32 != 0)) return false;
    if (pad_t != 0 && !(Kt == 3 && pad_t == 1)) return false;
    const int Tout = Tin + 2 * pad_t - Kt + 1;
    if (Tout <= 0) return false;
    const auto* xp = static_cast<const uint16_t*>(x_bf16);
    const auto* wp = static_cast<const uint16_t*>(w_othwi_bf16);
    const auto* bp = static_cast<const uint16_t*>(bias_bf16);
    auto* op = static_cast<uint16_t*>(out_bf16);
    if (Cout <= 16) {
        dim3 grid(static_cast<unsigned>((W + 15) / 16),
                  static_cast<unsigned>(N * Tout * ((H + 15) / 16)), 1);
        if (Kt == 1) {
            if (packed_w) direct_conv3d_bf16_co16_kernel<1, true, false><<<grid, 256>>>(xp, wp, bp, op, N, Tin, H, W, Cin, Cout);
            else          direct_conv3d_bf16_co16_kernel<1, false, false><<<grid, 256>>>(xp, wp, bp, op, N, Tin, H, W, Cin, Cout);
        } else if (pad_t == 1) {
            if (packed_w) direct_conv3d_bf16_co16_kernel<3, true, true><<<grid, 256>>>(xp, wp, bp, op, N, Tin, H, W, Cin, Cout);
            else          direct_conv3d_bf16_co16_kernel<3, false, true><<<grid, 256>>>(xp, wp, bp, op, N, Tin, H, W, Cin, Cout);
        } else {
            if (packed_w) direct_conv3d_bf16_co16_kernel<3, true, false><<<grid, 256>>>(xp, wp, bp, op, N, Tin, H, W, Cin, Cout);
            else          direct_conv3d_bf16_co16_kernel<3, false, false><<<grid, 256>>>(xp, wp, bp, op, N, Tin, H, W, Cin, Cout);
        }
        check_launch("direct_conv3d_bf16_co16");
        return true;
    }
    const unsigned gx = static_cast<unsigned>((W + 15) / 16);
    const unsigned gy = static_cast<unsigned>(N * Tout * ((H + 7) / 8));
    const unsigned gz = static_cast<unsigned>((Cout + 63) / 64);
    dim3 grid(gx, gy, gz);
    if (Kt == 1) {
        if (packed_w) direct_conv3d_chunk32_kernel<false, 1, true, false><<<grid, 256>>>(
            x_bf16, w_othwi_bf16, bias_bf16, out_bf16, N, Tin, H, W, Cin, Cout, false, 0.f);
        else          direct_conv3d_chunk32_kernel<false, 1, false, false><<<grid, 256>>>(
            x_bf16, w_othwi_bf16, bias_bf16, out_bf16, N, Tin, H, W, Cin, Cout, false, 0.f);
    } else if (pad_t == 1) {
        if (packed_w) direct_conv3d_chunk32_kernel<false, 3, true, true><<<grid, 256>>>(
            x_bf16, w_othwi_bf16, bias_bf16, out_bf16, N, Tin, H, W, Cin, Cout, false, 0.f);
        else          direct_conv3d_chunk32_kernel<false, 3, false, true><<<grid, 256>>>(
            x_bf16, w_othwi_bf16, bias_bf16, out_bf16, N, Tin, H, W, Cin, Cout, false, 0.f);
    } else {
        if (packed_w) direct_conv3d_chunk32_kernel<false, 3, true, false><<<grid, 256>>>(
            x_bf16, w_othwi_bf16, bias_bf16, out_bf16, N, Tin, H, W, Cin, Cout, false, 0.f);
        else          direct_conv3d_chunk32_kernel<false, 3, false, false><<<grid, 256>>>(
            x_bf16, w_othwi_bf16, bias_bf16, out_bf16, N, Tin, H, W, Cin, Cout, false, 0.f);
    }
    check_launch("direct_conv3d_bf16_chunk32");
    return true;
}

void flash_attn_bf16_h128(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                          void* out_bf16, int H, int Q, int K) {
    if (Q >= 128) {
        constexpr int WAVES = 8, KC = 32;
        dim3 grid(static_cast<unsigned>((Q + WAVES * 16 - 1) / (WAVES * 16)), static_cast<unsigned>(H));
        flash_attn_bf16_h128_kernel<WAVES, KC><<<grid, WAVES * 32>>>(
            static_cast<const uint16_t*>(q_bf16),
            static_cast<const uint16_t*>(k_bf16),
            static_cast<const uint16_t*>(v_bf16),
            static_cast<uint16_t*>(out_bf16),
            H, Q, K);
    } else {
        constexpr int WAVES = 4, KC = 32;
        dim3 grid(static_cast<unsigned>((Q + WAVES * 16 - 1) / (WAVES * 16)), static_cast<unsigned>(H));
        flash_attn_bf16_h128_kernel<WAVES, KC><<<grid, WAVES * 32>>>(
            static_cast<const uint16_t*>(q_bf16),
            static_cast<const uint16_t*>(k_bf16),
            static_cast<const uint16_t*>(v_bf16),
            static_cast<uint16_t*>(out_bf16),
            H, Q, K);
    }
    check_launch("flash_attn_bf16_h128");
}

} // namespace h3::hip::wmma
