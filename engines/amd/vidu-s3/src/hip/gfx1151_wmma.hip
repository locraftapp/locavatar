#include "hip/gfx1151_wmma.h"
#include "core/hip_runtime_ctx.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace h3::hip::wmma {
namespace {

using Bf16x16 = short __attribute__((ext_vector_type(16), aligned(16)));
using Half16  = _Float16 __attribute__((ext_vector_type(16), aligned(16)));
using Acc8    = float __attribute__((ext_vector_type(8)));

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
#if defined(__gfx1151__)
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
#if defined(__gfx1151__)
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
#if defined(__gfx1151__)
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
#if defined(__gfx1151__)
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
    const float scale = rsqrtf(float(D));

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

        // Online FP32 softmax
        Acc8 factor;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x[KEY_TILES];
            float largest = peak[i];
            #pragma unroll
            for (int t = 0; t < KEY_TILES; ++t) {
                x[t] = (first + t * 16 + col < K_len) ? (s[t][i] * scale) : -INFINITY;
                float m = x[t];
                #pragma unroll
                for (int o = 1; o < 16; o <<= 1) m = fmaxf(m, __shfl_xor(m, o, 16));
                largest = fmaxf(largest, m);
            }
            factor[i] = expf(peak[i] - largest);
            peak[i] = largest;
            float sum = 0.f;
            #pragma unroll
            for (int t = 0; t < KEY_TILES; ++t) {
                const float p = (first + t * 16 + col < K_len) ? expf(x[t] - largest) : 0.f;
                sp[wave][2 * i + odd][t * 16 + col] = f32_to_bf16(p);
                sum += p;
            }
            #pragma unroll
            for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor(sum, o, 16);
            mass[i] = mass[i] * factor[i] + sum;
        }
        __builtin_amdgcn_s_waitcnt(0);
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
#if defined(__gfx1151__)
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
__global__ __launch_bounds__(128) void direct_conv3x3_fp16_48to48_kernel(
    const _Float16* __restrict__ x, const _Float16* __restrict__ w,
    const _Float16* __restrict__ bias, _Float16* __restrict__ out,
    int B, int H, int W, bool apply_lrelu, float slope) {
#if defined(__gfx1151__)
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

    Acc8 a00{}, a01{}, a02{}, a10{}, a11{}, a12{};
    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int tap = (ky * 3 + kx) * CIN;
            #pragma unroll
            for (int kc = 0; kc < CIN; kc += 16) {
                const Half16 fa0 = *reinterpret_cast<const Half16*>(&sx[py0 + ky][px0 + kx][kc]);
                const Half16 fa1 = *reinterpret_cast<const Half16*>(&sx[py1 + ky][px1 + kx][kc]);
                const Half16 fb0 = *reinterpret_cast<const Half16*>(wc0 + tap + kc);
                const Half16 fb1 = *reinterpret_cast<const Half16*>(wc1 + tap + kc);
                const Half16 fb2 = *reinterpret_cast<const Half16*>(wc2 + tap + kc);
                a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb0, a00);
                a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb1, a01);
                a02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb2, a02);
                a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb0, a10);
                a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb1, a11);
                a12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb2, a12);
            }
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
#if defined(__gfx1151__)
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
    const _Float16* wc0 = w + size_t(col0_l) * (9 * CIN);
    const _Float16* wc1 = w + size_t(col1_l) * (9 * CIN);

    Acc8 acc00{}, acc01{}, acc10{}, acc11{};
    #pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        #pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int tap = (ky * 3 + kx) * CIN;
            #pragma unroll
            for (int kc = 0; kc < CIN; kc += 16) {
                const Half16 fa0 = *reinterpret_cast<const Half16*>(&sx[py0 + ky][px0 + kx][kc]);
                const Half16 fa1 = *reinterpret_cast<const Half16*>(&sx[py1 + ky][px1 + kx][kc]);
                const Half16 fb0 = valid_c0 ? *reinterpret_cast<const Half16*>(wc0 + tap + kc) : Half16{};
                const Half16 fb1 = valid_c1 ? *reinterpret_cast<const Half16*>(wc1 + tap + kc) : Half16{};
                acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb0, acc00);
                acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, fb1, acc01);
                acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb0, acc10);
                acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, fb1, acc11);
            }
        }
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
#if defined(__gfx1151__)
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

bool direct_conv3x3_fp16_nhwc(const void* x_fp16, const void* w_ohwi_fp16, const void* bias_fp16,
                              void* out_fp16, int B, int H, int W, int Cin, int Cout,
                              bool apply_lrelu, float slope) {
    if (Cin != 16 && Cin != 32 && Cin != 48 && Cin != 64) return false;
    const auto* xp = static_cast<const _Float16*>(x_fp16);
    const auto* wp = static_cast<const _Float16*>(w_ohwi_fp16);
    const auto* bp = static_cast<const _Float16*>(bias_fp16);
    auto* op = static_cast<_Float16*>(out_fp16);
    const unsigned gx = static_cast<unsigned>((W + 15) / 16);
    const unsigned gy = static_cast<unsigned>(B * ((H + 7) / 8));
    if (Cin == 48 && Cout == 48) {
        dim3 grid(gx, gy, 1);
        direct_conv3x3_fp16_48to48_kernel<<<grid, 128>>>(xp, wp, bp, op, B, H, W, apply_lrelu, slope);
        check_launch("direct_conv3x3_fp16_48to48");
        return true;
    }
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

void flash_attn_bf16_h128(const void* q_bf16, const void* k_bf16, const void* v_bf16,
                          void* out_bf16, int H, int Q, int K) {
    constexpr int WAVES = 4, KC = 32;
    dim3 grid(static_cast<unsigned>((Q + WAVES * 16 - 1) / (WAVES * 16)), static_cast<unsigned>(H));
    flash_attn_bf16_h128_kernel<WAVES, KC><<<grid, WAVES * 32>>>(
        static_cast<const uint16_t*>(q_bf16),
        static_cast<const uint16_t*>(k_bf16),
        static_cast<const uint16_t*>(v_bf16),
        static_cast<uint16_t*>(out_bf16),
        H, Q, K);
    check_launch("flash_attn_bf16_h128");
}

} // namespace h3::hip::wmma
