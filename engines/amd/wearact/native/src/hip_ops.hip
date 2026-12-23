#include "hip_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

namespace wearact {

namespace {

constexpr float kFp8E4M3Max = 448.0f;

// 256-entry FP8 E4M3fn -> BF16 LUT in constant memory (instant broadcast on RDNA3.5).
__constant__ uint16_t c_fp8_e4m3_to_bf16[256];

std::once_flag g_fp8_lut_once;

void ensure_fp8_lut() {
    std::call_once(g_fp8_lut_once, []() {
        uint16_t h_lut[256];
        for (int i = 0; i < 256; ++i) {
            h_lut[i] = f32_to_bf16(fp8_e4m3_to_f32(static_cast<fp8_e4m3_t>(i)));
        }
        hip_check(hipMemcpyToSymbol(HIP_SYMBOL(c_fp8_e4m3_to_bf16), h_lut, sizeof(h_lut)), "init fp8 lut");
    });
}

__device__ __forceinline__ uint4 unpack_fp8x8_to_bf16x8(uint2 packed) {
    const uint32_t w0 = packed.x;
    const uint32_t w1 = packed.y;
    uint4 out;
    out.x = static_cast<uint32_t>(c_fp8_e4m3_to_bf16[w0 & 0xFFu]) |
            (static_cast<uint32_t>(c_fp8_e4m3_to_bf16[(w0 >> 8) & 0xFFu]) << 16);
    out.y = static_cast<uint32_t>(c_fp8_e4m3_to_bf16[(w0 >> 16) & 0xFFu]) |
            (static_cast<uint32_t>(c_fp8_e4m3_to_bf16[(w0 >> 24) & 0xFFu]) << 16);
    out.z = static_cast<uint32_t>(c_fp8_e4m3_to_bf16[w1 & 0xFFu]) |
            (static_cast<uint32_t>(c_fp8_e4m3_to_bf16[(w1 >> 8) & 0xFFu]) << 16);
    out.w = static_cast<uint32_t>(c_fp8_e4m3_to_bf16[(w1 >> 16) & 0xFFu]) |
            (static_cast<uint32_t>(c_fp8_e4m3_to_bf16[(w1 >> 24) & 0xFFu]) << 16);
    return out;
}

// ============================================================================
// gfx1151 Native FP8 E4M3 -> BF16 WMMA GEMM (L2-swizzled 128x128x64, 25+ TFLOPS)
// Y[M, N] (BF16) = (X[M, K] * *x_scale) @ (W[N, K] * *w_scale)^T + bias[N]
// ============================================================================
template <int GROUP>
__global__ __launch_bounds__(256) void wmma_fp8_swiz_pf64_kernel(
    const fp8_e4m3_t* __restrict__ a,
    const float* __restrict__ a_scale,
    const fp8_e4m3_t* __restrict__ b,
    const float* __restrict__ b_scale,
    const bf16_t* __restrict__ bias,
    bf16_t* __restrict__ c,
    int M, int N, int K) {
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

    uint2 ra[4], rb[4];
    auto load = [&](int k0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = t + i * TH;
            const int r = idx >> 3, c8 = (idx & 7) << 3;
            ra[i] = (row0 + r < M && k0 + c8 < K)
                ? *reinterpret_cast<const uint2*>(a + size_t(row0 + r) * K + k0 + c8)
                : uint2{0u, 0u};
            rb[i] = (col0 + r < N && k0 + c8 < K)
                ? *reinterpret_cast<const uint2*>(b + size_t(col0 + r) * K + k0 + c8)
                : uint2{0u, 0u};
        }
    };
    auto store = [&]() {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = t + i * TH;
            const int r = idx >> 3, c8 = (idx & 7) << 3;
            *reinterpret_cast<uint4*>(&as[r][c8]) = unpack_fp8x8_to_bf16x8(ra[i]);
            *reinterpret_cast<uint4*>(&bs[r][c8]) = unpack_fp8x8_to_bf16x8(rb[i]);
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
        if (more) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }

    const float scale = (*a_scale) * (*b_scale);
    const int half_lane = lane >> 4;
    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? bf16_to_f32(bias[col]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    c[size_t(row) * N + col] = f32_to_bf16(acc[i][j][e] * scale + bv);
                }
            }
        }
    }
#else
    (void)a; (void)a_scale; (void)b; (void)b_scale; (void)bias; (void)c; (void)M; (void)N; (void)K;
#endif
}

// Fallback FP8 GEMM for small M or K % 64 != 0 (requires K % 8 == 0).
__global__ __launch_bounds__(128) void wmma_fp8_bk32_kernel(
    const fp8_e4m3_t* __restrict__ a,
    const float* __restrict__ a_scale,
    const fp8_e4m3_t* __restrict__ b,
    const float* __restrict__ b_scale,
    const bf16_t* __restrict__ bias,
    bf16_t* __restrict__ c,
    int M, int N, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 64, WM = 32, WN = 32, BK = 32, PAD = 8;
    constexpr int TH = 128, fm = 2, fn = 2;

    __shared__ __align__(16) uint16_t as[BM][BK + PAD];
    __shared__ __align__(16) uint16_t bs[BN][BK + PAD];

    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int wrow = (wave >> 1) * WM;
    const int wcol = (wave & 1) * WN;

    Acc8 acc[fm][fn];
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j)
            acc[i][j] = Acc8{};

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = t + i * TH;
            const int r = idx >> 2, c8 = (idx & 3) << 3;
            uint2 va = (row0 + r < M && k0 + c8 < K)
                ? *reinterpret_cast<const uint2*>(a + size_t(row0 + r) * K + k0 + c8)
                : uint2{0u, 0u};
            uint2 vb = (col0 + r < N && k0 + c8 < K)
                ? *reinterpret_cast<const uint2*>(b + size_t(col0 + r) * K + k0 + c8)
                : uint2{0u, 0u};
            *reinterpret_cast<uint4*>(&as[r][c8]) = unpack_fp8x8_to_bf16x8(va);
            *reinterpret_cast<uint4*>(&bs[r][c8]) = unpack_fp8x8_to_bf16x8(vb);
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

    const float scale = (*a_scale) * (*b_scale);
    const int half_lane = lane >> 4;
    #pragma unroll
    for (int j = 0; j < fn; ++j) {
        const int col = col0 + wcol + 16 * j + lane16;
        if (col >= N) continue;
        const float bv = bias ? bf16_to_f32(bias[col]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    c[size_t(row) * N + col] = f32_to_bf16(acc[i][j][e] * scale + bv);
                }
            }
        }
    }
#else
    (void)a; (void)a_scale; (void)b; (void)b_scale; (void)bias; (void)c; (void)M; (void)N; (void)K;
#endif
}

// ============================================================================
// gfx1151 Native BF16 WMMA GEMM -> BF16 or FP32 output (+ optional BF16 bias)
// 1. L2-swizzled 128x128x64 (K % 64 == 0, M > 64, N > 64)
// 2. General 64x64x32 (K % 8 == 0)
// 3. Arbitrary-K 64x64x32 (handles any K >= 1, e.g. K=12, 108, 324)
// ============================================================================
template <bool OutBF16, int GROUP>
__global__ __launch_bounds__(256) void wmma_bf16_swiz_pf64_kernel(
    const bf16_t* __restrict__ a,
    const bf16_t* __restrict__ b,
    const bf16_t* __restrict__ bias,
    void* __restrict__ c,
    int M, int N, int K) {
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
        const float bv = bias ? bf16_to_f32(bias[col]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    const float val = acc[i][j][e] + bv;
                    if constexpr (OutBF16) {
                        static_cast<bf16_t*>(c)[size_t(row) * N + col] = f32_to_bf16(val);
                    } else {
                        static_cast<float*>(c)[size_t(row) * N + col] = val;
                    }
                }
            }
        }
    }
#else
    (void)a; (void)b; (void)bias; (void)c; (void)M; (void)N; (void)K;
#endif
}

template <bool OutBF16, bool Align8>
__global__ __launch_bounds__(128) void wmma_bf16_bk32_kernel(
    const bf16_t* __restrict__ a,
    const bf16_t* __restrict__ b,
    const bf16_t* __restrict__ bias,
    void* __restrict__ c,
    int M, int N, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BM = 64, BN = 64, WM = 32, WN = 32, BK = 32, PAD = 8;
    constexpr int TH = 128, fm = 2, fn = 2;

    __shared__ __align__(16) uint16_t as[BM][BK + PAD];
    __shared__ __align__(16) uint16_t bs[BN][BK + PAD];

    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int t = threadIdx.x, wave = t >> 5, lane = t & 31, lane16 = lane & 15;
    const int wrow = (wave >> 1) * WM;
    const int wcol = (wave & 1) * WN;

    Acc8 acc[fm][fn];
    #pragma unroll
    for (int i = 0; i < fm; ++i)
        #pragma unroll
        for (int j = 0; j < fn; ++j)
            acc[i][j] = Acc8{};

    for (int k0 = 0; k0 < K; k0 += BK) {
        if constexpr (Align8) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = t + i * TH;
                const int r = idx >> 2, c8 = (idx & 3) << 3;
                *reinterpret_cast<uint4*>(&as[r][c8]) = (row0 + r < M && k0 + c8 < K)
                    ? *reinterpret_cast<const uint4*>(a + size_t(row0 + r) * K + k0 + c8)
                    : uint4{};
                *reinterpret_cast<uint4*>(&bs[r][c8]) = (col0 + r < N && k0 + c8 < K)
                    ? *reinterpret_cast<const uint4*>(b + size_t(col0 + r) * K + k0 + c8)
                    : uint4{};
            }
        } else {
            for (int idx = t; idx < BM * BK; idx += TH) {
                const int r = idx >> 5, cc = idx & 31;
                as[r][cc] = (row0 + r < M && k0 + cc < K) ? a[size_t(row0 + r) * K + k0 + cc] : 0u;
                bs[r][cc] = (col0 + r < N && k0 + cc < K) ? b[size_t(col0 + r) * K + k0 + cc] : 0u;
            }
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
        const float bv = bias ? bf16_to_f32(bias[col]) : 0.0f;
        #pragma unroll
        for (int i = 0; i < fm; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = row0 + wrow + 16 * i + 2 * e + half_lane;
                if (row < M) {
                    const float val = acc[i][j][e] + bv;
                    if constexpr (OutBF16) {
                        static_cast<bf16_t*>(c)[size_t(row) * N + col] = f32_to_bf16(val);
                    } else {
                        static_cast<float*>(c)[size_t(row) * N + col] = val;
                    }
                }
            }
        }
    }
#else
    (void)a; (void)b; (void)bias; (void)c; (void)M; (void)N; (void)K;
#endif
}

// ============================================================================
// gfx1151 8-Wave BF16 WMMA FlashAttention (0 VGPR spills, zero-transpose [S, H, 128])
// ============================================================================
template <int WAVES, int KC, int D>
__global__ __launch_bounds__(WAVES * 32) void flash_attn_bf16_shd_wmma_kernel(
    const bf16_t* __restrict__ q_ptr,
    const bf16_t* __restrict__ k_ptr,
    const bf16_t* __restrict__ v_ptr,
    bf16_t* __restrict__ out_ptr,
    int H, int Q_len, int K_len) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int TILES = D / 16;
    constexpr int KEY_TILES = KC / 16;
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
    const size_t row_stride = static_cast<size_t>(H) * D;
    const size_t head_off = static_cast<size_t>(head) * D;
    const float scale_log2 = rsqrtf(float(D)) * 1.4426950408889634f;

    Bf16x16 q[TILES];
    #pragma unroll
    for (int d = 0; d < TILES; ++d) {
        q[d] = (q0 + col < Q_len)
            ? *reinterpret_cast<const Bf16x16*>(q_ptr + static_cast<size_t>(q0 + col) * row_stride + head_off + d * 16)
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
        for (int i = threadIdx.x; i < KC * (D / 8); i += TH) {
            const int r = i / (D / 8), c8 = (i % (D / 8)) * 8;
            *reinterpret_cast<uint4*>(&sk[r][c8]) = (first + r < K_len)
                ? *reinterpret_cast<const uint4*>(k_ptr + static_cast<size_t>(first + r) * row_stride + head_off + c8)
                : uint4{};
        }
        for (int i = threadIdx.x; i < KC * (D / 4); i += TH) {
            const int r = i / (D / 4), c4 = (i % (D / 4)) * 4;
            uint2 v4 = (first + r < K_len)
                ? *reinterpret_cast<const uint2*>(v_ptr + static_cast<size_t>(first + r) * row_stride + head_off + c4)
                : uint2{};
            const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v4);
            #pragma unroll
            for (int u = 0; u < 4; ++u) sv[c4 + u][r] = vp[u];
        }
        __syncthreads();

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
            float sum = 0.0f;
            #pragma unroll
            for (int t = 0; t < KEY_TILES; ++t) {
                const float p = (first + t * 16 + col < K_len) ? exp2f(x[t] - largest) : 0.0f;
                sp[wave][2 * i + odd][t * 16 + col] = f32_to_bf16(p);
                sum += p;
            }
            #pragma unroll
            for (int o = 1; o < 16; o <<= 1) sum += __shfl_xor(sum, o, 16);
            mass[i] = mass[i] * factor[i] + sum;
        }
        __syncthreads();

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

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = q0 + 2 * i + odd;
        if (row >= Q_len) continue;
        const float inv = (mass[i] > 0.0f) ? (1.0f / mass[i]) : 0.0f;
        bf16_t* dst = out_ptr + static_cast<size_t>(row) * row_stride + head_off;
        #pragma unroll
        for (int d = 0; d < TILES; ++d) {
            dst[d * 16 + col] = f32_to_bf16(acc[d][i] * inv);
        }
    }
#else
    (void)q_ptr; (void)k_ptr; (void)v_ptr; (void)out_ptr; (void)H; (void)Q_len; (void)K_len;
#endif
}

// ============================================================================
// Device Helpers & Custom Fused Kernels
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor(v, offset, 32);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor(v, offset, 32));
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
    const uint32_t bits = __float_as_uint(val);
    atomicMax(addr, bits);
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    const float k = 0.7978845608028654f;
    const float c = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k * (x + c * x * x * x)));
}

__global__ void patchify_1x2x2_kernel(
    const bf16_t* __restrict__ latent,
    bf16_t* __restrict__ patches,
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
    const bf16_t* __restrict__ head_out,
    const bf16_t* __restrict__ xt,
    bf16_t* __restrict__ x0_out,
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
    const float flow = bf16_to_f32(head_out[static_cast<int64_t>(tok) * (C * 4) + idx]);
    const float xv = bf16_to_f32(xt[lat_off]);
    x0_out[lat_off] = f32_to_bf16(xv - sigma_t * flow);
}

__global__ void add_noise_kernel(
    const bf16_t* __restrict__ clean,
    const bf16_t* __restrict__ noise,
    bf16_t* __restrict__ out,
    float one_minus_sigma,
    float sigma,
    int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        const float c = bf16_to_f32(clean[i]);
        const float n = bf16_to_f32(noise[i]);
        out[i] = f32_to_bf16(one_minus_sigma * c + sigma * n);
    }
}

__global__ void add_bias_bf16_kernel(bf16_t* __restrict__ x, const bf16_t* __restrict__ bias, int M, int N) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * N;
    if (i < total) {
        const int col = static_cast<int>(i % N);
        x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(bias[col]));
    }
}

__global__ void silu_inplace_bf16_kernel(bf16_t* __restrict__ x, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        const float v = bf16_to_f32(x[i]);
        x[i] = f32_to_bf16(v / (1.0f + expf(-v)));
    }
}

__global__ void gelu_tanh_inplace_bf16_kernel(bf16_t* __restrict__ x, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        x[i] = f32_to_bf16(gelu_tanh_f32(bf16_to_f32(x[i])));
    }
}

__global__ void zero_u32_kernel(uint32_t* __restrict__ ptr) {
    *ptr = 0u;
}

__global__ void absmax_bf16_vec8_kernel(const bf16_t* __restrict__ x, uint32_t* __restrict__ amax_u32, int64_t numel) {
    __shared__ float smem[32];
    float local_max = 0.0f;
    const int64_t vec_n = numel >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vec_n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint4 v = x8[i];
        const bf16_t* b = reinterpret_cast<const bf16_t*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(b[k])));
        }
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void quant_bf16_to_fp8_pad_vec8_kernel(
    const bf16_t* __restrict__ x,
    const uint32_t* __restrict__ amax_u32,
    fp8_e4m3_t* __restrict__ q_out,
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
            const bf16_t* b = reinterpret_cast<const bf16_t*>(&v);
            fp8_e4m3_t packed[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float val = bf16_to_f32(b[k]) * inv_scale;
                val = fminf(fmaxf(val, -kFp8E4M3Max), kFp8E4M3Max);
                packed[k] = f32_to_fp8_e4m3(val);
            }
            q8[i] = *reinterpret_cast<const uint2*>(packed);
        } else {
            q8[i] = make_uint2(0u, 0u);
        }
    }
}

__global__ void fused_ln_mod_absmax_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ e_frame,
    const bf16_t* __restrict__ block_mod,
    bf16_t* __restrict__ tmp_bf16,
    uint32_t* __restrict__ amax_u32,
    int C, int frame_seqlen, int slot_shift, int slot_scale) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int f = row / frame_seqlen;
    const bf16_t* x_row = x + static_cast<int64_t>(row) * C;
    bf16_t* o_row = tmp_bf16 + static_cast<int64_t>(row) * C;

    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = bf16_to_f32(x_row[c]);
        sum += v;
        sum2 += v * v;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    const bf16_t* ef_sh = e_frame + (static_cast<int64_t>(f) * 6 + slot_shift) * C;
    const bf16_t* ef_sc = e_frame + (static_cast<int64_t>(f) * 6 + slot_scale) * C;
    const bf16_t* bm_sh = block_mod + static_cast<int64_t>(slot_shift) * C;
    const bf16_t* bm_sc = block_mod + static_cast<int64_t>(slot_scale) * C;

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = bf16_to_f32(f32_to_bf16((bf16_to_f32(x_row[c]) - mean) * inv_std));
        const float sh = bf16_to_f32(ef_sh[c]) + bf16_to_f32(bm_sh[c]);
        const float sc = bf16_to_f32(ef_sc[c]) + bf16_to_f32(bm_sc[c]);
        const float y = xn * (1.0f + sc) + sh;
        o_row[c] = f32_to_bf16(y);
        local_max = fmaxf(local_max, fabsf(y));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_res_gate_bf16_kernel(
    bf16_t* __restrict__ x,
    const bf16_t* __restrict__ y,
    const bf16_t* __restrict__ e_frame,
    const bf16_t* __restrict__ block_mod,
    int C, int frame_seqlen, int slot_gate) {
    const int row = blockIdx.x;
    const int f = row / frame_seqlen;
    bf16_t* x_row = x + static_cast<int64_t>(row) * C;
    const bf16_t* y_row = y + static_cast<int64_t>(row) * C;
    const bf16_t* ef_g = e_frame + (static_cast<int64_t>(f) * 6 + slot_gate) * C;
    const bf16_t* bm_g = block_mod + static_cast<int64_t>(slot_gate) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float g = bf16_to_f32(ef_g[c]) + bf16_to_f32(bm_g[c]);
        x_row[c] = f32_to_bf16(bf16_to_f32(x_row[c]) + bf16_to_f32(y_row[c]) * g);
    }
}

__global__ void fused_res_gate_ln3_absmax_kernel(
    bf16_t* __restrict__ x,
    const bf16_t* __restrict__ y,
    const bf16_t* __restrict__ e_frame,
    const bf16_t* __restrict__ block_mod,
    const bf16_t* __restrict__ norm3_w,
    const bf16_t* __restrict__ norm3_b,
    bf16_t* __restrict__ tmp_bf16,
    uint32_t* __restrict__ amax_u32,
    int C, int frame_seqlen, int slot_gate) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int f = row / frame_seqlen;
    bf16_t* x_row = x + static_cast<int64_t>(row) * C;
    const bf16_t* y_row = y + static_cast<int64_t>(row) * C;
    bf16_t* o_row = tmp_bf16 + static_cast<int64_t>(row) * C;
    const bf16_t* ef_g = e_frame + (static_cast<int64_t>(f) * 6 + slot_gate) * C;
    const bf16_t* bm_g = block_mod + static_cast<int64_t>(slot_gate) * C;

    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float g = bf16_to_f32(ef_g[c]) + bf16_to_f32(bm_g[c]);
        const float xv = bf16_to_f32(f32_to_bf16(bf16_to_f32(x_row[c]) + bf16_to_f32(y_row[c]) * g));
        x_row[c] = f32_to_bf16(xv);
        sum += xv;
        sum2 += xv * xv;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = (bf16_to_f32(x_row[c]) - mean) * inv_std;
        const float out_v = xn * bf16_to_f32(norm3_w[c]) + bf16_to_f32(norm3_b[c]);
        o_row[c] = f32_to_bf16(out_v);
        local_max = fmaxf(local_max, fabsf(out_v));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_res_ln_mod_absmax_kernel(
    bf16_t* __restrict__ x,
    const bf16_t* __restrict__ y,
    const bf16_t* __restrict__ e_frame,
    const bf16_t* __restrict__ block_mod,
    bf16_t* __restrict__ tmp_bf16,
    uint32_t* __restrict__ amax_u32,
    int C, int frame_seqlen, int slot_shift, int slot_scale) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int f = row / frame_seqlen;
    bf16_t* x_row = x + static_cast<int64_t>(row) * C;
    const bf16_t* y_row = y + static_cast<int64_t>(row) * C;
    bf16_t* o_row = tmp_bf16 + static_cast<int64_t>(row) * C;

    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xv = bf16_to_f32(f32_to_bf16(bf16_to_f32(x_row[c]) + bf16_to_f32(y_row[c])));
        x_row[c] = f32_to_bf16(xv);
        sum += xv;
        sum2 += xv * xv;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    const bf16_t* ef_sh = e_frame + (static_cast<int64_t>(f) * 6 + slot_shift) * C;
    const bf16_t* ef_sc = e_frame + (static_cast<int64_t>(f) * 6 + slot_scale) * C;
    const bf16_t* bm_sh = block_mod + static_cast<int64_t>(slot_shift) * C;
    const bf16_t* bm_sc = block_mod + static_cast<int64_t>(slot_scale) * C;

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = bf16_to_f32(f32_to_bf16((bf16_to_f32(x_row[c]) - mean) * inv_std));
        const float sh = bf16_to_f32(ef_sh[c]) + bf16_to_f32(bm_sh[c]);
        const float sc = bf16_to_f32(ef_sc[c]) + bf16_to_f32(bm_sc[c]);
        const float out_v = xn * (1.0f + sc) + sh;
        o_row[c] = f32_to_bf16(out_v);
        local_max = fmaxf(local_max, fabsf(out_v));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_gelu_absmax_vec8_kernel(bf16_t* __restrict__ x, uint32_t* __restrict__ amax_u32, int64_t numel) {
    __shared__ float smem[32];
    float local_max = 0.0f;
    const int64_t vec_n = numel >> 3;
    uint4* x8 = reinterpret_cast<uint4*>(x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < vec_n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint4 v = x8[i];
        bf16_t* b = reinterpret_cast<bf16_t*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float g = gelu_tanh_f32(bf16_to_f32(b[k]));
            b[k] = f32_to_bf16(g);
            local_max = fmaxf(local_max, fabsf(g));
        }
        x8[i] = v;
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_split_qkv_rmsnorm_rope_kernel(
    const bf16_t* __restrict__ qkv,
    const bf16_t* __restrict__ norm_q_w,
    const bf16_t* __restrict__ norm_k_w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* __restrict__ q_out,
    bf16_t* __restrict__ k_attn_tail,
    bf16_t* __restrict__ v_attn_tail,
    bf16_t* __restrict__ kv_raw_k,
    bf16_t* __restrict__ kv_raw_v,
    int C) {
    __shared__ float smem[32];
    const int s = blockIdx.x;
    const bf16_t* q_in = qkv + static_cast<int64_t>(s) * (3 * C);
    const bf16_t* k_in = q_in + C;
    const bf16_t* v_in = k_in + C;

    float q_ss = 0.0f;
    float k_ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float qv = bf16_to_f32(q_in[c]);
        const float kv = bf16_to_f32(k_in[c]);
        q_ss += qv * qv;
        k_ss += kv * kv;
    }
    const float q_rms = rsqrtf(block_reduce_sum(q_ss, smem) / float(C) + 1e-6f);
    const float k_rms = rsqrtf(block_reduce_sum(k_ss, smem) / float(C) + 1e-6f);

    const float* cos_row = cos_tbl + static_cast<int64_t>(s) * 64;
    const float* sin_row = sin_tbl + static_cast<int64_t>(s) * 64;
    bf16_t* qo = q_out + static_cast<int64_t>(s) * C;
    bf16_t* ko = k_attn_tail + static_cast<int64_t>(s) * C;
    bf16_t* vo = v_attn_tail + static_cast<int64_t>(s) * C;
    bf16_t* kr = kv_raw_k ? (kv_raw_k + static_cast<int64_t>(s) * C) : nullptr;
    bf16_t* vr = kv_raw_v ? (kv_raw_v + static_cast<int64_t>(s) * C) : nullptr;

    const int half_c = C >> 1;
    for (int p = threadIdx.x; p < half_c; p += blockDim.x) {
        const int c0 = p << 1;
        const int c1 = c0 + 1;
        const int pair_in_head = p & 63;
        const float cs = cos_row[pair_in_head];
        const float sn = sin_row[pair_in_head];

        const float q0 = bf16_to_f32(q_in[c0]) * q_rms * bf16_to_f32(norm_q_w[c0]);
        const float q1 = bf16_to_f32(q_in[c1]) * q_rms * bf16_to_f32(norm_q_w[c1]);
        qo[c0] = f32_to_bf16(q0 * cs - q1 * sn);
        qo[c1] = f32_to_bf16(q0 * sn + q1 * cs);

        const float k0 = bf16_to_f32(k_in[c0]) * k_rms * bf16_to_f32(norm_k_w[c0]);
        const float k1 = bf16_to_f32(k_in[c1]) * k_rms * bf16_to_f32(norm_k_w[c1]);
        if (kr) {
            kr[c0] = f32_to_bf16(k0);
            kr[c1] = f32_to_bf16(k1);
        }
        ko[c0] = f32_to_bf16(k0 * cs - k1 * sn);
        ko[c1] = f32_to_bf16(k0 * sn + k1 * cs);

        const bf16_t v0 = v_in[c0];
        const bf16_t v1 = v_in[c1];
        vo[c0] = v0;
        vo[c1] = v1;
        if (vr) {
            vr[c0] = v0;
            vr[c1] = v1;
        }
    }
}

__global__ void apply_rope_bf16_kernel(
    const bf16_t* __restrict__ x,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    bf16_t* __restrict__ out,
    int H) {
    const int s = blockIdx.x;
    const int h = blockIdx.y;
    const int p = threadIdx.x;
    const int64_t base = (static_cast<int64_t>(s) * H + h) * 128 + (p << 1);
    const float x0 = bf16_to_f32(x[base]);
    const float x1 = bf16_to_f32(x[base + 1]);
    const float cs = cos_tbl[static_cast<int64_t>(s) * 64 + p];
    const float sn = sin_tbl[static_cast<int64_t>(s) * 64 + p];
    out[base] = f32_to_bf16(x0 * cs - x1 * sn);
    out[base + 1] = f32_to_bf16(x0 * sn + x1 * cs);
}

__global__ void rmsnorm_bf16_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ w,
    bf16_t* __restrict__ out,
    int C) {
    __shared__ float smem[32];
    const int s = blockIdx.x;
    const bf16_t* xr = x + static_cast<int64_t>(s) * C;
    bf16_t* orow = out + static_cast<int64_t>(s) * C;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = bf16_to_f32(xr[c]);
        ss += v * v;
    }
    const float rms = rsqrtf(block_reduce_sum(ss, smem) / float(C) + 1e-6f);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        orow[c] = f32_to_bf16(bf16_to_f32(xr[c]) * rms * bf16_to_f32(w[c]));
    }
}

__global__ void head_ln_mod_bf16_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ e_head,
    const bf16_t* __restrict__ head_mod,
    bf16_t* __restrict__ out,
    int C, int frame_seqlen) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int f = row / frame_seqlen;
    const bf16_t* xr = x + static_cast<int64_t>(row) * C;
    bf16_t* orow = out + static_cast<int64_t>(row) * C;

    float sum = 0.0f;
    float sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = bf16_to_f32(xr[c]);
        sum += v;
        sum2 += v * v;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    const bf16_t* ef = e_head + static_cast<int64_t>(f) * C;
    const bf16_t* hm0 = head_mod;
    const bf16_t* hm1 = head_mod + C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = bf16_to_f32(f32_to_bf16((bf16_to_f32(xr[c]) - mean) * inv_std));
        const float eh = bf16_to_f32(ef[c]);
        const float e0 = bf16_to_f32(hm0[c]) + eh;
        const float e1 = bf16_to_f32(hm1[c]) + eh;
        orow[c] = f32_to_bf16(xn * (1.0f + e1) + e0);
    }
}

}  // namespace

// ============================================================================
// BlasContext Implementation
// ============================================================================

BlasContext::BlasContext() {
    ensure_fp8_lut();
}

BlasContext::~BlasContext() = default;

void BlasContext::fp8_gemm(
    const fp8_e4m3_t* x_fp8,
    const float* x_scale,
    const fp8_e4m3_t* w_fp8,
    const float* w_scale,
    const bf16_t* bias,
    bf16_t* y_bf16,
    int M_pad,
    int N,
    int K,
    hipStream_t stream) {
    if (M_pad > 64 && N > 64 && (K % 64 == 0)) {
        const int blocks = ((M_pad + 127) / 128) * ((N + 127) / 128);
        wmma_fp8_swiz_pf64_kernel<8><<<blocks, 256, 0, stream>>>(
            x_fp8, x_scale, w_fp8, w_scale, bias, y_bf16, M_pad, N, K);
    } else {
        const dim3 grid((N + 63) / 64, (M_pad + 63) / 64);
        wmma_fp8_bk32_kernel<<<grid, 128, 0, stream>>>(
            x_fp8, x_scale, w_fp8, w_scale, bias, y_bf16, M_pad, N, K);
    }
    hip_check(hipGetLastError(), "fp8_gemm");
}

void BlasContext::bf16_gemm(
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    int M,
    int N,
    int K,
    hipStream_t stream) {
    if (M > 64 && N > 64 && (K % 64 == 0)) {
        const int blocks = ((M + 127) / 128) * ((N + 127) / 128);
        wmma_bf16_swiz_pf64_kernel<true, 8><<<blocks, 256, 0, stream>>>(
            x, w, bias, y, M, N, K);
    } else if ((K % 8) == 0) {
        const dim3 grid((N + 63) / 64, (M + 63) / 64);
        wmma_bf16_bk32_kernel<true, true><<<grid, 128, 0, stream>>>(
            x, w, bias, y, M, N, K);
    } else {
        const dim3 grid((N + 63) / 64, (M + 63) / 64);
        wmma_bf16_bk32_kernel<true, false><<<grid, 128, 0, stream>>>(
            x, w, bias, y, M, N, K);
    }
    hip_check(hipGetLastError(), "bf16_gemm");
}

void BlasContext::bf16_gemm_f32out(
    const bf16_t* x,
    const bf16_t* w,
    float* y_f32,
    int M,
    int N,
    int K,
    hipStream_t stream) {
    if (M > 64 && N > 64 && (K % 64 == 0)) {
        const int blocks = ((M + 127) / 128) * ((N + 127) / 128);
        wmma_bf16_swiz_pf64_kernel<false, 8><<<blocks, 256, 0, stream>>>(
            x, w, nullptr, y_f32, M, N, K);
    } else if ((K % 8) == 0) {
        const dim3 grid((N + 63) / 64, (M + 63) / 64);
        wmma_bf16_bk32_kernel<false, true><<<grid, 128, 0, stream>>>(
            x, w, nullptr, y_f32, M, N, K);
    } else {
        const dim3 grid((N + 63) / 64, (M + 63) / 64);
        wmma_bf16_bk32_kernel<false, false><<<grid, 128, 0, stream>>>(
            x, w, nullptr, y_f32, M, N, K);
    }
    hip_check(hipGetLastError(), "bf16_gemm_f32out");
}

// ============================================================================
// Public Launchers
// ============================================================================

void launch_flash_attn_bf16_shd(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* out,
    float* /*lse_buf*/,
    int S_q,
    int S_kv,
    int H,
    hipStream_t stream) {
    constexpr int WAVES = 8;
    constexpr int KC = 32;
    const dim3 grid((S_q + WAVES * 16 - 1) / (WAVES * 16), H);
    flash_attn_bf16_shd_wmma_kernel<WAVES, KC, 128><<<grid, WAVES * 32, 0, stream>>>(
        q, k, v, out, H, S_q, S_kv);
    hip_check(hipGetLastError(), "flash_attn_bf16_shd");
}

void launch_patchify_1x2x2(const bf16_t* latent, bf16_t* patches, int F, int C, int H_lat, int W_lat, hipStream_t stream) {
    const int n_tok = F * (H_lat >> 1) * (W_lat >> 1);
    patchify_1x2x2_kernel<<<n_tok, 256, 0, stream>>>(latent, patches, F, C, H_lat, W_lat);
}

void launch_unpatchify_and_flow_to_x0(
    const bf16_t* head_out, const bf16_t* xt, bf16_t* x0_out,
    float sigma_t, int F, int C, int H_lat, int W_lat, hipStream_t stream) {
    const int n_tok = F * (H_lat >> 1) * (W_lat >> 1);
    unpatchify_flow_to_x0_kernel<<<n_tok, 256, 0, stream>>>(head_out, xt, x0_out, sigma_t, F, C, H_lat, W_lat);
}

void launch_add_noise(const bf16_t* clean, const bf16_t* noise, bf16_t* out, float sigma, int64_t numel, hipStream_t stream) {
    const int blocks = static_cast<int>((numel + 255) / 256);
    add_noise_kernel<<<blocks, 256, 0, stream>>>(clean, noise, out, 1.0f - sigma, sigma, numel);
}

void launch_add_bias_bf16(bf16_t* x, const bf16_t* bias, int M, int N, hipStream_t stream) {
    const int64_t total = static_cast<int64_t>(M) * N;
    add_bias_bf16_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(x, bias, M, N);
}

void launch_silu_inplace_bf16(bf16_t* x, int64_t numel, hipStream_t stream) {
    silu_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(x, numel);
}

void launch_gelu_tanh_inplace_bf16(bf16_t* x, int64_t numel, hipStream_t stream) {
    gelu_tanh_inplace_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(x, numel);
}

void launch_quant_bf16_to_fp8_pad(
    const bf16_t* x, fp8_e4m3_t* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int K, hipStream_t stream) {
    zero_u32_kernel<<<1, 1, 0, stream>>>(amax_u32_buf);
    const int64_t valid_vec = (static_cast<int64_t>(M) * K) >> 3;
    const int red_blocks = std::min<int>(512, std::max<int>(1, static_cast<int>((valid_vec + 255) / 256)));
    absmax_bf16_vec8_kernel<<<red_blocks, 256, 0, stream>>>(x, amax_u32_buf, static_cast<int64_t>(M) * K);

    const int64_t total_vec = (static_cast<int64_t>(M_pad) * K) >> 3;
    const int q_blocks = std::min<int>(1024, std::max<int>(1, static_cast<int>((total_vec + 255) / 256)));
    quant_bf16_to_fp8_pad_vec8_kernel<<<q_blocks, 256, 0, stream>>>(x, amax_u32_buf, q_out, scale_out, M, M_pad, K);
}

void launch_fused_ln_mod_to_fp8(
    const bf16_t* x, const bf16_t* e_frame, const bf16_t* block_mod,
    bf16_t* tmp_bf16, fp8_e4m3_t* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int frame_seqlen, int slot_shift, int slot_scale, hipStream_t stream) {
    zero_u32_kernel<<<1, 1, 0, stream>>>(amax_u32_buf);
    fused_ln_mod_absmax_kernel<<<M, 256, 0, stream>>>(
        x, e_frame, block_mod, tmp_bf16, amax_u32_buf, C, frame_seqlen, slot_shift, slot_scale);
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    const int q_blocks = std::min<int>(1024, std::max<int>(1, static_cast<int>((total_vec + 255) / 256)));
    quant_bf16_to_fp8_pad_vec8_kernel<<<q_blocks, 256, 0, stream>>>(tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_res_gate_bf16(
    bf16_t* x, const bf16_t* y, const bf16_t* e_frame, const bf16_t* block_mod,
    int M, int C, int frame_seqlen, int slot_gate, hipStream_t stream) {
    fused_res_gate_bf16_kernel<<<M, 256, 0, stream>>>(x, y, e_frame, block_mod, C, frame_seqlen, slot_gate);
}

void launch_fused_res_gate_ln3_to_fp8(
    bf16_t* x, const bf16_t* y, const bf16_t* e_frame, const bf16_t* block_mod,
    const bf16_t* norm3_w, const bf16_t* norm3_b,
    bf16_t* tmp_bf16, fp8_e4m3_t* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int frame_seqlen, int slot_gate, hipStream_t stream) {
    zero_u32_kernel<<<1, 1, 0, stream>>>(amax_u32_buf);
    fused_res_gate_ln3_absmax_kernel<<<M, 256, 0, stream>>>(
        x, y, e_frame, block_mod, norm3_w, norm3_b, tmp_bf16, amax_u32_buf, C, frame_seqlen, slot_gate);
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    const int q_blocks = std::min<int>(1024, std::max<int>(1, static_cast<int>((total_vec + 255) / 256)));
    quant_bf16_to_fp8_pad_vec8_kernel<<<q_blocks, 256, 0, stream>>>(tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_res_ln_mod_to_fp8(
    bf16_t* x, const bf16_t* y, const bf16_t* e_frame, const bf16_t* block_mod,
    bf16_t* tmp_bf16, fp8_e4m3_t* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int frame_seqlen, int slot_shift, int slot_scale, hipStream_t stream) {
    zero_u32_kernel<<<1, 1, 0, stream>>>(amax_u32_buf);
    fused_res_ln_mod_absmax_kernel<<<M, 256, 0, stream>>>(
        x, y, e_frame, block_mod, tmp_bf16, amax_u32_buf, C, frame_seqlen, slot_shift, slot_scale);
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    const int q_blocks = std::min<int>(1024, std::max<int>(1, static_cast<int>((total_vec + 255) / 256)));
    quant_bf16_to_fp8_pad_vec8_kernel<<<q_blocks, 256, 0, stream>>>(tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_gelu_to_fp8(
    bf16_t* x, fp8_e4m3_t* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int K, hipStream_t stream) {
    zero_u32_kernel<<<1, 1, 0, stream>>>(amax_u32_buf);
    const int64_t valid_vec = (static_cast<int64_t>(M) * K) >> 3;
    const int g_blocks = std::min<int>(1024, std::max<int>(1, static_cast<int>((valid_vec + 255) / 256)));
    fused_gelu_absmax_vec8_kernel<<<g_blocks, 256, 0, stream>>>(x, amax_u32_buf, static_cast<int64_t>(M) * K);

    const int64_t total_vec = (static_cast<int64_t>(M_pad) * K) >> 3;
    const int q_blocks = std::min<int>(1024, std::max<int>(1, static_cast<int>((total_vec + 255) / 256)));
    quant_bf16_to_fp8_pad_vec8_kernel<<<q_blocks, 256, 0, stream>>>(x, amax_u32_buf, q_out, scale_out, M, M_pad, K);
}

void launch_fused_split_qkv_rmsnorm_rope(
    const bf16_t* qkv, const bf16_t* norm_q_w, const bf16_t* norm_k_w,
    const float* cos_tbl, const float* sin_tbl,
    bf16_t* q_out, bf16_t* k_attn_tail, bf16_t* v_attn_tail,
    bf16_t* kv_raw_k, bf16_t* kv_raw_v,
    int S, int C, int /*H*/, hipStream_t stream) {
    fused_split_qkv_rmsnorm_rope_kernel<<<S, 256, 0, stream>>>(
        qkv, norm_q_w, norm_k_w, cos_tbl, sin_tbl, q_out, k_attn_tail, v_attn_tail, kv_raw_k, kv_raw_v, C);
}

void launch_apply_rope_bf16(
    const bf16_t* x, const float* cos_tbl, const float* sin_tbl, bf16_t* out,
    int S, int H, hipStream_t stream) {
    apply_rope_bf16_kernel<<<dim3(S, H), 64, 0, stream>>>(x, cos_tbl, sin_tbl, out, H);
}

void launch_rmsnorm_bf16(const bf16_t* x, const bf16_t* w, bf16_t* out, int S, int C, hipStream_t stream) {
    rmsnorm_bf16_kernel<<<S, 256, 0, stream>>>(x, w, out, C);
}

void launch_head_ln_mod_bf16(
    const bf16_t* x, const bf16_t* e_head, const bf16_t* head_mod,
    bf16_t* out, int M, int C, int frame_seqlen, hipStream_t stream) {
    head_ln_mod_bf16_kernel<<<M, 256, 0, stream>>>(x, e_head, head_mod, out, C, frame_seqlen);
}

}  // namespace wearact
