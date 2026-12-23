#include "hip_ops.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string>

namespace loxi {

namespace {

constexpr float kFp8E4M3Max = 448.0f;

__constant__ uint16_t c_fp8_e4m3_to_bf16[256];
std::once_flag g_fp8_lut_once;

void ensure_fp8_lut() {
    std::call_once(g_fp8_lut_once, []() {
        uint16_t h_lut[256];
        for (int i = 0; i < 256; ++i) {
            h_lut[i] = f32_to_bf16(fp8_e4m3_to_f32(static_cast<fp8_e4m3_t>(i)));
        }
        hip_check(hipMemcpyToSymbol(HIP_SYMBOL(c_fp8_e4m3_to_bf16), h_lut, sizeof(h_lut)), "init loxi fp8 lut");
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
// gfx1151 Native FP8 E4M3 -> BF16 WMMA GEMM (L2-swizzled 128x128x64)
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
// gfx1151 8-Wave BF16 WMMA FlashAttention ([S, H, 128] NHD zero-transpose)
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
// Fused DiT Kernels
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
    atomicMax(addr, __float_as_uint(val));
}

__global__ void zero_u32_kernel(uint32_t* p) {
    *p = 0u;
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

__global__ void patchify_1x2x2_cfhw_kernel(
    const bf16_t* __restrict__ lat, bf16_t* __restrict__ patches,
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

__global__ void unpatchify_1x2x2_cfhw_kernel(
    const bf16_t* __restrict__ head_out, bf16_t* __restrict__ lat,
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
    const bf16_t* __restrict__ lat,
    const bf16_t* __restrict__ npred,
    const bf16_t* __restrict__ eps,
    bf16_t* __restrict__ out,
    float sigma, float one_minus_next, float sigma_next, int64_t numel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        const float x0 = bf16_to_f32(lat[i]) - bf16_to_f32(npred[i]) * sigma;
        const float nxt = (sigma_next > 0.0f) ? (one_minus_next * x0 + sigma_next * bf16_to_f32(eps[i])) : x0;
        out[i] = f32_to_bf16(nxt);
    }
}

__global__ void add_bias_bf16_kernel(bf16_t* __restrict__ x, const bf16_t* __restrict__ bias, int M, int N) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(M) * N;
    if (i < total) x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(bias[i % N]));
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
    if (i < numel) x[i] = f32_to_bf16(gelu_tanh_f32(bf16_to_f32(x[i])));
}

__global__ void absmax_bf16_vec8_kernel(const bf16_t* __restrict__ x, uint32_t* __restrict__ amax_u32, int64_t numel) {
    __shared__ float smem[32];
    float local_max = 0.0f;
    const int64_t vec_n = numel >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < vec_n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint4 v = x8[i];
        const bf16_t* b = reinterpret_cast<const bf16_t*>(&v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(bf16_to_f32(b[k])));
    }
    const float bmax = block_reduce_max(local_max, smem);
    if (threadIdx.x == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void quant_bf16_to_fp8_pad_vec8_kernel(
    const bf16_t* __restrict__ x, const uint32_t* __restrict__ amax_u32,
    fp8_e4m3_t* __restrict__ q_out, float* __restrict__ scale_out,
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
            const bf16_t* b = reinterpret_cast<const bf16_t*>(&v);
            fp8_e4m3_t packed[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float val = fminf(fmaxf(bf16_to_f32(b[k]) * inv_scale, -kFp8E4M3Max), kFp8E4M3Max);
                packed[k] = f32_to_fp8_e4m3(val);
            }
            q8[i] = *reinterpret_cast<const uint2*>(packed);
        } else {
            q8[i] = make_uint2(0u, 0u);
        }
    }
}

__global__ void fused_ln_mod_absmax_c1536_kernel(
    const bf16_t* __restrict__ x, const bf16_t* __restrict__ e6,
    const bf16_t* __restrict__ block_mod, bf16_t* __restrict__ tmp_bf16,
    uint32_t* __restrict__ amax_u32, int slot_shift, int slot_scale) {
    __shared__ float smem[8];
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * 1536)[t];
    const bf16_t* xb = reinterpret_cast<const bf16_t*>(&xv);
    float xf[8];
    float sum = 0.0f, sum2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        xf[k] = bf16_to_f32(xb[k]);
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
    const bf16_t* esh = reinterpret_cast<const bf16_t*>(&esh_v);
    const bf16_t* esc = reinterpret_cast<const bf16_t*>(&esc_v);
    const bf16_t* bsh = reinterpret_cast<const bf16_t*>(&bsh_v);
    const bf16_t* bsc = reinterpret_cast<const bf16_t*>(&bsc_v);

    uint4 ov;
    bf16_t* ob = reinterpret_cast<bf16_t*>(&ov);
    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float xn = bf16_to_f32(f32_to_bf16((xf[k] - mean) * inv_std));
        const float sh = bf16_to_f32(esh[k]) + bf16_to_f32(bsh[k]);
        const float sc = bf16_to_f32(esc[k]) + bf16_to_f32(bsc[k]);
        const float y = xn * (1.0f + sc) + sh;
        ob[k] = f32_to_bf16(y);
        local_max = fmaxf(local_max, fabsf(y));
    }
    reinterpret_cast<uint4*>(tmp_bf16 + static_cast<int64_t>(row) * 1536)[t] = ov;
    const float bmax = block_reduce_max(local_max, smem);
    if (t == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_res_gate_bf16_c1536_kernel(
    bf16_t* __restrict__ x, const bf16_t* __restrict__ y,
    const bf16_t* __restrict__ e6, const bf16_t* __restrict__ block_mod,
    int slot_gate) {
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    uint4* x_row = reinterpret_cast<uint4*>(x + static_cast<int64_t>(row) * 1536);
    uint4 xv = x_row[t];
    const uint4 yv = reinterpret_cast<const uint4*>(y + static_cast<int64_t>(row) * 1536)[t];
    const uint4 eg_v = reinterpret_cast<const uint4*>(e6 + static_cast<int64_t>(slot_gate) * 1536)[t];
    const uint4 bg_v = reinterpret_cast<const uint4*>(block_mod + static_cast<int64_t>(slot_gate) * 1536)[t];
    bf16_t* xb = reinterpret_cast<bf16_t*>(&xv);
    const bf16_t* yb = reinterpret_cast<const bf16_t*>(&yv);
    const bf16_t* eg = reinterpret_cast<const bf16_t*>(&eg_v);
    const bf16_t* bg = reinterpret_cast<const bf16_t*>(&bg_v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float g = bf16_to_f32(eg[k]) + bf16_to_f32(bg[k]);
        xb[k] = f32_to_bf16(bf16_to_f32(xb[k]) + bf16_to_f32(yb[k]) * g);
    }
    x_row[t] = xv;
}

__global__ void fused_res_gate_ln3_absmax_c1536_kernel(
    bf16_t* __restrict__ x, const bf16_t* __restrict__ y,
    const bf16_t* __restrict__ e6, const bf16_t* __restrict__ block_mod,
    const bf16_t* __restrict__ norm3_w, const bf16_t* __restrict__ norm3_b,
    bf16_t* __restrict__ tmp_bf16, uint32_t* __restrict__ amax_u32, int slot_gate) {
    __shared__ float smem[8];
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    uint4* x_row = reinterpret_cast<uint4*>(x + static_cast<int64_t>(row) * 1536);
    uint4 xv = x_row[t];
    const uint4 yv = reinterpret_cast<const uint4*>(y + static_cast<int64_t>(row) * 1536)[t];
    const uint4 eg_v = reinterpret_cast<const uint4*>(e6 + static_cast<int64_t>(slot_gate) * 1536)[t];
    const uint4 bg_v = reinterpret_cast<const uint4*>(block_mod + static_cast<int64_t>(slot_gate) * 1536)[t];
    bf16_t* xb = reinterpret_cast<bf16_t*>(&xv);
    const bf16_t* yb = reinterpret_cast<const bf16_t*>(&yv);
    const bf16_t* eg = reinterpret_cast<const bf16_t*>(&eg_v);
    const bf16_t* bg = reinterpret_cast<const bf16_t*>(&bg_v);

    float xf[8];
    float sum = 0.0f, sum2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float g = bf16_to_f32(eg[k]) + bf16_to_f32(bg[k]);
        const bf16_t nb = f32_to_bf16(bf16_to_f32(xb[k]) + bf16_to_f32(yb[k]) * g);
        xb[k] = nb;
        xf[k] = bf16_to_f32(nb);
        sum += xf[k];
        sum2 += xf[k] * xf[k];
    }
    x_row[t] = xv;
    const float mean = block_reduce_sum(sum, smem) * (1.0f / 1536.0f);
    const float var = fmaxf(block_reduce_sum(sum2, smem) * (1.0f / 1536.0f) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);

    const uint4 nw_v = reinterpret_cast<const uint4*>(norm3_w)[t];
    const uint4 nb_v = reinterpret_cast<const uint4*>(norm3_b)[t];
    const bf16_t* nw = reinterpret_cast<const bf16_t*>(&nw_v);
    const bf16_t* nb = reinterpret_cast<const bf16_t*>(&nb_v);

    uint4 ov;
    bf16_t* ob = reinterpret_cast<bf16_t*>(&ov);
    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v = (xf[k] - mean) * inv_std * bf16_to_f32(nw[k]) + bf16_to_f32(nb[k]);
        ob[k] = f32_to_bf16(v);
        local_max = fmaxf(local_max, fabsf(v));
    }
    reinterpret_cast<uint4*>(tmp_bf16 + static_cast<int64_t>(row) * 1536)[t] = ov;
    const float bmax = block_reduce_max(local_max, smem);
    if (t == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_res_ln_mod_absmax_c1536_kernel(
    bf16_t* __restrict__ x, const bf16_t* __restrict__ y,
    const bf16_t* __restrict__ e6, const bf16_t* __restrict__ block_mod,
    bf16_t* __restrict__ tmp_bf16, uint32_t* __restrict__ amax_u32,
    int slot_shift, int slot_scale) {
    __shared__ float smem[8];
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    uint4* x_row = reinterpret_cast<uint4*>(x + static_cast<int64_t>(row) * 1536);
    uint4 xv = x_row[t];
    const uint4 yv = reinterpret_cast<const uint4*>(y + static_cast<int64_t>(row) * 1536)[t];
    bf16_t* xb = reinterpret_cast<bf16_t*>(&xv);
    const bf16_t* yb = reinterpret_cast<const bf16_t*>(&yv);

    float xf[8];
    float sum = 0.0f, sum2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const bf16_t nb = f32_to_bf16(bf16_to_f32(xb[k]) + bf16_to_f32(yb[k]));
        xb[k] = nb;
        xf[k] = bf16_to_f32(nb);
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
    const bf16_t* esh = reinterpret_cast<const bf16_t*>(&esh_v);
    const bf16_t* esc = reinterpret_cast<const bf16_t*>(&esc_v);
    const bf16_t* bsh = reinterpret_cast<const bf16_t*>(&bsh_v);
    const bf16_t* bsc = reinterpret_cast<const bf16_t*>(&bsc_v);

    uint4 ov;
    bf16_t* ob = reinterpret_cast<bf16_t*>(&ov);
    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float xn = bf16_to_f32(f32_to_bf16((xf[k] - mean) * inv_std));
        const float sh = bf16_to_f32(esh[k]) + bf16_to_f32(bsh[k]);
        const float sc = bf16_to_f32(esc[k]) + bf16_to_f32(bsc[k]);
        const float v = xn * (1.0f + sc) + sh;
        ob[k] = f32_to_bf16(v);
        local_max = fmaxf(local_max, fabsf(v));
    }
    reinterpret_cast<uint4*>(tmp_bf16 + static_cast<int64_t>(row) * 1536)[t] = ov;
    const float bmax = block_reduce_max(local_max, smem);
    if (t == 0 && bmax > 0.0f) atomic_max_pos_float(amax_u32, bmax);
}

__global__ void fused_split_qkv_rmsnorm_qrope_c1536_kernel(
    const bf16_t* __restrict__ qkv,
    const bf16_t* __restrict__ norm_q_w,
    const bf16_t* __restrict__ norm_k_w,
    const float* __restrict__ cos_q,
    const float* __restrict__ sin_q,
    bf16_t* __restrict__ q_roped_out,
    bf16_t* __restrict__ k_raw_out,
    bf16_t* __restrict__ v_raw_out) {
    __shared__ float smem[8];
    const int s = blockIdx.x;
    const int t = threadIdx.x;
    const uint4* qkv_row = reinterpret_cast<const uint4*>(qkv + static_cast<int64_t>(s) * (3 * 1536));
    const uint4 qv = qkv_row[t];
    const uint4 kv = qkv_row[192 + t];
    const uint4 vv = qkv_row[384 + t];
    reinterpret_cast<uint4*>(v_raw_out + static_cast<int64_t>(s) * 1536)[t] = vv;

    const bf16_t* qb = reinterpret_cast<const bf16_t*>(&qv);
    const bf16_t* kb = reinterpret_cast<const bf16_t*>(&kv);
    float qf[8], kf[8];
    float q_sq = 0.0f, k_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k] = bf16_to_f32(qb[k]);
        kf[k] = bf16_to_f32(kb[k]);
        q_sq += qf[k] * qf[k];
        k_sq += kf[k] * kf[k];
    }
    const float q_inv = rsqrtf(block_reduce_sum(q_sq, smem) * (1.0f / 1536.0f) + 1e-6f);
    const float k_inv = rsqrtf(block_reduce_sum(k_sq, smem) * (1.0f / 1536.0f) + 1e-6f);

    const uint4 nqw_v = reinterpret_cast<const uint4*>(norm_q_w)[t];
    const uint4 nkw_v = reinterpret_cast<const uint4*>(norm_k_w)[t];
    const bf16_t* nqw = reinterpret_cast<const bf16_t*>(&nqw_v);
    const bf16_t* nkw = reinterpret_cast<const bf16_t*>(&nkw_v);

    const int fp4 = t & 15;
    const float4 cs4 = reinterpret_cast<const float4*>(cos_q + static_cast<int64_t>(s) * 64)[fp4];
    const float4 sn4 = reinterpret_cast<const float4*>(sin_q + static_cast<int64_t>(s) * 64)[fp4];
    const float cs[4] = {cs4.x, cs4.y, cs4.z, cs4.w};
    const float sn[4] = {sn4.x, sn4.y, sn4.z, sn4.w};

    uint4 qov, kov;
    bf16_t* qob = reinterpret_cast<bf16_t*>(&qov);
    bf16_t* kob = reinterpret_cast<bf16_t*>(&kov);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int c0 = p << 1;
        const int c1 = c0 + 1;
        const float qr = bf16_to_f32(f32_to_bf16(qf[c0] * q_inv)) * bf16_to_f32(nqw[c0]);
        const float qi = bf16_to_f32(f32_to_bf16(qf[c1] * q_inv)) * bf16_to_f32(nqw[c1]);
        qob[c0] = f32_to_bf16(qr * cs[p] - qi * sn[p]);
        qob[c1] = f32_to_bf16(qr * sn[p] + qi * cs[p]);

        kob[c0] = f32_to_bf16(bf16_to_f32(f32_to_bf16(kf[c0] * k_inv)) * bf16_to_f32(nkw[c0]));
        kob[c1] = f32_to_bf16(bf16_to_f32(f32_to_bf16(kf[c1] * k_inv)) * bf16_to_f32(nkw[c1]));
    }
    reinterpret_cast<uint4*>(q_roped_out + static_cast<int64_t>(s) * 1536)[t] = qov;
    reinterpret_cast<uint4*>(k_raw_out + static_cast<int64_t>(s) * 1536)[t] = kov;
}

__global__ void apply_rope_bf16_vec8_kernel(
    const bf16_t* __restrict__ x,
    const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
    bf16_t* __restrict__ out, int H) {
    const int s = blockIdx.x;
    const int t = threadIdx.x;
    const int fp4 = t & 15;
    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(s) * H * 128)[t];
    const float4 cs4 = reinterpret_cast<const float4*>(cos_tbl + static_cast<int64_t>(s) * 64)[fp4];
    const float4 sn4 = reinterpret_cast<const float4*>(sin_tbl + static_cast<int64_t>(s) * 64)[fp4];
    const bf16_t* xb = reinterpret_cast<const bf16_t*>(&xv);
    const float cs[4] = {cs4.x, cs4.y, cs4.z, cs4.w};
    const float sn[4] = {sn4.x, sn4.y, sn4.z, sn4.w};
    uint4 ov;
    bf16_t* ob = reinterpret_cast<bf16_t*>(&ov);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float xr = bf16_to_f32(xb[p << 1]);
        const float xi = bf16_to_f32(xb[(p << 1) + 1]);
        ob[p << 1] = f32_to_bf16(xr * cs[p] - xi * sn[p]);
        ob[(p << 1) + 1] = f32_to_bf16(xr * sn[p] + xi * cs[p]);
    }
    reinterpret_cast<uint4*>(out + static_cast<int64_t>(s) * H * 128)[t] = ov;
}

__global__ void rmsnorm_bf16_c1536_kernel(
    const bf16_t* __restrict__ x, const bf16_t* __restrict__ w, bf16_t* __restrict__ out) {
    __shared__ float smem[8];
    const int s = blockIdx.x;
    const int t = threadIdx.x;
    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(s) * 1536)[t];
    const bf16_t* xb = reinterpret_cast<const bf16_t*>(&xv);
    float xf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        xf[k] = bf16_to_f32(xb[k]);
        sq += xf[k] * xf[k];
    }
    const float inv = rsqrtf(block_reduce_sum(sq, smem) * (1.0f / 1536.0f) + 1e-6f);
    const uint4 wv = reinterpret_cast<const uint4*>(w)[t];
    const bf16_t* wb = reinterpret_cast<const bf16_t*>(&wv);
    uint4 ov;
    bf16_t* ob = reinterpret_cast<bf16_t*>(&ov);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ob[k] = f32_to_bf16(bf16_to_f32(f32_to_bf16(xf[k] * inv)) * bf16_to_f32(wb[k]));
    }
    reinterpret_cast<uint4*>(out + static_cast<int64_t>(s) * 1536)[t] = ov;
}

__global__ void fused_gelu_absmax_vec8_kernel(bf16_t* __restrict__ x, uint32_t* __restrict__ amax_u32, int64_t numel) {
    __shared__ float smem[32];
    float local_max = 0.0f;
    const int64_t vec_n = numel >> 3;
    uint4* x8 = reinterpret_cast<uint4*>(x);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < vec_n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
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

__global__ void head_ln_mod_bf16_kernel(
    const bf16_t* __restrict__ x, const bf16_t* __restrict__ e_head,
    const bf16_t* __restrict__ head_mod, bf16_t* __restrict__ out, int C) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const bf16_t* xr = x + static_cast<int64_t>(row) * C;
    bf16_t* orow = out + static_cast<int64_t>(row) * C;
    float sum = 0.0f, sum2 = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float v = bf16_to_f32(xr[c]);
        sum += v;
        sum2 += v * v;
    }
    const float mean = block_reduce_sum(sum, smem) / float(C);
    const float var = fmaxf(block_reduce_sum(sum2, smem) / float(C) - mean * mean, 0.0f);
    const float inv_std = rsqrtf(var + 1e-6f);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float xn = bf16_to_f32(f32_to_bf16((bf16_to_f32(xr[c]) - mean) * inv_std));
        const float ev = bf16_to_f32(e_head[c]);
        const float sh = ev + bf16_to_f32(head_mod[c]);
        const float sc = ev + bf16_to_f32(head_mod[C + c]);
        orow[c] = f32_to_bf16(xn * (1.0f + sc) + sh);
    }
}

__global__ void fused_rmsnorm_compact_ca_absmax_c1536_kernel(
    const bf16_t* __restrict__ q_raw,
    const bf16_t* __restrict__ norm_q_w,
    const bf16_t* __restrict__ k_hnd,
    const bf16_t* __restrict__ v_hnd,
    bf16_t* __restrict__ out_bf16,
    uint32_t* __restrict__ amax_u32,
    int K_len, float pad_logw) {
    __shared__ float smem[12];
    const int s = blockIdx.x;
    const int h = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col4 = h * 32 + lane;

    const uint2 qv = reinterpret_cast<const uint2*>(q_raw + static_cast<int64_t>(s) * 1536)[col4];
    const bf16_t* qb = reinterpret_cast<const bf16_t*>(&qv);
    const float q0 = bf16_to_f32(qb[0]);
    const float q1 = bf16_to_f32(qb[1]);
    const float q2 = bf16_to_f32(qb[2]);
    const float q3 = bf16_to_f32(qb[3]);
    float sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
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
    const bf16_t* wb = reinterpret_cast<const bf16_t*>(&wv);
    const float qf0 = bf16_to_f32(f32_to_bf16(q0 * inv_rms)) * bf16_to_f32(wb[0]);
    const float qf1 = bf16_to_f32(f32_to_bf16(q1 * inv_rms)) * bf16_to_f32(wb[1]);
    const float qf2 = bf16_to_f32(f32_to_bf16(q2 * inv_rms)) * bf16_to_f32(wb[2]);
    const float qf3 = bf16_to_f32(f32_to_bf16(q3 * inv_rms)) * bf16_to_f32(wb[3]);

    const uint2* kh = reinterpret_cast<const uint2*>(k_hnd + static_cast<int64_t>(h) * K_len * 128);
    const uint2* vh = reinterpret_cast<const uint2*>(v_hnd + static_cast<int64_t>(h) * K_len * 128);

    constexpr float kScale = 0.08838834764831845f;
    float m_val = -1.0e30f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int j = 0; j < K_len; ++j) {
        const uint2 kv = kh[j * 32 + lane];
        const bf16_t* kb = reinterpret_cast<const bf16_t*>(&kv);
        float dot = qf0 * bf16_to_f32(kb[0]) + qf1 * bf16_to_f32(kb[1]) +
                    qf2 * bf16_to_f32(kb[2]) + qf3 * bf16_to_f32(kb[3]);
        float score = warp_reduce_sum(dot) * kScale;
        if (j == K_len - 1) score += pad_logw;

        const float new_m = fmaxf(m_val, score);
        const float alpha = expf(m_val - new_m);
        const float p = expf(score - new_m);
        l_val = l_val * alpha + p;

        const uint2 vv = vh[j * 32 + lane];
        const bf16_t* vb = reinterpret_cast<const bf16_t*>(&vv);
        acc0 = acc0 * alpha + p * bf16_to_f32(vb[0]);
        acc1 = acc1 * alpha + p * bf16_to_f32(vb[1]);
        acc2 = acc2 * alpha + p * bf16_to_f32(vb[2]);
        acc3 = acc3 * alpha + p * bf16_to_f32(vb[3]);
        m_val = new_m;
    }

    const float inv_l = 1.0f / l_val;
    const float o0 = acc0 * inv_l;
    const float o1 = acc1 * inv_l;
    const float o2 = acc2 * inv_l;
    const float o3 = acc3 * inv_l;
    uint2 ov;
    bf16_t* ob = reinterpret_cast<bf16_t*>(&ov);
    ob[0] = f32_to_bf16(o0);
    ob[1] = f32_to_bf16(o1);
    ob[2] = f32_to_bf16(o2);
    ob[3] = f32_to_bf16(o3);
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

__device__ __forceinline__ uint4 rope_vec8(uint4 xv, float4 cs4, float4 sn4) {
    const bf16_t* xb = reinterpret_cast<const bf16_t*>(&xv);
    const float cs[4] = {cs4.x, cs4.y, cs4.z, cs4.w};
    const float sn[4] = {sn4.x, sn4.y, sn4.z, sn4.w};
    uint4 ov;
    bf16_t* ob = reinterpret_cast<bf16_t*>(&ov);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float xr = bf16_to_f32(xb[p << 1]);
        const float xi = bf16_to_f32(xb[(p << 1) + 1]);
        ob[p << 1] = f32_to_bf16(xr * cs[p] - xi * sn[p]);
        ob[(p << 1) + 1] = f32_to_bf16(xr * sn[p] + xi * cs[p]);
    }
    return ov;
}

template <bool IsEven>
__global__ void fused_kv_update_rope_steady_c1536_kernel(
    bf16_t* __restrict__ sk,
    bf16_t* __restrict__ sv,
    const bf16_t* __restrict__ sink_k,
    const bf16_t* __restrict__ sink_v,
    const bf16_t* __restrict__ k_raw,
    const bf16_t* __restrict__ v_raw,
    const float* __restrict__ cos_k,
    const float* __restrict__ sin_k,
    bf16_t* __restrict__ k_roped_out,
    int FL) {
    const int tok = blockIdx.x;
    const int t = threadIdx.x;
    const int64_t f_stride = static_cast<int64_t>(FL) * 192;

    if (blockIdx.y == 0) {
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

BlasContext::BlasContext() { ensure_fp8_lut(); }
BlasContext::~BlasContext() = default;

void BlasContext::fp8_gemm(
    const fp8_e4m3_t* x_fp8, const float* x_scale,
    const fp8_e4m3_t* w_fp8, const float* w_scale,
    const bf16_t* bias, bf16_t* y_bf16,
    int M_pad, int N, int K, hipStream_t stream) {
    if (M_pad > 64 && N > 64 && (K % 64 == 0)) {
        const int blocks = ((M_pad + 127) / 128) * ((N + 127) / 128);
        wmma_fp8_swiz_pf64_kernel<8><<<blocks, 256, 0, stream>>>(
            x_fp8, x_scale, w_fp8, w_scale, bias, y_bf16, M_pad, N, K);
    } else {
        const dim3 grid((N + 63) / 64, (M_pad + 63) / 64);
        wmma_fp8_bk32_kernel<<<grid, 128, 0, stream>>>(
            x_fp8, x_scale, w_fp8, w_scale, bias, y_bf16, M_pad, N, K);
    }
    hip_check(hipGetLastError(), "loxi fp8_gemm");
}

void BlasContext::bf16_gemm(
    const bf16_t* x, const bf16_t* w, const bf16_t* bias, bf16_t* y,
    int M, int N, int K, hipStream_t stream) {
    if (M > 64 && N > 64 && (K % 64 == 0)) {
        const int blocks = ((M + 127) / 128) * ((N + 127) / 128);
        wmma_bf16_swiz_pf64_kernel<true, 8><<<blocks, 256, 0, stream>>>(x, w, bias, y, M, N, K);
    } else if ((K % 8) == 0) {
        const dim3 grid((N + 63) / 64, (M + 63) / 64);
        wmma_bf16_bk32_kernel<true, true><<<grid, 128, 0, stream>>>(x, w, bias, y, M, N, K);
    } else {
        const dim3 grid((N + 63) / 64, (M + 63) / 64);
        wmma_bf16_bk32_kernel<true, false><<<grid, 128, 0, stream>>>(x, w, bias, y, M, N, K);
    }
    hip_check(hipGetLastError(), "loxi bf16_gemm");
}

void BlasContext::bf16_gemm_f32out(
    const bf16_t* x, const bf16_t* w, float* y_f32,
    int M, int N, int K, hipStream_t stream) {
    if (M > 64 && N > 64 && (K % 64 == 0)) {
        const int blocks = ((M + 127) / 128) * ((N + 127) / 128);
        wmma_bf16_swiz_pf64_kernel<false, 8><<<blocks, 256, 0, stream>>>(x, w, nullptr, y_f32, M, N, K);
    } else if ((K % 8) == 0) {
        const dim3 grid((N + 63) / 64, (M + 63) / 64);
        wmma_bf16_bk32_kernel<false, true><<<grid, 128, 0, stream>>>(x, w, nullptr, y_f32, M, N, K);
    } else {
        const dim3 grid((N + 63) / 64, (M + 63) / 64);
        wmma_bf16_bk32_kernel<false, false><<<grid, 128, 0, stream>>>(x, w, nullptr, y_f32, M, N, K);
    }
    hip_check(hipGetLastError(), "loxi bf16_gemm_f32out");
}

void launch_flash_attn_bf16_shd(
    const bf16_t* q, const bf16_t* k, const bf16_t* v, bf16_t* out,
    float* /*lse_buf*/, int S_q, int S_kv, int H, hipStream_t stream) {
    constexpr int WAVES = 8;
    constexpr int KC = 32;
    const dim3 grid((S_q + WAVES * 16 - 1) / (WAVES * 16), H);
    flash_attn_bf16_shd_wmma_kernel<WAVES, KC, 128><<<grid, WAVES * 32, 0, stream>>>(
        q, k, v, out, H, S_q, S_kv);
    hip_check(hipGetLastError(), "loxi flash_attn_bf16_shd");
}

void launch_patchify_1x2x2_cfhw(const bf16_t* lat, bf16_t* patches, int C, int F, int H_lat, int W_lat, hipStream_t stream) {
    const int n_tok = F * (H_lat >> 1) * (W_lat >> 1);
    patchify_1x2x2_cfhw_kernel<<<n_tok, C * 4, 0, stream>>>(lat, patches, C, F, H_lat, W_lat);
}

void launch_unpatchify_1x2x2_cfhw(const bf16_t* head_out, bf16_t* lat, int C, int F, int H_lat, int W_lat, hipStream_t stream) {
    const int n_tok = F * (H_lat >> 1) * (W_lat >> 1);
    unpatchify_1x2x2_cfhw_kernel<<<n_tok, C * 4, 0, stream>>>(head_out, lat, C, F, H_lat, W_lat);
}

void launch_flow_step_bf16(const bf16_t* lat, const bf16_t* npred, const bf16_t* eps,
                           bf16_t* out, float sigma, float sigma_next, int64_t numel, hipStream_t stream) {
    flow_step_bf16_kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(
        lat, npred, eps, out, sigma, 1.0f - sigma_next, sigma_next, numel);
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
    const bf16_t* x, const bf16_t* e6, const bf16_t* block_mod,
    bf16_t* tmp_bf16, fp8_e4m3_t* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int slot_shift, int slot_scale, hipStream_t stream) {
    zero_u32_kernel<<<1, 1, 0, stream>>>(amax_u32_buf);
    fused_ln_mod_absmax_c1536_kernel<<<M, 192, 0, stream>>>(x, e6, block_mod, tmp_bf16, amax_u32_buf, slot_shift, slot_scale);
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    quant_bf16_to_fp8_pad_vec8_kernel<<<std::min<int>(1024, std::max<int>(1, static_cast<int>((total_vec + 255) / 256))), 256, 0, stream>>>(
        tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_res_gate_bf16(
    bf16_t* x, const bf16_t* y, const bf16_t* e6, const bf16_t* block_mod,
    int M, int /*C*/, int slot_gate, hipStream_t stream) {
    fused_res_gate_bf16_c1536_kernel<<<M, 192, 0, stream>>>(x, y, e6, block_mod, slot_gate);
}

void launch_fused_res_gate_ln3_to_fp8(
    bf16_t* x, const bf16_t* y, const bf16_t* e6, const bf16_t* block_mod,
    const bf16_t* norm3_w, const bf16_t* norm3_b,
    bf16_t* tmp_bf16, fp8_e4m3_t* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int slot_gate, hipStream_t stream) {
    zero_u32_kernel<<<1, 1, 0, stream>>>(amax_u32_buf);
    fused_res_gate_ln3_absmax_c1536_kernel<<<M, 192, 0, stream>>>(
        x, y, e6, block_mod, norm3_w, norm3_b, tmp_bf16, amax_u32_buf, slot_gate);
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    quant_bf16_to_fp8_pad_vec8_kernel<<<std::min<int>(1024, std::max<int>(1, static_cast<int>((total_vec + 255) / 256))), 256, 0, stream>>>(
        tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_res_ln_mod_to_fp8(
    bf16_t* x, const bf16_t* y, const bf16_t* e6, const bf16_t* block_mod,
    bf16_t* tmp_bf16, fp8_e4m3_t* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int C, int slot_shift, int slot_scale, hipStream_t stream) {
    zero_u32_kernel<<<1, 1, 0, stream>>>(amax_u32_buf);
    fused_res_ln_mod_absmax_c1536_kernel<<<M, 192, 0, stream>>>(
        x, y, e6, block_mod, tmp_bf16, amax_u32_buf, slot_shift, slot_scale);
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * C) >> 3;
    quant_bf16_to_fp8_pad_vec8_kernel<<<std::min<int>(1024, std::max<int>(1, static_cast<int>((total_vec + 255) / 256))), 256, 0, stream>>>(
        tmp_bf16, amax_u32_buf, q_out, scale_out, M, M_pad, C);
}

void launch_fused_gelu_to_fp8(
    bf16_t* x, fp8_e4m3_t* q_out, uint32_t* amax_u32_buf, float* scale_out,
    int M, int M_pad, int K, hipStream_t stream) {
    zero_u32_kernel<<<1, 1, 0, stream>>>(amax_u32_buf);
    const int64_t valid_vec = (static_cast<int64_t>(M) * K) >> 3;
    fused_gelu_absmax_vec8_kernel<<<std::min<int>(1024, std::max<int>(1, static_cast<int>((valid_vec + 255) / 256))), 256, 0, stream>>>(
        x, amax_u32_buf, static_cast<int64_t>(M) * K);
    const int64_t total_vec = (static_cast<int64_t>(M_pad) * K) >> 3;
    quant_bf16_to_fp8_pad_vec8_kernel<<<std::min<int>(1024, std::max<int>(1, static_cast<int>((total_vec + 255) / 256))), 256, 0, stream>>>(
        x, amax_u32_buf, q_out, scale_out, M, M_pad, K);
}

void launch_fused_split_qkv_rmsnorm_qrope(
    const bf16_t* qkv, const bf16_t* norm_q_w, const bf16_t* norm_k_w,
    const float* cos_q, const float* sin_q,
    bf16_t* q_roped_out, bf16_t* k_raw_out, bf16_t* v_raw_out,
    int S, int /*C*/, hipStream_t stream) {
    fused_split_qkv_rmsnorm_qrope_c1536_kernel<<<S, 192, 0, stream>>>(
        qkv, norm_q_w, norm_k_w, cos_q, sin_q, q_roped_out, k_raw_out, v_raw_out);
}

void launch_apply_rope_bf16(const bf16_t* x, const float* cos_tbl, const float* sin_tbl,
                            bf16_t* out, int S, int H, hipStream_t stream) {
    apply_rope_bf16_vec8_kernel<<<S, H * 16, 0, stream>>>(x, cos_tbl, sin_tbl, out, H);
}

void launch_rmsnorm_bf16(const bf16_t* x, const bf16_t* w, bf16_t* out, int S, int /*C*/, hipStream_t stream) {
    rmsnorm_bf16_c1536_kernel<<<S, 192, 0, stream>>>(x, w, out);
}

void launch_head_ln_mod_bf16(const bf16_t* x, const bf16_t* e_head, const bf16_t* head_mod,
                             bf16_t* out, int M, int C, hipStream_t stream) {
    head_ln_mod_bf16_kernel<<<M, 256, 0, stream>>>(x, e_head, head_mod, out, C);
}

void launch_fused_rmsnorm_compact_ca_to_fp8(
    const bf16_t* q_raw, const bf16_t* norm_q_w,
    const bf16_t* k_hnd, const bf16_t* v_hnd,
    bf16_t* attn_out_bf16, fp8_e4m3_t* q_out_fp8,
    uint32_t* amax_u32_buf, float* scale_out,
    int S_q, int S_pad, int K_len, float pad_logw, hipStream_t stream) {
    zero_u32_kernel<<<1, 1, 0, stream>>>(amax_u32_buf);
    fused_rmsnorm_compact_ca_absmax_c1536_kernel<<<S_q, 384, 0, stream>>>(
        q_raw, norm_q_w, k_hnd, v_hnd, attn_out_bf16, amax_u32_buf, K_len, pad_logw);
    const int64_t total_vec = (static_cast<int64_t>(S_pad) * 1536) >> 3;
    quant_bf16_to_fp8_pad_vec8_kernel<<<std::min<int>(1024, std::max<int>(1, static_cast<int>((total_vec + 255) / 256))), 256, 0, stream>>>(
        attn_out_bf16, amax_u32_buf, q_out_fp8, scale_out, S_q, S_pad, 1536);
}

void launch_fused_kv_update_rope_steady_c1536(
    bf16_t* sk, bf16_t* sv,
    const bf16_t* sink_k, const bf16_t* sink_v,
    const bf16_t* k_raw, const bf16_t* v_raw,
    const float* cos_k, const float* sin_k,
    bf16_t* k_roped_out, int frame_len, bool is_even, hipStream_t stream) {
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
