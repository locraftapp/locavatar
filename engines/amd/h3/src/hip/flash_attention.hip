#include "hip/flash_attention.h"
#include "hip/hip_compat.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace h3::cuda {
namespace {

using h3::hip_dev::Acc8;
using h3::hip_dev::Bf16x16;
using h3::hip_dev::bf16_u16_to_f32;
using h3::hip_dev::f32_to_bf16_u16;

thread_local bool enabled = false;
thread_local bool sage_enabled = false;
thread_local uint64_t calls = 0;

void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

struct FlashScratch {
    Tensor qb, kb, vb, out_fp32, out_bf16;
    int h = 0, t = 0, d = 0;
    void ensure_cast(int heads, int tokens, int dim) {
        if (h == heads && t == tokens && d == dim && qb.data()) return;
        h = heads; t = tokens; d = dim;
        const std::vector<int64_t> qshape{heads, tokens, dim};
        qb = Tensor(qshape, DataType::BF16, Backend::CUDA);
        kb = Tensor(qshape, DataType::BF16, Backend::CUDA);
        vb = Tensor(qshape, DataType::BF16, Backend::CUDA);
    }
};
thread_local FlashScratch flash_scratch;

struct RectScratch {
    Tensor out_fp32, out_bf16;
};
thread_local RectScratch rect_scratch;

__global__ void cast_qkv(const float* q, const float* k, const float* v,
                         uint16_t* qb, uint16_t* kb, uint16_t* vb,
                         int64_t count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        qb[i] = f32_to_bf16_u16(q[i]);
        kb[i] = f32_to_bf16_u16(k[i]);
        vb[i] = f32_to_bf16_u16(v[i]);
    }
}

// ============================================================================
// gfx1151 (RDNA 3.5) 8-Wave BF16 WMMA FlashAttention (0 VGPR spills!)
// Supports D = 64 and D = 128, arbitrary rectangular Q_len != K_len.
// Inputs: Q [H, Q_len, D], K [H, K_len, D], V [H, K_len, D] (BF16)
// Output: directly token-major [Q_len, H * D] in FP32 or BF16!
// ============================================================================
template <int WAVES, int KC, int D, bool OutBF16>
__global__ __launch_bounds__(WAVES * 32) void flash_attn_bf16_wmma_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ k_ptr,
    const uint16_t* __restrict__ v_ptr,
    void* __restrict__ out_ptr,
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
        // Load K tile [KC, D] using uint4 (8 BF16s per load)
        for (int i = threadIdx.x; i < KC * (D / 8); i += TH) {
            const int r = i / (D / 8), c8 = (i % (D / 8)) * 8;
            *reinterpret_cast<uint4*>(&sk[r][c8]) = (first + r < K_len)
                ? *reinterpret_cast<const uint4*>(k_ptr + kv_base + size_t(first + r) * D + c8)
                : uint4{};
        }
        // Load V tile [KC, D] and transpose into sv[D][KC + 8] on-the-fly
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

        // Online FP32 softmax using hardware exp2f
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
                sp[wave][2 * i + odd][t * 16 + col] = f32_to_bf16_u16(p);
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

    // Store directly to [Q_len, H * D]
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = q0 + 2 * i + odd;
        if (row >= Q_len) continue;
        const float inv = (mass[i] > 0.f) ? (1.f / mass[i]) : 0.f;
        if constexpr (OutBF16) {
            uint16_t* dst = static_cast<uint16_t*>(out_ptr) + (size_t(row) * H + head) * D;
            #pragma unroll
            for (int d = 0; d < TILES; ++d) {
                dst[d * 16 + col] = f32_to_bf16_u16(acc[d][i] * inv);
            }
        } else {
            float* dst = static_cast<float*>(out_ptr) + (size_t(row) * H + head) * D;
            #pragma unroll
            for (int d = 0; d < TILES; ++d) {
                dst[d * 16 + col] = acc[d][i] * inv;
            }
        }
    }
#else
    (void)q_ptr; (void)k_ptr; (void)v_ptr; (void)out_ptr; (void)H; (void)Q_len; (void)K_len;
#endif
}

template <bool OutBF16>
void launch_flash_wmma(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out) {
    const int h = static_cast<int>(q.size(0));
    const int nq = static_cast<int>(q.size(1));
    const int nk = static_cast<int>(k.size(1));
    const int d = static_cast<int>(q.size(2));
    constexpr int WAVES = 8;
    constexpr int KC = 32;
    const dim3 grid((nq + WAVES * 16 - 1) / (WAVES * 16), h);
    if (d == 128) {
        flash_attn_bf16_wmma_kernel<WAVES, KC, 128, OutBF16><<<grid, WAVES * 32>>>(
            static_cast<const uint16_t*>(q.data()),
            static_cast<const uint16_t*>(k.data()),
            static_cast<const uint16_t*>(v.data()),
            out.data(), h, nq, nk);
    } else if (d == 64) {
        flash_attn_bf16_wmma_kernel<WAVES, KC, 64, OutBF16><<<grid, WAVES * 32>>>(
            static_cast<const uint16_t*>(q.data()),
            static_cast<const uint16_t*>(k.data()),
            static_cast<const uint16_t*>(v.data()),
            out.data(), h, nq, nk);
    } else {
        throw std::invalid_argument("Unsupported FlashAttention head_dim (expected 64 or 128)");
    }
    check(hipGetLastError());
    ++calls;
}

Tensor flash_attention_bf16_core(const Tensor& q, const Tensor& k, const Tensor& v) {
    const int h = static_cast<int>(q.size(0));
    const int t = static_cast<int>(q.size(1));
    const int d = static_cast<int>(q.size(2));
    if (!flash_scratch.out_fp32.data() ||
        flash_scratch.out_fp32.size(0) != t ||
        flash_scratch.out_fp32.size(1) != int64_t(h) * d) {
        flash_scratch.out_fp32 = Tensor({t, int64_t(h) * d}, DataType::FP32, Backend::CUDA);
    }
    launch_flash_wmma<false>(q, k, v, flash_scratch.out_fp32);
    return flash_scratch.out_fp32;
}

Tensor rectangular_attention(const Tensor& q, const Tensor& k, const Tensor& v, DataType output_dtype) {
    if (q.backend() != Backend::CUDA || k.backend() != Backend::CUDA || v.backend() != Backend::CUDA ||
        q.dtype() != DataType::BF16 || k.dtype() != DataType::BF16 || v.dtype() != DataType::BF16 ||
        q.ndim() != 3 || k.ndim() != 3 || k.shape() != v.shape() || q.size(0) != k.size(0) ||
        q.size(2) != k.size(2) || (q.size(2) != 64 && q.size(2) != 128) || q.size(1) < 1 || k.size(1) < 1 ||
        !q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous()) {
        throw std::invalid_argument("Invalid rectangular BF16 QKV");
    }
    const int h = static_cast<int>(q.size(0));
    const int nq = static_cast<int>(q.size(1));
    const int d = static_cast<int>(q.size(2));
    if (output_dtype == DataType::BF16) {
        if (!rect_scratch.out_bf16.data() ||
            rect_scratch.out_bf16.size(0) != nq ||
            rect_scratch.out_bf16.size(1) != int64_t(h) * d) {
            rect_scratch.out_bf16 = Tensor({nq, int64_t(h) * d}, DataType::BF16, Backend::CUDA);
        }
        launch_flash_wmma<true>(q, k, v, rect_scratch.out_bf16);
        return rect_scratch.out_bf16;
    } else {
        if (!rect_scratch.out_fp32.data() ||
            rect_scratch.out_fp32.size(0) != nq ||
            rect_scratch.out_fp32.size(1) != int64_t(h) * d) {
            rect_scratch.out_fp32 = Tensor({nq, int64_t(h) * d}, DataType::FP32, Backend::CUDA);
        }
        launch_flash_wmma<false>(q, k, v, rect_scratch.out_fp32);
        return rect_scratch.out_fp32;
    }
}

} // namespace

void set_attention_backend(const char* b) {
    const std::string value(b);
    if (value != "tiled" && value != "flash-bf16" && value != "sage-int8")
        throw std::invalid_argument("attention backend must be tiled, flash-bf16 or sage-int8");
    enabled = (value == "flash-bf16" || value == "sage-int8");
    sage_enabled = (value == "sage-int8");
    calls = 0;
}

const char* attention_backend() {
    return sage_enabled ? "sage-int8" : enabled ? "flash-bf16" : "tiled";
}

uint64_t flash_attention_calls() { return calls; }

Tensor flash_attention_heads(const Tensor& q, const Tensor& k, const Tensor& v) {
    if (q.backend() != Backend::CUDA || q.dtype() != DataType::FP32 || q.ndim() != 3 ||
        q.shape() != k.shape() || q.shape() != v.shape() ||
        k.backend() != Backend::CUDA || v.backend() != Backend::CUDA ||
        k.dtype() != DataType::FP32 || v.dtype() != DataType::FP32 ||
        !q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous() ||
        q.size(0) < 1 || q.size(1) < 1 || (q.size(2) != 64 && q.size(2) != 128))
        throw std::invalid_argument("Invalid FlashAttention prepared QKV");
    flash_scratch.ensure_cast(static_cast<int>(q.size(0)), static_cast<int>(q.size(1)), static_cast<int>(q.size(2)));
    cast_qkv<<<(q.numel() + 255) / 256, 256>>>(
        static_cast<const float*>(q.data()),
        static_cast<const float*>(k.data()),
        static_cast<const float*>(v.data()),
        static_cast<uint16_t*>(flash_scratch.qb.data()),
        static_cast<uint16_t*>(flash_scratch.kb.data()),
        static_cast<uint16_t*>(flash_scratch.vb.data()),
        q.numel());
    check(hipGetLastError());
    return flash_attention_bf16_core(flash_scratch.qb, flash_scratch.kb, flash_scratch.vb);
}

Tensor flash_attention_heads_bf16(const Tensor& q, const Tensor& k, const Tensor& v) {
    if (q.backend() != Backend::CUDA || q.dtype() != DataType::BF16 || q.ndim() != 3 ||
        q.shape() != k.shape() || q.shape() != v.shape() ||
        k.backend() != Backend::CUDA || v.backend() != Backend::CUDA ||
        k.dtype() != DataType::BF16 || v.dtype() != DataType::BF16 ||
        !q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous() ||
        q.size(0) < 1 || q.size(1) < 1 || (q.size(2) != 64 && q.size(2) != 128))
        throw std::invalid_argument("Invalid BF16 FlashAttention prepared QKV");
    return flash_attention_bf16_core(q, k, v);
}

Tensor flash_attention_heads_bf16_out(const Tensor& q, const Tensor& k, const Tensor& v) {
    if (q.backend() != Backend::CUDA || q.dtype() != DataType::BF16 || q.ndim() != 3 ||
        q.shape() != k.shape() || q.shape() != v.shape() ||
        k.backend() != Backend::CUDA || v.backend() != Backend::CUDA ||
        k.dtype() != DataType::BF16 || v.dtype() != DataType::BF16 ||
        !q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous() ||
        q.size(0) < 1 || q.size(1) < 1 || (q.size(2) != 64 && q.size(2) != 128))
        throw std::invalid_argument("Invalid BF16 FlashAttention prepared QKV");
    const int h = static_cast<int>(q.size(0));
    const int t = static_cast<int>(q.size(1));
    const int d = static_cast<int>(q.size(2));
    if (!flash_scratch.out_bf16.data() ||
        flash_scratch.out_bf16.size(0) != t ||
        flash_scratch.out_bf16.size(1) != int64_t(h) * d) {
        flash_scratch.out_bf16 = Tensor({t, int64_t(h) * d}, DataType::BF16, Backend::CUDA);
    }
    launch_flash_wmma<true>(q, k, v, flash_scratch.out_bf16);
    return flash_scratch.out_bf16;
}

Tensor flash_attention_rect_bf16(const Tensor& q, const Tensor& k, const Tensor& v) {
    return rectangular_attention(q, k, v, DataType::FP32);
}

Tensor flash_attention_rect_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v, bool /*split_kv*/) {
    return rectangular_attention(q, k, v, DataType::BF16);
}

Tensor sage_attention_heads_bf16(const Tensor& q, const Tensor& k, const Tensor& v) {
    // On AMD gfx1151, route sage-int8 directly to our 0-spill BF16 WMMA FlashAttention.
    return flash_attention_heads_bf16(q, k, v);
}

Tensor sage_attention_rect_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v) {
    return rectangular_attention(q, k, v, DataType::BF16);
}

} // namespace h3::cuda
