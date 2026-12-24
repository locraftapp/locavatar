#include "models/vidu_avatar.h"
#include "core/hip_runtime_ctx.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <stdexcept>

namespace vidu::backbone {
namespace {
using BF16 = __hip_bfloat16;
using h3::Backend;
using h3::DataType;
constexpr int threads = 256;
constexpr int head_dim = 128;

inline void check(hipError_t status) {
    h3::hip_check(status, "vidu_backbone");
}

inline int blocks_for(int64_t count) { return static_cast<int>((count + threads - 1) / threads); }

__device__ __forceinline__ BF16 bf16_add(BF16 a, BF16 b) {
    return __float2bfloat16(__bfloat162float(a) + __bfloat162float(b));
}

__device__ __forceinline__ BF16 bf16_mul(BF16 a, BF16 b) {
    return __float2bfloat16(__bfloat162float(a) * __bfloat162float(b));
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset; offset /= 2) value += __shfl_xor(value, offset, 32);
    return value;
}

__global__ void scale_norm(const BF16* __restrict__ input, const BF16* __restrict__ scale,
                           const BF16* __restrict__ residual, BF16* __restrict__ output, int width) {
    const int lane = threadIdx.x;
    const int64_t base = int64_t(blockIdx.x) * width;
    __shared__ float sums[threads / 32], factor;
    if (width == 4096) {
        const auto* in_u4 = reinterpret_cast<const uint4*>(input + base);
        auto* out_u4 = reinterpret_cast<uint4*>(output + base);
        const auto* res_u4 = residual ? reinterpret_cast<const uint4*>(residual + base) : nullptr;
        const auto* sc_u4 = reinterpret_cast<const uint4*>(scale);
        uint4 v0 = in_u4[lane], v1 = in_u4[lane + 256];
        const BF16* p0 = reinterpret_cast<const BF16*>(&v0);
        const BF16* p1 = reinterpret_cast<const BF16*>(&v1);
        float c0[8], c1[8];
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c0[i] = __bfloat162float(p0[i]);
            c1[i] = __bfloat162float(p1[i]);
            sum += c0[i] * c0[i] + c1[i] * c1[i];
        }
        sum = warp_sum(sum);
        if ((lane & 31) == 0) sums[lane >> 5] = sum;
        __syncthreads();
        if (lane < 32) {
            sum = warp_sum(lane < threads / 32 ? sums[lane] : 0.f);
            if (lane == 0) factor = rsqrtf(sum * (1.f / 4096.f) + 1e-6f);
        }
        __syncthreads();
        const float f = factor;
        uint4 s0 = sc_u4[lane], s1 = sc_u4[lane + 256];
        const BF16* sp0 = reinterpret_cast<const BF16*>(&s0);
        const BF16* sp1 = reinterpret_cast<const BF16*>(&s1);
        uint4 r0{}, r1{};
        if (res_u4) { r0 = res_u4[lane]; r1 = res_u4[lane + 256]; }
        const BF16* rp0 = reinterpret_cast<const BF16*>(&r0);
        const BF16* rp1 = reinterpret_cast<const BF16*>(&r1);
        BF16 o0[8], o1[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            auto b0 = bf16_mul(__float2bfloat16(c0[i] * f), sp0[i]);
            auto b1 = bf16_mul(__float2bfloat16(c1[i] * f), sp1[i]);
            o0[i] = res_u4 ? bf16_add(rp0[i], b0) : b0;
            o1[i] = res_u4 ? bf16_add(rp1[i], b1) : b1;
        }
        out_u4[lane]       = *reinterpret_cast<const uint4*>(o0);
        out_u4[lane + 256] = *reinterpret_cast<const uint4*>(o1);
        return;
    }
    float sum = 0.f;
    for (int channel = lane; channel < width; channel += threads) {
        const float value = __bfloat162float(input[base + channel]);
        sum += value * value;
    }
    sum = warp_sum(sum);
    if ((lane & 31) == 0) sums[lane >> 5] = sum;
    __syncthreads();
    if (lane < 32) {
        sum = warp_sum(lane < threads / 32 ? sums[lane] : 0.f);
        if (lane == 0) factor = rsqrtf(sum / width + 1e-6f);
    }
    __syncthreads();
    for (int channel = lane; channel < width; channel += threads) {
        auto value = bf16_mul(__float2bfloat16(__bfloat162float(input[base + channel]) * factor), scale[channel]);
        if (residual) value = bf16_add(residual[base + channel], value);
        output[base + channel] = value;
    }
}

__global__ void unpack_normalize(const BF16* input, const BF16* qnorm, const BF16* knorm,
                                 BF16* query, BF16* key, BF16* value, int tokens, int heads) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp_id >= tokens * heads) return;
    const int lane = threadIdx.x & 31;
    const auto* source = input + int64_t(warp_id) * 3 * head_dim;
    const int64_t base = (int64_t(warp_id % heads) * tokens + warp_id / heads) * head_dim;
    float query_sum = 0.f, key_sum = 0.f;
    for (int channel = lane; channel < head_dim; channel += 32) {
        const float raw_query = __bfloat162float(source[channel]);
        const float raw_key = __bfloat162float(source[channel + head_dim]);
        query_sum += raw_query * raw_query;
        key_sum += raw_key * raw_key;
    }
    const float query_scale = rsqrtf(warp_sum(query_sum) / head_dim + 1e-6f);
    const float key_scale = rsqrtf(warp_sum(key_sum) / head_dim + 1e-6f);
    for (int channel = lane; channel < head_dim; channel += 32) {
        query[base + channel] = __float2bfloat16(__bfloat162float(source[channel]) * query_scale *
                                                  __bfloat162float(qnorm[channel]));
        key[base + channel] = __float2bfloat16(__bfloat162float(source[channel + head_dim]) * key_scale *
                                                __bfloat162float(knorm[channel]));
        value[base + channel] = source[channel + 2 * head_dim];
    }
}

__global__ void build_rope(float2* phases, unsigned char* identities, int tokens, Grid grid, int start,
                           float inverse_interpolation, int identity, bool pinned) {
    const int table_width = grid.height ? 64 : 16;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * table_width) return;
    const int token = index / table_width, pair = index % table_width;
    int local = pair;
    float inverse_width = 1.f / 32.f;
    float position = float(token + start) * inverse_interpolation;
    if (grid.height) {
        if (pair < 16) {
            position = pinned ? 0.f : float(token / (grid.height * grid.width) + start);
        } else if (pair < 40) {
            local -= 16;
            inverse_width = 1.f / 48.f;
            position = float(token / grid.width % grid.height);
        } else {
            local -= 40;
            inverse_width = 1.f / 48.f;
            position = float(token % grid.width);
        }
    }
    const float angle = position * exp2f((-16.f * local) * inverse_width);
    phases[index] = make_float2(cosf(angle), sinf(angle));
    if (identities && pair == 0) identities[token] = static_cast<unsigned char>(identity);
}

__global__ void apply_rope(const BF16* input, const float2* phases, const unsigned char* ids, const BF16* identity,
                           BF16* output, int64_t count, int tokens, bool video) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int channel = static_cast<int>(index % head_dim);
    const int token = static_cast<int>((index / head_dim) % tokens);
    auto value = input[index];
    if (video || channel < 32) {
        const int band = channel < 32 ? 0 : channel < 80 ? 32 : 80;
        const int half = band ? 24 : 16, local = channel - band;
        const bool first = local < half;
        const float2 phase = phases[token * (video ? 64 : 16) + band / 2 + local % half];
        const float alternate = __bfloat162float(input[index + (first ? half : -half)]);
        value = __float2bfloat16(__bfloat162float(value) * phase.x + alternate * (first ? -phase.y : phase.y));
    }
    if (identity) value = bf16_add(value, identity[(ids ? ids[token] : 0) * head_dim + channel]);
    output[index] = value;
}

__global__ void unpack_rotate_into_kernel(const BF16* __restrict__ input, const BF16* __restrict__ qnorm,
                                          const BF16* __restrict__ knorm, const float2* __restrict__ phases,
                                          const unsigned char* __restrict__ ids, const BF16* __restrict__ identity,
                                          BF16* __restrict__ out_q, BF16* __restrict__ dst_k, BF16* __restrict__ dst_v,
                                          BF16* __restrict__ saved_k, BF16* __restrict__ saved_v,
                                          int tokens, int heads, int total_k, int offset) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (warp_id >= tokens * heads) return;
    const int head = warp_id % heads;
    const int token = warp_id / heads;
    const auto* source = input + int64_t(warp_id) * 3 * head_dim;
    __shared__ float sq[threads / 32][head_dim];
    __shared__ float sk[threads / 32][head_dim];
    float qsum = 0.f, ksum = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = i * 32 + lane;
        const float rq = __bfloat162float(source[c]);
        const float rk = __bfloat162float(source[c + head_dim]);
        sq[warp_in_block][c] = rq;
        sk[warp_in_block][c] = rk;
        qsum += rq * rq;
        ksum += rk * rk;
    }
    const float qscale = rsqrtf(warp_sum(qsum) * (1.f / 128.f) + 1e-6f);
    const float kscale = rsqrtf(warp_sum(ksum) * (1.f / 128.f) + 1e-6f);
    const int64_t q_base = (int64_t(head) * tokens + token) * head_dim;
    const int64_t kv_base = (int64_t(head) * total_k + offset + token) * head_dim;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = i * 32 + lane;
        const BF16 qn = __float2bfloat16(sq[warp_in_block][c] * qscale * __bfloat162float(qnorm[c]));
        const BF16 kn = __float2bfloat16(sk[warp_in_block][c] * kscale * __bfloat162float(knorm[c]));
        sq[warp_in_block][c] = __bfloat162float(qn);
        sk[warp_in_block][c] = __bfloat162float(kn);
        if (saved_k) saved_k[q_base + c] = kn;
        const BF16 vv = source[c + 2 * head_dim];
        dst_v[kv_base + c] = vv;
        if (saved_v) saved_v[q_base + c] = vv;
    }
    __builtin_amdgcn_wave_barrier();
    const int id_row = ids ? ids[token] : 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = i * 32 + lane;
        const int band = c < 32 ? 0 : c < 80 ? 32 : 80;
        const int half = band ? 24 : 16;
        const int local = c - band;
        const bool first = local < half;
        const int partner = c + (first ? half : -half);
        const float2 phase = phases[token * 64 + band / 2 + local % half];
        const float s = first ? -phase.y : phase.y;
        BF16 qv = __float2bfloat16(sq[warp_in_block][c] * phase.x + sq[warp_in_block][partner] * s);
        BF16 kv = __float2bfloat16(sk[warp_in_block][c] * phase.x + sk[warp_in_block][partner] * s);
        if (identity) {
            const BF16 idv = identity[id_row * head_dim + c];
            qv = bf16_add(qv, idv);
            kv = bf16_add(kv, idv);
        }
        out_q[q_base + c] = qv;
        dst_k[kv_base + c] = kv;
    }
}

__global__ void copy_heads_2d_vec8_kernel(uint4* __restrict__ dst, int dst_stride_vec, int dst_off_vec,
                                          const uint4* __restrict__ src, int src_vec, int heads) {
    const int64_t total = int64_t(heads) * src_vec;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int h = static_cast<int>(idx / src_vec);
    const int v = static_cast<int>(idx % src_vec);
    dst[int64_t(h) * dst_stride_vec + dst_off_vec + v] = src[idx];
}

__global__ void update(float* state, const BF16* velocity, int64_t count, float delta) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    state[index] += __bfloat162float(__float2bfloat16(__bfloat162float(velocity[index]) * delta));
}
} // namespace

Tensor scaled_rms(const Tensor& input, const Tensor& scale, const Tensor& residual) {
    Tensor output(input.shape(), DataType::BF16, Backend::HIP);
    scale_norm<<<static_cast<int>(input.size(0)), threads>>>(
        static_cast<const BF16*>(input.data()), static_cast<const BF16*>(scale.data()),
        static_cast<const BF16*>(residual.data()), static_cast<BF16*>(output.data()),
        static_cast<int>(input.size(1)));
    check(hipGetLastError());
    return output;
}

QKV unpack_qkv(const Tensor& input, const Tensor& qnorm, const Tensor& knorm) {
    const int tokens = static_cast<int>(input.size(0));
    const int heads = static_cast<int>(input.size(1) / (3 * head_dim));
    const std::vector<int64_t> shape{heads, tokens, head_dim};
    QKV output{Tensor(shape, DataType::BF16, Backend::HIP),
               {Tensor(shape, DataType::BF16, Backend::HIP), Tensor(shape, DataType::BF16, Backend::HIP)}};
    unpack_normalize<<<blocks_for(int64_t(tokens) * heads * 32), threads>>>(
        static_cast<const BF16*>(input.data()),
        static_cast<const BF16*>(qnorm.data()), static_cast<const BF16*>(knorm.data()),
        static_cast<BF16*>(output.query.data()), static_cast<BF16*>(output.kv.key.data()),
        static_cast<BF16*>(output.kv.value.data()), tokens, heads);
    check(hipGetLastError());
    return output;
}

Tensor unpack_rotate_qkv_into(const Tensor& packed, const Tensor& qnorm, const Tensor& knorm,
                              const Rope& rope, const Tensor& identity,
                              Tensor& dst_key, Tensor& dst_value, int offset, KV* saved_unrotated) {
    const int tokens = static_cast<int>(packed.size(0));
    const int heads = static_cast<int>(packed.size(1) / (3 * head_dim));
    const std::vector<int64_t> shape{heads, tokens, head_dim};
    Tensor query(shape, DataType::BF16, Backend::HIP);
    BF16* saved_k = nullptr;
    BF16* saved_v = nullptr;
    if (saved_unrotated) {
        saved_unrotated->key = Tensor(shape, DataType::BF16, Backend::HIP);
        saved_unrotated->value = Tensor(shape, DataType::BF16, Backend::HIP);
        saved_k = static_cast<BF16*>(saved_unrotated->key.data());
        saved_v = static_cast<BF16*>(saved_unrotated->value.data());
    }
    unpack_rotate_into_kernel<<<blocks_for(int64_t(tokens) * heads * 32), threads>>>(
        static_cast<const BF16*>(packed.data()), static_cast<const BF16*>(qnorm.data()),
        static_cast<const BF16*>(knorm.data()), static_cast<const float2*>(rope.phases.data()),
        static_cast<const unsigned char*>(rope.identity_ids.data()), static_cast<const BF16*>(identity.data()),
        static_cast<BF16*>(query.data()), static_cast<BF16*>(dst_key.data()), static_cast<BF16*>(dst_value.data()),
        saved_k, saved_v, tokens, heads, static_cast<int>(dst_key.size(1)), offset);
    check(hipGetLastError());
    return query;
}

Rope video_rope(const std::vector<Grid>& grids, int start, bool pinned) {
    int tokens = 0;
    for (const auto& grid : grids) tokens += grid.frames * grid.height * grid.width;
    Rope output{Tensor({tokens, 64, 2}, DataType::FP32, Backend::HIP), {}, true};
    if (pinned) output.identity_ids = Tensor({tokens}, DataType::UINT8, Backend::HIP);
    int offset = 0, identity = 1;
    for (const auto& grid : grids) {
        const int size = grid.frames * grid.height * grid.width;
        auto* ids = pinned ? static_cast<unsigned char*>(output.identity_ids.data()) + offset : nullptr;
        build_rope<<<blocks_for(int64_t(size) * 64), threads>>>(
            static_cast<float2*>(output.phases.data()) + offset * 64,
            ids, size, grid, start, 1.f, identity++, pinned);
        check(hipGetLastError());
        offset += size;
        start += grid.frames;
    }
    return output;
}

Rope audio_rope(int tokens, int start, float inverse_interpolation) {
    Rope output{Tensor({tokens, 16, 2}, DataType::FP32, Backend::HIP), {}, false};
    build_rope<<<blocks_for(int64_t(tokens) * 16), threads>>>(
        static_cast<float2*>(output.phases.data()), nullptr,
        tokens, Grid{0, 0, 0}, start, inverse_interpolation, 0, false);
    check(hipGetLastError());
    return output;
}

Tensor rotate(const Tensor& input, const Rope& rope, const Tensor& identity) {
    Tensor output(input.shape(), DataType::BF16, Backend::HIP);
    apply_rope<<<blocks_for(input.numel()), threads>>>(
        static_cast<const BF16*>(input.data()),
        static_cast<const float2*>(rope.phases.data()),
        static_cast<const unsigned char*>(rope.identity_ids.data()),
        static_cast<const BF16*>(identity.data()),
        static_cast<BF16*>(output.data()),
        input.numel(), static_cast<int>(input.size(1)), rope.video);
    check(hipGetLastError());
    return output;
}

void copy_heads_2d_bf16(void* dst, int dst_stride_tokens, int dst_offset_tokens,
                        const void* src, int src_tokens, int heads) {
    // head_dim == 128 BF16 == 16 uint4 vectors per token
    constexpr int vec_per_tok = head_dim / 8;
    const int src_vec = src_tokens * vec_per_tok;
    const int64_t total = int64_t(heads) * src_vec;
    if (total <= 0) return;
    copy_heads_2d_vec8_kernel<<<blocks_for(total), threads>>>(
        static_cast<uint4*>(dst), dst_stride_tokens * vec_per_tok, dst_offset_tokens * vec_per_tok,
        static_cast<const uint4*>(src), src_vec, heads);
    check(hipGetLastError());
}

Tensor join_heads(const std::vector<const Tensor*>& parts) {
    if (parts.size() == 1) return *parts.front();
    int64_t length = 0;
    for (const auto* part : parts) length += part->size(1);
    const int heads = static_cast<int>(parts.front()->size(0));
    Tensor output({heads, length, head_dim}, DataType::BF16, Backend::HIP);
    int offset = 0;
    for (const auto* part : parts) {
        const int tok = static_cast<int>(part->size(1));
        copy_heads_2d_bf16(output.data(), static_cast<int>(length), offset, part->data(), tok, heads);
        offset += tok;
    }
    return output;
}

void euler(Tensor& state, const Tensor& velocity, float delta) {
    update<<<blocks_for(state.numel()), threads>>>(
        static_cast<float*>(state.data()),
        static_cast<const BF16*>(velocity.data()), state.numel(), delta);
    check(hipGetLastError());
}

} // namespace vidu::backbone
