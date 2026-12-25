#include "models/vidu_avatar.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace vidu::backbone {
namespace {
using BF16 = __nv_bfloat16;
using h3::Backend;
using h3::DataType;
constexpr int threads = 256;
constexpr int head_dim = 128;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int blocks_for(int64_t count) { return (count + threads - 1) / threads; }

__device__ __forceinline__ BF16 bf16_add(BF16 a, BF16 b) {
#if __CUDA_ARCH__ >= 800
    return __hadd(a, b);
#else
    return __float2bfloat16_rn(__bfloat162float(a) + __bfloat162float(b));
#endif
}

__device__ __forceinline__ BF16 bf16_mul(BF16 a, BF16 b) {
#if __CUDA_ARCH__ >= 800
    return __hmul(a, b);
#else
    return __float2bfloat16_rn(__bfloat162float(a) * __bfloat162float(b));
#endif
}

__device__ float warp_sum(float value) {
    for (int offset = 16; offset; offset /= 2) value += __shfl_xor_sync(0xffffffff, value, offset);
    return value;
}

__global__ void scale_norm(const BF16* __restrict__ input, const BF16* __restrict__ scale,
                           const BF16* __restrict__ residual, BF16* __restrict__ output, int width) {
    const int lane = threadIdx.x;
    const int64_t base = int64_t(blockIdx.x) * width;
    __shared__ float sums[threads / 32], factor;
    if (width == 4096) {
        float cached[16];
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float value = __bfloat162float(input[base + i * threads + lane]);
            cached[i] = value;
            sum += value * value;
        }
        sum = warp_sum(sum);
        if (lane % 32 == 0) sums[lane / 32] = sum;
        __syncthreads();
        if (lane < 32) {
            sum = warp_sum(lane < threads / 32 ? sums[lane] : 0.f);
            if (lane == 0) factor = rsqrtf(sum * (1.f / 4096.f) + 1e-6f);
        }
        __syncthreads();
        const float f = factor;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int channel = i * threads + lane;
            auto value = bf16_mul(__float2bfloat16_rn(cached[i] * f), scale[channel]);
            if (residual) value = bf16_add(residual[base + channel], value);
            output[base + channel] = value;
        }
        return;
    }
    float sum = 0;
    for (int channel = lane; channel < width; channel += threads) {
        const float value = __bfloat162float(input[base + channel]);
        sum += value * value;
    }
    sum = warp_sum(sum);
    if (lane % 32 == 0) sums[lane / 32] = sum;
    __syncthreads();
    if (lane < 32) {
        sum = warp_sum(lane < threads / 32 ? sums[lane] : 0.f);
        if (lane == 0) factor = rsqrtf(sum / width + 1e-6f);
    }
    __syncthreads();
    for (int channel = lane; channel < width; channel += threads) {
        auto value = bf16_mul(__float2bfloat16_rn(__bfloat162float(input[base + channel]) * factor), scale[channel]);
        if (residual) value = bf16_add(residual[base + channel], value);
        output[base + channel] = value;
    }
}

__global__ void unpack_normalize(const BF16* input, const BF16* qnorm, const BF16* knorm,
                                 BF16* query, BF16* key, BF16* value, int tokens, int heads) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp_id >= tokens * heads) return;
    const int lane = threadIdx.x % 32;
    const auto* source = input + int64_t(warp_id) * 3 * head_dim;
    const int64_t base = (int64_t(warp_id % heads) * tokens + warp_id / heads) * head_dim;
    float query_sum = 0, key_sum = 0;
    for (int channel = lane; channel < head_dim; channel += 32) {
        const float raw_query = __bfloat162float(source[channel]);
        const float raw_key = __bfloat162float(source[channel + head_dim]);
        query_sum += raw_query * raw_query;
        key_sum += raw_key * raw_key;
    }
    const float query_scale = rsqrtf(warp_sum(query_sum) / head_dim + 1e-6f);
    const float key_scale = rsqrtf(warp_sum(key_sum) / head_dim + 1e-6f);
    for (int channel = lane; channel < head_dim; channel += 32) {
        query[base + channel] = __float2bfloat16_rn(__bfloat162float(source[channel]) * query_scale *
                                                    __bfloat162float(qnorm[channel]));
        key[base + channel] = __float2bfloat16_rn(__bfloat162float(source[channel + head_dim]) * key_scale *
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
    float inverse_width = 1.f / 32;
    float position = float(token + start) * inverse_interpolation;
    if (grid.height) {
        if (pair < 16) {
            position = pinned ? 0.f : float(token / (grid.height * grid.width) + start);
        } else if (pair < 40) {
            local -= 16;
            inverse_width = 1.f / 48;
            position = float(token / grid.width % grid.height);
        } else {
            local -= 40;
            inverse_width = 1.f / 48;
            position = float(token % grid.width);
        }
    }
    const float angle = position * exp2f((-16.f * local) * inverse_width);
    phases[index] = make_float2(cosf(angle), sinf(angle));
    if (identities && pair == 0) identities[token] = identity;
}

__global__ void apply_rope(const BF16* input, const float2* phases, const unsigned char* ids, const BF16* identity,
                           BF16* output, int64_t count, int tokens, bool video) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int channel = index % head_dim, token = index / head_dim % tokens;
    auto value = input[index];
    if (video || channel < 32) {
        const int band = channel < 32 ? 0 : channel < 80 ? 32 : 80;
        const int half = band ? 24 : 16, local = channel - band;
        const bool first = local < half;
        const float2 phase = phases[token * (video ? 64 : 16) + band / 2 + local % half];
        const float alternate = __bfloat162float(input[index + (first ? half : -half)]);
        value = __float2bfloat16_rn(__bfloat162float(value) * phase.x + alternate * (first ? -phase.y : phase.y));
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
    // 1 warp per (token, head); 8 warps per block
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
        const BF16 qn = __float2bfloat16_rn(sq[warp_in_block][c] * qscale * __bfloat162float(qnorm[c]));
        const BF16 kn = __float2bfloat16_rn(sk[warp_in_block][c] * kscale * __bfloat162float(knorm[c]));
        sq[warp_in_block][c] = __bfloat162float(qn);
        sk[warp_in_block][c] = __bfloat162float(kn);
        if (saved_k) saved_k[q_base + c] = kn;
        const BF16 vv = source[c + 2 * head_dim];
        dst_v[kv_base + c] = vv;
        if (saved_v) saved_v[q_base + c] = vv;
    }
    __syncwarp();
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
        BF16 qv = __float2bfloat16_rn(sq[warp_in_block][c] * phase.x + sq[warp_in_block][partner] * s);
        BF16 kv = __float2bfloat16_rn(sk[warp_in_block][c] * phase.x + sk[warp_in_block][partner] * s);
        if (identity) {
            const BF16 idv = identity[id_row * head_dim + c];
            qv = bf16_add(qv, idv);
            kv = bf16_add(kv, idv);
        }
        out_q[q_base + c] = qv;
        dst_k[kv_base + c] = kv;
    }
}

__global__ void build_segment_rope(float2* phases, int segment_id) {
    const int pair = threadIdx.x;
    if (pair >= 64) return;
    // temporal_rotary(start=segment_id, length=1, dim=128, mode="pow", dtype=bf16)
    // angle = segment_id * 256^(-2*pair/128) = segment_id * exp2(-16*pair/128)
    const float angle = float(segment_id) * exp2f((-16.f * pair) * (1.f / 128.f));
    const float c = __bfloat162float(__float2bfloat16_rn(cosf(angle)));
    const float s = __bfloat162float(__float2bfloat16_rn(sinf(angle)));
    phases[pair] = make_float2(c, s);
}

__global__ void apply_segment_rope_lp(const BF16* input, const float2* phases, BF16* output, int64_t count) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int channel = index % head_dim;
    const bool first = channel < 64;
    const int pair = first ? channel : (channel - 64);
    const int64_t partner = index + (first ? 64 : -64);
    const float own = __bfloat162float(input[index]);
    const float other = __bfloat162float(input[partner]);
    const float signed_other = first ? -other : other;
    const float2 phase = phases[pair];
    // low_precision=True: both products and sum round to BF16
    const BF16 ct = __float2bfloat16_rn(own * phase.x);
    const BF16 st = __float2bfloat16_rn(signed_other * phase.y);
    output[index] = bf16_add(ct, st);
}

__global__ void update(float* state, const BF16* velocity, int64_t count, float delta) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    state[index] += __bfloat162float(__float2bfloat16_rn(__bfloat162float(velocity[index]) * delta));
}

__global__ void update_fp32(float* state, const BF16* velocity, int64_t count, float delta) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    state[index] += __bfloat162float(velocity[index]) * delta;
}
}

Tensor scaled_rms(const Tensor& input, const Tensor& scale, const Tensor& residual) {
    Tensor output(input.shape(), DataType::BF16, Backend::CUDA);
    scale_norm<<<input.size(0), threads>>>(static_cast<const BF16*>(input.data()), static_cast<const BF16*>(scale.data()),
        static_cast<const BF16*>(residual.data()), static_cast<BF16*>(output.data()), input.size(1));
    check(cudaGetLastError());
    return output;
}

QKV unpack_qkv(const Tensor& input, const Tensor& qnorm, const Tensor& knorm) {
    const int tokens = input.size(0), heads = input.size(1) / (3 * head_dim);
    const std::vector<int64_t> shape{heads, tokens, head_dim};
    QKV output{Tensor(shape, DataType::BF16, Backend::CUDA), {Tensor(shape, DataType::BF16, Backend::CUDA),
        Tensor(shape, DataType::BF16, Backend::CUDA)}};
    unpack_normalize<<<blocks_for(int64_t(tokens) * heads * 32), threads>>>(static_cast<const BF16*>(input.data()),
        static_cast<const BF16*>(qnorm.data()), static_cast<const BF16*>(knorm.data()),
        static_cast<BF16*>(output.query.data()), static_cast<BF16*>(output.kv.key.data()),
        static_cast<BF16*>(output.kv.value.data()), tokens, heads);
    check(cudaGetLastError());
    return output;
}

Tensor unpack_rotate_qkv_into(const Tensor& packed, const Tensor& qnorm, const Tensor& knorm,
                              const Rope& rope, const Tensor& identity,
                              Tensor& dst_key, Tensor& dst_value, int offset, KV* saved_unrotated) {
    const int tokens = packed.size(0), heads = packed.size(1) / (3 * head_dim);
    const std::vector<int64_t> shape{heads, tokens, head_dim};
    Tensor query(shape, DataType::BF16, Backend::CUDA);
    BF16* saved_k = nullptr;
    BF16* saved_v = nullptr;
    if (saved_unrotated) {
        saved_unrotated->key = Tensor(shape, DataType::BF16, Backend::CUDA);
        saved_unrotated->value = Tensor(shape, DataType::BF16, Backend::CUDA);
        saved_k = static_cast<BF16*>(saved_unrotated->key.data());
        saved_v = static_cast<BF16*>(saved_unrotated->value.data());
    }
    unpack_rotate_into_kernel<<<blocks_for(int64_t(tokens) * heads * 32), threads>>>(
        static_cast<const BF16*>(packed.data()), static_cast<const BF16*>(qnorm.data()),
        static_cast<const BF16*>(knorm.data()), static_cast<const float2*>(rope.phases.data()),
        static_cast<const unsigned char*>(rope.identity_ids.data()), static_cast<const BF16*>(identity.data()),
        static_cast<BF16*>(query.data()), static_cast<BF16*>(dst_key.data()), static_cast<BF16*>(dst_value.data()),
        saved_k, saved_v, tokens, heads, dst_key.size(1), offset);
    check(cudaGetLastError());
    return query;
}

Rope video_rope(const std::vector<Grid>& grids, int start, bool pinned) {
    int tokens = 0;
    for (const auto& grid : grids) tokens += grid.frames * grid.height * grid.width;
    Rope output{Tensor({tokens, 64, 2}, DataType::FP32, Backend::CUDA), {}, true};
    if (pinned) output.identity_ids = Tensor({tokens}, DataType::UINT8, Backend::CUDA);
    int offset = 0, identity = 1;
    for (const auto& grid : grids) {
        const int size = grid.frames * grid.height * grid.width;
        auto* ids = pinned ? static_cast<unsigned char*>(output.identity_ids.data()) + offset : nullptr;
        build_rope<<<blocks_for(int64_t(size) * 64), threads>>>(static_cast<float2*>(output.phases.data()) + offset * 64,
            ids, size, grid, start, 1.f, identity++, pinned);
        check(cudaGetLastError());
        offset += size;
        start += grid.frames;
    }
    return output;
}

Rope audio_rope(int tokens, int start, float inverse_interpolation) {
    Rope output{Tensor({tokens, 16, 2}, DataType::FP32, Backend::CUDA), {}, false};
    build_rope<<<blocks_for(int64_t(tokens) * 16), threads>>>(static_cast<float2*>(output.phases.data()), nullptr,
        tokens, Grid{0, 0, 0}, start, inverse_interpolation, 0, false);
    check(cudaGetLastError());
    return output;
}

Rope segment_rope(int segment_id) {
    Rope output{Tensor({1, 64, 2}, DataType::FP32, Backend::CUDA), {}, true};
    build_segment_rope<<<1, 64>>>(static_cast<float2*>(output.phases.data()), segment_id);
    check(cudaGetLastError());
    return output;
}

Tensor rotate(const Tensor& input, const Rope& rope, const Tensor& identity) {
    Tensor output(input.shape(), DataType::BF16, Backend::CUDA);
    apply_rope<<<blocks_for(input.numel()), threads>>>(static_cast<const BF16*>(input.data()),
        static_cast<const float2*>(rope.phases.data()), static_cast<const unsigned char*>(rope.identity_ids.data()),
        static_cast<const BF16*>(identity.data()), static_cast<BF16*>(output.data()), input.numel(), input.size(1), rope.video);
    check(cudaGetLastError());
    return output;
}

Tensor rotate_low_precision(const Tensor& input, const Rope& segment) {
    Tensor output(input.shape(), DataType::BF16, Backend::CUDA);
    apply_segment_rope_lp<<<blocks_for(input.numel()), threads>>>(static_cast<const BF16*>(input.data()),
        static_cast<const float2*>(segment.phases.data()), static_cast<BF16*>(output.data()), input.numel());
    check(cudaGetLastError());
    return output;
}

Tensor join_heads(const std::vector<const Tensor*>& parts) {
    if (parts.size() == 1) return *parts.front();
    int64_t length = 0;
    for (const auto* part : parts) length += part->size(1);
    const auto heads = parts.front()->size(0);
    Tensor output({heads, length, head_dim}, DataType::BF16, Backend::CUDA);
    size_t offset = 0;
    const size_t pitch = length * head_dim * sizeof(BF16);
    for (const auto* part : parts) {
        const size_t bytes = part->size(1) * head_dim * sizeof(BF16);
        check(cudaMemcpy2DAsync(static_cast<char*>(output.data()) + offset, pitch, part->data(), bytes,
                               bytes, heads, cudaMemcpyDeviceToDevice));
        offset += bytes;
    }
    return output;
}

void euler(Tensor& state, const Tensor& velocity, float delta) {
    update<<<blocks_for(state.numel()), threads>>>(static_cast<float*>(state.data()),
        static_cast<const BF16*>(velocity.data()), state.numel(), delta);
    check(cudaGetLastError());
}

void euler_fp32(Tensor& state, const Tensor& velocity_bf16, float delta) {
    update_fp32<<<blocks_for(state.numel()), threads>>>(static_cast<float*>(state.data()),
        static_cast<const BF16*>(velocity_bf16.data()), state.numel(), delta);
    check(cudaGetLastError());
}
}
