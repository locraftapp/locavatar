#include "models/vidu_avatar.h"
#include "core/hip_runtime_ctx.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <stdexcept>

namespace vidu::kernels {
using h3::Backend;
using h3::DataType;
using BF16 = __hip_bfloat16;

namespace {
constexpr int threads = 256;

inline void check_launch() {
    h3::hip_check(hipGetLastError(), "vidu_refiner");
}

inline int blocks_for(int64_t count) { return static_cast<int>((count + threads - 1) / threads); }

__device__ uint4 philox(uint64_t seed, uint32_t sequence, uint32_t iteration) {
    uint4 counter = make_uint4(iteration, 0, sequence, 0);
    uint32_t key_low = static_cast<uint32_t>(seed);
    uint32_t key_high = static_cast<uint32_t>(seed >> 32);
    for (int round = 0; round < 10; ++round) {
        constexpr uint32_t mul_low = 0xd2511f53u, mul_high = 0xcd9e8d57u;
        counter = make_uint4(__umulhi(counter.z, mul_high) ^ counter.y ^ key_low, counter.z * mul_high,
                             __umulhi(counter.x, mul_low) ^ counter.w ^ key_high, counter.x * mul_low);
        key_low += 0x9e3779b9u;
        key_high += 0xbb67ae85u;
    }
    return counter;
}

__device__ float2 normal_pair(uint32_t radial, uint32_t angular) {
    constexpr float uniform_scale = 0x1p-32f;
    constexpr float angle_scale = 6.2831855f * uniform_scale;
    const float radius = sqrtf(-2.0f * logf(fmaf(float(radial), uniform_scale, uniform_scale / 2.f)));
    const float angle = fmaf(float(angular), angle_scale, angle_scale / 2.f);
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    return make_float2(radius * sine, radius * cosine);
}

__global__ void mix_noise(float* state, int pixels, int count, int frames, int frame, uint64_t seed) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int base = index, iteration = 0; base < count; base += 4 * stride, ++iteration) {
        const uint4 values = philox(seed, index, iteration);
        const float2 first = normal_pair(values.x, values.y), second = normal_pair(values.z, values.w);
        const float samples[] = {first.x, first.y, second.x, second.y};
        for (int lane = 0; lane < 4; ++lane) {
            const int at = base + lane * stride;
            if (at >= count) break;
            const int destination = (at / pixels * frames + frame) * pixels + at % pixels;
            state[destination] = 0.5f * state[destination] + 0.5f * samples[lane];
        }
    }
}

__global__ void euler_step(float* state, const float* velocity, int64_t count, int pixels, int frames) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count && (index / pixels) % frames != 0) state[index] -= 0.5f * velocity[index];
}

__device__ __forceinline__ float silu_value(float value) { return value / (1.f + expf(-value)); }

__global__ void silu_kernel(const BF16* input, BF16* output, int64_t count) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) output[index] = __float2bfloat16(silu_value(__bfloat162float(input[index])));
}

__global__ void modulate(const BF16* input, float* output, int64_t count, int hidden, bool gated) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    float value = __bfloat162float(input[index]);
    if (gated && ((index / hidden) % 2)) value = __bfloat162float(__float2bfloat16(tanhf(value)));
    else value += 1.f;
    output[index] = value;
}

__device__ __forceinline__ BF16 bf16_add(BF16 a, BF16 b) {
    return __float2bfloat16(__bfloat162float(a) + __bfloat162float(b));
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset; offset /= 2)
        value += __shfl_xor(value, offset, 32);
    return value;
}

template<bool Scaled>
__global__ void rms_kernel(const BF16* __restrict__ input, const void* __restrict__ scale,
                           const BF16* __restrict__ residual, BF16* __restrict__ output,
                           int hidden, int prefix, int start) {
    __shared__ float sums[threads / 32], inverse;
    const int lane = threadIdx.x;
    const int64_t base = int64_t(blockIdx.x) * hidden;
    if (hidden == 4096) {
        const auto* in_u4 = reinterpret_cast<const uint4*>(input + base);
        auto* out_u4 = reinterpret_cast<uint4*>(output + base);
        const auto* res_u4 = residual ? reinterpret_cast<const uint4*>(residual + base) : nullptr;
        uint4 v0 = in_u4[lane];
        uint4 v1 = in_u4[lane + 256];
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
            if (lane == 0) inverse = rsqrtf(sum * (1.f / 4096.f) + 1e-6f);
        }
        __syncthreads();
        const float inv = inverse;
        const int row = (Scaled && prefix && int(blockIdx.x) + start >= prefix) ? 1 : 0;
        const float* fscale = Scaled ? static_cast<const float*>(scale) + row * 4096 : nullptr;
        const BF16* bscale = Scaled ? nullptr : static_cast<const BF16*>(scale);
        uint4 r0{}, r1{};
        if (res_u4) { r0 = res_u4[lane]; r1 = res_u4[lane + 256]; }
        const BF16* rp0 = reinterpret_cast<const BF16*>(&r0);
        const BF16* rp1 = reinterpret_cast<const BF16*>(&r1);
        BF16 o0[8], o1[8];
        const int ch0 = lane * 8, ch1 = (lane + 256) * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float sc0 = Scaled ? fscale[ch0 + i] : __bfloat162float(bscale[ch0 + i]);
            float sc1 = Scaled ? fscale[ch1 + i] : __bfloat162float(bscale[ch1 + i]);
            BF16 b0 = __float2bfloat16(c0[i] * inv * sc0);
            BF16 b1 = __float2bfloat16(c1[i] * inv * sc1);
            o0[i] = res_u4 ? bf16_add(rp0[i], b0) : b0;
            o1[i] = res_u4 ? bf16_add(rp1[i], b1) : b1;
        }
        out_u4[lane]       = *reinterpret_cast<const uint4*>(o0);
        out_u4[lane + 256] = *reinterpret_cast<const uint4*>(o1);
        return;
    }
    float sum = 0.f;
    for (int channel = lane; channel < hidden; channel += threads) {
        const float value = __bfloat162float(input[base + channel]);
        sum += value * value;
    }
    sum = warp_sum(sum);
    if ((lane & 31) == 0) sums[lane >> 5] = sum;
    __syncthreads();
    if (lane < 32) {
        sum = warp_sum(lane < threads / 32 ? sums[lane] : 0.f);
        if (lane == 0) inverse = rsqrtf(sum / hidden + 1e-6f);
    }
    __syncthreads();
    for (int channel = lane; channel < hidden; channel += threads) {
        float value = __bfloat162float(input[base + channel]) * inverse;
        if constexpr (Scaled) {
            const int row = prefix && int(blockIdx.x) + start >= prefix;
            value *= static_cast<const float*>(scale)[row * hidden + channel];
        } else {
            value *= __bfloat162float(static_cast<const BF16*>(scale)[channel]);
        }
        auto rounded = __float2bfloat16(value);
        if (residual) rounded = bf16_add(residual[base + channel], rounded);
        output[base + channel] = rounded;
    }
}

__global__ void swiglu_kernel(const BF16* input, BF16* output, int64_t count, int hidden) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        const int64_t at = index + (index / hidden) * hidden;
        output[index] = __float2bfloat16(silu_value(__bfloat162float(input[at])) * __bfloat162float(input[at + hidden]));
    }
}

__global__ void latent_to_tokens(const float* input, BF16* output, int64_t count, int channels, int grid) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) output[index] = __float2bfloat16(input[(index % channels) * grid + index / channels]);
}

__global__ void tokens_to_latent(const BF16* input, float* output, int64_t count, int channels, int grid) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) output[index] = __bfloat162float(input[(index % grid) * channels + index / grid]);
}

__global__ void cast_bf16(const float* input, BF16* output, int64_t count) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) output[index] = __float2bfloat16(input[index]);
}

__global__ void rope_phases(float* cosine, float* sine, int tokens, int height, int width, float interpolation) {
    const int table = height ? 64 : 16;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * table) return;
    const int token = index / table, pair = index % table;
    int band = 32, local = pair;
    float position = token * interpolation;
    if (height) {
        if (pair < 16) position = float(token / (height * width));
        else if (pair < 40) { band = 48; local -= 16; position = float(token / width % height); }
        else { band = 48; local -= 40; position = float(token % width); }
    }
    const float frequency = expf((-2.f * local) * (band == 32 ? 1.f / 32.f : 1.f / 48.f) * 5.545177444f);
    const float angle = position * frequency;
    cosine[index] = cosf(angle);
    sine[index] = sinf(angle);
}

__global__ void project_heads(const BF16* __restrict__ input, const BF16* __restrict__ qnorm,
                              const BF16* __restrict__ knorm, const float* __restrict__ cosine,
                              const float* __restrict__ sine, BF16* __restrict__ q, BF16* __restrict__ k,
                              BF16* __restrict__ v, int tokens, int heads, int total,
                              int offset, bool video) {
    const int warp_in_block = threadIdx.x >> 5;
    const int64_t index = int64_t(blockIdx.x) * (blockDim.x >> 5) + warp_in_block;
    if (index >= int64_t(tokens) * heads) return;
    const int head = static_cast<int>(index % heads);
    const int token = static_cast<int>(index / heads);
    const int lane = threadIdx.x & 31;
    const int table = video ? 64 : 16;
    const auto* source = input + index * 384;
    const int64_t base = (int64_t(head) * total + offset + token) * 128;
    __shared__ float sq[threads / 32][128];
    __shared__ float sk[threads / 32][128];
    float qsum = 0.f, ksum = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = i * 32 + lane;
        const float fq = __bfloat162float(source[c]);
        const float fk = __bfloat162float(source[c + 128]);
        sq[warp_in_block][c] = fq;
        sk[warp_in_block][c] = fk;
        qsum += fq * fq;
        ksum += fk * fk;
        v[base + c] = source[c + 256];
    }
    const float qi = rsqrtf(warp_sum(qsum) * (1.f / 128.f) + 1e-6f);
    const float ki = rsqrtf(warp_sum(ksum) * (1.f / 128.f) + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = i * 32 + lane;
        sq[warp_in_block][c] = (sq[warp_in_block][c] * qi) * __bfloat162float(qnorm[c]);
        sk[warp_in_block][c] = (sk[warp_in_block][c] * ki) * __bfloat162float(knorm[c]);
    }
    __builtin_amdgcn_wave_barrier();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int channel = i * 32 + lane;
        float qvalue = sq[warp_in_block][channel];
        float kvalue = sk[warp_in_block][channel];
        if (video || channel < 32) {
            const int start = !video || channel < 32 ? 0 : channel < 80 ? 32 : 80;
            const int half_width = start ? 24 : 16, local = channel - start;
            const bool first = local < half_width;
            const int partner = first ? channel + half_width : channel - half_width;
            const float qpartner = sq[warp_in_block][partner];
            const float kpartner = sk[warp_in_block][partner];
            const int phase = token * table + start / 2 + local % half_width;
            const float c = cosine[phase], s = first ? -sine[phase] : sine[phase];
            qvalue = qvalue * c + qpartner * s;
            kvalue = kvalue * c + kpartner * s;
        }
        q[base + channel] = __float2bfloat16(qvalue);
        k[base + channel] = __float2bfloat16(kvalue);
    }
}
} // namespace

Tensor silu(const Tensor& input) {
    Tensor output(input.shape(), DataType::BF16, Backend::HIP);
    silu_kernel<<<blocks_for(input.numel()), threads>>>(
        static_cast<const BF16*>(input.data()), static_cast<BF16*>(output.data()), input.numel());
    check_launch();
    return output;
}

Tensor modulation(const Tensor& input, bool gated) {
    Tensor output(input.shape(), DataType::FP32, Backend::HIP);
    modulate<<<blocks_for(input.numel()), threads>>>(
        static_cast<const BF16*>(input.data()), static_cast<float*>(output.data()),
        input.numel(), static_cast<int>(input.size(1) / (gated ? 4 : 1)), gated);
    check_launch();
    return output;
}

Tensor rms(const Tensor& input, const Tensor& scale, int prefix, const Tensor& residual, int start) {
    Tensor output(input.shape(), DataType::BF16, Backend::HIP);
    const auto* values = static_cast<const BF16*>(input.data());
    const auto* skip = static_cast<const BF16*>(residual.data());
    auto* target = static_cast<BF16*>(output.data());
    if (scale.dtype() == DataType::FP32)
        rms_kernel<true><<<static_cast<int>(input.size(0)), threads>>>(
            values, scale.data(), skip, target, static_cast<int>(input.size(1)), prefix, start);
    else
        rms_kernel<false><<<static_cast<int>(input.size(0)), threads>>>(
            values, scale.data(), skip, target, static_cast<int>(input.size(1)), prefix, start);
    check_launch();
    return output;
}

Tensor swiglu(const Tensor& input) {
    Tensor output({input.size(0), input.size(1) / 2}, DataType::BF16, Backend::HIP);
    swiglu_kernel<<<blocks_for(output.numel()), threads>>>(
        static_cast<const BF16*>(input.data()), static_cast<BF16*>(output.data()),
        output.numel(), static_cast<int>(output.size(1)));
    check_launch();
    return output;
}

Tensor tokens(const Tensor& input) {
    Tensor output({input.numel() / input.size(1), input.size(1)}, DataType::BF16, Backend::HIP);
    latent_to_tokens<<<blocks_for(input.numel()), threads>>>(
        static_cast<const float*>(input.data()), static_cast<BF16*>(output.data()),
        input.numel(), static_cast<int>(input.size(1)), static_cast<int>(output.size(0)));
    check_launch();
    return output;
}

Tensor latent(const Tensor& input, const std::vector<int64_t>& shape) {
    Tensor output(shape, DataType::FP32, Backend::HIP);
    tokens_to_latent<<<blocks_for(input.numel()), threads>>>(
        static_cast<const BF16*>(input.data()), static_cast<float*>(output.data()),
        output.numel(), static_cast<int>(input.size(1)), static_cast<int>(input.size(0)));
    check_launch();
    return output;
}

Tensor to_bf16(const Tensor& input) {
    Tensor output(input.shape(), DataType::BF16, Backend::HIP);
    cast_bf16<<<blocks_for(input.numel()), threads>>>(
        static_cast<const float*>(input.data()), static_cast<BF16*>(output.data()), output.numel());
    check_launch();
    return output;
}

std::pair<Tensor, Tensor> refiner_rope(int tokens, int height, int width, float inverse_interpolation) {
    const int table = height ? 64 : 16;
    Tensor cosine({tokens, table}, DataType::FP32, Backend::HIP), sine(cosine.shape(), DataType::FP32, Backend::HIP);
    rope_phases<<<blocks_for(cosine.numel()), threads>>>(
        static_cast<float*>(cosine.data()), static_cast<float*>(sine.data()),
        tokens, height, width, inverse_interpolation);
    check_launch();
    return {std::move(cosine), std::move(sine)};
}

void refiner_qkv(const Tensor& packed, const Tensor& qnorm, const Tensor& knorm, Tensor& q, Tensor& k, Tensor& v,
                 int offset, const std::pair<Tensor, Tensor>& rope) {
    const int tokens = static_cast<int>(packed.size(0)), heads = static_cast<int>(q.size(0));
    const auto& [cosine, sine] = rope;
    project_heads<<<(tokens * heads + 7) / 8, threads>>>(
        static_cast<const BF16*>(packed.data()),
        static_cast<const BF16*>(qnorm.data()), static_cast<const BF16*>(knorm.data()),
        static_cast<const float*>(cosine.data()), static_cast<const float*>(sine.data()),
        static_cast<BF16*>(q.data()), static_cast<BF16*>(k.data()), static_cast<BF16*>(v.data()),
        tokens, heads, static_cast<int>(q.size(1)), offset, cosine.size(1) == 64);
    check_launch();
}

void refiner_noise(Tensor& state, int frame, uint64_t seed) {
    int device = 0, sms = 40, threads_per_sm = 2048;
    h3::hip_check(hipGetDevice(&device), "refiner_noise getDevice");
    h3::hip_check(hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, device), "refiner_noise sm");
    h3::hip_check(hipDeviceGetAttribute(&threads_per_sm, hipDeviceAttributeMaxThreadsPerMultiProcessor, device), "refiner_noise tpsm");
    const int pixels = static_cast<int>(state.size(3) * state.size(4));
    const int count = static_cast<int>(state.size(1) * pixels);
    const int blocks = std::min(blocks_for(count), std::max(1, sms * (threads_per_sm / threads)));
    mix_noise<<<blocks, threads>>>(
        static_cast<float*>(state.data()), pixels, count, static_cast<int>(state.size(2)), frame, seed);
    check_launch();
}

void refiner_euler(Tensor& state, const Tensor& velocity) {
    euler_step<<<blocks_for(state.numel()), threads>>>(
        static_cast<float*>(state.data()), static_cast<const float*>(velocity.data()),
        state.numel(), static_cast<int>(state.size(3) * state.size(4)), static_cast<int>(state.size(2)));
    check_launch();
}

} // namespace vidu::kernels
