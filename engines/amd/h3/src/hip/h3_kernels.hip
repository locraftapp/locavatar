#include "hip/h3_kernels.h"
#include "hip/h3_nvfp4_gemm.h"
#include "hip/flash_attention.h"
#include "hip/kernels.h"
#include "hip/hip_compat.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::cuda {
namespace {

using h3::hip_dev::bf16_u16_to_f32;
using h3::hip_dev::f32_to_bf16_u16;
using h3::hip_dev::f32_to_fp8_e4m3;
using h3::hip_dev::fp8_e4m3_to_f32;

void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

void blas_check(hipblasStatus_t status) {
    if (status != HIPBLAS_STATUS_SUCCESS) throw std::runtime_error("H3 hipBLAS failure");
}

void finish() {
    check(hipGetLastError());
    if (std::string(linear_math_mode()) == "fp32") check(hipStreamSynchronize(nullptr));
}

__global__ void rms_kernel(const float* x, const float* weight, float* out, int width, float eps) {
    __shared__ float sums[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    float total = 0;
    for (int j = tid; j < width; j += blockDim.x) {
        const float v = x[int64_t(row) * width + j];
        total += v * v;
    }
    sums[tid] = total;
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sums[0] / width + eps);
    for (int j = tid; j < width; j += blockDim.x)
        out[int64_t(row) * width + j] = x[int64_t(row) * width + j] * inv * weight[j];
}

__global__ void rms_kernel_bf16(const float* __restrict__ x, const float* __restrict__ weight, uint16_t* __restrict__ out, int width, float eps) {
    __shared__ float sums[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    float total = 0;
    for (int j = tid; j < width; j += blockDim.x) {
        const float v = x[int64_t(row) * width + j];
        total += v * v;
    }
    sums[tid] = total;
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sums[0] / width + eps);
    for (int j = tid; j < width; j += blockDim.x)
        out[int64_t(row) * width + j] = f32_to_bf16_u16(x[int64_t(row) * width + j] * inv * weight[j]);
}

__global__ void rms_modulate_kernel(const float* x, const float* weight,
                                    const float* mods, const int* rows,
                                    float* out, int width, float eps,
                                    int offset, int vectors) {
    __shared__ float sums[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    float total = 0;
    for (int j = tid; j < width; j += blockDim.x) {
        const float v = x[int64_t(row) * width + j];
        total += v * v;
    }
    sums[tid] = total;
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sums[0] / width + eps);
    for (int j = tid; j < width; j += blockDim.x) {
        const int64_t i = int64_t(row) * width + j;
        const int64_t base = (int64_t(rows[row]) * vectors + offset) * width + j;
        const float normalized = x[i] * inv * weight[j];
        out[i] = normalized * (1.0f + mods[base + width]) + mods[base];
    }
}

__global__ void euler_kernel(float* state, const float* velocity, int64_t count, float delta) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    state[i] = state[i] + delta * velocity[i];
}

__global__ void modulate_kernel(const float* x, const float* branch, const float* mods, const int* rows,
                                float* out, int64_t count, int width, int offset, bool gate, int vectors) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t base = (int64_t(rows[i / width]) * vectors + offset) * width + i % width;
    out[i] = gate ? x[i] + branch[i] * mods[base] : x[i] * (1.0f + mods[base + width]) + mods[base];
}

__global__ void swiglu_kernel(const float* x, float* out, int64_t count, int inner, bool value_first) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t base = (i / inner) * 2 * inner + i % inner;
    const float gate = value_first ? x[base + inner] : x[base];
    const float value = value_first ? x[base] : x[base + inner];
    out[i] = (gate / (1.0f + expf(-gate))) * value;
}

__global__ void swiglu_bf16_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ out, int64_t count, int inner, bool value_first) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t base = (i / inner) * 2 * inner + i % inner;
    const float gate = bf16_u16_to_f32(value_first ? x[base + inner] : x[base]);
    const float value = bf16_u16_to_f32(value_first ? x[base] : x[base + inner]);
    out[i] = f32_to_bf16_u16((gate / (1.0f + expf(-gate))) * value);
}

__global__ void prepare_qkv_bf16_in_kernel(const uint16_t* __restrict__ qkv, const float* __restrict__ qn,
                                           const float* __restrict__ kn, const float* __restrict__ inv,
                                           const float* __restrict__ positions,
                                           uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
                                           int tokens, int head_count, int head_dim, int frequencies, bool per_head) {
    __shared__ float q_values[128], k_values[128], qs[128], ks[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int inner = head_count * head_dim;
    const int64_t src = int64_t(row) * 3 * inner + head * head_dim * (per_head ? 3 : 1) + d;
    const int offset = per_head ? head_dim : inner;
    const float qv = bf16_u16_to_f32(qkv[src]);
    const float kv = bf16_u16_to_f32(qkv[src + offset]);
    qs[d] = qv * qv; ks[d] = kv * kv;
    __syncthreads();
    for (int stride = head_dim / 2; stride; stride /= 2) {
        if (d < stride) { qs[d] += qs[d + stride]; ks[d] += ks[d + stride]; }
        __syncthreads();
    }
    q_values[d] = qv * rsqrtf(qs[0] / head_dim + 1e-5f) * (qn ? qn[d] : 1.0f);
    k_values[d] = kv * rsqrtf(ks[0] / head_dim + 1e-5f) * (kn ? kn[d] : 1.0f);
    __syncthreads();
    float qr = q_values[d], kr = k_values[d];
    const int half = 3 * frequencies;
    if (positions && d < 2 * half) {
        const int half_index = d % half;
        const float angle = positions[row * 3 + half_index / frequencies] * inv[half_index % frequencies];
        float s, c; sincosf(angle, &s, &c);
        const int other = d < half ? d + half : d - half;
        const float sign = d < half ? -1.0f : 1.0f;
        qr = qr * c + sign * q_values[other] * s;
        kr = kr * c + sign * k_values[other] * s;
    }
    const int64_t dst = (int64_t(head) * tokens + row) * head_dim + d;
    q[dst] = f32_to_bf16_u16(qr);
    k[dst] = f32_to_bf16_u16(kr);
    v[dst] = qkv[src + 2 * offset];
}

__global__ void vae_tile_blend_scatter_kernel(
    const float* __restrict__ tile,
    const float* __restrict__ prev_strip, int strip_h,
    const float* __restrict__ prev_left, int prev_left_w,
    float* __restrict__ next_strip, int next_h,
    float* __restrict__ next_left, int next_left_w,
    float* __restrict__ out,
    int ot, int ph, int pw, int oh, int ow, int oy, int ox) {
    const int64_t total = int64_t(ot) * ph * pw * 3;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = int(idx % 3);
    int64_t rem = idx / 3;
    const int x = int(rem % pw); rem /= pw;
    const int y = int(rem % ph);
    const int frame = int(rem / ph);

    float v = tile[idx];
    if (prev_strip && y < strip_h) {
        const float wy = float(y) / float(strip_h);
        const int64_t j = ((int64_t(frame) * strip_h + y) * ow + ox + x) * 3 + c;
        v = prev_strip[j] * (1.0f - wy) + v * wy;
    }
    if (prev_left && x < prev_left_w) {
        const float wx = float(x) / float(prev_left_w);
        const int64_t j = ((int64_t(frame) * ph + y) * prev_left_w + x) * 3 + c;
        v = prev_left[j] * (1.0f - wx) + v * wx;
    }
    const int take_w = pw - next_left_w;
    const int take_h = ph - next_h;
    if (next_left && x >= take_w) {
        const int64_t j = ((int64_t(frame) * ph + y) * next_left_w + (x - take_w)) * 3 + c;
        next_left[j] = v;
    }
    if (x < take_w) {
        if (next_strip && y >= take_h) {
            const int64_t j = ((int64_t(frame) * next_h + (y - take_h)) * ow + ox + x) * 3 + c;
            next_strip[j] = v;
        } else {
            const int64_t j = ((int64_t(frame) * oh + oy + y) * ow + ox + x) * 3 + c;
            out[j] = v;
        }
    }
}

template <typename Output>
__device__ __forceinline__ Output attention_store(float value) { return value; }
template <>
__device__ __forceinline__ uint16_t attention_store<uint16_t>(float value) { return f32_to_bf16_u16(value); }

template <typename Output>
__global__ void prepare_qkv_t(const float* qkv, const float* qn, const float* kn, const float* inv,
                              const float* positions, Output* q, Output* k, Output* v, int tokens,
                              int head_count, int head_dim, int frequencies, bool per_head) {
    __shared__ float q_values[128], k_values[128], qs[128], ks[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int inner = head_count * head_dim;
    const int64_t src = int64_t(row) * 3 * inner + head * head_dim * (per_head ? 3 : 1) + d;
    const int offset = per_head ? head_dim : inner;
    const float qv = qkv[src], kv = qkv[src + offset];
    qs[d] = qv * qv; ks[d] = kv * kv;
    __syncthreads();
    for (int stride = head_dim / 2; stride; stride /= 2) {
        if (d < stride) { qs[d] += qs[d + stride]; ks[d] += ks[d + stride]; }
        __syncthreads();
    }
    q_values[d] = qv * rsqrtf(qs[0] / head_dim + 1e-5f) * (qn ? qn[d] : 1.0f);
    k_values[d] = kv * rsqrtf(ks[0] / head_dim + 1e-5f) * (kn ? kn[d] : 1.0f);
    __syncthreads();
    float qr = q_values[d], kr = k_values[d];
    const int half = 3 * frequencies;
    if (positions && d < 2 * half) {
        const int half_index = d % half;
        const float angle = positions[row * 3 + half_index / frequencies] * inv[half_index % frequencies];
        float s, c; sincosf(angle, &s, &c);
        const int other = d < half ? d + half : d - half;
        const float sign = d < half ? -1.0f : 1.0f;
        qr = qr * c + sign * q_values[other] * s;
        kr = kr * c + sign * k_values[other] * s;
    }
    const int64_t dst = (int64_t(head) * tokens + row) * head_dim + d;
    q[dst] = attention_store<Output>(qr);
    k[dst] = attention_store<Output>(kr);
    v[dst] = attention_store<Output>(qkv[src + 2 * offset]);
}

__global__ void softmax_kernel(float* scores, int width, int query_start = 0, bool causal = false, int head_stride_rows = 0) {
    __shared__ float reduce[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    float* x = scores + (int64_t(blockIdx.y) * head_stride_rows + row) * width;
    float max_value = -INFINITY;
    for (int j = tid; j < width; j += 256) {
        if (causal && j > query_start + row) x[j] = -INFINITY;
        max_value = fmaxf(max_value, x[j]);
    }
    reduce[tid] = max_value;
    __syncthreads();
    for (int s = 128; s; s /= 2) { if (tid < s) reduce[tid] = fmaxf(reduce[tid], reduce[tid + s]); __syncthreads(); }
    max_value = reduce[0];
    __syncthreads();
    float sum = 0;
    for (int j = tid; j < width; j += 256) { x[j] = expf(x[j] - max_value); sum += x[j]; }
    reduce[tid] = sum;
    __syncthreads();
    for (int s = 128; s; s /= 2) { if (tid < s) reduce[tid] += reduce[tid + s]; __syncthreads(); }
    for (int j = tid; j < width; j += 256) x[j] /= reduce[0];
}

__global__ void merge_heads(const float* heads, float* out, int64_t count, int tokens, int inner, int head_dim) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int row = int(i / inner), head = int((i % inner) / head_dim), d = int(i % head_dim);
    out[i] = heads[(int64_t(head) * tokens + row) * head_dim + d];
}

__global__ void affine_kernel(const float* x, const float* branch, const float* scale, const float* bias, float* y, int64_t count, int channels) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) y[i] = branch ? x[i] + branch[i] * scale[i % channels] : x[i] * scale[i % channels] + (bias ? bias[i % channels] : 0.0f);
}

__global__ void pixel_kernel(const float* rows, float* pixels, int64_t count, int height, int width, bool finalize) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int channel = int(i % 3);
    int64_t pixel = i / 3;
    const int w = int(pixel % (width * 16)); pixel /= width * 16;
    const int h = int(pixel % (height * 16)), t = int(pixel / (height * 16));
    const int64_t row = (int64_t(t / 4) * height + h / 16) * width + w / 16;
    const int feature = channel * 1024 + (t % 4) * 256 + (h % 16) * 16 + w % 16;
    const float mean = channel == 0 ? .485f : channel == 1 ? .456f : .406f;
    const float std = channel == 0 ? .229f : channel == 1 ? .224f : .225f;
    const float value = rows[row * 3072 + feature];
    pixels[i] = finalize ? fminf(1.0f, fmaxf(0.0f, value * std + mean)) : value;
}

__global__ void patch_kernel(const float* source, float* target, int64_t count, int height, int width, bool inverse) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int patch_coord = int(i % 4), channel = int((i % 96) / 4);
    int64_t token = i / 96;
    const int w = int((token % (width / 2)) * 2 + patch_coord % 2);
    token /= width / 2;
    const int h = int((token % (height / 2)) * 2 + patch_coord / 2);
    const int t = int(token / (height / 2));
    const int64_t latent_index = ((int64_t(t) * height + h) * width + w) * 24 + channel;
    if (inverse) target[latent_index] = source[i];
    else target[i] = source[latent_index];
}

__global__ void audio_prepare(const float* source, float* q, float* k, float* v, int64_t count, int t) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int d = int(i % 256), row = int((i / 256) % t), head = int((i / (256 * t)) % 8), stereo = int(i / (int64_t(8) * t * 256));
    int64_t src = (int64_t(stereo) * t + row) * 6144 + head * 256 + d;
    q[i] = source[src]; k[i] = source[src + 2048]; v[i] = source[src + 4096];
}

__global__ void audio_pool(const float* x, float* y, int64_t count, int t) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int d = int(i % 32), row = int((i / 32) % t), stereo = int(i / (int64_t(t) * 32));
    float sum = 0;
    for (int head = 0; head < 8; ++head)
        for (int j = 0; j < 8; ++j)
            sum += x[(int64_t(row) * 16 + stereo * 8 + head) * 256 + d * 8 + j];
    y[i] = sum / 64.f;
}

__global__ void convrot_input(const float* input, float* output, int /*groups_per_row*/) {
    __shared__ float values[256];
    const int tid = threadIdx.x;
    const int64_t group = blockIdx.x;
    values[tid] = input[group * 256 + tid];
    __syncthreads();
    for (int stride = 1; stride < 256; stride *= 4) {
        const int part = (tid / stride) % 4, base = tid - part * stride;
        const float a = values[base], b = values[base + stride], c = values[base + 2 * stride], d = values[base + 3 * stride];
        float value = ((part == 3 ? -a : a) + (part == 2 ? -b : b)) + (part == 1 ? -c : c);
        value += part == 0 ? -d : d;
        __syncthreads();
        values[tid] = value;
        __syncthreads();
    }
    output[group * 256 + tid] = values[tid] / 16.0f;
}

__global__ void i8_decode(const int8_t* source, float* target, int64_t count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) target[i] = source[i];
}

__global__ void prepare_qwen(const float* qi, const float* ki, const float* vi, const float* qn, const float* kn,
                             float* q, float* k, float* v, int tokens, const float* positions) {
    __shared__ float qvals[128], kvals[128], qs[128], ks[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x, kvhead = head / 8;
    const float qv = qi[int64_t(row) * 8192 + head * 128 + d], kv = ki[int64_t(row) * 1024 + kvhead * 128 + d];
    qs[d] = qv * qv; ks[d] = kv * kv;
    __syncthreads();
    for (int stride = 64; stride; stride /= 2) { if (d < stride) { qs[d] += qs[d + stride]; ks[d] += ks[d + stride]; } __syncthreads(); }
    qvals[d] = qv * rsqrtf(qs[0] / 128 + 1e-6f) * qn[d];
    kvals[d] = kv * rsqrtf(ks[0] / 128 + 1e-6f) * kn[d];
    __syncthreads();
    const int freq = d % 64, axis = (freq % 3 == 1 && freq < 60) ? 1 : (freq % 3 == 2 && freq < 60) ? 2 : 0;
    const float position = positions ? positions[row * 3 + axis] : float(row);
    const float angle = position * powf(5000000.0f, -float(freq) / 64);
    float s, c; sincosf(angle, &s, &c);
    const float sign = d < 64 ? -1.0f : 1.0f;
    const int other = (d + 64) % 128;
    const int64_t dst = (int64_t(head) * tokens + row) * 128 + d;
    q[dst] = qvals[d] * c + sign * qvals[other] * s;
    k[dst] = kvals[d] * c + sign * kvals[other] * s;
    v[dst] = vi[int64_t(row) * 1024 + kvhead * 128 + d];
}

__global__ void prepare_vision(const float* qkv, const float* positions, float* q, float* k, float* v, int tokens) {
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    if (d >= 72) return;
    const int other = (d + 36) % 72, freq = d % 36;
    const float angle = positions[row * 2 + (freq < 18 ? 0 : 1)] * powf(10000.f, -float(freq % 18) / 18);
    float s, c; sincosf(angle, &s, &c);
    const float sign = d < 36 ? -1.f : 1.f;
    const int64_t base = int64_t(row) * 3456 + head * 72, dst = (int64_t(head) * tokens + row) * 72 + d;
    q[dst] = qkv[base + d] * c + sign * qkv[base + other] * s;
    k[dst] = qkv[base + 1152 + d] * c + sign * qkv[base + 1152 + other] * s;
    v[dst] = qkv[base + 2304 + d];
}

__global__ void gelu_kernel(const float* x, float* y, int64_t count, bool approximate) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = x[i];
    y[i] = .5f * v * (1.0f + (approximate ? tanhf(.7978845608f * (v + .044715f * v * v * v)) : erff(v * .7071067812f)));
}

__device__ __forceinline__ float e2m1_nibble_to_float(uint8_t nib) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__global__ void nvfp4_unpack_f32_kernel(const uint8_t* packed, const uint8_t* block_scales_fp8,
                                        float global_scale, float* out,
                                        int64_t num_bytes, int k_half, int num_groups) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;
    const int row = static_cast<int>(idx / k_half);
    const int col_pair = static_cast<int>(idx % k_half);
    const int group = col_pair >> 3;
    const float scale = fp8_e4m3_to_f32(block_scales_fp8[int64_t(row) * num_groups + group]) * global_scale;
    const uint8_t b = packed[idx];
    out[idx * 2] = e2m1_nibble_to_float(b & 0xFu) * scale;
    out[idx * 2 + 1] = e2m1_nibble_to_float((b >> 4) & 0xFu) * scale;
}

__global__ void add_bias_row_kernel(float* out, const float* bias, int64_t count, int n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] += bias[i % n];
}

__global__ void prepare_qkv_kvcache_kernel(
    const float* qkv, const float* qnorm, const float* knorm,
    const float* inv, const float* q_positions,
    uint16_t* q_rot, uint8_t* k_prerope, uint8_t* v_out,
    int tokens) {
    __shared__ float q_values[128], q_sq[128], k_sq[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int64_t src = int64_t(row) * 21504 + head * 128 + d;
    const float qv = qkv[src], kv = qkv[src + 7168];
    q_values[d] = qv; q_sq[d] = qv * qv; k_sq[d] = kv * kv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (d < s) { q_sq[d] += q_sq[d + s]; k_sq[d] += k_sq[d + s]; }
        __syncthreads();
    }
    const float q_inv_rms = rsqrtf(q_sq[0] / 128.0f + 1e-5f);
    const float k_inv_rms = rsqrtf(k_sq[0] / 128.0f + 1e-5f);
    q_values[d] = qv * q_inv_rms * qnorm[d];
    const float kn = kv * k_inv_rms * knorm[d];
    __syncthreads();
    float qr = q_values[d];
    if (d < 96) {
        const int half_index = d < 48 ? d : d - 48;
        const float angle = q_positions[row * 3 + half_index / 16] * inv[half_index % 16];
        float s, c; sincosf(angle, &s, &c);
        const int other = d < 48 ? d + 48 : d - 48;
        const float sign = d < 48 ? -1.0f : 1.0f;
        qr = qr * c + sign * q_values[other] * s;
    }
    const int64_t dst = (int64_t(head) * tokens + row) * 128 + d;
    q_rot[dst] = f32_to_bf16_u16(qr);
    k_prerope[dst] = f32_to_fp8_e4m3(fmaxf(-448.f, fminf(448.f, kn)));
    v_out[dst] = f32_to_fp8_e4m3(fmaxf(-448.f, fminf(448.f, qkv[src + 14336])));
}

__global__ void concat_rope_kv_segment_fp8_kernel(
    const uint8_t* k_src, const uint8_t* v_src,
    const float* key_positions, const float* inv,
    uint16_t* k_dst, uint16_t* v_dst,
    int seg_len, int dst_off, int total_len) {
    __shared__ float k_vals[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int64_t sidx = (int64_t(head) * seg_len + row) * 128 + d;
    const int64_t didx = (int64_t(head) * total_len + (dst_off + row)) * 128 + d;
    const float kv = fp8_e4m3_to_f32(k_src[sidx]);
    k_vals[d] = kv;
    v_dst[didx] = f32_to_bf16_u16(fp8_e4m3_to_f32(v_src[sidx]));
    __syncthreads();
    float kr = kv;
    if (d < 96) {
        const int half_index = d < 48 ? d : d - 48;
        const int pos_row = dst_off + row;
        const float angle = key_positions[pos_row * 3 + half_index / 16] * inv[half_index % 16];
        float s, c; sincosf(angle, &s, &c);
        const int other = d < 48 ? d + 48 : d - 48;
        const float sign = d < 48 ? -1.0f : 1.0f;
        kr = kr * c + sign * k_vals[other] * s;
    }
    k_dst[didx] = f32_to_bf16_u16(kr);
}

__global__ void concat_kv_segment_fp8_norope_kernel(
    const uint8_t* __restrict__ k_src,
    const uint8_t* __restrict__ v_src,
    uint16_t* __restrict__ k_dst,
    uint16_t* __restrict__ v_dst,
    int seg_len, int dst_off, int total_len) {
    const int head = blockIdx.y;
    const int lane8 = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    if (row >= seg_len) return;
    const int64_t s_vec = ((int64_t(head) * seg_len + row) * 8) + lane8;
    const int64_t d_vec = ((int64_t(head) * total_len + (dst_off + row)) * 8) + lane8;
    auto convert16 = [](uint4 in_u4, uint4& out_lo, uint4& out_hi) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&in_u4);
        uint16_t tmp[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) tmp[i] = f32_to_bf16_u16(fp8_e4m3_to_f32(p[i]));
        out_lo = *reinterpret_cast<const uint4*>(&tmp[0]);
        out_hi = *reinterpret_cast<const uint4*>(&tmp[8]);
    };
    uint4 klo, khi, vlo, vhi;
    convert16(reinterpret_cast<const uint4*>(k_src)[s_vec], klo, khi);
    convert16(reinterpret_cast<const uint4*>(v_src)[s_vec], vlo, vhi);
    reinterpret_cast<uint4*>(k_dst)[d_vec * 2] = klo;
    reinterpret_cast<uint4*>(k_dst)[d_vec * 2 + 1] = khi;
    reinterpret_cast<uint4*>(v_dst)[d_vec * 2] = vlo;
    reinterpret_cast<uint4*>(v_dst)[d_vec * 2 + 1] = vhi;
}

thread_local Tensor kv_k_workspace, kv_v_workspace;
thread_local int64_t kv_workspace_tokens = 0;

} // namespace

Tensor h3_rms_norm(const Tensor& x, const Tensor& weight, float eps) {
    if (weight.numel() != x.size(-1)) throw std::invalid_argument("H3 RMSNorm weight mismatch");
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    rms_kernel<<<static_cast<unsigned int>(x.numel() / x.size(-1)), 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(weight.data()),
        static_cast<float*>(out.data()), static_cast<int>(x.size(-1)), eps);
    finish();
    return out;
}

Tensor h3_rms_modulate(const Tensor& x, const Tensor& weight, const Tensor& mods,
                       const Tensor& rows, int offset, int vectors, float eps) {
    if (x.backend() != Backend::CUDA || x.dtype() != DataType::FP32 ||
        weight.backend() != Backend::CUDA || weight.dtype() != DataType::FP32 ||
        mods.backend() != Backend::CUDA || mods.dtype() != DataType::FP32 ||
        rows.backend() != Backend::CUDA || rows.dtype() != DataType::UINT8 ||
        x.ndim() != 2 || weight.numel() != x.size(1) || rows.numel() != x.size(0) * sizeof(int) ||
        mods.ndim() != 2 || mods.size(1) != int64_t(vectors) * 3 * x.size(1) ||
        offset < 0 || offset + 1 >= vectors || !x.is_contiguous() || !weight.is_contiguous() ||
        !mods.is_contiguous() || !rows.is_contiguous() || !std::isfinite(eps) || eps <= 0)
        throw std::invalid_argument("Invalid fused RMSNorm/AdaLN dimensions");
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    rms_modulate_kernel<<<static_cast<unsigned int>(x.size(0)), 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(weight.data()),
        static_cast<const float*>(mods.data()), static_cast<const int*>(rows.data()),
        static_cast<float*>(out.data()), static_cast<int>(x.size(1)), eps, offset, vectors);
    finish();
    return out;
}

void h3_euler_inplace(Tensor& state, const Tensor& velocity, float delta) {
    if (state.backend() != Backend::CUDA || velocity.backend() != Backend::CUDA ||
        state.dtype() != DataType::FP32 || velocity.dtype() != DataType::FP32 ||
        state.shape() != velocity.shape() || !state.is_contiguous() ||
        !velocity.is_contiguous() || !std::isfinite(delta)) {
        throw std::invalid_argument("HIP Euler requires matching contiguous FP32 tensors");
    }
    euler_kernel<<<static_cast<unsigned int>((state.numel() + 255) / 256), 256>>>(
        static_cast<float*>(state.data()), static_cast<const float*>(velocity.data()),
        state.numel(), delta);
    finish();
}

Tensor h3_modulate(const Tensor& x, const Tensor& mods, const Tensor& rows, int offset, int vectors) {
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    modulate_kernel<<<static_cast<unsigned int>((x.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), nullptr, static_cast<const float*>(mods.data()),
        static_cast<const int*>(rows.data()), static_cast<float*>(out.data()),
        x.numel(), static_cast<int>(x.size(-1)), offset, false, vectors);
    finish();
    return out;
}

Tensor h3_gated_residual(const Tensor& x, const Tensor& branch, const Tensor& mods, const Tensor& rows, int offset) {
    if (x.shape() != branch.shape()) throw std::invalid_argument("H3 residual shape mismatch");
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    modulate_kernel<<<static_cast<unsigned int>((x.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(branch.data()),
        static_cast<const float*>(mods.data()), static_cast<const int*>(rows.data()),
        static_cast<float*>(out.data()), x.numel(), static_cast<int>(x.size(-1)), offset, true, 6);
    finish();
    return out;
}

void h3_gated_residual_inplace(Tensor& x, const Tensor& branch, const Tensor& mods,
                               const Tensor& rows, int offset) {
    if (x.shape() != branch.shape()) throw std::invalid_argument("H3 residual shape mismatch");
    modulate_kernel<<<static_cast<unsigned int>((x.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(branch.data()),
        static_cast<const float*>(mods.data()), static_cast<const int*>(rows.data()),
        static_cast<float*>(x.data()), x.numel(), static_cast<int>(x.size(-1)), offset, true, 6);
    finish();
}

Tensor h3_swiglu(const Tensor& x, bool value_first) {
    if (x.ndim() != 2 || x.size(1) <= 0 || x.size(1) % 2) throw std::invalid_argument("SwiGLU requires an even feature width");
    Tensor out({x.size(0), x.size(1) / 2}, DataType::FP32, Backend::CUDA);
    swiglu_kernel<<<static_cast<unsigned int>((out.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), static_cast<float*>(out.data()),
        out.numel(), static_cast<int>(x.size(1) / 2), value_first);
    finish();
    return out;
}

static Tensor attend_heads(const Tensor& q, const Tensor& k, const Tensor& v, bool causal);

Tensor h3_attention(const Tensor& qkv, const Tensor& qn, const Tensor& kn, const Tensor& inv, const Tensor* positions) {
    if (qkv.ndim() != 2 || qkv.size(1) != 21504 || qn.numel() != 128 || kn.numel() != 128 || inv.numel() != 16)
        throw std::invalid_argument("Invalid H3 attention dimensions");
    return transformer_attention(qkv, 56, 128, qn, kn, inv, positions, false);
}

Tensor transformer_attention(const Tensor& qkv, int head_count, int head_dim,
    const Tensor& qn, const Tensor& kn, const Tensor& inv, const Tensor* positions, bool per_head) {
    const int inner = head_count * head_dim;
    if ((head_dim != 64 && head_dim != 128) || head_count < 1 || qkv.ndim() != 2 || qkv.size(1) != inner * 3 ||
        qkv.size(0) < 1 || (qn.data() && qn.numel() != head_dim) || (kn.data() && kn.numel() != head_dim) ||
        (positions && (inv.numel() * 6 > head_dim || positions->shape() != std::vector<int64_t>{qkv.size(0), 3})))
        throw std::invalid_argument("Invalid transformer attention dimensions");
    const int tokens = static_cast<int>(qkv.size(0));
    const std::string backend = attention_backend();
    const bool use_flash = !per_head && std::string(linear_math_mode()) != "fp32" &&
        (backend == "flash-bf16" || backend == "sage-int8") &&
        ((head_count <= 56 && 56 % head_count == 0 && head_dim == 128) || (head_count == 32 && head_dim == 64));
    if (use_flash) {
        Tensor q({head_count, tokens, head_dim}, DataType::BF16, Backend::CUDA);
        Tensor k(q.shape(), DataType::BF16, Backend::CUDA), v(q.shape(), DataType::BF16, Backend::CUDA);
        prepare_qkv_t<uint16_t><<<dim3(tokens, head_count), head_dim>>>(
            static_cast<const float*>(qkv.data()), static_cast<const float*>(qn.data()), static_cast<const float*>(kn.data()),
            static_cast<const float*>(inv.data()), positions ? static_cast<const float*>(positions->data()) : nullptr,
            static_cast<uint16_t*>(q.data()), static_cast<uint16_t*>(k.data()), static_cast<uint16_t*>(v.data()),
            tokens, head_count, head_dim, static_cast<int>(inv.numel()), per_head);
        check(hipGetLastError());
        return flash_attention_heads_bf16(q, k, v);
    }
    Tensor q({head_count, tokens, head_dim}, DataType::FP32, Backend::CUDA);
    Tensor k(q.shape(), DataType::FP32, Backend::CUDA), v(q.shape(), DataType::FP32, Backend::CUDA);
    prepare_qkv_t<float><<<dim3(tokens, head_count), head_dim>>>(
        static_cast<const float*>(qkv.data()), static_cast<const float*>(qn.data()), static_cast<const float*>(kn.data()),
        static_cast<const float*>(inv.data()), positions ? static_cast<const float*>(positions->data()) : nullptr,
        static_cast<float*>(q.data()), static_cast<float*>(k.data()), static_cast<float*>(v.data()),
        tokens, head_count, head_dim, static_cast<int>(inv.numel()), per_head);
    check(hipGetLastError());
    return attend_heads(q, k, v, false);
}

static Tensor attend_heads(const Tensor& q, const Tensor& k, const Tensor& v, bool causal) {
    const int head_count = static_cast<int>(q.size(0));
    const int tokens = static_cast<int>(q.size(1));
    const int head_dim = static_cast<int>(q.size(2));
    const int inner = head_count * head_dim;
    if (!causal && std::string(linear_math_mode()) != "fp32" &&
        (std::string(attention_backend()) == "flash-bf16" || std::string(attention_backend()) == "sage-int8") &&
        ((head_count == 56 && head_dim == 128) || (head_count == 32 && head_dim == 64)))
        return flash_attention_heads(q, k, v);

    Tensor heads(q.shape(), DataType::FP32, Backend::CUDA);
    const int tile = std::min(tokens, 128);
    Tensor scores({head_count, tile, tokens}, DataType::FP32, Backend::CUDA);
    hipblasHandle_t handle = h3_get_hipblas_handle();
    const float scale = 1.0f / std::sqrt(float(head_dim)), zero = 0.0f, one = 1.0f;
    const long long head_stride = int64_t(tokens) * head_dim;
    const long long score_stride = int64_t(tile) * tokens;
    for (int start = 0; start < tokens; start += tile) {
        const int count = std::min(tile, tokens - start);
        blas_check(hipblasSgemmStridedBatched(
            handle, HIPBLAS_OP_T, HIPBLAS_OP_N, tokens, count, head_dim, &scale,
            static_cast<const float*>(k.data()), head_dim, head_stride,
            static_cast<const float*>(q.data()) + start * head_dim, head_dim, head_stride,
            &zero, static_cast<float*>(scores.data()), tokens, score_stride, head_count));
        softmax_kernel<<<dim3(count, head_count), 256>>>(
            static_cast<float*>(scores.data()), tokens, start, causal, tile);
        check(hipGetLastError());
        blas_check(hipblasSgemmStridedBatched(
            handle, HIPBLAS_OP_N, HIPBLAS_OP_N, head_dim, count, tokens, &one,
            static_cast<const float*>(v.data()), head_dim, head_stride,
            static_cast<const float*>(scores.data()), tokens, score_stride,
            &zero, static_cast<float*>(heads.data()) + start * head_dim, head_dim, head_stride, head_count));
    }
    Tensor output({tokens, inner}, DataType::FP32, Backend::CUDA);
    merge_heads<<<static_cast<unsigned int>((output.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(heads.data()), static_cast<float*>(output.data()),
        output.numel(), tokens, inner, head_dim);
    finish();
    return output;
}

Tensor h3_patchify(const Tensor& x) {
    if (x.backend() != Backend::CUDA || x.dtype() != DataType::FP32 || x.ndim() != 4 ||
        x.size(3) != 24 || x.size(0) <= 0 || x.size(1) <= 0 || x.size(2) <= 0 || x.size(1) % 2 || x.size(2) % 2)
        throw std::invalid_argument("H3 patchify requires GPU FP32 [T,even_H,even_W,24]");
    Tensor rows({x.size(0) * (x.size(1) / 2) * (x.size(2) / 2), 96}, DataType::FP32, Backend::CUDA);
    patch_kernel<<<static_cast<unsigned int>((x.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), static_cast<float*>(rows.data()),
        x.numel(), static_cast<int>(x.size(1)), static_cast<int>(x.size(2)), false);
    finish();
    return rows;
}

Tensor audio_posterior_attention(const Tensor& qkv) {
    if (qkv.shape().size() != 3 || qkv.size(0) != 2 || qkv.size(2) != 6144)
        throw std::invalid_argument("Audio QKV expects [2,T,6144]");
    const int t = static_cast<int>(qkv.size(1));
    Tensor q({16, t, 256}, DataType::FP32, Backend::CUDA), k(q.shape(), DataType::FP32, Backend::CUDA), v(q.shape(), DataType::FP32, Backend::CUDA);
    audio_prepare<<<static_cast<unsigned int>((q.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(qkv.data()), static_cast<float*>(q.data()),
        static_cast<float*>(k.data()), static_cast<float*>(v.data()), q.numel(), t);
    finish();
    auto attended = attend_heads(q, k, v, true);
    Tensor out({2 * t, 32}, DataType::FP32, Backend::CUDA);
    audio_pool<<<static_cast<unsigned int>((out.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(attended.data()), static_cast<float*>(out.data()), out.numel(), t);
    finish();
    return out;
}

Tensor h3_unpatchify(const Tensor& rows, int frames, int height, int width) {
    if (frames <= 0 || height <= 0 || width <= 0 || height % 2 || width % 2 ||
        rows.shape() != std::vector<int64_t>{int64_t(frames) * (height / 2) * (width / 2), 96})
        throw std::invalid_argument("H3 unpatchify dimensions mismatch");
    Tensor out({frames, height, width, 24}, DataType::FP32, Backend::CUDA);
    patch_kernel<<<static_cast<unsigned int>((out.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(rows.data()), static_cast<float*>(out.data()), out.numel(), height, width, true);
    finish();
    return out;
}

Tensor channel_affine(const Tensor& x, const Tensor& scale, const Tensor& bias) {
    if (scale.numel() != x.size(-1) || (bias.data() && bias.numel() != scale.numel()))
        throw std::invalid_argument("Invalid channel affine shape");
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    affine_kernel<<<static_cast<unsigned int>((out.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), nullptr, static_cast<const float*>(scale.data()),
        static_cast<const float*>(bias.data()), static_cast<float*>(out.data()),
        x.numel(), static_cast<int>(scale.numel()));
    finish();
    return out;
}

Tensor h3_rms_norm_bf16(const Tensor& x, const Tensor& weight, float eps) {
    if (x.backend() != Backend::CUDA || weight.backend() != Backend::CUDA ||
        x.dtype() != DataType::FP32 || weight.dtype() != DataType::FP32 ||
        x.ndim() != 2 || weight.numel() != x.size(1))
        throw std::invalid_argument("Invalid H3 RMSNorm BF16 tensors");
    Tensor out(x.shape(), DataType::BF16, Backend::CUDA);
    rms_kernel_bf16<<<static_cast<unsigned int>(x.size(0)), 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(weight.data()),
        static_cast<uint16_t*>(out.data()), static_cast<int>(x.size(1)), eps);
    check(hipGetLastError());
    return out;
}

Tensor h3_swiglu_bf16(const Tensor& x, bool value_first) {
    if (x.backend() != Backend::CUDA || x.dtype() != DataType::BF16 || x.ndim() != 2 || x.size(1) % 2)
        throw std::invalid_argument("H3 SwiGLU BF16 expects GPU BF16 [M, 2*inner]");
    const int inner = static_cast<int>(x.size(1) / 2);
    Tensor out({x.size(0), inner}, DataType::BF16, Backend::CUDA);
    swiglu_bf16_kernel<<<static_cast<unsigned int>((out.numel() + 255) / 256), 256>>>(
        static_cast<const uint16_t*>(x.data()), static_cast<uint16_t*>(out.data()),
        out.numel(), inner, value_first);
    check(hipGetLastError());
    return out;
}

Tensor transformer_attention_bf16(const Tensor& qkv, int head_count, int head_dim,
    const Tensor& qn, const Tensor& kn, const Tensor& inv, const Tensor* positions, bool per_head) {
    const int inner = head_count * head_dim;
    if (qkv.dtype() != DataType::BF16 || (head_dim != 64 && head_dim != 128) || head_count < 1 ||
        qkv.ndim() != 2 || qkv.size(1) != inner * 3 || qkv.size(0) < 1)
        throw std::invalid_argument("Invalid BF16 transformer attention dimensions");
    const int tokens = static_cast<int>(qkv.size(0));
    Tensor q({head_count, tokens, head_dim}, DataType::BF16, Backend::CUDA);
    Tensor k(q.shape(), DataType::BF16, Backend::CUDA), v(q.shape(), DataType::BF16, Backend::CUDA);
    prepare_qkv_bf16_in_kernel<<<dim3(tokens, head_count), head_dim>>>(
        static_cast<const uint16_t*>(qkv.data()), static_cast<const float*>(qn.data()), static_cast<const float*>(kn.data()),
        static_cast<const float*>(inv.data()), positions ? static_cast<const float*>(positions->data()) : nullptr,
        static_cast<uint16_t*>(q.data()), static_cast<uint16_t*>(k.data()), static_cast<uint16_t*>(v.data()),
        tokens, head_count, head_dim, static_cast<int>(inv.numel()), per_head);
    check(hipGetLastError());
    return flash_attention_heads_bf16_out(q, k, v);
}

void scaled_residual_inplace(Tensor& x, const Tensor& branch, const Tensor& scale) {
    if (x.shape() != branch.shape() || scale.numel() != x.size(-1))
        throw std::invalid_argument("Invalid scaled residual shape");
    affine_kernel<<<static_cast<unsigned int>((x.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(branch.data()),
        static_cast<const float*>(scale.data()), nullptr, static_cast<float*>(x.data()),
        x.numel(), static_cast<int>(scale.numel()));
    check(hipGetLastError());
}

void vae_tile_blend_scatter_gpu(const Tensor& tile_gpu,
                                const Tensor* prev_strip, int strip_h,
                                const Tensor* prev_left, int prev_left_w,
                                Tensor* next_strip, int next_h,
                                Tensor* next_left, int next_left_w,
                                Tensor& out_gpu, int oy, int ox) {
    const int ot = static_cast<int>(tile_gpu.size(0));
    const int ph = static_cast<int>(tile_gpu.size(1));
    const int pw = static_cast<int>(tile_gpu.size(2));
    const int oh = static_cast<int>(out_gpu.size(1));
    const int ow = static_cast<int>(out_gpu.size(2));
    const int64_t total = int64_t(ot) * ph * pw * 3;
    vae_tile_blend_scatter_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256>>>(
        static_cast<const float*>(tile_gpu.data()),
        (prev_strip && prev_strip->data()) ? static_cast<const float*>(prev_strip->data()) : nullptr, strip_h,
        (prev_left && prev_left->data()) ? static_cast<const float*>(prev_left->data()) : nullptr, prev_left_w,
        (next_strip && next_strip->data()) ? static_cast<float*>(next_strip->data()) : nullptr, next_h,
        (next_left && next_left->data()) ? static_cast<float*>(next_left->data()) : nullptr, next_left_w,
        static_cast<float*>(out_gpu.data()),
        ot, ph, pw, oh, ow, oy, ox);
    check(hipGetLastError());
}

Tensor scaled_residual(const Tensor& x, const Tensor& branch, const Tensor& scale) {
    if (x.shape() != branch.shape() || scale.numel() != x.size(-1))
        throw std::invalid_argument("Invalid scaled residual shape");
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    affine_kernel<<<static_cast<unsigned int>((out.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(branch.data()),
        static_cast<const float*>(scale.data()), nullptr, static_cast<float*>(out.data()),
        x.numel(), static_cast<int>(scale.numel()));
    finish();
    return out;
}

Tensor vae_unpatchify_pixels(const Tensor& rows, int frames, int height, int width, bool finalize) {
    if (rows.shape() != std::vector<int64_t>{int64_t(frames) * height * width, 3072})
        throw std::invalid_argument("Invalid VAE patch rows");
    Tensor pixels({frames * 4, height * 16, width * 16, 3}, DataType::FP32, Backend::CUDA);
    pixel_kernel<<<static_cast<unsigned int>((pixels.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(rows.data()), static_cast<float*>(pixels.data()),
        pixels.numel(), height, width, finalize);
    finish();
    return pixels;
}

Tensor qwen_attention(const Tensor& qi, const Tensor& ki, const Tensor& vi, const Tensor& qn, const Tensor& kn, const Tensor* positions) {
    const int tokens = static_cast<int>(qi.size(0));
    if (qi.shape() != std::vector<int64_t>{tokens, 8192} || ki.shape() != std::vector<int64_t>{tokens, 1024} ||
        vi.shape() != ki.shape() || qn.numel() != 128 || kn.numel() != 128)
        throw std::invalid_argument("Unexpected Qwen3-VL attention shape");
    Tensor q({64, tokens, 128}, DataType::FP32, Backend::CUDA), k(q.shape(), DataType::FP32, Backend::CUDA), v(q.shape(), DataType::FP32, Backend::CUDA);
    if (positions && (positions->shape() != std::vector<int64_t>{tokens, 3} || positions->backend() != Backend::CUDA || positions->dtype() != DataType::FP32))
        throw std::invalid_argument("Qwen MRoPE shape mismatch");
    prepare_qwen<<<dim3(tokens, 64), 128>>>(
        static_cast<const float*>(qi.data()), static_cast<const float*>(ki.data()), static_cast<const float*>(vi.data()),
        static_cast<const float*>(qn.data()), static_cast<const float*>(kn.data()),
        static_cast<float*>(q.data()), static_cast<float*>(k.data()), static_cast<float*>(v.data()),
        tokens, positions ? static_cast<const float*>(positions->data()) : nullptr);
    check(hipGetLastError());
    return attend_heads(q, k, v, true);
}

Tensor vision_attention(const Tensor& qkv, const Tensor& positions) {
    const int n = static_cast<int>(qkv.size(0));
    if (qkv.shape() != std::vector<int64_t>{n, 3456} || positions.shape() != std::vector<int64_t>{n, 2})
        throw std::invalid_argument("Vision attention shape mismatch");
    Tensor q({16, n, 72}, DataType::FP32, Backend::CUDA), k(q.shape(), DataType::FP32, Backend::CUDA), v(q.shape(), DataType::FP32, Backend::CUDA);
    prepare_vision<<<dim3(n, 16), 128>>>(
        static_cast<const float*>(qkv.data()), static_cast<const float*>(positions.data()),
        static_cast<float*>(q.data()), static_cast<float*>(k.data()), static_cast<float*>(v.data()), n);
    check(hipGetLastError());
    return attend_heads(q, k, v, false);
}

Tensor gelu(const Tensor& x, bool approximate) {
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    gelu_kernel<<<static_cast<unsigned int>((x.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), static_cast<float*>(out.data()), x.numel(), approximate);
    finish();
    return out;
}

Tensor convrot_linear(const Tensor& input, const Tensor& weight, const Tensor& scales, const Tensor& bias) {
    if (input.ndim() != 2 || weight.ndim() != 2 || input.size(1) != weight.size(1) || input.size(1) % 256 ||
        weight.dtype() != DataType::INT8 || scales.numel() != weight.size(0) ||
        (bias.data() && bias.numel() != weight.size(0)))
        throw std::invalid_argument("Invalid H256 convrot linear dimensions");
    const int m = static_cast<int>(input.size(0)), n = static_cast<int>(weight.size(0)), k = static_cast<int>(weight.size(1));
    const std::string mode = linear_math_mode();
    // Use gfx1151 native iu8 WMMA GEMM for Qwen3-VL-32B (incl. down_proj K=25600) & DWD INT8 ConvRot layers!
    if (mode != "fp32" && k <= 28672 && (k % 256 == 0) && (n % 4 == 0)) {
        const int m_pad = (m + 15) & ~15;
        Tensor x_i8({m_pad, k}, DataType::INT8, Backend::CUDA);
        Tensor x_scales({m}, DataType::FP32, Backend::CUDA);
        h3_convrot_quantize_s8_rowwise(input, x_i8, x_scales);
        Tensor y_i32({m, n}, DataType::FP32, Backend::CUDA);
        h3_int8_gemm_i32_rowmajor(
            static_cast<const int8_t*>(x_i8.data()),
            static_cast<const int8_t*>(weight.data()),
            static_cast<int32_t*>(y_i32.data()), m, n, k);
        x_i8 = Tensor();
        Tensor out({m, n}, DataType::FP32, Backend::CUDA);
        h3_dequant_i32_to_fp32(static_cast<const int32_t*>(y_i32.data()), x_scales, scales, bias, out, m, n);
        finish();
        return out;
    }
    Tensor rotated(input.shape(), DataType::FP32, Backend::CUDA), decoded(weight.shape(), DataType::FP32, Backend::CUDA);
    convrot_input<<<static_cast<unsigned int>(input.numel() / 256), 256>>>(
        static_cast<const float*>(input.data()), static_cast<float*>(rotated.data()), k / 256);
    i8_decode<<<static_cast<unsigned int>((weight.numel() + 255) / 256), 256>>>(
        static_cast<const int8_t*>(weight.data()), static_cast<float*>(decoded.data()), weight.numel());
    check(hipGetLastError());
    Tensor out({m, n}, DataType::FP32, Backend::CUDA);
    hipblasHandle_t handle = h3_get_hipblas_handle();
    const float one = 1.0f, zero = 0.0f;
    blas_check(hipblasSgemm(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k, &one,
                            static_cast<const float*>(decoded.data()), k,
                            static_cast<const float*>(rotated.data()), k, &zero,
                            static_cast<float*>(out.data()), n));
    finish();
    return channel_affine(out, scales, bias);
}

const char* nvfp4_execution_backend() {
    return "gfx1151_nvfp4_iu8_wmma";
}

Tensor convrot_linear_nvfp4(const Tensor& input, const Tensor& packed_weight,
                            const Tensor& block_scales_fp8, float global_scale,
                            const Tensor& bias) {
    if (input.ndim() != 2 || packed_weight.ndim() != 2 || block_scales_fp8.ndim() != 2 ||
        packed_weight.dtype() != DataType::UINT8 || block_scales_fp8.dtype() != DataType::FP8_E4M3 ||
        input.size(1) % 256 != 0 || packed_weight.size(1) * 2 != input.size(1) ||
        block_scales_fp8.size(0) != packed_weight.size(0) ||
        block_scales_fp8.size(1) * 16 != input.size(1) ||
        !std::isfinite(global_scale) || global_scale <= 0.0f ||
        (bias.data() && bias.numel() != packed_weight.size(0)))
        throw std::invalid_argument("Invalid NVFP4 ConvRot-256 linear dimensions");

    const int m = static_cast<int>(input.size(0));
    const int n = static_cast<int>(packed_weight.size(0));
    const int k = static_cast<int>(input.size(1));
    const std::string mode = linear_math_mode();

    if (mode != "fp32" && k <= 16384 && (k % 256 == 0) && (n % 16 == 0)) {
        auto out = h3_convrot_linear_nvfp4_int8_tc(input, packed_weight, block_scales_fp8, global_scale, bias);
        finish();
        return out;
    }

    // FP32 reference fallback
    const int k_half = k / 2;
    const int num_groups = k / 16;
    Tensor rotated(input.shape(), DataType::FP32, Backend::CUDA);
    Tensor decoded({n, k}, DataType::FP32, Backend::CUDA);
    convrot_input<<<static_cast<unsigned int>(input.numel() / 256), 256>>>(
        static_cast<const float*>(input.data()), static_cast<float*>(rotated.data()), k / 256);
    const int64_t num_bytes = int64_t(n) * k_half;
    nvfp4_unpack_f32_kernel<<<static_cast<unsigned int>((num_bytes + 255) / 256), 256>>>(
        static_cast<const uint8_t*>(packed_weight.data()),
        static_cast<const uint8_t*>(block_scales_fp8.data()),
        global_scale, static_cast<float*>(decoded.data()), num_bytes, k_half, num_groups);
    check(hipGetLastError());
    Tensor out({m, n}, DataType::FP32, Backend::CUDA);
    hipblasHandle_t handle = h3_get_hipblas_handle();
    const float one = 1.0f, zero = 0.0f;
    blas_check(hipblasSgemm(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k, &one,
                            static_cast<const float*>(decoded.data()), k,
                            static_cast<const float*>(rotated.data()), k, &zero,
                            static_cast<float*>(out.data()), n));
    if (bias.data()) {
        add_bias_row_kernel<<<static_cast<unsigned int>((int64_t(m) * n + 255) / 256), 256>>>(
            static_cast<float*>(out.data()), static_cast<const float*>(bias.data()), int64_t(m) * n, n);
    }
    finish();
    return out;
}

void clear_h3_kv_workspace() {
    kv_k_workspace = Tensor();
    kv_v_workspace = Tensor();
    kv_workspace_tokens = 0;
}

void h3_prepare_qkv_kvcache(const Tensor& qkv, const Tensor& qnorm, const Tensor& knorm,
                            const Tensor& inv_freq, const Tensor& query_positions,
                            Tensor& q_rot_out, Tensor& k_prerope_out, Tensor& v_out) {
    const int tokens = static_cast<int>(qkv.size(0));
    if (qkv.ndim() != 2 || qkv.size(1) != 21504 || qnorm.numel() != 128 || knorm.numel() != 128 ||
        inv_freq.numel() != 16 || query_positions.shape() != std::vector<int64_t>{tokens, 3})
        throw std::invalid_argument("Invalid h3_prepare_qkv_kvcache dimensions");
    q_rot_out = Tensor({56, tokens, 128}, DataType::BF16, Backend::CUDA);
    k_prerope_out = Tensor({56, tokens, 128}, DataType::FP8_E4M3, Backend::CUDA);
    v_out = Tensor({56, tokens, 128}, DataType::FP8_E4M3, Backend::CUDA);
    prepare_qkv_kvcache_kernel<<<dim3(tokens, 56), 128>>>(
        static_cast<const float*>(qkv.data()),
        static_cast<const float*>(qnorm.data()),
        static_cast<const float*>(knorm.data()),
        static_cast<const float*>(inv_freq.data()),
        static_cast<const float*>(query_positions.data()),
        static_cast<uint16_t*>(q_rot_out.data()),
        static_cast<uint8_t*>(k_prerope_out.data()),
        static_cast<uint8_t*>(v_out.data()),
        tokens);
    check(hipGetLastError());
}

Tensor h3_attend_with_kvcache(const Tensor& q_rot,
                              const std::vector<const Tensor*>& k_segments,
                              const std::vector<const Tensor*>& v_segments,
                              const Tensor& key_positions,
                              const Tensor& inv_freq) {
    if (k_segments.empty() || k_segments.size() != v_segments.size() ||
        q_rot.ndim() != 3 || q_rot.size(0) != 56 || q_rot.size(2) != 128 || q_rot.dtype() != DataType::BF16)
        throw std::invalid_argument("Invalid h3_attend_with_kvcache inputs");
    int total_len = 0;
    for (size_t i = 0; i < k_segments.size(); ++i) {
        const auto* ks = k_segments[i];
        const auto* vs = v_segments[i];
        if (!ks || !vs || ks->ndim() != 3 || ks->shape() != vs->shape() ||
            ks->size(0) != 56 || ks->size(2) != 128 || ks->dtype() != DataType::FP8_E4M3)
            throw std::invalid_argument("Invalid FP8 KV segment shape/dtype");
        total_len += static_cast<int>(ks->size(1));
    }
    if (key_positions.shape() != std::vector<int64_t>{total_len, 3} || inv_freq.numel() != 16)
        throw std::invalid_argument("KV key_positions shape mismatch");
    if (kv_workspace_tokens != total_len) {
        kv_k_workspace = Tensor({56, total_len, 128}, DataType::BF16, Backend::CUDA);
        kv_v_workspace = Tensor({56, total_len, 128}, DataType::BF16, Backend::CUDA);
        kv_workspace_tokens = total_len;
    }
    int offset = 0;
    for (size_t i = 0; i < k_segments.size(); ++i) {
        const int seg_len = static_cast<int>(k_segments[i]->size(1));
        if (seg_len <= 0) continue;
        concat_rope_kv_segment_fp8_kernel<<<dim3(seg_len, 56), 128>>>(
            static_cast<const uint8_t*>(k_segments[i]->data()),
            static_cast<const uint8_t*>(v_segments[i]->data()),
            static_cast<const float*>(key_positions.data()),
            static_cast<const float*>(inv_freq.data()),
            static_cast<uint16_t*>(kv_k_workspace.data()),
            static_cast<uint16_t*>(kv_v_workspace.data()),
            seg_len, offset, total_len);
        offset += seg_len;
    }
    check(hipGetLastError());
    return flash_attention_rect_bf16(q_rot, kv_k_workspace, kv_v_workspace);
}

Tensor h3_attend_with_kvcache_bf16(const Tensor& q_rot,
                                   const std::vector<const Tensor*>& k_segments,
                                   const std::vector<const Tensor*>& v_segments,
                                   const Tensor& key_positions,
                                   const Tensor& inv_freq,
                                   const std::vector<uint8_t>* k_is_roped) {
    if (k_segments.empty() || k_segments.size() != v_segments.size() ||
        q_rot.ndim() != 3 || q_rot.size(0) != 56 || q_rot.size(2) != 128 || q_rot.dtype() != DataType::BF16)
        throw std::invalid_argument("Invalid h3_attend_with_kvcache_bf16 inputs");
    int total_len = 0;
    for (size_t i = 0; i < k_segments.size(); ++i) {
        const auto* ks = k_segments[i];
        const auto* vs = v_segments[i];
        if (!ks || !vs || ks->ndim() != 3 || ks->shape() != vs->shape() ||
            ks->size(0) != 56 || ks->size(2) != 128 || ks->dtype() != DataType::FP8_E4M3)
            throw std::invalid_argument("Invalid FP8 KV segment shape/dtype");
        total_len += static_cast<int>(ks->size(1));
    }
    if (key_positions.shape() != std::vector<int64_t>{total_len, 3} || inv_freq.numel() != 16)
        throw std::invalid_argument("KV key_positions shape mismatch");
    if (kv_workspace_tokens < total_len) {
        kv_k_workspace = Tensor({56, total_len, 128}, DataType::BF16, Backend::CUDA);
        kv_v_workspace = Tensor({56, total_len, 128}, DataType::BF16, Backend::CUDA);
        kv_workspace_tokens = total_len;
    }
    const int64_t active_elems = int64_t(56) * total_len * 128;
    Tensor k_view = kv_k_workspace.reshape({kv_workspace_tokens * 56 * 128})
                        .slice_first_dim(0, active_elems).reshape({56, total_len, 128});
    Tensor v_view = kv_v_workspace.reshape({kv_workspace_tokens * 56 * 128})
                        .slice_first_dim(0, active_elems).reshape({56, total_len, 128});
    int offset = 0;
    for (size_t i = 0; i < k_segments.size(); ++i) {
        const int seg_len = static_cast<int>(k_segments[i]->size(1));
        if (seg_len <= 0) continue;
        const bool already_roped = k_is_roped && i < k_is_roped->size() && (*k_is_roped)[i] != 0;
        if (already_roped) {
            concat_kv_segment_fp8_norope_kernel<<<dim3((seg_len + 31) / 32, 56), 256>>>(
                static_cast<const uint8_t*>(k_segments[i]->data()),
                static_cast<const uint8_t*>(v_segments[i]->data()),
                static_cast<uint16_t*>(k_view.data()),
                static_cast<uint16_t*>(v_view.data()),
                seg_len, offset, total_len);
        } else {
            concat_rope_kv_segment_fp8_kernel<<<dim3(seg_len, 56), 128>>>(
                static_cast<const uint8_t*>(k_segments[i]->data()),
                static_cast<const uint8_t*>(v_segments[i]->data()),
                static_cast<const float*>(key_positions.data()),
                static_cast<const float*>(inv_freq.data()),
                static_cast<uint16_t*>(k_view.data()),
                static_cast<uint16_t*>(v_view.data()),
                seg_len, offset, total_len);
        }
        offset += seg_len;
    }
    check(hipGetLastError());
    return flash_attention_rect_bf16_output(q_rot, k_view, v_view);
}

} // namespace h3::cuda
