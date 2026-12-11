#include "models/vidu_avatar.h"
#include "core/hip_runtime_ctx.h"
#include "hip/hip_ops.h"
#include "hip/gfx1151_wmma.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdexcept>

namespace vidu {
using h3::Backend;
using h3::DataType;
using BF16 = __hip_bfloat16;

namespace {
constexpr int threads = 256;
constexpr int backbone_group = 128;

inline void check_hip(hipError_t status) {
    h3::hip_check(status, "vidu_avatar");
}

inline int blocks_for(int64_t count) { return static_cast<int>((count + threads - 1) / threads); }

__device__ __forceinline__ BF16 bf16_add(BF16 a, BF16 b) {
    return __float2bfloat16(__bfloat162float(a) + __bfloat162float(b));
}

__global__ void unpack_int4_kernel(const uint8_t* __restrict__ packed, const __half* __restrict__ scale,
                                   BF16* __restrict__ weight, int64_t count) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const unsigned pair = packed[index];
    const float factor = __half2float(scale[index / (backbone_group / 2)]);
    weight[2 * index] = __float2bfloat16((int((pair & 15u) ^ 8u) - 8) * factor);
    weight[2 * index + 1] = __float2bfloat16((int((pair >> 4) ^ 8u) - 8) * factor);
}

__global__ void unpack_w8_kernel(const int8_t* __restrict__ weight, const float* __restrict__ scales,
                                 BF16* __restrict__ output, int64_t count, int group_size) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) output[index] = __float2bfloat16(float(weight[index]) * scales[index / group_size]);
}

__global__ void frame_pack(const float* input, float* output, int64_t count, int channels, int frames, int plane) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const auto frame = (index / (int64_t(plane) * channels)) % frames;
    const auto channel = (index / plane) % channels;
    const auto batch = index / (int64_t(plane) * channels * frames);
    output[index] = input[((batch * channels + channel) * frames + frame) * plane + index % plane];
}

__global__ void shuffle(const float* input, float* output, int64_t count, int channels, int frames, int height, int width) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const auto xpos = index % (2 * width), ypos = (index / (2 * width)) % (2 * height);
    const auto frame_channel = index / (4 * height * width);
    const auto frame = frame_channel % frames, channel = (frame_channel / frames) % channels;
    const auto batch = frame_channel / (channels * frames);
    const auto expanded = 4 * channel + 2 * (ypos % 2) + xpos % 2;
    output[index] = input[(((batch * frames + frame) * 4 * channels + expanded) * height + ypos / 2) * width + xpos / 2];
}

__global__ void bilinear_skip(const float* input, const float* skip, float* output, int64_t count, int height, int width) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float xpos = fmaxf(0.f, (index % (2 * width)) * 0.5f - 0.25f);
    const float ypos = fmaxf(0.f, ((index / (2 * width)) % (2 * height)) * 0.5f - 0.25f);
    const int left = int(xpos), top = int(ypos), right = min(left + 1, width - 1), bottom = min(top + 1, height - 1);
    const float horizontal = xpos - left, vertical = ypos - top;
    const auto* plane = skip + (index / (4 * height * width)) * height * width;
    const float upper = (1.f - horizontal) * plane[top * width + left] + horizontal * plane[top * width + right];
    const float lower = (1.f - horizontal) * plane[bottom * width + left] + horizontal * plane[bottom * width + right];
    output[index] = input[index] + ((1.f - vertical) * upper + vertical * lower);
}

__global__ void vae_rms_norm_bf16_cl_kernel(const BF16* __restrict__ input, const BF16* __restrict__ gamma,
                                            BF16* __restrict__ output, int64_t pixels, int channels, bool apply_silu) {
    const int64_t p = int64_t(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= pixels) return;
    const int lane = threadIdx.x & 31;
    const BF16* src = input + p * channels;
    BF16* dst = output + p * channels;
    if (channels <= 512) {
        float vals[16];
        float sum = 0.f;
        int n = 0;
        for (int c = lane; c < channels; c += 32, ++n) {
            const float v = __bfloat162float(src[c]);
            vals[n] = v;
            sum += v * v;
        }
        for (int off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
        const float inv = sqrtf(float(channels)) / fmaxf(sqrtf(sum), 1e-12f);
        n = 0;
        for (int c = lane; c < channels; c += 32, ++n) {
            float v = vals[n] * inv * __bfloat162float(gamma[c]);
            if (apply_silu) v = v / (1.f + expf(-v));
            dst[c] = __float2bfloat16(v);
        }
        return;
    }
    float sum = 0.f;
    for (int c = lane; c < channels; c += 32) {
        const float v = __bfloat162float(src[c]);
        sum += v * v;
    }
    for (int off = 16; off; off >>= 1) sum += __shfl_xor(sum, off, 32);
    const float inv = sqrtf(float(channels)) / fmaxf(sqrtf(sum), 1e-12f);
    for (int c = lane; c < channels; c += 32) {
        float v = __bfloat162float(src[c]) * inv * __bfloat162float(gamma[c]);
        if (apply_silu) v = v / (1.f + expf(-v));
        dst[c] = __float2bfloat16(v);
    }
}

__global__ void vae_temporal_unpack_bf16_cl_kernel(const BF16* __restrict__ input, BF16* __restrict__ output,
                                                   int frames, int plane, int depth) {
    const int64_t total = int64_t(frames) * 2 * plane * depth;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = static_cast<int>(idx % depth);
    const int64_t rem = idx / depth;
    const int p = static_cast<int>(rem % plane);
    const int64_t f2 = rem / plane;
    const int tr = static_cast<int>(f2 & 1);
    const int f = static_cast<int>(f2 >> 1);
    output[idx] = input[(int64_t(f) * plane + p) * (2 * depth) + tr * depth + d];
}

__global__ void vae_add_upsample_shortcut_bf16_cl_kernel(const BF16* __restrict__ input, BF16* __restrict__ dst,
                                                         int in_c, int out_c, int out_frames, int skip_frames,
                                                         int temporal, int in_h, int in_w, int repeat_factor) {
    const int out_h = in_h * 2, out_w = in_w * 2;
    const int64_t total = int64_t(out_frames) * out_h * out_w * out_c;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d = static_cast<int>(idx % out_c);
    const int64_t p = idx / out_c;
    const int ox = static_cast<int>(p % out_w);
    const int64_t p2 = p / out_w;
    const int oy = static_cast<int>(p2 % out_h);
    const int ot = static_cast<int>(p2 / out_h);
    const int tf = ot + skip_frames;
    const int it = tf / temporal;
    const int tr = tf % temporal;
    const int iy = oy >> 1, hy = oy & 1;
    const int ix = ox >> 1, wx = ox & 1;
    const int c_rep = ((d * temporal + tr) * 2 + hy) * 2 + wx;
    const int ic = c_rep / repeat_factor;
    const int64_t src_idx = ((int64_t(it) * in_h + iy) * in_w + ix) * in_c + ic;
    dst[idx] = bf16_add(dst[idx], input[src_idx]);
}

__global__ void vae_decode_finalize_bf16_cl_kernel(const BF16* __restrict__ input, float* __restrict__ output,
                                                   int frames, int in_h, int in_w) {
    const int out_h = in_h * 2, out_w = in_w * 2;
    const int64_t plane_out = int64_t(out_h) * out_w;
    const int64_t total_px = int64_t(frames) * plane_out;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_px) return;
    const int f = static_cast<int>(idx / plane_out);
    const int64_t p = idx % plane_out;
    const int oy = static_cast<int>(p / out_w), ox = static_cast<int>(p % out_w);
    const int iy = oy >> 1, hy = oy & 1;
    const int ix = ox >> 1, wx = ox & 1;
    const BF16* src = input + ((int64_t(f) * in_h + iy) * in_w + ix) * 12;
    float* dst_frame = output + int64_t(f) * 3 * plane_out + p;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float v = __bfloat162float(src[c * 4 + wx * 2 + hy]);
        dst_frame[c * plane_out] = fminf(1.f, fmaxf(-1.f, v));
    }
}

__global__ void pixel_shuffle_2x_prelu_nhwc_kernel(const __half* __restrict__ input, const __half* __restrict__ slope,
                                                   __half* __restrict__ output, int batch, int out_c,
                                                   int in_h, int in_w, int slope_count) {
    const int64_t total = int64_t(batch) * in_h * 2 * in_w * 2 * out_c;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % out_c);
    const int64_t p = idx / out_c;
    const int ow = static_cast<int>(p % (in_w * 2));
    const int64_t p2 = p / (in_w * 2);
    const int oh = static_cast<int>(p2 % (in_h * 2));
    const int b = static_cast<int>(p2 / (in_h * 2));
    const int ih = oh >> 1, iw = ow >> 1;
    const int phase = ((oh & 1) << 1) | (ow & 1);
    const int ic = c * 4 + phase;
    const int64_t in_idx = ((int64_t(b) * in_h + ih) * in_w + iw) * (out_c * 4) + ic;
    if (!slope) {
        output[idx] = input[in_idx];
        return;
    }
    float v = __half2float(input[in_idx]);
    if (v < 0.f) v *= __half2float(slope[slope_count == 1 ? 0 : c]);
    output[idx] = __float2half(v);
}

__global__ void prelu_inplace_nhwc_kernel(__half* __restrict__ data, const __half* __restrict__ slope,
                                          int64_t total, int channels, int slope_count) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % channels);
    float v = __half2float(data[idx]);
    if (v < 0.f) {
        v *= __half2float(slope[slope_count == 1 ? 0 : c]);
        data[idx] = __float2half(v);
    }
}

__global__ void concat_nhwc_fp16_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                                        __half* __restrict__ out, int64_t pixels, int channels) {
    const int64_t total = pixels * (channels * 2);
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t p = idx / (channels * 2);
    const int c = static_cast<int>(idx % (channels * 2));
    out[idx] = (c < channels) ? a[p * channels + c] : b[p * channels + (c - channels)];
}

__global__ void nanovsr_finalize_2x_kernel(const __half* __restrict__ conv_nhwc, const __half* __restrict__ in_nchw,
                                           float* __restrict__ out_nchw, int in_h, int in_w,
                                           int y_out_start, int y_out_count, int src_row_offset) {
    const int out_h = in_h * 2, out_w = in_w * 2;
    const int64_t plane_out = int64_t(out_h) * out_w;
    const int64_t plane_in = int64_t(in_h) * in_w;
    const int64_t strip_pixels = int64_t(y_out_count) * out_w;
    const int64_t local_p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (local_p >= strip_pixels) return;
    const int local_y = static_cast<int>(local_p / out_w);
    const int ow = static_cast<int>(local_p % out_w);
    const int oh = y_out_start + local_y;
    const int64_t p = int64_t(oh) * out_w + ow;
    const float sy = fmaxf(0.f, fminf(float(in_h - 1), (oh + 0.5f) * 0.5f - 0.5f));
    const float sx = fmaxf(0.f, fminf(float(in_w - 1), (ow + 0.5f) * 0.5f - 0.5f));
    const int y0 = int(sy), x0 = int(sx);
    const int y1 = min(y0 + 1, in_h - 1), x1 = min(x0 + 1, in_w - 1);
    const float wy = sy - y0, wx = sx - x0;
    const float w00 = (1.f - wy) * (1.f - wx), w01 = (1.f - wy) * wx;
    const float w10 = wy * (1.f - wx), w11 = wy * wx;
    const int64_t i00 = int64_t(y0) * in_w + x0;
    const int64_t i01 = int64_t(y0) * in_w + x1;
    const int64_t i10 = int64_t(y1) * in_w + x0;
    const int64_t i11 = int64_t(y1) * in_w + x1;
    const __half* cptr = conv_nhwc + (int64_t(src_row_offset + local_y) * out_w + ow) * 3;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        const __half* ch = in_nchw + c * plane_in;
        const float bil = w00 * __half2float(ch[i00]) + w01 * __half2float(ch[i01]) +
                          w10 * __half2float(ch[i10]) + w11 * __half2float(ch[i11]);
        const float v = __half2float(cptr[c]) + bil;
        out_nchw[c * plane_out + p] = v * 2.f - 1.f;
    }
}
} // namespace

Tensor kernels::bf16_linear(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    return h3::hip::bf16_linear(input, weight, bias);
}

void unpack_int4(const void* packed, const void* scale, void* output, int64_t count) {
    unpack_int4_kernel<<<blocks_for(count), threads>>>(
        static_cast<const uint8_t*>(packed), static_cast<const __half*>(scale),
        static_cast<BF16*>(output), count);
    check_hip(hipGetLastError());
}

Tensor w4a16(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    const int M = static_cast<int>(input.size(0));
    const int K = static_cast<int>(input.size(1));
    const int N = static_cast<int>(weight.size(0));
    Tensor out({M, N}, DataType::BF16, Backend::HIP);
    if (h3::hip::wmma::supported() && (K % 128 == 0)) {
        h3::hip::wmma::w4a16_bf16_gemm(input.data(), weight.data(), scale.data(), bias.data(), out.data(), M, N, K);
        return out;
    }
    void* scratch = h3::gpu_unpack_scratch(size_t(N) * K * sizeof(BF16));
    unpack_int4(weight.data(), scale.data(), scratch, weight.numel());
    h3::hip::bf16_linear_raw(input.data(), scratch, bias.data(), out.data(), M, N, K);
    return out;
}

Tensor w8a16(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    const int M = static_cast<int>(input.size(0));
    const int K = static_cast<int>(input.size(1));
    const int N = static_cast<int>(weight.size(0));
    const int group_size = static_cast<int>(weight.size(1) / scale.size(1));
    Tensor out({M, N}, DataType::BF16, Backend::HIP);
    if (h3::hip::wmma::supported() && (group_size == 64 || group_size == 128) && (K % group_size == 0)) {
        h3::hip::wmma::w8a16_bf16_gemm(input.data(), weight.data(), scale.data(), bias.data(), out.data(), M, N, K, group_size);
        return out;
    }
    void* scratch = h3::gpu_unpack_scratch(size_t(N) * K * sizeof(BF16));
    unpack_w8_kernel<<<blocks_for(weight.numel()), threads>>>(
        static_cast<const int8_t*>(weight.data()), static_cast<const float*>(scale.data()),
        static_cast<BF16*>(scratch), weight.numel(), group_size);
    check_hip(hipGetLastError());
    h3::hip::bf16_linear_raw(input.data(), scratch, bias.data(), out.data(), M, N, K);
    return out;
}

Tensor w8a16_swiglu(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias) {
    auto activated = kernels::swiglu(input);
    return w8a16(activated, weight, scale, bias);
}

Tensor frames_to_batch(const Tensor& input) {
    Tensor output({input.size(0) * input.size(2), input.size(1), input.size(3), input.size(4)},
                  DataType::FP32, Backend::HIP);
    frame_pack<<<blocks_for(input.numel()), threads>>>(
        static_cast<const float*>(input.data()), static_cast<float*>(output.data()),
        input.numel(), static_cast<int>(input.size(1)), static_cast<int>(input.size(2)),
        static_cast<int>(input.size(3) * input.size(4)));
    check_hip(hipGetLastError());
    return output;
}

Tensor spatial_shuffle_2x(const Tensor& input, int64_t batch, int64_t frames) {
    Tensor output({batch, input.size(1) / 4, frames, 2 * input.size(2), 2 * input.size(3)},
                  DataType::FP32, Backend::HIP);
    shuffle<<<blocks_for(input.numel()), threads>>>(
        static_cast<const float*>(input.data()), static_cast<float*>(output.data()),
        output.numel(), static_cast<int>(output.size(1)), static_cast<int>(frames),
        static_cast<int>(input.size(2)), static_cast<int>(input.size(3)));
    check_hip(hipGetLastError());
    return output;
}

Tensor add_bilinear_2x(const Tensor& input, const Tensor& skip) {
    Tensor output(input.shape(), DataType::FP32, Backend::HIP);
    bilinear_skip<<<blocks_for(input.numel()), threads>>>(
        static_cast<const float*>(input.data()), static_cast<const float*>(skip.data()),
        static_cast<float*>(output.data()), output.numel(),
        static_cast<int>(skip.size(3)), static_cast<int>(skip.size(4)));
    check_hip(hipGetLastError());
    return output;
}

void vae_rms_norm_bf16_cl(const void* input, const void* gamma, void* output,
                          int64_t pixels, int channels, bool apply_silu) {
    const int warps_per_block = threads / 32;
    const int64_t blocks = (pixels + warps_per_block - 1) / warps_per_block;
    vae_rms_norm_bf16_cl_kernel<<<static_cast<int>(blocks), threads>>>(
        static_cast<const BF16*>(input), static_cast<const BF16*>(gamma),
        static_cast<BF16*>(output), pixels, channels, apply_silu);
    check_hip(hipGetLastError());
}

void vae_temporal_unpack_bf16_cl(const void* input, void* output, int frames, int height, int width, int depth) {
    const int plane = height * width;
    const int64_t total = int64_t(frames) * 2 * plane * depth;
    vae_temporal_unpack_bf16_cl_kernel<<<blocks_for(total), threads>>>(
        static_cast<const BF16*>(input), static_cast<BF16*>(output), frames, plane, depth);
    check_hip(hipGetLastError());
}

void vae_add_upsample_shortcut_bf16_cl(const void* input, void* dst, int in_channels, int out_channels,
                                       int in_frames, int out_frames, int skip_frames, int temporal,
                                       int in_h, int in_w) {
    (void)in_frames;
    const int repeat_factor = (out_channels * temporal * 4) / in_channels;
    const int64_t total = int64_t(out_frames) * (in_h * 2) * (in_w * 2) * out_channels;
    vae_add_upsample_shortcut_bf16_cl_kernel<<<blocks_for(total), threads>>>(
        static_cast<const BF16*>(input), static_cast<BF16*>(dst),
        in_channels, out_channels, out_frames, skip_frames, temporal, in_h, in_w, repeat_factor);
    check_hip(hipGetLastError());
}

void vae_decode_finalize_bf16_cl_to_fp32_nchw(const void* input, float* output, int frames, int in_h, int in_w) {
    const int64_t total_px = int64_t(frames) * (in_h * 2) * (in_w * 2);
    vae_decode_finalize_bf16_cl_kernel<<<blocks_for(total_px), threads>>>(
        static_cast<const BF16*>(input), output, frames, in_h, in_w);
    check_hip(hipGetLastError());
}

void pixel_shuffle_2x_prelu_nhwc_fp16(const void* input, const void* slope, void* output,
                                      int batch, int out_channels, int in_h, int in_w, int slope_count) {
    const int64_t total = int64_t(batch) * in_h * 2 * in_w * 2 * out_channels;
    pixel_shuffle_2x_prelu_nhwc_kernel<<<blocks_for(total), threads>>>(
        static_cast<const __half*>(input), static_cast<const __half*>(slope),
        static_cast<__half*>(output), batch, out_channels, in_h, in_w, slope_count);
    check_hip(hipGetLastError());
}

void prelu_inplace_nhwc_fp16(void* data, const void* slope, int64_t pixels, int channels, int slope_count) {
    const int64_t total = pixels * channels;
    prelu_inplace_nhwc_kernel<<<blocks_for(total), threads>>>(
        static_cast<__half*>(data), static_cast<const __half*>(slope), total, channels, slope_count);
    check_hip(hipGetLastError());
}

void concat_nhwc_fp16(const void* a, const void* b, void* out, int64_t pixels, int channels) {
    const int64_t total = pixels * (channels * 2);
    concat_nhwc_fp16_kernel<<<blocks_for(total), threads>>>(
        static_cast<const __half*>(a), static_cast<const __half*>(b),
        static_cast<__half*>(out), pixels, channels);
    check_hip(hipGetLastError());
}

void nanovsr_finalize_2x_fp16_to_fp32_nchw(const void* conv_nhwc, const void* in_nchw, float* out_nchw,
                                           int in_h, int in_w,
                                           int y_out_start, int y_out_count, int src_row_offset) {
    if (y_out_count < 0) y_out_count = in_h * 2;
    const int64_t strip_pixels = int64_t(y_out_count) * (in_w * 2);
    nanovsr_finalize_2x_kernel<<<blocks_for(strip_pixels), threads>>>(
        static_cast<const __half*>(conv_nhwc), static_cast<const __half*>(in_nchw), out_nchw,
        in_h, in_w, y_out_start, y_out_count, src_row_offset);
    check_hip(hipGetLastError());
}

} // namespace vidu
