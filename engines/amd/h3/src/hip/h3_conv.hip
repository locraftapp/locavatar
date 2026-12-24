#include "hip/h3_conv.h"
#include "hip/kernels.h"
#include "hip/hip_compat.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace h3::cuda {
namespace {

void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

void finish() {
    auto e = hipGetLastError();
    if (e == hipSuccess && std::string(linear_math_mode()) == "fp32")
        e = hipStreamSynchronize(nullptr);
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

__global__ void add_bias(float* y, const float* b, int64_t count, int channels, int plane) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) y[i] += b[(i / plane) % channels];
}

// im2col for 2D forward convolution (handles 1D when h=1, kh=1, sh=1, ph=0, dh=1)
// input: [Ci, H, W] -> col: [Ci * Kh * Kw, Oh * Ow]
__global__ void im2col_2d_kernel(const float* __restrict__ in, float* __restrict__ col,
                                 int ci, int h, int w, int kh, int kw,
                                 int sh, int sw, int ph, int pw, int dh, int dw,
                                 int oh, int ow, int64_t total) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t spatial_out = int64_t(oh) * ow;
    const int64_t row = idx / spatial_out; // in [0, ci*kh*kw)
    const int64_t pos = idx % spatial_out;
    const int oy = static_cast<int>(pos / ow);
    const int ox = static_cast<int>(pos % ow);
    const int kx = static_cast<int>(row % kw);
    const int rem = static_cast<int>(row / kw);
    const int ky = rem % kh;
    const int c = rem / kh;
    const int iy = oy * sh - ph + ky * dh;
    const int ix = ox * sw - pw + kx * dw;
    col[idx] = (iy >= 0 && iy < h && ix >= 0 && ix < w)
        ? in[(int64_t(c) * h + iy) * w + ix]
        : 0.0f;
}

// col2im for 2D transposed convolution (handles 1D when h=1, kh=1)
// col: [Co * Kh * Kw, H_in * W_in] -> out: [Co, Oh, Ow] (output-gather to avoid atomics!)
__global__ void col2im_2d_gather_kernel(const float* __restrict__ col, float* __restrict__ out,
                                        int co, int h_in, int w_in, int kh, int kw,
                                        int sh, int sw, int ph, int pw, int dh, int dw,
                                        int oh, int ow, int64_t total) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int ox = static_cast<int>(idx % ow);
    const int64_t rem = idx / ow;
    const int oy = static_cast<int>(rem % oh);
    const int c = static_cast<int>(rem / oh);
    const int64_t in_spatial = int64_t(h_in) * w_in;
    float sum = 0.0f;
    for (int ky = 0; ky < kh; ++ky) {
        const int num_y = oy + ph - ky * dh;
        if (num_y < 0 || (num_y % sh) != 0) continue;
        const int iy = num_y / sh;
        if (iy >= h_in) continue;
        for (int kx = 0; kx < kw; ++kx) {
            const int num_x = ox + pw - kx * dw;
            if (num_x < 0 || (num_x % sw) != 0) continue;
            const int ix = num_x / sw;
            if (ix >= w_in) continue;
            const int64_t col_row = (int64_t(c) * kh + ky) * kw + kx;
            sum += col[col_row * in_spatial + int64_t(iy) * w_in + ix];
        }
    }
    out[idx] = sum;
}

Tensor convolution(const Tensor& input, const Tensor& weight, const Tensor& bias,
                   int stride, int padding, int dilation, bool transpose, bool audio) {
    if (input.backend() != Backend::CUDA || weight.backend() != Backend::CUDA ||
        input.dtype() != DataType::FP32 || weight.dtype() != DataType::FP32 ||
        input.ndim() != 4 || weight.ndim() != 4)
        throw std::invalid_argument("Convolution expects GPU FP32 NCHW/OIHW");
    const int n = static_cast<int>(input.size(0));
    const int ci = static_cast<int>(input.size(1));
    const int h = static_cast<int>(input.size(2));
    const int w = static_cast<int>(input.size(3));
    const int kh = static_cast<int>(weight.size(2));
    const int kw = static_cast<int>(weight.size(3));
    const int co = static_cast<int>(weight.size(transpose ? 1 : 0));
    if (ci != weight.size(transpose ? 0 : 1)) throw std::invalid_argument("Convolution channel mismatch");
    const int sh = audio ? 1 : stride, ph = audio ? 0 : padding, dh = audio ? 1 : dilation;
    const int oh = transpose ? (h - 1) * sh - 2 * ph + dh * (kh - 1) + 1
                             : (h + 2 * ph - dh * (kh - 1) - 1) / sh + 1;
    const int ow = transpose ? (w - 1) * stride - 2 * padding + dilation * (kw - 1) + 1
                             : (w + 2 * padding - dilation * (kw - 1) - 1) / stride + 1;
    if (oh < 1 || ow < 1) throw std::invalid_argument("Convolution output is empty");

    Tensor output({n, co, oh, ow}, DataType::FP32, Backend::CUDA);
    hipblasHandle_t handle = h3_get_hipblas_handle();
    const float one = 1.0f, zero = 0.0f;

    if (!transpose) {
        const int64_t k_dim = int64_t(ci) * kh * kw;
        const int64_t spatial_out = int64_t(oh) * ow;
        Tensor col({k_dim, spatial_out}, DataType::FP32, Backend::CUDA);
        const int64_t col_total = k_dim * spatial_out;
        for (int b = 0; b < n; ++b) {
            const float* in_b = static_cast<const float*>(input.data()) + int64_t(b) * ci * h * w;
            float* out_b = static_cast<float*>(output.data()) + int64_t(b) * co * spatial_out;
            im2col_2d_kernel<<<static_cast<unsigned int>((col_total + 255) / 256), 256>>>(
                in_b, static_cast<float*>(col.data()), ci, h, w, kh, kw,
                sh, stride, ph, padding, dh, dilation, oh, ow, col_total);
            check(hipGetLastError());
            // Row-major out_b[co, spatial_out] = W[co, k_dim] * col[k_dim, spatial_out]
            // Column-major: out_b^T[spatial_out, co] = col^T[spatial_out, k_dim] * W^T[k_dim, co]
            if (hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                             static_cast<int>(spatial_out), co, static_cast<int>(k_dim),
                             &one, static_cast<const float*>(col.data()), static_cast<int>(spatial_out),
                             static_cast<const float*>(weight.data()), static_cast<int>(k_dim),
                             &zero, out_b, static_cast<int>(spatial_out)) != HIPBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("hipBLAS conv2d SGEMM failed");
            }
        }
    } else {
        // weight is [Ci, Co, Kh, Kw]
        const int64_t col_rows = int64_t(co) * kh * kw;
        const int64_t in_spatial = int64_t(h) * w;
        Tensor col({col_rows, in_spatial}, DataType::FP32, Backend::CUDA);
        const int64_t out_total = int64_t(co) * oh * ow;
        for (int b = 0; b < n; ++b) {
            const float* in_b = static_cast<const float*>(input.data()) + int64_t(b) * ci * in_spatial;
            float* out_b = static_cast<float*>(output.data()) + int64_t(b) * out_total;
            // Row-major col[col_rows, in_spatial] = W^T[col_rows, ci] * in_b[ci, in_spatial]
            // Column-major: col^T[in_spatial, col_rows] = in_b^T[in_spatial, ci] * W[ci, col_rows]
            if (hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_T,
                             static_cast<int>(in_spatial), static_cast<int>(col_rows), ci,
                             &one, in_b, static_cast<int>(in_spatial),
                             static_cast<const float*>(weight.data()), static_cast<int>(col_rows),
                             &zero, static_cast<float*>(col.data()), static_cast<int>(in_spatial)) != HIPBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("hipBLAS conv_transpose SGEMM failed");
            }
            col2im_2d_gather_kernel<<<static_cast<unsigned int>((out_total + 255) / 256), 256>>>(
                static_cast<const float*>(col.data()), out_b,
                co, h, w, kh, kw, sh, stride, ph, padding, dh, dilation, oh, ow, out_total);
            check(hipGetLastError());
        }
    }

    if (bias.data()) {
        add_bias<<<static_cast<unsigned int>((output.numel() + 255) / 256), 256>>>(
            static_cast<float*>(output.data()), static_cast<const float*>(bias.data()),
            output.numel(), co, oh * ow);
    }
    finish();
    return output;
}

__global__ void reflect_pad(const float* src, float* dst, int64_t count, int h, int w, int oh, int ow, int left) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int x = int(i % ow) - left, y = int((i / ow) % oh) - left;
    if (x < 0) x = -x;
    if (x >= w) x = 2 * w - 2 - x;
    if (y < 0) y = -y;
    if (y >= h) y = 2 * h - 2 - y;
    dst[i] = src[(i / (oh * ow) * h + y) * w + x];
}

__global__ void norm_silu(const float* src, const float* weight, const float* bias, float* dst, int channels, int plane) {
    __shared__ double sums[256];
    const int group = blockIdx.x, tid = threadIdx.x, cpg = channels / 32, count = cpg * plane;
    const int64_t base = int64_t(group) * count;
    double sum = 0;
    for (int i = tid; i < count; i += 256) sum += src[base + i];
    sums[tid] = sum;
    __syncthreads();
    for (int step = 128; step; step /= 2) { if (tid < step) sums[tid] += sums[tid + step]; __syncthreads(); }
    const float mean = float(sums[0] / count);
    sum = 0;
    for (int i = tid; i < count; i += 256) { double d = double(src[base + i]) - mean; sum += d * d; }
    sums[tid] = sum;
    __syncthreads();
    for (int step = 128; step; step /= 2) { if (tid < step) sums[tid] += sums[tid + step]; __syncthreads(); }
    const float inv = rsqrtf(float(sums[0] / count) + 1e-6f);
    for (int i = tid; i < count; i += 256) {
        int c = (group % 32) * cpg + i / plane;
        float v = (src[base + i] - mean) * inv * weight[c] + bias[c];
        dst[base + i] = v / (1.0f + expf(-v));
    }
}

__global__ void up_snake(const float* x, float* y, const float* alpha, const float* beta, const float* filter, int64_t count, int channels, int length) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int pos = int(i % (length * 2)), c = int((i / (length * 2)) % channels);
    int64_t row = i / (length * 2);
    float sum = 0;
    for (int k = 0; k < 12; ++k) {
        int p = pos + 15 - k;
        if (p % 2 == 0) {
            int j = p / 2 - 5;
            j = max(0, min(length - 1, j));
            sum += x[row * length + j] * filter[k] * 2;
        }
    }
    const float phase = sinf(expf(alpha[c]) * sum);
    y[i] = sum + phase * phase / (expf(beta[c]) + 1e-9f);
}

__global__ void down_filter(const float* x, float* y, const float* filter, int64_t count, int length) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int pos = int(i % length);
    int64_t row = i / length;
    float sum = 0;
    for (int k = 0; k < 12; ++k) {
        int j = max(0, min(2 * length - 1, pos * 2 + k - 5));
        sum += x[row * (length * 2) + j] * filter[k];
    }
    y[i] = sum;
}

__global__ void scale_kernel(const float* x, float* y, int64_t count, float scale, bool clamp) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        float v = x[i] * scale;
        y[i] = clamp ? fminf(1.0f, fmaxf(-1.0f, v)) : v;
    }
}

__global__ void snake_kernel(const float* x, const float* a, float* y, int64_t count, int channels, int length) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float alpha = a[(i / length) % channels], s = sinf(alpha * x[i]);
    y[i] = x[i] + s * s / (alpha + 1e-9f);
}

__global__ void causal_pad3d(const float* x, float* y, int64_t count, int t, int h, int w, int pt, int ph, int pw, int front, int left) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int xx = int(i % pw) - left;
    int yy = int((i / pw) % ph) - left;
    int tt = int((i / (int64_t(pw) * ph)) % pt) - front;
    if (tt < 0) { y[i] = 0; return; }
    if (xx < 0) xx = -xx;
    if (xx >= w) xx = 2 * w - 2 - xx;
    if (yy < 0) yy = -yy;
    if (yy >= h) yy = 2 * h - 2 - yy;
    const int64_t nc = i / (int64_t(pt) * ph * pw);
    y[i] = x[((nc * t + tt) * h + yy) * w + xx];
}

// Per-frame 3D im2col for output time index `ot`:
// input: [Ci, Pt, Ph, Pw] -> col: [Ci * Kt * Kh * Kw, Oh * Ow]
__global__ void im2col_3d_frame_kernel(const float* __restrict__ in, float* __restrict__ col,
                                       int ci, int pt, int ph, int pw,
                                       int kt, int kh, int kw,
                                       int st, int ss, int pad,
                                       int ot, int oh, int ow, int64_t total) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t spatial_out = int64_t(oh) * ow;
    const int64_t row = idx / spatial_out; // in [0, ci*kt*kh*kw)
    const int64_t pos = idx % spatial_out;
    const int oy = static_cast<int>(pos / ow);
    const int ox = static_cast<int>(pos % ow);
    const int kx = static_cast<int>(row % kw);
    int64_t rem = row / kw;
    const int ky = static_cast<int>(rem % kh);
    rem /= kh;
    const int kt_i = static_cast<int>(rem % kt);
    const int c = static_cast<int>(rem / kt);
    const int it = ot * st - pad + kt_i;
    const int iy = oy * ss - pad + ky;
    const int ix = ox * ss - pad + kx;
    col[idx] = (it >= 0 && it < pt && iy >= 0 && iy < ph && ix >= 0 && ix < pw)
        ? in[(((int64_t(c) * pt + it) * ph + iy) * pw + ix)]
        : 0.0f;
}

__global__ void scatter_3d_frame_kernel(const float* __restrict__ frame_out, float* __restrict__ y,
                                        int co, int ot_total, int ot_idx, int64_t spatial_out) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = int64_t(co) * spatial_out;
    if (idx >= total) return;
    const int c = static_cast<int>(idx / spatial_out);
    const int64_t pos = idx % spatial_out;
    y[(int64_t(c) * ot_total + ot_idx) * spatial_out + pos] = frame_out[idx];
}

Tensor conv3d_impl(const Tensor& x, const Tensor& w, const Tensor& bias, int st, int ss, int left, int right, bool causal) {
    if (x.backend() != Backend::CUDA || w.backend() != Backend::CUDA ||
        x.dtype() != DataType::FP32 || w.dtype() != DataType::FP32 ||
        x.ndim() != 5 || w.ndim() != 5 || x.size(1) != w.size(1))
        throw std::invalid_argument("Conv3d requires GPU FP32 NCTHW/OITHW");
    const int n = static_cast<int>(x.size(0));
    const int ci = static_cast<int>(x.size(1));
    const int t = static_cast<int>(x.size(2));
    const int h = static_cast<int>(x.size(3));
    const int wi = static_cast<int>(x.size(4));
    const int kt = static_cast<int>(w.size(2));
    const int kh = static_cast<int>(w.size(3));
    const int kw = static_cast<int>(w.size(4));
    const int front = causal ? kt - 1 : 0;
    const int pt = t + front;
    const int ph = causal ? h + left + right : h;
    const int pw = causal ? wi + left + right : wi;
    Tensor padded = x;
    if (causal) {
        padded = Tensor({n, ci, pt, ph, pw}, DataType::FP32, Backend::CUDA);
        causal_pad3d<<<static_cast<unsigned int>((padded.numel() + 255) / 256), 256>>>(
            static_cast<const float*>(x.data()), static_cast<float*>(padded.data()),
            padded.numel(), t, h, wi, pt, ph, pw, front, left);
        finish();
    }
    const int pad = causal ? 0 : 1;
    const int co = static_cast<int>(w.size(0));
    const int ot = (pt + 2 * pad - kt) / st + 1;
    const int oh = (ph + 2 * pad - kh) / ss + 1;
    const int ow = (pw + 2 * pad - kw) / ss + 1;
    Tensor y({n, co, ot, oh, ow}, DataType::FP32, Backend::CUDA);

    const int64_t k_dim = int64_t(ci) * kt * kh * kw;
    const int64_t spatial_out = int64_t(oh) * ow;
    Tensor col({k_dim, spatial_out}, DataType::FP32, Backend::CUDA);
    Tensor frame_out({co, spatial_out}, DataType::FP32, Backend::CUDA);
    const int64_t col_total = k_dim * spatial_out;
    const int64_t frame_total = int64_t(co) * spatial_out;
    hipblasHandle_t handle = h3_get_hipblas_handle();
    const float one = 1.0f, zero = 0.0f;

    for (int b = 0; b < n; ++b) {
        const float* in_b = static_cast<const float*>(padded.data()) + int64_t(b) * ci * pt * ph * pw;
        float* y_b = static_cast<float*>(y.data()) + int64_t(b) * co * ot * spatial_out;
        for (int ti = 0; ti < ot; ++ti) {
            im2col_3d_frame_kernel<<<static_cast<unsigned int>((col_total + 255) / 256), 256>>>(
                in_b, static_cast<float*>(col.data()), ci, pt, ph, pw,
                kt, kh, kw, st, ss, pad, ti, oh, ow, col_total);
            check(hipGetLastError());
            if (hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                             static_cast<int>(spatial_out), co, static_cast<int>(k_dim),
                             &one, static_cast<const float*>(col.data()), static_cast<int>(spatial_out),
                             static_cast<const float*>(w.data()), static_cast<int>(k_dim),
                             &zero, static_cast<float*>(frame_out.data()), static_cast<int>(spatial_out)) != HIPBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("hipBLAS conv3d SGEMM failed");
            }
            scatter_3d_frame_kernel<<<static_cast<unsigned int>((frame_total + 255) / 256), 256>>>(
                static_cast<const float*>(frame_out.data()), y_b, co, ot, ti, spatial_out);
            check(hipGetLastError());
        }
    }

    if (bias.data()) {
        add_bias<<<static_cast<unsigned int>((y.numel() + 255) / 256), 256>>>(
            static_cast<float*>(y.data()), static_cast<const float*>(bias.data()),
            y.numel(), co, ot * oh * ow);
    }
    finish();
    return y;
}

__global__ void volume_norm_kernel(const float* input, const float* weight, const float* bias,
                                   const float* residual, float* output, int channels, int volume) {
    __shared__ double reduce[256];
    const int lane = threadIdx.x, group_channels = channels / 32;
    const int count = group_channels * volume;
    const int64_t base = int64_t(blockIdx.x) * count;
    double sum = 0;
    for (int index = lane; index < count; index += 256) sum += input[base + index];
    reduce[lane] = sum;
    __syncthreads();
    for (int offset = 128; offset; offset /= 2) {
        if (lane < offset) reduce[lane] += reduce[lane + offset];
        __syncthreads();
    }
    const float mean = float(reduce[0] / count);
    __syncthreads();
    sum = 0;
    for (int index = lane; index < count; index += 256) {
        const double delta = double(input[base + index]) - mean;
        sum += delta * delta;
    }
    reduce[lane] = sum;
    __syncthreads();
    for (int offset = 128; offset; offset /= 2) {
        if (lane < offset) reduce[lane] += reduce[lane + offset];
        __syncthreads();
    }
    const float inv = rsqrtf(float(reduce[0] / count) + 1e-5f);
    for (int index = lane; index < count; index += 256) {
        const int channel = (blockIdx.x % 32) * group_channels + index / volume;
        const auto at = base + index;
        float normalized = fmaf(input[at], inv * weight[channel], fmaf(-mean, inv * weight[channel], bias[channel]));
        if (residual) normalized += residual[at];
        output[at] = normalized / (1.0f + expf(-normalized));
    }
}

__global__ void frame_norm_kernel(const float* x, const float* weight, const float* bias, float* y, int channels, int frames, int plane) {
    __shared__ double reduce[256];
    const int group = blockIdx.x % 32, frame = (blockIdx.x / 32) % frames, batch = blockIdx.x / (32 * frames), tid = threadIdx.x;
    const int cpg = channels / 32, count = cpg * plane;
    const int64_t base = (int64_t(batch) * channels + group * cpg) * frames * plane + frame * plane;
    double sum = 0;
    for (int j = tid; j < count; j += 256) sum += x[base + (j / plane) * frames * plane + j % plane];
    reduce[tid] = sum;
    __syncthreads();
    for (int s = 128; s; s /= 2) { if (tid < s) reduce[tid] += reduce[tid + s]; __syncthreads(); }
    const float mean = float(reduce[0] / count);
    sum = 0;
    for (int j = tid; j < count; j += 256) { double d = double(x[base + (j / plane) * frames * plane + j % plane]) - mean; sum += d * d; }
    reduce[tid] = sum;
    __syncthreads();
    for (int s = 128; s; s /= 2) { if (tid < s) reduce[tid] += reduce[tid + s]; __syncthreads(); }
    const float inv = rsqrtf(float(reduce[0] / count) + 1e-6f);
    for (int j = tid; j < count; j += 256) {
        int64_t i = base + (j / plane) * frames * plane + j % plane;
        int c = group * cpg + j / plane;
        float v = (x[i] - mean) * inv * weight[c] + bias[c];
        y[i] = v / (1.0f + expf(-v));
    }
}

} // namespace

Tensor conv1d(const Tensor& x, const Tensor& w, const Tensor& b, int stride, int padding, int dilation, bool transpose) {
    auto y = convolution(x.reshape({x.size(0), x.size(1), 1, x.size(2)}),
                         w.reshape({w.size(0), w.size(1), 1, w.size(2)}),
                         b, stride, padding, dilation, transpose, true);
    return y.reshape({y.size(0), y.size(1), y.size(3)});
}

Tensor conv2d_reflect(const Tensor& x, const Tensor& w, const Tensor& b, int stride, int left, int right) {
    Tensor padded = x;
    if (left || right) {
        int h = static_cast<int>(x.size(2)), wi = static_cast<int>(x.size(3));
        int oh = h + left + right, ow = wi + left + right;
        padded = Tensor({x.size(0), x.size(1), oh, ow}, DataType::FP32, Backend::CUDA);
        reflect_pad<<<static_cast<unsigned int>((padded.numel() + 255) / 256), 256>>>(
            static_cast<const float*>(x.data()), static_cast<float*>(padded.data()),
            padded.numel(), h, wi, oh, ow, left);
        finish();
    }
    return convolution(padded, w, b, stride, 0, 1, false, false);
}

Tensor conv2d_zero_pad(const Tensor& x, const Tensor& w, const Tensor& bias) {
    return convolution(x, w, bias, 1, 1, 1, false, false);
}

Tensor groupnorm_silu(const Tensor& x, const Tensor& weight, const Tensor& bias) {
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    norm_silu<<<static_cast<unsigned int>(x.size(0) * 32), 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(weight.data()),
        static_cast<const float*>(bias.data()), static_cast<float*>(out.data()),
        static_cast<int>(x.size(1)), static_cast<int>(x.size(2) * x.size(3)));
    finish();
    return out;
}

Tensor alias_free_snake(const Tensor& x, const Tensor& a, const Tensor& b, const Tensor& uf, const Tensor& df) {
    if (x.ndim() != 3 || uf.numel() != 12 || df.numel() != 12)
        throw std::invalid_argument("Invalid audio activation");
    Tensor up({x.size(0), x.size(1), x.size(2) * 2}, DataType::FP32, Backend::CUDA), out(x.shape(), DataType::FP32, Backend::CUDA);
    up_snake<<<static_cast<unsigned int>((up.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), static_cast<float*>(up.data()),
        static_cast<const float*>(a.data()), static_cast<const float*>(b.data()),
        static_cast<const float*>(uf.data()), up.numel(), static_cast<int>(x.size(1)), static_cast<int>(x.size(2)));
    down_filter<<<static_cast<unsigned int>((out.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(up.data()), static_cast<float*>(out.data()),
        static_cast<const float*>(df.data()), out.numel(), static_cast<int>(x.size(2)));
    finish();
    return out;
}

Tensor scale_values(const Tensor& x, float scale, bool clamp) {
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    scale_kernel<<<static_cast<unsigned int>((x.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), static_cast<float*>(out.data()), x.numel(), scale, clamp);
    finish();
    return out;
}

Tensor snake1d(const Tensor& x, const Tensor& a) {
    if (x.ndim() != 3 || a.numel() != x.size(1)) throw std::invalid_argument("Invalid Snake1d dimensions");
    Tensor y(x.shape(), DataType::FP32, Backend::CUDA);
    snake_kernel<<<static_cast<unsigned int>((x.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(a.data()),
        static_cast<float*>(y.data()), x.numel(), static_cast<int>(x.size(1)), static_cast<int>(x.size(2)));
    finish();
    return y;
}

Tensor conv3d_causal(const Tensor& x, const Tensor& w, const Tensor& bias, int st, int ss, int left, int right) {
    return conv3d_impl(x, w, bias, st, ss, left, right, true);
}

Tensor conv3d_zero_pad(const Tensor& x, const Tensor& w, const Tensor& bias) {
    return conv3d_impl(x, w, bias, 1, 1, 0, 0, false);
}

Tensor volume_groupnorm_silu(const Tensor& x, const Tensor& w, const Tensor& b, const Tensor& residual) {
    if (x.ndim() != 5 || x.size(1) % 32 || w.numel() != x.size(1) || b.numel() != x.size(1) ||
        (residual.data() && residual.shape() != x.shape()))
        throw std::invalid_argument("Invalid volume GroupNorm shape");
    Tensor output(x.shape(), DataType::FP32, Backend::CUDA);
    volume_norm_kernel<<<static_cast<unsigned int>(x.size(0) * 32), 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(w.data()),
        static_cast<const float*>(b.data()), static_cast<const float*>(residual.data()),
        static_cast<float*>(output.data()), static_cast<int>(x.size(1)),
        static_cast<int>(x.size(2) * x.size(3) * x.size(4)));
    finish();
    return output;
}

Tensor frame_groupnorm_silu(const Tensor& x, const Tensor& w, const Tensor& b) {
    if (x.ndim() != 5 || x.size(1) % 32 || w.numel() != x.size(1) || b.numel() != x.size(1))
        throw std::invalid_argument("Invalid frame GroupNorm shape");
    Tensor y(x.shape(), DataType::FP32, Backend::CUDA);
    frame_norm_kernel<<<static_cast<unsigned int>(x.size(0) * x.size(2) * 32), 256>>>(
        static_cast<const float*>(x.data()), static_cast<const float*>(w.data()),
        static_cast<const float*>(b.data()), static_cast<float*>(y.data()),
        static_cast<int>(x.size(1)), static_cast<int>(x.size(2)), static_cast<int>(x.size(3) * x.size(4)));
    finish();
    return y;
}

} // namespace h3::cuda
