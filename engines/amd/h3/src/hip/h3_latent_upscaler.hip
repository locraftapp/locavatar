#include "models/h3_latent_upscaler.h"
#include "core/ops.h"
#include "hip/hip_compat.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace h3 {
namespace {
void ck(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }

__global__ void cast_float_half(const float* x, __half* y, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x)
        y[i] = __float2half_rn(x[i]);
}
__global__ void cast_half_float(const __half* x, float* y, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x) * blockDim.x)
        y[i] = __half2float(x[i]);
}

// General NDHWC FP16 3D convolution via im2col + hipblasGemmEx (zero cuDNN!)
__global__ void im2col_thwc_fp16_kernel(const __half* __restrict__ in, __half* __restrict__ col,
                                        int t, int h, int w, int ci,
                                        int kt, int kh, int kw, int64_t total) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t k_dim = int64_t(kt) * kh * kw * ci;
    const int64_t out_px = idx / k_dim;
    int64_t rem = idx - out_px * k_dim;
    const int c = static_cast<int>(rem % ci); rem /= ci;
    const int kw_i = static_cast<int>(rem % kw); rem /= kw;
    const int kh_i = static_cast<int>(rem % kh);
    const int kt_i = static_cast<int>(rem / kh);
    const int ox = static_cast<int>(out_px % w);
    const int oy = static_cast<int>((out_px / w) % h);
    const int ot = static_cast<int>(out_px / (int64_t(h) * w));
    const int it = ot + kt_i - kt / 2;
    const int iy = oy + kh_i - kh / 2;
    const int ix = ox + kw_i - kw / 2;
    col[idx] = (it >= 0 && it < t && iy >= 0 && iy < h && ix >= 0 && ix < w)
        ? in[(((int64_t(it) * h + iy) * w + ix) * ci) + c]
        : __float2half_rn(0.0f);
}

__global__ void norm(const __half* x, __half* y, const __half* w, const __half* b,
                     const float* modulation, int pixels, int channels) {
    __shared__ double sums[256];
    const int g = blockIdx.x, cpg = channels / 32, n = pixels * cpg, tid = threadIdx.x;
    double sum = 0;
    for (int i = tid; i < n; i += 256) sum += __half2float(x[(i / cpg) * channels + g * cpg + i % cpg]);
    sums[tid] = sum; __syncthreads();
    for (int k = 128; k; k /= 2) { if (tid < k) sums[tid] += sums[tid + k]; __syncthreads(); }
    const float mean = float(sums[0] / n); sum = 0;
    for (int i = tid; i < n; i += 256) { const double d = double(__half2float(x[(i / cpg) * channels + g * cpg + i % cpg])) - mean; sum += d * d; }
    sums[tid] = sum; __syncthreads();
    for (int k = 128; k; k /= 2) { if (tid < k) sums[tid] += sums[tid + k]; __syncthreads(); }
    const float inv = rsqrtf(float(sums[0] / n) + 1e-5f);
    for (int i = tid; i < n; i += 256) {
        const int c = g * cpg + i % cpg, j = (i / cpg) * channels + c;
        float v = __half2float(__float2half_rn((__half2float(x[j]) - mean) * inv * __half2float(w[c]) + __half2float(b[c])));
        if (modulation) { v = __half2float(__float2half_rn(v * (1 + modulation[c]))); v = __half2float(__float2half_rn(v + modulation[channels + c])); }
        y[j] = __float2half_rn(v / (1 + expf(-v)));
    }
}

__global__ void bias_add(__half* x, const __half* b, int64_t n, int c) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(blockDim.x) * gridDim.x)
        x[i] = __float2half_rn(__half2float(x[i]) + __half2float(b[i % c]));
}
__global__ void residual(__half* x, const __half* b, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(blockDim.x) * gridDim.x)
        x[i] = __float2half_rn(__half2float(x[i]) + __half2float(b[i]));
}
__global__ void temporal(const __half* x, __half* y, const __half* w, const __half* b, int t, int h, int wi, int c) {
    int64_t n = int64_t(t) * h * wi * c, plane = int64_t(h) * wi * c;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(blockDim.x) * gridDim.x) {
        int ch = int(i % c), fr = int(i / plane); float v = __half2float(b[ch]);
        for (int k = 0; k < 5; ++k) { int ft = fr + k - 2; if (ft >= 0 && ft < t) v += __half2float(w[ch * 5 + k]) * __half2float(x[i + int64_t(k - 2) * plane]); }
        y[i] = __float2half_rn(v);
    }
}
__global__ void resize(const __half* x, __half* y, int t, int h, int w, int oh, int ow, int c) {
    int64_t n = int64_t(t) * oh * ow * c;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(blockDim.x) * gridDim.x) {
        int ch = int(i % c), xx = int(i / c % ow), yy = int(i / c / ow % oh), fr = int(i / c / ow / oh);
        float px = fmaxf(0, (xx + .5f) * w / ow - .5f), py = fmaxf(0, (yy + .5f) * h / oh - .5f);
        int x0 = min(int(px), w - 1), x1 = min(x0 + 1, w - 1), y0 = min(int(py), h - 1), y1 = min(y0 + 1, h - 1);
        float a = px - x0, b = py - y0;
        const __half* p = x + int64_t(fr) * h * w * c;
        float v = (__half2float(p[(y0 * w + x0) * c + ch]) * (1 - a) + __half2float(p[(y0 * w + x1) * c + ch]) * a) * (1 - b)
                + (__half2float(p[(y1 * w + x0) * c + ch]) * (1 - a) + __half2float(p[(y1 * w + x1) * c + ch]) * a) * b;
        y[i] = __float2half_rn(v);
    }
}
__global__ void whiten(const float* x, __half* y, const float* mean, const float* sd, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(blockDim.x) * gridDim.x) {
        const float m = __half2float(__float2half_rn(mean[i % 24])), s = __half2float(__float2half_rn(sd[i % 24]));
        float a = __half2float(__float2half_rn(x[i])); a = __half2float(__float2half_rn(a - m));
        y[i] = __float2half_rn(a / s);
    }
}
__global__ void unwhiten(const __half* x, float* y, const float* mean, const float* sd, int64_t n) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += int64_t(blockDim.x) * gridDim.x) {
        float v = __half2float(x[i]), m = __half2float(__float2half_rn(mean[i % 24])), s = __half2float(__float2half_rn(sd[i % 24]));
        y[i] = __half2float(__float2half_rn(v * s + m));
    }
}
int grid(int64_t n) { return int(std::min<int64_t>(65535, (n + 255) / 256)); }

Tensor cast(const Tensor& x, DataType type) {
    if (x.dtype() == type) return x;
    Tensor out(x.shape(), type, x.backend());
    if (x.backend() == Backend::CUDA) {
        int blocks = grid(x.numel());
        if (x.dtype() == DataType::FP32 && type == DataType::FP16) cast_float_half<<<blocks, 256>>>((const float*)x.data(), (__half*)out.data(), x.numel());
        else if (x.dtype() == DataType::FP16 && type == DataType::FP32) cast_half_float<<<blocks, 256>>>((const __half*)x.data(), (float*)out.data(), x.numel());
        else throw std::invalid_argument("Unsupported upscaler device cast");
        ck(hipGetLastError());
    } else {
        for (int64_t i = 0; i < x.numel(); ++i) {
            float v = x.dtype() == DataType::FP32 ? ((const float*)x.data())[i] : x.dtype() == DataType::FP16 ? fp16_to_float(((const uint16_t*)x.data())[i]) : bf16_to_float(((const uint16_t*)x.data())[i]);
            if (type == DataType::FP32) ((float*)out.data())[i] = v;
            else if (type == DataType::FP16) ((__half*)out.data())[i] = __float2half_rn(v);
            else throw std::invalid_argument("Unsupported upscaler host cast");
        }
    }
    return out;
}

class Network {
    SafetensorsLoader weights;
    Tensor halfweight(const std::string& key) { return cast(weights.get_tensor(key), DataType::FP16).to_cuda(); }
    Tensor conv(const Tensor& x, const std::string& key) {
        auto host = cast(weights.get_tensor(key + ".weight"), DataType::FP16); auto shape = host.shape();
        const int co = int(shape[0]), ci = int(shape[1]), kt = int(shape[2]), kh = int(shape[3]), kw = int(shape[4]);
        Tensor reordered(shape, DataType::FP16, Backend::CPU);
        auto* dst = static_cast<uint16_t*>(reordered.data()); const auto* src = static_cast<const uint16_t*>(host.data());
        for (int o = 0; o < co; ++o) for (int t = 0; t < kt; ++t) for (int h = 0; h < kh; ++h) for (int w = 0; w < kw; ++w) for (int c = 0; c < ci; ++c)
            dst[((((o * kt + t) * kh + h) * kw + w) * ci + c)] = src[((((o * ci + c) * kt + t) * kh + h) * kw + w)];
        auto filter = reordered.to_cuda(), bias = halfweight(key + ".bias");
        const int t = int(x.size(0)), h = int(x.size(1)), w = int(x.size(2));
        Tensor out({t, h, w, co}, DataType::FP16, Backend::CUDA);
        const int64_t m = int64_t(t) * h * w;
        const int64_t k_dim = int64_t(kt) * kh * kw * ci;
        Tensor col({m, k_dim}, DataType::FP16, Backend::CUDA);
        im2col_thwc_fp16_kernel<<<static_cast<unsigned int>((m * k_dim + 255) / 256), 256>>>(
            static_cast<const __half*>(x.data()), static_cast<__half*>(col.data()), t, h, w, ci, kt, kh, kw, m * k_dim);
        ck(hipGetLastError());
        const float one = 1.0f, zero = 0.0f;
        hipblasHandle_t handle = h3_get_hipblas_handle();
        if (hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, co, int(m), int(k_dim), &one,
                          filter.data(), HIP_R_16F, int(k_dim),
                          col.data(), HIP_R_16F, int(k_dim), &zero,
                          out.data(), HIP_R_16F, co, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS)
            throw std::runtime_error("Upscaler hipBLAS FP16 conv3d failed");
        bias_add<<<grid(out.numel()), 256>>>((__half*)out.data(), (const __half*)bias.data(), out.numel(), co);
        ck(hipGetLastError());
        return out;
    }
    Tensor normalized(const Tensor& x, const std::string& key, const Tensor& modulation = {}) {
        auto w = halfweight(key + ".weight"), b = halfweight(key + ".bias");
        Tensor out(x.shape(), DataType::FP16, Backend::CUDA);
        norm<<<32, 256>>>((const __half*)x.data(), (__half*)out.data(), (const __half*)w.data(), (const __half*)b.data(),
                          modulation.data() ? (const float*)modulation.data() : nullptr, int(x.numel() / x.size(3)), int(x.size(3)));
        ck(hipGetLastError()); return out;
    }
    Tensor linear(const Tensor& x, const std::string& key) {
        auto w = weights.get_tensor_as_float(key + ".weight").to_cuda(), b = weights.get_tensor_as_float(key + ".bias").to_cuda();
        return cast(cast(ops::scaled_linear(x, w, 1, b), DataType::FP16), DataType::FP32);
    }
    Tensor silu(const Tensor& x) {
        auto cpu = x.to_cpu(); auto* v = (float*)cpu.data();
        for (int64_t i = 0; i < cpu.numel(); ++i) v[i] = v[i] / (1 + std::exp(-v[i]));
        return cast(cast(cpu, DataType::FP16), DataType::FP32).to_cuda();
    }
    Tensor block(Tensor x, const Tensor& emb, const std::string& key, bool is_temporal) {
        Tensor y;
        if (is_temporal) {
            auto n = normalized(x, key + ".norm"), w = halfweight(key + ".dwconv.weight"), b = halfweight(key + ".dwconv.bias");
            Tensor d(x.shape(), DataType::FP16, Backend::CUDA);
            temporal<<<grid(x.numel()), 256>>>((const __half*)n.data(), (__half*)d.data(), (const __half*)w.data(), (const __half*)b.data(), int(x.size(0)), int(x.size(1)), int(x.size(2)), int(x.size(3)));
            ck(hipGetLastError()); n = Tensor(); y = conv(d, key + ".pwconv");
        } else {
            auto modulation = linear(silu(emb), key + ".emb_layers.1");
            auto n = normalized(x, key + ".in_layers.0"); auto h = conv(n, key + ".in_layers.2"); n = Tensor();
            n = normalized(h, key + ".out_norm", modulation); h = Tensor(); y = conv(n, key + ".out_layers.2");
        }
        residual<<<grid(x.numel()), 256>>>((__half*)x.data(), (const __half*)y.data(), x.numel());
        ck(hipGetLastError()); return x;
    }
public:
    explicit Network(const std::string& path) { if (!weights.load(path)) throw std::runtime_error("Upscaler safetensors load failed"); }
    Tensor run(Tensor input, int oh, int ow, const std::function<void(const std::string&, const Tensor&)>& progress) {
        Tensor value({1, 1}, DataType::FP32, Backend::CPU);
        *(float*)value.data() = (float(oh) / input.size(1) + float(ow) / input.size(2)) * .5f - 1;
        auto emb = linear(silu(linear(value.to_cuda(), "embed.0")), "embed.2");
        auto x = conv(input, "conv_in"); input = Tensor();
        if (progress) progress("conv_in", x);
        for (const std::string stage : {"in_blocks", "out_blocks"}) {
            if (stage == "out_blocks") {
                Tensor resized({x.size(0), oh, ow, x.size(3)}, DataType::FP16, Backend::CUDA);
                resize<<<grid(resized.numel()), 256>>>((const __half*)x.data(), (__half*)resized.data(), int(x.size(0)), int(x.size(1)), int(x.size(2)), oh, ow, int(x.size(3)));
                ck(hipGetLastError()); x = std::move(resized);
                if (progress) progress("resized", x);
            }
            int slot = 0;
            for (int i = 0; i < 12; ++i) {
                x = block(x, emb, stage + "." + std::to_string(slot++), false);
                if (i % 2 == 0) x = block(x, emb, stage + "." + std::to_string(slot++), true);
            }
            if (progress) progress(stage, x);
        }
        return conv(normalized(x, "norm_out"), "conv_out");
    }
};

} // namespace

Tensor upscale_video_latent(const std::string& weights, const std::string& vae, const Tensor& latent, int height, int width, const std::function<void(const std::string&, const Tensor&)>& progress) {
    if (latent.ndim() != 4 || latent.size(3) != 24 || latent.dtype() != DataType::FP32 || height < 1 || width < 1)
        throw std::invalid_argument("Upscaler requires THWC FP32 latent and positive target");
    SafetensorsLoader v; if (!v.load(vae)) throw std::runtime_error("Upscaler VAE statistics load failed");
    auto mean = v.get_tensor_as_float("latents_mean").to_cuda(), sd = v.get_tensor_as_float("latents_std").to_cuda();
    auto input = latent.to_cuda(); Tensor half(input.shape(), DataType::FP16, Backend::CUDA);
    whiten<<<grid(half.numel()), 256>>>((const float*)input.data(), (__half*)half.data(), (const float*)mean.data(), (const float*)sd.data(), half.numel());
    ck(hipGetLastError()); input = Tensor();
    auto y = Network(weights).run(std::move(half), height, width, progress);
    Tensor out(y.shape(), DataType::FP32, Backend::CUDA);
    unwhiten<<<grid(out.numel()), 256>>>((const __half*)y.data(), (float*)out.data(), (const float*)mean.data(), (const float*)sd.data(), out.numel());
    ck(hipGetLastError()); return out.to_cpu();
}

} // namespace h3
