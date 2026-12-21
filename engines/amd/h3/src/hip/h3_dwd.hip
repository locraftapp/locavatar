#include "models/h3_dwd.h"
#include "models/model_loader.h"
#include "core/ops.h"
#include "hip/h3_kernels.h"
#include "hip/kernels.h"
#include "hip/flash_attention.h"
#include "hip/hip_compat.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <stdexcept>

namespace h3 {
namespace {

using h3::hip_dev::f32_to_bf16_u16;

void checked(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }

Tensor ints(const std::vector<int>& v) {
    Tensor x({int64_t(v.size() * sizeof(int))}, DataType::UINT8, Backend::CPU);
    std::memcpy(x.data(), v.data(), x.size_bytes());
    return x.to_cuda();
}

__global__ void dwd_norm_kernel(const float* x, const float* mods, float* y, int n) {
    __shared__ float a[256], b[256];
    const int r = blockIdx.x, j = threadIdx.x;
    float sum = 0, sq = 0;
    for (int c = j; c < n; c += 256) { float v = x[int64_t(r) * n + c]; sum += v; sq += v * v; }
    a[j] = sum; b[j] = sq; __syncthreads();
    for (int s = 128; s; s /= 2) { if (j < s) { a[j] += a[j + s]; b[j] += b[j + s]; } __syncthreads(); }
    const float mean = a[0] / n, inv = rsqrtf(fmaxf(0.f, b[0] / n - mean * mean) + 1e-5f);
    for (int c = j; c < n; c += 256) y[int64_t(r) * n + c] = (x[int64_t(r) * n + c] - mean) * inv * (1 + mods[c]) + mods[n + c];
}

__global__ void expand_kernel(const float* expanded, float* x, int t, int h, int w) {
    int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.x, total = int64_t(t) * h * w * 4 * 2048;
    if (i >= total) return;
    const int c = int(i % 2048); int64_t p = i / 2048; const int xx = int(p % (w * 2)); p /= w * 2;
    const int yy = int(p % (h * 2)), tt = int(p / (h * 2));
    const int src = ((tt * h + yy / 2) * w + xx / 2) * 8192 + (yy % 2 * 2 + xx % 2) * 2048 + c;
    const int64_t dst = (int64_t(tt) * (h * 2) * (w * 2) + tt / 5 * 5 + yy * (w * 2) + xx) * 2048 + c;
    x[dst] = expanded[src];
}

__global__ void prepare_kernel(const float* qkv, const float* pos, uint16_t* q, uint16_t* k, uint16_t* v, int rows) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float qv[64], kv[64], qs[64], ks[64];
    const int64_t src = int64_t(r) * 6144 + h * 192 + d;
    float a = qkv[src], b = qkv[src + 64]; qs[d] = a * a; ks[d] = b * b;
    __syncthreads();
    for (int s = 32; s; s /= 2) { if (d < s) { qs[d] += qs[d + s]; ks[d] += ks[d + s]; } __syncthreads(); }
    qv[d] = a * rsqrtf(qs[0] / 64 + 1e-5f); kv[d] = b * rsqrtf(ks[0] / 64 + 1e-5f); __syncthreads();
    a = qv[d]; b = kv[d];
    if (d < 48) {
        int j = d % 24, other = d < 24 ? d + 24 : d - 24;
        float angle = pos[r * 3 + j / 8] * powf(100.f, -float(j % 8) / 8), sn, cs; sincosf(angle, &sn, &cs);
        a = a * cs + (d < 24 ? -1.f : 1.f) * qv[other] * sn;
        b = b * cs + (d < 24 ? -1.f : 1.f) * kv[other] * sn;
    }
    const int64_t dst = (int64_t(h) * rows + r) * 64 + d;
    q[dst] = f32_to_bf16_u16(a); k[dst] = f32_to_bf16_u16(b); v[dst] = f32_to_bf16_u16(qkv[src + 128]);
}

__global__ void gather_kernel(const uint16_t* src, const int* ids, uint16_t* dst, int n, int total) {
    const int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < int64_t(32) * n * 64) {
        int d = int(i % 64), r = int((i / 64) % n), h = int(i / (n * 64));
        dst[i] = src[(int64_t(h) * total + ids[r]) * 64 + d];
    }
}

__global__ void scatter_kernel(const float* src, const int* ids, float* dst, int n) {
    const int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < int64_t(n) * 2048) dst[int64_t(ids[i / 2048]) * 2048 + i % 2048] = src[i];
}

__global__ void pixels_kernel(const float* patches, float* pixels, int count, int H, int W, int /*block_t*/, bool first, int frame_offset) {
    int64_t i = int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= int64_t(count) * H * 16 * W * 16 * 3) return;
    const int c = int(i % 3); int64_t p = i / 3; const int x = int(p % (W * 16)); p /= W * 16;
    const int y = int(p % (H * 16)), f = int(p / (H * 16));
    int t = first ? 0 : f / 4, dt = first ? 0 : f % 4, pt = first ? 1 : 4;
    int64_t token = ((int64_t(t) * H + y / 16) * W + x / 16);
    const int col = ((c * pt + dt) * 16 + y % 16) * 16 + x % 16;
    float val = patches[token * (3 * pt * 256) + col];
    const float means[3] = {-.03f, -.088f, -.188f}, stds[3] = {.458f, .448f, .45f};
    pixels[(int64_t(frame_offset) * H * 16 * W * 16 * 3) + i] = (fminf(1.f, fmaxf(-1.f, val * stds[c] + means[c])) + 1) * .5f;
}

struct Window { Tensor qi, ki; int nq, nk; };
struct PersistentDwdCache {
    std::string path;
    SafetensorsLoader weights;
    std::unordered_map<std::string, Tensor> tensors;
};
thread_local PersistentDwdCache persistent_dwd;

} // namespace

void clear_h3_dwd_cache() {
    persistent_dwd.tensors.clear();
    persistent_dwd.path.clear();
}

Tensor decode_h3_dwd(const std::string& path, const Tensor& input, const Tensor& time, int T, int LH, int LW, int frames, const std::function<void(int)>& progress) {
    if (T < 1 || LH % 2 || LW % 2 || input.shape() != std::vector<int64_t>{int64_t(T) * (LH / 2) * (LW / 2), 5376} || time.numel() != 8)
        throw std::invalid_argument("Invalid DWD feature geometry");
    const int H = LH, W = LW, HW = H * W, nb = (T + 4) / 5, rows = T * HW + nb * 5;
    const int expected = 4 * T - 3 * nb;
    if (expected != frames) throw std::invalid_argument("DWD frame count mismatch");
    if (persistent_dwd.path != path) {
        persistent_dwd.tensors.clear();
        if (!persistent_dwd.weights.load(path)) throw std::runtime_error("DWD adapter load failed");
        persistent_dwd.weights.enable_mmap_cuda();
        persistent_dwd.path = path;
    }
    auto& weights = persistent_dwd.weights;
    auto& cache = persistent_dwd.tensors;
    auto load = [&](const std::string& n, bool fp = false) {
        const auto key = n + (fp ? ":float" : "");
        auto i = cache.find(key);
        if (i != cache.end()) return i->second;
        auto x = fp ? weights.get_tensor_as_float(n).to_cuda() : weights.get_tensor_cuda(n);
        cache.emplace(key, x);
        return x;
    };
    auto project = [&](const Tensor& x, const std::string& p) {
        auto w = load(p + ".weight");
        if (w.dtype() == DataType::INT8) {
            auto m = weights.get_tensor(p + ".comfy_quant");
            const auto* s = static_cast<const char*>(m.data());
            auto policy = nlohmann::json::parse(s, s + m.numel());
            if (policy.value("format", "") != "int8_tensorwise" || !policy.value("convrot", false) || policy.value("convrot_groupsize", 0) != 256)
                throw std::runtime_error("Unsupported DWD ConvRot format");
            return cuda::convrot_linear(x, w, load(p + ".weight_scale", true), load(p + ".bias", true));
        }
        return ops::scaled_linear(x, w, 1.f, load(p + ".bias", true));
    };
    auto tc = time.to_cpu(); auto* tv = static_cast<float*>(tc.data());
    for (int i = 0; i < 8; ++i) tv[i] = tv[i] / (1 + std::exp(-tv[i]));
    auto mods = project(tc.to_cuda().reshape({1, 8}), "dwd_norm_out.linear");
    auto features = input.to_cuda(); Tensor normalized(features.shape(), DataType::FP32, Backend::CUDA);
    dwd_norm_kernel<<<static_cast<unsigned int>(features.size(0)), 256>>>((const float*)features.data(), (const float*)mods.data(), (float*)normalized.data(), 5376);
    checked(hipGetLastError()); features = Tensor();
    Tensor hidden = zeros({rows, 2048}, DataType::FP32, Backend::CUDA);
    auto expanded = project(normalized, "dwd_pixel_refiner.feature_expand"); normalized = Tensor();
    expand_kernel<<<static_cast<unsigned int>((expanded.numel() + 255) / 256), 256>>>((const float*)expanded.data(), (float*)hidden.data(), T, H / 2, W / 2);
    checked(hipGetLastError()); expanded = Tensor();
    auto regs = load("dwd_pixel_refiner.register_tokens", true);
    std::vector<int> starts; for (int b = 0; b <= nb; ++b) starts.push_back(std::min(b * 5, T) * HW + b * 5);
    for (int b = 0; b < nb; ++b) checked(hipMemcpy((float*)hidden.data() + int64_t(starts[b + 1] - 5) * 2048, regs.data(), regs.size_bytes(), hipMemcpyDeviceToDevice));
    std::vector<Window> windows[2]; Tensor positions[2];
    for (int sh = 0; sh < 2; ++sh) {
        int shift = sh * 8, st = sh * 2;
        Tensor pos = zeros({rows, 3}, DataType::FP32, Backend::CPU); auto* p = (float*)pos.data();
        auto index = [&](int t, int y, int x) { return t * HW + (t / 5) * 5 + y * W + x; };
        for (int t = 0; t < T; ++t) for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
            int r = index(t, y, x);
            p[r * 3] = (((t + st) % 5 + .5f) / 5 * 2 - 1) * 6.28318530718f;
            p[r * 3 + 1] = (((y + shift) % 16 + .5f) / 16 * 2 - 1) * 6.28318530718f;
            p[r * 3 + 2] = (((x + shift) % 16 + .5f) / 16 * 2 - 1) * 6.28318530718f;
        }
        positions[sh] = pos.to_cuda();
        for (int tl = -st; tl < T; tl += 5) for (int yl = -shift; yl < H; yl += 16) for (int xl = -shift; xl < W; xl += 16) {
            int lo = std::max(0, tl), hi = std::min(T, tl + 5); std::vector<int> qi;
            for (int t = lo; t < hi; ++t) for (int y = std::max(0, yl); y < std::min(H, yl + 16); ++y) for (int x = std::max(0, xl); x < std::min(W, xl + 16); ++x) qi.push_back(index(t, y, x));
            auto ki = qi; for (int b = lo / 5; b <= (hi - 1) / 5; ++b) for (int g = 0; g < 5; ++g) ki.push_back(starts[b + 1] - 5 + g);
            windows[sh].push_back({ints(qi), ints(ki), int(qi.size()), int(ki.size())});
        }
        for (int b = 0; b < nb; ++b) {
            std::vector<int> qi, ki;
            for (int g = 0; g < 5; ++g) qi.push_back(starts[b + 1] - 5 + g);
            for (int r = starts[b]; r < starts[b + 1]; ++r) ki.push_back(r);
            windows[sh].push_back({ints(qi), ints(ki), 5, int(ki.size())});
        }
    }
    for (int li = 0; li < 8; ++li) {
        const auto p = "dwd_pixel_refiner.blocks." + std::to_string(li);
        Tensor q({32, rows, 64}, DataType::BF16, Backend::CUDA), k(q.shape(), DataType::BF16, Backend::CUDA), v(q.shape(), DataType::BF16, Backend::CUDA);
        for (int b = 0; b < nb; ++b) {
            int r0 = starts[b], r1 = starts[b + 1], n = r1 - r0;
            auto qkv = project(cuda::h3_rms_norm(hidden.slice_first_dim(r0, n), load(p + ".norm1.weight", true)), p + ".attn.to_qkv");
            Tensor bq({32, n, 64}, DataType::BF16, Backend::CUDA), bk(bq.shape(), DataType::BF16, Backend::CUDA), bv(bq.shape(), DataType::BF16, Backend::CUDA);
            prepare_kernel<<<dim3(n, 32), 64>>>((const float*)qkv.data(), (const float*)positions[li % 2].slice_first_dim(r0, n).data(), (uint16_t*)bq.data(), (uint16_t*)bk.data(), (uint16_t*)bv.data(), n);
            checked(hipGetLastError());
            Tensor* dsts[3] = {&q, &k, &v}; Tensor* srcs[3] = {&bq, &bk, &bv};
            for (int j = 0; j < 3; ++j) checked(hipMemcpy2D((char*)dsts[j]->data() + r0 * 64 * 2, rows * 64 * 2, srcs[j]->data(), n * 64 * 2, n * 64 * 2, 32, hipMemcpyDeviceToDevice));
        }
        Tensor attended({rows, 2048}, DataType::FP32, Backend::CUDA);
        for (const auto& win : windows[li % 2]) {
            auto gather = [&](const Tensor& src, const Tensor& ids, int n) {
                Tensor out({32, n, 64}, DataType::BF16, Backend::CUDA);
                gather_kernel<<<static_cast<unsigned int>((out.numel() + 255) / 256), 256>>>((const uint16_t*)src.data(), (const int*)ids.data(), (uint16_t*)out.data(), n, rows);
                checked(hipGetLastError()); return out;
            };
            auto qq = gather(q, win.qi, win.nq), kk = gather(k, win.ki, win.nk), vv = gather(v, win.ki, win.nk);
            auto out = cuda::flash_attention_rect_bf16(qq, kk, vv);
            scatter_kernel<<<static_cast<unsigned int>((out.numel() + 255) / 256), 256>>>((const float*)out.data(), (const int*)win.qi.data(), (float*)attended.data(), win.nq);
            checked(hipGetLastError());
        }
        q = Tensor(); k = Tensor(); v = Tensor();
        for (int b = 0; b < nb; ++b) {
            int r0 = starts[b], n = starts[b + 1] - r0; auto x = hidden.slice_first_dim(r0, n);
            auto y = cuda::scaled_residual(x, project(attended.slice_first_dim(r0, n), p + ".attn.to_out"), load(p + ".scale1", true));
            for (int r = 0; r < n; r += 1024) {
                int c = std::min(1024, n - r); auto z = y.slice_first_dim(r, c);
                auto ff = project(cuda::h3_rms_norm(z, load(p + ".norm2.weight", true)), p + ".ff.w1");
                auto branch = project(cuda::h3_swiglu(ff), p + ".ff.w2");
                auto result = cuda::scaled_residual(z, branch, load(p + ".scale2", true));
                checked(hipMemcpy((float*)hidden.data() + int64_t(r0 + r) * 2048, result.data(), result.size_bytes(), hipMemcpyDeviceToDevice));
            }
        }
        if (progress) progress(li);
    }
    Tensor pixels({frames, H * 16, W * 16, 3}, DataType::FP32, Backend::CPU); int frame = 0;
    for (int b = 0; b < nb; ++b) {
        int n = (starts[b + 1] - starts[b] - 5) / HW;
        auto norm = ops::layer_norm(hidden.slice_first_dim(starts[b], n * HW), load("dwd_pixel_refiner.norm_out.weight", true), load("dwd_pixel_refiner.norm_out.bias", true), 1e-5f);
        auto first = project(norm.slice_first_dim(0, HW), "dwd_pixel_refiner.first_frame_proj_out");
        Tensor block({1 + (n - 1) * 4, H * 16, W * 16, 3}, DataType::FP32, Backend::CUDA);
        pixels_kernel<<<static_cast<unsigned int>((int64_t(H) * W * 256 * 3 + 255) / 256), 256>>>((const float*)first.data(), (float*)block.data(), 1, H, W, n, true, 0);
        if (n > 1) {
            auto patches = project(norm.slice_first_dim(HW, (n - 1) * HW), "dwd_pixel_refiner.proj_out");
            pixels_kernel<<<static_cast<unsigned int>((int64_t(n - 1) * 4 * H * W * 256 * 3 + 255) / 256), 256>>>((const float*)patches.data(), (float*)block.data(), (n - 1) * 4, H, W, n, false, 1);
        }
        checked(hipGetLastError()); auto cpu = block.to_cpu();
        std::memcpy((float*)pixels.data() + int64_t(frame) * H * 16 * W * 16 * 3, cpu.data(), cpu.size_bytes());
        frame += 1 + (n - 1) * 4;
    }
    return pixels;
}

} // namespace h3
