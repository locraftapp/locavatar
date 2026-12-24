#include "hip/h3_lora_merge.h"
#include "hip/h3_kernels.h"
#include "hip/hip_compat.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>

namespace h3::cuda {
namespace {

using h3::hip_dev::bf16_u16_to_f32;
using h3::hip_dev::f32_to_bf16_u16;
using h3::hip_dev::f32_to_fp8_e4m3;
using h3::hip_dev::fp8_e4m3_to_f32;

void ck(hipError_t x) { if (x != hipSuccess) throw std::runtime_error(hipGetErrorString(x)); }
void cb(hipblasStatus_t x) { if (x != HIPBLAS_STATUS_SUCCESS) throw std::runtime_error("LoRA merge hipBLAS failed"); }

__device__ float h(float x) { return __half2float(__float2half_rn(x)); }

__global__ void f32_from_bf16(const uint16_t* x, float* y, int64_t n) {
    int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i < n) y[i] = bf16_u16_to_f32(x[i]);
}

__global__ void merged_kernel(const uint8_t* w, const float* delta, __half* dst, int64_t n, float scale, float factor, unsigned* maxbits) {
    __shared__ unsigned maxima[256];
    int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    unsigned local = 0;
    if (i < n) {
        float base = h(fp8_e4m3_to_f32(w[i]) * scale);
        float v = h(base + h(delta[i] * factor));
        dst[i] = __float2half_rn(v);
        if (!isfinite(v)) atomicExch(maxbits + 1, 1u);
        else local = __float_as_uint(fabsf(v));
    }
    maxima[threadIdx.x] = local;
    __syncthreads();
    for (unsigned offset = 128; offset; offset >>= 1) {
        if (threadIdx.x < offset) maxima[threadIdx.x] = max(maxima[threadIdx.x], maxima[threadIdx.x + offset]);
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(maxbits, maxima[0]);
}

__global__ void scale_kernel(const unsigned* maxbits, float* scale) {
    float s = __uint_as_float(*maxbits) * (1.f / 448.f);
    *scale = 1.f / fminf(65504.f, fmaxf(-65504.f, 1.f / s));
}

__device__ uint8_t round_fp8(float v, unsigned rng) {
    float av = fabsf(v);
    float exponent = fminf(15.f, fmaxf(0.f, h(floorf(h(log2f(av))) + 7.f)));
    bool normal = exponent != 0;
    float mantissa = normal ? h(h(h(av / h(exp2f(h(exponent - 7.f)))) - 1.f) * 8.f) : h(av / (1.f / 512.f));
    mantissa = h(mantissa + h(float(rng) * (1.f / 256.f)));
    mantissa = h(floorf(mantissa) / 8.f);
    float value = normal ? h(h(exp2f(h(exponent - 7.f))) * h(1.f + mantissa)) : h((1.f / 64.f) * mantissa);
    value = h((v > 0 ? 1.f : v < 0 ? -1.f : 0.f) * value);
    value = fminf(448.f, fmaxf(-448.f, value));
    return f32_to_fp8_e4m3(value);
}

__device__ uint4 philox(uint64_t sequence, uint64_t iteration, uint64_t seed) {
    uint4 c = make_uint4(uint32_t(iteration), uint32_t(iteration >> 32), uint32_t(sequence), uint32_t(sequence >> 32));
    uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
    for (int i = 0; i < 10; ++i) {
        uint32_t a = c.x * 0xd2511f53u, b = c.z * 0xcd9e8d57u;
        c = make_uint4(__umulhi(c.z, 0xcd9e8d57u) ^ c.y ^ k0, b, __umulhi(c.x, 0xd2511f53u) ^ c.w ^ k1, a);
        k0 += 0x9e3779b9u; k1 += 0xbb67ae85u;
    }
    return c;
}

__global__ void quant_kernel(const __half* input, uint8_t* q, uint8_t* rng_out, int64_t n, const float* scale, uint64_t seed, int rng_stride) {
    int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    uint64_t sequence = i % rng_stride, iteration = i / (int64_t(rng_stride) * 4);
    int lane = int((i / rng_stride) % 4);
    uint4 rv = philox(sequence, iteration, seed);
    unsigned vals[4] = {rv.x, rv.y, rv.z, rv.w};
    unsigned u = vals[lane] % 256;
    float v = h(__half2float(input[i]) * h(1.f / (*scale)));
    q[i] = round_fp8(v, u);
    if (rng_out) rng_out[i] = uint8_t(u);
}

uint32_t seed_key(std::string key) {
    uint32_t c = 0xffffffff;
    for (unsigned char b : key) { c ^= b; for (int j = 0; j < 8; ++j) c = (c & 1) ? (c >> 1) ^ 0xedb88320 : c >> 1; }
    return c ^ 0xffffffff;
}

__global__ void decode_fp8_to_bf16_scaled(const uint8_t* src, uint16_t* dst, int64_t n, const float* scale) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_u16(fp8_e4m3_to_f32(src[i]) * (*scale));
}

__global__ void cast_f32_to_bf16(const float* src, uint16_t* dst, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_u16(src[i]);
}

__global__ void swiglu_f32(const float* x, float* out, int64_t count, int inner) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t base = (i / inner) * 2 * inner + i % inner;
    const float gate = x[base];
    out[i] = (gate / (1.0f + expf(-gate))) * x[base + inner];
}

} // namespace

MergedFp8Weight merge_lora_fp8(const Tensor& base, float base_scale,
                               const Tensor& down, const Tensor& up, float factor,
                               const std::string& key) {
    auto valid = [](const Tensor& t) {
        return t.data() && t.backend() == Backend::CUDA && t.ndim() == 2 && t.is_contiguous() &&
               t.size(0) > 0 && t.size(1) > 0 && t.size(0) <= std::numeric_limits<int>::max() && t.size(1) <= std::numeric_limits<int>::max();
    };
    if (!valid(base) || !valid(down) || !valid(up) || base.dtype() != DataType::FP8_E4M3 ||
        down.dtype() != DataType::BF16 || up.dtype() != DataType::BF16 ||
        down.size(1) != base.size(1) || up.size(0) != base.size(0) || up.size(1) != down.size(0) ||
        !std::isfinite(base_scale) || base_scale <= 0 || !std::isfinite(factor) || key.empty())
        throw std::invalid_argument("Invalid resident FP8 LoRA merge operands");
    const int n = int(base.size(0)), k = int(base.size(1)), r = int(down.size(0));
    Tensor uf(up.shape(), DataType::FP32, Backend::CUDA), df(down.shape(), DataType::FP32, Backend::CUDA);
    Tensor delta(base.shape(), DataType::FP32, Backend::CUDA), merged(base.shape(), DataType::FP16, Backend::CUDA);
    Tensor maxbits({2}, DataType::FP32, Backend::CUDA);
    MergedFp8Weight result{Tensor(base.shape(), DataType::FP8_E4M3, Backend::CUDA), Tensor({1}, DataType::FP32, Backend::CUDA)};
    f32_from_bf16<<<static_cast<unsigned int>((up.numel() + 255) / 256), 256>>>((const uint16_t*)up.data(), (float*)uf.data(), up.numel());
    f32_from_bf16<<<static_cast<unsigned int>((down.numel() + 255) / 256), 256>>>((const uint16_t*)down.data(), (float*)df.data(), down.numel());
    hipblasHandle_t handle = h3_get_hipblas_handle();
    const float one = 1, zero = 0;
    cb(hipblasSgemm(handle, HIPBLAS_OP_N, HIPBLAS_OP_N, k, n, r, &one, (const float*)df.data(), k, (const float*)uf.data(), r, &zero, (float*)delta.data(), k));
    ck(hipMemset(maxbits.data(), 0, maxbits.size_bytes()));
    merged_kernel<<<static_cast<unsigned int>((base.numel() + 255) / 256), 256>>>((const uint8_t*)base.data(), (const float*)delta.data(), (__half*)merged.data(), base.numel(), base_scale, factor, (unsigned*)maxbits.data());
    unsigned invalid = 0;
    ck(hipMemcpy(&invalid, (unsigned*)maxbits.data() + 1, sizeof(invalid), hipMemcpyDeviceToHost));
    if (invalid) throw std::runtime_error("Nonfinite FP16 resident LoRA merged weight");
    scale_kernel<<<1, 1>>>((unsigned*)maxbits.data(), (float*)result.scale.data());
    hipDeviceProp_t prop{}; int device = 0; ck(hipGetDevice(&device)); ck(hipGetDeviceProperties(&prop, device));
    const int rng_grid = int(std::min<int64_t>((base.numel() + 255) / 256, int64_t(prop.multiProcessorCount) * (prop.maxThreadsPerMultiProcessor / 256)));
    quant_kernel<<<static_cast<unsigned int>((base.numel() + 255) / 256), 256>>>((const __half*)merged.data(), (uint8_t*)result.weight.data(), nullptr, base.numel(), (const float*)result.scale.data(), seed_key(key), rng_grid * 256);
    ck(hipGetLastError());
    return result;
}

static Tensor merged_fp8_linear_impl(const Tensor& input, const MergedFp8Weight& weight, float /*activation_scale*/, bool swiglu) {
    const int m = int(input.size(0)), k = int(input.size(1)), n = int(weight.weight.size(0));
    Tensor w_bf16({n, k}, DataType::BF16, Backend::CUDA);
    Tensor x_bf16({m, k}, DataType::BF16, Backend::CUDA);
    decode_fp8_to_bf16_scaled<<<static_cast<unsigned int>((weight.weight.numel() + 255) / 256), 256>>>(
        static_cast<const uint8_t*>(weight.weight.data()), static_cast<uint16_t*>(w_bf16.data()),
        weight.weight.numel(), static_cast<const float*>(weight.scale.data()));
    cast_f32_to_bf16<<<static_cast<unsigned int>((input.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(input.data()), static_cast<uint16_t*>(x_bf16.data()), input.numel());
    Tensor full_out({m, n}, DataType::FP32, Backend::CUDA);
    hipblasHandle_t handle = h3_get_hipblas_handle();
    const float one = 1.0f, zero = 0.0f;
    cb(hipblasGemmEx(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, n, m, k, &one,
                     w_bf16.data(), HIP_R_16BF, k, x_bf16.data(), HIP_R_16BF, k, &zero,
                     full_out.data(), HIP_R_32F, n, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    if (!swiglu) return full_out;
    Tensor out({m, n / 2}, DataType::FP32, Backend::CUDA);
    swiglu_f32<<<static_cast<unsigned int>((out.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(full_out.data()), static_cast<float*>(out.data()), out.numel(), n / 2);
    ck(hipGetLastError());
    return out;
}

Tensor merged_fp8_linear(const Tensor& input, const MergedFp8Weight& weight, float activation_scale) {
    return merged_fp8_linear_impl(input, weight, activation_scale, false);
}

Tensor merged_fp8_linear_swiglu(const Tensor& input, const MergedFp8Weight& weight, float activation_scale) {
    if (weight.weight.ndim() != 2 || weight.weight.size(0) % 2)
        throw std::invalid_argument("SwiGLU projection requires even width");
    return merged_fp8_linear_impl(input, weight, activation_scale, true);
}

} // namespace h3::cuda
