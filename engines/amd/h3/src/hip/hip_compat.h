#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>

#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>

namespace h3 {

// WDDM-safe GPU memory info (caps total to 29 GiB on Windows Radeon 8060S APU)
// and live/peak GPU memory tracking from our size-class allocator + DXGI.
void h3_gpu_mem_get_info(size_t* free_bytes, size_t* total_bytes);
size_t h3_gpu_live_bytes();
size_t h3_gpu_peak_bytes();
void h3_gpu_reset_peak_bytes();
size_t h3_dxgi_gpu_usage_bytes();
size_t h3_dxgi_gpu_peak_bytes();
void h3_dxgi_reset_peak_bytes();
void h3_gpu_trim_cache();

// Reusable hipBLAS handle (per-thread, default stream)
hipblasHandle_t h3_get_hipblas_handle();

} // namespace h3

#ifdef __HIPCC__

namespace h3::hip_dev {

using Bf16x16 = short __attribute__((ext_vector_type(16), aligned(16)));
using Half16  = _Float16 __attribute__((ext_vector_type(16), aligned(16)));
using Acc8    = float __attribute__((ext_vector_type(8)));
using I32x4   = int32_t __attribute__((ext_vector_type(4), aligned(16)));
using I32x2   = int32_t __attribute__((ext_vector_type(2), aligned(8)));
using IAcc8   = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float v) {
    uint32_t u = __float_as_uint(v);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Software FP8 E4M3FN <-> FP32 conversion matching CUDA __nv_fp8_e4m3 (bias=7, max=448, no Inf, NaN=0x7f/0xff)
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t value) {
    const uint32_t sign = (static_cast<uint32_t>(value) & 0x80u) << 24;
    const uint32_t exp = (value >> 3) & 0x0Fu;
    const uint32_t mant = value & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        // Subnormal: mant * 2^-9
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return (value & 0x80u) ? -mag : mag;
    }
    if (exp == 0x0Fu && mant == 0x07u) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    const uint32_t f32_exp = (exp + 120u) << 23; // 127 - 7 = 120
    const uint32_t f32_mant = mant << 20;
    return __uint_as_float(sign | f32_exp | f32_mant);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    uint32_t bits = __float_as_uint(v);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    // NaN -> 0x7F
    if (abs_bits > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    // Clamp >= 448.0f (0x43E00000) -> 0x7E (max finite E4M3FN)
    if (abs_bits >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    // Small / subnormal (< 2^-6 = 0x3C800000)
    if (abs_bits < 0x3C800000u) {
        // Subnormal step is 2^-9 = 1/512; round to nearest even
        const float scaled = fabsf(v) * 512.0f;
        int q = __float2int_rn(scaled);
        if (q <= 0) return sign;
        if (q >= 8) return static_cast<uint8_t>(sign | 0x08u); // rounds up to smallest normal (exp=1, mant=0)
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    // Normal range: round mantissa bits [22:20] with RNE
    const uint32_t exp_unbiased = (abs_bits >> 23) - 120u; // in [1..15]
    const uint32_t mant = abs_bits & 0x007FFFFFu;
    const uint32_t round_bit = 1u << 19;
    const uint32_t lsb = (mant >> 20) & 1u;
    uint32_t rounded = (mant + (round_bit - 1u) + lsb) >> 20;
    uint32_t final_exp = exp_unbiased;
    if (rounded >= 8u) {
        rounded = 0u;
        ++final_exp;
    }
    if (final_exp > 15u || (final_exp == 15u && rounded >= 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (final_exp << 3) | rounded);
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

} // namespace h3::hip_dev

#endif // __HIPCC__
