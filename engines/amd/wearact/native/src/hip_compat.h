#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <string>

namespace wearact {

using bf16_t = uint16_t;
using fp8_e4m3_t = uint8_t;

#if defined(__HIPCC__)
using Acc8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using Bf16x16 = __attribute__((__vector_size__(16 * sizeof(short)))) short;
#endif

__host__ __device__ inline float bf16_to_f32(bf16_t bits) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
#else
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

__host__ __device__ inline bf16_t f32_to_bf16(float value) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t u = __float_as_uint(value);
#else
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
#endif
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<bf16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<bf16_t>(u >> 16);
}

// IEEE-compatible FP8 E4M3fn (bias=7, max=448.0, no inf, 0x7f/0xff = NaN)
__host__ __device__ inline float fp8_e4m3_to_f32(fp8_e4m3_t v) {
    const uint32_t sign = (static_cast<uint32_t>(v) & 0x80u) << 24;
    const uint32_t exp = (static_cast<uint32_t>(v) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(v) & 0x07u;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal: mant * 2^-9
            float f = static_cast<float>(mant) * (1.0f / 512.0f);
            return sign ? -f : f;
        }
    } else if (exp == 15 && mant == 7) {
        bits = sign | 0x7FC00000u;
    } else {
        const uint32_t f_exp = (exp + 120u) << 23;
        const uint32_t f_mant = mant << 20;
        bits = sign | f_exp | f_mant;
    }
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

__host__ __device__ inline fp8_e4m3_t f32_to_fp8_e4m3(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t u = __float_as_uint(x);
#else
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
#endif
    const uint32_t sign = (u >> 24) & 0x80u;
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return static_cast<fp8_e4m3_t>(sign | 0x7fu); // NaN
    if (abs_u >= 0x43e00000u) return static_cast<fp8_e4m3_t>(sign | 0x7eu); // clamp to +-448.0
    if (abs_u < 0x3a800000u) return static_cast<fp8_e4m3_t>(sign);          // underflow to +-0

    int32_t exp = static_cast<int32_t>((abs_u >> 23) & 0xffu) - 127 + 7;
    uint32_t mant = abs_u & 0x007fffffu;
    if (exp <= 0) {
        // subnormal: implicit leading 1 shifted right by (1 - exp) + 20
        const uint32_t shift = static_cast<uint32_t>(21 - exp);
        const uint32_t sig = mant | 0x00800000u;
        const uint32_t half = 1u << (shift - 1);
        uint32_t q = (sig + half - 1u + ((sig >> shift) & 1u)) >> shift;
        if (q >= 8u) return static_cast<fp8_e4m3_t>(sign | 0x08u); // rounded up to min normal
        return static_cast<fp8_e4m3_t>(sign | q);
    }
    // normal: round 23-bit mantissa to 3 bits (RNE)
    uint32_t q = (mant + 0x0007ffffu + ((mant >> 20) & 1u)) >> 20;
    if (q >= 8u) {
        q = 0;
        ++exp;
    }
    if (exp >= 15 && q >= 7u) {
        exp = 15;
        q = 6u; // 448.0
    }
    return static_cast<fp8_e4m3_t>(sign | (static_cast<uint32_t>(exp) << 3) | q);
}

inline void hip_check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
    }
}

double query_dxgi_vram_used_gib();

}  // namespace wearact
