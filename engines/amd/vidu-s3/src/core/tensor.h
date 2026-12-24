#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace h3 {

enum class DataType {
    FP32,
    FP16,
    BF16,
    INT8,
    UINT8,
    INT16,
    INT32,
    INT64,
    BOOL
};

enum class Backend {
    CPU,
    HIP,
    CUDA = HIP // alias for readability across ported model files
};

inline size_t dtype_size(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:  return 4;
        case DataType::FP16:  return 2;
        case DataType::BF16:  return 2;
        case DataType::INT8:  return 1;
        case DataType::UINT8: return 1;
        case DataType::INT16: return 2;
        case DataType::INT32: return 4;
        case DataType::INT64: return 8;
        case DataType::BOOL:  return 1;
    }
    throw std::runtime_error("Unknown DataType");
}

inline float bf16_to_float(uint16_t bits) {
    uint32_t u = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t float_to_bf16(float value) {
    uint32_t u;
    std::memcpy(&u, &value, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u); // NaN
    uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7fffu + lsb) >> 16);
}

inline float fp16_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t float_to_fp16(float value) {
    uint32_t x;
    std::memcpy(&x, &value, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t half_mant = (mant + round_bit - 1 + ((mant >> shift) & 1u)) >> shift;
        return uint16_t(sign | half_mant);
    }
    if (exp >= 31) {
        if ((x & 0x7fffffffu) > 0x7f800000u) return uint16_t(sign | 0x7e00u); // NaN
        return uint16_t(sign | 0x7c00u); // Inf
    }
    uint32_t rounded = mant + 0x00000fffu + ((mant >> 13) & 1u);
    if (rounded & 0x00800000u) {
        rounded = 0;
        ++exp;
        if (exp >= 31) return uint16_t(sign | 0x7c00u);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (rounded >> 13));
}

class Tensor {
public:
    Tensor() = default;
    Tensor(const std::vector<int64_t>& shape, DataType dtype, Backend backend = Backend::CPU);

    // Non-owning view wrapping an existing pointer (CPU or HIP).
    static Tensor wrap(void* ptr, const std::vector<int64_t>& shape, DataType dtype, Backend backend);
    // Owning view sharing an existing storage block (e.g., GPU arena slab).
    static Tensor from_storage(std::shared_ptr<void> storage, void* ptr,
                               const std::vector<int64_t>& shape, DataType dtype, Backend backend);

    void* data() { return data_ptr_; }
    const void* data() const { return data_ptr_; }
    bool defined() const { return data_ptr_ != nullptr; }
    explicit operator bool() const { return defined(); }

    DataType dtype() const { return dtype_; }
    Backend backend() const { return backend_; }
    int device() const { return device_; }
    bool is_contiguous() const { return true; }

    const std::vector<int64_t>& shape() const { return shape_; }
    int ndim() const { return static_cast<int>(shape_.size()); }
    int64_t size(int dim) const {
        if (dim < 0) dim += ndim();
        if (dim < 0 || dim >= ndim()) throw std::out_of_range("Tensor::size dim out of range");
        return shape_[dim];
    }
    int64_t numel() const { return numel_; }
    size_t size_bytes() const { return static_cast<size_t>(numel_) * dtype_size(dtype_); }

    Tensor reshape(const std::vector<int64_t>& new_shape) const;
    Tensor slice_first_dim(int64_t start, int64_t count) const;

    Tensor to_hip() const;
    Tensor to_cuda() const { return to_hip(); }
    Tensor to_cpu() const;
    Tensor clone() const;
    void zero_();

    // Convenience copy from another contiguous tensor of same size_bytes.
    void copy_from(const Tensor& src);

private:
    std::shared_ptr<void> storage_;
    void* data_ptr_ = nullptr;
    std::vector<int64_t> shape_;
    int64_t numel_ = 0;
    DataType dtype_ = DataType::FP32;
    Backend backend_ = Backend::CPU;
    int device_ = 0;
};

void release_cuda_tensor_cache();

} // namespace h3
