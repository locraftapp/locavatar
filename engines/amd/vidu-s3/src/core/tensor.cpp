#include "core/tensor.h"
#include "core/hip_runtime_ctx.h"

#include <cstdlib>
#include <cstring>

namespace h3 {
namespace {

int64_t compute_numel(const std::vector<int64_t>& shape) {
    if (shape.empty()) return 0;
    int64_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) throw std::invalid_argument("Negative tensor dimension");
        n *= d;
    }
    return n;
}

} // namespace

Tensor::Tensor(const std::vector<int64_t>& shape, DataType dtype, Backend backend)
    : shape_(shape), numel_(compute_numel(shape)), dtype_(dtype), backend_(backend), device_(0) {
    const size_t bytes = size_bytes();
    if (bytes == 0) return;
    if (backend == Backend::CPU) {
        void* raw = std::malloc(bytes);
        if (!raw) throw std::bad_alloc();
        storage_ = std::shared_ptr<void>(raw, std::free);
        data_ptr_ = raw;
    } else {
        void* raw = gpu_alloc(bytes);
        storage_ = std::shared_ptr<void>(raw, [bytes](void* p) { gpu_free(p, bytes); });
        data_ptr_ = raw;
    }
}

Tensor Tensor::wrap(void* ptr, const std::vector<int64_t>& shape, DataType dtype, Backend backend) {
    Tensor t;
    t.shape_ = shape;
    t.numel_ = compute_numel(shape);
    t.dtype_ = dtype;
    t.backend_ = backend;
    t.device_ = 0;
    t.data_ptr_ = ptr;
    return t;
}

Tensor Tensor::from_storage(std::shared_ptr<void> storage, void* ptr,
                            const std::vector<int64_t>& shape, DataType dtype, Backend backend) {
    Tensor t;
    t.storage_ = std::move(storage);
    t.shape_ = shape;
    t.numel_ = compute_numel(shape);
    t.dtype_ = dtype;
    t.backend_ = backend;
    t.device_ = 0;
    t.data_ptr_ = ptr;
    return t;
}

Tensor Tensor::reshape(const std::vector<int64_t>& new_shape) const {
    std::vector<int64_t> resolved = new_shape;
    int infer_idx = -1;
    int64_t known = 1;
    for (size_t i = 0; i < resolved.size(); ++i) {
        if (resolved[i] == -1) {
            if (infer_idx >= 0) throw std::invalid_argument("Multiple -1 in reshape");
            infer_idx = static_cast<int>(i);
        } else {
            if (resolved[i] < 0) throw std::invalid_argument("Negative dim in reshape");
            known *= resolved[i];
        }
    }
    if (infer_idx >= 0) {
        if (known == 0 || numel_ % known != 0) throw std::invalid_argument("Invalid reshape inference");
        resolved[infer_idx] = numel_ / known;
    } else if (known != numel_) {
        throw std::invalid_argument("Reshape numel mismatch");
    }
    Tensor out = *this;
    out.shape_ = std::move(resolved);
    return out;
}

Tensor Tensor::slice_first_dim(int64_t start, int64_t count) const {
    if (shape_.empty() || start < 0 || count < 0 || start + count > shape_[0]) {
        throw std::out_of_range("slice_first_dim out of range");
    }
    const int64_t stride_elems = (shape_[0] > 0) ? (numel_ / shape_[0]) : 0;
    Tensor out;
    out.storage_ = storage_;
    out.dtype_ = dtype_;
    out.backend_ = backend_;
    out.device_ = device_;
    out.shape_ = shape_;
    out.shape_[0] = count;
    out.numel_ = count * stride_elems;
    out.data_ptr_ = (count > 0 && data_ptr_)
        ? static_cast<char*>(data_ptr_) + static_cast<size_t>(start * stride_elems) * dtype_size(dtype_)
        : nullptr;
    return out;
}

Tensor Tensor::to_hip() const {
    if (!defined()) return {};
    if (backend_ == Backend::HIP) return *this;
    Tensor dst(shape_, dtype_, Backend::HIP);
    if (size_bytes() > 0) {
        hip_check(hipMemcpy(dst.data(), data_ptr_, size_bytes(), hipMemcpyHostToDevice), "Tensor::to_hip");
    }
    return dst;
}

Tensor Tensor::to_cpu() const {
    if (!defined()) return {};
    if (backend_ == Backend::CPU) return clone();
    Tensor dst(shape_, dtype_, Backend::CPU);
    if (size_bytes() > 0) {
        hip_check(hipMemcpy(dst.data(), data_ptr_, size_bytes(), hipMemcpyDeviceToHost), "Tensor::to_cpu");
    }
    return dst;
}

Tensor Tensor::clone() const {
    if (!defined()) return {};
    Tensor dst(shape_, dtype_, backend_);
    if (size_bytes() > 0) {
        if (backend_ == Backend::CPU) {
            std::memcpy(dst.data(), data_ptr_, size_bytes());
        } else {
            hip_check(hipMemcpyAsync(dst.data(), data_ptr_, size_bytes(), hipMemcpyDeviceToDevice, nullptr),
                      "Tensor::clone");
        }
    }
    return dst;
}

void Tensor::zero_() {
    if (!defined() || size_bytes() == 0) return;
    if (backend_ == Backend::CPU) {
        std::memset(data_ptr_, 0, size_bytes());
    } else {
        hip_check(hipMemsetAsync(data_ptr_, 0, size_bytes(), nullptr), "Tensor::zero_");
    }
}

void Tensor::copy_from(const Tensor& src) {
    if (size_bytes() != src.size_bytes()) {
        throw std::invalid_argument("Tensor::copy_from byte size mismatch");
    }
    if (size_bytes() == 0) return;
    if (backend_ == Backend::CPU && src.backend_ == Backend::CPU) {
        std::memcpy(data_ptr_, src.data_ptr_, size_bytes());
    } else if (backend_ == Backend::HIP && src.backend_ == Backend::HIP) {
        hip_check(hipMemcpyAsync(data_ptr_, src.data_ptr_, size_bytes(), hipMemcpyDeviceToDevice, nullptr),
                  "Tensor::copy_from D2D");
    } else if (backend_ == Backend::HIP && src.backend_ == Backend::CPU) {
        hip_check(hipMemcpy(data_ptr_, src.data_ptr_, size_bytes(), hipMemcpyHostToDevice),
                  "Tensor::copy_from H2D");
    } else {
        hip_check(hipMemcpy(data_ptr_, src.data_ptr_, size_bytes(), hipMemcpyDeviceToHost),
                  "Tensor::copy_from D2H");
    }
}

void release_cuda_tensor_cache() {
    release_gpu_cache(false);
}

} // namespace h3
