#include "tensor.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <numeric>
#include <cstring>
#include <cmath>
#include <limits>
#include <algorithm>
#include <cstring>
#include <cstddef>
#include <mutex>
#include <string>
#include <vector>

namespace h3 {

namespace {

// cudaMallocAsync already has a device pool, but every Tensor still pays a
// runtime allocation/free call.  For the normal single-threaded default
// stream path, an explicit bounded pointer cache removes that API churn while
// preserving stream ordering: a returned block is only reused by later work
// queued on the same legacy default stream.  The cache is opt-in because its
// resident bytes count against cudaMemGetInfo and therefore affect admission
// decisions on small GPUs.
struct CachedCudaBlock {
    void* ptr = nullptr;
    size_t bytes = 0;
};
std::mutex cuda_cache_mutex;
std::vector<CachedCudaBlock> cuda_cache;
thread_local CudaWeightSet* weight_set = nullptr;
thread_local void* current_stream = nullptr;
size_t cuda_cache_bytes = 0;
size_t cuda_cache_limit_override = 0;
size_t cuda_cache_limit() { return cuda_cache_limit_override; }
void* acquire_cuda_block(size_t bytes) {
    const size_t limit = cuda_cache_limit();
    if (limit == 0) return nullptr;
    std::lock_guard<std::mutex> lock(cuda_cache_mutex);
    size_t best = cuda_cache.size();
    for (size_t i = 0; i < cuda_cache.size(); ++i) {
        if (cuda_cache[i].bytes >= bytes &&
            (best == cuda_cache.size() || cuda_cache[i].bytes < cuda_cache[best].bytes)) best = i;
    }
    if (best == cuda_cache.size()) return nullptr;
    void* ptr = cuda_cache[best].ptr;
    cuda_cache_bytes -= cuda_cache[best].bytes;
    cuda_cache.erase(cuda_cache.begin() + static_cast<std::ptrdiff_t>(best));
    return ptr;
}
void release_cuda_block(void* ptr, size_t bytes) {
    if (ptr == nullptr) return;
    const size_t limit = cuda_cache_limit();
    if (limit != 0) {
        std::lock_guard<std::mutex> lock(cuda_cache_mutex);
        if (bytes <= limit && cuda_cache_bytes <= limit - bytes) {
            cuda_cache.push_back({ptr, bytes});
            cuda_cache_bytes += bytes;
            return;
        }
    }
    cudaFreeAsync(ptr, nullptr);
}
}

CudaWeightSet::CudaWeightSet() {
    if (weight_set) throw std::logic_error("Nested CUDA weight allocation");
    weight_set = this;
}

CudaWeightSet::~CudaWeightSet() {
    if (weight_set == this) weight_set = nullptr;
}

void CudaWeightSet::track(const std::shared_ptr<void>& pointer, size_t bytes) {
    weights_.emplace_back(pointer, bytes);
}

void CudaWeightSet::finish_allocation() {
    if (weight_set != this) throw std::logic_error("CUDA weight allocation already finished");
    weight_set = nullptr;
    weights_.erase(std::remove_if(weights_.begin(), weights_.end(), [](const auto& item) {
        return item.first.expired();
    }), weights_.end());
}

void CudaWeightSet::prefetch(int device) const {
    for (const auto& [pointer, bytes] : weights_) {
        if (auto weight = pointer.lock()) {
            const auto status = cudaMemPrefetchAsync(weight.get(), bytes, device, nullptr);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
    }
    const auto status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void configure_cuda_memory_pool(size_t release_threshold_bytes) {
    if (release_threshold_bytes == 0) return;
    cudaMemPool_t pool = nullptr;
    int device = 0;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) throw std::runtime_error("CUDA device query failed");
    status = cudaDeviceGetDefaultMemPool(&pool, device);
    if (status != cudaSuccess) throw std::runtime_error("CUDA default memory pool query failed");
    uint64_t threshold = static_cast<uint64_t>(release_threshold_bytes);
    status = cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
    if (status != cudaSuccess) throw std::runtime_error("CUDA memory pool threshold setup failed");
}

void configure_cuda_tensor_cache(size_t cache_bytes) {
    std::lock_guard<std::mutex> lock(cuda_cache_mutex);
    for (const auto& block : cuda_cache) cudaFreeAsync(block.ptr, nullptr);
    cuda_cache.clear();
    cuda_cache_bytes = 0;
    cuda_cache_limit_override = cache_bytes;
}

void release_cuda_tensor_cache() {
    std::lock_guard<std::mutex> lock(cuda_cache_mutex);
    for (const auto& block : cuda_cache) cudaFreeAsync(block.ptr, nullptr);
    cuda_cache.clear();
    cuda_cache_bytes = 0;
}

void* current_cuda_stream() { return current_stream; }
void set_current_cuda_stream(void* stream) { current_stream = stream; }

float fp8_e4m3_to_float(uint8_t value) {
    const int sign = value >> 7;
    const int exponent = (value >> 3) & 0x0f;
    const int mantissa = value & 0x07;
    if (exponent == 0) {
        const float subnormal = std::ldexp(static_cast<float>(mantissa) / 8.0f, -6);
        return sign ? -subnormal : subnormal;
    }
    if (exponent == 0x0f && mantissa == 0x07) return std::numeric_limits<float>::quiet_NaN();
    const float decoded = std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
    return sign ? -decoded : decoded;
}

float fp8_e5m2_to_float(uint8_t value) {
    const int sign = value >> 7;
    const int exponent = (value >> 2) & 0x1f;
    const int mantissa = value & 0x03;
    if (exponent == 0) {
        const float subnormal = std::ldexp(static_cast<float>(mantissa) / 4.0f, -14);
        return sign ? -subnormal : subnormal;
    }
    if (exponent == 0x1f) return mantissa ? std::numeric_limits<float>::quiet_NaN() : (sign ? -INFINITY : INFINITY);
    const float decoded = std::ldexp(1.0f + static_cast<float>(mantissa) / 4.0f, exponent - 15);
    return sign ? -decoded : decoded;
}

float bf16_to_float(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float fp16_to_float(uint16_t value) {
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000) << 16;
    uint32_t exponent = (value >> 10) & 0x1f;
    uint32_t mantissa = value & 0x03ff;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x0400) == 0) { mantissa <<= 1; ++shift; }
            mantissa &= 0x03ff;
            bits = sign | (static_cast<uint32_t>(127 - 14 - shift) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1f) {
        bits = sign | 0x7f800000 | (mantissa << 13);
    } else {
        bits = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

// Helper: calculate strides from shape (row-major order)
std::vector<int64_t> Tensor::calculate_strides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size());
    int64_t stride = 1;
    for (int i = shape.size() - 1; i >= 0; --i) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

// Constructor
Tensor::Tensor(const std::vector<int64_t>& shape, DataType dtype, Backend backend)
    : shape_(shape),
      strides_(calculate_strides(shape)),
      dtype_(dtype),
      backend_(backend),
      contiguous_(true) {
    allocate_memory();
}

// Destructor
Tensor::~Tensor() {
    // Smart pointer handles cleanup
}

// Size of a single dimension
int64_t Tensor::size(int dim) const {
    if (dim < 0) dim += shape_.size();
    if (dim < 0 || dim >= shape_.size()) {
        throw std::out_of_range("Dimension out of range");
    }
    return shape_[dim];
}

// Total number of elements
int64_t Tensor::numel() const {
    return std::accumulate(shape_.begin(), shape_.end(),
                          int64_t(1), std::multiplies<int64_t>());
}

// Stride for a dimension
int64_t Tensor::stride(int dim) const {
    if (dim < 0) dim += strides_.size();
    if (dim < 0 || dim >= strides_.size()) {
        throw std::out_of_range("Dimension out of range");
    }
    return strides_[dim];
}

// Size in bytes
size_t Tensor::size_bytes() const {
    size_t element_size = 0;
    switch (dtype_) {
        case DataType::FP32: element_size = 4; break;
        case DataType::FP16: element_size = 2; break;
        case DataType::BF16: element_size = 2; break;
        case DataType::INT8: element_size = 1; break;
        case DataType::INT4: element_size = 1; break; // Packed, handled separately
        case DataType::UINT8: element_size = 1; break;
        case DataType::FP8_E4M3: element_size = 1; break;
        case DataType::FP8_E5M2: element_size = 1; break;
    }
    return numel() * element_size;
}

// Allocate memory based on backend
void Tensor::allocate_memory() {
    size_t bytes = size_bytes();

    if (backend_ == Backend::CUDA) {
        if (weight_set && bytes >= 64 * 1024) {
            void* ptr = nullptr;
            const auto status = cudaMallocManaged(&ptr, bytes);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            data_ = std::shared_ptr<void>(ptr, [](void* pointer) { cudaFree(pointer); });
            weight_set->track(data_, bytes);
            return;
        }
        auto stream = static_cast<cudaStream_t>(current_stream);
        void* ptr = stream ? nullptr : acquire_cuda_block(bytes);
        if (ptr == nullptr) {
            // Stream ordered allocation avoids the device-wide synchronization
            // hidden in cudaFree. When current_stream is set to a non-blocking
            // worker stream, allocate and free on that stream to preserve ordering
            // without synchronizing against the legacy default stream.
            cudaError_t err = cudaMallocAsync(&ptr, bytes, stream);
            if (err != cudaSuccess) {
                std::string shape;
                for (const auto dim : shape_) shape += (shape.empty() ? "" : ",") + std::to_string(dim);
                throw std::runtime_error("CUDA memory allocation failed: bytes=" + std::to_string(bytes) +
                    " shape=[" + shape + "]: " + cudaGetErrorString(err));
            }
        }
        if (stream) {
            data_ = std::shared_ptr<void>(ptr, [stream](void* p) { cudaFreeAsync(p, stream); });
        } else {
            data_ = std::shared_ptr<void>(ptr, [bytes](void* p) { release_cuda_block(p, bytes); });
        }
    } else if (pinned_host_) {
        void* ptr = nullptr;
        cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable);
        if (err != cudaSuccess) throw std::runtime_error("Pinned host allocation failed");
        data_ = std::shared_ptr<void>(ptr, [](void* p) { cudaFreeHost(p); });
    } else {
        void* ptr = malloc(bytes);
        if (!ptr) {
            throw std::bad_alloc();
        }
        data_ = std::shared_ptr<void>(ptr, free);
    }
}

// Check if tensor is contiguous
bool Tensor::is_contiguous() const {
    return contiguous_;
}

Tensor Tensor::pinned_host_copy() const {
    if (backend_ != Backend::CPU) throw std::invalid_argument("pinned_host_copy requires a CPU tensor");
    Tensor result;
    result.shape_ = shape_;
    result.strides_ = strides_;
    result.dtype_ = dtype_;
    result.backend_ = Backend::CPU;
    result.pinned_host_ = true;
    result.contiguous_ = contiguous_;
    result.allocate_memory();
    std::memcpy(result.data(), data(), size_bytes());
    return result;
}

Tensor Tensor::reshape(const std::vector<int64_t>& shape) const {
    if (!data_ || !contiguous_) throw std::invalid_argument("reshape requires allocated contiguous tensor");
    int64_t count = 1;
    for (int64_t dim : shape) {
        if (dim < 0 || (dim && count > std::numeric_limits<int64_t>::max() / dim))
            throw std::invalid_argument("Invalid reshape dimension");
        count *= dim;
    }
    if (count != numel()) throw std::invalid_argument("reshape changes tensor element count");
    Tensor result = *this;
    result.shape_ = shape;
    result.strides_ = calculate_strides(shape);
    return result;
}

Tensor Tensor::view(const std::vector<int64_t>& shape) const { return reshape(shape); }

Tensor Tensor::slice_first_dim(int64_t start, int64_t count) const {
    if (!data_ || !contiguous_ || shape_.empty() || start < 0 || count <= 0 ||
        start > shape_[0] || count > shape_[0] - start)
        throw std::invalid_argument("Invalid contiguous first-dimension slice");
    Tensor result = *this;
    result.shape_[0] = count;
    const size_t offset = start * (size_bytes() / shape_[0]);
    result.data_ = std::shared_ptr<void>(data_, static_cast<std::byte*>(data_.get()) + offset);
    return result;
}

// Move tensor to CUDA
Tensor Tensor::to_cuda() const {
    if (backend_ == Backend::CUDA) {
        return *this;
    }

    Tensor result(shape_, dtype_, Backend::CUDA);
    auto stream = static_cast<cudaStream_t>(current_stream);
    cudaError_t err = cudaSuccess;
    if (stream) {
        err = cudaMemcpyAsync(result.data(), data(), size_bytes(), cudaMemcpyHostToDevice, stream);
        if (err == cudaSuccess && !pinned_host_) err = cudaStreamSynchronize(stream);
    } else {
        err = cudaMemcpy(result.data(), data(), size_bytes(), cudaMemcpyHostToDevice);
    }
    if (err != cudaSuccess) {
        throw std::runtime_error("CUDA memory copy failed");
    }
    return result;
}

Tensor Tensor::to_cuda_async(void* stream_handle) const {
    if (backend_ == Backend::CUDA) return *this;
    if (!stream_handle) throw std::invalid_argument("to_cuda_async requires a CUDA stream");
    // Allocate and copy on the same nonblocking stream. This keeps the
    // allocation ordered before the copy without a device-wide synchronizing
    // cudaMalloc for every prefetched tensor.
    Tensor result;
    result.shape_ = shape_;
    result.strides_ = strides_;
    result.dtype_ = dtype_;
    result.backend_ = Backend::CUDA;
    result.contiguous_ = contiguous_;
    void* ptr = nullptr;
    auto stream = static_cast<cudaStream_t>(stream_handle);
    if (cudaMallocAsync(&ptr, size_bytes(), stream) != cudaSuccess)
        throw std::runtime_error("CUDA memory allocation failed");
    result.data_ = std::shared_ptr<void>(ptr, [](void* p) { cudaFreeAsync(p, nullptr); });
    cudaError_t err = cudaMemcpyAsync(result.data(), data(), size_bytes(),
                                      cudaMemcpyHostToDevice,
                                      stream);
    if (err != cudaSuccess) throw std::runtime_error("Async CUDA memory copy failed");
    return result;
}

// Move tensor to CPU
Tensor Tensor::to_cpu() const {
    if (backend_ == Backend::CPU) {
        return *this;
    }

    Tensor result(shape_, dtype_, Backend::CPU);
    auto stream = static_cast<cudaStream_t>(current_stream);
    cudaError_t err = cudaSuccess;
    if (stream) {
        err = cudaMemcpyAsync(result.data(), data(), size_bytes(), cudaMemcpyDeviceToHost, stream);
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    } else {
        err = cudaMemcpy(result.data(), data(), size_bytes(), cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        throw std::runtime_error("CUDA memory copy failed");
    }
    return result;
}

// Move to specific backend
Tensor Tensor::to(Backend backend) const {
    if (backend == Backend::CUDA) {
        return to_cuda();
    } else {
        return to_cpu();
    }
}

// Factory: zeros
Tensor zeros(const std::vector<int64_t>& shape, DataType dtype, Backend backend) {
    Tensor t(shape, dtype, backend);
    size_t bytes = t.size_bytes();

    if (backend == Backend::CUDA) {
        auto stream = static_cast<cudaStream_t>(current_stream);
        if (stream) {
            cudaMemsetAsync(t.data(), 0, bytes, stream);
        } else {
            cudaMemset(t.data(), 0, bytes);
        }
    } else {
        memset(t.data(), 0, bytes);
    }

    return t;
}

// Factory: ones
Tensor ones(const std::vector<int64_t>& shape, DataType dtype, Backend backend) {
    if(dtype!=DataType::FP32)throw std::invalid_argument("ones currently supports FP32 only");
    Tensor t(shape, dtype, Backend::CPU);
    std::fill_n(static_cast<float*>(t.data()),t.numel(),1.f);
    return backend==Backend::CUDA?t.to_cuda():t;
}

} // namespace h3
