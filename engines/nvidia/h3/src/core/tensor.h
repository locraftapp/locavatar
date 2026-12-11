#ifndef H3_VIDEO_GEN_TENSOR_H
#define H3_VIDEO_GEN_TENSOR_H

#include <memory>
#include <utility>
#include <vector>
#include <cstdint>
#include <cstddef>

namespace h3 {

// Data types supported
enum class DataType {
    FP32,   // 32-bit float
    FP16,   // 16-bit float
    BF16,   // bfloat16
    INT8,   // 8-bit integer
    INT4,   // 4-bit integer (quantized)
    UINT8,
    FP8_E4M3,
    FP8_E5M2,
};

// Backend for computation
enum class Backend {
    CPU,
    CUDA,
};

// Tensor class for H3 video generation
class Tensor {
public:
    // Construction
    Tensor() = default;
    Tensor(const std::vector<int64_t>& shape, DataType dtype, Backend backend);
    ~Tensor();

    // Shape and dimensions
    int64_t ndim() const { return shape_.size(); }
    int64_t size(int dim) const;
    const std::vector<int64_t>& shape() const { return shape_; }
    int64_t numel() const;  // Total number of elements

    // Strides (for memory layout)
    int64_t stride(int dim) const;
    const std::vector<int64_t>& strides() const { return strides_; }

    // Data type and backend
    DataType dtype() const { return dtype_; }
    Backend backend() const { return backend_; }

    // Data access
    void* data() { return data_.get(); }
    const void* data() const { return data_.get(); }
    size_t size_bytes() const;

    // Shape operations
    Tensor reshape(const std::vector<int64_t>& new_shape) const;
    Tensor permute(const std::vector<int>& dims) const;
    Tensor contiguous() const;
    Tensor view(const std::vector<int64_t>& shape) const;
    Tensor slice_first_dim(int64_t start, int64_t count) const;

    // Device operations
    Tensor to_cuda() const;
    Tensor to_cuda_async(void* stream) const;
    Tensor to_cpu() const;
    Tensor to(Backend backend) const;

    // Type conversion
    Tensor to_dtype(DataType dtype) const;

    // Memory layout
    bool is_contiguous() const;
    Tensor pinned_host_copy() const;

private:
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    DataType dtype_ = DataType::FP32;
    Backend backend_ = Backend::CPU;
    bool pinned_host_ = false;
    std::shared_ptr<void> data_;
    bool contiguous_ = true;

    // Helper: calculate strides from shape
    static std::vector<int64_t> calculate_strides(const std::vector<int64_t>& shape);

    // Helper: allocate memory
    void allocate_memory();
};

// Factory functions
Tensor zeros(const std::vector<int64_t>& shape, DataType dtype, Backend backend);
Tensor ones(const std::vector<int64_t>& shape, DataType dtype, Backend backend);
Tensor randn(const std::vector<int64_t>& shape, DataType dtype, Backend backend);

// Basic operations (will be implemented in ops.h)
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor add(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
float fp8_e4m3_to_float(uint8_t value);
float fp8_e5m2_to_float(uint8_t value);
float fp16_to_float(uint16_t value);
float bf16_to_float(uint16_t value);

// Keep allocations in the CUDA async default pool across synchronization
// boundaries when explicitly requested by the CLI.  Zero leaves the CUDA
// runtime default unchanged.
void configure_cuda_memory_pool(size_t release_threshold_bytes);

// Keep a bounded number of short-lived default-stream Tensor allocations
// available for reuse. Zero disables it; the cache is opt-in because resident
// blocks count against device free memory.
void configure_cuda_tensor_cache(size_t cache_bytes);
void release_cuda_tensor_cache();

// Thread-local CUDA stream for Tensor allocations/copies and VAE kernels.
// Defaults to nullptr (legacy default stream 0). Setting a non-blocking stream
// on a worker thread lets it run concurrently with the main thread.
void* current_cuda_stream();
void set_current_cuda_stream(void* stream);

class CudaWeightSet {
public:
    CudaWeightSet();
    ~CudaWeightSet();
    CudaWeightSet(const CudaWeightSet&) = delete;
    CudaWeightSet& operator=(const CudaWeightSet&) = delete;
    void finish_allocation();
    void prefetch(int device) const;
    void track(const std::shared_ptr<void>& pointer, size_t bytes);

private:
    std::vector<std::pair<std::weak_ptr<void>, size_t>> weights_;
};

} // namespace h3

#endif // H3_VIDEO_GEN_TENSOR_H
