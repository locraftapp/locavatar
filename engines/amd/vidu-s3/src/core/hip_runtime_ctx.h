#pragma once

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace h3 {

inline void hip_check(hipError_t status, const char* context = nullptr) {
    if (status != hipSuccess) {
        std::string msg = context ? std::string(context) + ": " : std::string("HIP error: ");
        msg += hipGetErrorString(status);
        throw std::runtime_error(msg);
    }
}

inline void hipblas_check(hipblasStatus_t status, const char* context = nullptr) {
    if (status != HIPBLAS_STATUS_SUCCESS) {
        std::string msg = context ? std::string(context) + ": " : std::string("hipBLAS error: ");
        msg += std::to_string(static_cast<int>(status));
        throw std::runtime_error(msg);
    }
}

// Single process-wide hipBLAS handle (on default stream 0).
hipblasHandle_t hipblas_handle();

// Tracked GPU allocator respecting Windows WDDM ~31 GiB per-process ceiling
// with a bounded free-block cache to avoid hipMalloc/hipFree churn.
void* gpu_alloc(size_t bytes);
void gpu_free(void* ptr, size_t bytes);
void release_gpu_cache(bool release_scratch = false);

// Acquire a reusable GPU arena slab (ref-counted; returned to pool when last Tensor dies).
// Eliminates thousands of WDDM hipMalloc/hipFree calls across sequential model loads.
std::shared_ptr<void> gpu_acquire_slab(size_t bytes);

size_t gpu_live_bytes();
size_t gpu_cached_bytes();
size_t gpu_peak_bytes();
size_t gpu_memory_limit();

// Reusable GPU scratch buffers (lazily grown, freed on release_gpu_cache(true)).
void* gpu_unpack_scratch(size_t bytes);
void* gpu_im2col_scratch(size_t bytes);

// Reusable pinned host staging buffer for fast Win32 ReadFile -> H2D uploads.
void* host_pinned_staging(size_t bytes);
void release_host_pinned_staging();

void gpu_sync();

} // namespace h3
