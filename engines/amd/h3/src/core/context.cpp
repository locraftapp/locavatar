#include "context.h"
#include <hip/hip_runtime.h>
#include <stdexcept>

namespace h3 {

CUDAStream::CUDAStream() {
    hipStream_t stream = nullptr;
    hipError_t err = hipStreamCreate(&stream);
    if (err != hipSuccess) {
        throw std::runtime_error("Failed to create HIP stream");
    }
    stream_ = static_cast<void*>(stream);
}

CUDAStream::~CUDAStream() {
    if (stream_) {
        (void)hipStreamDestroy(static_cast<hipStream_t>(stream_));
    }
}

void CUDAStream::synchronize() {
    hipError_t err = hipStreamSynchronize(static_cast<hipStream_t>(stream_));
    if (err != hipSuccess) {
        throw std::runtime_error("HIP stream synchronization failed");
    }
}

ExecutionContext::ExecutionContext(int device_id)
    : device_id_(device_id), stream_() {
    set_device();
}

ExecutionContext::~ExecutionContext() {
    synchronize();
}

void ExecutionContext::set_device() {
    hipError_t err = hipSetDevice(device_id_);
    if (err != hipSuccess) {
        throw std::runtime_error("Failed to set HIP device");
    }
}

void* ExecutionContext::allocate(size_t bytes) {
    set_device();
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, bytes);
    if (err != hipSuccess) {
        throw std::runtime_error("HIP memory allocation failed");
    }
    return ptr;
}

void ExecutionContext::deallocate(void* ptr) {
    if (ptr) {
        (void)hipFree(ptr);
    }
}

void ExecutionContext::synchronize() {
    stream_.synchronize();
    (void)hipDeviceSynchronize();
}

} // namespace h3
