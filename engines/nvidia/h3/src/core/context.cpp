#include "context.h"
#include <cuda_runtime.h>
#include <stdexcept>

namespace h3 {

// CUDAStream implementation
CUDAStream::CUDAStream() {
    cudaStream_t stream;
    cudaError_t err = cudaStreamCreate(&stream);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to create CUDA stream");
    }
    stream_ = static_cast<void*>(stream);
}

CUDAStream::~CUDAStream() {
    if (stream_) {
        cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    }
}

void CUDAStream::synchronize() {
    cudaError_t err = cudaStreamSynchronize(static_cast<cudaStream_t>(stream_));
    if (err != cudaSuccess) {
        throw std::runtime_error("CUDA stream synchronization failed");
    }
}

// ExecutionContext implementation
ExecutionContext::ExecutionContext(int device_id)
    : device_id_(device_id), stream_() {
    set_device();
}

ExecutionContext::~ExecutionContext() {
    synchronize();
}

void ExecutionContext::set_device() {
    cudaError_t err = cudaSetDevice(device_id_);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to set CUDA device");
    }
}

void* ExecutionContext::allocate(size_t bytes) {
    set_device();
    void* ptr = nullptr;
    cudaError_t err = cudaMallocAsync(&ptr, bytes, nullptr);
    if (err != cudaSuccess) {
        throw std::runtime_error("CUDA memory allocation failed");
    }
    return ptr;
}

void ExecutionContext::deallocate(void* ptr) {
    if (ptr) {
        cudaFreeAsync(ptr, nullptr);
    }
}

void ExecutionContext::synchronize() {
    stream_.synchronize();
    cudaDeviceSynchronize();
}

} // namespace h3
