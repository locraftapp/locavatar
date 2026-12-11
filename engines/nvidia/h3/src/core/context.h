#ifndef H3_VIDEO_GEN_CONTEXT_H
#define H3_VIDEO_GEN_CONTEXT_H

#include "tensor.h"
#include <memory>
#include <string>

namespace h3 {

// CUDA stream wrapper
class CUDAStream {
public:
    CUDAStream();
    ~CUDAStream();

    void* handle() const { return stream_; }
    void synchronize();

private:
    void* stream_;  // cudaStream_t
};

// Execution context for H3 engine
class ExecutionContext {
public:
    ExecutionContext(int device_id = 0);
    ~ExecutionContext();

    // Device management
    int device_id() const { return device_id_; }
    void set_device();

    // Memory management
    void* allocate(size_t bytes);
    void deallocate(void* ptr);

    // Stream management
    CUDAStream& stream() { return stream_; }

    // Synchronization
    void synchronize();

private:
    int device_id_;
    CUDAStream stream_;
};

} // namespace h3

#endif // H3_VIDEO_GEN_CONTEXT_H
