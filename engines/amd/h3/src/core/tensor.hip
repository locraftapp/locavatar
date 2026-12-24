#include "tensor.h"
#include <hip/hip_runtime.h>

namespace h3 {

__global__ void copy_kernel(const float* src, float* dst, size_t size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        dst[idx] = src[idx];
    }
}

void tensor_copy_cuda(const void* src, void* dst, size_t bytes) {
    size_t size = bytes / sizeof(float);
    int block_size = 256;
    int num_blocks = static_cast<int>((size + block_size - 1) / block_size);
    copy_kernel<<<num_blocks, block_size>>>(
        static_cast<const float*>(src),
        static_cast<float*>(dst),
        size
    );
    (void)hipDeviceSynchronize();
}

} // namespace h3
