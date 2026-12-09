#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdexcept>
#include "cuda/kernels.h"

namespace h3 {
namespace cuda {

// Matrix multiplication using cuBLAS
// C = A * B
// A: [M, K], B: [K, N], C: [M, N]
void matmul_cuda(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    cublasHandle_t handle
) {
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // cuBLAS uses column-major order, we use row-major
    // So we compute: C^T = B^T * A^T
    cublasStatus_t status = cublasSgemm(
        handle,
        CUBLAS_OP_N,  // B^T
        CUBLAS_OP_N,  // A^T
        N, M, K,      // Dimensions
        &alpha,
        B, N,         // B matrix
        A, K,         // A matrix
        &beta,
        C, N          // C matrix
    );

    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cuBLAS SGEMM failed");
    }
}

// Element-wise addition kernel
__global__ void add_kernel(
    const float* a, const float* b, float* c,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        c[idx] = a[idx] + b[idx];
    }
}

void add_cuda(
    const float* a, const float* b, float* c,
    int size
) {
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    add_kernel<<<num_blocks, block_size>>>(a, b, c, size);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error("CUDA kernel launch failed");
    }
}

__global__ void add_columns_kernel(float* output, const float* value,
                                   int64_t rows, int64_t output_stride,
                                   int64_t output_offset, int64_t value_cols,
                                   bool swap_halves) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t count = rows * value_cols;
    if (index >= count) return;
    const int64_t row = index / value_cols;
    const int64_t col = index - row * value_cols;
    int64_t dst_col = col;
    if (swap_halves) {
        const int64_t half = value_cols / 2;
        dst_col = col < half ? col + half : col - half;
    }
    output[row * output_stride + output_offset + dst_col] += value[index];
}

void add_columns_cuda(float* output, const float* value, int64_t rows,
                      int64_t output_stride, int64_t output_offset,
                      int64_t value_cols, bool swap_halves) {
    if (rows <= 0 || output_stride <= 0 || output_offset < 0 || value_cols <= 0 ||
        output_offset + value_cols > output_stride || (swap_halves && (value_cols & 1)))
        throw std::runtime_error("Invalid column add dimensions");
    const int64_t count = rows * value_cols;
    const int block_size = 256;
    const int64_t blocks = (count + block_size - 1) / block_size;
    add_columns_kernel<<<static_cast<unsigned int>(blocks), block_size>>>(
        output, value, rows, output_stride, output_offset, value_cols, swap_halves);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error("CUDA column add launch failed");
}

// Element-wise multiplication kernel
__global__ void mul_kernel(
    const float* a, const float* b, float* c,
    int size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        c[idx] = a[idx] * b[idx];
    }
}

void mul_cuda(
    const float* a, const float* b, float* c,
    int size
) {
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    mul_kernel<<<num_blocks, block_size>>>(a, b, c, size);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error("CUDA kernel launch failed");
    }
}

} // namespace cuda
} // namespace h3
