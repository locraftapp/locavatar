#include <hip/hip_runtime.h>
#include <stdexcept>
#include "hip/kernels.h"

namespace h3 {
namespace cuda {

// Layer Normalization kernel: 1 workgroup (256 threads) per row, fully coalesced.
__global__ void layer_norm_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int hidden_size,
    float eps
) {
    __shared__ float smem_sum[256];
    __shared__ float smem_sq[256];
    const int row = blockIdx.x;
    if (row >= batch_size) return;
    const int tid = threadIdx.x;
    const float* x = input + int64_t(row) * hidden_size;
    float* y = output + int64_t(row) * hidden_size;

    float s = 0.0f;
    float sq = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        const float v = x[i];
        s += v;
        sq += v * v;
    }
    smem_sum[tid] = s;
    smem_sq[tid] = sq;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem_sum[tid] += smem_sum[tid + stride];
            smem_sq[tid] += smem_sq[tid + stride];
        }
        __syncthreads();
    }
    const float mean = smem_sum[0] / float(hidden_size);
    const float var = fmaxf(0.0f, smem_sq[0] / float(hidden_size) - mean * mean);
    const float inv_std = rsqrtf(var + eps);
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        y[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

void layer_norm_cuda(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int hidden_size,
    float eps
) {
    if (batch_size <= 0) return;
    layer_norm_kernel<<<batch_size, 256>>>(
        input, weight, bias, output,
        batch_size, hidden_size, eps
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error("LayerNorm CUDA kernel failed");
    }
}

// Group Normalization kernel
__global__ void group_norm_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int num_channels,
    int spatial_size,
    int num_groups,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * num_groups;
    if (idx >= total) return;

    int batch_idx = idx / num_groups;
    int group_idx = idx % num_groups;
    int channels_per_group = num_channels / num_groups;

    const float* x = input + batch_idx * num_channels * spatial_size;
    float* y = output + batch_idx * num_channels * spatial_size;

    // Compute mean for this group
    float mean = 0.0f;
    for (int c = 0; c < channels_per_group; ++c) {
        int channel = group_idx * channels_per_group + c;
        for (int s = 0; s < spatial_size; ++s) {
            mean += x[channel * spatial_size + s];
        }
    }
    mean /= (channels_per_group * spatial_size);

    // Compute variance
    float variance = 0.0f;
    for (int c = 0; c < channels_per_group; ++c) {
        int channel = group_idx * channels_per_group + c;
        for (int s = 0; s < spatial_size; ++s) {
            float val = x[channel * spatial_size + s];
            float diff = val - mean;
            variance += diff * diff;
        }
    }
    variance /= (channels_per_group * spatial_size);

    // Normalize
    float inv_std = rsqrtf(variance + eps);
    for (int c = 0; c < channels_per_group; ++c) {
        int channel = group_idx * channels_per_group + c;
        for (int s = 0; s < spatial_size; ++s) {
            int offset = channel * spatial_size + s;
            y[offset] = (x[offset] - mean) * inv_std * weight[channel] + bias[channel];
        }
    }
}

void group_norm_cuda(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int num_channels,
    int spatial_size,
    int num_groups,
    float eps
) {
    int total = batch_size * num_groups;
    int block_size = 256;
    int num_blocks = (total + block_size - 1) / block_size;

    group_norm_kernel<<<num_blocks, block_size>>>(
        input, weight, bias, output,
        batch_size, num_channels, spatial_size,
        num_groups, eps
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error("GroupNorm CUDA kernel failed");
    }
}

// RMS Normalization kernel (used in some transformer variants)
__global__ void rms_norm_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int hidden_size,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    const float* x = input + idx * hidden_size;
    float* y = output + idx * hidden_size;

    // Compute RMS
    float rms = 0.0f;
    for (int i = 0; i < hidden_size; ++i) {
        rms += x[i] * x[i];
    }
    rms = sqrtf(rms / hidden_size + eps);

    // Normalize and scale
    for (int i = 0; i < hidden_size; ++i) {
        y[i] = (x[i] / rms) * weight[i];
    }
}

void rms_norm_cuda(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int hidden_size,
    float eps
) {
    int block_size = 256;
    int num_blocks = (batch_size + block_size - 1) / block_size;

    rms_norm_kernel<<<num_blocks, block_size>>>(
        input, weight, output,
        batch_size, hidden_size, eps
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error("RMSNorm CUDA kernel failed");
    }
}

} // namespace cuda
} // namespace h3
