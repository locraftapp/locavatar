#include "models/vidu_dac.h"
#include "core/hip_runtime_ctx.h"

#include <hip/hip_runtime.h>
#include <stdexcept>

namespace vidu::dac {
namespace {
constexpr int threads = 256;

void check_launch() {
    h3::hip_check(hipGetLastError(), "vidu_dac kernel");
}

__global__ void weight_norm(const float* direction, const float* magnitude, float* output, int width) {
    const int channel = blockIdx.x, lane = threadIdx.x;
    const int64_t base = int64_t(channel) * width;
    __shared__ float sums[threads];
    float sum = 0.f;
    for (int index = lane; index < width; index += threads) {
        const float value = direction[base + index];
        sum += value * value;
    }
    sums[lane] = sum;
    __syncthreads();
    for (int offset = threads / 2; offset; offset /= 2) {
        if (lane < offset) sums[lane] += sums[lane + offset];
        __syncthreads();
    }
    const float factor = magnitude[channel] / sqrtf(sums[0]);
    for (int index = lane; index < width; index += threads)
        output[base + index] = direction[base + index] * factor;
}

__global__ void latent_norm(const float* input, const float* mean, const float* deviation,
                            float* output, int64_t count, int length, int channels) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int64_t row = index / length;
    const int channel = static_cast<int>(row % channels);
    const auto value = input[index + (row / channels) * channels * length];
    output[index] = (value - mean[channel]) / deviation[channel];
}
} // namespace

h3::Tensor normalize_weight(const h3::Tensor& direction, const h3::Tensor& magnitude) {
    h3::Tensor result(direction.shape(), direction.dtype(), direction.backend());
    weight_norm<<<static_cast<int>(direction.size(0)), threads>>>(
        static_cast<const float*>(direction.data()),
        static_cast<const float*>(magnitude.data()),
        static_cast<float*>(result.data()),
        static_cast<int>(direction.numel() / direction.size(0)));
    check_launch();
    return result;
}

h3::Tensor normalize_latents(const h3::Tensor& input, const h3::Tensor& mean, const h3::Tensor& deviation) {
    h3::Tensor result({input.size(0), AvatarDacEncoder::latent_channels, input.size(2)},
                      input.dtype(), input.backend());
    latent_norm<<<static_cast<int>((result.numel() + threads - 1) / threads), threads>>>(
        static_cast<const float*>(input.data()),
        static_cast<const float*>(mean.data()),
        static_cast<const float*>(deviation.data()),
        static_cast<float*>(result.data()),
        result.numel(), static_cast<int>(result.size(2)), static_cast<int>(result.size(1)));
    check_launch();
    return result;
}

} // namespace vidu::dac
