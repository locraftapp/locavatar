#include <hip/hip_runtime.h>

namespace h3 {
namespace cuda {

// 3D Convolution kernel (simplified version)
__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch, int in_channels, int out_channels,
    int T, int H, int W,
    int kernel_t, int kernel_h, int kernel_w,
    int stride_t, int stride_h, int stride_w,
    int padding_t, int padding_h, int padding_w
) {
    int out_t = blockIdx.z;
    int out_h = blockIdx.y;
    int out_w = blockIdx.x * blockDim.x + threadIdx.x;

    if (out_w >= (W + 2 * padding_w - kernel_w) / stride_w + 1) return;

    int out_H = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int out_W = (W + 2 * padding_w - kernel_w) / stride_w + 1;

    for (int b = 0; b < batch; ++b) {
        for (int oc = 0; oc < out_channels; ++oc) {
            float sum = bias ? bias[oc] : 0.0f;

            for (int ic = 0; ic < in_channels; ++ic) {
                for (int kt = 0; kt < kernel_t; ++kt) {
                    for (int kh = 0; kh < kernel_h; ++kh) {
                        for (int kw = 0; kw < kernel_w; ++kw) {
                            int in_t = out_t * stride_t - padding_t + kt;
                            int in_h = out_h * stride_h - padding_h + kh;
                            int in_w = out_w * stride_w - padding_w + kw;

                            if (in_t >= 0 && in_t < T &&
                                in_h >= 0 && in_h < H &&
                                in_w >= 0 && in_w < W) {

                                int in_idx = ((b * in_channels + ic) * T + in_t) * H * W
                                           + in_h * W + in_w;
                                int w_idx = ((oc * in_channels + ic) * kernel_t + kt) * kernel_h * kernel_w
                                          + kh * kernel_w + kw;

                                sum += input[in_idx] * weight[w_idx];
                            }
                        }
                    }
                }
            }

            int out_idx = ((b * out_channels + oc) * out_t + out_t) * out_H * out_W
                        + out_h * out_W + out_w;
            output[out_idx] = sum;
        }
    }
}

void conv3d_cuda(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch, int in_channels, int out_channels,
    int T, int H, int W,
    int kernel_t, int kernel_h, int kernel_w,
    int stride_t, int stride_h, int stride_w,
    int padding_t, int padding_h, int padding_w
) {
    int out_T = (T + 2 * padding_t - kernel_t) / stride_t + 1;
    int out_H = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int out_W = (W + 2 * padding_w - kernel_w) / stride_w + 1;

    dim3 block_size(256);
    dim3 grid_size(
        (out_W + block_size.x - 1) / block_size.x,
        out_H,
        out_T
    );

    conv3d_kernel<<<grid_size, block_size>>>(
        input, weight, bias, output,
        batch, in_channels, out_channels,
        T, H, W,
        kernel_t, kernel_h, kernel_w,
        stride_t, stride_h, stride_w,
        padding_t, padding_h, padding_w
    );
}

} // namespace cuda
} // namespace h3
