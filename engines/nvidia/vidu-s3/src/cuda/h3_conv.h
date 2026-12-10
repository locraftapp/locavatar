#pragma once
#include "core/tensor.h"
namespace h3::cuda {
// Native cuDNN convolutions. Activations and accumulation are float32.
Tensor conv1d(const Tensor& x, const Tensor& weight, const Tensor& bias,
              int stride=1, int padding=0, int dilation=1, bool transpose=false);
Tensor conv2d_reflect(const Tensor& x, const Tensor& weight, const Tensor& bias,
                     int stride=1, int left=0, int right=0);
Tensor groupnorm_silu(const Tensor& x, const Tensor& weight, const Tensor& bias);
Tensor alias_free_snake(const Tensor& x, const Tensor& alpha, const Tensor& beta,
                        const Tensor& up_filter, const Tensor& down_filter);
Tensor scale_values(const Tensor& x, float scale, bool clamp=false);
Tensor snake1d(const Tensor& x,const Tensor& alpha);
// NCTHW, spatial reflect padding and causal front-only temporal zeros.
Tensor conv3d_causal(const Tensor& x,const Tensor& weight,const Tensor& bias,
                     int time_stride=1,int space_stride=1,int left=1,int right=1);
Tensor frame_groupnorm_silu(const Tensor& x,const Tensor& weight,const Tensor& bias);
Tensor conv2d_zero_pad(const Tensor& x,const Tensor& weight,const Tensor& bias);
Tensor conv3d_zero_pad(const Tensor& x,const Tensor& weight,const Tensor& bias);
Tensor volume_groupnorm_silu(const Tensor& x,const Tensor& weight,const Tensor& bias,const Tensor& residual = {});
void warm_cudnn();
bool cudnn_conv2d_bias_lrelu_fp16_nhwc(const void* x, const void* w, const void* b, void* y,
                                       int n, int ci, int co, int h, int wi, int kh, int kw,
                                       int pad, float slope, void* stream);
}
