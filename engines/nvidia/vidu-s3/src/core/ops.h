#ifndef H3_VIDEO_GEN_OPS_H
#define H3_VIDEO_GEN_OPS_H

#include "tensor.h"

namespace h3 {
namespace ops {

// Linear layer: y = xW^T + b
Tensor linear(const Tensor& input, const Tensor& weight, const Tensor& bias);
// Comfy FP8 weights: y = (x W^T) * weight_scale + bias. Bias may be empty.
// Per-call checkpoint policy; zero activation scale preserves dynamic FP8.
struct LinearQuantization {
    float activation_scale = 0.f;
    bool full_precision = false;
};
Tensor scaled_linear(const Tensor& input, const Tensor& weight, float weight_scale,
                     const Tensor& bias = Tensor(), LinearQuantization quantization = {});
// Add a bias-free linear result directly into an existing CUDA output slice.
// This is used by the LoRA path to avoid materializing its full result.
void scaled_linear_into(const Tensor& input, const Tensor& weight, float scale,
                        float* output, int64_t output_stride, int64_t output_offset,
                        bool accumulate = true);

// Matrix multiplication: C = AB
Tensor matmul(const Tensor& a, const Tensor& b);

// Element-wise operations
Tensor add(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor div(const Tensor& a, const Tensor& b);

// Activation functions
Tensor relu(const Tensor& x);
Tensor gelu(const Tensor& x);
Tensor silu(const Tensor& x);  // SiLU/Swish
Tensor sigmoid(const Tensor& x);
Tensor tanh(const Tensor& x);

// Normalization
Tensor layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps = 1e-5f);
Tensor group_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, int num_groups, float eps = 1e-5f);
Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps = 1e-6f);

// Attention operations
Tensor scaled_dot_product_attention(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor* attn_mask = nullptr,
    float dropout_p = 0.0f
);

// 3D Convolution
Tensor conv3d(
    const Tensor& input,
    const Tensor& weight,
    const Tensor& bias,
    const std::vector<int>& stride,
    const std::vector<int>& padding
);

// Transpose
Tensor transpose(const Tensor& x, int dim0, int dim1);

// Concatenate tensors along a dimension
Tensor concat(const std::vector<Tensor>& tensors, int dim);

// Split tensor along a dimension
std::vector<Tensor> split(const Tensor& x, int split_size, int dim);

// Reshape operations
Tensor reshape(const Tensor& x, const std::vector<int64_t>& shape);
Tensor flatten(const Tensor& x, int start_dim = 0, int end_dim = -1);

// Reduction operations
Tensor sum(const Tensor& x, int dim = -1, bool keepdim = false);
Tensor mean(const Tensor& x, int dim = -1, bool keepdim = false);

} // namespace ops
} // namespace h3

#endif // H3_VIDEO_GEN_OPS_H
