#include "core/ops.h"
#include "cuda/kernels.h"
#include <cublas_v2.h>
#include <stdexcept>
#include <cmath>
#include <limits>

namespace h3 {
namespace ops {
namespace {
void require_fp32_pair(const Tensor& a, const Tensor& b) {
    if (a.dtype() != DataType::FP32 || b.dtype() != DataType::FP32 || a.backend() != b.backend())
        throw std::invalid_argument("Operation requires FP32 tensors on the same backend");
}
}

// Matrix multiplication
Tensor matmul(const Tensor& a, const Tensor& b) {
    require_fp32_pair(a, b);
    if (a.ndim() != 2 || b.ndim() != 2) {
        throw std::invalid_argument("matmul requires 2D tensors");
    }

    const int64_t M = a.size(0);
    const int64_t K = a.size(1);
    const int64_t N = b.size(1);

    if (b.size(0) != K) {
        throw std::invalid_argument("Incompatible dimensions for matmul");
    }

    Tensor result({M, N}, a.dtype(), a.backend());

    if (a.backend() == Backend::CUDA) {
        // Use cuBLAS for CUDA
        cublasHandle_t handle;
        cublasCreate(&handle);

        cuda::matmul_cuda(
            static_cast<const float*>(a.data()),
            static_cast<const float*>(b.data()),
            static_cast<float*>(result.data()),
            M, N, K, handle
        );

        cublasDestroy(handle);
    } else {
        const auto* lhs = static_cast<const float*>(a.data());
        const auto* rhs = static_cast<const float*>(b.data());
        auto* dst = static_cast<float*>(result.data());
        for (int64_t row = 0; row < M; ++row) {
            for (int64_t col = 0; col < N; ++col) {
                float value = 0.0f;
                for (int64_t k = 0; k < K; ++k) value += lhs[row * K + k] * rhs[k * N + col];
                dst[row * N + col] = value;
            }
        }
    }

    return result;
}

// Element-wise addition
Tensor add(const Tensor& a, const Tensor& b) {
    require_fp32_pair(a, b);
    if (a.shape() != b.shape()) {
        throw std::invalid_argument("Tensors must have same shape for add");
    }

    Tensor result(a.shape(), a.dtype(), a.backend());

    if (a.backend() == Backend::CUDA) {
        cuda::add_cuda(
            static_cast<const float*>(a.data()),
            static_cast<const float*>(b.data()),
            static_cast<float*>(result.data()),
            a.numel()
        );
    } else {
        const auto* lhs = static_cast<const float*>(a.data());
        const auto* rhs = static_cast<const float*>(b.data());
        auto* dst = static_cast<float*>(result.data());
        for (int64_t i = 0; i < a.numel(); ++i) dst[i] = lhs[i] + rhs[i];
    }

    return result;
}

// Element-wise multiplication
Tensor mul(const Tensor& a, const Tensor& b) {
    require_fp32_pair(a, b);
    if (a.shape() != b.shape()) {
        throw std::invalid_argument("Tensors must have same shape for mul");
    }

    Tensor result(a.shape(), a.dtype(), a.backend());

    if (a.backend() == Backend::CUDA) {
        cuda::mul_cuda(
            static_cast<const float*>(a.data()),
            static_cast<const float*>(b.data()),
            static_cast<float*>(result.data()),
            a.numel()
        );
    } else {
        const auto* lhs = static_cast<const float*>(a.data());
        const auto* rhs = static_cast<const float*>(b.data());
        auto* dst = static_cast<float*>(result.data());
        for (int64_t i = 0; i < a.numel(); ++i) dst[i] = lhs[i] * rhs[i];
    }

    return result;
}

// Layer normalization
Tensor layer_norm(
    const Tensor& x,
    const Tensor& weight,
    const Tensor& bias,
    float eps
) {
    int64_t batch_size = x.size(0);
    int64_t hidden_size = x.size(1);

    Tensor result(x.shape(), x.dtype(), x.backend());

    if (x.backend() == Backend::CUDA) {
        cuda::layer_norm_cuda(
            static_cast<const float*>(x.data()),
            static_cast<const float*>(weight.data()),
            static_cast<const float*>(bias.data()),
            static_cast<float*>(result.data()),
            batch_size, hidden_size, eps
        );
    }

    return result;
}

// Group normalization
Tensor group_norm(
    const Tensor& x,
    const Tensor& weight,
    const Tensor& bias,
    int num_groups,
    float eps
) {
    int64_t batch_size = x.size(0);
    int64_t num_channels = x.size(1);
    int64_t spatial_size = 1;
    for (int i = 2; i < x.ndim(); ++i) {
        spatial_size *= x.size(i);
    }

    Tensor result(x.shape(), x.dtype(), x.backend());

    if (x.backend() == Backend::CUDA) {
        cuda::group_norm_cuda(
            static_cast<const float*>(x.data()),
            static_cast<const float*>(weight.data()),
            static_cast<const float*>(bias.data()),
            static_cast<float*>(result.data()),
            batch_size, num_channels, spatial_size,
            num_groups, eps
        );
    }

    return result;
}

// Linear layer
Tensor linear(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    if (weight.dtype() == DataType::FP8_E4M3)
        throw std::invalid_argument("FP8 weights require scaled_linear and their weight_scale");
    return scaled_linear(input, weight, 1.0f, bias);
}

Tensor scaled_linear(const Tensor& input, const Tensor& weight, float scale, const Tensor& bias, LinearQuantization quantization) {
    if (!input.data() || !weight.data() || input.ndim() < 1 || weight.ndim() != 2 ||
        input.size(-1) <= 0 || weight.size(0) <= 0 || input.size(-1) != weight.size(1) ||
        input.dtype() != DataType::FP32 || input.backend() != weight.backend() ||
        !input.is_contiguous() || !weight.is_contiguous() || !std::isfinite(scale) || scale <= 0 ||
        !std::isfinite(quantization.activation_scale) || quantization.activation_scale < 0)
        throw std::invalid_argument("Invalid scaled_linear input, weight, or scale");
    if (weight.dtype() != DataType::FP32 && weight.dtype() != DataType::FP16 &&
        weight.dtype() != DataType::BF16 && weight.dtype() != DataType::FP8_E4M3)
        throw std::invalid_argument("Unsupported linear weight dtype (INT8 convrot needs a separate path)");
    if (bias.data() && (bias.dtype() != DataType::FP32 || bias.backend() != input.backend() ||
        bias.shape() != std::vector<int64_t>{weight.size(0)} || !bias.is_contiguous()))
        throw std::invalid_argument("Linear bias must be FP32 [out_features] on the same backend");
    auto shape = input.shape();
    shape.back() = weight.size(0);
    const int64_t rows = input.numel() / input.size(-1), k = input.size(-1), n = weight.size(0);
    if (rows <= 0 || rows > std::numeric_limits<int>::max() || k > std::numeric_limits<int>::max() || n > std::numeric_limits<int>::max())
        throw std::invalid_argument("Linear dimensions exceed supported range");
    Tensor output(shape, DataType::FP32, input.backend());
    if (input.backend() == Backend::CUDA) {
        cuda::linear_cuda(input, weight, bias, output, scale, quantization.activation_scale, quantization.full_precision);
    } else {
        const auto* x = static_cast<const float*>(input.data());
        const auto* b = static_cast<const float*>(bias.data());
        auto* y = static_cast<float*>(output.data());
        const auto weight_value = [&](int64_t i) {
            if (weight.dtype() == DataType::FP32) return static_cast<const float*>(weight.data())[i];
            if (weight.dtype() == DataType::FP16) return fp16_to_float(static_cast<const uint16_t*>(weight.data())[i]);
            if (weight.dtype() == DataType::BF16) return bf16_to_float(static_cast<const uint16_t*>(weight.data())[i]);
            return fp8_e4m3_to_float(static_cast<const uint8_t*>(weight.data())[i]);
        };
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                float sum = 0;
                for (int64_t j = 0; j < k; ++j) sum += x[row * k + j] * weight_value(col * k + j);
                y[row * n + col] = sum * scale + (b ? b[col] : 0.0f);
            }
        }
    }
    return output;
}

void scaled_linear_into(const Tensor& input, const Tensor& weight, float scale,
                        float* output, int64_t output_stride, int64_t output_offset,
                        bool accumulate) {
    if (!output || !input.data() || !weight.data() || input.ndim() < 1 || weight.ndim() != 2 ||
        input.size(-1) != weight.size(1) || input.dtype() != DataType::FP32 ||
        input.backend() != Backend::CUDA || weight.backend() != Backend::CUDA ||
        !input.is_contiguous() || !weight.is_contiguous() || !std::isfinite(scale) || scale <= 0 ||
        output_stride < weight.size(0) || output_offset < 0 ||
        output_offset > output_stride - weight.size(0))
        throw std::invalid_argument("Invalid scaled_linear_into arguments");
    if (weight.dtype() != DataType::FP32 && weight.dtype() != DataType::FP16 &&
        weight.dtype() != DataType::BF16 && weight.dtype() != DataType::FP8_E4M3)
        throw std::invalid_argument("Unsupported linear weight dtype");
    const int64_t rows = input.numel() / input.size(-1);
    if (rows <= 0 || rows > std::numeric_limits<int>::max() || input.size(-1) > std::numeric_limits<int>::max() ||
        weight.size(0) > std::numeric_limits<int>::max() || output_stride > std::numeric_limits<int>::max())
        throw std::invalid_argument("Linear dimensions exceed supported range");
    cuda::linear_cuda_into(input, weight, scale, output, output_stride, output_offset, accumulate);
}

} // namespace ops
} // namespace h3
