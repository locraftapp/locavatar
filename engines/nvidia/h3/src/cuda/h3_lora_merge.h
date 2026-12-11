#pragma once
#include "core/tensor.h"
#include <string>

namespace h3::cuda {
struct MergedFp8Weight {
    Tensor weight; // owning contiguous CUDA E4M3
    Tensor scale;  // owning CUDA scalar FP32
};
// Explicit resident-weight policy matching Comfy's FP16 temporary merge.
// Single full-projection BF16 A/B adapter, no slice/swap/DoRA. No global math
// setting changes; caller owns caching, identity and invalidation.
MergedFp8Weight merge_lora_fp8(const Tensor& base, float base_scale,
                             const Tensor& down, const Tensor& up, float factor,
                             const std::string& upstream_weight_key);
// Input must already have the same upstream BF16 rounded activation values.
// Tensor-Core E4M3 GEMM -> BF16-rounded output, expanded to native FP32 storage.
// Explicit helper, leaves the existing linear modes unchanged.
Tensor merged_fp8_linear(const Tensor& input, const MergedFp8Weight& weight,
                         float activation_scale);
// Explicit native FP32 SwiGLU after the merged BF16-rounded projection.
Tensor merged_fp8_linear_swiglu(const Tensor& input, const MergedFp8Weight& weight,
                               float activation_scale);
}
