#ifndef H3_VIDEO_GEN_CUDA_KERNELS_H
#define H3_VIDEO_GEN_CUDA_KERNELS_H

#include <hipblas/hipblas.h>
#include "core/tensor.h"

namespace h3::cuda {
// Process-local CLI setting; FP32 remains the independent reference default.
void set_linear_math_mode(const char* mode);
// Global dynamic FP8 scale shared by row-chunked projections.
float linear_fp8_activation_scale(const Tensor& input);
const char* linear_math_mode();
void linear_cuda(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output, float scale, float activation_scale = 0.f, bool full_precision = false);
// Fast gfx1151 BF16-passthrough linear: accepts FP32 or BF16 input, BF16 weight,
// optional FP32 bias, and outputs either BF16 or FP32 directly via swizzled 128x128x64 WMMA.
Tensor linear_bf16_cuda(const Tensor& input, const Tensor& weight, const Tensor& bias, bool out_bf16 = false);
// LoRA-only projection into an existing row-major output slice. The GEMM
// accumulates with beta=1, avoiding a temporary value tensor and a follow-up
// full-width add. The caller supplies the row stride and destination offset.
void linear_cuda_into(const Tensor& input, const Tensor& weight, float scale,
                      float* output, int64_t output_stride, int64_t output_offset,
                      bool accumulate = true);
void matmul_cuda(const float* a, const float* b, float* c, int m, int n, int k, hipblasHandle_t handle);
void add_cuda(const float* a, const float* b, float* c, int size);
// Add a contiguous LoRA projection into selected output columns.  This
// avoids materialising a full-size zero delta tensor and a second full-output
// add when an adapter only covers a projection slice (Q/K/V or SwiGLU).
void add_columns_cuda(float* output, const float* value, int64_t rows,
                      int64_t output_stride, int64_t output_offset,
                      int64_t value_cols, bool swap_halves = false);
void mul_cuda(const float* a, const float* b, float* c, int size);
void layer_norm_cuda(const float* x, const float* weight, const float* bias, float* output, int batch_size, int hidden_size, float eps);
void group_norm_cuda(const float* x, const float* weight, const float* bias, float* output, int batch_size, int channels, int spatial_size, int groups, float eps);
void rms_norm_cuda(const float* x, const float* weight, float* output, int batch_size, int hidden_size, float eps);
}

#endif
