#include "cuda/kernels.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::cuda {
namespace {
enum class MathMode { FP32, TF32, BF16, FP16, FP8, FP8_COMFY, INT8, NVFP4 };
thread_local MathMode math_mode = MathMode::FP32;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
__global__ void decode_weight(const void* src, float* dst, int64_t count, DataType dtype) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (dtype == DataType::FP8_E4M3) {
        __nv_fp8_e4m3 value;
        value.__x = static_cast<const uint8_t*>(src)[i];
        dst[i] = static_cast<float>(value);
    } else if (dtype == DataType::FP16) {
        dst[i] = __half2float(static_cast<const __half*>(src)[i]);
    } else if (dtype == DataType::BF16) {
        dst[i] = __bfloat162float(static_cast<const __nv_bfloat16*>(src)[i]);
    }
}
__global__ void finish_linear(float* output, const float* bias, int64_t count, int width, float scale) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = output[i] * scale + (bias ? bias[i % width] : 0.0f);
}
__global__ void to_bf16(const void* src, __nv_bfloat16* dst, int64_t count, DataType dtype, float scale = 1.f) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value;
    if (dtype == DataType::FP32) value = static_cast<const float*>(src)[i];
    else if (dtype == DataType::FP16) value = __half2float(static_cast<const __half*>(src)[i]);
    else if (dtype == DataType::BF16) value = __bfloat162float(static_cast<const __nv_bfloat16*>(src)[i]);
    else { __nv_fp8_e4m3 v; v.__x = static_cast<const uint8_t*>(src)[i]; value = float(v); }
    dst[i] = __float2bfloat16_rn(value * scale);
}
__global__ void to_fp16(const void* src, __half* dst, int64_t count, DataType dtype, float scale = 1.f) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float value;
    if (dtype == DataType::FP32) value = static_cast<const float*>(src)[i];
    else if (dtype == DataType::FP16) value = __half2float(static_cast<const __half*>(src)[i]);
    else if (dtype == DataType::BF16) value = __bfloat162float(static_cast<const __nv_bfloat16*>(src)[i]);
    else { __nv_fp8_e4m3 v; v.__x = static_cast<const uint8_t*>(src)[i]; value = float(v); }
    dst[i] = __float2half_rn(value * scale);
}
struct BlasHandle {
    cublasHandle_t value = nullptr;
    cudaStream_t bound_stream = nullptr;
    BlasHandle() = default;
    ~BlasHandle() { if (value) cublasDestroy(value); }
    cublasHandle_t get() {
        if (!value && cublasCreate(&value) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLAS create failed");
        return value;
    }
    void bind_stream(cudaStream_t s) {
        auto h = get();
        if (bound_stream != s) {
            if (cublasSetStream(h, s) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("cuBLAS set stream failed");
            bound_stream = s;
        }
    }
};

// Lazy-initialized per thread so Windows MSVC never calls cublasCreate under
// the process loader lock during TLS startup callbacks.
thread_local BlasHandle persistent_blas;

struct LtHandle {
    cublasLtHandle_t value = nullptr;
    LtHandle() = default;
    ~LtHandle() { if (value) cublasLtDestroy(value); }
    cublasLtHandle_t get() {
        if (!value && cublasLtCreate(&value) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLASLt create failed");
        return value;
    }
};
thread_local LtHandle persistent_lt;

// cuBLASLt descriptors and heuristic results depend only on the projection
// shape and accumulation policy.  Native generation runs serially on one
// host thread, so retain them between projections instead of rebuilding the
// descriptor, preference and heuristic result for every linear layer.
struct Fp8Plan {
    int m = 0, k = 0, n = 0;
    bool comfy = false;
    bool bias = false;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t preference = nullptr;
    cublasLtMatmulHeuristicResult_t algo{};

    Fp8Plan() = default;
    ~Fp8Plan() {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op) cublasLtMatmulDescDestroy(op);
    }
    Fp8Plan(const Fp8Plan&) = delete;
    Fp8Plan& operator=(const Fp8Plan&) = delete;
};
thread_local std::vector<std::unique_ptr<Fp8Plan>> fp8_plans;

// All native generation is serialized on one host thread. Keep the short
// lived FP8 conversion and cuBLASLt workspace allocations alive across
// projections; each call still overwrites every buffer before it is consumed.
struct Fp8Workspace {
    Tensor x8;
    Tensor max_bits;
    Tensor a_scale;
    Tensor b_scale;
    Tensor matmul;
    int64_t x8_elements = 0;
};
thread_local Fp8Workspace fp8_workspace;

void ensure_fp8_workspace(int64_t elements) {
    if (fp8_workspace.x8_elements < elements) {
        fp8_workspace.x8 = Tensor({elements}, DataType::FP8_E4M3, Backend::CUDA);
        fp8_workspace.x8_elements = elements;
    }
    if (!fp8_workspace.a_scale.data())
        fp8_workspace.a_scale = Tensor({1}, DataType::FP32, Backend::CUDA);
    if (!fp8_workspace.b_scale.data())
        fp8_workspace.b_scale = Tensor({1}, DataType::FP32, Backend::CUDA);
    constexpr int64_t workspace_bytes = int64_t(4) << 20;
    if (!fp8_workspace.matmul.data())
        fp8_workspace.matmul = Tensor({workspace_bytes}, DataType::UINT8, Backend::CUDA);
}

Fp8Plan& get_fp8_plan(int m, int k, int n, bool comfy, bool bias, const void* bias_ptr) {
    for (const auto& cached : fp8_plans) {
        if (cached->m == m && cached->k == k && cached->n == n && cached->comfy == comfy && cached->bias == bias)
            return *cached;
    }

    auto plan = std::make_unique<Fp8Plan>();
    plan->m = m;
    plan->k = k;
    plan->n = n;
    plan->comfy = comfy;
    plan->bias = bias;
    if (cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("FP8 matmul descriptor failed");
    const int8_t fast_accum = 0;
    if (comfy && cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_FAST_ACCUM,
            &fast_accum, sizeof(fast_accum)) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("FP8 accurate accumulation setup failed");
    if (bias) {
        const uint32_t epilogue = CUBLASLT_EPILOGUE_BIAS;
        if (cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_EPILOGUE,
                &epilogue, sizeof(epilogue)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                &bias_ptr, sizeof(bias_ptr)) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("FP8 bias epilogue setup failed");
    }
    cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
    float* a_scale_ptr = static_cast<float*>(fp8_workspace.a_scale.data());
    float* b_scale_ptr = static_cast<float*>(fp8_workspace.b_scale.data());
    if (cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA,
            &trans_a, sizeof(trans_a)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB,
            &trans_b, sizeof(trans_b)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            &a_scale_ptr, sizeof(a_scale_ptr)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            &b_scale_ptr, sizeof(b_scale_ptr)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->la, CUDA_R_8F_E4M3, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->lb, CUDA_R_8F_E4M3, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->lc, CUDA_R_32F, n, m, n) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceCreate(&plan->preference) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("FP8 matmul layout failed");
    constexpr size_t workspace_bytes = size_t(4) << 20;
    if (cublasLtMatmulPreferenceSetAttribute(plan->preference,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes,
            sizeof(workspace_bytes)) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("FP8 matmul preference failed");
    int count = 0;
    const auto heuristic_status = cublasLtMatmulAlgoGetHeuristic(persistent_lt.get(), plan->op, plan->la, plan->lb,
            plan->lc, plan->lc, plan->preference, 1, &plan->algo, &count);
    if (heuristic_status != CUBLAS_STATUS_SUCCESS || !count) {
        throw std::runtime_error("No FP8 Tensor Core algorithm available for " +
            std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n) +
            " (status " + std::to_string(static_cast<int>(heuristic_status)) + ")");
    }
    fp8_plans.emplace_back(std::move(plan));
    return *fp8_plans.back();
}

__global__ void fp8_max_abs(const float* source, unsigned int* target, int64_t count) {
    __shared__ unsigned int values[256];
    unsigned int local = 0;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += int64_t(blockDim.x) * gridDim.x)
        local = max(local, __float_as_uint(fabsf(source[i])));
    values[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride >>= 1) {
        if (threadIdx.x < stride) values[threadIdx.x] = max(values[threadIdx.x], values[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(target, values[0]);
}

__global__ void fp8_quantize(const float* source, __nv_fp8_e4m3* target, int64_t count, float inverse_scale) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) target[i] = __nv_fp8_e4m3(fmaxf(-448.f, fminf(448.f, source[i] * inverse_scale)));
}
__global__ void fp8_set_scales(float* a_scale, float* b_scale, float a_value, float b_value) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        a_scale[0] = a_value;
        b_scale[0] = b_value;
    }
}
}

void set_linear_math_mode(const char* mode) {
    const std::string value(mode);
    if (value == "fp32") math_mode = MathMode::FP32;
    else if (value == "tf32") math_mode = MathMode::TF32;
    else if (value == "bf16") math_mode = MathMode::BF16;
    else if (value == "fp16") math_mode = MathMode::FP16;
    else if (value == "fp8") math_mode = MathMode::FP8;
    else if (value == "fp8-comfy") math_mode = MathMode::FP8_COMFY;
    else if (value == "int8") math_mode = MathMode::INT8;
    else if (value == "nvfp4") math_mode = MathMode::NVFP4;
    else throw std::invalid_argument("linear math mode must be fp32, tf32, bf16, fp16, fp8, fp8-comfy, int8 or nvfp4");
}
const char* linear_math_mode() {
    return math_mode == MathMode::FP32 ? "fp32" : math_mode == MathMode::TF32 ? "tf32" : math_mode == MathMode::BF16 ? "bf16" : math_mode == MathMode::FP16 ? "fp16" : math_mode == MathMode::FP8 ? "fp8" : math_mode == MathMode::FP8_COMFY ? "fp8-comfy" : math_mode == MathMode::INT8 ? "int8" : "nvfp4";
}

// Compact weights, explicit activation policy and FP32 output accumulation.
// Existing modes retain their arithmetic; fp8-comfy is an opt-in experiment.
float linear_fp8_activation_scale(const Tensor& input) {
    if (input.backend() != Backend::CUDA || input.dtype() != DataType::FP32 || !input.is_contiguous() || input.numel() < 1)
        throw std::invalid_argument("FP8 scale requires a contiguous CUDA FP32 tensor");
    // The max reduction does not quantize the input. In row-banded GEMMs,
    // allocate only the scalar here and size conversion storage to the band.
    if (!fp8_workspace.max_bits.data())
        fp8_workspace.max_bits = Tensor({1}, DataType::FP32, Backend::CUDA);
    Tensor& max_bits = fp8_workspace.max_bits;
    check(cudaMemset(max_bits.data(), 0, max_bits.size_bytes()));
    fp8_max_abs<<<std::min<int64_t>(256, (input.numel() + 255) / 256), 256>>>(
        static_cast<const float*>(input.data()), static_cast<unsigned int*>(max_bits.data()), input.numel());
    unsigned int bits = 0;
    check(cudaMemcpy(&bits, max_bits.data(), sizeof(bits), cudaMemcpyDeviceToHost));
    float maximum = 0.f;
    std::memcpy(&maximum, &bits, sizeof(maximum));
    return std::max(maximum / 448.f, 1e-8f);
}

void linear_cuda(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& output, float scale, float requested_activation_scale, bool full_precision) {
    const int m = input.numel() / input.size(-1), k = input.size(-1), n = weight.size(0);
    // Tiny modulation matrices remain full precision. Large media GEMMs use
    // Tensor Cores with FP32 accumulation and FP32 residual storage.
    const bool tensor_core = math_mode != MathMode::FP32 && m >= 16 && k % 8 == 0 && n % 8 == 0;
    const bool comfy = math_mode == MathMode::FP8_COMFY;
    if ((math_mode == MathMode::FP8 || (comfy && !full_precision)) && weight.dtype() == DataType::FP8_E4M3 && tensor_core) {
        // Experimental native FP8 path: quantize the activation once per
        // projection, consume the checkpoint FP8 weight directly, and let
        // cuBLASLt apply both scalar scales while accumulating in FP32.
        float activation_scale = requested_activation_scale;
        if (comfy && activation_scale == 0.f) activation_scale = 1.f;
        ensure_fp8_workspace(input.numel());
        if (!comfy && activation_scale == 0.f) activation_scale = linear_fp8_activation_scale(input);
        Tensor& x8 = fp8_workspace.x8;
        fp8_quantize<<<(input.numel() + 255) / 256, 256>>>(static_cast<const float*>(input.data()),
            static_cast<__nv_fp8_e4m3*>(x8.data()), input.numel(), 1.f / activation_scale);
        check(cudaGetLastError());
        Tensor& a_scale = fp8_workspace.a_scale;
        Tensor& b_scale = fp8_workspace.b_scale;
        const float weight_scale = comfy ? 1.f : scale;
        const float matmul_activation_scale = comfy ? 1.f : activation_scale;
        fp8_set_scales<<<1, 1>>>(static_cast<float*>(a_scale.data()), static_cast<float*>(b_scale.data()),
                                 weight_scale, matmul_activation_scale);
        check(cudaGetLastError());

        // The standard FP8 path has no post-GEMM scale left to apply, so a
        // FP32 bias can be fused into cuBLASLt's epilogue.  The pointer is
        // refreshed on every call because same-shaped projections have
        // distinct bias tensors; the cached plan only captures the presence
        // of the epilogue and its compatible heuristic.
        const bool fuse_bias = !comfy && scale == 1.f && bias.data();
        Fp8Plan& plan = get_fp8_plan(m, k, n, comfy, fuse_bias,
                                     fuse_bias ? bias.data() : nullptr);
        if (fuse_bias) {
            const void* bias_ptr = bias.data();
            if (cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    &bias_ptr, sizeof(bias_ptr)) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("FP8 bias pointer update failed");
        }
        constexpr size_t workspace_bytes = size_t(4) << 20;
        Tensor& workspace = fp8_workspace.matmul;
        const float alpha = 1.f, beta = 0.f;
        if (cublasLtMatmul(persistent_lt.get(), plan.op, &alpha, weight.data(), plan.la, x8.data(), plan.lb,
                &beta, output.data(), plan.lc, output.data(), plan.lc, &plan.algo.algo,
                workspace.data(), workspace_bytes, nullptr) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("FP8 Tensor Core GEMM failed");
        if (!fuse_bias) {
            finish_linear<<<(output.numel() + 255) / 256, 256>>>(static_cast<float*>(output.data()),
                static_cast<const float*>(bias.data()), output.numel(), n, comfy ? scale * activation_scale : 1.f);
        }
        check(cudaGetLastError());
        return;
    }
    // A Comfy FP8 layer marked full_precision_matrix_mult must bypass both
    // native FP8 and the BF16 conversion fallback.  It is intentionally
    // handled by the decoded F32/TF32 path below, matching Comfy's policy.
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    if (tensor_core && (math_mode == MathMode::BF16 || math_mode == MathMode::FP16 || math_mode == MathMode::INT8 || math_mode == MathMode::NVFP4 || comfy) && !full_precision &&
        weight.dtype() != DataType::FP32) {
        const bool fp16 = math_mode == MathMode::FP16;
        Tensor x(input.shape(), fp16 ? DataType::FP16 : DataType::BF16, Backend::CUDA);
        Tensor w_conv;
        const void* w_ptr = weight.data();
        if (fp16) {
            to_fp16<<<(input.numel() + 255) / 256, 256, 0, stream>>>(input.data(), static_cast<__half*>(x.data()), input.numel(), input.dtype());
            if (weight.dtype() != DataType::FP16 || (comfy && scale != 1.f)) {
                w_conv = Tensor(weight.shape(), DataType::FP16, Backend::CUDA);
                to_fp16<<<(weight.numel() + 255) / 256, 256, 0, stream>>>(weight.data(), static_cast<__half*>(w_conv.data()), weight.numel(), weight.dtype(), comfy ? scale : 1.f);
                w_ptr = w_conv.data();
            }
        } else {
            to_bf16<<<(input.numel() + 255) / 256, 256, 0, stream>>>(input.data(), static_cast<__nv_bfloat16*>(x.data()), input.numel(), input.dtype());
            if (weight.dtype() != DataType::BF16 || (comfy && scale != 1.f)) {
                w_conv = Tensor(weight.shape(), DataType::BF16, Backend::CUDA);
                to_bf16<<<(weight.numel() + 255) / 256, 256, 0, stream>>>(weight.data(), static_cast<__nv_bfloat16*>(w_conv.data()), weight.numel(), weight.dtype(), comfy ? scale : 1.f);
                w_ptr = w_conv.data();
            }
        }
        check(cudaGetLastError());
        auto& handle = persistent_blas;
    handle.get();
        handle.bind_stream(stream);
        const float alpha = 1, beta = 0;
        if (cublasGemmEx(handle.value, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
                         w_ptr, fp16 ? CUDA_R_16F : CUDA_R_16BF, k,
                         x.data(), fp16 ? CUDA_R_16F : CUDA_R_16BF, k, &beta,
                         output.data(), CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error(fp16 ? "cuBLAS FP16 Tensor Core linear failed" : "cuBLAS BF16 Tensor Core linear failed");
        finish_linear<<<(output.numel() + 255) / 256, 256, 0, stream>>>(static_cast<float*>(output.data()),
            static_cast<const float*>(bias.data()), output.numel(), n, comfy ? 1.f : scale);
        check(cudaGetLastError());
        return;
    }
    Tensor decoded;
    const float* w = static_cast<const float*>(weight.data());
    if (weight.dtype() != DataType::FP32) {
        decoded = Tensor(weight.shape(), DataType::FP32, Backend::CUDA);
        decode_weight<<<(weight.numel() + 255) / 256, 256, 0, stream>>>(weight.data(), static_cast<float*>(decoded.data()), weight.numel(), weight.dtype());
        check(cudaGetLastError());
        w = static_cast<const float*>(decoded.data());
    }
    auto& handle = persistent_blas;
    handle.get();
    handle.bind_stream(stream);
    // Disable TF32 so this path can serve as a numerical reference.
    if (cublasSetMathMode(handle.value, tensor_core ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS math mode failed");
    const float alpha = 1.0f, beta = 0.0f;
    // Row-major Y = X W^T becomes column-major Y^T = W X^T.
    if (tensor_core) {
        if (cublasGemmEx(handle.value, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
                         w, CUDA_R_32F, k, input.data(), CUDA_R_32F, k, &beta,
                         output.data(), CUDA_R_32F, n, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLAS TF32 Tensor Core linear failed");
    } else if (cublasSgemm(handle.value, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &alpha,
                    w, k, static_cast<const float*>(input.data()), k, &beta,
                    static_cast<float*>(output.data()), n) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS linear failed");
    finish_linear<<<(output.numel() + 255) / 256, 256, 0, stream>>>(static_cast<float*>(output.data()),
        static_cast<const float*>(bias.data()), output.numel(), n, scale);
    check(cudaGetLastError());
}

void linear_cuda_into(const Tensor& input, const Tensor& weight, float scale,
                      float* output, int64_t output_stride, int64_t output_offset,
                      bool accumulate) {
    const int m = input.numel() / input.size(-1), k = input.size(-1), n = weight.size(0);
    const bool tensor_core = math_mode != MathMode::FP32 && m >= 16 && k % 8 == 0 && n % 8 == 0;
    Tensor decoded;
    const float* w = static_cast<const float*>(weight.data());
    if (weight.dtype() != DataType::FP32) {
        decoded = Tensor(weight.shape(), DataType::FP32, Backend::CUDA);
        decode_weight<<<(weight.numel() + 255) / 256, 256>>>(weight.data(),
            static_cast<float*>(decoded.data()), weight.numel(), weight.dtype());
        check(cudaGetLastError());
        w = static_cast<const float*>(decoded.data());
    }
    auto& handle = persistent_blas;
    handle.get();
    if (cublasSetMathMode(handle.value, tensor_core ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS math mode failed");
    const float beta = accumulate ? 1.f : 0.f;
    float* destination = output + output_offset;
    if (tensor_core) {
        if (cublasGemmEx(handle.value, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &scale,
                         w, CUDA_R_32F, k, input.data(), CUDA_R_32F, k, &beta,
                         destination, CUDA_R_32F, static_cast<int>(output_stride),
                         CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLAS TF32 LoRA linear-into failed");
    } else if (cublasSgemm(handle.value, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &scale,
                           w, k, static_cast<const float*>(input.data()), k, &beta,
                           destination, static_cast<int>(output_stride)) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS LoRA linear-into failed");
    check(cudaGetLastError());
}
}
