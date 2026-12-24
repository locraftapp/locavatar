#include "h3_kernels.h"
#include "h3_nvfp4_gemm.h"
#include "flash_attention.h"
#include "kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::cuda {
namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void blas_check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("H3 attention cuBLAS failure");
}
struct Handle {
    cublasHandle_t value = nullptr;
    cudaStream_t bound_stream = nullptr;
    Handle() = default;
    ~Handle() { if (value) cublasDestroy(value); }
    cublasHandle_t get() {
        if (!value) blas_check(cublasCreate(&value));
        return value;
    }
    void bind_stream(cudaStream_t s) {
        auto h = get();
        if (bound_stream != s) {
            blas_check(cublasSetStream(h, s));
            bound_stream = s;
        }
    }
};
// Lazy-initialized per thread so Windows MSVC never calls cublasCreate under
// the process loader lock during TLS startup callbacks.
thread_local Handle persistent_handle;
// Kernel launches on the legacy default stream are already ordered.  The
// previous unconditional synchronize after every small op serialized the
// denoiser and made allocation/free latency visible.  Keep the strict FP32
// oracle path synchronous; accelerated runs validate errors at the existing
// host/device boundaries instead.
void finish() {
    check(cudaGetLastError());
    if (std::string(linear_math_mode()) == "fp32")
        check(cudaStreamSynchronize(static_cast<cudaStream_t>(current_cuda_stream())));
}

__global__ void rms_kernel(const float* x, const float* weight, float* out, int width, float eps) {
    __shared__ float sums[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    float total = 0;
    for (int j = tid; j < width; j += blockDim.x) { const float v = x[int64_t(row) * width + j]; total += v * v; }
    sums[tid] = total;
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sums[0] / width + eps);
    for (int j = tid; j < width; j += blockDim.x) out[int64_t(row) * width + j] = x[int64_t(row) * width + j] * inv * weight[j];
}

// Keep the reduction and the AdaLN scale/shift in one pass over each hidden
// row.  The unfused path materializes both the normalized row and the
// modulated row; this version uses the same FP32 reduction and arithmetic
// order but writes only the final row.
__global__ void rms_modulate_kernel(const float* x, const float* weight,
                                    const float* mods, const int* rows,
                                    float* out, int width, float eps,
                                    int offset, int vectors) {
    __shared__ float sums[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    float total = 0;
    for (int j = tid; j < width; j += blockDim.x) {
        const float v = x[int64_t(row) * width + j];
        total += v * v;
    }
    sums[tid] = total;
    __syncthreads();
    for (int stride = 128; stride > 0; stride /= 2) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sums[0] / width + eps);
    for (int j = tid; j < width; j += blockDim.x) {
        const int64_t i = int64_t(row) * width + j;
        const int64_t base = (int64_t(rows[row]) * vectors + offset) * width + j;
        const float normalized = x[i] * inv * weight[j];
        out[i] = normalized * (1.0f + mods[base + width]) + mods[base];
    }
}

__global__ void euler_kernel(float* state, const float* velocity, int64_t count, float delta) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    // Keep the reference operation order explicit: multiply first, then add.
    state[i] = __fadd_rn(state[i], __fmul_rn(delta, velocity[i]));
}

__global__ void modulate_kernel(const float* x, const float* branch, const float* mods, const int* rows,
                                float* out, int64_t count, int width, int offset, bool gate, int vectors) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t base = (int64_t(rows[i / width]) * vectors + offset) * width + i % width;
    out[i] = gate ? x[i] + branch[i] * mods[base] : x[i] * (1 + mods[base + width]) + mods[base];
}

__global__ void swiglu_kernel(const float* x, float* out, int64_t count, int inner, bool value_first) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int64_t base = (i / inner) * 2 * inner + i % inner;
    const float gate = value_first ? x[base + inner] : x[base];
    const float value = value_first ? x[base] : x[base + inner];
    out[i] = (gate / (1 + expf(-gate))) * value;
}

// Comfy-Org packs all Q, then all K, then all V in each projected row.
// Normalize each 128-channel head, rotate-half over 96 channels, leave 32.
template<typename Output>
__device__ Output attention_store(float value) { return value; }
template<>
__device__ __nv_bfloat16 attention_store<__nv_bfloat16>(float value) { return __float2bfloat16_rn(value); }

template<typename Output>
__global__ void prepare_qkv_t(const float* qkv, const float* qn, const float* kn, const float* inv,
                             const float* positions, Output* q, Output* k, Output* v, int tokens,
                             int head_count, int head_dim, int frequencies, bool per_head) {
    __shared__ float q_values[128], k_values[128], qs[128], ks[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int inner = head_count * head_dim;
    const int64_t src = int64_t(row) * 3 * inner + head * head_dim * (per_head ? 3 : 1) + d;
    const int offset = per_head ? head_dim : inner;
    const float qv = qkv[src], kv = qkv[src + offset];
    qs[d] = qv * qv; ks[d] = kv * kv;
    __syncthreads();
    for (int stride = head_dim / 2; stride; stride /= 2) {
        if (d < stride) { qs[d] += qs[d + stride]; ks[d] += ks[d + stride]; }
        __syncthreads();
    }
    q_values[d] = qv * rsqrtf(qs[0] / head_dim + 1e-5f) * (qn ? qn[d] : 1.0f);
    k_values[d] = kv * rsqrtf(ks[0] / head_dim + 1e-5f) * (kn ? kn[d] : 1.0f);
    __syncthreads();
    float qr = q_values[d], kr = k_values[d];
    const int half = 3 * frequencies;
    if (positions && d < 2 * half) {
        const int half_index = d % half;
        const float angle = positions[row * 3 + half_index / frequencies] * inv[half_index % frequencies];
        float s, c; sincosf(angle, &s, &c);
        const int other = d < half ? d + half : d - half;
        const float sign = d < half ? -1.0f : 1.0f;
        qr = qr * c + sign * q_values[other] * s;
        kr = kr * c + sign * k_values[other] * s;
    }
    const int64_t dst = (int64_t(head) * tokens + row) * head_dim + d;
    q[dst] = attention_store<Output>(qr);
    k[dst] = attention_store<Output>(kr);
    v[dst] = attention_store<Output>(qkv[src + 2 * offset]);
}

__global__ void softmax_kernel(float* scores, int width, int query_start = 0, bool causal = false, int head_stride_rows = 0) {
    __shared__ float reduce[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    float* x = scores + (int64_t(blockIdx.y) * head_stride_rows + row) * width;
    float max_value = -INFINITY;
    for (int j = tid; j < width; j += 256) {
        if (causal && j > query_start + row) x[j] = -INFINITY;
        max_value = fmaxf(max_value, x[j]);
    }
    reduce[tid] = max_value;
    __syncthreads();
    for (int s = 128; s; s /= 2) { if (tid < s) reduce[tid] = fmaxf(reduce[tid], reduce[tid + s]); __syncthreads(); }
    max_value = reduce[0];
    __syncthreads();
    float sum = 0;
    for (int j = tid; j < width; j += 256) { x[j] = expf(x[j] - max_value); sum += x[j]; }
    reduce[tid] = sum;
    __syncthreads();
    for (int s = 128; s; s /= 2) { if (tid < s) reduce[tid] += reduce[tid + s]; __syncthreads(); }
    for (int j = tid; j < width; j += 256) x[j] /= reduce[0];
}

__global__ void merge_heads(const float* heads, float* out, int64_t count, int tokens, int inner, int head_dim) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int row = i / inner, head = (i % inner) / head_dim, d = i % head_dim;
    out[i] = heads[(int64_t(head) * tokens + row) * head_dim + d];
}

__global__ void affine_kernel(const float* x, const float* branch, const float* scale, const float* bias, float* y, int64_t count, int channels) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) y[i] = branch ? x[i] + branch[i] * scale[i % channels] : x[i] * scale[i % channels] + (bias ? bias[i % channels] : 0.0f);
}

__global__ void pixel_kernel(const float* rows, float* pixels, int64_t count, int height, int width, bool finalize) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int channel = i % 3;
    int64_t pixel = i / 3;
    const int w = pixel % (width * 16); pixel /= width * 16;
    const int h = pixel % (height * 16), t = pixel / (height * 16);
    const int64_t row = (int64_t(t / 4) * height + h / 16) * width + w / 16;
    const int feature = channel * 1024 + (t % 4) * 256 + (h % 16) * 16 + w % 16;
    const float mean = channel == 0 ? .485f : channel == 1 ? .456f : .406f;
    const float std = channel == 0 ? .229f : channel == 1 ? .224f : .225f;
    const float value = rows[row * 3072 + feature];
    pixels[i] = finalize ? fminf(1.0f, fmaxf(0.0f, value * std + mean)) : value;
}

__global__ void patch_kernel(const float* source, float* target, int64_t count, int height, int width, bool inverse) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    // Each patch is channel-major [24,2,2], not [2,2,24].
    const int patch_coord = i % 4, channel = (i % 96) / 4;
    int64_t token = i / 96;
    const int w = (token % (width / 2)) * 2 + patch_coord % 2;
    token /= width / 2;
    const int h = (token % (height / 2)) * 2 + patch_coord / 2;
    const int t = token / (height / 2);
    const int64_t latent_index = ((int64_t(t) * height + h) * width + w) * 24 + channel;
    if (inverse) target[latent_index] = source[i];
    else target[i] = source[latent_index];
}
}

Tensor h3_rms_norm(const Tensor& x, const Tensor& weight, float eps) {
    if (weight.numel() != x.size(-1)) throw std::invalid_argument("H3 RMSNorm weight mismatch");
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    rms_kernel<<<x.numel() / x.size(-1), 256, 0, stream>>>(static_cast<const float*>(x.data()), static_cast<const float*>(weight.data()), static_cast<float*>(out.data()), x.size(-1), eps);
    finish();
    return out;
}

Tensor h3_rms_modulate(const Tensor& x, const Tensor& weight, const Tensor& mods,
                       const Tensor& rows, int offset, int vectors, float eps) {
    if (x.backend() != Backend::CUDA || x.dtype() != DataType::FP32 ||
        weight.backend() != Backend::CUDA || weight.dtype() != DataType::FP32 ||
        mods.backend() != Backend::CUDA || mods.dtype() != DataType::FP32 ||
        rows.backend() != Backend::CUDA || rows.dtype() != DataType::UINT8 ||
        x.ndim() != 2 || weight.numel() != x.size(1) || rows.numel() != x.size(0) * sizeof(int) ||
        mods.ndim() != 2 || mods.size(1) != int64_t(vectors) * 3 * x.size(1) ||
        offset < 0 || offset + 1 >= vectors || !x.is_contiguous() || !weight.is_contiguous() ||
        !mods.is_contiguous() || !rows.is_contiguous() || !std::isfinite(eps) || eps <= 0)
        throw std::invalid_argument("Invalid fused RMSNorm/AdaLN dimensions");
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    rms_modulate_kernel<<<x.size(0), 256>>>(static_cast<const float*>(x.data()),
        static_cast<const float*>(weight.data()), static_cast<const float*>(mods.data()),
        static_cast<const int*>(rows.data()), static_cast<float*>(out.data()), x.size(1), eps,
        offset, vectors);
    finish();
    return out;
}

void h3_euler_inplace(Tensor& state, const Tensor& velocity, float delta) {
    if (state.backend() != Backend::CUDA || velocity.backend() != Backend::CUDA ||
        state.dtype() != DataType::FP32 || velocity.dtype() != DataType::FP32 ||
        state.shape() != velocity.shape() || !state.is_contiguous() ||
        !velocity.is_contiguous() || !std::isfinite(delta)) {
        throw std::invalid_argument("CUDA Euler requires matching contiguous FP32 tensors");
    }
    euler_kernel<<<(state.numel() + 255) / 256, 256>>>(
        static_cast<float*>(state.data()), static_cast<const float*>(velocity.data()),
        state.numel(), delta);
    finish();
}

Tensor h3_modulate(const Tensor& x, const Tensor& mods, const Tensor& rows, int offset, int vectors) {
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    modulate_kernel<<<(x.numel() + 255) / 256, 256>>>(static_cast<const float*>(x.data()), nullptr, static_cast<const float*>(mods.data()), static_cast<const int*>(rows.data()), static_cast<float*>(out.data()), x.numel(), x.size(-1), offset, false, vectors);
    finish();
    return out;
}

Tensor h3_gated_residual(const Tensor& x, const Tensor& branch, const Tensor& mods, const Tensor& rows, int offset) {
    if (x.shape() != branch.shape()) throw std::invalid_argument("H3 residual shape mismatch");
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    modulate_kernel<<<(x.numel() + 255) / 256, 256>>>(static_cast<const float*>(x.data()), static_cast<const float*>(branch.data()), static_cast<const float*>(mods.data()), static_cast<const int*>(rows.data()), static_cast<float*>(out.data()), x.numel(), x.size(-1), offset, true, 6);
    finish();
    return out;
}

void h3_gated_residual_inplace(Tensor& x, const Tensor& branch, const Tensor& mods,
                               const Tensor& rows, int offset) {
    if (x.shape() != branch.shape()) throw std::invalid_argument("H3 residual shape mismatch");
    if (x.backend() != Backend::CUDA || x.dtype() != DataType::FP32 ||
        branch.backend() != Backend::CUDA || branch.dtype() != DataType::FP32 ||
        mods.backend() != Backend::CUDA || mods.dtype() != DataType::FP32 ||
        rows.backend() != Backend::CUDA || rows.dtype() != DataType::UINT8 ||
        !x.is_contiguous() || !branch.is_contiguous() || !mods.is_contiguous() || !rows.is_contiguous())
        throw std::invalid_argument("Invalid in-place H3 residual tensors");
    modulate_kernel<<<(x.numel() + 255) / 256, 256>>>(static_cast<const float*>(x.data()),
        static_cast<const float*>(branch.data()), static_cast<const float*>(mods.data()),
        static_cast<const int*>(rows.data()), static_cast<float*>(x.data()), x.numel(), x.size(-1),
        offset, true, 6);
    finish();
}

Tensor h3_swiglu(const Tensor& x, bool value_first) {
    if (x.ndim() != 2 || x.size(1) <= 0 || x.size(1) % 2) throw std::invalid_argument("SwiGLU requires an even feature width");
    Tensor out({x.size(0), x.size(1) / 2}, DataType::FP32, Backend::CUDA);
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    swiglu_kernel<<<(out.numel() + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(x.data()), static_cast<float*>(out.data()), out.numel(), x.size(1) / 2, value_first);
    finish();
    return out;
}

Tensor h3_attention(const Tensor& qkv, const Tensor& qn, const Tensor& kn, const Tensor& inv, const Tensor* positions) {
    if (qkv.ndim() != 2 || qkv.size(1) != 21504 || qn.numel() != 128 || kn.numel() != 128 || inv.numel() != 16)
        throw std::invalid_argument("Invalid H3 attention dimensions");
    return transformer_attention(qkv, 56, 128, qn, kn, inv, positions, false);
}

static Tensor attend_heads(const Tensor& q, const Tensor& k, const Tensor& v, bool causal);

Tensor transformer_attention(const Tensor& qkv, int head_count, int head_dim,
    const Tensor& qn, const Tensor& kn, const Tensor& inv, const Tensor* positions, bool per_head) {
    const int inner = head_count * head_dim;
    if ((head_dim != 64 && head_dim != 128) || head_count < 1 || qkv.ndim() != 2 || qkv.size(1) != inner * 3 ||
        qkv.size(0) < 1 || (qn.data() && qn.numel() != head_dim) || (kn.data() && kn.numel() != head_dim) ||
        (positions && (inv.numel() * 6 > head_dim || positions->shape() != std::vector<int64_t>{qkv.size(0), 3})))
        throw std::invalid_argument("Invalid transformer attention dimensions");
    const int tokens = qkv.size(0);
    const std::string backend = attention_backend();
    const bool use_flash = !per_head && std::string(linear_math_mode()) != "fp32" &&
        (backend == "flash-bf16" || backend == "sage-int8") &&
        ((head_count <= 56 && 56 % head_count == 0 && head_dim == 128) || (head_count == 32 && head_dim == 64));
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    if (use_flash) {
        Tensor q({head_count, tokens, head_dim}, DataType::BF16, Backend::CUDA);
        Tensor k(q.shape(), DataType::BF16, Backend::CUDA), v(q.shape(), DataType::BF16, Backend::CUDA);
        prepare_qkv_t<__nv_bfloat16><<<dim3(tokens, head_count), head_dim, 0, stream>>>(
            static_cast<const float*>(qkv.data()), static_cast<const float*>(qn.data()), static_cast<const float*>(kn.data()),
            static_cast<const float*>(inv.data()), positions ? static_cast<const float*>(positions->data()) : nullptr,
            static_cast<__nv_bfloat16*>(q.data()), static_cast<__nv_bfloat16*>(k.data()), static_cast<__nv_bfloat16*>(v.data()),
            tokens, head_count, head_dim, inv.numel(), per_head);
        check(cudaGetLastError());
        static const bool disable_vae_sage = []() {
            const char* e = std::getenv("H3_DISABLE_VAE_SAGE");
            return e && e[0] == '1';
        }();
        if (backend == "sage-int8" &&
            ((head_count == 56 && head_dim == 128) || (!disable_vae_sage && head_count == 32 && head_dim == 64)))
            return sage_attention_heads_bf16(q, k, v);
        return flash_attention_heads_bf16(q, k, v);
    }
    Tensor q({head_count, tokens, head_dim}, DataType::FP32, Backend::CUDA);
    Tensor k(q.shape(), DataType::FP32, Backend::CUDA), v(q.shape(), DataType::FP32, Backend::CUDA);
    prepare_qkv_t<float><<<dim3(tokens, head_count), head_dim, 0, stream>>>(static_cast<const float*>(qkv.data()), static_cast<const float*>(qn.data()), static_cast<const float*>(kn.data()), static_cast<const float*>(inv.data()), positions ? static_cast<const float*>(positions->data()) : nullptr,
        static_cast<float*>(q.data()), static_cast<float*>(k.data()), static_cast<float*>(v.data()), tokens, head_count, head_dim, inv.numel(), per_head);
    check(cudaGetLastError());
    return attend_heads(q, k, v, false);
}

static Tensor attend_heads(const Tensor& q, const Tensor& k, const Tensor& v, bool causal) {
    const int head_count = q.size(0), tokens = q.size(1), head_dim = q.size(2), inner = head_count * head_dim;
    if (!causal && std::string(linear_math_mode()) != "fp32" &&
        std::string(attention_backend()) == "flash-bf16" &&
        ((head_count == 56 && head_dim == 128) || (head_count == 32 && head_dim == 64)))
        return flash_attention_heads(q, k, v);
    Tensor heads(q.shape(), DataType::FP32, Backend::CUDA);
    // One query tile at a time bounds scores to 128 * tokens floats,
    // rather than materializing all heads' quadratic attention matrices.
    const bool accelerated=std::string(linear_math_mode())!="fp32";
    // Keep VAE (32 x 64) and FP32 reference tiling unchanged.
    // The 512-query tile is faster for the 480p-sized DiT sequence, but its
    // score workspace grows with head_count * tile * tokens.  Keep large
    // 768p/long sequences within the 24 GiB Ada budget by using the bounded
    // 128-query tile once the sequence exceeds the small-canvas regime.
    const bool large_canvas = tokens > 16384;
    const int tile=std::min(tokens,accelerated && !large_canvas && head_count==56 && head_dim==128 ? 512 : 128);
    Tensor scores({accelerated?head_count:1,tile,tokens}, DataType::FP32, Backend::CUDA);
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    auto& handle = persistent_handle;
    handle.get();
    handle.bind_stream(stream);
    blas_check(cublasSetMathMode(handle.value, accelerated?CUBLAS_TF32_TENSOR_OP_MATH:CUBLAS_PEDANTIC_MATH));
    const float scale = 1 / std::sqrt(float(head_dim)), zero = 0, one = 1;
    if(accelerated) {
        const long long head_stride=int64_t(tokens)*head_dim,score_stride=int64_t(tile)*tokens;
        for(int start=0;start<tokens;start+=tile) {
            const int count=std::min(tile,tokens-start);
            blas_check(cublasGemmStridedBatchedEx(handle.value,CUBLAS_OP_T,CUBLAS_OP_N,tokens,count,head_dim,&scale,
                k.data(),CUDA_R_32F,head_dim,head_stride,static_cast<const float*>(q.data())+start*head_dim,CUDA_R_32F,head_dim,head_stride,&zero,
                scores.data(),CUDA_R_32F,tokens,score_stride,head_count,CUBLAS_COMPUTE_32F_FAST_TF32,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            softmax_kernel<<<dim3(count,head_count),256,0,stream>>>(static_cast<float*>(scores.data()),tokens,start,causal,tile);
            blas_check(cublasGemmStridedBatchedEx(handle.value,CUBLAS_OP_N,CUBLAS_OP_N,head_dim,count,tokens,&one,
                v.data(),CUDA_R_32F,head_dim,head_stride,scores.data(),CUDA_R_32F,tokens,score_stride,&zero,
                static_cast<float*>(heads.data())+start*head_dim,CUDA_R_32F,head_dim,head_stride,head_count,CUBLAS_COMPUTE_32F_FAST_TF32,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    } else for (int head = 0; head < head_count; ++head) {
        const int64_t offset = int64_t(head) * tokens * head_dim;
        const auto* qp = static_cast<const float*>(q.data()) + offset;
        const auto* kp = static_cast<const float*>(k.data()) + offset;
        const auto* vp = static_cast<const float*>(v.data()) + offset;
        auto* op = static_cast<float*>(heads.data()) + offset;
        auto* sp = static_cast<float*>(scores.data());
        for (int start = 0; start < tokens; start += 128) {
            const int count = std::min(128, tokens - start);
            blas_check(cublasSgemm(handle.value, CUBLAS_OP_T, CUBLAS_OP_N, tokens, count, head_dim, &scale, kp, head_dim, qp + start * head_dim, head_dim, &zero, sp, tokens));
            softmax_kernel<<<count, 256, 0, stream>>>(sp, tokens, start, causal);
            check(cudaGetLastError());
            blas_check(cublasSgemm(handle.value, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, count, tokens, &one, vp, head_dim, sp, tokens, &zero, op + start * head_dim, head_dim));
        }
    }
    Tensor output({tokens, inner}, DataType::FP32, Backend::CUDA);
    merge_heads<<<(output.numel() + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(heads.data()), static_cast<float*>(output.data()), output.numel(), tokens, inner, head_dim);
    finish();
    return output;
}

Tensor h3_patchify(const Tensor& x) {
    if (x.backend() != Backend::CUDA || x.dtype() != DataType::FP32 || x.ndim() != 4 ||
        x.size(3) != 24 || x.size(0) <= 0 || x.size(1) <= 0 || x.size(2) <= 0 || x.size(1) % 2 || x.size(2) % 2)
        throw std::invalid_argument("H3 patchify requires CUDA FP32 [T,even_H,even_W,24]");
    Tensor rows({x.size(0) * (x.size(1) / 2) * (x.size(2) / 2), 96}, DataType::FP32, Backend::CUDA);
    patch_kernel<<<(x.numel() + 255) / 256, 256>>>(static_cast<const float*>(x.data()), static_cast<float*>(rows.data()), x.numel(), x.size(1), x.size(2), false);
    finish();
    return rows;
}

__global__ void audio_prepare(const float* source,float* q,float* k,float* v,int64_t count,int t) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
    int d=i%256,row=(i/256)%t,head=(i/(256*t))%8,stereo=i/(int64_t(8)*t*256);
    int64_t src=(int64_t(stereo)*t+row)*6144+head*256+d;
    q[i]=source[src];k[i]=source[src+2048];v[i]=source[src+4096];
}
__global__ void audio_pool(const float* x,float* y,int64_t count,int t) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
    int d=i%32,row=(i/32)%t,stereo=i/(int64_t(t)*32);float sum=0;
    for(int head=0;head<8;++head)for(int j=0;j<8;++j)sum+=x[(int64_t(row)*16+stereo*8+head)*256+d*8+j];
    y[i]=sum/64.f;
}
Tensor audio_posterior_attention(const Tensor& qkv) {
    if(qkv.shape().size()!=3||qkv.size(0)!=2||qkv.size(2)!=6144)throw std::invalid_argument("Audio QKV expects [2,T,6144]");
    const int t=qkv.size(1);
    Tensor q({16,t,256},DataType::FP32,Backend::CUDA),k(q.shape(),DataType::FP32,Backend::CUDA),v(q.shape(),DataType::FP32,Backend::CUDA);
    audio_prepare<<<(q.numel()+255)/256,256>>>(static_cast<const float*>(qkv.data()),static_cast<float*>(q.data()),static_cast<float*>(k.data()),static_cast<float*>(v.data()),q.numel(),t);finish();
    auto attended=attend_heads(q,k,v,true);
    Tensor out({2*t,32},DataType::FP32,Backend::CUDA);
    audio_pool<<<(out.numel()+255)/256,256>>>(static_cast<const float*>(attended.data()),static_cast<float*>(out.data()),out.numel(),t);finish();return out;
}

Tensor h3_unpatchify(const Tensor& rows, int frames, int height, int width) {
    if (frames <= 0 || height <= 0 || width <= 0 || height % 2 || width % 2 ||
        rows.shape() != std::vector<int64_t>{int64_t(frames) * (height / 2) * (width / 2), 96})
        throw std::invalid_argument("H3 unpatchify dimensions mismatch");
    Tensor out({frames, height, width, 24}, DataType::FP32, Backend::CUDA);
    patch_kernel<<<(out.numel() + 255) / 256, 256>>>(static_cast<const float*>(rows.data()), static_cast<float*>(out.data()), out.numel(), height, width, true);
    finish();
    return out;
}

Tensor channel_affine(const Tensor& x, const Tensor& scale, const Tensor& bias) {
    if (scale.numel() != x.size(-1) || (bias.data() && bias.numel() != scale.numel())) throw std::invalid_argument("Invalid channel affine shape");
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    affine_kernel<<<(out.numel() + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(x.data()), nullptr, static_cast<const float*>(scale.data()), static_cast<const float*>(bias.data()), static_cast<float*>(out.data()), x.numel(), scale.numel());
    finish();
    return out;
}

Tensor scaled_residual(const Tensor& x, const Tensor& branch, const Tensor& scale) {
    if (x.shape() != branch.shape() || scale.numel() != x.size(-1)) throw std::invalid_argument("Invalid scaled residual shape");
    Tensor out(x.shape(), DataType::FP32, Backend::CUDA);
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    affine_kernel<<<(out.numel() + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(x.data()), static_cast<const float*>(branch.data()), static_cast<const float*>(scale.data()), nullptr, static_cast<float*>(out.data()), x.numel(), scale.numel());
    finish();
    return out;
}

Tensor vae_unpatchify_pixels(const Tensor& rows, int frames, int height, int width, bool finalize) {
    if (rows.shape() != std::vector<int64_t>{int64_t(frames) * height * width, 3072}) throw std::invalid_argument("Invalid VAE patch rows");
    Tensor pixels({frames * 4, height * 16, width * 16, 3}, DataType::FP32, Backend::CUDA);
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    pixel_kernel<<<(pixels.numel() + 255) / 256, 256, 0, stream>>>(static_cast<const float*>(rows.data()), static_cast<float*>(pixels.data()), pixels.numel(), height, width, finalize);
    finish();
    return pixels;
}

__global__ void convrot_input(const float* input, float* output, int groups_per_row) {
    __shared__ float values[256];
    const int tid = threadIdx.x;
    const int64_t group = blockIdx.x;
    values[tid] = input[group * 256 + tid];
    __syncthreads();
    for (int stride = 1; stride < 256; stride *= 4) {
        const int part = (tid / stride) % 4, base = tid - part * stride;
        const float a = values[base], b = values[base + stride], c = values[base + 2 * stride], d = values[base + 3 * stride];
        float value = ((part == 3 ? -a : a) + (part == 2 ? -b : b)) + (part == 1 ? -c : c);
        value += part == 0 ? -d : d;
        __syncthreads();
        values[tid] = value;
        __syncthreads();
    }
    output[group * 256 + tid] = values[tid] / 16;
}

__global__ void i8_decode(const int8_t* source, float* target, int64_t count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) target[i] = source[i];
}

__global__ void prepare_qwen(const float* qi, const float* ki, const float* vi, const float* qn, const float* kn,
                              float* q, float* k, float* v, int tokens,const float* positions) {
    __shared__ float qvals[128], kvals[128], qs[128], ks[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x, kvhead = head / 8;
    const float qv = qi[int64_t(row) * 8192 + head * 128 + d], kv = ki[int64_t(row) * 1024 + kvhead * 128 + d];
    qs[d] = qv * qv; ks[d] = kv * kv;
    __syncthreads();
    for (int stride = 64; stride; stride /= 2) { if (d < stride) { qs[d] += qs[d + stride]; ks[d] += ks[d + stride]; } __syncthreads(); }
    qvals[d] = qv * rsqrtf(qs[0] / 128 + 1e-6f) * qn[d];
    kvals[d] = kv * rsqrtf(ks[0] / 128 + 1e-6f) * kn[d];
    __syncthreads();
    const int freq=d%64,axis=(freq%3==1&&freq<60)?1:(freq%3==2&&freq<60)?2:0;
    const float position=positions?positions[row*3+axis]:float(row);
    const float angle = position * powf(5000000.0f, -float(freq) / 64);
    float s, c; sincosf(angle, &s, &c);
    const float sign = d < 64 ? -1.0f : 1.0f;
    const int other = (d + 64) % 128;
    const int64_t dst = (int64_t(head) * tokens + row) * 128 + d;
    q[dst] = qvals[d] * c + sign * qvals[other] * s;
    k[dst] = kvals[d] * c + sign * kvals[other] * s;
    v[dst] = vi[int64_t(row) * 1024 + kvhead * 128 + d];
}

Tensor qwen_attention(const Tensor& qi, const Tensor& ki, const Tensor& vi, const Tensor& qn, const Tensor& kn,const Tensor* positions) {
    const int tokens = qi.size(0);
    if (qi.shape() != std::vector<int64_t>{tokens, 8192} || ki.shape() != std::vector<int64_t>{tokens, 1024} || vi.shape() != ki.shape() || qn.numel() != 128 || kn.numel() != 128)
        throw std::invalid_argument("Unexpected Qwen3-VL attention shape");
    Tensor q({64, tokens, 128}, DataType::FP32, Backend::CUDA), k(q.shape(), DataType::FP32, Backend::CUDA), v(q.shape(), DataType::FP32, Backend::CUDA);
    if(positions&&(positions->shape()!=std::vector<int64_t>{tokens,3}||positions->backend()!=Backend::CUDA||positions->dtype()!=DataType::FP32))throw std::invalid_argument("Qwen MRoPE shape mismatch");
    prepare_qwen<<<dim3(tokens, 64), 128>>>(static_cast<const float*>(qi.data()), static_cast<const float*>(ki.data()), static_cast<const float*>(vi.data()), static_cast<const float*>(qn.data()), static_cast<const float*>(kn.data()), static_cast<float*>(q.data()), static_cast<float*>(k.data()), static_cast<float*>(v.data()), tokens,positions?static_cast<const float*>(positions->data()):nullptr);
    check(cudaGetLastError());
    return attend_heads(q, k, v, true);
}

__global__ void prepare_vision(const float* qkv,const float* positions,float* q,float* k,float* v,int tokens) {
    const int row=blockIdx.x,head=blockIdx.y,d=threadIdx.x;
    if(d>=72)return;
    const int other=(d+36)%72,freq=d%36;
    const float angle=positions[row*2+(freq<18?0:1)]*powf(10000.f,-float(freq%18)/18);
    float s,c;sincosf(angle,&s,&c);const float sign=d<36?-1.f:1.f;
    const int64_t base=int64_t(row)*3456+head*72,dst=(int64_t(head)*tokens+row)*72+d;
    q[dst]=qkv[base+d]*c+sign*qkv[base+other]*s;
    k[dst]=qkv[base+1152+d]*c+sign*qkv[base+1152+other]*s;
    v[dst]=qkv[base+2304+d];
}
Tensor vision_attention(const Tensor& qkv,const Tensor& positions) {
    const int n=qkv.size(0);
    if(qkv.shape()!=std::vector<int64_t>{n,3456}||positions.shape()!=std::vector<int64_t>{n,2})throw std::invalid_argument("Vision attention shape mismatch");
    Tensor q({16,n,72},DataType::FP32,Backend::CUDA),k(q.shape(),DataType::FP32,Backend::CUDA),v(q.shape(),DataType::FP32,Backend::CUDA);
    prepare_vision<<<dim3(n,16),128>>>(static_cast<const float*>(qkv.data()),static_cast<const float*>(positions.data()),static_cast<float*>(q.data()),static_cast<float*>(k.data()),static_cast<float*>(v.data()),n);
    return attend_heads(q,k,v,false);
}
__global__ void gelu_kernel(const float* x,float* y,int64_t count,bool approximate) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;const float v=x[i];
    y[i]=.5f*v*(1+(approximate?tanhf(.7978845608f*(v+.044715f*v*v*v)):erff(v*.7071067812f)));
}
Tensor gelu(const Tensor& x,bool approximate) {
    Tensor out(x.shape(),DataType::FP32,Backend::CUDA);
    gelu_kernel<<<(x.numel()+255)/256,256>>>(static_cast<const float*>(x.data()),static_cast<float*>(out.data()),x.numel(),approximate);finish();return out;
}

__global__ void convrot_input_rowmax(const float* input, float* output, unsigned int* row_max_bits, int groups_per_row) {
    __shared__ float values[256];
    __shared__ unsigned int max_vals[256];
    const int tid = threadIdx.x;
    const int64_t group = blockIdx.x;
    values[tid] = input[group * 256 + tid];
    __syncthreads();
    for (int stride = 1; stride < 256; stride *= 4) {
        const int part = (tid / stride) % 4, base = tid - part * stride;
        const float a = values[base], b = values[base + stride], c = values[base + 2 * stride], d = values[base + 3 * stride];
        float value = ((part == 3 ? -a : a) + (part == 2 ? -b : b)) + (part == 1 ? -c : c);
        value += part == 0 ? -d : d;
        __syncthreads();
        values[tid] = value;
        __syncthreads();
    }
    const float v = values[tid] / 16.0f;
    output[group * 256 + tid] = v;
    max_vals[tid] = __float_as_uint(fabsf(v));
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) max_vals[tid] = max(max_vals[tid], max_vals[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) atomicMax(&row_max_bits[group / groups_per_row], max_vals[0]);
}

__global__ void convrot_row_scales_kernel(const unsigned int* row_max_bits, float* row_scales, int m) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < m) row_scales[r] = fmaxf(__uint_as_float(row_max_bits[r]) / 127.0f, 1e-8f);
}

__global__ void quantize_row_i8_kernel(const float* rotated, const float* row_scales, int8_t* x_q, int64_t count, int k) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float inv = 1.0f / row_scales[i / k];
    const int q = __float2int_rn(rotated[i] * inv);
    x_q[i] = static_cast<int8_t>(max(-127, min(127, q)));
}

__global__ void int32_dequant_scale_bias(const int32_t* y_i32, const float* x_scales, const float* w_scales,
                                         const float* bias, float* out, int64_t count, int n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int row = static_cast<int>(i / n);
    const int col = static_cast<int>(i % n);
    out[i] = static_cast<float>(y_i32[i]) * (x_scales[row] * w_scales[col]) + (bias ? bias[col] : 0.0f);
}

namespace {
struct ConvRotLtHandle {
    cublasLtHandle_t value = nullptr;
    ConvRotLtHandle() = default;
    ~ConvRotLtHandle() { if (value) cublasLtDestroy(value); }
    cublasLtHandle_t get() {
        if (!value && cublasLtCreate(&value) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("ConvRot cuBLASLt create failed");
        return value;
    }
};
thread_local ConvRotLtHandle convrot_lt;

struct Int8LtPlan {
    int m = 0, k = 0, n = 0;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t algo{};
    Int8LtPlan() = default;
    ~Int8LtPlan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op) cublasLtMatmulDescDestroy(op);
    }
    Int8LtPlan(const Int8LtPlan&) = delete;
    Int8LtPlan& operator=(const Int8LtPlan&) = delete;
};
thread_local std::vector<std::unique_ptr<Int8LtPlan>> int8_lt_plans;
thread_local Tensor int8_lt_workspace;

Int8LtPlan& get_int8_lt_plan(int m_pad, int k, int n) {
    for (const auto& cached : int8_lt_plans) {
        if (cached->m == m_pad && cached->k == k && cached->n == n) return *cached;
    }
    auto plan = std::make_unique<Int8LtPlan>();
    plan->m = m_pad; plan->k = k; plan->n = n;
    constexpr size_t ws_bytes = size_t(4) << 20;
    cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32I, CUDA_R_32I) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->la, CUDA_R_8I, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->lb, CUDA_R_8I, k, m_pad, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&plan->lc, CUDA_R_32I, n, m_pad, n) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceCreate(&plan->pref) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceSetAttribute(plan->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("INT8 ConvRot cuBLASLt layout failed");
    int count = 0;
    const auto st = cublasLtMatmulAlgoGetHeuristic(convrot_lt.get(), plan->op, plan->la, plan->lb,
                                                    plan->lc, plan->lc, plan->pref, 1, &plan->algo, &count);
    if (st != CUBLAS_STATUS_SUCCESS || !count)
        throw std::runtime_error("No INT8 Tensor Core algorithm for " + std::to_string(m_pad) + "x" + std::to_string(k) + "x" + std::to_string(n));
    int8_lt_plans.emplace_back(std::move(plan));
    return *int8_lt_plans.back();
}
}

Tensor convrot_linear(const Tensor& input, const Tensor& weight, const Tensor& scales, const Tensor& bias) {
    if (input.ndim() != 2 || weight.ndim() != 2 || input.size(1) != weight.size(1) || input.size(1) % 256 ||
        weight.dtype() != DataType::INT8 || scales.numel() != weight.size(0) ||
        (bias.data() && bias.numel() != weight.size(0)))
        throw std::invalid_argument("Invalid H256 convrot linear dimensions");
    const int m = static_cast<int>(input.size(0)), n = static_cast<int>(weight.size(0)), k = static_cast<int>(weight.size(1));
    const std::string mode = linear_math_mode();
    const bool use_int8_tc = mode != "fp32" && mode != "tf32" && m >= 16 && (n % 4 == 0);
    if (use_int8_tc) {
        const int m_pad = (m + 3) & ~3;
        const int groups_per_row = k / 256;
        Tensor rotated(input.shape(), DataType::FP32, Backend::CUDA);
        Tensor row_max_bits({m}, DataType::FP32, Backend::CUDA);
        check(cudaMemset(row_max_bits.data(), 0, row_max_bits.size_bytes()));
        convrot_input_rowmax<<<int64_t(m) * groups_per_row, 256>>>(
            static_cast<const float*>(input.data()), static_cast<float*>(rotated.data()),
            static_cast<unsigned int*>(row_max_bits.data()), groups_per_row);
        Tensor row_scales({m}, DataType::FP32, Backend::CUDA);
        convrot_row_scales_kernel<<<(m + 255) / 256, 256>>>(
            static_cast<const unsigned int*>(row_max_bits.data()), static_cast<float*>(row_scales.data()), m);
        Tensor x_q({m_pad, k}, DataType::INT8, Backend::CUDA);
        if (m_pad > m) {
            check(cudaMemset(static_cast<int8_t*>(x_q.data()) + int64_t(m) * k, 0, size_t(m_pad - m) * k));
        }
        quantize_row_i8_kernel<<<(int64_t(m) * k + 255) / 256, 256>>>(
            static_cast<const float*>(rotated.data()), static_cast<const float*>(row_scales.data()),
            static_cast<int8_t*>(x_q.data()), int64_t(m) * k, k);
        rotated = Tensor();
        row_max_bits = Tensor();
        check(cudaGetLastError());

        Tensor y_i32({m_pad, n}, DataType::FP32, Backend::CUDA);
        constexpr size_t ws_bytes = size_t(4) << 20;
        if (!int8_lt_workspace.data()) int8_lt_workspace = Tensor({int64_t(ws_bytes)}, DataType::UINT8, Backend::CUDA);
        Int8LtPlan& plan = get_int8_lt_plan(m_pad, k, n);
        const int32_t alpha = 1, beta = 0;
        if (cublasLtMatmul(convrot_lt.get(), plan.op, &alpha, weight.data(), plan.la, x_q.data(), plan.lb,
                           &beta, y_i32.data(), plan.lc, y_i32.data(), plan.lc, &plan.algo.algo,
                           int8_lt_workspace.data(), ws_bytes, nullptr) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("INT8 ConvRot Tensor Core GEMM failed");
        x_q = Tensor();

        Tensor out({m, n}, DataType::FP32, Backend::CUDA);
        int32_dequant_scale_bias<<<(int64_t(m) * n + 255) / 256, 256>>>(
            static_cast<const int32_t*>(y_i32.data()), static_cast<const float*>(row_scales.data()),
            static_cast<const float*>(scales.data()), bias.data() ? static_cast<const float*>(bias.data()) : nullptr,
            static_cast<float*>(out.data()), int64_t(m) * n, n);
        finish();
        return out;
    }
    Tensor rotated(input.shape(), DataType::FP32, Backend::CUDA), decoded(weight.shape(), DataType::FP32, Backend::CUDA);
    convrot_input<<<input.numel() / 256, 256>>>(static_cast<const float*>(input.data()), static_cast<float*>(rotated.data()), input.size(1) / 256);
    i8_decode<<<(weight.numel() + 255) / 256, 256>>>(static_cast<const int8_t*>(weight.data()), static_cast<float*>(decoded.data()), weight.numel());
    check(cudaGetLastError());
    Tensor out({m, n}, DataType::FP32, Backend::CUDA);
    auto& handle = persistent_handle;
    handle.get();
    blas_check(cublasSetMathMode(handle.value, CUBLAS_PEDANTIC_MATH));
    const float one = 1, zero = 0;
    if(mode!="fp32"&&m>=16) {
        blas_check(cublasSetMathMode(handle.value,CUBLAS_TF32_TENSOR_OP_MATH));
        blas_check(cublasGemmEx(handle.value,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&one,decoded.data(),CUDA_R_32F,k,rotated.data(),CUDA_R_32F,k,&zero,out.data(),CUDA_R_32F,n,CUBLAS_COMPUTE_32F_FAST_TF32,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else blas_check(cublasSgemm(handle.value, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, static_cast<const float*>(decoded.data()), k, static_cast<const float*>(rotated.data()), k, &zero, static_cast<float*>(out.data()), n));
    finish();
    return channel_affine(out, scales, bias);
}

// ============================================================================
// NVFP4 (E2M1 block-16 + FP8 E4M3 block scales + global FP32 scale) ConvRot-256
// ============================================================================
namespace {
__device__ __forceinline__ float e2m1_nibble_to_float(uint8_t nib) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

__global__ void convrot_input_bf16_kernel(const float* input, __nv_bfloat16* output) {
    __shared__ float values[256];
    const int64_t group = blockIdx.x;
    const int tid = threadIdx.x;
    values[tid] = input[group * 256 + tid];
    __syncthreads();
    for (int stride = 1; stride < 256; stride *= 4) {
        const int part = (tid / stride) % 4, base = tid - part * stride;
        const float a = values[base], b = values[base + stride], c = values[base + 2 * stride], d = values[base + 3 * stride];
        float value = ((part == 3 ? -a : a) + (part == 2 ? -b : b)) + (part == 1 ? -c : c);
        value += part == 0 ? -d : d;
        __syncthreads();
        values[tid] = value;
        __syncthreads();
    }
    output[group * 256 + tid] = __float2bfloat16_rn(values[tid] * 0.0625f);
}

// Vectorized NVFP4 -> FP8 E4M3 unpack: 1 thread per 16-element block (8 packed bytes -> 16 FP8 bytes).
// Since block_scales_fp8 <= 448.0 and |e2m1| <= 6.0, (e2m1 * block_scale) / 6.0 always fits
// inside FP8 E4M3 [-448, +448] without clipping, using exact tensor weight scale (6.0 * global_scale).
__device__ __forceinline__ uint8_t fp8_e4m3_bits(float v) {
    __nv_fp8_e4m3 f8(fmaxf(-448.0f, fminf(448.0f, v)));
    return f8.__x;
}

__global__ void nvfp4_unpack_fp8_vec16_kernel(const uint8_t* __restrict__ packed,
                                              const uint8_t* __restrict__ block_scales_fp8,
                                              uint8_t* __restrict__ out_fp8,
                                              int n, int num_groups) {
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (row >= n || group >= num_groups) return;
    const int64_t gidx = int64_t(row) * num_groups + group;
    __nv_fp8_e4m3 s8;
    s8.__x = block_scales_fp8[gidx];
    const float eff_scale = static_cast<float>(s8) * (1.0f / 6.0f);

    const uint2 p8 = reinterpret_cast<const uint2*>(packed)[gidx];
    auto unpack_u32 = [eff_scale](uint32_t word, uint32_t& lo_out, uint32_t& hi_out) {
        const uint8_t b0 = word & 0xFFu;
        const uint8_t b1 = (word >> 8) & 0xFFu;
        const uint8_t b2 = (word >> 16) & 0xFFu;
        const uint8_t b3 = (word >> 24) & 0xFFu;
        lo_out = uint32_t(fp8_e4m3_bits(e2m1_nibble_to_float(b0 & 0xFu) * eff_scale))
               | (uint32_t(fp8_e4m3_bits(e2m1_nibble_to_float((b0 >> 4) & 0xFu) * eff_scale)) << 8)
               | (uint32_t(fp8_e4m3_bits(e2m1_nibble_to_float(b1 & 0xFu) * eff_scale)) << 16)
               | (uint32_t(fp8_e4m3_bits(e2m1_nibble_to_float((b1 >> 4) & 0xFu) * eff_scale)) << 24);
        hi_out = uint32_t(fp8_e4m3_bits(e2m1_nibble_to_float(b2 & 0xFu) * eff_scale))
               | (uint32_t(fp8_e4m3_bits(e2m1_nibble_to_float((b2 >> 4) & 0xFu) * eff_scale)) << 8)
               | (uint32_t(fp8_e4m3_bits(e2m1_nibble_to_float(b3 & 0xFu) * eff_scale)) << 16)
               | (uint32_t(fp8_e4m3_bits(e2m1_nibble_to_float((b3 >> 4) & 0xFu) * eff_scale)) << 24);
    };
    uint4 out16;
    unpack_u32(p8.x, out16.x, out16.y);
    unpack_u32(p8.y, out16.z, out16.w);
    reinterpret_cast<uint4*>(out_fp8)[gidx] = out16;
}

// ConvRot-256 input rotation + tensor-wide absmax reduction in a single kernel (zero host sync).
__global__ void convrot_input_tensor_amax_kernel(const float* __restrict__ input,
                                                 float* __restrict__ rotated,
                                                 unsigned int* __restrict__ max_bits) {
    __shared__ float values[256];
    __shared__ unsigned int smax[256];
    const int64_t group = blockIdx.x;
    const int tid = threadIdx.x;
    values[tid] = input[group * 256 + tid];
    __syncthreads();
    for (int stride = 1; stride < 256; stride *= 4) {
        const int part = (tid / stride) % 4, base = tid - part * stride;
        const float a = values[base], b = values[base + stride], c = values[base + 2 * stride], d = values[base + 3 * stride];
        float value = ((part == 3 ? -a : a) + (part == 2 ? -b : b)) + (part == 1 ? -c : c);
        value += part == 0 ? -d : d;
        __syncthreads();
        values[tid] = value;
        __syncthreads();
    }
    const float r = values[tid] * 0.0625f;
    rotated[group * 256 + tid] = r;
    smax[tid] = __float_as_uint(fabsf(r));
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) smax[tid] = max(smax[tid], smax[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) atomicMax(max_bits, smax[0]);
}

// Vectorized FP32 -> FP8 E4M3 activation quantizer reading device-resident absmax (zero host sync).
// Also initializes a_scale (= 6.0 * global_scale) and b_scale (= act_scale) on device.
__global__ void quantize_rotated_fp8_vec4_kernel(const float* __restrict__ rotated,
                                                 const unsigned int* __restrict__ max_bits,
                                                 float global_scale,
                                                 float* __restrict__ a_scale_out,
                                                 float* __restrict__ b_scale_out,
                                                 uint8_t* __restrict__ dst_fp8,
                                                 int64_t num_vec4,
                                                 int64_t pad_vec4) {
    const float max_abs = __uint_as_float(max_bits[0]);
    const float act_scale = fmaxf(max_abs * (1.0f / 448.0f), 1e-8f);
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx == 0) {
        a_scale_out[0] = 6.0f * global_scale;
        b_scale_out[0] = act_scale;
    }
    if (idx >= pad_vec4) return;
    if (idx >= num_vec4) {
        reinterpret_cast<uint32_t*>(dst_fp8)[idx] = 0u;
        return;
    }
    const float inv = 1.0f / act_scale;
    const float4 v = reinterpret_cast<const float4*>(rotated)[idx];
    const uint32_t packed = uint32_t(fp8_e4m3_bits(v.x * inv))
                          | (uint32_t(fp8_e4m3_bits(v.y * inv)) << 8)
                          | (uint32_t(fp8_e4m3_bits(v.z * inv)) << 16)
                          | (uint32_t(fp8_e4m3_bits(v.w * inv)) << 24);
    reinterpret_cast<uint32_t*>(dst_fp8)[idx] = packed;
}

__global__ void nvfp4_unpack_bf16_kernel(const uint8_t* packed, const uint8_t* block_scales_fp8,
                                         float global_scale, __nv_bfloat16* out,
                                         int64_t num_bytes, int k_half, int num_groups) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;
    const int row = static_cast<int>(idx / k_half);
    const int col_pair = static_cast<int>(idx % k_half);
    const int group = col_pair >> 3; // 8 bytes = 16 FP4 elements = 1 block scale
    __nv_fp8_e4m3 s8;
    s8.__x = block_scales_fp8[int64_t(row) * num_groups + group];
    const float scale = static_cast<float>(s8) * global_scale;
    const uint8_t b = packed[idx];
    const float v0 = e2m1_nibble_to_float(b & 0xFu) * scale;
    const float v1 = e2m1_nibble_to_float((b >> 4) & 0xFu) * scale;
    out[idx * 2] = __float2bfloat16_rn(v0);
    out[idx * 2 + 1] = __float2bfloat16_rn(v1);
}

__global__ void nvfp4_unpack_f32_kernel(const uint8_t* packed, const uint8_t* block_scales_fp8,
                                        float global_scale, float* out,
                                        int64_t num_bytes, int k_half, int num_groups) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;
    const int row = static_cast<int>(idx / k_half);
    const int col_pair = static_cast<int>(idx % k_half);
    const int group = col_pair >> 3;
    __nv_fp8_e4m3 s8;
    s8.__x = block_scales_fp8[int64_t(row) * num_groups + group];
    const float scale = static_cast<float>(s8) * global_scale;
    const uint8_t b = packed[idx];
    out[idx * 2] = e2m1_nibble_to_float(b & 0xFu) * scale;
    out[idx * 2 + 1] = e2m1_nibble_to_float((b >> 4) & 0xFu) * scale;
}

__global__ void add_bias_row_kernel(float* out, const float* bias, int64_t count, int n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] += bias[i % n];
}

// Reusable per-thread scratch buffers for NVFP4 (avoids per-layer cudaMalloc).
thread_local Tensor nvfp4_bf16_scratch;
thread_local int64_t nvfp4_bf16_scratch_elems = 0;

struct Nvfp4Fp8Workspace {
    Tensor w_fp8;
    int64_t w_fp8_elems = 0;
    Tensor x_rot;
    int64_t x_rot_elems = 0;
    Tensor x_fp8;
    int64_t x_fp8_elems = 0;
    Tensor out_pad;
    int64_t out_pad_elems = 0;
    Tensor max_bits;
    Tensor a_scale;
    Tensor b_scale;
    Tensor row_scales;
    int64_t row_scales_elems = 0;
    Tensor lt_ws;
};
thread_local Nvfp4Fp8Workspace nvfp4_fp8_ws;

struct Nvfp4Fp8LtPlan {
    int m_pad = 0, k = 0, n = 0;
    bool supported = false;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t algo{};
    Nvfp4Fp8LtPlan() = default;
    ~Nvfp4Fp8LtPlan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op) cublasLtMatmulDescDestroy(op);
    }
    Nvfp4Fp8LtPlan(const Nvfp4Fp8LtPlan&) = delete;
    Nvfp4Fp8LtPlan& operator=(const Nvfp4Fp8LtPlan&) = delete;
};
thread_local std::vector<std::unique_ptr<Nvfp4Fp8LtPlan>> nvfp4_fp8_plans;

bool runtime_sm89_available() {
    static int sm = -1;
    if (sm < 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            sm = prop.major * 10 + prop.minor;
        else
            sm = 0;
    }
    return sm >= 89;
}

Nvfp4Fp8LtPlan& get_nvfp4_fp8_plan(int m_pad, int k, int n) {
    for (const auto& cached : nvfp4_fp8_plans) {
        if (cached->m_pad == m_pad && cached->k == k && cached->n == n)
            return *cached;
    }
    auto plan = std::make_unique<Nvfp4Fp8LtPlan>();
    plan->m_pad = m_pad;
    plan->k = k;
    plan->n = n;
    constexpr size_t ws_bytes = size_t(32) << 20;
    if (!nvfp4_fp8_ws.a_scale.data()) nvfp4_fp8_ws.a_scale = Tensor({1}, DataType::FP32, Backend::CUDA);
    if (!nvfp4_fp8_ws.b_scale.data()) nvfp4_fp8_ws.b_scale = Tensor({1}, DataType::FP32, Backend::CUDA);
    if (!nvfp4_fp8_ws.lt_ws.data()) nvfp4_fp8_ws.lt_ws = Tensor({int64_t(ws_bytes)}, DataType::UINT8, Backend::CUDA);

    cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
    const int8_t fast_accum = 1;
    const void* a_scale_ptr = nvfp4_fp8_ws.a_scale.data();
    const void* b_scale_ptr = nvfp4_fp8_ws.b_scale.data();
    bool ok =
        cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_ptr, sizeof(b_scale_ptr)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->la, CUDA_R_8F_E4M3, k, n, k) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->lb, CUDA_R_8F_E4M3, k, m_pad, k) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->lc, CUDA_R_32F, n, m_pad, n) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceCreate(&plan->pref) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceSetAttribute(plan->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) == CUBLAS_STATUS_SUCCESS;
    int count = 0;
    if (ok) {
        ok = cublasLtMatmulAlgoGetHeuristic(convrot_lt.get(), plan->op, plan->la, plan->lb,
                                            plan->lc, plan->lc, plan->pref, 1, &plan->algo, &count) == CUBLAS_STATUS_SUCCESS && count > 0;
    }
    plan->supported = ok;
    nvfp4_fp8_plans.emplace_back(std::move(plan));
    return *nvfp4_fp8_plans.back();
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(CUDA_R_4F_E2M1)
bool runtime_sm120_available() {
    static int major = -1;
    if (major < 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            major = prop.major;
        else
            major = 0;
    }
    return major >= 12;
}

// Blackwell SM 12.0+ hardware NVFP4 quantization kernel (block-16 E2M1 + UE4M3 scales).
__device__ __forceinline__ uint8_t float_to_e2m1_nibble(float v) {
    const uint8_t sign = v < 0.0f ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if (a >= 5.0f) mag = 7u;
    else if (a >= 3.5f) mag = 6u;
    else if (a >= 2.5f) mag = 5u;
    else if (a >= 1.75f) mag = 4u;
    else if (a >= 1.25f) mag = 3u;
    else if (a >= 0.75f) mag = 2u;
    else if (a >= 0.25f) mag = 1u;
    return sign | mag;
}

__global__ void quantize_act_nvfp4_block16(const float* rotated, uint8_t* x_fp4,
                                           uint8_t* x_scales_fp8, float global_scale,
                                           int m, int k) {
    const int row = blockIdx.y;
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    const int groups = k / 16;
    if (row >= m || group >= groups) return;
    const float* src = rotated + int64_t(row) * k + group * 16;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(src[i]));
    const float ls = fminf(448.0f, fmaxf(1e-6f, amax / (6.0f * global_scale)));
    const __nv_fp8_e4m3 s8(ls);
    x_scales_fp8[int64_t(row) * groups + group] = s8.__x;
    const float inv = 1.0f / fmaxf(static_cast<float>(s8) * global_scale, 1e-12f);
    uint8_t* dst = x_fp4 + int64_t(row) * (k / 2) + group * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t lo = float_to_e2m1_nibble(src[2 * i] * inv);
        const uint8_t hi = float_to_e2m1_nibble(src[2 * i + 1] * inv);
        dst[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
}
#endif
}

const char* nvfp4_execution_backend() {
    if (nvfp4_sm120_tc_available()) return "sm120_hw_nvfp4_tc";
    static const bool disable_int8_tc = []() {
        const char* e = std::getenv("H3_DISABLE_INT8_NVFP4");
        return e && e[0] == '1';
    }();
    if (!disable_int8_tc && nvfp4_int8_tc_available()) return "sm89_nvfp4_int8_tc";
    if (runtime_sm89_available()) return "sm89_nvfp4_unpack_fp8_tc";
    return "sm80_nvfp4_unpack_bf16_tc";
}

Tensor convrot_linear_nvfp4(const Tensor& input, const Tensor& packed_weight,
                            const Tensor& block_scales_fp8, float global_scale,
                            const Tensor& bias) {
    if (input.ndim() != 2 || packed_weight.ndim() != 2 || block_scales_fp8.ndim() != 2 ||
        packed_weight.dtype() != DataType::UINT8 || block_scales_fp8.dtype() != DataType::FP8_E4M3 ||
        input.size(1) % 256 != 0 || packed_weight.size(1) * 2 != input.size(1) ||
        block_scales_fp8.size(0) != packed_weight.size(0) ||
        block_scales_fp8.size(1) * 16 != input.size(1) ||
        !std::isfinite(global_scale) || global_scale <= 0.0f ||
        (bias.data() && bias.numel() != packed_weight.size(0)))
        throw std::invalid_argument("Invalid NVFP4 ConvRot-256 linear dimensions");

    const int m = static_cast<int>(input.size(0));
    const int n = static_cast<int>(packed_weight.size(0));
    const int k = static_cast<int>(input.size(1));
    const int k_half = k / 2;
    const int num_groups = k / 16;
    const std::string mode = linear_math_mode();

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(CUDA_R_4F_E2M1)
    if (mode != "fp32" && runtime_sm120_available() && m >= 16 && (n % 16 == 0)) {
        // Blackwell SM 12.0+ native NVFP4 block-16 Tensor Core path via cuBLASLt.
        Tensor rotated(input.shape(), DataType::FP32, Backend::CUDA);
        Tensor row_max_bits({m}, DataType::FP32, Backend::CUDA);
        check(cudaMemset(row_max_bits.data(), 0, row_max_bits.size_bytes()));
        convrot_input_rowmax<<<int64_t(m) * (k / 256), 256>>>(
            static_cast<const float*>(input.data()), static_cast<float*>(rotated.data()),
            static_cast<unsigned int*>(row_max_bits.data()), k / 256);
        Tensor x_fp4({m, k_half}, DataType::UINT8, Backend::CUDA);
        Tensor x_scales({m, num_groups}, DataType::FP8_E4M3, Backend::CUDA);
        const float act_global_scale = 1.0f / 64.0f;
        dim3 grid((num_groups + 127) / 128, m);
        quantize_act_nvfp4_block16<<<grid, 128>>>(
            static_cast<const float*>(rotated.data()),
            static_cast<uint8_t*>(x_fp4.data()),
            static_cast<uint8_t*>(x_scales.data()),
            act_global_scale, m, k);
        check(cudaGetLastError());
        rotated = Tensor();
        row_max_bits = Tensor();

        Tensor out({m, n}, DataType::FP32, Backend::CUDA);
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t algo{};
        cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
        int32_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        const void* a_scale_ptr = block_scales_fp8.data();
        const void* b_scale_ptr = x_scales.data();
        constexpr size_t ws_bytes = size_t(4) << 20;
        if (!int8_lt_workspace.data()) int8_lt_workspace = Tensor({int64_t(ws_bytes)}, DataType::UINT8, Backend::CUDA);
        bool ok =
            cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_ptr, sizeof(b_scale_ptr)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&la, CUDA_R_4F_E2M1, k, n, k) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lb, CUDA_R_4F_E2M1, k, m, k) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, n, m, n) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) == CUBLAS_STATUS_SUCCESS;
        int found = 0;
        if (ok) ok = cublasLtMatmulAlgoGetHeuristic(convrot_lt.get(), op, la, lb, lc, lc, pref, 1, &algo, &found) == CUBLAS_STATUS_SUCCESS && found > 0;
        const float alpha = global_scale * act_global_scale, beta = 0.0f;
        if (ok) ok = cublasLtMatmul(convrot_lt.get(), op, &alpha, packed_weight.data(), la, x_fp4.data(), lb, &beta,
                                    out.data(), lc, out.data(), lc, &algo.algo, int8_lt_workspace.data(), ws_bytes, nullptr) == CUBLAS_STATUS_SUCCESS;
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op) cublasLtMatmulDescDestroy(op);
        if (ok) {
            if (bias.data()) {
                add_bias_row_kernel<<<(int64_t(m) * n + 255) / 256, 256>>>(
                    static_cast<float*>(out.data()), static_cast<const float*>(bias.data()), int64_t(m) * n, n);
            }
            finish();
            return out;
        }
    }
#endif

    // SM 8.0+ / Ada SM 8.9 vectorized NVFP4 -> per-row INT8 + 660 TOPS cuBLASLt INT8 TC path:
    static const bool disable_int8_tc = []() {
        const char* e = std::getenv("H3_DISABLE_INT8_NVFP4");
        return e && e[0] == '1';
    }();
    if (!disable_int8_tc && mode != "fp32" && mode != "tf32" && mode != "bf16" &&
        nvfp4_int8_tc_available() && m >= 16 && k <= 16384 && (k % 256 == 0) && (n % 16 == 0)) {
        auto out = h3_convrot_linear_nvfp4_int8_tc(input, packed_weight, block_scales_fp8, global_scale, bias);
        finish();
        return out;
    }

    // Ada SM 8.9+ (RTX 4090 / Hopper) FP8 E4M3 Tensor Core fallback path:
    // Vectorized NVFP4 -> FP8 E4M3 unpack (1 B/param, half DRAM traffic of BF16) +
    // zero-host-sync ConvRot-256 FP8 activation quantize + 660 TFLOPS cuBLASLt FP8 GEMM.
    if (mode != "fp32" && mode != "tf32" && mode != "bf16" && runtime_sm89_available() &&
        m >= 16 && (n % 16 == 0)) {
        const int m_pad = (m + 15) & ~15;
        Nvfp4Fp8LtPlan& plan = get_nvfp4_fp8_plan(m_pad, k, n);
        if (plan.supported) {
            const int64_t w_elems = int64_t(n) * k;
            const int64_t x_elems = int64_t(m) * k;
            const int64_t x_pad_elems = int64_t(m_pad) * k;
            if (nvfp4_fp8_ws.w_fp8_elems < w_elems) {
                nvfp4_fp8_ws.w_fp8 = Tensor({w_elems}, DataType::FP8_E4M3, Backend::CUDA);
                nvfp4_fp8_ws.w_fp8_elems = w_elems;
            }
            if (nvfp4_fp8_ws.x_rot_elems < x_elems) {
                nvfp4_fp8_ws.x_rot = Tensor({x_elems}, DataType::FP32, Backend::CUDA);
                nvfp4_fp8_ws.x_rot_elems = x_elems;
            }
            if (nvfp4_fp8_ws.x_fp8_elems < x_pad_elems) {
                nvfp4_fp8_ws.x_fp8 = Tensor({x_pad_elems}, DataType::FP8_E4M3, Backend::CUDA);
                nvfp4_fp8_ws.x_fp8_elems = x_pad_elems;
            }
            if (!nvfp4_fp8_ws.max_bits.data())
                nvfp4_fp8_ws.max_bits = Tensor({1}, DataType::FP32, Backend::CUDA);

            check(cudaMemsetAsync(nvfp4_fp8_ws.max_bits.data(), 0, sizeof(unsigned int), nullptr));
            convrot_input_tensor_amax_kernel<<<int64_t(m) * (k / 256), 256>>>(
                static_cast<const float*>(input.data()),
                static_cast<float*>(nvfp4_fp8_ws.x_rot.data()),
                static_cast<unsigned int*>(nvfp4_fp8_ws.max_bits.data()));
            const int64_t num_vec4 = x_elems / 4;
            const int64_t pad_vec4 = x_pad_elems / 4;
            quantize_rotated_fp8_vec4_kernel<<<(pad_vec4 + 255) / 256, 256>>>(
                static_cast<const float*>(nvfp4_fp8_ws.x_rot.data()),
                static_cast<const unsigned int*>(nvfp4_fp8_ws.max_bits.data()),
                global_scale,
                static_cast<float*>(nvfp4_fp8_ws.a_scale.data()),
                static_cast<float*>(nvfp4_fp8_ws.b_scale.data()),
                static_cast<uint8_t*>(nvfp4_fp8_ws.x_fp8.data()),
                num_vec4, pad_vec4);

            dim3 ugrid((num_groups + 255) / 256, n);
            nvfp4_unpack_fp8_vec16_kernel<<<ugrid, 256>>>(
                static_cast<const uint8_t*>(packed_weight.data()),
                static_cast<const uint8_t*>(block_scales_fp8.data()),
                static_cast<uint8_t*>(nvfp4_fp8_ws.w_fp8.data()),
                n, num_groups);
            check(cudaGetLastError());

            Tensor out({m, n}, DataType::FP32, Backend::CUDA);
            void* dst_ptr = out.data();
            if (m_pad > m) {
                const int64_t out_pad_elems = int64_t(m_pad) * n;
                if (nvfp4_fp8_ws.out_pad_elems < out_pad_elems) {
                    nvfp4_fp8_ws.out_pad = Tensor({out_pad_elems}, DataType::FP32, Backend::CUDA);
                    nvfp4_fp8_ws.out_pad_elems = out_pad_elems;
                }
                dst_ptr = nvfp4_fp8_ws.out_pad.data();
            }
            constexpr size_t ws_bytes = size_t(32) << 20;
            const float one = 1.0f, zero = 0.0f;
            if (cublasLtMatmul(convrot_lt.get(), plan.op, &one,
                               nvfp4_fp8_ws.w_fp8.data(), plan.la,
                               nvfp4_fp8_ws.x_fp8.data(), plan.lb,
                               &zero, dst_ptr, plan.lc, dst_ptr, plan.lc,
                               &plan.algo.algo, nvfp4_fp8_ws.lt_ws.data(), ws_bytes, nullptr) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("cuBLASLt NVFP4->FP8 Tensor Core GEMM failed");
            if (m_pad > m) {
                check(cudaMemcpyAsync(out.data(), dst_ptr, size_t(m) * n * sizeof(float),
                                      cudaMemcpyDeviceToDevice, nullptr));
            }
            if (bias.data()) {
                add_bias_row_kernel<<<(int64_t(m) * n + 255) / 256, 256>>>(
                    static_cast<float*>(out.data()), static_cast<const float*>(bias.data()), int64_t(m) * n, n);
            }
            finish();
            return out;
        }
    }

    // Universal BF16 Tensor Core fallback (Ampere sm_80/sm_86 or unaligned n):
    // unpack compact NVFP4 (0.5625 B/param) into reusable BF16 scratch + cublasGemmEx BF16 TC.
    if (mode != "fp32" && mode != "tf32" && m >= 16 && (n % 8 == 0)) {
        Tensor x_bf16(input.shape(), DataType::BF16, Backend::CUDA);
        convrot_input_bf16_kernel<<<int64_t(m) * (k / 256), 256>>>(
            static_cast<const float*>(input.data()), static_cast<__nv_bfloat16*>(x_bf16.data()));
        const int64_t w_elems = int64_t(n) * k;
        if (nvfp4_bf16_scratch_elems < w_elems) {
            nvfp4_bf16_scratch = Tensor({w_elems}, DataType::BF16, Backend::CUDA);
            nvfp4_bf16_scratch_elems = w_elems;
        }
        const int64_t num_bytes = int64_t(n) * k_half;
        nvfp4_unpack_bf16_kernel<<<(num_bytes + 255) / 256, 256>>>(
            static_cast<const uint8_t*>(packed_weight.data()),
            static_cast<const uint8_t*>(block_scales_fp8.data()),
            global_scale, static_cast<__nv_bfloat16*>(nvfp4_bf16_scratch.data()),
            num_bytes, k_half, num_groups);
        check(cudaGetLastError());

        Tensor out({m, n}, DataType::FP32, Backend::CUDA);
        auto& handle = persistent_handle;
    handle.get();
        const float one = 1.0f, zero = 0.0f;
        blas_check(cublasGemmEx(handle.value, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one,
                                nvfp4_bf16_scratch.data(), CUDA_R_16BF, k,
                                x_bf16.data(), CUDA_R_16BF, k, &zero,
                                out.data(), CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (bias.data()) {
            add_bias_row_kernel<<<(int64_t(m) * n + 255) / 256, 256>>>(
                static_cast<float*>(out.data()), static_cast<const float*>(bias.data()), int64_t(m) * n, n);
        }
        finish();
        return out;
    }

    // Exact FP32 reference path (for unit tests and tiny m < 16).
    Tensor rotated(input.shape(), DataType::FP32, Backend::CUDA);
    Tensor decoded({n, k}, DataType::FP32, Backend::CUDA);
    convrot_input<<<input.numel() / 256, 256>>>(
        static_cast<const float*>(input.data()), static_cast<float*>(rotated.data()), k / 256);
    const int64_t num_bytes = int64_t(n) * k_half;
    nvfp4_unpack_f32_kernel<<<(num_bytes + 255) / 256, 256>>>(
        static_cast<const uint8_t*>(packed_weight.data()),
        static_cast<const uint8_t*>(block_scales_fp8.data()),
        global_scale, static_cast<float*>(decoded.data()), num_bytes, k_half, num_groups);
    check(cudaGetLastError());
    Tensor out({m, n}, DataType::FP32, Backend::CUDA);
    auto& handle = persistent_handle;
    handle.get();
    blas_check(cublasSetMathMode(handle.value, CUBLAS_PEDANTIC_MATH));
    const float one = 1.0f, zero = 0.0f;
    blas_check(cublasSgemm(handle.value, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one,
                           static_cast<const float*>(decoded.data()), k,
                           static_cast<const float*>(rotated.data()), k, &zero,
                           static_cast<float*>(out.data()), n));
    if (bias.data()) {
        add_bias_row_kernel<<<(int64_t(m) * n + 255) / 256, 256>>>(
            static_cast<float*>(out.data()), static_cast<const float*>(bias.data()), int64_t(m) * n, n);
    }
    finish();
    return out;
}

// ============================================================================
// Causal KV-cache attention primitives (SenseNova-Realita 17-frame streaming)
// ============================================================================
namespace {
__global__ void prepare_qkv_kvcache_kernel(
    const float* qkv, const float* qnorm, const float* knorm,
    const float* inv, const float* q_positions,
    __nv_bfloat16* q_rot, __nv_fp8_e4m3* k_prerope, __nv_fp8_e4m3* v_out,
    int tokens) {
    __shared__ float q_values[128], q_sq[128], k_sq[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int64_t src = int64_t(row) * 21504 + head * 128 + d;
    const float qv = qkv[src], kv = qkv[src + 7168];
    q_values[d] = qv; q_sq[d] = qv * qv; k_sq[d] = kv * kv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (d < s) { q_sq[d] += q_sq[d + s]; k_sq[d] += k_sq[d + s]; }
        __syncthreads();
    }
    const float q_inv_rms = rsqrtf(q_sq[0] / 128.0f + 1e-5f);
    const float k_inv_rms = rsqrtf(k_sq[0] / 128.0f + 1e-5f);
    q_values[d] = qv * q_inv_rms * qnorm[d];
    const float kn = kv * k_inv_rms * knorm[d];
    __syncthreads();
    float qr = q_values[d];
    if (d < 96) {
        const int half_index = d < 48 ? d : d - 48;
        const float angle = q_positions[row * 3 + half_index / 16] * inv[half_index % 16];
        float s, c; sincosf(angle, &s, &c);
        const int other = d < 48 ? d + 48 : d - 48;
        const float sign = d < 48 ? -1.0f : 1.0f;
        qr = qr * c + sign * q_values[other] * s;
    }
    const int64_t dst = (int64_t(head) * tokens + row) * 128 + d;
    q_rot[dst] = __float2bfloat16_rn(qr);
    k_prerope[dst] = __nv_fp8_e4m3(fmaxf(-448.f, fminf(448.f, kn)));
    v_out[dst] = __nv_fp8_e4m3(fmaxf(-448.f, fminf(448.f, qkv[src + 14336])));
}

// Copies one pre-RoPE FP8 K segment [56, seg_len, 128] into K_all [56, total_len, 128] BF16
// at token offset `dst_off` while applying 3D MRoPE using key_positions[dst_off..],
// and simultaneously dequantizes the matching V segment into V_all BF16.
__global__ void concat_rope_kv_segment_fp8_kernel(
    const __nv_fp8_e4m3* k_src, const __nv_fp8_e4m3* v_src,
    const float* key_positions, const float* inv,
    __nv_bfloat16* k_dst, __nv_bfloat16* v_dst,
    int seg_len, int dst_off, int total_len) {
    __shared__ float k_vals[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int64_t sidx = (int64_t(head) * seg_len + row) * 128 + d;
    const int64_t didx = (int64_t(head) * total_len + (dst_off + row)) * 128 + d;
    const float kv = static_cast<float>(k_src[sidx]);
    k_vals[d] = kv;
    v_dst[didx] = __float2bfloat16_rn(static_cast<float>(v_src[sidx]));
    __syncthreads();
    float kr = kv;
    if (d < 96) {
        const int half_index = d < 48 ? d : d - 48;
        const int pos_row = dst_off + row;
        const float angle = key_positions[pos_row * 3 + half_index / 16] * inv[half_index % 16];
        float s, c; sincosf(angle, &s, &c);
        const int other = d < 48 ? d + 48 : d - 48;
        const float sign = d < 48 ? -1.0f : 1.0f;
        kr = kr * c + sign * k_vals[other] * s;
    }
    k_dst[didx] = __float2bfloat16_rn(kr);
}

// Vectorized 16-elem/thread fast copy for post-RoPE KV segments (zero sincosf, zero SMEM).
__global__ void concat_kv_segment_fp8_norope_kernel(
    const __nv_fp8_e4m3* __restrict__ k_src,
    const __nv_fp8_e4m3* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_dst,
    __nv_bfloat16* __restrict__ v_dst,
    int seg_len, int dst_off, int total_len) {
    // 128 elements per (head, row) = 16 elements per thread x 8 threads/row -> 32 rows/block (256 threads).
    const int head = blockIdx.y;
    const int lane8 = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    if (row >= seg_len) return;
    const int64_t s_vec = ((int64_t(head) * seg_len + row) * 8) + lane8;
    const int64_t d_vec = ((int64_t(head) * total_len + (dst_off + row)) * 8) + lane8;
    auto convert16 = [](uint4 in_u4, uint4& out_lo, uint4& out_hi) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&in_u4);
        __nv_bfloat16 tmp[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            __nv_fp8_e4m3 v;
            v.__x = p[i];
            tmp[i] = __float2bfloat16_rn(static_cast<float>(v));
        }
        out_lo = *reinterpret_cast<const uint4*>(&tmp[0]);
        out_hi = *reinterpret_cast<const uint4*>(&tmp[8]);
    };
    uint4 klo, khi, vlo, vhi;
    convert16(reinterpret_cast<const uint4*>(k_src)[s_vec], klo, khi);
    convert16(reinterpret_cast<const uint4*>(v_src)[s_vec], vlo, vhi);
    reinterpret_cast<uint4*>(k_dst)[d_vec * 2] = klo;
    reinterpret_cast<uint4*>(k_dst)[d_vec * 2 + 1] = khi;
    reinterpret_cast<uint4*>(v_dst)[d_vec * 2] = vlo;
    reinterpret_cast<uint4*>(v_dst)[d_vec * 2 + 1] = vhi;
}

thread_local Tensor kv_k_workspace, kv_v_workspace;
thread_local int64_t kv_workspace_tokens = 0;
}

void clear_h3_kv_workspace() {
    kv_k_workspace = Tensor();
    kv_v_workspace = Tensor();
    kv_workspace_tokens = 0;
    clear_sage_prefix_cache();
}

void h3_prepare_qkv_kvcache(const Tensor& qkv, const Tensor& qnorm, const Tensor& knorm,
                            const Tensor& inv_freq, const Tensor& query_positions,
                            Tensor& q_rot_out, Tensor& k_prerope_out, Tensor& v_out) {
    const int tokens = static_cast<int>(qkv.size(0));
    if (qkv.ndim() != 2 || qkv.size(1) != 21504 || qnorm.numel() != 128 || knorm.numel() != 128 ||
        inv_freq.numel() != 16 || query_positions.shape() != std::vector<int64_t>{tokens, 3})
        throw std::invalid_argument("Invalid h3_prepare_qkv_kvcache dimensions");
    q_rot_out = Tensor({56, tokens, 128}, DataType::BF16, Backend::CUDA);
    k_prerope_out = Tensor({56, tokens, 128}, DataType::FP8_E4M3, Backend::CUDA);
    v_out = Tensor({56, tokens, 128}, DataType::FP8_E4M3, Backend::CUDA);
    prepare_qkv_kvcache_kernel<<<dim3(tokens, 56), 128>>>(
        static_cast<const float*>(qkv.data()),
        static_cast<const float*>(qnorm.data()),
        static_cast<const float*>(knorm.data()),
        static_cast<const float*>(inv_freq.data()),
        static_cast<const float*>(query_positions.data()),
        static_cast<__nv_bfloat16*>(q_rot_out.data()),
        static_cast<__nv_fp8_e4m3*>(k_prerope_out.data()),
        static_cast<__nv_fp8_e4m3*>(v_out.data()),
        tokens);
    check(cudaGetLastError());
}

Tensor h3_attend_with_kvcache(const Tensor& q_rot,
                              const std::vector<const Tensor*>& k_segments,
                              const std::vector<const Tensor*>& v_segments,
                              const Tensor& key_positions,
                              const Tensor& inv_freq) {
    if (k_segments.empty() || k_segments.size() != v_segments.size() ||
        q_rot.ndim() != 3 || q_rot.size(0) != 56 || q_rot.size(2) != 128 || q_rot.dtype() != DataType::BF16)
        throw std::invalid_argument("Invalid h3_attend_with_kvcache inputs");
    int total_len = 0;
    for (size_t i = 0; i < k_segments.size(); ++i) {
        const auto* ks = k_segments[i];
        const auto* vs = v_segments[i];
        if (!ks || !vs || ks->ndim() != 3 || ks->shape() != vs->shape() ||
            ks->size(0) != 56 || ks->size(2) != 128 || ks->dtype() != DataType::FP8_E4M3)
            throw std::invalid_argument("Invalid FP8 KV segment shape/dtype");
        total_len += static_cast<int>(ks->size(1));
    }
    if (key_positions.shape() != std::vector<int64_t>{total_len, 3} || inv_freq.numel() != 16)
        throw std::invalid_argument("KV key_positions shape mismatch");
    if (kv_workspace_tokens != total_len) {
        kv_k_workspace = Tensor({56, total_len, 128}, DataType::BF16, Backend::CUDA);
        kv_v_workspace = Tensor({56, total_len, 128}, DataType::BF16, Backend::CUDA);
        kv_workspace_tokens = total_len;
    }
    int offset = 0;
    for (size_t i = 0; i < k_segments.size(); ++i) {
        const int seg_len = static_cast<int>(k_segments[i]->size(1));
        if (seg_len <= 0) continue;
        concat_rope_kv_segment_fp8_kernel<<<dim3(seg_len, 56), 128>>>(
            static_cast<const __nv_fp8_e4m3*>(k_segments[i]->data()),
            static_cast<const __nv_fp8_e4m3*>(v_segments[i]->data()),
            static_cast<const float*>(key_positions.data()),
            static_cast<const float*>(inv_freq.data()),
            static_cast<__nv_bfloat16*>(kv_k_workspace.data()),
            static_cast<__nv_bfloat16*>(kv_v_workspace.data()),
            seg_len, offset, total_len);
        offset += seg_len;
    }
    check(cudaGetLastError());
    return flash_attention_rect_bf16(q_rot, kv_k_workspace, kv_v_workspace);
}

namespace {
__global__ void copy_bf16_tail_prefix_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst,
    int src_len, int dst_len) {
    // 128 BF16 elements = 16 uint4 per row; 16 threads/row -> 16 rows/block (256 threads).
    const int head = blockIdx.y;
    const int lane16 = threadIdx.x & 15;
    const int r = blockIdx.x * 16 + (threadIdx.x >> 4);
    if (r >= src_len) return;
    dst[(int64_t(head) * dst_len + r) * 16 + lane16] =
        src[(int64_t(head) * src_len + r) * 16 + lane16];
}

__global__ void unpack_cur_kv_tail_norope_kernel(
    const __nv_fp8_e4m3* __restrict__ k_src,
    const __nv_fp8_e4m3* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_dst,
    __nv_bfloat16* __restrict__ v_dst,
    int cur_len, int k_off, int k_dst_len, int v_off, int v_dst_len) {
    const int head = blockIdx.y;
    const int lane8 = threadIdx.x & 7;
    const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
    if (row >= cur_len) return;
    const int64_t s_vec = ((int64_t(head) * cur_len + row) * 8) + lane8;
    const int64_t dk_vec = ((int64_t(head) * k_dst_len + (k_off + row)) * 8) + lane8;
    const int64_t dv_vec = ((int64_t(head) * v_dst_len + (v_off + row)) * 8) + lane8;
    auto convert16 = [](uint4 in_u4, uint4& out_lo, uint4& out_hi) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&in_u4);
        __nv_bfloat16 tmp[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            __nv_fp8_e4m3 v;
            v.__x = p[i];
            tmp[i] = __float2bfloat16_rn(static_cast<float>(v));
        }
        out_lo = *reinterpret_cast<const uint4*>(&tmp[0]);
        out_hi = *reinterpret_cast<const uint4*>(&tmp[8]);
    };
    uint4 klo, khi, vlo, vhi;
    convert16(reinterpret_cast<const uint4*>(k_src)[s_vec], klo, khi);
    convert16(reinterpret_cast<const uint4*>(v_src)[s_vec], vlo, vhi);
    reinterpret_cast<uint4*>(k_dst)[dk_vec * 2] = klo;
    reinterpret_cast<uint4*>(k_dst)[dk_vec * 2 + 1] = khi;
    reinterpret_cast<uint4*>(v_dst)[dv_vec * 2] = vlo;
    reinterpret_cast<uint4*>(v_dst)[dv_vec * 2 + 1] = vhi;
}

__global__ void unpack_cur_kv_tail_rope_kernel(
    const __nv_fp8_e4m3* __restrict__ k_src,
    const __nv_fp8_e4m3* __restrict__ v_src,
    const float* __restrict__ key_positions,
    const float* __restrict__ inv,
    __nv_bfloat16* __restrict__ k_dst,
    __nv_bfloat16* __restrict__ v_dst,
    int cur_len, int pos_base, int k_off, int k_dst_len, int v_off, int v_dst_len) {
    __shared__ float k_vals[128];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int64_t sidx = (int64_t(head) * cur_len + row) * 128 + d;
    const int64_t dkidx = (int64_t(head) * k_dst_len + (k_off + row)) * 128 + d;
    const int64_t dvidx = (int64_t(head) * v_dst_len + (v_off + row)) * 128 + d;
    const float kv = static_cast<float>(k_src[sidx]);
    k_vals[d] = kv;
    v_dst[dvidx] = __float2bfloat16_rn(static_cast<float>(v_src[sidx]));
    __syncthreads();
    float kr = kv;
    if (d < 96) {
        const int half_index = d < 48 ? d : d - 48;
        const int pos_row = pos_base + row;
        const float angle = key_positions[pos_row * 3 + half_index / 16] * inv[half_index % 16];
        float s, c; sincosf(angle, &s, &c);
        const int other = d < 48 ? d + 48 : d - 48;
        const float sign = d < 48 ? -1.0f : 1.0f;
        kr = kr * c + sign * k_vals[other] * s;
    }
    k_dst[dkidx] = __float2bfloat16_rn(kr);
}

uint64_t compute_prefix_cache_hash(const std::vector<const Tensor*>& k_segments,
                                   const std::vector<const Tensor*>& v_segments,
                                   const std::vector<uint8_t>* k_is_roped,
                                   int prefix_len, int total_len,
                                   uint64_t prefix_pos_hash) {
    uint64_t h = 14695981039346656037ULL ^ prefix_pos_hash;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    mix(static_cast<uint64_t>(prefix_len));
    mix(static_cast<uint64_t>(total_len));
    const size_t n_pref = k_segments.size() - 1;
    mix(static_cast<uint64_t>(n_pref));
    for (size_t i = 0; i < n_pref; ++i) {
        mix(reinterpret_cast<uintptr_t>(k_segments[i]->data()));
        mix(reinterpret_cast<uintptr_t>(v_segments[i]->data()));
        mix(static_cast<uint64_t>(k_segments[i]->size(1)));
        const uint8_t r = (k_is_roped && i < k_is_roped->size()) ? (*k_is_roped)[i] : 0;
        mix(static_cast<uint64_t>(r));
    }
    return h ? h : 1ULL;
}
}

Tensor h3_attend_with_kvcache_bf16(const Tensor& q_rot,
                                   const std::vector<const Tensor*>& k_segments,
                                   const std::vector<const Tensor*>& v_segments,
                                   const Tensor& key_positions,
                                   const Tensor& inv_freq,
                                   const std::vector<uint8_t>* k_is_roped,
                                   int block_index,
                                   uint64_t prefix_pos_hash) {
    if (k_segments.empty() || k_segments.size() != v_segments.size() ||
        q_rot.ndim() != 3 || q_rot.size(0) != 56 || q_rot.size(2) != 128 || q_rot.dtype() != DataType::BF16)
        throw std::invalid_argument("Invalid h3_attend_with_kvcache_bf16 inputs");
    int total_len = 0;
    for (size_t i = 0; i < k_segments.size(); ++i) {
        const auto* ks = k_segments[i];
        const auto* vs = v_segments[i];
        if (!ks || !vs || ks->ndim() != 3 || ks->shape() != vs->shape() ||
            ks->size(0) != 56 || ks->size(2) != 128 || ks->dtype() != DataType::FP8_E4M3)
            throw std::invalid_argument("Invalid FP8 KV segment shape/dtype");
        total_len += static_cast<int>(ks->size(1));
    }
    if (key_positions.shape() != std::vector<int64_t>{total_len, 3} || inv_freq.numel() != 16)
        throw std::invalid_argument("KV key_positions shape mismatch");
    if (kv_workspace_tokens < total_len) {
        kv_k_workspace = Tensor({56, total_len, 128}, DataType::BF16, Backend::CUDA);
        kv_v_workspace = Tensor({56, total_len, 128}, DataType::BF16, Backend::CUDA);
        kv_workspace_tokens = total_len;
    }

    static const bool disable_rect_sage = []() {
        const char* e = std::getenv("H3_DISABLE_RECT_SAGE");
        return e && e[0] == '1';
    }();
    const bool use_rect_sage = !disable_rect_sage && std::string(attention_backend()) == "sage-int8" &&
                               q_rot.size(1) >= 64 && total_len >= 64;

    const int cur_len = static_cast<int>(k_segments.back()->size(1));
    const int prefix_len = total_len - cur_len;
    const bool can_use_prefix_cache = use_rect_sage && block_index >= 0 &&
                                      k_segments.size() >= 2 && prefix_len >= 256;
    uint64_t cache_hash = 0;
    if (can_use_prefix_cache) {
        cache_hash = compute_prefix_cache_hash(k_segments, v_segments, k_is_roped,
                                               prefix_len, total_len, prefix_pos_hash);
        const Tensor* k_pref_tail = nullptr;
        const Tensor* v_pref_tail = nullptr;
        if (sage_prefix_cache_is_hit(block_index, cache_hash, prefix_len, total_len,
                                     k_pref_tail, v_pref_tail)) {
            const int rem_k = prefix_len & 127;
            const int rem_v = prefix_len & 15;
            const int tail_k_len = rem_k + cur_len;
            const int tail_v_len = rem_v + cur_len;
            Tensor k_tail = kv_k_workspace.reshape({kv_workspace_tokens * 56 * 128})
                                .slice_first_dim(0, int64_t(56) * tail_k_len * 128)
                                .reshape({56, tail_k_len, 128});
            Tensor v_tail = kv_v_workspace.reshape({kv_workspace_tokens * 56 * 128})
                                .slice_first_dim(0, int64_t(56) * tail_v_len * 128)
                                .reshape({56, tail_v_len, 128});
            if (rem_k > 0) {
                copy_bf16_tail_prefix_kernel<<<dim3((rem_k + 15) / 16, 56), 256>>>(
                    static_cast<const uint4*>(k_pref_tail->data()),
                    static_cast<uint4*>(k_tail.data()), rem_k, tail_k_len);
            }
            if (rem_v > 0) {
                copy_bf16_tail_prefix_kernel<<<dim3((rem_v + 15) / 16, 56), 256>>>(
                    static_cast<const uint4*>(v_pref_tail->data()),
                    static_cast<uint4*>(v_tail.data()), rem_v, tail_v_len);
            }
            const size_t last = k_segments.size() - 1;
            const bool cur_roped = k_is_roped && last < k_is_roped->size() && (*k_is_roped)[last] != 0;
            if (cur_roped) {
                unpack_cur_kv_tail_norope_kernel<<<dim3((cur_len + 31) / 32, 56), 256>>>(
                    static_cast<const __nv_fp8_e4m3*>(k_segments[last]->data()),
                    static_cast<const __nv_fp8_e4m3*>(v_segments[last]->data()),
                    static_cast<__nv_bfloat16*>(k_tail.data()),
                    static_cast<__nv_bfloat16*>(v_tail.data()),
                    cur_len, rem_k, tail_k_len, rem_v, tail_v_len);
            } else {
                unpack_cur_kv_tail_rope_kernel<<<dim3(cur_len, 56), 128>>>(
                    static_cast<const __nv_fp8_e4m3*>(k_segments[last]->data()),
                    static_cast<const __nv_fp8_e4m3*>(v_segments[last]->data()),
                    static_cast<const float*>(key_positions.data()),
                    static_cast<const float*>(inv_freq.data()),
                    static_cast<__nv_bfloat16*>(k_tail.data()),
                    static_cast<__nv_bfloat16*>(v_tail.data()),
                    cur_len, prefix_len, rem_k, tail_k_len, rem_v, tail_v_len);
            }
            check(cudaGetLastError());
            return sage_attention_rect_cached_hit_bf16(block_index, q_rot, k_tail, v_tail);
        }
    }

    // View exact [56, total_len, 128] contiguous region inside workspace.
    const int64_t active_elems = int64_t(56) * total_len * 128;
    Tensor k_view = kv_k_workspace.reshape({kv_workspace_tokens * 56 * 128})
                        .slice_first_dim(0, active_elems).reshape({56, total_len, 128});
    Tensor v_view = kv_v_workspace.reshape({kv_workspace_tokens * 56 * 128})
                        .slice_first_dim(0, active_elems).reshape({56, total_len, 128});
    int offset = 0;
    for (size_t i = 0; i < k_segments.size(); ++i) {
        const int seg_len = static_cast<int>(k_segments[i]->size(1));
        if (seg_len <= 0) continue;
        const bool already_roped = k_is_roped && i < k_is_roped->size() && (*k_is_roped)[i] != 0;
        if (already_roped) {
            concat_kv_segment_fp8_norope_kernel<<<dim3((seg_len + 31) / 32, 56), 256>>>(
                static_cast<const __nv_fp8_e4m3*>(k_segments[i]->data()),
                static_cast<const __nv_fp8_e4m3*>(v_segments[i]->data()),
                static_cast<__nv_bfloat16*>(k_view.data()),
                static_cast<__nv_bfloat16*>(v_view.data()),
                seg_len, offset, total_len);
        } else {
            concat_rope_kv_segment_fp8_kernel<<<dim3(seg_len, 56), 128>>>(
                static_cast<const __nv_fp8_e4m3*>(k_segments[i]->data()),
                static_cast<const __nv_fp8_e4m3*>(v_segments[i]->data()),
                static_cast<const float*>(key_positions.data()),
                static_cast<const float*>(inv_freq.data()),
                static_cast<__nv_bfloat16*>(k_view.data()),
                static_cast<__nv_bfloat16*>(v_view.data()),
                seg_len, offset, total_len);
        }
        offset += seg_len;
    }
    check(cudaGetLastError());
    if (can_use_prefix_cache) {
        return sage_attention_rect_cached_populate_bf16(block_index, cache_hash, prefix_len,
                                                        q_rot, k_view, v_view);
    }
    if (use_rect_sage) {
        return sage_attention_rect_bf16_output(q_rot, k_view, v_view);
    }
    return flash_attention_rect_bf16_output(q_rot, k_view, v_view, false);
}

// ============================================================================
// Native BF16 fused primitives for FastH3 8-layer Video VAE decoder
// ============================================================================
namespace {
__global__ void rms_norm_f32_to_bf16_kernel(
    const float* __restrict__ x, const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ out, int width, float eps) {
    __shared__ float sums[256];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* x_row = x + int64_t(row) * width;
    __nv_bfloat16* o_row = out + int64_t(row) * width;
    float total = 0.0f;
    if ((width & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const int w4 = width >> 2;
        for (int j = tid; j < w4; j += blockDim.x) {
            const float4 v = x4[j];
            total += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int j = tid; j < width; j += blockDim.x) {
            const float v = x_row[j];
            total += v * v;
        }
    }
    sums[tid] = total;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sums[tid] += sums[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(sums[0] / float(width) + eps);
    if ((width & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        uint2* o4 = reinterpret_cast<uint2*>(o_row);
        const int n4 = width >> 2;
        for (int j = tid; j < n4; j += blockDim.x) {
            const float4 v = x4[j];
            const float4 w = w4[j];
            __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x * inv * w.x, v.y * inv * w.y);
            __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z * inv * w.z, v.w * inv * w.w);
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&p0);
            packed.y = *reinterpret_cast<const uint32_t*>(&p1);
            o4[j] = packed;
        }
    } else {
        for (int j = tid; j < width; j += blockDim.x) {
            o_row[j] = __float2bfloat16_rn(x_row[j] * inv * weight[j]);
        }
    }
}

__global__ void vae_prepare_qkv_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ bias,
    const float* __restrict__ inv, const float* __restrict__ positions,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out, int tokens) {
    __shared__ float q_vals[64], k_vals[64], qs[64], ks[64];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    constexpr int head_dim = 64, inner = 2048, freqs = 8, half = 24;
    const int col = head * head_dim + d;
    const int64_t src = int64_t(row) * (3 * inner) + col;
    const float qv = __bfloat162float(qkv[src]) + (bias ? bias[col] : 0.0f);
    const float kv = __bfloat162float(qkv[src + inner]) + (bias ? bias[col + inner] : 0.0f);
    const float vv = __bfloat162float(qkv[src + 2 * inner]) + (bias ? bias[col + 2 * inner] : 0.0f);
    qs[d] = qv * qv;
    ks[d] = kv * kv;
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (d < stride) { qs[d] += qs[d + stride]; ks[d] += ks[d + stride]; }
        __syncthreads();
    }
    q_vals[d] = qv * rsqrtf(qs[0] / float(head_dim) + 1e-5f);
    k_vals[d] = kv * rsqrtf(ks[0] / float(head_dim) + 1e-5f);
    __syncthreads();
    float qr = q_vals[d], kr = k_vals[d];
    if (d < 2 * half) {
        const int half_index = d < half ? d : d - half;
        const float angle = positions[row * 3 + half_index / freqs] * inv[half_index % freqs];
        float s, c;
        sincosf(angle, &s, &c);
        const int other = d < half ? d + half : d - half;
        const float sign = d < half ? -1.0f : 1.0f;
        qr = qr * c + sign * q_vals[other] * s;
        kr = kr * c + sign * k_vals[other] * s;
    }
    const int64_t dst = (int64_t(head) * tokens + row) * head_dim + d;
    q_out[dst] = __float2bfloat16_rn(qr);
    k_out[dst] = __float2bfloat16_rn(kr);
    v_out[dst] = __float2bfloat16_rn(vv);
}

__global__ void swiglu_bias_bf16_vec2_kernel(
    const __nv_bfloat162* __restrict__ x, const float2* __restrict__ bias,
    __nv_bfloat162* __restrict__ out, int64_t count2, int inner2, bool value_first) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count2) return;
    const int64_t row = i / inner2;
    const int col2 = static_cast<int>(i - row * inner2);
    const int64_t base = row * (2 * inner2) + col2;
    const __nv_bfloat162 a_raw = x[base];
    const __nv_bfloat162 b_raw = x[base + inner2];
    float2 a = __bfloat1622float2(a_raw);
    float2 b = __bfloat1622float2(b_raw);
    if (bias) {
        const float2 ba = bias[col2];
        const float2 bb = bias[col2 + inner2];
        a.x += ba.x; a.y += ba.y;
        b.x += bb.x; b.y += bb.y;
    }
    const float2 gate = value_first ? b : a;
    const float2 val  = value_first ? a : b;
    const float y0 = (gate.x / (1.0f + __expf(-gate.x))) * val.x;
    const float y1 = (gate.y / (1.0f + __expf(-gate.y))) * val.y;
    out[i] = __floats2bfloat162_rn(y0, y1);
}

__global__ void scaled_residual_bias_bf16_vec4_kernel(
    float4* __restrict__ hidden, const uint2* __restrict__ branch,
    const float4* __restrict__ bias, const float4* __restrict__ scale,
    int64_t count4, int width4) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count4) return;
    const int col4 = static_cast<int>(i % width4);
    float4 h = hidden[i];
    const uint2 raw = branch[i];
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float4 s = scale[col4];
    if (bias) {
        const float4 bi = bias[col4];
        h.x += (b0.x + bi.x) * s.x;
        h.y += (b0.y + bi.y) * s.y;
        h.z += (b1.x + bi.z) * s.z;
        h.w += (b1.y + bi.w) * s.w;
    } else {
        h.x += b0.x * s.x;
        h.y += b0.y * s.y;
        h.z += b1.x * s.z;
        h.w += b1.y * s.w;
    }
    hidden[i] = h;
}
}

void h3_rms_norm_to_bf16(const Tensor& x_fp32, const Tensor& weight_fp32, Tensor& out_bf16, float eps) {
    const int rows = static_cast<int>(x_fp32.numel() / x_fp32.size(-1));
    const int width = static_cast<int>(x_fp32.size(-1));
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    rms_norm_f32_to_bf16_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const float*>(x_fp32.data()),
        static_cast<const float*>(weight_fp32.data()),
        static_cast<__nv_bfloat16*>(out_bf16.data()), width, eps);
    check(cudaGetLastError());
}

void h3_bf16_gemm_into(const Tensor& x_bf16, const Tensor& w_bf16, Tensor& out_bf16) {
    const int m = static_cast<int>(x_bf16.size(0));
    const int k = static_cast<int>(x_bf16.size(1));
    const int n = static_cast<int>(w_bf16.size(0));
    const float one = 1.0f, zero = 0.0f;
    persistent_handle.bind_stream(static_cast<cudaStream_t>(current_cuda_stream()));
    blas_check(cublasGemmEx(persistent_handle.get(), CUBLAS_OP_T, CUBLAS_OP_N,
                            n, m, k, &one,
                            w_bf16.data(), CUDA_R_16BF, k,
                            x_bf16.data(), CUDA_R_16BF, k,
                            &zero, out_bf16.data(), CUDA_R_16BF, n,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

namespace {
struct VaeFp8LtPlan {
    int m_pad = 0, k = 0, n = 0;
    bool supported = false;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t algo{};
    VaeFp8LtPlan() = default;
    ~VaeFp8LtPlan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (op) cublasLtMatmulDescDestroy(op);
    }
    VaeFp8LtPlan(const VaeFp8LtPlan&) = delete;
    VaeFp8LtPlan& operator=(const VaeFp8LtPlan&) = delete;
};
struct VaeFp8Workspace {
    Tensor x_fp8, out_pad, max_bits, a_scale, b_scale, lt_ws;
    int64_t x_fp8_elems = 0, out_pad_elems = 0;
};
thread_local VaeFp8Workspace vae_fp8_ws;
thread_local std::vector<std::unique_ptr<VaeFp8LtPlan>> vae_fp8_plans;

__global__ void bf16_amax_kernel(const uint2* __restrict__ src, unsigned int* __restrict__ max_bits, int64_t count4) {
    __shared__ unsigned int smax[256];
    float local = 0.0f;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count4; i += int64_t(blockDim.x) * gridDim.x) {
        const uint2 raw = src[i];
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        local = fmaxf(local, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
    }
    smax[threadIdx.x] = __float_as_uint(local);
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) smax[threadIdx.x] = max(smax[threadIdx.x], smax[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(max_bits, smax[0]);
}

__global__ void bf16_to_fp8_vec4_kernel(
    const uint2* __restrict__ src, const unsigned int* __restrict__ max_bits,
    float w_scale, float* __restrict__ a_scale_out, float* __restrict__ b_scale_out,
    uint32_t* __restrict__ dst, int64_t num_vec4, int64_t pad_vec4) {
    const float amax = __uint_as_float(max_bits[0]);
    const float x_scale = fmaxf(amax / 448.0f, 1e-8f);
    const float inv = 1.0f / x_scale;
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i == 0 && a_scale_out && b_scale_out) {
        a_scale_out[0] = w_scale;
        b_scale_out[0] = x_scale;
    }
    if (i >= pad_vec4) return;
    if (i >= num_vec4) {
        dst[i] = 0u;
        return;
    }
    const uint2 raw = src[i];
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const __nv_fp8_e4m3 q0(fmaxf(-448.0f, fminf(448.0f, a.x * inv)));
    const __nv_fp8_e4m3 q1(fmaxf(-448.0f, fminf(448.0f, a.y * inv)));
    const __nv_fp8_e4m3 q2(fmaxf(-448.0f, fminf(448.0f, b.x * inv)));
    const __nv_fp8_e4m3 q3(fmaxf(-448.0f, fminf(448.0f, b.y * inv)));
    dst[i] = uint32_t(q0.__x) | (uint32_t(q1.__x) << 8) | (uint32_t(q2.__x) << 16) | (uint32_t(q3.__x) << 24);
}

VaeFp8LtPlan& get_vae_fp8_plan(int m_pad, int k, int n) {
    for (const auto& c : vae_fp8_plans) {
        if (c->m_pad == m_pad && c->k == k && c->n == n) return *c;
    }
    auto plan = std::make_unique<VaeFp8LtPlan>();
    plan->m_pad = m_pad; plan->k = k; plan->n = n;
    constexpr size_t ws_bytes = size_t(32) << 20;
    if (!vae_fp8_ws.a_scale.data()) vae_fp8_ws.a_scale = Tensor({1}, DataType::FP32, Backend::CUDA);
    if (!vae_fp8_ws.b_scale.data()) vae_fp8_ws.b_scale = Tensor({1}, DataType::FP32, Backend::CUDA);
    if (!vae_fp8_ws.lt_ws.data()) vae_fp8_ws.lt_ws = Tensor({int64_t(ws_bytes)}, DataType::UINT8, Backend::CUDA);
    cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
    const int8_t fast_accum = 1;
    const void* a_scale_ptr = vae_fp8_ws.a_scale.data();
    const void* b_scale_ptr = vae_fp8_ws.b_scale.data();
    bool ok =
        cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_ptr, sizeof(b_scale_ptr)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->la, CUDA_R_8F_E4M3, k, n, k) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->lb, CUDA_R_8F_E4M3, k, m_pad, k) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&plan->lc, CUDA_R_16BF, n, m_pad, n) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceCreate(&plan->pref) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceSetAttribute(plan->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) == CUBLAS_STATUS_SUCCESS;
    int count = 0;
    if (ok) {
        ok = cublasLtMatmulAlgoGetHeuristic(convrot_lt.get(), plan->op, plan->la, plan->lb,
                                            plan->lc, plan->lc, plan->pref, 1, &plan->algo, &count) == CUBLAS_STATUS_SUCCESS && count > 0;
    }
    plan->supported = ok;
    vae_fp8_plans.emplace_back(std::move(plan));
    return *vae_fp8_plans.back();
}
}

bool h3_fp8_vae_gemm_available() {
    static const bool disable = []() {
        const char* e = std::getenv("H3_DISABLE_FAST_VAE_FP8");
        return e && e[0] == '1';
    }();
    return !disable && runtime_sm89_available();
}

void h3_quantize_bf16_to_fp8_weight(const Tensor& w_bf16, Tensor& w_fp8_out, float& scale_out) {
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    if (!vae_fp8_ws.max_bits.data()) vae_fp8_ws.max_bits = Tensor({1}, DataType::FP32, Backend::CUDA);
    check(cudaMemsetAsync(vae_fp8_ws.max_bits.data(), 0, sizeof(unsigned int), stream));
    const int64_t count4 = w_bf16.numel() / 4;
    const int blocks = static_cast<int>(std::min<int64_t>(512, (count4 + 255) / 256));
    bf16_amax_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const uint2*>(w_bf16.data()),
        static_cast<unsigned int*>(vae_fp8_ws.max_bits.data()), count4);
    unsigned int bits = 0;
    check(cudaMemcpyAsync(&bits, vae_fp8_ws.max_bits.data(), sizeof(bits), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    float amax = 0.0f;
    std::memcpy(&amax, &bits, sizeof(float));
    scale_out = std::max(amax / 448.0f, 1e-8f);
    w_fp8_out = Tensor(w_bf16.shape(), DataType::FP8_E4M3, Backend::CUDA);
    bf16_to_fp8_vec4_kernel<<<(count4 + 255) / 256, 256, 0, stream>>>(
        static_cast<const uint2*>(w_bf16.data()),
        static_cast<const unsigned int*>(vae_fp8_ws.max_bits.data()),
        1.0f, nullptr, nullptr,
        static_cast<uint32_t*>(w_fp8_out.data()), count4, count4);
    check(cudaGetLastError());
}

void h3_bf16_x_fp8_gemm_into(const Tensor& x_bf16, const Tensor& w_fp8, float w_scale, Tensor& out_bf16) {
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    const int m = static_cast<int>(x_bf16.size(0));
    const int k = static_cast<int>(x_bf16.size(1));
    const int n = static_cast<int>(w_fp8.size(0));
    const int m_pad = (m + 15) & ~15;
    VaeFp8LtPlan& plan = get_vae_fp8_plan(m_pad, k, n);
    if (!plan.supported) throw std::runtime_error("cuBLASLt VAE FP8 GEMM plan unavailable");
    const int64_t x_elems = int64_t(m) * k;
    const int64_t x_pad_elems = int64_t(m_pad) * k;
    if (vae_fp8_ws.x_fp8_elems < x_pad_elems) {
        vae_fp8_ws.x_fp8 = Tensor({x_pad_elems}, DataType::FP8_E4M3, Backend::CUDA);
        vae_fp8_ws.x_fp8_elems = x_pad_elems;
    }
    if (!vae_fp8_ws.max_bits.data()) vae_fp8_ws.max_bits = Tensor({1}, DataType::FP32, Backend::CUDA);
    check(cudaMemsetAsync(vae_fp8_ws.max_bits.data(), 0, sizeof(unsigned int), stream));
    const int64_t num_vec4 = x_elems / 4;
    const int64_t pad_vec4 = x_pad_elems / 4;
    const int blocks = static_cast<int>(std::min<int64_t>(512, (num_vec4 + 255) / 256));
    bf16_amax_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const uint2*>(x_bf16.data()),
        static_cast<unsigned int*>(vae_fp8_ws.max_bits.data()), num_vec4);
    bf16_to_fp8_vec4_kernel<<<(pad_vec4 + 255) / 256, 256, 0, stream>>>(
        static_cast<const uint2*>(x_bf16.data()),
        static_cast<const unsigned int*>(vae_fp8_ws.max_bits.data()),
        w_scale,
        static_cast<float*>(vae_fp8_ws.a_scale.data()),
        static_cast<float*>(vae_fp8_ws.b_scale.data()),
        static_cast<uint32_t*>(vae_fp8_ws.x_fp8.data()),
        num_vec4, pad_vec4);
    void* dst_ptr = out_bf16.data();
    const int64_t out_pad_elems = int64_t(m_pad) * n;
    if (out_bf16.numel() < out_pad_elems) {
        if (vae_fp8_ws.out_pad_elems < out_pad_elems) {
            vae_fp8_ws.out_pad = Tensor({out_pad_elems}, DataType::BF16, Backend::CUDA);
            vae_fp8_ws.out_pad_elems = out_pad_elems;
        }
        dst_ptr = vae_fp8_ws.out_pad.data();
    }
    constexpr size_t ws_bytes = size_t(32) << 20;
    const float one = 1.0f, zero = 0.0f;
    if (cublasLtMatmul(convrot_lt.get(), plan.op, &one,
                       w_fp8.data(), plan.la,
                       vae_fp8_ws.x_fp8.data(), plan.lb,
                       &zero, dst_ptr, plan.lc, dst_ptr, plan.lc,
                       &plan.algo.algo, vae_fp8_ws.lt_ws.data(), ws_bytes, stream) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLASLt VAE FP8 GEMM failed");
    if (dst_ptr != out_bf16.data()) {
        check(cudaMemcpyAsync(out_bf16.data(), dst_ptr, size_t(m) * n * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToDevice, stream));
    }
    check(cudaGetLastError());
}

void h3_vae_prepare_qkv_bf16(const Tensor& qkv_bf16, const Tensor& qkv_bias_fp32,
                             const Tensor& inv_freq, const Tensor& positions,
                             Tensor& q_bf16, Tensor& k_bf16, Tensor& v_bf16) {
    const int tokens = static_cast<int>(qkv_bf16.size(0));
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    vae_prepare_qkv_bf16_kernel<<<dim3(tokens, 32), 64, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv_bf16.data()),
        qkv_bias_fp32.data() ? static_cast<const float*>(qkv_bias_fp32.data()) : nullptr,
        static_cast<const float*>(inv_freq.data()),
        static_cast<const float*>(positions.data()),
        static_cast<__nv_bfloat16*>(q_bf16.data()),
        static_cast<__nv_bfloat16*>(k_bf16.data()),
        static_cast<__nv_bfloat16*>(v_bf16.data()), tokens);
    check(cudaGetLastError());
}

void h3_swiglu_bias_bf16(const Tensor& x_bf16, const Tensor& bias_fp32, Tensor& out_bf16, bool value_first) {
    const int inner = static_cast<int>(out_bf16.size(1));
    const int64_t count2 = out_bf16.numel() / 2;
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    swiglu_bias_bf16_vec2_kernel<<<(count2 + 255) / 256, 256, 0, stream>>>(
        static_cast<const __nv_bfloat162*>(x_bf16.data()),
        bias_fp32.data() ? static_cast<const float2*>(bias_fp32.data()) : nullptr,
        static_cast<__nv_bfloat162*>(out_bf16.data()), count2, inner / 2, value_first);
    check(cudaGetLastError());
}

void h3_scaled_residual_bias_bf16_inplace(Tensor& hidden_fp32, const Tensor& branch_bf16,
                                          const Tensor& bias_fp32, const Tensor& scale_fp32) {
    const int width = static_cast<int>(hidden_fp32.size(1));
    const int64_t count4 = hidden_fp32.numel() / 4;
    const auto stream = static_cast<cudaStream_t>(current_cuda_stream());
    scaled_residual_bias_bf16_vec4_kernel<<<(count4 + 255) / 256, 256, 0, stream>>>(
        static_cast<float4*>(hidden_fp32.data()),
        static_cast<const uint2*>(branch_bf16.data()),
        bias_fp32.data() ? static_cast<const float4*>(bias_fp32.data()) : nullptr,
        static_cast<const float4*>(scale_fp32.data()), count4, width / 4);
    check(cudaGetLastError());
}
}
