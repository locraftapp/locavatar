#include <hip/hip_runtime.h>
#include <cmath>

namespace h3 {
namespace cuda {

// GELU activation kernel
__global__ void gelu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        float x3 = x * x * x;
        float inner = 0.797884561f * (x + 0.044715f * x3);
        output[idx] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

void gelu_cuda(const float* input, float* output, int size) {
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    gelu_kernel<<<num_blocks, block_size>>>(input, output, size);
}

// SiLU (Swish) activation kernel
__global__ void silu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        output[idx] = x / (1.0f + expf(-x));
    }
}

void silu_cuda(const float* input, float* output, int size) {
    int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    silu_kernel<<<num_blocks, block_size>>>(input, output, size);
}

// Simplified Flash Attention kernel (for demonstration)
__global__ void flash_attention_kernel(
    const float* Q, const float* K, const float* V,
    float* output,
    int batch, int num_heads, int seq_len, int head_dim,
    float scale
) {
    // Simplified implementation - real Flash Attention is much more complex
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (q_idx >= seq_len) return;

    int offset = ((batch_idx * num_heads + head_idx) * seq_len + q_idx) * head_dim;
    const float* q = Q + offset;

    // Compute attention scores
    float max_score = -INFINITY;
    for (int k_idx = 0; k_idx < seq_len; ++k_idx) {
        int k_offset = ((batch_idx * num_heads + head_idx) * seq_len + k_idx) * head_dim;
        const float* k = K + k_offset;

        float score = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            score += q[d] * k[d];
        }
        score *= scale;
        max_score = fmaxf(max_score, score);
    }

    // Softmax with numerical stability
    float sum_exp = 0.0f;
    for (int k_idx = 0; k_idx < seq_len; ++k_idx) {
        int k_offset = ((batch_idx * num_heads + head_idx) * seq_len + k_idx) * head_dim;
        const float* k = K + k_offset;

        float score = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            score += q[d] * k[d];
        }
        score *= scale;
        sum_exp += expf(score - max_score);
    }

    // Weighted sum of values
    float* out = output + offset;
    for (int d = 0; d < head_dim; ++d) {
        out[d] = 0.0f;
    }

    for (int k_idx = 0; k_idx < seq_len; ++k_idx) {
        int k_offset = ((batch_idx * num_heads + head_idx) * seq_len + k_idx) * head_dim;
        const float* k = K + k_offset;
        const float* v = V + k_offset;

        float score = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            score += q[d] * k[d];
        }
        score *= scale;
        float attn_weight = expf(score - max_score) / sum_exp;

        for (int d = 0; d < head_dim; ++d) {
            out[d] += attn_weight * v[d];
        }
    }
}

void flash_attention_cuda(
    const float* Q, const float* K, const float* V,
    float* output,
    int batch, int num_heads, int seq_len, int head_dim
) {
    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    dim3 block_size(256);
    dim3 grid_size(
        (seq_len + block_size.x - 1) / block_size.x,
        num_heads,
        batch
    );

    flash_attention_kernel<<<grid_size, block_size>>>(
        Q, K, V, output,
        batch, num_heads, seq_len, head_dim, scale
    );
}

} // namespace cuda
} // namespace h3
