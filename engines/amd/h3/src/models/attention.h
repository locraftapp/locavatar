#ifndef H3_VIDEO_GEN_ATTENTION_H
#define H3_VIDEO_GEN_ATTENTION_H

#include "core/tensor.h"
#include "core/ops.h"
#include <memory>

namespace h3 {

// Multi-Head Attention
class MultiHeadAttention {
public:
    MultiHeadAttention(
        int64_t hidden_size,
        int64_t num_heads,
        int64_t head_dim,
        float dropout = 0.0f
    );

    // Forward pass
    // Input: [batch, seq_len, hidden_size]
    // Output: [batch, seq_len, hidden_size]
    Tensor forward(
        const Tensor& hidden_states,
        const Tensor* attention_mask = nullptr
    );

    // Forward pass with separate Q, K, V
    Tensor forward(
        const Tensor& query,
        const Tensor& key,
        const Tensor& value,
        const Tensor* attention_mask = nullptr
    );

    // Load weights
    void load_weights(
        const Tensor& qkv_weight,
        const Tensor& qkv_bias,
        const Tensor& out_weight,
        const Tensor& out_bias
    );

private:
    int64_t hidden_size_;
    int64_t num_heads_;
    int64_t head_dim_;
    float dropout_;
    float scale_;

    // Weights
    Tensor qkv_weight_;  // [hidden_size, 3 * hidden_size]
    Tensor qkv_bias_;    // [3 * hidden_size]
    Tensor out_weight_;  // [hidden_size, hidden_size]
    Tensor out_bias_;    // [hidden_size]
};

// Flash Attention (optimized attention)
class FlashAttention {
public:
    FlashAttention(int64_t num_heads, int64_t head_dim);

    // Forward pass with Flash Attention optimization
    Tensor forward(
        const Tensor& query,
        const Tensor& key,
        const Tensor& value,
        const Tensor* attention_mask = nullptr
    );

private:
    int64_t num_heads_;
    int64_t head_dim_;
};

} // namespace h3

#endif // H3_VIDEO_GEN_ATTENTION_H
