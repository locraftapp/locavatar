#include "attention.h"
#include "core/ops.h"
#include <cmath>

namespace h3 {

MultiHeadAttention::MultiHeadAttention(
    int64_t hidden_size,
    int64_t num_heads,
    int64_t head_dim,
    float dropout
) : hidden_size_(hidden_size),
    num_heads_(num_heads),
    head_dim_(head_dim),
    dropout_(dropout),
    scale_(1.0f / std::sqrt(static_cast<float>(head_dim))),
    qkv_weight_(std::vector<int64_t>{1}, DataType::FP32, Backend::CPU),
    qkv_bias_(std::vector<int64_t>{1}, DataType::FP32, Backend::CPU),
    out_weight_(std::vector<int64_t>{1}, DataType::FP32, Backend::CPU),
    out_bias_(std::vector<int64_t>{1}, DataType::FP32, Backend::CPU) {
}

Tensor MultiHeadAttention::forward(
    const Tensor& hidden_states,
    const Tensor* attention_mask
) {
    // Apply QKV projection
    // qkv = hidden_states @ qkv_weight + qkv_bias
    Tensor qkv = ops::linear(hidden_states, qkv_weight_, qkv_bias_);

    // Split into Q, K, V
    auto splits = ops::split(qkv, hidden_size_, -1);
    Tensor query = splits[0];
    Tensor key = splits[1];
    Tensor value = splits[2];

    return forward(query, key, value, attention_mask);
}

Tensor MultiHeadAttention::forward(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor* attention_mask
) {
    // Reshape for multi-head attention
    // [batch, seq_len, hidden] -> [batch, num_heads, seq_len, head_dim]
    int64_t batch = query.size(0);
    int64_t seq_len = query.size(1);

    // Apply scaled dot-product attention
    Tensor attn_output = ops::scaled_dot_product_attention(
        query, key, value, attention_mask, dropout_
    );

    // Reshape back
    // [batch, num_heads, seq_len, head_dim] -> [batch, seq_len, hidden]
    attn_output = ops::reshape(attn_output, {batch, seq_len, hidden_size_});

    // Output projection
    Tensor output = ops::linear(attn_output, out_weight_, out_bias_);

    return output;
}

void MultiHeadAttention::load_weights(
    const Tensor& qkv_weight,
    const Tensor& qkv_bias,
    const Tensor& out_weight,
    const Tensor& out_bias
) {
    qkv_weight_ = qkv_weight;
    qkv_bias_ = qkv_bias;
    out_weight_ = out_weight;
    out_bias_ = out_bias;
}

} // namespace h3
