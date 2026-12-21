#ifndef H3_VIDEO_GEN_DIT_BLOCK_H
#define H3_VIDEO_GEN_DIT_BLOCK_H

#include "core/tensor.h"
#include <string>
#include "core/ops.h"
#include "attention.h"
#include <memory>

namespace h3 {

// MLP (Feed-Forward Network)
class MLP {
public:
    MLP(int64_t hidden_size, int64_t ffn_hidden_size);

    Tensor forward(const Tensor& x);

    void load_weights(
        const Tensor& fc1_weight,
        const Tensor& fc1_bias,
        const Tensor& fc2_weight,
        const Tensor& fc2_bias
    );

private:
    int64_t hidden_size_;
    int64_t ffn_hidden_size_;

    Tensor fc1_weight_;
    Tensor fc1_bias_;
    Tensor fc2_weight_;
    Tensor fc2_bias_;
};

// DiT Block (Diffusion Transformer Block)
class DiTBlock {
public:
    DiTBlock(
        int64_t hidden_size,
        int64_t num_heads,
        int64_t head_dim,
        int64_t ffn_hidden_size,
        float norm_eps = 1e-5f
    );

    // Forward pass with timestep conditioning
    Tensor forward(
        const Tensor& hidden_states,
        const Tensor& timestep_emb,
        const Tensor* attention_mask = nullptr
    );

    // Load all weights for this block
    void load_weights(
        const Tensor& norm1_weight,
        const Tensor& norm1_bias,
        const Tensor& qkv_weight,
        const Tensor& qkv_bias,
        const Tensor& attn_out_weight,
        const Tensor& attn_out_bias,
        const Tensor& norm2_weight,
        const Tensor& norm2_bias,
        const Tensor& mlp_fc1_weight,
        const Tensor& mlp_fc1_bias,
        const Tensor& mlp_fc2_weight,
        const Tensor& mlp_fc2_bias
    );

private:
    int64_t hidden_size_;
    float norm_eps_;

    // Components
    std::unique_ptr<MultiHeadAttention> attn_;
    std::unique_ptr<MLP> mlp_;

    // Normalization weights
    Tensor norm1_weight_;
    Tensor norm1_bias_;
    Tensor norm2_weight_;
    Tensor norm2_bias_;
};

// Complete DiT Model
class DiTModel {
public:
    DiTModel(
        int64_t hidden_size,
        int64_t num_layers,
        int64_t num_heads,
        int64_t head_dim,
        int64_t ffn_hidden_size,
        int64_t video_latent_channels,
        int64_t audio_latent_channels,
        int patch_t,
        int patch_h,
        int patch_w
    );

    // Forward pass
    Tensor forward(
        const Tensor& video_latents,
        const Tensor& audio_latents,
        const Tensor& text_embeddings,
        const Tensor& timesteps
    );

    // Load model weights
    bool load_from_file(const std::string& path);

private:
    int64_t hidden_size_;
    int64_t num_layers_;
    int patch_t_;
    int patch_h_;
    int patch_w_;

    std::vector<std::unique_ptr<DiTBlock>> blocks_;

    // Patch projection layers
    Tensor video_patch_proj_weight_;
    Tensor audio_patch_proj_weight_;

    // Final normalization
    Tensor final_norm_weight_;
    Tensor final_norm_bias_;
};

} // namespace h3

#endif // H3_VIDEO_GEN_DIT_BLOCK_H
