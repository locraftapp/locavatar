#include "models/vidu_encoders.h"
#include "models/model_loader.h"
#include "models/vidu_avatar.h"
#include "core/hip_runtime_ctx.h"
#include "hip/hip_ops.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace vidu {
namespace {
using h3::Backend;
using h3::DataType;
using h3::Tensor;
using nlohmann::json;

json read_config(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open " + path.string());
    return json::parse(file);
}

class CondWeights {
public:
    CondWeights(const std::filesystem::path& root, bool text) {
        const auto index = read_config(root / "model.safetensors.index.json").at("weight_map");
        std::unordered_map<std::string, std::vector<std::string>> files;
        for (const auto& [key, file_value] : index.items()) {
            if (!text && !key.starts_with("wav2vec2.")) continue;
            const auto file = file_value.get<std::string>();
            if (std::filesystem::path(file).filename() != file || !file.ends_with(".safetensors"))
                throw std::invalid_argument("Invalid Vidu conditioning checkpoint name");
            files[file].push_back(key);
        }
        for (const auto& [file, names] : files) {
            h3::SafetensorsLoader loader;
            if (!loader.load(root / file)) throw std::runtime_error("Cannot load " + file);
            for (const auto& key : names) {
                Tensor t = loader.get_tensor_hip(key);
                const bool keep_native = (t.dtype() == DataType::UINT8) || key.ends_with(".weight_scale");
                if (!keep_native && t.dtype() != DataType::BF16) {
                    if (t.dtype() == DataType::FP32) t = h3::hip::cast_fp32_to_bf16(t);
                    else if (t.dtype() == DataType::FP16) t = h3::hip::cast_fp16_to_bf16(t);
                    else throw std::runtime_error("Unsupported conditioning weight dtype: " + key);
                }
                values_.emplace(key, std::move(t));
            }
        }
    }

    const Tensor& at(const std::string& key) const {
        auto it = values_.find(key);
        if (it == values_.end()) throw std::runtime_error("Missing conditioning weight: " + key);
        return it->second;
    }

    Tensor linear(const Tensor& input, const std::string& name, bool bias) const {
        const auto& w = at(name + ".weight");
        const Tensor b = bias ? at(name + ".bias") : Tensor{};
        if (w.dtype() == DataType::UINT8) {
            const auto& sc = at(name + ".weight_scale");
            const int64_t K = w.size(1) * 2;
            const int64_t N = w.size(0);
            if (K % 128 || sc.size(0) != N || sc.size(1) != K / 128 || sc.dtype() != DataType::FP16)
                throw std::runtime_error("Invalid T5Gemma INT4 projection: " + name);
            auto rows = input.reshape({input.numel() / K, K});
            auto out_shape = input.shape();
            out_shape.back() = N;
            return w4a16(rows, w, sc, b).reshape(out_shape);
        }
        return h3::hip::bf16_linear(input, w, b);
    }

private:
    std::unordered_map<std::string, Tensor> values_;
};

} // namespace

// ---------------- T5GemmaEncoder ----------------
struct T5GemmaEncoder::Impl {
    static constexpr int heads = 16, kv_heads = 8, head_size = 256, layers = 42;
    json config;
    CondWeights weights;
    std::vector<double> inv_freq;
    std::unordered_map<std::string, Tensor> norm_weights;
    float rms_eps = 1e-6f;
    float attn_scale = 1.f;

    explicit Impl(const std::filesystem::path& root)
        : config(read_config(root / "config.json").at("encoder")), weights(root, true) {
        const auto model = read_config(root / "encoder-int4.json");
        if (model.at("format") != "vidu-t5gemma-w4a16-v1" || model.at("group_size") != 128 ||
            config.at("hidden_size") != hidden_size || config.at("head_dim") != head_size ||
            config.at("num_attention_heads") != heads || config.at("num_key_value_heads") != kv_heads ||
            config.at("num_hidden_layers") != layers || config.at("sliding_window") != maximum_tokens ||
            config.at("attention_bias") != false || config.at("hidden_activation") != "gelu_pytorch_tanh")
            throw std::invalid_argument("Unsupported Avatar Mini T5Gemma configuration");

        const double rope_theta = config.at("rope_theta").get<double>();
        inv_freq.resize(head_size / 2);
        for (int i = 0; i < head_size / 2; ++i) {
            const double exp_val = double(i * 2) / double(head_size);
            inv_freq[i] = 1.0 / std::pow(rope_theta, exp_val);
        }
        rms_eps = static_cast<float>(config.at("rms_norm_eps").get<double>());
        attn_scale = static_cast<float>(1.0 / std::sqrt(config.at("query_pre_attn_scalar").get<double>()));

        auto cache_norm = [&](const std::string& name) {
            auto host = weights.at(name + ".weight").to_cpu();
            const int64_t n = host.numel();
            auto* bits = static_cast<uint16_t*>(host.data());
            for (int64_t i = 0; i < n; ++i) {
                bits[i] = h3::float_to_bf16(1.f + h3::bf16_to_float(bits[i]));
            }
            norm_weights.emplace(name, host.to_hip());
        };
        for (int layer = 0; layer < layers; ++layer) {
            const auto name = "layers." + std::to_string(layer) + ".";
            cache_norm(name + "pre_self_attn_layernorm");
            cache_norm(name + "post_self_attn_layernorm");
            cache_norm(name + "pre_feedforward_layernorm");
            cache_norm(name + "post_feedforward_layernorm");
        }
        cache_norm("norm");
    }

    Tensor norm(const Tensor& x, const std::string& name) const {
        return h3::hip::rms_norm_bf16(x, norm_weights.at(name), rms_eps);
    }

    Tensor project(const Tensor& x, const std::string& name, int nr_heads) const {
        auto proj = weights.linear(x, name, false); // [B, T, nr_heads * head_size]
        return h3::hip::transpose_0123_to_0213_bf16(proj.reshape({x.size(0), x.size(1), nr_heads, head_size}));
    }

    Tensor encode(const Tensor& ids, const Tensor& mask) const {
        const int64_t batch = ids.size(0), tokens = ids.size(1);
        auto hidden = h3::hip::embedding_scale_bf16(weights.at("embed_tokens.weight"), ids,
                                                    std::sqrt(float(hidden_size)));
        // Build cos & sin [tokens, head_size] BF16 on CPU -> HIP
        Tensor cos_cpu({tokens, head_size}, DataType::BF16, Backend::CPU);
        Tensor sin_cpu({tokens, head_size}, DataType::BF16, Backend::CPU);
        auto* c_ptr = static_cast<uint16_t*>(cos_cpu.data());
        auto* s_ptr = static_cast<uint16_t*>(sin_cpu.data());
        const int half = head_size / 2;
        for (int64_t t = 0; t < tokens; ++t) {
            for (int i = 0; i < half; ++i) {
                const float angle = static_cast<float>(double(t) * inv_freq[i]);
                const uint16_t cb = h3::float_to_bf16(std::cos(angle));
                const uint16_t sb = h3::float_to_bf16(std::sin(angle));
                c_ptr[t * head_size + i] = cb;
                c_ptr[t * head_size + half + i] = cb;
                s_ptr[t * head_size + i] = sb;
                s_ptr[t * head_size + half + i] = sb;
            }
        }
        const auto cos_gpu = cos_cpu.to_hip();
        const auto sin_gpu = sin_cpu.to_hip();

        for (int layer = 0; layer < layers; ++layer) {
            const auto name = "layers." + std::to_string(layer) + ".";
            const auto attn = name + "self_attn.";
            auto normed = norm(hidden, name + "pre_self_attn_layernorm");
            auto query = h3::hip::t5_rotary_bf16(project(normed, attn + "q_proj", heads), cos_gpu, sin_gpu);
            auto key = h3::hip::t5_rotary_bf16(project(normed, attn + "k_proj", kv_heads), cos_gpu, sin_gpu);
            auto value = project(normed, attn + "v_proj", kv_heads);
            auto attended = h3::hip::sdpa_bf16(query, key, value, attn_scale, mask);
            attended = h3::hip::transpose_0123_to_0213_bf16(attended).reshape({batch, tokens, heads * head_size});
            attended = weights.linear(attended, attn + "o_proj", false);
            hidden = h3::hip::add_bf16(hidden, norm(attended, name + "post_self_attn_layernorm"));

            normed = norm(hidden, name + "pre_feedforward_layernorm");
            auto gate = weights.linear(normed, name + "mlp.gate_proj", false);
            auto up = weights.linear(normed, name + "mlp.up_proj", false);
            auto down = weights.linear(h3::hip::gelu_tanh_mul_bf16(gate, up), name + "mlp.down_proj", false);
            hidden = h3::hip::add_bf16(hidden, norm(down, name + "post_feedforward_layernorm"));
        }
        return norm(hidden, "norm");
    }
};

T5GemmaEncoder::T5GemmaEncoder(const std::filesystem::path& root) : impl_(std::make_unique<Impl>(root)) {}
T5GemmaEncoder::~T5GemmaEncoder() = default;

Tensor T5GemmaEncoder::encode(const Tensor& ids, const Tensor& mask) const {
    return impl_->encode(ids, mask);
}

// ---------------- Wav2Vec2Encoder ----------------
struct Wav2Vec2Encoder::Impl {
    static constexpr int layers = 12, heads = 12;
    static constexpr std::array<int64_t, 7> strides{5, 2, 2, 2, 2, 2, 2};
    static constexpr std::array<int64_t, 7> kernels{10, 3, 3, 3, 3, 2, 2};
    const std::string position = "wav2vec2.encoder.pos_conv_embed.conv";
    CondWeights weights;
    Tensor pos_weight;

    explicit Impl(const std::filesystem::path& root) : weights(root, false) {
        const auto config = read_config(root / "config.json");
        if (config.at("hidden_size") != depth || config.at("num_hidden_layers") != layers ||
            config.at("num_attention_heads") != heads ||
            config.at("conv_stride").get<decltype(strides)>() != strides ||
            config.at("conv_kernel").get<decltype(kernels)>() != kernels ||
            config.at("do_stable_layer_norm") != false ||
            config.at("num_conv_pos_embeddings") != 128 ||
            config.at("num_conv_pos_embedding_groups") != 16 ||
            config.at("feat_extract_norm") != "group" ||
            config.at("feat_extract_activation") != "gelu" ||
            config.at("hidden_act") != "gelu")
            throw std::invalid_argument("Unsupported Avatar Mini Wav2Vec2 configuration");
        pos_weight = h3::hip::weight_norm_dim2_bf16(weights.at(position + ".weight_v"),
                                                    weights.at(position + ".weight_g"));
    }

    Tensor norm(const Tensor& x, const std::string& name) const {
        return h3::hip::layer_norm_bf16(x, weights.at(name + ".weight"), weights.at(name + ".bias"), 1e-5f);
    }

    Tensor encode(Tensor hidden, int64_t tokens) const {
        for (size_t layer = 0; layer < strides.size(); ++layer) {
            const auto name = "wav2vec2.feature_extractor.conv_layers." + std::to_string(layer);
            hidden = h3::hip::conv1d_bf16(hidden, weights.at(name + ".conv.weight"), {},
                                          static_cast<int>(strides[layer]), 0, 1, 1);
            if (layer == 0) {
                hidden = h3::hip::group_norm_ncl_bf16(hidden, weights.at(name + ".layer_norm.weight"),
                                                      weights.at(name + ".layer_norm.bias"), 1e-5f);
            }
            hidden = h3::hip::gelu_erf_bf16(hidden);
        }
        hidden = norm(h3::hip::transpose_ncl_to_nlc_bf16(hidden), "wav2vec2.feature_projection.layer_norm");
        hidden = weights.linear(hidden, "wav2vec2.feature_projection.projection", true);
        const int64_t batch = hidden.size(0), length = hidden.size(1);
        auto offsets = h3::hip::conv1d_bf16(h3::hip::transpose_nlc_to_ncl_bf16(hidden), pos_weight,
                                            weights.at(position + ".bias"), 1, 64, 1, 16);
        offsets = h3::hip::slice_dim2_bf16(offsets, 0, length);
        offsets = h3::hip::transpose_ncl_to_nlc_bf16(h3::hip::gelu_erf_bf16(offsets));
        hidden = norm(h3::hip::add_bf16(hidden, offsets), "wav2vec2.encoder.layer_norm");

        for (int layer = 0; layer < layers; ++layer) {
            const auto name = "wav2vec2.encoder.layers." + std::to_string(layer);
            auto proj = [&](const char* p) {
                auto lin = weights.linear(hidden, name + ".attention." + p, true);
                return h3::hip::transpose_0123_to_0213_bf16(lin.reshape({batch, length, heads, depth / heads}));
            };
            auto attended = h3::hip::sdpa_bf16(proj("q_proj"), proj("k_proj"), proj("v_proj"));
            attended = h3::hip::transpose_0123_to_0213_bf16(attended).reshape({batch, length, depth});
            hidden = norm(h3::hip::add_bf16(hidden, weights.linear(attended, name + ".attention.out_proj", true)),
                          name + ".layer_norm");
            auto feed = h3::hip::gelu_erf_bf16(weights.linear(hidden, name + ".feed_forward.intermediate_dense", true));
            hidden = norm(h3::hip::add_bf16(hidden, weights.linear(feed, name + ".feed_forward.output_dense", true)),
                          name + ".final_layer_norm");
        }
        if (length < tokens)
            throw std::invalid_argument("Wav2Vec2 waveform is too short for the requested token grid");
        return h3::hip::slice_dim1_bf16(hidden, 0, tokens);
    }
};

Wav2Vec2Encoder::Wav2Vec2Encoder(const std::filesystem::path& root) : impl_(std::make_unique<Impl>(root)) {}
Wav2Vec2Encoder::~Wav2Vec2Encoder() = default;

Tensor Wav2Vec2Encoder::encode(const Tensor& audio, int64_t tokens) const {
    return impl_->encode(audio, tokens);
}

} // namespace vidu
