#include "models/model_loader.h"
#include "models/vidu_avatar.h"
#include "models/vidu_conditioning_internal.h"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unordered_map>

namespace vidu {
void unpack_int4(const void* packed, const void* scale, void* output, int64_t count, cudaStream_t stream);
void unpack_int4_fp16(const void* packed, const void* scale, void* output, int64_t count, cudaStream_t stream);
}

namespace {
using at::Tensor;
using vidu::conditioning::invoke;
using nlohmann::json;

bool use_sm75_fp16_text() {
    static const bool disabled = std::getenv("LOCAVATAR_SM75_BF16_TEXT") != nullptr;
    if (disabled) return false;
    int dev = 0, major = 8;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    return major < 8;
}

at::TensorOptions gpu(at::ScalarType dtype) {
    return at::TensorOptions().device(at::kCUDA).dtype(dtype);
}

json read_config(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open " + path.string());
    return json::parse(file);
}

class Weights {
public:
    Weights(const std::filesystem::path& root, bool text, bool cache_bf16 = false) {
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
            if (!loader.load((root / file).string())) throw std::runtime_error("Cannot load " + file);
            for (const auto& key : names) {
                const auto raw = loader.get_tensor(key);
                at::ScalarType dtype;
                switch (raw.dtype()) {
                    case h3::DataType::BF16: dtype = at::kBFloat16; break;
                    case h3::DataType::FP16: dtype = at::kHalf; break;
                    case h3::DataType::FP32: dtype = at::kFloat; break;
                    case h3::DataType::UINT8: dtype = at::kByte; break;
                    default: throw std::runtime_error("Unsupported Vidu conditioning weight dtype");
                }
                const auto destination = dtype == at::kByte || key.ends_with(".weight_scale") ? dtype : at::kBFloat16;
                values_.emplace(key, at::from_blob(const_cast<void*>(raw.data()), raw.shape(), at::TensorOptions().dtype(dtype))
                                         .to(gpu(destination)));
            }
        }
        if (cache_bf16) {
            const bool use_mxfp8 = vidu::mxfp8_supported();
            for (auto& [key, tensor] : values_) {
                if (tensor.scalar_type() != at::kByte) continue;
                if (!key.ends_with(".weight")) throw std::runtime_error("Invalid Vidu packed weight " + key);
                const auto& sc = at(key + "_scale");
                const int rows = static_cast<int>(tensor.size(0));
                const int cols = static_cast<int>(tensor.size(1) * 2);
                if (use_mxfp8 && (cols % 128 == 0) && (rows % 16 == 0)) {
                    const int scale_rows = ((rows + 15) / 16 * 16 + 127) / 128 * 128;
                    const int groups = cols / 32;
                    auto fp8 = at::empty({rows, cols}, gpu(at::kByte));
                    auto mxs = at::empty({int64_t(scale_rows) * groups}, gpu(at::kByte));
                    vidu::pack_int4_to_mxfp8_raw(
                        tensor.data_ptr(), sc.data_ptr(), fp8.data_ptr(), mxs.data_ptr(),
                        rows, cols, 128, c10::cuda::getCurrentCUDAStream().stream());
                    mxfp8_weights_.emplace(key.substr(0, key.size() - 7), std::make_pair(std::move(fp8), std::move(mxs)));
                    tensor = Tensor{};
                } else {
                    tensor = unpack(tensor, sc, key);
                }
            }
            for (auto it = values_.begin(); it != values_.end(); ) {
                if (it->first.ends_with(".weight_scale") || !it->second.defined()) it = values_.erase(it);
                else ++it;
            }
        }
    }

    const Tensor& at(const std::string& key) const {
        const auto entry = values_.find(key);
        if (entry == values_.end()) throw std::runtime_error("Missing Vidu conditioning weight " + key);
        return entry->second;
    }

    Tensor linear(const Tensor& input, const std::string& name, bool bias) const {
        if (!bias) {
            if (const auto it = mxfp8_weights_.find(name); it != mxfp8_weights_.end()) {
                auto x = input.contiguous();
                const int64_t width = x.size(-1);
                const int64_t rows = x.numel() / width;
                const int64_t cols = it->second.first.size(0);
                auto shape = x.sizes().vec();
                shape.back() = cols;
                auto out = at::empty(shape, gpu(at::kBFloat16));
                vidu::mxfp8_linear_raw(
                    x.data_ptr(), static_cast<int>(rows), static_cast<int>(width),
                    it->second.first.data_ptr(), it->second.second.data_ptr(), static_cast<int>(cols),
                    out.data_ptr(), c10::cuda::getCurrentCUDAStream().stream());
                return out;
            }
        }
        auto weight = at(name + ".weight");
        if (weight.scalar_type() == at::kByte) {
            if (use_sm75_fp16_text()) {
                static const bool disable_w4a8 = std::getenv("LOCAVATAR_SM75_NO_W4A8") != nullptr;
                if (!disable_w4a8 && !bias && input.scalar_type() == at::kBFloat16 &&
                    (weight.size(1) * 2) % 128 == 0 && weight.size(0) >= 128) {
                    auto x = input.contiguous();
                    const int64_t width = x.size(-1);
                    const int64_t rows = x.numel() / width;
                    const int64_t cols = weight.size(0);
                    auto shape = x.sizes().vec();
                    shape.back() = cols;
                    auto out = at::empty(shape, gpu(at::kBFloat16));
                    vidu::w4a8_linear_raw(
                        x.data_ptr(), static_cast<int>(rows), static_cast<int>(width),
                        weight.data_ptr(), at(name + ".weight_scale").data_ptr(), nullptr,
                        static_cast<int>(cols), out.data_ptr(), c10::cuda::getCurrentCUDAStream().stream());
                    return out;
                }
                auto w16 = unpack_fp16(weight, at(name + ".weight_scale"), name);
                auto x16 = input.to(at::kHalf);
                auto out16 = at::linear(x16, w16, bias ? at(name + ".bias").to(at::kHalf) : Tensor{});
                return out16.to(at::kBFloat16);
            }
            weight = unpack(weight, at(name + ".weight_scale"), name);
        }
        return at::linear(input, weight, bias ? at(name + ".bias") : Tensor{});
    }

private:
    static Tensor unpack(const Tensor& weight, const Tensor& scales, const std::string& name) {
        const auto rows = weight.size(0), columns = weight.size(1) * 2;
        if (columns % 128 || scales.size(0) != rows || scales.size(1) != columns / 128 || scales.scalar_type() != at::kHalf)
            throw std::runtime_error("Invalid Vidu T5Gemma INT4 projection " + name);
        auto unpacked = at::empty({rows, columns}, gpu(at::kBFloat16));
        vidu::unpack_int4(weight.data_ptr(), scales.data_ptr(), unpacked.data_ptr(), weight.numel(),
                         c10::cuda::getCurrentCUDAStream().stream());
        return unpacked;
    }

    static Tensor unpack_fp16(const Tensor& weight, const Tensor& scales, const std::string& name) {
        const auto rows = weight.size(0), columns = weight.size(1) * 2;
        if (columns % 128 || scales.size(0) != rows || scales.size(1) != columns / 128 || scales.scalar_type() != at::kHalf)
            throw std::runtime_error("Invalid Vidu T5Gemma INT4 projection " + name);
        auto unpacked = at::empty({rows, columns}, gpu(at::kHalf));
        vidu::unpack_int4_fp16(weight.data_ptr(), scales.data_ptr(), unpacked.data_ptr(), weight.numel(),
                               c10::cuda::getCurrentCUDAStream().stream());
        return unpacked;
    }

    std::unordered_map<std::string, Tensor> values_;
    std::unordered_map<std::string, std::pair<Tensor, Tensor>> mxfp8_weights_;
};

class T5Gemma {
public:
    explicit T5Gemma(const std::filesystem::path& root, bool cache_bf16 = false)
        : config_(read_config(root / "config.json").at("encoder")), weights_(root, true, cache_bf16) {
        const auto model = read_config(root / "encoder-int4.json");
        if (model.at("format") != "vidu-t5gemma-w4a16-v1" || model.at("group_size") != 128 ||
            config_.at("hidden_size") != hidden_size || config_.at("head_dim") != head_size ||
            config_.at("num_attention_heads") != heads || config_.at("num_key_value_heads") != kv_heads ||
            config_.at("num_hidden_layers") != layers || config_.at("sliding_window") != maximum_tokens ||
            config_.at("attention_bias") != false || config_.at("hidden_activation") != "gelu_pytorch_tanh")
            throw std::invalid_argument("Unsupported Avatar Mini T5Gemma configuration");
        const auto exponent = at::arange(0, head_size, 2, at::TensorOptions().dtype(at::kInt)).to(at::kFloat) / head_size;
        frequency_ = (1.0 / at::pow(config_.at("rope_theta").get<double>(), exponent)).to(gpu(at::kFloat));
        rms_eps_ = config_.at("rms_norm_eps").get<double>();
        auto cache_norm = [&](const std::string& name) {
            norm_weights_.emplace(name, (1.0 + weights_.at(name + ".weight").to(at::kFloat)).to(at::kBFloat16));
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

    Tensor encode(const Tensor& ids, const Tensor& mask) const {
        const auto batch = ids.size(0), tokens = ids.size(1);
        const auto scale = at::scalar_tensor(std::sqrt(double(hidden_size)), at::TensorOptions().dtype(at::kBFloat16));
        auto hidden = at::embedding(weights_.at("embed_tokens.weight"), ids, 0) * scale;
        const auto position = at::arange(tokens, gpu(at::kFloat));
        auto phase = at::matmul(frequency_.view({1, -1, 1}), position.view({1, 1, -1})).transpose(1, 2);
        phase = at::cat({phase, phase}, -1);
        const auto cosine = phase.cos().to(at::kBFloat16).unsqueeze(1);
        const auto sine = phase.sin().to(at::kBFloat16).unsqueeze(1);
        const auto attention_mask = mask.to(at::kBool).view({batch, 1, 1, tokens})
                                        .expand({batch, 1, tokens, tokens}).contiguous();
        const double attention_scale = 1.0 / std::sqrt(config_.at("query_pre_attn_scalar").get<double>());
        for (int layer = 0; layer < layers; ++layer) {
            const auto name = "layers." + std::to_string(layer) + ".";
            const auto attn = name + "self_attn.";
            auto normed = norm(hidden, name + "pre_self_attn_layernorm");
            auto query = rotary(project(normed, attn + "q_proj", heads), cosine, sine);
            auto key = rotary(project(normed, attn + "k_proj", kv_heads), cosine, sine);
            auto value = project(normed, attn + "v_proj", kv_heads);
            key = key.unsqueeze(2).expand({batch, kv_heads, heads / kv_heads, tokens, head_size})
                      .reshape({batch, heads, tokens, head_size});
            value = value.unsqueeze(2).expand({batch, kv_heads, heads / kv_heads, tokens, head_size})
                        .reshape({batch, heads, tokens, head_size});
            auto attended = use_sm75_fp16_text()
                ? at::scaled_dot_product_attention(query.to(at::kHalf), key.to(at::kHalf), value.to(at::kHalf),
                                                   attention_mask, 0., false, attention_scale).to(at::kBFloat16)
                : at::scaled_dot_product_attention(query, key, value, attention_mask, 0., false, attention_scale);
            attended = weights_.linear(attended.transpose(1, 2).contiguous().view({batch, tokens, heads * head_size}),
                                       attn + "o_proj", false);
            hidden = hidden + norm(attended, name + "post_self_attn_layernorm");
            normed = norm(hidden, name + "pre_feedforward_layernorm");
            auto gate = at::gelu(weights_.linear(normed, name + "mlp.gate_proj", false), "tanh");
            auto up = weights_.linear(normed, name + "mlp.up_proj", false);
            auto down = weights_.linear(gate * up, name + "mlp.down_proj", false);
            hidden = hidden + norm(down, name + "post_feedforward_layernorm");
        }
        return norm(hidden, "norm");
    }

    static constexpr int hidden_size = 3584;
    static constexpr int maximum_tokens = 4096;

private:
    Tensor norm(const Tensor& input, const std::string& name) const {
        return at::rms_norm(input, {hidden_size}, norm_weights_.at(name), rms_eps_);
    }

    Tensor project(const Tensor& input, const std::string& name, int nr_heads) const {
        return weights_.linear(input, name, false).view({input.size(0), input.size(1), nr_heads, head_size}).transpose(1, 2);
    }

    static Tensor rotary(const Tensor& input, const Tensor& cosine, const Tensor& sine) {
        auto halves = input.chunk(2, -1);
        return input * cosine + at::cat({-halves[1], halves[0]}, -1) * sine;
    }

    static constexpr int heads = 16, kv_heads = 8, head_size = 256, layers = 42;
    json config_;
    Weights weights_;
    Tensor frequency_;
    std::unordered_map<std::string, Tensor> norm_weights_;
    double rms_eps_ = 1e-6;
};

class Wav2Vec2 {
public:
    explicit Wav2Vec2(const std::filesystem::path& root) : weights_(root, false) {
        const auto config = read_config(root / "config.json");
        if (config.at("hidden_size") != depth || config.at("num_hidden_layers") != layers ||
            config.at("num_attention_heads") != heads || config.at("conv_stride").get<decltype(strides)>() != strides ||
            config.at("conv_kernel").get<decltype(kernels)>() != kernels || config.at("do_stable_layer_norm") != false ||
            config.at("num_conv_pos_embeddings") != 128 || config.at("num_conv_pos_embedding_groups") != 16 ||
            config.at("feat_extract_norm") != "group" || config.at("feat_extract_activation") != "gelu" ||
            config.at("hidden_act") != "gelu")
            throw std::invalid_argument("Unsupported Avatar Mini Wav2Vec2 configuration");
        pos_weight_ = at::_weight_norm(weights_.at(position + ".weight_v"), weights_.at(position + ".weight_g"), 2);
    }

    Tensor encode(Tensor hidden, int64_t tokens) const {
        for (size_t layer = 0; layer < strides.size(); ++layer) {
            const auto name = "wav2vec2.feature_extractor.conv_layers." + std::to_string(layer);
            hidden = at::conv1d(hidden, weights_.at(name + ".conv.weight"), {}, {strides[layer]},
                                at::IntArrayRef{0}, {1}, 1);
            if (layer == 0) hidden = at::group_norm(hidden, hidden.size(1), weights_.at(name + ".layer_norm.weight"),
                                                     weights_.at(name + ".layer_norm.bias"), 1e-5, true);
            hidden = at::gelu(hidden);
        }
        hidden = norm(hidden.transpose(1, 2), "wav2vec2.feature_projection.layer_norm");
        hidden = weights_.linear(hidden, "wav2vec2.feature_projection.projection", true);
        const auto length = hidden.size(1), batch = hidden.size(0);
        auto offsets = at::conv1d(hidden.transpose(1, 2), pos_weight_, weights_.at(position + ".bias"),
                                  {1}, at::IntArrayRef{64}, {1}, 16).slice(2, 0, length);
        hidden = norm(hidden + at::gelu(offsets).transpose(1, 2), "wav2vec2.encoder.layer_norm");
        for (int layer = 0; layer < layers; ++layer) {
            const auto name = "wav2vec2.encoder.layers." + std::to_string(layer);
            auto project = [&](const char* projection) {
                return weights_.linear(hidden, name + ".attention." + projection, true)
                    .view({batch, length, heads, depth / heads}).transpose(1, 2);
            };
            auto attended = at::scaled_dot_product_attention(project("q_proj"), project("k_proj"), project("v_proj"));
            attended = attended.transpose(1, 2).contiguous().view({batch, length, depth});
            hidden = norm(hidden + weights_.linear(attended, name + ".attention.out_proj", true), name + ".layer_norm");
            auto feed = at::gelu(weights_.linear(hidden, name + ".feed_forward.intermediate_dense", true));
            hidden = norm(hidden + weights_.linear(feed, name + ".feed_forward.output_dense", true), name + ".final_layer_norm");
        }
        if (length < tokens) throw std::invalid_argument("Wav2Vec2 waveform is too short for the requested token grid");
        return hidden.slice(1, 0, tokens);
    }

    static constexpr int depth = 768;
    static constexpr std::array<int64_t, 7> strides{5, 2, 2, 2, 2, 2, 2}, kernels{10, 3, 3, 3, 3, 2, 2};

private:
    Tensor norm(const Tensor& input, const std::string& name) const {
        return at::layer_norm(input, {input.size(-1)}, weights_.at(name + ".weight"), weights_.at(name + ".bias"), 1e-5, true);
    }

    static constexpr int layers = 12, heads = 12;
    const std::string position = "wav2vec2.encoder.pos_conv_embed.conv";
    Weights weights_;
    Tensor pos_weight_;
};

template<typename Encoder, typename... Args>
void* open(const char* root, Args... args) {
    std::unique_ptr<Encoder> model;
    invoke([&] {
        if (!root || !*root) throw std::invalid_argument("Missing Vidu conditioning checkpoint path");
        model = std::make_unique<Encoder>(root, args...);
    });
    return model.release();
}
}

extern "C" {
void* vidu_t5_open(const char* root) { return open<T5Gemma>(root); }
void* vidu_t5_open_cached(const char* root) { return open<T5Gemma>(root, true); }
void vidu_t5_close(void* handle) { delete static_cast<T5Gemma*>(handle); }
int vidu_t5_encode(void* handle, void* ids, void* mask, void* output, int batch, int tokens) {
    return invoke([&] {
        if (!handle || !ids || !mask || !output || batch < 1 || tokens < 1 || tokens > T5Gemma::maximum_tokens)
            throw std::invalid_argument("Invalid Vidu T5Gemma token input");
        const auto shape = std::array<int64_t, 2>{batch, tokens};
        at::from_blob(output, {batch, tokens, T5Gemma::hidden_size}, gpu(at::kBFloat16)).copy_(
            static_cast<T5Gemma*>(handle)->encode(at::from_blob(ids, shape, gpu(at::kLong)),
                                                at::from_blob(mask, shape, gpu(at::kLong))));
    });
}

void* vidu_wav2vec_open(const char* root) { return open<Wav2Vec2>(root); }
void vidu_wav2vec_close(void* handle) { delete static_cast<Wav2Vec2*>(handle); }
int vidu_wav2vec_encode(void* handle, void* audio, void* output, int batch, int samples, int tokens) {
    return invoke([&] {
        if (!handle || !audio || !output || batch < 1 || samples < 400 || tokens < 1)
            throw std::invalid_argument("Invalid Vidu Wav2Vec2 input");
        at::from_blob(output, {batch, tokens, Wav2Vec2::depth}, gpu(at::kBFloat16)).copy_(
            static_cast<Wav2Vec2*>(handle)->encode(at::from_blob(audio, {batch, 1, samples}, gpu(at::kBFloat16)), tokens));
    });
}
}
