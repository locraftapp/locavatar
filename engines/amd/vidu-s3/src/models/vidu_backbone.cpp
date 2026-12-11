#include "models/vidu_avatar.h"
#include "core/hip_runtime_ctx.h"
#include "hip/hip_ops.h"

#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace vidu {
namespace {
using backbone::Grid;
using backbone::KV;
using backbone::QKV;
using backbone::Rope;
using h3::Backend;
using h3::DataType;

constexpr int hidden_size = 4096, depth = 24, head_dim = 128, video_channels = 48;
constexpr int caption_width = 3584, audio_width = 832, sink_chunks = 2, window_chunks = 5;
constexpr int ffn_width = 10880;
constexpr std::array<float, 4> schedule{0.f, 0.75f, 0.953125f, 1.f};

inline void check(hipError_t status) {
    h3::hip_check(status, "AvatarBackbone");
}

bool valid(const Tensor& tensor, const std::vector<int64_t>& shape, DataType type = DataType::BF16) {
    return tensor.defined() && tensor.backend() == Backend::HIP && tensor.dtype() == type &&
           tensor.shape() == shape;
}

Tensor weight(h3::SafetensorsLoader& checkpoint, const std::string& name, const std::vector<int64_t>& shape,
              bool transient = false) {
    if (checkpoint.tensor_dtype(name) != DataType::BF16 || checkpoint.tensor_shape(name) != shape)
        throw std::runtime_error("Invalid Avatar Mini backbone weight: " + name);
    return checkpoint.get_tensor_hip(name, transient);
}

struct Linear {
    Tensor matrix, bias;
    Linear(h3::SafetensorsLoader& checkpoint, const std::string& name, int input, int output,
           bool transient = false)
        : matrix(weight(checkpoint, name + ".weight", {output, input}, transient)),
          bias(weight(checkpoint, name + ".bias", {output}, transient)) {}

    Tensor forward(const Tensor& input) const {
        return kernels::bf16_linear(input, matrix, bias);
    }
};

struct Embedding {
    Linear linear;
    Tensor norm;
    Embedding(h3::SafetensorsLoader& checkpoint, const std::string& name, int input)
        : linear(checkpoint, name + ".0", input, hidden_size),
          norm(weight(checkpoint, name + ".1.weight", {hidden_size})) {}

    Tensor forward(const Tensor& input) const {
        return kernels::rms(linear.forward(input), norm);
    }
};

Tensor time_features(h3::SafetensorsLoader& checkpoint) {
    const Linear first(checkpoint, "timestep_embed.linear1", 256, hidden_size, true);
    const Linear second(checkpoint, "timestep_embed.linear2", hidden_size, hidden_size, true);
    Tensor features({int64_t(schedule.size()), 256}, DataType::BF16, Backend::CPU);
    auto* values = static_cast<uint16_t*>(features.data());
    for (size_t step = 0; step < schedule.size(); ++step) {
        const float t = h3::bf16_to_float(h3::float_to_bf16(schedule[step] * 1000.f));
        for (int index = 0; index < 128; ++index) {
            const float position = t * std::exp((-std::log(10000.f) * index) / 128.f);
            values[step * 256 + index] = h3::float_to_bf16(std::cos(position));
            values[step * 256 + index + 128] = h3::float_to_bf16(std::sin(position));
        }
    }
    return kernels::silu(second.forward(kernels::silu(first.forward(features.to_hip()))));
}

Tensor modifiers(h3::SafetensorsLoader& checkpoint, const std::string& name, const Tensor& time, bool gated) {
    const auto value = Linear(checkpoint, name, hidden_size, gated ? 4 * hidden_size : hidden_size, true).forward(time);
    return kernels::to_bf16(kernels::modulation(value, gated)).reshape({value.numel() / hidden_size, hidden_size});
}

Tensor attend_kv(const Tensor& query, const Tensor& key, const Tensor& value) {
    return h3::hip::sdpa_rect_bf16_to_tokens(query, key, value);
}

Tensor attend(const Tensor& query, const std::vector<const Tensor*>& keys, const std::vector<const Tensor*>& values) {
    const auto key = backbone::join_heads(keys);
    const auto value = backbone::join_heads(values);
    return attend_kv(query, key, value);
}

struct ProjectionBranch {
    PackedProjection qkv;
    Tensor qnorm, knorm, params;
    std::unique_ptr<PackedProjection> project, fc1, fc2;

    ProjectionBranch(h3::SafetensorsLoader& checkpoint, const std::string& prefix, const std::string& name,
                     const Tensor& time, bool active)
        : qkv(checkpoint, prefix + ".self_attention." + name + "_qkv") {
        const auto norm = prefix + ".self_attention." + (name == "x" ? "" : name + "_");
        qnorm = weight(checkpoint, norm + "q_layernorm.weight", {head_dim});
        knorm = weight(checkpoint, norm + "k_layernorm.weight", {head_dim});
        params = modifiers(checkpoint, prefix + "." + name + "_adamod.modulate_proj", time, true);
        if (active) {
            project = std::make_unique<PackedProjection>(checkpoint, prefix + ".self_attention." + name + "_proj");
            fc1 = std::make_unique<PackedProjection>(checkpoint, prefix + "." + name + "_mlp.linear_fc1");
            fc2 = std::make_unique<PackedProjection>(checkpoint, prefix + "." + name + "_mlp.linear_fc2");
        }
        const auto matches = [](const PackedProjection& p, int input, int output) {
            return p.is_int4() && p.input_width() == input && p.output_width() == output;
        };
        if (!matches(qkv, hidden_size, 3 * hidden_size) ||
            (active && (!matches(*project, hidden_size, hidden_size) || !matches(*fc1, hidden_size, 2 * ffn_width) ||
                        !matches(*fc2, ffn_width, hidden_size))))
            throw std::runtime_error("Invalid Vidu backbone projection dimensions: " + prefix + "." + name);
    }

    Tensor project_qkv(const Tensor& input, int step = 0) const {
        const auto scale = params.slice_first_dim(step * 4, 1);
        return qkv.forward(backbone::scaled_rms(input, scale));
    }

    QKV prepare(const Tensor& input, int step = 0) const {
        return backbone::unpack_qkv(project_qkv(input, step), qnorm, knorm);
    }

    Tensor update(const Tensor& input, const Tensor& attended, int step = 0) const {
        auto residual = backbone::scaled_rms(project->forward(attended), params.slice_first_dim(step * 4 + 1, 1), input);
        auto expanded = fc1->forward(backbone::scaled_rms(residual, params.slice_first_dim(step * 4 + 2, 1)));
        auto activated = kernels::swiglu(expanded);
        auto projected = fc2->forward(activated);
        return backbone::scaled_rms(projected, params.slice_first_dim(step * 4 + 3, 1), residual);
    }
};

struct Conditions { KV caption, audio, references, history, static_kv; int static_len = 0; };
struct LayerCache { KV video, audio; };
using ChunkCache = std::vector<LayerCache>;

Tensor history_tensor(const std::vector<ChunkCache>& cache, int layer, bool video, bool key) {
    std::vector<const Tensor*> parts;
    parts.reserve(cache.size());
    for (const auto& chunk : cache) {
        const auto& pair = video ? chunk[layer].video : chunk[layer].audio;
        parts.push_back(key ? &pair.key : &pair.value);
    }
    return backbone::join_heads(parts);
}

struct Layer {
    ProjectionBranch video, audio, caption;
    Tensor identity;

    Layer(h3::SafetensorsLoader& checkpoint, const std::string& prefix, const Tensor& time, bool last, int identities)
        : video(checkpoint, prefix, "x", time, true),
          audio(checkpoint, prefix, "a", time.slice_first_dim(0, 1), !last),
          caption(checkpoint, prefix, "c", time.slice_first_dim(0, 1), !last),
          identity(weight(checkpoint, prefix + ".self_attention.r_embed.weight", {identities, head_dim})) {}

    KV prepare_caption(Tensor& text) const {
        auto qkv = caption.prepare(text);
        if (caption.project) text = caption.update(text, attend(qkv.query, {&qkv.kv.key}, {&qkv.kv.value}));
        return qkv.kv;
    }

    Conditions prepare(const KV& text, Tensor& sound, Tensor& refs, const std::vector<ChunkCache>& cache, int layer,
                       const Rope& audio_rope, const Rope& audio_history, const Rope* video_history,
                       const Rope& reference_rope, KV& saved_audio, int cur_tokens) const {
        auto aqkv = audio.prepare(sound);
        Conditions conditions{text, {backbone::rotate(aqkv.kv.key, audio_rope), aqkv.kv.value}, {}, {}, {}, 0};
        saved_audio = aqkv.kv;

        if (video_history && !cache.empty()) {
            conditions.history = {
                backbone::rotate(history_tensor(cache, layer, true, true), *video_history, identity),
                history_tensor(cache, layer, true, false)
            };
        }
        Tensor history_key, history_value;
        std::vector<const Tensor*> keys, values;
        if (audio.project && !cache.empty()) {
            history_key = backbone::rotate(history_tensor(cache, layer, false, true), audio_history);
            history_value = history_tensor(cache, layer, false, false);
            keys.push_back(&history_key);
            values.push_back(&history_value);
        }
        if (audio.project) {
            keys.insert(keys.end(), {&conditions.audio.key, &conditions.caption.key});
            values.insert(values.end(), {&conditions.audio.value, &conditions.caption.value});
            sound = audio.update(sound, attend(backbone::rotate(aqkv.query, audio_rope), keys, values));
        }

        if (refs.defined()) {
            auto rqkv = video.prepare(refs);
            conditions.references = {backbone::rotate(rqkv.kv.key, reference_rope, identity), rqkv.kv.value};
            if (audio.project) {
                refs = video.update(refs, attend(backbone::rotate(rqkv.query, reference_rope, identity),
                                                 {&conditions.references.key}, {&conditions.references.value}));
            }
        }
        if (cache.empty() || conditions.history.key.defined()) {
            std::vector<const Tensor*> sk, sv;
            if (conditions.references.key.defined()) {
                sk.push_back(&conditions.references.key);
                sv.push_back(&conditions.references.value);
            }
            if (conditions.history.key.defined()) {
                sk.push_back(&conditions.history.key);
                sv.push_back(&conditions.history.value);
            }
            sk.push_back(&conditions.audio.key);
            sv.push_back(&conditions.audio.value);
            sk.push_back(&conditions.caption.key);
            sv.push_back(&conditions.caption.value);
            int64_t static_len = 0;
            for (const auto* part : sk) static_len += part->size(1);
            const int heads = static_cast<int>(sk.front()->size(0));
            const int64_t total_len = static_len + cur_tokens;
            Tensor buf_k({heads, total_len, head_dim}, DataType::BF16, Backend::HIP);
            Tensor buf_v({heads, total_len, head_dim}, DataType::BF16, Backend::HIP);
            const size_t pitch = size_t(total_len) * head_dim * 2;
            size_t off = 0;
            for (size_t i = 0; i < sk.size(); ++i) {
                const size_t bytes = size_t(sk[i]->size(1)) * head_dim * 2;
                check(hipMemcpy2DAsync(static_cast<char*>(buf_k.data()) + off, pitch, sk[i]->data(), bytes,
                                       bytes, heads, hipMemcpyDeviceToDevice, nullptr));
                check(hipMemcpy2DAsync(static_cast<char*>(buf_v.data()) + off, pitch, sv[i]->data(), bytes,
                                       bytes, heads, hipMemcpyDeviceToDevice, nullptr));
                off += bytes;
            }
            conditions.static_kv = {std::move(buf_k), std::move(buf_v)};
            conditions.static_len = static_cast<int>(static_len);
            conditions.references = {};
            conditions.history = {};
            conditions.audio = {};
            conditions.caption = {};
        }
        return conditions;
    }

    Tensor forward(const Tensor& tokens, int step, Conditions& conditions, const std::vector<ChunkCache>& cache,
                   int layer, const Rope& positions, const Rope& history, KV* saved, bool need_output) const {
        if (conditions.static_kv.key.defined() && need_output) {
            auto packed = video.project_qkv(tokens, step);
            auto query = backbone::unpack_rotate_qkv_into(
                packed, video.qnorm, video.knorm, positions, identity,
                conditions.static_kv.key, conditions.static_kv.value, conditions.static_len, saved);
            auto attended = attend_kv(query, conditions.static_kv.key, conditions.static_kv.value);
            return video.update(tokens, attended, step);
        }
        auto qkv = video.prepare(tokens, step);
        if (saved) *saved = qkv.kv;
        if (!need_output) return {};
        const auto query = backbone::rotate(qkv.query, positions, identity);
        const auto key = backbone::rotate(qkv.kv.key, positions, identity);
        std::vector<const Tensor*> keys, values;
        if (conditions.references.key.defined()) {
            keys.push_back(&conditions.references.key);
            values.push_back(&conditions.references.value);
        }
        auto history_kv = conditions.history;
        if (!cache.empty()) {
            if (!history_kv.key.defined()) {
                history_kv = {
                    backbone::rotate(history_tensor(cache, layer, true, true), history, identity),
                    history_tensor(cache, layer, true, false)
                };
            }
            keys.push_back(&history_kv.key);
            values.push_back(&history_kv.value);
        }
        keys.insert(keys.end(), {&key, &conditions.audio.key, &conditions.caption.key});
        values.insert(values.end(), {&qkv.kv.value, &conditions.audio.value, &conditions.caption.value});
        return video.update(tokens, attend(query, keys, values), step);
    }
};
} // namespace

struct AvatarBackbone::Impl {
    Embedding video, audio;
    Linear caption, final;
    Tensor final_scale, prompt;
    std::vector<Layer> layers;
    std::vector<ChunkCache> cache;
    std::vector<KV> caption_cache;
    float inverse_interpolation;
    size_t chunk_index = 0;
    int height = 0, width = 0;

    Impl(h3::SafetensorsLoader& checkpoint, const nlohmann::json& config)
        : video(checkpoint, "patch_embed", video_channels),
          audio(checkpoint, "a_embed", audio_width),
          caption(checkpoint, "c_embed.y_proj", caption_width, hidden_size),
          final(checkpoint, "final_layer.linear", hidden_size, video_channels),
          inverse_interpolation(static_cast<float>(1.0 / config.at("rope_interpolate_factor").get<double>())) {
        const auto time = time_features(checkpoint);
        final_scale = modifiers(checkpoint, "final_layer.adaln_modulation.1", time, false);
        layers.reserve(depth);
        const int identities = config.at("reference_embeddings").get<int>();
        for (int index = 0; index < depth; ++index) {
            layers.emplace_back(checkpoint, "vidu_blocks." + std::to_string(index), time,
                                index == depth - 1, identities);
        }
    }
};

AvatarBackbone::AvatarBackbone(const std::filesystem::path& checkpoint_path) {
    auto config_path = checkpoint_path;
    std::ifstream file(config_path.replace_extension(".json"));
    const auto config = nlohmann::json::parse(file);
    if (config.at("task") != "avatar" || config.at("gemm_backend") != "int4" || config.at("num_layers") != depth ||
        config.at("hidden_size") != hidden_size || config.at("num_attention_heads") != hidden_size / head_dim ||
        config.at("video_channels") != video_channels || config.at("text_dim") != caption_width ||
        config.at("dac_channels") != 64 || config.at("speech_channels") != 768 || config.at("caption_length") != 4096 ||
        config.at("ffn_hidden_size") != ffn_width ||
        config.at("reference_embeddings").get<int>() < 4 ||
        !std::isfinite(config.at("rope_interpolate_factor").get<double>()) ||
        config.at("rope_interpolate_factor") <= 0)
        throw std::runtime_error("Unsupported Vidu Avatar Mini backbone configuration");

    h3::SafetensorsLoader checkpoint;
    if (!checkpoint.load(checkpoint_path)) throw std::runtime_error("Cannot load Vidu backbone checkpoint");
    impl_ = std::make_unique<Impl>(checkpoint, config);
}

AvatarBackbone::~AvatarBackbone() = default;

void AvatarBackbone::reset() {
    impl_->prompt = {};
    impl_->cache.clear();
    impl_->caption_cache.clear();
    impl_->chunk_index = 0;
    impl_->height = impl_->width = 0;
}

Tensor AvatarBackbone::infer(const Tensor& video, const Tensor& caption, const Tensor& audio,
                             const std::vector<Tensor>& references, int height, int width, bool prefill) {
    auto& model = *impl_;
    const int frames = prefill ? 1 : 3;
    const int samples = prefill ? 8 : 25;
    if (prefill != (model.chunk_index == 0) || height < 1 || width < 1 || int64_t(height) * width > 4096 ||
        (!prefill && (height != model.height || width != model.width)) ||
        !valid(video, {int64_t(frames) * height * width, video_channels}, DataType::FP32) ||
        !valid(audio, {samples, audio_width}) || references.size() > 3)
        throw std::invalid_argument("Invalid Vidu backbone chunk or prefill state");
    if (caption.defined() && (caption.ndim() != 2 || caption.size(0) < 1 || caption.size(0) > 4096 ||
                              !valid(caption, {caption.size(0), caption_width})))
        throw std::invalid_argument("Invalid Vidu backbone caption");
    const auto prompt = caption.defined() ? caption : model.prompt;
    if (!prompt.defined()) throw std::invalid_argument("Vidu Avatar Mini prefill requires a caption");

    int history_frames = 0, history_samples = 0;
    for (const auto& chunk : model.cache) {
        history_frames += static_cast<int>(chunk.front().video.key.size(1) / (height * width));
        history_samples += static_cast<int>(chunk.front().audio.key.size(1));
    }
    const auto positions = backbone::video_rope({{frames, height, width}}, history_frames);
    const auto history = history_frames ? backbone::video_rope({{history_frames, height, width}}, 0) : Rope{};
    constexpr int64_t history_budget = 3LL << 30;
    const auto history_bytes = int64_t(history_frames) * height * width * hidden_size * depth * 4;
    const auto* cached_history = history_bytes <= history_budget ? &history : nullptr;
    const auto audio_positions = backbone::audio_rope(samples, history_samples, model.inverse_interpolation);
    const auto audio_history = history_samples ? backbone::audio_rope(history_samples, 0, model.inverse_interpolation) : Rope{};

    int reference_tokens = 0;
    std::vector<Grid> reference_grids;
    for (const auto& reference : references) {
        if (reference.ndim() != 5 || reference.size(3) < 1 || reference.size(4) < 1 ||
            reference.size(3) * reference.size(4) > 4096 ||
            !valid(reference, {1, video_channels, 1, reference.size(3), reference.size(4)}, DataType::FP32))
            throw std::invalid_argument("Invalid Vidu backbone image reference");
        const int ref_h = static_cast<int>(reference.size(3)), ref_w = static_cast<int>(reference.size(4));
        reference_grids.push_back({1, ref_h, ref_w});
        reference_tokens += ref_h * ref_w;
    }
    const auto reference_rope = reference_tokens ? backbone::video_rope(reference_grids, 0, true) : Rope{};
    Tensor refs;
    if (reference_tokens) {
        Tensor input({reference_tokens, video_channels}, DataType::BF16, Backend::HIP);
        int offset = 0;
        for (const auto& reference : references) {
            const auto toks = kernels::tokens(reference);
            auto dst = input.slice_first_dim(offset, toks.size(0));
            check(hipMemcpyAsync(dst.data(), toks.data(), toks.size_bytes(), hipMemcpyDeviceToDevice, nullptr));
            offset += static_cast<int>(toks.size(0));
        }
        refs = model.video.forward(input);
    }

    const bool prof = std::getenv("LOCAVATAR_PROFILE") != nullptr;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms_since = [](auto t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    if (prof) h3::gpu_sync();
    auto tp0 = now();
    if (caption.defined() || model.caption_cache.empty()) {
        auto text = model.caption.forward(prompt);
        model.caption_cache.clear();
        model.caption_cache.reserve(depth);
        for (int index = 0; index < depth; ++index) {
            model.caption_cache.push_back(model.layers[index].prepare_caption(text));
        }
    }
    if (prof) { h3::gpu_sync(); std::fprintf(stderr, "[bb-prof] caption_cache=%.1fms", ms_since(tp0)); tp0 = now(); }

    auto sound = model.audio.forward(audio);
    std::vector<Conditions> conditions;
    ChunkCache current(depth);
    conditions.reserve(depth);
    for (int index = 0; index < depth; ++index) {
        conditions.push_back(model.layers[index].prepare(
            model.caption_cache[index], sound, refs, model.cache, index,
            audio_positions, audio_history, cached_history,
            reference_rope, current[index].audio, frames * height * width));
    }
    if (prof) { h3::gpu_sync(); std::fprintf(stderr, " audio_prep=%.1fms", ms_since(tp0)); tp0 = now(); }

    const auto forward = [&](const Tensor& state, int step, bool write) {
        auto tstep = now();
        auto value = model.video.forward(state);
        for (int index = 0; index < depth; ++index) {
            const bool need_out = (step != 0 || index + 1 < depth);
            value = model.layers[index].forward(
                value, step, conditions[index], model.cache, index,
                positions, history, write ? &current[index].video : nullptr, need_out);
        }
        if (prof) { h3::gpu_sync(); std::fprintf(stderr, " step%d=%.1fms", step, ms_since(tstep)); }
        if (step == 0) return Tensor{};
        return model.final.forward(backbone::scaled_rms(value, model.final_scale.slice_first_dim(step, 1)));
    };

    Tensor state = video.clone();
    if (prefill) {
        forward(kernels::to_bf16(state), 0, true);
    } else {
        const bool clean_sink = model.chunk_index < sink_chunks;
        for (int step = static_cast<int>(schedule.size()) - 1; step > 0; --step) {
            const auto velocity = forward(kernels::to_bf16(state), step, step == 1 && !clean_sink);
            backbone::euler(state, velocity, schedule[step - 1] - schedule[step]);
        }
        if (clean_sink) forward(kernels::to_bf16(state), 0, true);
    }
    if (prof) std::fprintf(stderr, "\n");
    auto result = kernels::latent(kernels::to_bf16(state), {1, video_channels, frames, height, width});
    model.cache.push_back(std::move(current));
    if (model.cache.size() > sink_chunks + window_chunks) model.cache.erase(model.cache.begin() + sink_chunks);
    model.prompt = prompt;
    model.height = height;
    model.width = width;
    ++model.chunk_index;
    return result;
}

} // namespace vidu
