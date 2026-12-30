#include "models/vidu_avatar.h"

#include "cuda/flash_attention.h"
#ifdef LOCRAFT_VIDU_USE_ATEN
#include "models/vidu_backbone_aten.h"
#endif

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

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

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int current_device_major() {
    int dev = 0, major = 8;
    check(cudaGetDevice(&dev));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    return major;
}

std::vector<int> choose_backbone_devices() {
    int count = 1;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 1) return {0};
    if (const char* env = std::getenv("LOCAVATAR_BACKBONE_DEVICES"); env && *env) {
        std::vector<int> list;
        std::stringstream ss(env);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                int d = std::stoi(item);
                if (d >= 0 && d < count) list.push_back(d);
            }
        }
        if (!list.empty()) return list;
    }
    size_t free_mem = 0, total_mem = 0;
    check(cudaSetDevice(0));
    check(cudaMemGetInfo(&free_mem, &total_mem));
    constexpr size_t single_gpu_threshold = size_t{20} << 30;
    if (total_mem >= single_gpu_threshold) return {0};
    std::vector<int> all(count);
    for (int i = 0; i < count; ++i) all[i] = i;
    return all;
}

Rope rope_to_device(const Rope& rope, int target) {
    if (!rope.phases.data()) return rope;
    return {rope.phases.to_device(target),
            rope.identity_ids.data() ? rope.identity_ids.to_device(target) : Tensor{},
            rope.video};
}

bool valid(const Tensor& tensor, const std::vector<int64_t>& shape, DataType type = DataType::BF16) {
    return tensor.data() && tensor.backend() == Backend::CUDA && tensor.dtype() == type &&
           tensor.is_contiguous() && tensor.shape() == shape;
}

Tensor weight(h3::SafetensorsLoader& checkpoint, const std::string& name, const std::vector<int64_t>& shape) {
    if (checkpoint.tensor_dtype(name) != DataType::BF16 || checkpoint.tensor_shape(name) != shape)
        throw std::runtime_error("Invalid Avatar Mini backbone weight: " + name);
    return checkpoint.get_tensor_cuda(name);
}

struct Linear {
    Tensor matrix, bias;
    Linear(h3::SafetensorsLoader& checkpoint, const std::string& name, int input, int output)
        : matrix(weight(checkpoint, name + ".weight", {output, input})), bias(weight(checkpoint, name + ".bias", {output})) {}

    Tensor forward(const Tensor& input, bool aligned_math = false) const {
#ifdef LOCRAFT_VIDU_USE_ATEN
        if (aligned_math) return backbone_aten::linear(input, matrix, bias);
#endif
        return kernels::bf16_linear(input, matrix, bias);
    }
};

struct Embedding {
    Linear linear;
    Tensor norm;
    Embedding(h3::SafetensorsLoader& checkpoint, const std::string& name, int input)
        : linear(checkpoint, name + ".0", input, hidden_size), norm(weight(checkpoint, name + ".1.weight", {hidden_size})) {}

    Tensor forward(const Tensor& input, bool aligned_math) const {
        auto projected = linear.forward(input, aligned_math);
#ifdef LOCRAFT_VIDU_USE_ATEN
        if (aligned_math) return backbone_aten::rms(projected, norm);
#endif
        return kernels::rms(projected, norm);
    }
};

uint16_t bf16_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

Tensor time_features(h3::SafetensorsLoader& checkpoint) {
    const Linear first(checkpoint, "timestep_embed.linear1", 256, hidden_size);
    const Linear second(checkpoint, "timestep_embed.linear2", hidden_size, hidden_size);
    Tensor features({int64_t(schedule.size()), 256}, DataType::BF16, Backend::CPU);
    auto* values = static_cast<uint16_t*>(features.data());
    for (size_t step = 0; step < schedule.size(); ++step) {
        const float time = h3::bf16_to_float(bf16_bits(schedule[step] * 1000.f));
        for (int index = 0; index < 128; ++index) {
            const float position = time * std::exp((-std::log(10000.f) * index) / 128.f);
            values[step * 256 + index] = bf16_bits(std::cos(position));
            values[step * 256 + index + 128] = bf16_bits(std::sin(position));
        }
    }
    return kernels::silu(second.forward(kernels::silu(first.forward(features.to_cuda()))));
}

Tensor time_features(h3::SafetensorsLoader& checkpoint, bool aligned_math) {
#ifdef LOCRAFT_VIDU_USE_ATEN
    if (aligned_math) return backbone_aten::time_features(checkpoint, {schedule.begin(), schedule.end()});
#endif
    return time_features(checkpoint);
}

Tensor modifiers(h3::SafetensorsLoader& checkpoint, const std::string& name, const Tensor& time, bool gated) {
#ifdef LOCRAFT_VIDU_USE_ATEN
    if (time.backend() == Backend::CPU) return backbone_aten::modifiers(checkpoint, name, time, gated);
#endif
    const auto value = Linear(checkpoint, name, hidden_size, gated ? 4 * hidden_size : hidden_size).forward(time);
    return kernels::to_bf16(kernels::modulation(value, gated)).reshape({value.numel() / hidden_size, hidden_size});
}

int sage_attn_mode() {
    static const int mode = [] {
        const char* v = std::getenv("VIDU_SAGE_ATTN");
        return v ? std::atoi(v) : 0;
    }();
    return mode;
}

Tensor attend_kv(const Tensor& query, const Tensor& key, const Tensor& value, bool split_kv) {
    if (sage_attn_mode() >= 2 && query.size(1) >= 128 && key.size(1) >= 256) {
        return h3::cuda::sage_attention_rect_bf16_output(query, key, value);
    }
#ifdef LOCRAFT_VIDU_USE_ATEN
    return backbone_aten::cudnn_attend(query, key, value);
#else
    return h3::cuda::flash_attention_rect_bf16_output(query, key, value, split_kv);
#endif
}

Tensor attend(const Tensor& query, const std::vector<const Tensor*>& keys, const std::vector<const Tensor*>& values,
              bool split_kv, bool aligned_math) {
#ifdef LOCRAFT_VIDU_USE_ATEN
    if (aligned_math || current_device_major() < 8) return backbone_aten::attend(query, keys, values);
#endif
    const auto key = backbone::join_heads(keys);
    const auto value = backbone::join_heads(values);
    return attend_kv(query, key, value, split_kv);
}

Tensor scaled_rms(const Tensor& input, const Tensor& scale, bool aligned_math, const Tensor& residual = {}) {
#ifdef LOCRAFT_VIDU_USE_ATEN
    if (aligned_math) return backbone_aten::scaled_rms(input, scale, residual);
#endif
    return backbone::scaled_rms(input, scale, residual);
}

struct ProjectionBranch {
    PackedProjection qkv;
    Tensor qnorm, knorm, params;
    std::unique_ptr<PackedProjection> project, fc1, fc2;
    bool aligned_math;

    ProjectionBranch(h3::SafetensorsLoader& checkpoint, const std::string& prefix, const std::string& name,
                     const Tensor& time, bool active, ProjectionCache cache, bool aligned_math, bool cached = false)
        : qkv(cached ? PackedProjection::from_cache(checkpoint, prefix + ".self_attention." + name + "_qkv", true)
                     : PackedProjection(checkpoint, prefix + ".self_attention." + name + "_qkv", cache)),
          aligned_math(aligned_math) {
        const auto norm = prefix + ".self_attention." + (name == "x" ? "" : name + "_");
        qnorm = weight(checkpoint, norm + "q_layernorm.weight", {head_dim});
        knorm = weight(checkpoint, norm + "k_layernorm.weight", {head_dim});
        params = cached ? checkpoint.get_tensor_cuda("__cache__." + prefix + "." + name + ".params")
                        : modifiers(checkpoint, prefix + "." + name + "_adamod.modulate_proj", time, true);
        if (active) {
            project = std::make_unique<PackedProjection>(
                cached ? PackedProjection::from_cache(checkpoint, prefix + ".self_attention." + name + "_proj", true)
                       : PackedProjection(checkpoint, prefix + ".self_attention." + name + "_proj", cache));
            fc1 = std::make_unique<PackedProjection>(
                cached ? PackedProjection::from_cache(checkpoint, prefix + "." + name + "_mlp.linear_fc1", true)
                       : PackedProjection(checkpoint, prefix + "." + name + "_mlp.linear_fc1", cache));
            fc2 = std::make_unique<PackedProjection>(
                cached ? PackedProjection::from_cache(checkpoint, prefix + "." + name + "_mlp.linear_fc2", true)
                       : PackedProjection(checkpoint, prefix + "." + name + "_mlp.linear_fc2", cache));
        }
        const auto matches = [](const PackedProjection& projection, int input, int output) {
            return projection.is_int4() && projection.input_width() == input && projection.output_width() == output;
        };
        if (!matches(qkv, hidden_size, 3 * hidden_size) ||
            (active && (!matches(*project, hidden_size, hidden_size) || !matches(*fc1, hidden_size, 2 * ffn_width) ||
                        !matches(*fc2, ffn_width, hidden_size))))
            throw std::runtime_error("Invalid Vidu backbone projection dimensions: " + prefix + "." + name);
    }

    void export_cached(const std::string& prefix, const std::string& name,
                       std::vector<std::pair<std::string, Tensor>>& out) const {
        const auto norm = prefix + ".self_attention." + (name == "x" ? "" : name + "_");
        qkv.export_cached(prefix + ".self_attention." + name + "_qkv", out);
        out.emplace_back(norm + "q_layernorm.weight", qnorm);
        out.emplace_back(norm + "k_layernorm.weight", knorm);
        out.emplace_back("__cache__." + prefix + "." + name + ".params", params);
        if (project) {
            project->export_cached(prefix + ".self_attention." + name + "_proj", out);
            fc1->export_cached(prefix + "." + name + "_mlp.linear_fc1", out);
            fc2->export_cached(prefix + "." + name + "_mlp.linear_fc2", out);
        }
    }

    Tensor project_qkv(const Tensor& input, int step = 0) const {
        const auto scale = params.slice_first_dim(step * 4, 1);
        if (!aligned_math && qkv.is_mxfp8()) return qkv.forward_rms(input, scale);
        return qkv.forward(scaled_rms(input, scale, aligned_math), aligned_math);
    }

    QKV prepare(const Tensor& input, int step = 0) const {
        auto packed = project_qkv(input, step);
#ifdef LOCRAFT_VIDU_USE_ATEN
        if (aligned_math) return backbone_aten::unpack_qkv(packed, qnorm, knorm);
#endif
        return backbone::unpack_qkv(packed, qnorm, knorm);
    }

    Tensor update(const Tensor& input, const Tensor& attended, int step = 0,
                  Tensor* deferred_proj = nullptr, Tensor* deferred_res = nullptr) const {
        Tensor residual, expanded;
        if (!aligned_math && fc1->is_mxfp8()) {
            std::tie(residual, expanded) = fc1->forward_rms_residual(
                project->forward(attended, false), input,
                params.slice_first_dim(step * 4 + 1, 1), params.slice_first_dim(step * 4 + 2, 1));
        } else {
            residual = scaled_rms(project->forward(attended, aligned_math), params.slice_first_dim(step * 4 + 1, 1), aligned_math, input);
            const auto mlp_scale = params.slice_first_dim(step * 4 + 2, 1);
            expanded = fc1->forward(scaled_rms(residual, mlp_scale, aligned_math), aligned_math);
        }
        Tensor projected;
        if (!aligned_math && fc2->is_mxfp8()) {
            projected = fc2->forward_swiglu(expanded);
        } else {
#ifdef LOCRAFT_VIDU_USE_ATEN
            auto activated = aligned_math ? backbone_aten::swiglu(expanded) : kernels::swiglu(expanded);
#else
            auto activated = kernels::swiglu(expanded);
#endif
            projected = fc2->forward(activated, aligned_math);
        }
        if (deferred_proj && deferred_res) {
            *deferred_proj = std::move(projected);
            *deferred_res = std::move(residual);
            return {};
        }
        return scaled_rms(projected, params.slice_first_dim(step * 4 + 3, 1), aligned_math, residual);
    }
};

struct Conditions { KV caption, audio, references, context, history, static_kv; int static_len = 0; };
struct LayerCache { KV video, audio; };
using ChunkCache = std::vector<LayerCache>;

Tensor history_tensor(const std::vector<ChunkCache>& cache, int layer, bool video, bool key) {
    std::vector<const Tensor*> parts;
    for (const auto& chunk : cache) {
        const auto& pair = video ? chunk[layer].video : chunk[layer].audio;
        parts.push_back(key ? &pair.key : &pair.value);
    }
    return backbone::join_heads(parts);
}

struct Layer {
    ProjectionBranch video, audio, caption;
    Tensor identity;
    bool split_kv, aligned_math;

    Layer(h3::SafetensorsLoader& checkpoint, const std::string& prefix, const Tensor& time, bool last, int identities,
          bool split_kv, bool aligned_math, ProjectionCache cache, bool cached = false)
        : video(checkpoint, prefix, "x", time, true, cache, aligned_math, cached),
          audio(checkpoint, prefix, "a", cached ? Tensor{} : time.slice_first_dim(0, 1), !last,
                (cache == ProjectionCache::mxfp8 || cache == ProjectionCache::nvfp4) ? cache : ProjectionCache::packed,
                aligned_math, cached),
          caption(checkpoint, prefix, "c", cached ? Tensor{} : time.slice_first_dim(0, 1), !last,
                  cache == ProjectionCache::nvfp4 ? ProjectionCache::nvfp4 : ProjectionCache::packed,
                  aligned_math, cached),
          identity(weight(checkpoint, prefix + ".self_attention.r_embed.weight", {identities, head_dim})),
          split_kv(split_kv), aligned_math(aligned_math) {}

    void export_cached(const std::string& prefix, std::vector<std::pair<std::string, Tensor>>& out) const {
        video.export_cached(prefix, "x", out);
        audio.export_cached(prefix, "a", out);
        caption.export_cached(prefix, "c", out);
        out.emplace_back(prefix + ".self_attention.r_embed.weight", identity);
    }

    KV prepare_caption(Tensor& text) const {
        auto qkv = caption.prepare(text);
        if (caption.project) text = caption.update(text, attend(qkv.query, {&qkv.kv.key}, {&qkv.kv.value}, split_kv, aligned_math));
        return qkv.kv;
    }

    Conditions prepare(const KV& text, Tensor& sound, Tensor& refs, Tensor& ctx, const std::vector<ChunkCache>& cache,
                       int layer, const Rope& audio_rope, const Rope& audio_history, const Rope* video_history,
                       const Rope& reference_rope, const Rope& video_pos, KV& saved_audio, int cur_tokens) const {
        auto aqkv = audio.prepare(sound);
        Conditions conditions{text, {backbone::rotate(aqkv.kv.key, audio_rope), aqkv.kv.value}, {}, {}, {}, {}, 0};
        saved_audio = aqkv.kv;

        if (video_history && !cache.empty()) conditions.history = {
            backbone::rotate(history_tensor(cache, layer, true, true), *video_history, identity),
            history_tensor(cache, layer, true, false)};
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
            sound = audio.update(sound, attend(backbone::rotate(aqkv.query, audio_rope), keys, values, split_kv, aligned_math));
        }

        if (refs.data()) {
            auto rqkv = video.prepare(refs);
            conditions.references = {backbone::rotate(rqkv.kv.key, reference_rope, identity), rqkv.kv.value};
            if (audio.project) refs = video.update(refs, attend(backbone::rotate(rqkv.query, reference_rope, identity),
                                                               {&conditions.references.key}, {&conditions.references.value}, split_kv, aligned_math));
        }
        if (ctx.data()) {
            auto cqkv = video.prepare(ctx);
            auto cq = backbone::rotate_segment(backbone::rotate(cqkv.query, video_pos), 1, identity);
            auto ck = backbone::rotate_segment(backbone::rotate(cqkv.kv.key, video_pos), 1, identity);
            conditions.context = {std::move(ck), std::move(cqkv.kv.value)};
            if (audio.project) ctx = video.update(ctx, attend(cq, {&conditions.context.key}, {&conditions.context.value},
                                                              split_kv, aligned_math));
        }
        // The packed static KV buffer is only consumed by the non-aligned fast path in
        // forward(); building it here also clears the individual condition KVs, so doing
        // it under aligned math would leave forward()'s fallback catting empty CPU tensors.
        if (!aligned_math && (cache.empty() || conditions.history.key.data())) {
            std::vector<const Tensor*> sk, sv;
            if (conditions.references.key.data()) {
                sk.push_back(&conditions.references.key);
                sv.push_back(&conditions.references.value);
            }
            if (conditions.context.key.data()) {
                sk.push_back(&conditions.context.key);
                sv.push_back(&conditions.context.value);
            }
            if (conditions.history.key.data()) {
                sk.push_back(&conditions.history.key);
                sv.push_back(&conditions.history.value);
            }
            sk.push_back(&conditions.audio.key);
            sv.push_back(&conditions.audio.value);
            sk.push_back(&conditions.caption.key);
            sv.push_back(&conditions.caption.value);
            int64_t static_len = 0;
            for (const auto* part : sk) static_len += part->size(1);
            const int heads = sk.front()->size(0);
            const int64_t total_len = static_len + cur_tokens;
            Tensor buf_k({heads, total_len, head_dim}, DataType::BF16, Backend::CUDA);
            Tensor buf_v({heads, total_len, head_dim}, DataType::BF16, Backend::CUDA);
            const size_t pitch = size_t(total_len) * head_dim * 2;
            size_t off = 0;
            for (size_t i = 0; i < sk.size(); ++i) {
                const size_t bytes = size_t(sk[i]->size(1)) * head_dim * 2;
                check(cudaMemcpy2DAsync(static_cast<char*>(buf_k.data()) + off, pitch, sk[i]->data(), bytes,
                                        bytes, heads, cudaMemcpyDeviceToDevice));
                check(cudaMemcpy2DAsync(static_cast<char*>(buf_v.data()) + off, pitch, sv[i]->data(), bytes,
                                        bytes, heads, cudaMemcpyDeviceToDevice));
                off += bytes;
            }
            conditions.static_kv = {std::move(buf_k), std::move(buf_v)};
            conditions.static_len = static_cast<int>(static_len);
            conditions.references = {};
            conditions.context = {};
            conditions.history = {};
            conditions.audio = {};
            conditions.caption = {};
        }
        return conditions;
    }

    Tensor forward(const Tensor& tokens, int step, Conditions& conditions, const std::vector<ChunkCache>& cache,
                   int layer, const Rope& positions, const Rope& history, KV* saved, bool need_output,
                   Tensor* def_proj = nullptr, Tensor* def_res = nullptr, const Tensor* prev_mod3 = nullptr,
                   bool defer_next = false) const {
        if (!aligned_math && conditions.static_kv.key.data() && need_output) {
            Tensor cur_tokens = tokens;
            Tensor packed;
            if (def_proj && def_proj->data() && def_res && prev_mod3 && video.qkv.is_mxfp8()) {
                std::tie(cur_tokens, packed) = video.qkv.forward_rms_residual(
                    *def_proj, *def_res, *prev_mod3, video.params.slice_first_dim(step * 4, 1));
                *def_proj = {};
                *def_res = {};
            } else {
                packed = video.project_qkv(cur_tokens, step);
            }
            auto query = backbone::unpack_rotate_qkv_into(
                packed, video.qnorm, video.knorm, positions, identity,
                conditions.static_kv.key, conditions.static_kv.value, conditions.static_len, saved);
            auto attended = attend_kv(query, conditions.static_kv.key, conditions.static_kv.value, split_kv);
            if (defer_next && def_proj && def_res && video.fc1 && video.fc1->is_mxfp8()) {
                return video.update(cur_tokens, attended, step, def_proj, def_res);
            }
            return video.update(cur_tokens, attended, step);
        }
        Tensor cur_tokens = tokens;
        if (def_proj && def_proj->data() && def_res && prev_mod3) {
            cur_tokens = scaled_rms(*def_proj, *prev_mod3, aligned_math, *def_res);
            *def_proj = {};
            *def_res = {};
        }
        auto qkv = video.prepare(cur_tokens, step);
        if (saved) *saved = qkv.kv;
        if (!need_output) return {};
        const auto query = backbone::rotate(qkv.query, positions, identity);
        const auto key = backbone::rotate(qkv.kv.key, positions, identity);
        std::vector<const Tensor*> keys, values;
        if (conditions.references.key.data()) {
            keys.push_back(&conditions.references.key);
            values.push_back(&conditions.references.value);
        }
        if (conditions.context.key.data()) {
            keys.push_back(&conditions.context.key);
            values.push_back(&conditions.context.value);
        }
        auto history_kv = conditions.history;
        if (!cache.empty()) {
            if (!history_kv.key.data()) history_kv = {
                backbone::rotate(history_tensor(cache, layer, true, true), history, identity),
                history_tensor(cache, layer, true, false)};
            keys.push_back(&history_kv.key);
            values.push_back(&history_kv.value);
        }
        keys.insert(keys.end(), {&key, &conditions.audio.key, &conditions.caption.key});
        values.insert(values.end(), {&qkv.kv.value, &conditions.audio.value, &conditions.caption.value});
        return video.update(cur_tokens, attend(query, keys, values, split_kv, aligned_math), step);
    }
};
}

struct AvatarBackbone::Impl {
    std::vector<int> devices;
    int home_device = 0;
    Embedding video, audio;
    Linear caption, final;
    Tensor final_scale, prompt;
    std::vector<Layer> layers;
    std::vector<int> layer_device;
    std::vector<ChunkCache> cache;
    std::vector<KV> caption_cache;
    bool aligned_math;
    float inverse_interpolation;
    size_t chunk_index = 0;
    int height = 0, width = 0;

    static int init_home_device(const std::vector<int>& devs) {
        check(cudaSetDevice(devs.front()));
        return devs.front();
    }

    Impl(h3::SafetensorsLoader& checkpoint, const nlohmann::json& config, bool split_kv, bool aligned_math,
         ProjectionCache projection_cache, bool cached = false)
        : devices(choose_backbone_devices()), home_device(init_home_device(devices)),
          video(checkpoint, "patch_embed", video_channels), audio(checkpoint, "a_embed", audio_width),
          caption(checkpoint, "c_embed.y_proj", caption_width, hidden_size),
          final(checkpoint, "final_layer.linear", hidden_size, video_channels), aligned_math(aligned_math),
          inverse_interpolation(1.0 / config.at("rope_interpolate_factor").get<double>()) {
        const auto time = cached ? Tensor{} : time_features(checkpoint, true);
        final_scale = cached ? checkpoint.get_tensor_cuda("__cache__.final_scale")
                             : modifiers(checkpoint, "final_layer.adaln_modulation.1", time, false);
        layers.reserve(depth);
        layer_device.resize(depth, home_device);
        const int num_devs = static_cast<int>(devices.size());
        for (int index = 0; index < depth; ++index) {
            const int dev = devices[(index * num_devs) / depth];
            layer_device[index] = dev;
            check(cudaSetDevice(dev));
            const auto layer_time = (!cached && time.backend() == Backend::CUDA) ? time.to_device(dev) : time;
            layers.emplace_back(checkpoint, "vidu_blocks." + std::to_string(index), layer_time, index == depth - 1,
                                config.at("reference_embeddings").get<int>(), split_kv, aligned_math,
                                projection_cache, cached);
        }
        check(cudaSetDevice(home_device));
    }

    void export_cached(std::vector<std::pair<std::string, Tensor>>& out) const {
        out.emplace_back("patch_embed.0.weight", video.linear.matrix);
        out.emplace_back("patch_embed.0.bias", video.linear.bias);
        out.emplace_back("patch_embed.1.weight", video.norm);
        out.emplace_back("a_embed.0.weight", audio.linear.matrix);
        out.emplace_back("a_embed.0.bias", audio.linear.bias);
        out.emplace_back("a_embed.1.weight", audio.norm);
        out.emplace_back("c_embed.y_proj.weight", caption.matrix);
        out.emplace_back("c_embed.y_proj.bias", caption.bias);
        out.emplace_back("final_layer.linear.weight", final.matrix);
        out.emplace_back("final_layer.linear.bias", final.bias);
        out.emplace_back("__cache__.final_scale", final_scale);
        for (int index = 0; index < depth; ++index) {
            layers[index].export_cached("vidu_blocks." + std::to_string(index), out);
        }
    }
};

namespace {
const char* cache_mode_name(ProjectionCache cache) {
    switch (cache) {
        case ProjectionCache::packed: return "packed";
        case ProjectionCache::bf16: return "bf16";
        case ProjectionCache::mxfp8: return "mxfp8";
        case ProjectionCache::nvfp4: return "nvfp4";
    }
    return "packed";
}
}

AvatarBackbone::AvatarBackbone(const std::filesystem::path& checkpoint_path, bool split_kv, bool aligned_math, ProjectionCache projection_cache) {
#ifndef LOCRAFT_VIDU_USE_ATEN
    if (aligned_math) throw std::invalid_argument("Aligned Vidu backbone requires the LibTorch build");
#endif
    auto config_path = checkpoint_path;
    std::ifstream file(config_path.replace_extension(".json"));
    const auto config = nlohmann::json::parse(file);
    if (config.at("task") != "avatar" || config.at("gemm_backend") != "int4" || config.at("num_layers") != depth ||
        config.at("hidden_size") != hidden_size || config.at("num_attention_heads") != hidden_size / head_dim ||
        config.at("video_channels") != video_channels || config.at("text_dim") != caption_width ||
        config.at("dac_channels") != 64 || config.at("speech_channels") != 768 || config.at("caption_length") != 4096 ||
        config.at("ffn_hidden_size") != ffn_width ||
        config.at("reference_embeddings").get<int>() < 4 || !std::isfinite(config.at("rope_interpolate_factor").get<double>()) ||
        config.at("rope_interpolate_factor") <= 0)
        throw std::runtime_error("Unsupported Vidu Avatar Mini backbone configuration");

    if (projection_cache == ProjectionCache::nvfp4) {
        const auto prebuilt = checkpoint_path.parent_path() / "vidu_s3_avatar_mini_backbone_nvfp4.safetensors";
        if (std::filesystem::is_regular_file(prebuilt)) {
            h3::SafetensorsLoader cached_ckpt;
            if (cached_ckpt.load(prebuilt.string())) {
                cached_ckpt.enable_mmap_cuda();
                impl_ = std::make_unique<Impl>(cached_ckpt, config, split_kv, aligned_math, projection_cache, true);
                return;
            }
        }
    }

    int dev = 0, major = 8, minor = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    }
    const std::string tag = std::string("bb_") + cache_mode_name(projection_cache) +
                            "_sm" + std::to_string(major) + std::to_string(minor);
    const auto cache_file = weight_cache_path(checkpoint_path, tag);
    if (!cache_file.empty() && std::filesystem::is_regular_file(cache_file)) {
        try {
            h3::SafetensorsLoader cached_ckpt;
            if (cached_ckpt.load(cache_file.string())) {
                cached_ckpt.enable_mmap_cuda();
                impl_ = std::make_unique<Impl>(cached_ckpt, config, split_kv, aligned_math, projection_cache, true);
                return;
            }
        } catch (...) {
            impl_.reset();
        }
    }

    h3::SafetensorsLoader checkpoint;
    if (!checkpoint.load(checkpoint_path.string())) throw std::runtime_error("Cannot load Vidu backbone checkpoint");
    checkpoint.enable_mmap_cuda();
    impl_ = std::make_unique<Impl>(checkpoint, config, split_kv, aligned_math, projection_cache, false);
    if (!cache_file.empty()) {
        std::vector<std::pair<std::string, Tensor>> tensors;
        impl_->export_cached(tensors);
        save_weight_cache(cache_file, tensors);
    }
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
                             const std::vector<Tensor>& references, int height, int width, bool prefill,
                             const Tensor& context) {
    auto& model = *impl_;
    const int frames = prefill ? 1 : 3;
    const int samples = prefill ? 8 : 25;
    if (prefill != (model.chunk_index == 0) || height < 1 || width < 1 || int64_t(height) * width > 4096 ||
        (!prefill && (height != model.height || width != model.width)) ||
        !valid(video, {int64_t(frames) * height * width, video_channels}, DataType::FP32) ||
        !valid(audio, {samples, audio_width}) || references.size() > 3)
        throw std::invalid_argument("Invalid Vidu backbone chunk or prefill state");
    if (context.data() && (prefill || !valid(context, {1, video_channels, frames, height, width}, DataType::FP32)))
        throw std::invalid_argument("Invalid Vidu backbone context video latent");
    if (caption.data() && (caption.ndim() != 2 || caption.size(0) < 1 || caption.size(0) > 4096 ||
                           !valid(caption, {caption.size(0), caption_width})))
        throw std::invalid_argument("Invalid Vidu backbone caption");
    const auto prompt = caption.data() ? caption : model.prompt;
    if (!prompt.data()) throw std::invalid_argument("Vidu Avatar Mini prefill requires a caption");

    int history_frames = 0, history_samples = 0;
    for (const auto& chunk : model.cache) {
        history_frames += chunk.front().video.key.size(1) / (height * width);
        history_samples += chunk.front().audio.key.size(1);
    }
    const int home = model.home_device;
    check(cudaSetDevice(home));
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
        const int ref_height = reference.size(3), ref_width = reference.size(4);
        reference_grids.push_back({1, ref_height, ref_width});
        reference_tokens += ref_height * ref_width;
    }
    const auto reference_rope = reference_tokens ? backbone::video_rope(reference_grids, 0, true) : Rope{};
    Tensor refs;
    if (reference_tokens) {
        Tensor input({reference_tokens, video_channels}, DataType::BF16, Backend::CUDA);
        int offset = 0;
        for (const auto& reference : references) {
            const auto tokens = kernels::tokens(reference);
            auto destination = input.slice_first_dim(offset, tokens.size(0));
            check(cudaMemcpyAsync(destination.data(), tokens.data(), tokens.size_bytes(), cudaMemcpyDeviceToDevice));
            offset += tokens.size(0);
        }
        refs = model.video.forward(input, model.aligned_math);
    }
    Tensor ctx;
    if (context.data()) {
        ctx = model.video.forward(kernels::tokens(context), model.aligned_math);
    }
    check(cudaSetDevice(home));
    if (caption.data() || model.caption_cache.empty()) {
        auto text = model.caption.forward(prompt, model.aligned_math);
        model.caption_cache.clear();
        model.caption_cache.reserve(depth);
        for (int index = 0; index < depth; ++index) {
            const int dev = model.layer_device[index];
            check(cudaSetDevice(dev));
            if (text.device() != dev) text = text.to_device(dev);
            model.caption_cache.push_back(model.layers[index].prepare_caption(text));
        }
        check(cudaSetDevice(home));
    }
    std::unordered_map<int, Rope> positions_dev, history_dev, audio_pos_dev, audio_hist_dev, ref_rope_dev;
    for (int dev : model.devices) {
        positions_dev.emplace(dev, rope_to_device(positions, dev));
        history_dev.emplace(dev, rope_to_device(history, dev));
        audio_pos_dev.emplace(dev, rope_to_device(audio_positions, dev));
        audio_hist_dev.emplace(dev, rope_to_device(audio_history, dev));
        ref_rope_dev.emplace(dev, rope_to_device(reference_rope, dev));
    }
    auto sound = model.audio.forward(audio, model.aligned_math);
    std::vector<Conditions> conditions;
    ChunkCache current(depth);
    conditions.reserve(depth);
    for (int index = 0; index < depth; ++index) {
        const int dev = model.layer_device[index];
        check(cudaSetDevice(dev));
        if (sound.device() != dev) sound = sound.to_device(dev);
        if (refs.data() && refs.device() != dev) refs = refs.to_device(dev);
        if (ctx.data() && ctx.device() != dev) ctx = ctx.to_device(dev);
        const auto* cached_hist_dev = cached_history ? &history_dev.at(dev) : nullptr;
        conditions.push_back(model.layers[index].prepare(model.caption_cache[index], sound, refs, ctx, model.cache,
                                                         index, audio_pos_dev.at(dev), audio_hist_dev.at(dev),
                                                         cached_hist_dev, ref_rope_dev.at(dev), positions_dev.at(dev),
                                                         current[index].audio, frames * height * width));
    }
    check(cudaSetDevice(home));
    const auto forward = [&](const Tensor& state, int step, bool write) {
        check(cudaSetDevice(home));
        auto value = model.video.forward(state, model.aligned_math);
        Tensor def_proj, def_res;
        for (int index = 0; index < depth; ++index) {
            const int dev = model.layer_device[index];
            check(cudaSetDevice(dev));
            if (value.device() != dev) value = value.to_device(dev);
            const bool need_out = (step != 0 || index + 1 < depth);
            const bool defer_next = (index + 1 < depth) && (model.layer_device[index + 1] == dev) &&
                                    conditions[index + 1].static_kv.key.data() != nullptr && (step != 0 || index + 2 < depth);
            Tensor prev_mod3;
            if (index > 0 && def_proj.data()) {
                prev_mod3 = model.layers[index - 1].video.params.slice_first_dim(step * 4 + 3, 1);
            }
            value = model.layers[index].forward(value, step, conditions[index], model.cache, index,
                                                positions_dev.at(dev), history_dev.at(dev),
                                                write ? &current[index].video : nullptr, need_out,
                                                &def_proj, &def_res, prev_mod3.data() ? &prev_mod3 : nullptr, defer_next);
        }
        check(cudaSetDevice(home));
        if (step == 0) return Tensor{};
        if (value.device() != home) value = value.to_device(home);
        return model.final.forward(scaled_rms(value, model.final_scale.slice_first_dim(step, 1), model.aligned_math), model.aligned_math);
    };
    Tensor state(video.shape(), video.dtype(), video.backend());
    check(cudaMemcpyAsync(state.data(), video.data(), video.size_bytes(), cudaMemcpyDeviceToDevice));
    if (prefill) {
        forward(kernels::to_bf16(state), 0, true);
    } else {
        const bool clean_sink = model.chunk_index < sink_chunks;
        for (int step = schedule.size() - 1; step > 0; --step) {
            const auto velocity = forward(kernels::to_bf16(state), step, step == 1 && !clean_sink);
            backbone::euler(state, velocity, schedule[step - 1] - schedule[step]);
        }
        if (clean_sink) forward(kernels::to_bf16(state), 0, true);
    }
    auto result = kernels::latent(kernels::to_bf16(state), {1, video_channels, frames, height, width});
    model.cache.push_back(std::move(current));
    if (model.cache.size() > sink_chunks + window_chunks) model.cache.erase(model.cache.begin() + sink_chunks);
    model.prompt = prompt;
    model.height = height;
    model.width = width;
    ++model.chunk_index;
    return result;
}
}
