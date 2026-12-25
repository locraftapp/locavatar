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
constexpr int caption_width = 3584, ffn_width = 10880;
constexpr int sink_chunks = 1, window_chunks = 6;
constexpr std::array<float, 3> schedule{0.f, 0.75f, 1.f};

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

bool valid(const Tensor& tensor, const std::vector<int64_t>& shape, DataType type = DataType::BF16) {
    return tensor.data() && tensor.backend() == Backend::CUDA && tensor.dtype() == type &&
           tensor.is_contiguous() && tensor.shape() == shape;
}

Tensor weight(h3::SafetensorsLoader& checkpoint, const std::string& name, const std::vector<int64_t>& shape) {
    if (checkpoint.tensor_dtype(name) != DataType::BF16 || checkpoint.tensor_shape(name) != shape)
        throw std::runtime_error("Invalid Editing Mini backbone weight: " + name);
    return checkpoint.get_tensor_cuda(name);
}

struct Linear {
    Tensor matrix, bias;
    Linear(h3::SafetensorsLoader& checkpoint, const std::string& name, int input, int output)
        : matrix(weight(checkpoint, name + ".weight", {output, input})),
          bias(weight(checkpoint, name + ".bias", {output})) {}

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
        : linear(checkpoint, name + ".0", input, hidden_size),
          norm(weight(checkpoint, name + ".1.weight", {hidden_size})) {}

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

// Note: Editing AdaLN uses fp32_silu=False (unlike Avatar which uses fp32_silu=True)
// dense.py:248: AdaLN(hidden, fp32_silu=avatar, dtype=dtype)
Tensor time_features_editing(h3::SafetensorsLoader& checkpoint) {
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

Tensor modifiers_editing(h3::SafetensorsLoader& checkpoint, const std::string& name, const Tensor& time, bool gated) {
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
    if (aligned_math) return backbone_aten::attend(query, keys, values);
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

struct EditBranch {
    PackedProjection qkv;
    Tensor qnorm, knorm, params;
    std::unique_ptr<PackedProjection> project, fc1, fc2;
    bool aligned_math;

    EditBranch(h3::SafetensorsLoader& checkpoint, const std::string& prefix, const std::string& name,
               const Tensor& time, bool active, ProjectionCache cache, bool aligned_math)
        : qkv(checkpoint, prefix + ".self_attention." + name + "_qkv", cache),
          aligned_math(aligned_math) {
        const auto norm = prefix + ".self_attention." + (name == "x" ? "" : name + "_");
        qnorm = weight(checkpoint, norm + "q_layernorm.weight", {head_dim});
        knorm = weight(checkpoint, norm + "k_layernorm.weight", {head_dim});
        params = modifiers_editing(checkpoint, prefix + "." + name + "_adamod.modulate_proj", time, true);
        if (active) {
            project = std::make_unique<PackedProjection>(checkpoint, prefix + ".self_attention." + name + "_proj", cache);
            fc1 = std::make_unique<PackedProjection>(checkpoint, prefix + "." + name + "_mlp.linear_fc1", cache);
            fc2 = std::make_unique<PackedProjection>(checkpoint, prefix + "." + name + "_mlp.linear_fc2", cache);
        }
        const auto matches = [](const PackedProjection& p, int input, int output) {
            return p.input_width() == input && p.output_width() == output;
        };
        if (!matches(qkv, hidden_size, 3 * hidden_size) ||
            (active && (!matches(*project, hidden_size, hidden_size) ||
                        !matches(*fc1, hidden_size, 2 * ffn_width) ||
                        !matches(*fc2, ffn_width, hidden_size))))
            throw std::runtime_error("Invalid Vidu Editing backbone projection dimensions: " + prefix + "." + name);
    }

    QKV prepare(const Tensor& input, int step = 0) const {
        const auto scale = params.slice_first_dim(step * 4, 1);
        auto packed = qkv.forward(scaled_rms(input, scale, aligned_math), aligned_math);
#ifdef LOCRAFT_VIDU_USE_ATEN
        if (aligned_math) return backbone_aten::unpack_qkv(packed, qnorm, knorm);
#endif
        return backbone::unpack_qkv(packed, qnorm, knorm);
    }

    Tensor update(const Tensor& input, const Tensor& attended, int step = 0) const {
        auto residual = scaled_rms(project->forward(attended, aligned_math), params.slice_first_dim(step * 4 + 1, 1),
                                   aligned_math, input);
        auto expanded = fc1->forward(scaled_rms(residual, params.slice_first_dim(step * 4 + 2, 1), aligned_math),
                                     aligned_math);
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
        return scaled_rms(projected, params.slice_first_dim(step * 4 + 3, 1), aligned_math, residual);
    }
};

struct StaticCond { KV reference, caption; };

struct EditLayer {
    EditBranch video, caption;
    bool split_kv, aligned_math;

    EditLayer(h3::SafetensorsLoader& checkpoint, const std::string& prefix, const Tensor& time, bool last,
              bool split_kv, bool aligned_math, ProjectionCache cache)
        : video(checkpoint, prefix, "x", time, true, cache, aligned_math),
          caption(checkpoint, prefix, "c", time.slice_first_dim(0, 1), !last,
                  cache == ProjectionCache::nvfp4 ? ProjectionCache::nvfp4 : ProjectionCache::packed, aligned_math),
          split_kv(split_kv), aligned_math(aligned_math) {}

    StaticCond prefill(Tensor& reference, Tensor& text, const Rope& ref_rope, const Rope& ref_segment) const {
        auto rqkv = video.prepare(reference, 0);
        auto rq = backbone::rotate_low_precision(backbone::rotate(rqkv.query, ref_rope), ref_segment);
        auto rk = backbone::rotate_low_precision(backbone::rotate(rqkv.kv.key, ref_rope), ref_segment);
        auto cqkv = caption.prepare(text, 0);

        auto ref_att = attend(rq, {&rk, &cqkv.kv.key}, {&rqkv.kv.value, &cqkv.kv.value}, split_kv, aligned_math);
        reference = video.update(reference, ref_att, 0);

        if (caption.project) {
            auto cap_att = attend(cqkv.query, {&cqkv.kv.key}, {&cqkv.kv.value}, split_kv, aligned_math);
            text = caption.update(text, cap_att, 0);
        }
        return {{std::move(rk), std::move(rqkv.kv.value)}, std::move(cqkv.kv)};
    }

    KV forward_step(Tensor& target, Tensor& source, int step, const StaticCond& cond,
                    const std::vector<std::vector<KV>>& cache, int layer, int sink_count,
                    const Rope& pos_video, const Rope& pos_history, const Rope& src_segment,
                    bool cache_sink, bool write) const {
        auto xqkv = video.prepare(target, step);
        KV raw_video = xqkv.kv;
        auto xq = backbone::rotate(xqkv.query, pos_video);
        auto xk = backbone::rotate(xqkv.kv.key, pos_video);

        auto nqkv = video.prepare(source, 0);
        auto nq = backbone::rotate_low_precision(backbone::rotate(nqkv.query, pos_video), src_segment);
        auto nk = backbone::rotate_low_precision(backbone::rotate(nqkv.kv.key, pos_video), src_segment);

        std::vector<const Tensor*> keys, values;
        Tensor win_k_rot, win_v_cat;
        if (!cache.empty()) {
            for (int c = 0; c < sink_count; ++c) {
                keys.push_back(&cache[c][layer].key);
                values.push_back(&cache[c][layer].value);
            }
            if (static_cast<int>(cache.size()) > sink_count) {
                std::vector<const Tensor*> wk, wv;
                for (size_t c = sink_count; c < cache.size(); ++c) {
                    wk.push_back(&cache[c][layer].key);
                    wv.push_back(&cache[c][layer].value);
                }
                win_k_rot = backbone::rotate(backbone::join_heads(wk), pos_history);
                win_v_cat = backbone::join_heads(wv);
                keys.push_back(&win_k_rot);
                values.push_back(&win_v_cat);
            }
        }
        keys.push_back(&cond.reference.key);
        keys.push_back(&cond.caption.key);
        keys.push_back(&xk);
        keys.push_back(&nk);
        values.push_back(&cond.reference.value);
        values.push_back(&cond.caption.value);
        values.push_back(&xqkv.kv.value);
        values.push_back(&nqkv.kv.value);

        auto target_att = attend(xq, keys, values, split_kv, aligned_math);
        auto source_att = attend(nq, {&nk}, {&nqkv.kv.value}, split_kv, aligned_math);

        target = video.update(target, target_att, step);
        source = video.update(source, source_att, 0);

        if (!write) return {};
        return cache_sink ? KV{std::move(xk), std::move(xqkv.kv.value)} : std::move(raw_video);
    }
};
} // namespace

struct EditingBackbone::Impl {
    Embedding video;
    Linear caption, final;
    Tensor final_scale;
    std::vector<EditLayer> layers;
    std::vector<StaticCond> static_conditions;
    std::vector<std::vector<KV>> cache;
    Rope ref_segment, src_segment;
    bool aligned_math = false;
    size_t chunk_index = 0;
    int height = 0, width = 0;

    Impl(h3::SafetensorsLoader& checkpoint, bool split_kv, bool aligned_math, ProjectionCache projection_cache)
        : video(checkpoint, "patch_embed", video_channels),
          caption(checkpoint, "c_embed.y_proj", caption_width, hidden_size),
          final(checkpoint, "final_layer.linear", hidden_size, video_channels),
          ref_segment(backbone::segment_rope(2)),
          src_segment(backbone::segment_rope(1)),
          aligned_math(aligned_math) {
        const auto time = time_features_editing(checkpoint);
        final_scale = modifiers_editing(checkpoint, "final_layer.adaln_modulation.1", time, false);
        layers.reserve(depth);
        for (int index = 0; index < depth; ++index) {
            layers.emplace_back(checkpoint, "vidu_blocks." + std::to_string(index), time, index == depth - 1,
                                split_kv, aligned_math, projection_cache);
        }
    }
};

EditingBackbone::EditingBackbone(const std::filesystem::path& checkpoint_path, bool split_kv, bool aligned_math,
                                 ProjectionCache cache) {
    auto config_path = checkpoint_path;
    std::ifstream file(config_path.replace_extension(".json"));
    const auto config = nlohmann::json::parse(file);
    const std::string gemm = config.at("gemm_backend").get<std::string>();
    if (config.at("task") != "editing" || (gemm != "int4" && gemm != "int8") ||
        config.at("num_layers") != depth || config.at("hidden_size") != hidden_size ||
        config.at("num_attention_heads") != hidden_size / head_dim ||
        config.at("video_channels") != video_channels || config.at("text_dim") != caption_width ||
        config.at("ffn_hidden_size") != ffn_width)
        throw std::runtime_error("Unsupported Vidu Editing Mini backbone configuration");

    h3::SafetensorsLoader checkpoint;
    if (!checkpoint.load(checkpoint_path.string()))
        throw std::runtime_error("Cannot load Vidu Editing backbone checkpoint");
    checkpoint.enable_mmap_cuda();
    impl_ = std::make_unique<Impl>(checkpoint, split_kv, aligned_math, cache);
}

EditingBackbone::~EditingBackbone() = default;

void EditingBackbone::reset() {
    impl_->static_conditions.clear();
    impl_->cache.clear();
    impl_->chunk_index = 0;
    impl_->height = impl_->width = 0;
}

void EditingBackbone::prefill(const std::vector<Tensor>& references, const Tensor& caption) {
    auto& model = *impl_;
    if (references.empty() || references.size() > 2)
        throw std::invalid_argument("Editing backbone prefill requires 1 or 2 reference latents");
    if (!caption.data() || caption.ndim() != 2 || caption.size(0) < 1 || caption.size(0) > 4096 ||
        !valid(caption, {caption.size(0), caption_width}))
        throw std::invalid_argument("Invalid Editing backbone caption");

    reset();
    int ref_tokens = 0;
    std::vector<Grid> ref_grids;
    for (const auto& ref : references) {
        if (ref.ndim() != 5 || ref.size(0) != 1 || ref.size(1) != video_channels || ref.size(2) != 1 ||
            ref.size(3) < 1 || ref.size(4) < 1 || !valid(ref, ref.shape(), DataType::FP32))
            throw std::invalid_argument("Invalid Editing backbone reference latent");
        ref_grids.push_back({1, int(ref.size(3)), int(ref.size(4))});
        ref_tokens += int(ref.size(3) * ref.size(4));
    }
    const auto ref_rope = backbone::video_rope(ref_grids, 0, references.size() > 1);
    Tensor ref_in({ref_tokens, video_channels}, DataType::BF16, Backend::CUDA);
    int offset = 0;
    for (const auto& ref : references) {
        const auto toks = kernels::tokens(ref);
        auto dst = ref_in.slice_first_dim(offset, toks.size(0));
        check(cudaMemcpyAsync(dst.data(), toks.data(), toks.size_bytes(), cudaMemcpyDeviceToDevice));
        offset += int(toks.size(0));
    }
    auto reference = model.video.forward(ref_in, model.aligned_math);
    auto text = model.caption.forward(caption, model.aligned_math);

    model.static_conditions.reserve(depth);
    for (int i = 0; i < depth; ++i) {
        model.static_conditions.push_back(model.layers[i].prefill(reference, text, ref_rope, model.ref_segment));
    }
}

Tensor EditingBackbone::infer_chunk(const Tensor& noise_video, const Tensor& source_latent, int height, int width) {
    auto& model = *impl_;
    if (model.static_conditions.empty())
        throw std::runtime_error("EditingBackbone::infer_chunk called before prefill()");
    if (model.chunk_index > 0 && (height != model.height || width != model.width))
        throw std::invalid_argument("Editing source spatial size cannot change without reset()");
    const int64_t tokens = int64_t(height) * width;
    if (!valid(noise_video, {tokens, video_channels}, DataType::FP32) ||
        !valid(source_latent, {tokens, video_channels}, DataType::BF16))
        throw std::invalid_argument("Invalid EditingBackbone chunk tensor shapes");

    Tensor state({tokens, video_channels}, DataType::FP32, Backend::CUDA);
    check(cudaMemcpyAsync(state.data(), noise_video.data(), state.size_bytes(), cudaMemcpyDeviceToDevice));

    const int cache_len = static_cast<int>(model.cache.size());
    const int s_count = std::min(sink_chunks, cache_len);
    const auto pos_video = backbone::video_rope({{1, height, width}}, cache_len);
    const auto pos_history = (cache_len > s_count)
        ? backbone::video_rope({{cache_len - s_count, height, width}}, s_count)
        : Rope{};
    const bool cache_sink = model.chunk_index < static_cast<size_t>(sink_chunks);

    std::vector<KV> saved_chunk;
    for (int step = static_cast<int>(schedule.size()) - 1; step > 0; --step) {
        const float delta = schedule[step - 1] - schedule[step];
        const bool write = (step == 1);
        auto target = model.video.forward(kernels::to_bf16(state), model.aligned_math);
        auto source = model.video.forward(source_latent, model.aligned_math);
        if (write) saved_chunk.resize(depth);
        for (int i = 0; i < depth; ++i) {
            auto kv = model.layers[i].forward_step(
                target, source, step, model.static_conditions[i], model.cache, i, s_count,
                pos_video, pos_history, model.src_segment, cache_sink, write);
            if (write) saved_chunk[i] = std::move(kv);
        }
        auto vel = model.final.forward(
            scaled_rms(target, model.final_scale.slice_first_dim(step, 1), model.aligned_math), model.aligned_math);
        backbone::euler_fp32(state, vel, delta);
    }

    model.cache.push_back(std::move(saved_chunk));
    if (model.cache.size() > static_cast<size_t>(sink_chunks + window_chunks)) {
        model.cache.erase(model.cache.begin() + sink_chunks);
    }
    model.chunk_index += 1;
    model.height = height;
    model.width = width;
    return kernels::latent(kernels::to_bf16(state), {1, video_channels, 1, height, width});
}

} // namespace vidu
