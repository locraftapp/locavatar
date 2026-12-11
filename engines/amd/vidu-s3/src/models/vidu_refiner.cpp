#include "models/vidu_avatar.h"
#include "core/hip_runtime_ctx.h"
#include "core/sha256.h"
#include "hip/hip_ops.h"

#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace vidu {
using h3::Backend;
using h3::DataType;

namespace {

bool valid_fp32(const Tensor& value) {
    return value.backend() == Backend::HIP && value.dtype() == DataType::FP32 &&
           value.defined() && value.numel() > 0;
}

inline void check_hip(hipError_t status) {
    h3::hip_check(status, "AvatarRefiner");
}

void copy_rows(Tensor& output, int64_t output_offset, int64_t output_pitch,
               const Tensor& input, int64_t input_offset, int64_t input_pitch, int64_t columns, int64_t rows) {
    check_hip(hipMemcpy2DAsync(
        static_cast<float*>(output.data()) + output_offset, static_cast<size_t>(output_pitch) * sizeof(float),
        static_cast<const float*>(input.data()) + input_offset, static_cast<size_t>(input_pitch) * sizeof(float),
        static_cast<size_t>(columns) * sizeof(float), static_cast<size_t>(rows),
        hipMemcpyDeviceToDevice, nullptr));
}

uint64_t frame_seed(int64_t seed, int64_t frame) {
    const auto key = "astra-windowed-refiner-v1:" + std::to_string(seed) + ":" + std::to_string(frame);
    const auto digest = Sha256::hash(key.data(), key.size());
    uint64_t result = 0;
    for (size_t index = 0; index < sizeof(result); ++index) result |= uint64_t(digest[index]) << (8 * index);
    return result & INT64_MAX;
}

Tensor weight(h3::SafetensorsLoader& checkpoint, const std::string& key, const std::vector<int64_t>& shape,
              bool transient = false) {
    if (checkpoint.tensor_dtype(key) != DataType::BF16 || checkpoint.tensor_shape(key) != shape)
        throw std::runtime_error("Invalid Vidu Refiner weight: " + key);
    return checkpoint.get_tensor_hip(key, transient);
}

struct Linear {
    Tensor matrix, bias;
    Linear(h3::SafetensorsLoader& checkpoint, const std::string& prefix, int input, int output,
           bool transient = false)
        : matrix(weight(checkpoint, prefix + ".weight", {output, input}, transient)),
          bias(weight(checkpoint, prefix + ".bias", {output}, transient)) {}

    Tensor forward(const Tensor& input) const { return kernels::bf16_linear(input, matrix, bias); }
};

struct Embedding {
    Linear linear;
    Tensor scale;
    Embedding(h3::SafetensorsLoader& checkpoint, const std::string& prefix, int input, int hidden)
        : linear(checkpoint, prefix + ".0", input, hidden),
          scale(weight(checkpoint, prefix + ".1.weight", {hidden})) {}

    Tensor forward(const Tensor& input) const { return kernels::rms(linear.forward(input), scale); }
};

Tensor timestep(h3::SafetensorsLoader& checkpoint, int hidden) {
    Tensor features({2, 256}, DataType::BF16, Backend::CPU);
    auto* buffer = static_cast<uint16_t*>(features.data());
    for (int row = 0; row < 2; ++row) {
        for (int index = 0; index < 128; ++index) {
            const float angle = row * 500.f * std::exp(-std::log(10000.f) * index / 128.f);
            buffer[row * 256 + index] = h3::float_to_bf16(std::cos(angle));
            buffer[row * 256 + 128 + index] = h3::float_to_bf16(std::sin(angle));
        }
    }
    const Linear first(checkpoint, "timestep_embed.linear1", 256, hidden, true);
    const Linear second(checkpoint, "timestep_embed.linear2", hidden, hidden, true);
    return kernels::silu(second.forward(kernels::silu(first.forward(features.to_hip()))));
}

std::array<Tensor, 4> adaln(h3::SafetensorsLoader& checkpoint, const std::string& prefix,
                            const Tensor& embedding, int hidden) {
    const Linear linear(checkpoint, prefix, hidden, hidden * 4, true);
    const auto table = kernels::modulation(linear.forward(embedding), true);
    const auto bytes = size_t(hidden) * sizeof(float);
    std::array<Tensor, 4> output;
    for (int index = 0; index < 4; ++index) {
        output[index] = Tensor({embedding.size(0), hidden}, DataType::FP32, Backend::HIP);
        const auto* src = static_cast<const float*>(table.data()) + index * hidden;
        check_hip(hipMemcpy2DAsync(output[index].data(), bytes, src, bytes * 4, bytes,
                                   static_cast<size_t>(embedding.size(0)), hipMemcpyDeviceToDevice, nullptr));
    }
    return output;
}

struct RefinerBranch {
    PackedProjection qkv, project, fc1, fc2;
    Tensor qnorm, knorm;
    std::array<Tensor, 4> modulation;

    RefinerBranch(h3::SafetensorsLoader& checkpoint, const std::string& prefix, const std::string& modality,
                  const Tensor& embedding, int hidden, int ffn)
        : qkv(checkpoint, prefix + ".self_attention." + modality + "_qkv"),
          project(checkpoint, prefix + ".self_attention." + modality + "_proj"),
          fc1(checkpoint, prefix + "." + modality + "_mlp.linear_fc1"),
          fc2(checkpoint, prefix + "." + modality + "_mlp.linear_fc2"),
          qnorm(weight(checkpoint, prefix + ".self_attention." + (modality == "a" ? "a_" : "") + "q_layernorm.weight", {128})),
          knorm(weight(checkpoint, prefix + ".self_attention." + (modality == "a" ? "a_" : "") + "k_layernorm.weight", {128})),
          modulation(adaln(checkpoint, prefix + "." + modality + "_adamod.modulate_proj", embedding, hidden)) {
        if (qkv.is_int4() || project.is_int4() || fc1.is_int4() || fc2.is_int4() ||
            qkv.input_width() != hidden || qkv.output_width() != hidden * 3 || project.input_width() != hidden ||
            project.output_width() != hidden || fc1.input_width() != hidden || fc1.output_width() != ffn * 2 ||
            fc2.input_width() != ffn || fc2.output_width() != hidden)
            throw std::runtime_error("Invalid packed projection dimensions: " + prefix);
    }

    Tensor forward_mlp(const Tensor& residual, const Tensor& attention, int prefix) const {
        constexpr int64_t tile_rows = 4096;
        auto updated = kernels::rms(project.forward(attention), modulation[1], prefix, residual);
        const auto apply_mlp = [&](const Tensor& rows, int start) {
            const auto expanded = fc1.forward(kernels::rms(rows, modulation[2], prefix, {}, start));
            return kernels::rms(fc2.forward_swiglu(expanded), modulation[3], prefix, rows, start);
        };
        if (updated.size(0) <= tile_rows) return apply_mlp(updated, 0);
        Tensor result(updated.shape(), DataType::BF16, Backend::HIP);
        for (int64_t start = 0; start < updated.size(0); start += tile_rows) {
            const int64_t count = std::min(tile_rows, updated.size(0) - start);
            const auto part = apply_mlp(updated.slice_first_dim(start, count), static_cast<int>(start));
            auto target = result.slice_first_dim(start, count);
            check_hip(hipMemcpyAsync(target.data(), part.data(), part.size_bytes(), hipMemcpyDeviceToDevice, nullptr));
        }
        return result;
    }
};

struct RefinerBlock {
    RefinerBranch video, audio;

    RefinerBlock(h3::SafetensorsLoader& checkpoint, int index, const Tensor& embedding, int hidden, int ffn)
        : video(checkpoint, "vidu_blocks." + std::to_string(index), "x", embedding, hidden, ffn),
          audio(checkpoint, "vidu_blocks." + std::to_string(index), "a", embedding.slice_first_dim(0, 1), hidden, ffn) {}

    void forward(Tensor& visual, Tensor& sound, Tensor& query, Tensor& key, Tensor& value,
                 int prefix, const std::pair<Tensor, Tensor>& video_rope,
                 const std::pair<Tensor, Tensor>& audio_rope, bool update_audio) const {
        const int tokens = static_cast<int>(visual.size(0));
        {
            auto input = video.qkv.forward(kernels::rms(visual, video.modulation[0], prefix));
            kernels::refiner_qkv(input, video.qnorm, video.knorm, query, key, value, 0, video_rope);
        }
        {
            auto input = audio.qkv.forward(kernels::rms(sound, audio.modulation[0]));
            kernels::refiner_qkv(input, audio.qnorm, audio.knorm, query, key, value, tokens, audio_rope);
        }
        auto attention = h3::hip::sdpa_rect_bf16_to_tokens(query, key, value);
        visual = video.forward_mlp(visual, attention.slice_first_dim(0, tokens), prefix);
        if (update_audio) {
            sound = audio.forward_mlp(sound, attention.slice_first_dim(tokens, sound.size(0)), 0);
        }
    }
};

} // namespace

struct AvatarRefiner::Impl {
    int channels, dac_channels, heads;
    float inverse_interpolation;
    Embedding video, audio;
    Linear output;
    LatentUpscaler upscaler;
    Tensor final_scale;
    std::vector<RefinerBlock> blocks;
    Tensor previous_lr, dac_tail;
    int64_t next_start = 0;

    Impl(h3::SafetensorsLoader& checkpoint, const nlohmann::json& config)
        : channels(config.at("video_channels")),
          dac_channels(config.at("dac_channels")),
          heads(config.at("num_attention_heads")),
          inverse_interpolation(static_cast<float>(1.0 / config.at("rope_interpolate_factor").get<double>())),
          video(checkpoint, "patch_embed", channels, heads * 128),
          audio(checkpoint, "a_embed", dac_channels, heads * 128),
          output(checkpoint, "final_layer.linear", heads * 128, channels),
          upscaler(checkpoint, channels, config.at("upscaler_channels"), config.at("upscaler_blocks")) {
        auto embedding = timestep(checkpoint, heads * 128);
        const Linear final_mod(checkpoint, "final_layer.adaln_modulation.1", heads * 128, heads * 128, true);
        final_scale = kernels::modulation(final_mod.forward(embedding), false);
        const int depth = config.at("num_layers").get<int>();
        const int ffn = config.at("ffn_hidden_size").get<int>();
        blocks.reserve(depth);
        for (int index = 0; index < depth; ++index) {
            blocks.emplace_back(checkpoint, index, embedding, heads * 128, ffn);
        }
    }
};

AvatarRefiner::AvatarRefiner(const std::filesystem::path& checkpoint_path) {
    auto config_path = checkpoint_path;
    std::ifstream file(config_path.replace_extension(".json"));
    const auto config = nlohmann::json::parse(file);
    if (config.at("task") != "avatar" || config.at("gemm_backend") != "int8" ||
        config.at("hidden_size") != 4096 || config.at("num_attention_heads") != 32 || config.at("num_layers") != 24 ||
        config.at("video_channels") != 48 || config.at("dac_channels") != 64 || config.at("ffn_hidden_size") != 10880 ||
        !std::isfinite(config.at("rope_interpolate_factor").get<double>()) || config.at("rope_interpolate_factor") <= 0)
        throw std::runtime_error("Unsupported Vidu Avatar Mini Refiner configuration");

    h3::SafetensorsLoader checkpoint;
    if (!checkpoint.load(checkpoint_path)) throw std::runtime_error("Cannot load Vidu Refiner checkpoint");
    impl_ = std::make_unique<Impl>(checkpoint, config);
}

AvatarRefiner::~AvatarRefiner() = default;

Tensor AvatarRefiner::upscale(const Tensor& input) const {
    return impl_->upscaler.forward(input);
}

Tensor AvatarRefiner::velocity(const Tensor& state, const Tensor& audio) const {
    if (!valid_fp32(state) || state.ndim() != 5 || state.size(0) != 1 || state.size(1) != impl_->channels ||
        state.size(2) < 2 || state.size(2) > 4 || !valid_fp32(audio) || audio.ndim() != 2 ||
        audio.size(1) != impl_->dac_channels)
        throw std::invalid_argument("Expected Vidu Refiner state [1,48,T,H,W] and DAC audio [A,64]");
    auto visual = impl_->video.forward(kernels::tokens(state));
    auto sound = impl_->audio.forward(kernels::to_bf16(audio));
    const int visual_tokens = static_cast<int>(visual.size(0));
    const int sound_tokens = static_cast<int>(sound.size(0));
    const std::vector<int64_t> dimensions{impl_->heads, visual_tokens + sound_tokens, 128};
    const int height = static_cast<int>(state.size(3)), width = static_cast<int>(state.size(4));
    Tensor query(dimensions, DataType::BF16, Backend::HIP);
    Tensor key(dimensions, DataType::BF16, Backend::HIP);
    Tensor value(dimensions, DataType::BF16, Backend::HIP);
    const auto video_rope = kernels::refiner_rope(visual_tokens, height, width, 1.f);
    const auto audio_rope = kernels::refiner_rope(sound_tokens, 0, 0, impl_->inverse_interpolation);
    const bool prof = std::getenv("LOCAVATAR_PROFILE") != nullptr;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms_since = [](auto t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
    double t_vqkv = 0, t_aqkv = 0, t_attn = 0, t_vmlp = 0, t_amlp = 0;
    for (size_t index = 0; index < impl_->blocks.size(); ++index) {
        if (!prof) {
            impl_->blocks[index].forward(visual, sound, query, key, value, height * width,
                                         video_rope, audio_rope, index + 1 < impl_->blocks.size());
        } else {
            const auto& blk = impl_->blocks[index];
            const int tokens = static_cast<int>(visual.size(0));
            const int prefix = height * width;
            h3::gpu_sync(); auto t0 = now();
            { auto inp = blk.video.qkv.forward(kernels::rms(visual, blk.video.modulation[0], prefix));
              kernels::refiner_qkv(inp, blk.video.qnorm, blk.video.knorm, query, key, value, 0, video_rope); }
            h3::gpu_sync(); t_vqkv += ms_since(t0); t0 = now();
            { auto inp = blk.audio.qkv.forward(kernels::rms(sound, blk.audio.modulation[0]));
              kernels::refiner_qkv(inp, blk.audio.qnorm, blk.audio.knorm, query, key, value, tokens, audio_rope); }
            h3::gpu_sync(); t_aqkv += ms_since(t0); t0 = now();
            auto attention = h3::hip::sdpa_rect_bf16_to_tokens(query, key, value);
            h3::gpu_sync(); t_attn += ms_since(t0); t0 = now();
            visual = blk.video.forward_mlp(visual, attention.slice_first_dim(0, tokens), prefix);
            h3::gpu_sync(); t_vmlp += ms_since(t0); t0 = now();
            if (index + 1 < impl_->blocks.size())
                sound = blk.audio.forward_mlp(sound, attention.slice_first_dim(tokens, sound.size(0)), 0);
            h3::gpu_sync(); t_amlp += ms_since(t0);
        }
    }
    if (prof) {
        std::fprintf(stderr, "[ref-prof] M_v=%d M_a=%d | v_qkv=%.1fms a_qkv=%.1fms attn=%.1fms v_mlp=%.1fms a_mlp=%.1fms\n",
                     visual_tokens, sound_tokens, t_vqkv, t_aqkv, t_attn, t_vmlp, t_amlp);
    }
    return kernels::latent(impl_->output.forward(kernels::rms(visual, impl_->final_scale, height * width)), state.shape());
}

void AvatarRefiner::reset() {
    impl_->previous_lr = {};
    impl_->dac_tail = {};
    impl_->next_start = 0;
}

Tensor AvatarRefiner::infer(const Tensor& video, const Tensor& audio, const Tensor& reference,
                            int64_t start, int64_t seed) {
    auto& model = *impl_;
    const bool first = (model.next_start == 0);
    if (start != model.next_start || !valid_fp32(video) || video.ndim() != 5 ||
        video.size(0) != 1 || video.size(1) != model.channels)
        throw std::invalid_argument("Invalid Vidu Refiner video or latent_start");
    const int64_t frames = video.size(2), height = video.size(3), width = video.size(4);
    const int64_t body = frames - (first ? 1 : 0), pixels = height * width;
    const int64_t samples = (25 * body + 1) / 3;
    const std::vector<int64_t> head_shape{1, model.channels, 1, height, width};
    if (body < 1 || body > 3 || start > INT64_MAX - frames || !valid_fp32(audio) ||
        audio.shape() != std::vector<int64_t>{samples, model.dac_channels} || !valid_fp32(reference) ||
        reference.shape() != std::vector<int64_t>{1, model.channels, 1, 2 * height, 2 * width} ||
        (!first && model.previous_lr.shape() != head_shape))
        throw std::invalid_argument("Invalid Vidu Refiner window geometry, reference or DAC samples");

    Tensor sound = audio;
    if (!first) {
        sound = Tensor({samples + 2, model.dac_channels}, DataType::FP32, Backend::HIP);
        copy_rows(sound, 0, sound.numel(), model.dac_tail, 0, model.dac_tail.numel(), model.dac_tail.numel(), 1);
        copy_rows(sound, model.dac_tail.numel(), sound.numel(), audio, 0, audio.numel(), audio.numel(), 1);
    }

    Tensor window = video;
    if (!first) {
        const int64_t pitch = (frames + 1) * pixels;
        window = Tensor({1, model.channels, frames + 1, height, width}, DataType::FP32, Backend::HIP);
        copy_rows(window, 0, pitch, model.previous_lr, 0, pixels, pixels, model.channels);
        copy_rows(window, pixels, pitch, video, 0, frames * pixels, frames * pixels, model.channels);
    }
    const bool prof = std::getenv("LOCAVATAR_PROFILE") != nullptr;
    if (prof) h3::gpu_sync();
    const auto t_up0 = std::chrono::steady_clock::now();
    Tensor state = upscale(window);
    if (prof) {
        h3::gpu_sync();
        double up_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_up0).count();
        std::fprintf(stderr, "[ref-prof] upscale(%lldx%lldx%lld) = %.1f ms\n",
                     (long long)window.size(2), (long long)window.size(3), (long long)window.size(4), up_ms);
    }

    const int64_t hr_pixels = 4 * pixels, state_pitch = (body + 1) * hr_pixels;
    copy_rows(state, 0, state_pitch, reference, 0, hr_pixels, hr_pixels, model.channels);
    for (int64_t offset = 0; offset < body; ++offset)
        kernels::refiner_noise(state, static_cast<int>(offset + 1), frame_seed(seed, start + (first ? 1 : 0) + offset));

    Tensor next_head(head_shape, DataType::FP32, Backend::HIP);
    copy_rows(next_head, 0, pixels, video, (frames - 1) * pixels, frames * pixels, pixels, model.channels);

    kernels::refiner_euler(state, velocity(state, sound));

    if (!first) {
        Tensor output({1, model.channels, body, 2 * height, 2 * width}, DataType::FP32, Backend::HIP);
        copy_rows(output, 0, body * hr_pixels, state, hr_pixels, state_pitch, body * hr_pixels, model.channels);
        state = std::move(output);
    }
    Tensor next_tail({2, model.dac_channels}, DataType::FP32, Backend::HIP);
    copy_rows(next_tail, 0, next_tail.numel(), audio, (samples - 2) * model.dac_channels, audio.numel(), next_tail.numel(), 1);
    model.previous_lr = std::move(next_head);
    model.dac_tail = std::move(next_tail);
    model.next_start = start + frames;
    return state;
}

} // namespace vidu
