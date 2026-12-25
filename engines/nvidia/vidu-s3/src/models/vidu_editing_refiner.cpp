#include "models/vidu_avatar.h"

#include "cuda/flash_attention.h"
#ifdef LOCRAFT_VIDU_USE_ATEN
#include "models/vidu_backbone_aten.h"
#endif
#include "platform/sha256.h"

#include <algorithm>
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
using h3::Backend;
using h3::DataType;

namespace {
int refiner_sage_mode() {
    static const int mode = [] {
        const char* v = std::getenv("VIDU_SAGE_ATTN");
        return v ? std::atoi(v) : 0;
    }();
    return mode;
}

bool valid_fp32(const Tensor& value) {
    return value.backend() == Backend::CUDA && value.dtype() == DataType::FP32 &&
           value.is_contiguous() && value.data() && value.numel() > 0;
}

void check_cuda_ref(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void copy_rows(Tensor& output, int64_t output_offset, int64_t output_pitch,
               const Tensor& input, int64_t input_offset, int64_t input_pitch, int64_t columns, int64_t rows) {
    const auto status = cudaMemcpy2DAsync(static_cast<float*>(output.data()) + output_offset, output_pitch * sizeof(float),
        static_cast<const float*>(input.data()) + input_offset, input_pitch * sizeof(float), columns * sizeof(float),
        rows, cudaMemcpyDeviceToDevice);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

uint64_t frame_seed(int64_t seed, int64_t frame) {
    const auto key = "astra-windowed-refiner-v1:" + std::to_string(seed) + ":" + std::to_string(frame);
    const vidu::Sha256Digest digest = vidu::sha256(key);
    uint64_t result = 0;
    for (size_t index = 0; index < sizeof(result); ++index) result |= uint64_t(digest[index]) << (8 * index);
    return result & INT64_MAX;
}

Tensor weight(h3::SafetensorsLoader& checkpoint, const std::string& key, const std::vector<int64_t>& shape) {
    if (checkpoint.tensor_dtype(key) != DataType::BF16 || checkpoint.tensor_shape(key) != shape)
        throw std::runtime_error("Invalid Vidu Editing Refiner weight: " + key);
    return checkpoint.get_tensor_cuda(key);
}

struct Linear {
    Tensor matrix, bias;
    Linear(h3::SafetensorsLoader& checkpoint, const std::string& prefix, int input, int output)
        : matrix(weight(checkpoint, prefix + ".weight", {output, input})),
          bias(weight(checkpoint, prefix + ".bias", {output})) {}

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

Tensor timestep_refiner(h3::SafetensorsLoader& checkpoint, int hidden) {
    Tensor features({2, 256}, DataType::BF16, Backend::CPU);
    auto* buffer = static_cast<uint16_t*>(features.data());
    for (int row = 0; row < 2; ++row) {
        for (int index = 0; index < 128; ++index) {
            const float angle = row * 500.f * std::exp(-std::log(10000.f) * index / 128.f);
            const auto bf16 = [](float value) {
                uint32_t bits;
                std::memcpy(&bits, &value, sizeof(bits));
                return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
            };
            buffer[row * 256 + index] = bf16(std::cos(angle));
            buffer[row * 256 + 128 + index] = bf16(std::sin(angle));
        }
    }
    const Linear first(checkpoint, "timestep_embed.linear1", 256, hidden);
    const Linear second(checkpoint, "timestep_embed.linear2", hidden, hidden);
    return kernels::silu(second.forward(kernels::silu(first.forward(features.to_cuda()))));
}

std::array<Tensor, 4> adaln(h3::SafetensorsLoader& checkpoint, const std::string& prefix,
                            const Tensor& embedding, int hidden) {
    const Linear linear(checkpoint, prefix, hidden, hidden * 4);
    const auto table = kernels::modulation(linear.forward(embedding), true);
    const auto bytes = size_t(hidden) * sizeof(float);
    std::array<Tensor, 4> output;
    for (int index = 0; index < 4; ++index) {
        output[index] = Tensor({embedding.size(0), hidden}, DataType::FP32, Backend::CUDA);
        const auto* src = static_cast<const float*>(table.data()) + index * hidden;
        check_cuda_ref(cudaMemcpy2DAsync(output[index].data(), bytes, src, bytes * 4, bytes,
                                         embedding.size(0), cudaMemcpyDeviceToDevice));
    }
    return output;
}

struct EditRefinerBlock {
    PackedProjection qkv, project, fc1, fc2;
    Tensor qnorm, knorm;
    std::array<Tensor, 4> modulation;

    EditRefinerBlock(h3::SafetensorsLoader& checkpoint, int index, const Tensor& embedding,
                     int hidden, int ffn, ProjectionCache cache)
        : qkv(checkpoint, "vidu_blocks." + std::to_string(index) + ".self_attention.x_qkv", cache),
          project(checkpoint, "vidu_blocks." + std::to_string(index) + ".self_attention.x_proj", cache),
          fc1(checkpoint, "vidu_blocks." + std::to_string(index) + ".x_mlp.linear_fc1", cache),
          fc2(checkpoint, "vidu_blocks." + std::to_string(index) + ".x_mlp.linear_fc2", cache),
          qnorm(weight(checkpoint, "vidu_blocks." + std::to_string(index) + ".self_attention.q_layernorm.weight", {128})),
          knorm(weight(checkpoint, "vidu_blocks." + std::to_string(index) + ".self_attention.k_layernorm.weight", {128})),
          modulation(adaln(checkpoint, "vidu_blocks." + std::to_string(index) + ".x_adamod.modulate_proj", embedding, hidden)) {
        if (qkv.input_width() != hidden || qkv.output_width() != hidden * 3 ||
            project.input_width() != hidden || project.output_width() != hidden ||
            fc1.input_width() != hidden || fc1.output_width() != ffn * 2 ||
            fc2.input_width() != ffn || fc2.output_width() != hidden)
            throw std::runtime_error("Invalid Vidu Editing Refiner projection dimensions at block " + std::to_string(index));
    }

    // When all_noisy=true (first chunk, T=1), every token uses row 1 of modulation (slice_first_dim(1, 1) with prefix=0).
    // When all_noisy=false (later chunks, T=2), first `prefix` tokens use row 0 (clean reference) and remaining use row 1 (noisy).
    void forward(Tensor& visual, Tensor& query, Tensor& key, Tensor& value,
                 int prefix, bool all_noisy, const std::pair<Tensor, Tensor>& video_rope) const {
        const auto mod_for = [&](int k) -> Tensor {
            return all_noisy ? modulation[k].slice_first_dim(1, 1) : modulation[k];
        };
        const int eff_prefix = all_noisy ? 0 : prefix;
        auto qkv_in = qkv.forward(kernels::rms(visual, mod_for(0), eff_prefix));
        kernels::refiner_qkv(qkv_in, qnorm, knorm, query, key, value, 0, video_rope);

        Tensor attention;
        if (refiner_sage_mode() >= 1) {
            attention = h3::cuda::sage_attention_rect_bf16_output(query, key, value);
        } else {
#ifdef LOCRAFT_VIDU_USE_ATEN
            attention = backbone_aten::cudnn_attend(query, key, value);
#else
            attention = h3::cuda::flash_attention_rect_bf16_output(query, key, value);
#endif
        }

        auto updated = kernels::rms(project.forward(attention), mod_for(1), eff_prefix, visual);
        constexpr int64_t tile_rows = 4096;
        const auto m2 = mod_for(2);
        const auto m3 = mod_for(3);
        const auto apply_mlp = [&](const Tensor& rows, int start) {
            const auto expanded = fc1.forward(kernels::rms(rows, m2, eff_prefix, {}, start));
            return kernels::rms(fc2.forward_swiglu(expanded), m3, eff_prefix, rows, start);
        };
        if (updated.size(0) <= tile_rows) {
            visual = apply_mlp(updated, 0);
            return;
        }
        Tensor result(updated.shape(), DataType::BF16, Backend::CUDA);
        for (int64_t start = 0; start < updated.size(0); start += tile_rows) {
            const int64_t count = std::min(tile_rows, updated.size(0) - start);
            const auto part = apply_mlp(updated.slice_first_dim(start, count), static_cast<int>(start));
            auto target = result.slice_first_dim(start, count);
            check_cuda_ref(cudaMemcpyAsync(target.data(), part.data(), part.size_bytes(), cudaMemcpyDeviceToDevice));
        }
        visual = std::move(result);
    }
};
} // namespace

struct EditingRefiner::Impl {
    int channels, heads;
    Embedding video;
    Linear output;
    LatentUpscaler upscaler;
    Tensor final_scale;
    std::vector<EditRefinerBlock> blocks;
    Tensor previous_lr;
    int64_t next_start = 0;

    Impl(h3::SafetensorsLoader& checkpoint, const nlohmann::json& config, ProjectionCache cache)
        : channels(config.at("video_channels")),
          heads(config.at("num_attention_heads")),
          video(checkpoint, "patch_embed", channels, heads * 128),
          output(checkpoint, "final_layer.linear", heads * 128, channels),
          upscaler(checkpoint, channels, config.at("upscaler_channels"), config.at("upscaler_blocks")) {
        const auto embedding = timestep_refiner(checkpoint, heads * 128);
        const Linear final_mod(checkpoint, "final_layer.adaln_modulation.1", heads * 128, heads * 128);
        final_scale = kernels::modulation(final_mod.forward(embedding), false);
        const int depth = config.at("num_layers").get<int>();
        blocks.reserve(depth);
        for (int i = 0; i < depth; ++i) {
            blocks.emplace_back(checkpoint, i, embedding, heads * 128, config.at("ffn_hidden_size"), cache);
        }
    }

    Tensor velocity(const Tensor& state, bool first) const {
        auto visual = video.forward(kernels::tokens(state));
        const int tokens = static_cast<int>(visual.size(0));
        const int height = static_cast<int>(state.size(3));
        const int width = static_cast<int>(state.size(4));
        const int prefix_tokens = first ? 0 : height * width;
        const std::vector<int64_t> dims{heads, tokens, 128};
        Tensor query(dims, DataType::BF16, Backend::CUDA);
        Tensor key(dims, DataType::BF16, Backend::CUDA);
        Tensor value(dims, DataType::BF16, Backend::CUDA);
        const auto video_rope = kernels::refiner_rope(tokens, height, width, 1.f);
        for (const auto& block : blocks) {
            block.forward(visual, query, key, value, prefix_tokens, first, video_rope);
        }
        const auto fscale = first ? final_scale.slice_first_dim(1, 1) : final_scale;
        return kernels::latent(output.forward(kernels::rms(visual, fscale, prefix_tokens)), state.shape());
    }
};

EditingRefiner::EditingRefiner(const std::filesystem::path& checkpoint_path, ProjectionCache cache) {
    auto config_path = checkpoint_path;
    std::ifstream file(config_path.replace_extension(".json"));
    const auto config = nlohmann::json::parse(file);
    if (config.at("task") != "editing" || config.at("gemm_backend") != "int8" ||
        config.at("hidden_size") != 4096 || config.at("num_attention_heads") != 32 ||
        config.at("num_layers") != 24 || config.at("video_channels") != 48 ||
        config.at("ffn_hidden_size") != 10880)
        throw std::runtime_error("Unsupported Vidu Editing Refiner configuration");

    h3::SafetensorsLoader checkpoint;
    if (!checkpoint.load(checkpoint_path.string()))
        throw std::runtime_error("Cannot load Vidu Editing Refiner checkpoint");
    checkpoint.enable_mmap_cuda();
    impl_ = std::make_unique<Impl>(checkpoint, config, cache);
}

EditingRefiner::~EditingRefiner() = default;

void EditingRefiner::reset() {
    impl_->previous_lr = {};
    impl_->next_start = 0;
}

Tensor EditingRefiner::infer(const Tensor& video, const Tensor& reference, int64_t start, int64_t seed) {
    auto& model = *impl_;
    const bool first = (model.next_start == 0);
    if (start != model.next_start || !valid_fp32(video) || video.ndim() != 5 ||
        video.size(0) != 1 || video.size(1) != model.channels || video.size(2) != 1)
        throw std::invalid_argument("Invalid Vidu Editing Refiner input [1,48,1,h,w] or latent_start");
    const int64_t height = video.size(3), width = video.size(4), pixels = height * width;
    const int64_t hr_pixels = 4 * pixels;

    if (!first) {
        if (!valid_fp32(reference) ||
            reference.shape() != std::vector<int64_t>{1, model.channels, 1, 2 * height, 2 * width})
            throw std::invalid_argument("Editing Refiner subsequent chunks require HR reference [1,48,1,2h,2w]");
    }

    Tensor window = video;
    if (!first) {
        window = Tensor({1, model.channels, 2, height, width}, DataType::FP32, Backend::CUDA);
        copy_rows(window, 0, 2 * pixels, model.previous_lr, 0, pixels, pixels, model.channels);
        copy_rows(window, pixels, 2 * pixels, video, 0, pixels, pixels, model.channels);
    }
    auto state = model.upscaler.forward(window); // [1, 48, T, 2h, 2w], T=1 (first) or 2 (!first)
    const int prefix_frames = first ? 0 : 1;
    if (!first) {
        copy_rows(state, 0, 2 * hr_pixels, reference, 0, hr_pixels, hr_pixels, model.channels);
    }
    // Mix noise into the single newly generated frame (index=0 if first else 1)
    kernels::refiner_noise(state, prefix_frames, frame_seed(seed, start));
    const auto vel = model.velocity(state, first);
    kernels::refiner_euler(state, vel, prefix_frames);

    Tensor next_lr({1, model.channels, 1, height, width}, DataType::FP32, Backend::CUDA);
    check_cuda_ref(cudaMemcpyAsync(next_lr.data(), video.data(), video.size_bytes(), cudaMemcpyDeviceToDevice));
    model.previous_lr = std::move(next_lr);
    model.next_start = start + 1;

    if (first) return state;
    Tensor output({1, model.channels, 1, 2 * height, 2 * width}, DataType::FP32, Backend::CUDA);
    copy_rows(output, 0, hr_pixels, state, hr_pixels, 2 * hr_pixels, hr_pixels, model.channels);
    return output;
}

} // namespace vidu
