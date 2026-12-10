#include "models/vidu_avatar.h"

#include "cuda/h3_conv.h"
#ifdef LOCRAFT_VIDU_USE_ATEN
#include "models/vidu_backbone_aten.h"
#endif

#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace vidu {
using h3::Backend;
using h3::DataType;

const std::vector<std::string>& AvatarMiniBundle::component_names() {
    static const std::vector<std::string> names{
        "backbone", "refiner", "video_vae", "lightvae", "audio_vae", "text_encoder", "wav2vec"
    };
    return names;
}

AvatarMiniBundle::AvatarMiniBundle(const std::filesystem::path& root) {
    const auto manifest = root / "avatar-mini-int4.json";
    std::ifstream file(manifest);
    if (!file) throw std::runtime_error("Cannot open Avatar Mini manifest: " + manifest.string());
    const auto document = nlohmann::json::parse(file);
    if (document.at("format") != "vidu-s3-avatar-mini-int4-v1")
        throw std::runtime_error("Unsupported Avatar Mini bundle format");
    const auto& components = document.at("components");
    if (!components.is_object() || components.size() != component_names().size())
        throw std::runtime_error("Invalid Avatar Mini component map");
    for (const auto& name : component_names()) {
        const std::filesystem::path relative = components.at(name).get<std::string>();
        if (relative.empty() || relative.has_root_path())
            throw std::runtime_error("Expected a relative Avatar Mini component path: " + name);
        for (const auto& part : relative) {
            if (part == "..") throw std::runtime_error("Invalid Avatar Mini component path: " + name);
        }
        const auto path = root / relative;
        const bool directory = name == "text_encoder" || name == "wav2vec";
        if (directory ? !std::filesystem::is_directory(path) : !std::filesystem::is_regular_file(path))
            throw std::runtime_error("Missing Avatar Mini component: " + path.string());
        components_.emplace(name, path);
    }
}

const std::filesystem::path& AvatarMiniBundle::component(const std::string& name) const {
    return components_.at(name);
}

namespace {
Tensor load(h3::SafetensorsLoader& checkpoint, const std::string& name) {
    auto tensor = checkpoint.get_tensor_cuda(name);
    if (!tensor.data()) throw std::runtime_error("Missing Vidu weight: " + name);
    return tensor;
}
}

PackedProjection::PackedProjection(h3::SafetensorsLoader& checkpoint, const std::string& prefix, ProjectionCache cache)
    : weight_(load(checkpoint, prefix + ".weight")), scale_(load(checkpoint, prefix + ".weight_scale")) {
    if (weight_.ndim() != 2 || (weight_.dtype() != DataType::UINT8 && weight_.dtype() != DataType::INT8))
        throw std::runtime_error("Unsupported Vidu packed projection: " + prefix);
    const bool packed = int4_ = weight_.dtype() == DataType::UINT8;
    if (scale_.ndim() != 2 || scale_.size(1) < 1)
        throw std::runtime_error("Missing Vidu projection groups: " + prefix);
    const auto group = input_width() / scale_.size(1);
    if ((packed && group != 128) || (!packed && group != 64 && group != 128))
        throw std::runtime_error("Unsupported Vidu projection group size: " + prefix);
    if (input_width() < group || input_width() % group || !output_width() ||
        scale_.shape() != std::vector<int64_t>{output_width(), input_width() / group} ||
        scale_.dtype() != (packed ? DataType::FP16 : DataType::FP32))
        throw std::runtime_error("Invalid Vidu projection group scales: " + prefix);
    if (checkpoint.has_tensor(prefix + ".bias")) {
        bias_ = load(checkpoint, prefix + ".bias");
        if (bias_.dtype() != DataType::BF16 || bias_.shape() != std::vector<int64_t>{output_width()})
            throw std::runtime_error("Invalid Vidu projection bias: " + prefix);
    }
    if (cache == ProjectionCache::mxfp8) {
        std::tie(weight_, scale_) = pack_mxfp8(weight_, scale_);
    } else if (cache == ProjectionCache::bf16 && packed) {
        cache_bf16();
    } else if (cache == ProjectionCache::bf16) {
        bf16_weight_ = unpack_w8(weight_, scale_);
        weight_ = {};
        scale_ = {};
    } else if (!packed) {
        std::tie(weight_, scale_) = pack_w8(weight_, scale_);
    }
}

int64_t PackedProjection::input_width() const {
    if (bf16_weight_.data()) return bf16_weight_.size(1);
    return weight_.size(1) * (weight_.dtype() == DataType::UINT8 ? 2 : 1);
}

void PackedProjection::cache_bf16() {
#ifdef LOCRAFT_VIDU_USE_ATEN
    if (is_int4() && !bf16_weight_.data()) {
        bf16_weight_ = backbone_aten::unpacked_weight(weight_, scale_);
        weight_ = {};
        scale_ = {};
    }
#else
    throw std::runtime_error("BF16 cache requires LibTorch");
#endif
}

Tensor PackedProjection::forward(const Tensor& input, bool aligned_math) const {
    if (input.backend() != Backend::CUDA || input.dtype() != DataType::BF16 || !input.is_contiguous() ||
        !input.ndim() || !input.numel() || input.size(input.ndim() - 1) != input_width())
        throw std::invalid_argument("Expected contiguous CUDA BF16 Vidu input with matching last dimension");
    auto rows = input.reshape({input.numel() / input_width(), input_width()});
    auto shape = input.shape();
    shape.back() = output_width();
    if (weight_.dtype() == DataType::FP8_E4M3)
        return mxfp8_linear(rows, weight_, scale_, bias_).reshape(shape);
    const bool packed = is_int4();
#ifdef LOCRAFT_VIDU_USE_ATEN
    if (bf16_weight_.data() || (aligned_math && packed)) {
        const auto result = bf16_weight_.data() ? backbone_aten::linear(rows, bf16_weight_, bias_) :
                                                 backbone_aten::linear(rows, weight_, bias_, scale_);
        return result.reshape(shape);
    }
#endif
    auto result = packed ? w4a16(rows, weight_, scale_, bias_) : w8a8(rows, weight_, scale_, bias_);
    return result.reshape(shape);
}

Tensor PackedProjection::forward_rms(const Tensor& input, const Tensor& scale, int prefix) const {
    if (weight_.dtype() == DataType::FP8_E4M3 && input.ndim() == 2 && input.size(1) == 4096) {
        return mxfp8_rms_linear(input, scale, prefix, weight_, scale_, bias_);
    }
    if (scale.dtype() == DataType::FP32) {
        return forward(kernels::rms(input, scale, prefix));
    }
    return forward(backbone::scaled_rms(input, scale));
}

std::pair<Tensor, Tensor> PackedProjection::forward_rms_residual(
    const Tensor& proj_out, const Tensor& residual, const Tensor& scale1, const Tensor& scale2, int prefix) const {
    if (weight_.dtype() == DataType::FP8_E4M3 && proj_out.ndim() == 2 && proj_out.size(1) == 4096 &&
        scale1.dtype() == scale2.dtype()) {
        return mxfp8_rms_residual_linear(proj_out, residual, scale1, scale2, prefix, weight_, scale_, bias_);
    }
    auto updated = (scale1.dtype() == DataType::FP32)
        ? kernels::rms(proj_out, scale1, prefix, residual)
        : backbone::scaled_rms(proj_out, scale1, residual);
    return {updated, forward_rms(updated, scale2, prefix)};
}

Tensor PackedProjection::forward_swiglu(const Tensor& input) const {
    if (input.ndim() != 2 || input.size(1) != 2 * input_width() || input.backend() != Backend::CUDA ||
        input.dtype() != DataType::BF16 || !input.is_contiguous() || !input.numel())
        throw std::invalid_argument("Expected packed CUDA BF16 SwiGLU input");
    if (weight_.dtype() == DataType::FP8_E4M3) return mxfp8_linear(input, weight_, scale_, bias_, true);
    if (bf16_weight_.data()) return forward(kernels::swiglu(input));
    if (is_int4() || input_width() / scale_.size(1) != 64)
        throw std::invalid_argument("Expected G64 INT8 SwiGLU projection");
    return w8a8_swiglu(input, weight_, scale_, bias_);
}

LatentUpscaler::LatentUpscaler(h3::SafetensorsLoader& checkpoint, int channels, int hidden, int blocks)
    : channels_(channels) {
    if (channels < 1 || hidden < 32 || hidden % 32 || blocks < 1)
        throw std::invalid_argument("Invalid Vidu LatentUpscaler configuration");
    const auto layer = [&](const std::string& name, const std::vector<int64_t>& shape) {
        const std::string prefix = "upscaler." + name;
        Layer result{load(checkpoint, prefix + ".weight"), load(checkpoint, prefix + ".bias")};
        if (result.first.dtype() != DataType::FP32 || result.second.dtype() != DataType::FP32 ||
            result.first.shape() != shape || result.second.shape() != std::vector<int64_t>{shape.front()})
            throw std::runtime_error("Invalid Vidu upscaler weight: " + prefix);
        return result;
    };
    const auto block = [&](const std::string& prefix, int index) {
        const auto stem = prefix + "." + std::to_string(index);
        return Block{layer(stem + ".conv1", {hidden, hidden, 3, 3, 3}), layer(stem + ".norm1", {hidden}),
                     layer(stem + ".conv2", {hidden, hidden, 3, 3, 3}), layer(stem + ".norm2", {hidden})};
    };
    initial_conv_ = layer("initial_conv", {hidden, channels, 3, 3, 3});
    initial_norm_ = layer("initial_norm", {hidden});
    spatial_conv_ = layer("upsampler.conv", {4 * hidden, hidden, 3, 3});
    final_conv_ = layer("final_conv", {channels, hidden, 3, 3, 3});
    for (int index = 0; index < blocks; ++index) {
        before_.push_back(block("res_blocks", index));
        after_.push_back(block("post_upsample_res_blocks", index));
    }
    h3::cuda::warm_cudnn();
}

Tensor LatentUpscaler::residual_block(const Tensor& input, const Block& block) const {
    auto hidden = h3::cuda::conv3d_zero_pad(input, block.conv1.first, block.conv1.second);
    hidden = h3::cuda::volume_groupnorm_silu(hidden, block.norm1.first, block.norm1.second);
    hidden = h3::cuda::conv3d_zero_pad(hidden, block.conv2.first, block.conv2.second);
    return h3::cuda::volume_groupnorm_silu(hidden, block.norm2.first, block.norm2.second, input);
}

Tensor LatentUpscaler::forward(const Tensor& input) const {
    if (input.ndim() != 5 || input.size(1) != channels_ || !input.is_contiguous() || !input.numel() ||
        input.dtype() != DataType::FP32 || input.backend() != Backend::CUDA)
        throw std::invalid_argument("Expected contiguous CUDA FP32 Vidu latent in NCTHW layout");
    auto hidden = h3::cuda::conv3d_zero_pad(input, initial_conv_.first, initial_conv_.second);
    hidden = h3::cuda::volume_groupnorm_silu(hidden, initial_norm_.first, initial_norm_.second);
    for (const auto& block : before_) hidden = residual_block(hidden, block);
    const auto batch = input.size(0), frames = input.size(2);
    auto planes = frames_to_batch(hidden);
    const auto expanded = h3::cuda::conv2d_zero_pad(planes, spatial_conv_.first, spatial_conv_.second);
    hidden = spatial_shuffle_2x(expanded, batch, frames);
    for (const auto& block : after_) hidden = residual_block(hidden, block);
    return add_bilinear_2x(h3::cuda::conv3d_zero_pad(hidden, final_conv_.first, final_conv_.second), input);
}

} // namespace vidu
