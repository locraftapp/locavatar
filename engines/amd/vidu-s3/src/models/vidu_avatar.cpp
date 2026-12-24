#include "models/vidu_avatar.h"
#include "hip/gfx1151_wmma.h"
#include "hip/hip_ops.h"

#include <cstdlib>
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
Tensor load_hip(h3::SafetensorsLoader& checkpoint, const std::string& name) {
    auto tensor = checkpoint.get_tensor_hip(name);
    if (!tensor.defined()) throw std::runtime_error("Missing Vidu weight: " + name);
    return tensor;
}
} // namespace

PackedProjection::PackedProjection(h3::SafetensorsLoader& checkpoint, const std::string& prefix)
    : weight_(load_hip(checkpoint, prefix + ".weight")),
      scale_(load_hip(checkpoint, prefix + ".weight_scale")) {
    if (weight_.ndim() != 2 || (weight_.dtype() != DataType::UINT8 && weight_.dtype() != DataType::INT8))
        throw std::runtime_error("Unsupported Vidu packed projection: " + prefix);
    const bool packed = int4_ = (weight_.dtype() == DataType::UINT8);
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
        bias_ = load_hip(checkpoint, prefix + ".bias");
        if (bias_.dtype() != DataType::BF16 || bias_.shape() != std::vector<int64_t>{output_width()})
            throw std::runtime_error("Invalid Vidu projection bias: " + prefix);
    }
    static const bool use_k64 = (std::getenv("LOCAVATAR_DISABLE_W8A8") == nullptr);
    static const char* ref_w4_env = std::getenv("LOCAVATAR_REFINER_W4");
    if (use_k64 && h3::hip::wmma::supported() && (output_width() % 16 == 0) && (input_width() % group == 0)) {
        const bool want_ref_w4 = !int4_ && ref_w4_env != nullptr && (input_width() % 128 == 0) &&
            (std::string(ref_w4_env) == "1" ||
             (std::string(ref_w4_env) == "mlp" && prefix.find("_mlp.") != std::string::npos));
        if (want_ref_w4) {
            const int N = static_cast<int>(output_width());
            const int K = static_cast<int>(input_width());
            Tensor w4({N, K / 2}, DataType::UINT8, Backend::HIP);
            Tensor s16({K / 128, N}, DataType::FP16, Backend::HIP);
            h3::hip::wmma::requant_i8_to_u4_k128(weight_.data(), scale_.data(), w4.data(), s16.data(),
                                                 N, K, static_cast<int>(group));
            weight_ = std::move(w4);
            scale_ = std::move(s16);
            int4_ = true;
            packed_k64_ = true;
        } else if (int4_ && (input_width() % 128 == 0)) {
            h3::hip::wmma::pack_u4_k64_inplace(weight_.data(), scale_.data(),
                                               static_cast<int>(output_width()), static_cast<int>(input_width()));
            packed_k64_ = true;
        } else if (!int4_ && (input_width() % 64 == 0)) {
            h3::hip::wmma::pack_i8_k64_inplace(weight_.data(), scale_.data(),
                                               static_cast<int>(output_width()), static_cast<int>(input_width()),
                                               static_cast<int>(group));
            packed_k64_ = true;
        }
    }
}

Tensor PackedProjection::forward(const Tensor& input) const {
    if (input.backend() != Backend::HIP || input.dtype() != DataType::BF16 ||
        !input.ndim() || !input.numel() || input.size(input.ndim() - 1) != input_width())
        throw std::invalid_argument("Expected contiguous HIP BF16 Vidu input with matching last dimension");
    auto rows = input.reshape({input.numel() / input_width(), input_width()});
    auto shape = input.shape();
    shape.back() = output_width();
    Tensor result;
    if (packed_k64_) {
        result = int4_ ? w4a8_packed(rows, weight_, scale_, bias_) : w8a8_packed(rows, weight_, scale_, bias_);
    } else {
        result = int4_ ? w4a16(rows, weight_, scale_, bias_) : w8a16(rows, weight_, scale_, bias_);
    }
    return result.reshape(shape);
}

Tensor PackedProjection::forward_rms(const Tensor& input, const Tensor& scale, int prefix, int start) const {
    if (packed_k64_ && !int4_ && input.ndim() == 2 && input.size(0) > 32 && input.size(1) == 4096 &&
        input.dtype() == DataType::BF16 && scale.dtype() == DataType::FP32) {
        return w8a8_packed_rms(input, scale, prefix, start, weight_, scale_, bias_);
    }
    return forward(kernels::rms(input, scale, prefix, {}, start));
}

Tensor PackedProjection::forward_swiglu(const Tensor& input) const {
    if (input.ndim() != 2 || input.size(1) != 2 * input_width() || input.backend() != Backend::HIP ||
        input.dtype() != DataType::BF16 || !input.numel())
        throw std::invalid_argument("Expected packed HIP BF16 SwiGLU input");
    if (packed_k64_) {
        return int4_ ? w4a8_packed_swiglu(input, weight_, scale_, bias_)
                     : w8a8_packed_swiglu(input, weight_, scale_, bias_);
    }
    if (int4_) return forward(kernels::swiglu(input));
    return w8a16_swiglu(input, weight_, scale_, bias_);
}

LatentUpscaler::LatentUpscaler(h3::SafetensorsLoader& checkpoint, int channels, int hidden, int blocks)
    : channels_(channels) {
    if (channels < 1 || hidden < 32 || hidden % 32 || blocks < 1)
        throw std::invalid_argument("Invalid Vidu LatentUpscaler configuration");
    const auto load_conv = [&](const std::string& name, const std::vector<int64_t>& shape) {
        const std::string prefix = "upscaler." + name;
        auto w = load_hip(checkpoint, prefix + ".weight");
        auto b = load_hip(checkpoint, prefix + ".bias");
        if (w.dtype() != DataType::FP32 || b.dtype() != DataType::FP32 ||
            w.shape() != shape || b.shape() != std::vector<int64_t>{shape.front()})
            throw std::runtime_error("Invalid Vidu upscaler weight: " + prefix);
        w = h3::hip::cast_fp32_to_bf16(w);
        b = h3::hip::cast_fp32_to_bf16(b);
        if (w.ndim() == 5) {
            w = h3::hip::transpose_weight_oithw_to_othwi(w);
            const int Cout = static_cast<int>(w.size(0));
            const int Kt = static_cast<int>(w.size(1));
            const int Cin = static_cast<int>(w.size(4));
            if (h3::hip::wmma::supported() && Cin >= 32 && (Cin % 32 == 0)) {
                h3::hip::wmma::pack_conv3d_bf16_ck32_inplace(w.data(), Cout, Kt, Cin);
            }
        } else if (w.ndim() == 4) {
            w = h3::hip::transpose_weight_oihw_to_ohwi(w);
            const int Cout = static_cast<int>(w.size(0));
            const int Cin = static_cast<int>(w.size(3));
            if (h3::hip::wmma::supported() && Cin >= 32 && (Cin % 32 == 0)) {
                h3::hip::wmma::pack_conv3d_bf16_ck32_inplace(w.data(), Cout, 1, Cin);
            }
        }
        return Layer{std::move(w), std::move(b)};
    };
    const auto load_norm = [&](const std::string& name, const std::vector<int64_t>& shape) {
        const std::string prefix = "upscaler." + name;
        Layer result{load_hip(checkpoint, prefix + ".weight"), load_hip(checkpoint, prefix + ".bias")};
        if (result.first.dtype() != DataType::FP32 || result.second.dtype() != DataType::FP32 ||
            result.first.shape() != shape || result.second.shape() != shape)
            throw std::runtime_error("Invalid Vidu upscaler norm: " + prefix);
        return result;
    };
    const auto block = [&](const std::string& prefix, int index) {
        const auto stem = prefix + "." + std::to_string(index);
        return Block{load_conv(stem + ".conv1", {hidden, hidden, 3, 3, 3}), load_norm(stem + ".norm1", {hidden}),
                     load_conv(stem + ".conv2", {hidden, hidden, 3, 3, 3}), load_norm(stem + ".norm2", {hidden})};
    };
    initial_conv_ = load_conv("initial_conv", {hidden, channels, 3, 3, 3});
    initial_norm_ = load_norm("initial_norm", {hidden});
    spatial_conv_ = load_conv("upsampler.conv", {4 * hidden, hidden, 3, 3});
    final_conv_ = load_conv("final_conv", {channels, hidden, 3, 3, 3});
    for (int index = 0; index < blocks; ++index) {
        before_.push_back(block("res_blocks", index));
        after_.push_back(block("post_upsample_res_blocks", index));
    }
}

Tensor LatentUpscaler::residual_block(const Tensor& input, const Block& block) const {
    const bool packed = h3::hip::wmma::supported();
    auto hidden = h3::hip::conv3d_bf16_ndhwc(input, block.conv1.first, block.conv1.second, 1, 1, 1, packed);
    hidden = volume_groupnorm_silu_bf16_ndhwc(hidden, block.norm1.first, block.norm1.second);
    hidden = h3::hip::conv3d_bf16_ndhwc(hidden, block.conv2.first, block.conv2.second, 1, 1, 1, packed);
    return volume_groupnorm_silu_bf16_ndhwc(hidden, block.norm2.first, block.norm2.second, input);
}

Tensor LatentUpscaler::forward(const Tensor& input) const {
    if (input.ndim() != 5 || input.size(1) != channels_ || !input.numel() ||
        input.dtype() != DataType::FP32 || input.backend() != Backend::HIP)
        throw std::invalid_argument("Expected contiguous HIP FP32 Vidu latent in NCTHW layout");
    const bool packed_h = h3::hip::wmma::supported();
    const bool packed_in = packed_h && (channels_ >= 32 && (channels_ % 32 == 0));
    auto hidden = ncthw_fp32_to_ndhwc_bf16(input);
    hidden = h3::hip::conv3d_bf16_ndhwc(hidden, initial_conv_.first, initial_conv_.second, 1, 1, 1, packed_in);
    hidden = volume_groupnorm_silu_bf16_ndhwc(hidden, initial_norm_.first, initial_norm_.second);
    for (const auto& block : before_) hidden = residual_block(hidden, block);
    const auto batch = hidden.size(0), frames = hidden.size(1);
    const auto h = hidden.size(2), w = hidden.size(3), c = hidden.size(4);
    auto expanded = h3::hip::conv2d_bf16_nhwc(
        hidden.reshape({batch * frames, h, w, c}), spatial_conv_.first, spatial_conv_.second,
        1, 1, 1, 1, 1, packed_h);
    hidden = spatial_shuffle_2x_bf16_ndhwc(expanded.reshape({batch, frames, h, w, expanded.size(3)}));
    for (const auto& block : after_) hidden = residual_block(hidden, block);
    auto residual = h3::hip::conv3d_bf16_ndhwc(hidden, final_conv_.first, final_conv_.second, 1, 1, 1, packed_h);
    return add_bilinear_2x_bf16_ndhwc_to_fp32_ncthw(residual, input);
}

} // namespace vidu
