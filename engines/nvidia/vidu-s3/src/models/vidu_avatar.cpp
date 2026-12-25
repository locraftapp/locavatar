#include "models/vidu_avatar.h"

#include "cuda/h3_conv.h"
#ifdef LOCRAFT_VIDU_USE_ATEN
#include "models/vidu_backbone_aten.h"
#endif

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <thread>

#include "platform/sha256.h"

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

const std::vector<std::string>& EditingMiniBundle::component_names() {
    static const std::vector<std::string> names{
        "backbone", "refiner", "video_vae", "lightvae", "text_encoder"
    };
    return names;
}

EditingMiniBundle::EditingMiniBundle(const std::filesystem::path& root) {
    const auto manifest = root / "editing-mini-int4.json";
    std::ifstream file(manifest);
    if (!file) throw std::runtime_error("Cannot open Editing Mini manifest: " + manifest.string());
    const auto document = nlohmann::json::parse(file);
    if (document.at("format") != "vidu-s3-editing-mini-int4-v1")
        throw std::runtime_error("Unsupported Editing Mini bundle format");
    const auto& components = document.at("components");
    if (!components.is_object() || components.size() != component_names().size())
        throw std::runtime_error("Invalid Editing Mini component map");
    for (const auto& name : component_names()) {
        const std::filesystem::path relative = components.at(name).get<std::string>();
        if (relative.empty() || relative.has_root_path())
            throw std::runtime_error("Expected a relative Editing Mini component path: " + name);
        for (const auto& part : relative) {
            if (part == "..") throw std::runtime_error("Invalid Editing Mini component path: " + name);
        }
        const auto path = root / relative;
        const bool directory = name == "text_encoder";
        if (directory ? !std::filesystem::is_directory(path) : !std::filesystem::is_regular_file(path))
            throw std::runtime_error("Missing Editing Mini component: " + path.string());
        components_.emplace(name, path);
    }
}

const std::filesystem::path& EditingMiniBundle::component(const std::string& name) const {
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
    if (cache == ProjectionCache::nvfp4) {
        std::tie(weight_, scale_, nvfp4_global_scale_) = pack_nvfp4(weight_, scale_);
    } else if (cache == ProjectionCache::mxfp8) {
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

PackedProjection PackedProjection::from_cache(h3::SafetensorsLoader& cache, const std::string& prefix, bool is_int4) {
    PackedProjection proj;
    proj.int4_ = is_int4;
    if (cache.has_tensor(prefix + ".bf16_weight")) {
        proj.bf16_weight_ = load(cache, prefix + ".bf16_weight");
    } else {
        proj.weight_ = load(cache, prefix + ".weight");
        proj.scale_ = load(cache, prefix + ".weight_scale");
        if (cache.has_tensor(prefix + ".nvfp4_global_scale")) {
            proj.nvfp4_global_scale_ = load(cache, prefix + ".nvfp4_global_scale");
        }
    }
    if (cache.has_tensor(prefix + ".bias")) {
        proj.bias_ = load(cache, prefix + ".bias");
    }
    return proj;
}

void PackedProjection::export_cached(const std::string& prefix,
                                     std::vector<std::pair<std::string, Tensor>>& out) const {
    if (bf16_weight_.data()) {
        out.emplace_back(prefix + ".bf16_weight", bf16_weight_);
    } else {
        out.emplace_back(prefix + ".weight", weight_);
        out.emplace_back(prefix + ".weight_scale", scale_);
        if (nvfp4_global_scale_.data()) {
            out.emplace_back(prefix + ".nvfp4_global_scale", nvfp4_global_scale_);
        }
    }
    if (bias_.data()) {
        out.emplace_back(prefix + ".bias", bias_);
    }
}

int64_t PackedProjection::input_width() const {
    if (bf16_weight_.data()) return bf16_weight_.size(1);
    if (nvfp4_global_scale_.data()) return weight_.size(1) * 2;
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
    if (nvfp4_global_scale_.data())
        return nvfp4_linear(rows, weight_, scale_, nvfp4_global_scale_, bias_).reshape(shape);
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
    if (nvfp4_global_scale_.data()) return nvfp4_linear(input, weight_, scale_, nvfp4_global_scale_, bias_, true);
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

void LatentUpscaler::export_cached(std::vector<std::pair<std::string, Tensor>>& out) const {
    const auto add_layer = [&](const std::string& name, const Layer& layer) {
        out.emplace_back("upscaler." + name + ".weight", layer.first);
        out.emplace_back("upscaler." + name + ".bias", layer.second);
    };
    add_layer("initial_conv", initial_conv_);
    add_layer("initial_norm", initial_norm_);
    add_layer("upsampler.conv", spatial_conv_);
    add_layer("final_conv", final_conv_);
    for (size_t i = 0; i < before_.size(); ++i) {
        const std::string p = "res_blocks." + std::to_string(i);
        add_layer(p + ".conv1", before_[i].conv1);
        add_layer(p + ".norm1", before_[i].norm1);
        add_layer(p + ".conv2", before_[i].conv2);
        add_layer(p + ".norm2", before_[i].norm2);
    }
    for (size_t i = 0; i < after_.size(); ++i) {
        const std::string p = "post_upsample_res_blocks." + std::to_string(i);
        add_layer(p + ".conv1", after_[i].conv1);
        add_layer(p + ".norm1", after_[i].norm1);
        add_layer(p + ".conv2", after_[i].conv2);
        add_layer(p + ".norm2", after_[i].norm2);
    }
}

namespace {
const char* safetensors_dtype_str(DataType dtype) {
    switch (dtype) {
        case DataType::FP32: return "F32";
        case DataType::FP16: return "F16";
        case DataType::BF16: return "BF16";
        case DataType::INT8: return "I8";
        case DataType::UINT8: return "U8";
        case DataType::FP8_E4M3: return "F8_E4M3";
        case DataType::FP8_E5M2: return "F8_E5M2";
        default: throw std::runtime_error("Unsupported dtype for weight cache serialization");
    }
}

std::string source_fingerprint_hex(const std::filesystem::path& path) {
    std::error_code ec;
    const uint64_t fsize = static_cast<uint64_t>(std::filesystem::file_size(path, ec));
    if (ec) return {};
    const auto mtime = std::filesystem::last_write_time(path, ec);
    if (ec) return {};
    const int64_t mtime_ns = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(mtime.time_since_epoch()).count());
    std::string data;
    data.append(reinterpret_cast<const char*>(&fsize), sizeof(fsize));
    data.append(reinterpret_cast<const char*>(&mtime_ns), sizeof(mtime_ns));
    std::ifstream in(path, std::ios::binary);
    if (in) {
        unsigned char len_bytes[8]{};
        in.read(reinterpret_cast<char*>(len_bytes), 8);
        if (in) {
            uint64_t hlen = 0;
            for (int i = 0; i < 8; ++i) hlen |= uint64_t(len_bytes[i]) << (8 * i);
            data.append(reinterpret_cast<const char*>(len_bytes), 8);
            const size_t read_len = static_cast<size_t>(std::min<uint64_t>(hlen, 1024 * 1024));
            std::vector<char> buf(read_len);
            if (read_len > 0 && in.read(buf.data(), read_len)) {
                data.append(buf.data(), read_len);
            }
        }
    }
    const Sha256Digest digest = sha256(data);
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(16);
    for (int i = 0; i < 8; ++i) {
        out.push_back(hex[digest[i] >> 4]);
        out.push_back(hex[digest[i] & 15]);
    }
    return out;
}
} // namespace

std::filesystem::path weight_cache_path(const std::filesystem::path& checkpoint_path, const std::string& tag) {
    const char* env = std::getenv("LOCAVATAR_WEIGHT_CACHE");
    if (!env || !*env) return {};
    const std::string val(env);
    if (val == "0" || val == "off" || val == "false" || val == "none") return {};
    const std::filesystem::path cache_dir(val);
    const std::string fp = source_fingerprint_hex(checkpoint_path);
    if (fp.empty()) return {};
    return cache_dir / (checkpoint_path.stem().string() + "." + tag + ".v1." + fp + ".safetensors");
}

void save_weight_cache(const std::filesystem::path& path,
                       const std::vector<std::pair<std::string, Tensor>>& tensors) {
    if (path.empty() || tensors.empty()) return;
    std::filesystem::path tmp = path;
    tmp += ".tmp." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()) ^
                                    static_cast<size_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    int prev_device = 0;
    const bool has_cuda = (cudaGetDevice(&prev_device) == cudaSuccess);
    std::ofstream out;
    auto write_all = [&](const void* buf, size_t len) {
        out.write(static_cast<const char*>(buf), static_cast<std::streamsize>(len));
        if (!out) throw std::runtime_error("Write failed for weight cache: " + tmp.string());
    };
    try {
        std::filesystem::create_directories(path.parent_path());
        nlohmann::json header = nlohmann::json::object();
        header["__metadata__"] = {{"format", "locavatar-weight-cache-v1"}};
        uint64_t offset = 0;
        for (const auto& [name, tensor] : tensors) {
            const uint64_t bytes = static_cast<uint64_t>(tensor.size_bytes());
            header[name] = {
                {"dtype", safetensors_dtype_str(tensor.dtype())},
                {"shape", tensor.shape()},
                {"data_offsets", {offset, offset + bytes}},
            };
            offset += bytes;
        }
        const std::string header_str = header.dump();
        const uint64_t header_len = header_str.size();
        out.open(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot open cache file for writing: " + tmp.string());
        unsigned char len_bytes[8]{};
        for (int i = 0; i < 8; ++i) len_bytes[i] = static_cast<unsigned char>((header_len >> (8 * i)) & 0xff);
        write_all(len_bytes, 8);
        write_all(header_str.data(), header_len);
        for (const auto& [name, tensor] : tensors) {
            (void)name;
            if (tensor.size_bytes() == 0) continue;
            if (tensor.backend() == Backend::CUDA) {
                cudaSetDevice(tensor.device());
            }
            Tensor host = tensor.to_cpu();
            write_all(host.data(), host.size_bytes());
        }
        out.close();
        if (!out) throw std::runtime_error("Close failed for weight cache: " + tmp.string());
        std::filesystem::rename(tmp, path);
    } catch (const std::exception& error) {
        if (out.is_open()) out.close();
        std::cerr << "[locavatar] weight cache save skipped (" << path.filename().string() << "): "
                  << error.what() << '\n';
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
    }
    if (has_cuda) cudaSetDevice(prev_device);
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
