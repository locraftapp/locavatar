#include "models/nanovsr.h"
#include "models/model_loader.h"

#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <array>
#include <unordered_map>

namespace vidu {
namespace {
using Weights = std::unordered_map<std::string, at::Tensor>;

Weights load(const std::filesystem::path& path) {
    h3::SafetensorsLoader checkpoint;
    if (!checkpoint.load(path.string())) throw std::runtime_error("Cannot load NanoVSR Safetensors: " + path.string());
    Weights weights;
    for (const auto& name : checkpoint.list_tensors()) {
        auto value = checkpoint.get_tensor(name);
        if (value.dtype() != h3::DataType::FP32) throw std::runtime_error("Expected FP32 NanoVSR tensor: " + name);
        weights.emplace(name, at::from_blob(value.data(), value.shape(), at::kFloat).clone());
    }
    return weights;
}

struct Conv {
    at::Tensor weight, bias;
    at::Tensor operator()(const at::Tensor& input) const {
        const int padding = weight.size(2) / 2;
        return at::conv2d(input, weight, bias, {1, 1}, {padding, padding}, {1, 1}, 1);
    }
};

Conv upload(at::Tensor weight, at::Tensor bias, int device) {
    const auto opts = at::TensorOptions().device(at::Device(at::kCUDA, device)).dtype(at::kHalf);
    return {weight.to(opts).contiguous(at::MemoryFormat::ChannelsLast), bias.to(opts)};
}

Conv fuse(const Weights& state, const std::string& prefix, int device) {
    const auto fold = [&](const std::string& bn, const at::Tensor& kernel) {
        const auto gamma = state.at(bn + ".weight");
        const auto deviation = (state.at(bn + ".running_var") + 1e-5).sqrt();
        const auto bias = state.at(bn + ".bias") - state.at(bn + ".running_mean") * gamma / deviation;
        return std::pair{kernel * (gamma / deviation).view({-1, 1, 1, 1}), bias};
    };
    const auto [dense, dense_bias] = fold(prefix + ".rbr_dense.1", state.at(prefix + ".rbr_dense.0.weight"));
    const auto [point, point_bias] = fold(prefix + ".rbr_1x1.1", state.at(prefix + ".rbr_1x1.0.weight"));
    auto kernel = dense + at::constant_pad_nd(point, {1, 1, 1, 1});
    auto bias = dense_bias + point_bias;
    const auto identity = prefix + ".rbr_identity";
    if (state.contains(identity + ".weight")) {
        auto basis = at::eye(dense.size(0), at::TensorOptions().dtype(at::kFloat)).view({dense.size(0), dense.size(0), 1, 1});
        const auto [skip, skip_bias] = fold(identity, at::constant_pad_nd(basis, {1, 1, 1, 1}));
        kernel += skip;
        bias += skip_bias;
    }
    return upload(kernel, bias, device);
}
}

struct NanoVsr::Impl {
    int device = 0;
    Conv extract, merge, first, second, image;
    std::array<std::vector<Conv>, 2> recurrent;
    at::Tensor first_slope, second_slope;

    explicit Impl(const Weights& weights) {
        cudaGetDevice(&device);
        c10::cuda::CUDAGuard guard(device);
        const auto conv = [&](const std::string& key) { return upload(weights.at(key + ".weight"), weights.at(key + ".bias"), device); };
        extract = fuse(weights, "feat_extract", device);
        if (extract.weight.size(0) != 48) throw std::invalid_argument("Expected NanoVSR-644k weights");
        for (size_t direction = 0; direction < recurrent.size(); ++direction) {
            const std::string name = direction ? "backward_net." : "forward_net.";
            for (int block = 0; block < 12; ++block)
                recurrent[direction].push_back(fuse(weights, name + std::to_string(block), device));
        }
        merge = conv("fusion");
        first = conv("upsample1.conv");
        second = conv("upsample2.conv");
        image = conv("conv_last");
        const auto half_opts = at::TensorOptions().device(at::Device(at::kCUDA, device)).dtype(at::kHalf);
        first_slope = weights.at("upsample1.prelu.weight").to(half_opts);
        second_slope = weights.at("upsample2.prelu.weight").to(half_opts);
    }
};

NanoVsr::NanoVsr(const std::filesystem::path& checkpoint) : impl_(std::make_unique<Impl>(load(checkpoint))) {}
NanoVsr::~NanoVsr() = default;

at::Tensor NanoVsr::upscale(const at::Tensor& frames, int scale) const {
    c10::InferenceMode inference;
    c10::cuda::CUDAGuard guard(impl_->device);
    if (!frames.is_cuda() || frames.dim() != 4 || frames.size(1) != 3 || frames.size(0) < 1 || (scale != 2 && scale != 4))
        throw std::invalid_argument("Expected CUDA RGB frames and NanoVSR scale 2 or 4");
    const auto input_dev = frames.get_device() == impl_->device ? frames : frames.to(at::Device(at::kCUDA, impl_->device));
    const auto inputs = (input_dev.clamp(-1, 1) + 1) * 0.5;
    const auto features = at::leaky_relu(impl_->extract(inputs.to(at::kHalf).contiguous(at::MemoryFormat::ChannelsLast)), 0.1);
    const auto length = frames.size(0);
    std::array<std::vector<at::Tensor>, 2> context;
    for (size_t direction = 0; direction < context.size(); ++direction) {
        auto current = at::zeros_like(features.narrow(0, 0, 1));
        context[direction].resize(length);
        for (int64_t position = 0; position < length; ++position) {
            const auto index = direction ? length - position - 1 : position;
            current = features.narrow(0, index, 1) + current;
            for (const auto& block : impl_->recurrent[direction]) current = at::leaky_relu(block(current), 0.1);
            context[direction][index] = current;
        }
    }
    std::vector<at::Tensor> outputs;
    const std::array<int64_t, 2> full_size{frames.size(2) * 4, frames.size(3) * 4};
    for (int64_t frame = 0; frame < length; ++frame) {
        auto hidden = impl_->merge(at::cat({context[0][frame], context[1][frame]}, 1));
        hidden = at::prelu(at::pixel_shuffle(impl_->first(hidden), 2), impl_->first_slope);
        hidden = at::prelu(at::pixel_shuffle(impl_->second(hidden), 2), impl_->second_slope);
        auto output = impl_->image(hidden);
        output.add_(at::upsample_bilinear2d(inputs.narrow(0, frame, 1), full_size, false, 4.0, 4.0));
        if (scale == 2) output = at::avg_pool2d(output, {2, 2}, {2, 2});
        outputs.push_back(output);
    }
    return (at::cat(outputs).to(at::kFloat) * 2 - 1);
}
}
