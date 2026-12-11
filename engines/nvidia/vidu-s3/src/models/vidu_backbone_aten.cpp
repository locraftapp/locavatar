#include "models/vidu_backbone_aten.h"
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <optional>

namespace vidu {
void unpack_int4(const void* packed, const void* scale, void* output, int64_t count, cudaStream_t stream);
void unpack_int4_fp16(const void* packed, const void* scale, void* output, int64_t count, cudaStream_t stream);
}

namespace vidu::backbone_aten {
namespace {
bool use_sm75_fp16(int device) {
    static const bool disabled = std::getenv("LOCAVATAR_SM75_BF16_MATH") != nullptr;
    if (disabled) return false;
    static int majors[16] = {};
    if (device >= 0 && device < 16 && majors[device] != 0) return majors[device] < 8;
    int major = 8;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (device >= 0 && device < 16) majors[device] = major;
    return major < 8;
}

at::Tensor view(const h3::Tensor& tensor) {
    const auto st = tensor.dtype() == h3::DataType::FP16 ? at::kHalf : at::kBFloat16;
    auto options = at::TensorOptions().dtype(st)
        .device(tensor.backend() == h3::Backend::CPU ? at::Device(at::kCPU) : at::Device(at::kCUDA, tensor.device()));
    return at::from_blob(const_cast<void*>(tensor.data()), tensor.shape(), options);
}

h3::Tensor copy_cpu(const at::Tensor& input) {
    h3::Tensor result(input.sizes().vec(), h3::DataType::BF16, h3::Backend::CPU);
    std::memcpy(result.data(), input.contiguous().data_ptr(), result.size_bytes());
    return result;
}

h3::Tensor copy_device(const at::Tensor& input) {
    h3::Tensor result(input.sizes().vec(), h3::DataType::BF16, h3::Backend::CUDA);
    view(result).copy_(input);
    return result;
}

at::Tensor normalize(const at::Tensor& input, const at::Tensor& weight = {}) {
    const auto precise = input.to(at::kFloat);
    std::optional<at::Tensor> affine;
    if (weight.defined()) affine = weight.to(at::kFloat);
    return at::rms_norm(precise, {input.size(-1)}, affine, 1e-6)
        .to(at::kBFloat16);
}

class Linear {
public:
    Linear(h3::SafetensorsLoader& checkpoint, const std::string& name)
        : weight_(checkpoint.get_tensor(name + ".weight")), bias_(checkpoint.get_tensor(name + ".bias")) {
        if (weight_.dtype() != h3::DataType::BF16 || bias_.dtype() != h3::DataType::BF16)
            throw std::invalid_argument("Invalid Avatar Mini conditioning dtype");
    }

    at::Tensor operator()(const at::Tensor& input) const {
        return at::linear(input, view(weight_), view(bias_));
    }

private:
    h3::Tensor weight_, bias_;
};
}

h3::Tensor time_features(h3::SafetensorsLoader& checkpoint, const std::vector<float>& schedule) {
    c10::InferenceMode inference;
    const Linear first(checkpoint, "timestep_embed.linear1"), second(checkpoint, "timestep_embed.linear2");
    const auto index = at::arange(128, at::TensorOptions().dtype(at::kFloat));
    const auto frequency = ((-std::log(10000.) * index) / 128).exp();
    std::vector<at::Tensor> result;
    for (float tick : schedule) {
        auto time = at::full({1}, tick, at::TensorOptions().dtype(at::kBFloat16));
        auto phase = (time * 1000).to(at::kFloat).unsqueeze(1) * frequency;
        auto features = at::cat({phase.cos(), phase.sin()}, -1).to(at::kBFloat16);
        result.push_back(second(at::silu(first(features).to(at::kFloat)).to(at::kBFloat16)));
    }
    return copy_cpu(at::cat(result, 0));
}

h3::Tensor modifiers(h3::SafetensorsLoader& checkpoint, const std::string& name, const h3::Tensor& time, bool gated) {
    c10::InferenceMode inference;
    const Linear linear(checkpoint, name);
    std::vector<at::Tensor> result;
    for (const auto& step : view(time).split(1, 0)) {
        if (gated) {
            const auto mod = linear(at::silu(step.to(at::kFloat)).to(at::kBFloat16)).chunk(4, -1);
            result.push_back(at::cat({1 + mod[0], mod[1].tanh(), 1 + mod[2], mod[3].tanh()}, 0));
        } else {
            result.push_back(1 + linear(at::silu(step)));
        }
    }
    return copy_cpu(at::cat(result, 0)).to_cuda();
}

h3::Tensor cudnn_attend(const h3::Tensor& query, const h3::Tensor& key, const h3::Tensor& value) {
    c10::InferenceMode inference;
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getDefaultCUDAStream());
    const auto output = at::scaled_dot_product_attention(
        view(query).unsqueeze(0), view(key).unsqueeze(0), view(value).unsqueeze(0));
    h3::Tensor result({query.size(1), query.size(0) * query.size(2)}, h3::DataType::BF16, h3::Backend::CUDA);
    view(result).view({query.size(1), query.size(0), query.size(2)}).copy_(output.squeeze(0).transpose(0, 1));
    return result;
}

h3::Tensor attend(const h3::Tensor& query, const std::vector<const h3::Tensor*>& keys, const std::vector<const h3::Tensor*>& values) {
    c10::InferenceMode inference;
    c10::cuda::CUDAGuard device_guard(query.device());
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getDefaultCUDAStream(query.device()));
    const auto pack = [&](const std::vector<const h3::Tensor*>& parts) {
        if (parts.size() == 1) return view(*parts.front()).unsqueeze(0);
        std::vector<at::Tensor> seqs;
        seqs.reserve(parts.size());
        for (const auto* part : parts) seqs.push_back(view(*part));
        return at::cat(seqs, 1).unsqueeze(0);
    };
    const auto q = view(query).unsqueeze(0);
    const auto k = pack(keys);
    const auto v = pack(values);
    const bool already_fp16 = q.scalar_type() == at::kHalf;
    const auto output = already_fp16
        ? at::scaled_dot_product_attention(q, k, v)
        : (use_sm75_fp16(query.device())
            ? at::scaled_dot_product_attention(q.to(at::kHalf), k.to(at::kHalf), v.to(at::kHalf))
            : at::scaled_dot_product_attention(q, k, v));
    h3::Tensor result({query.size(1), query.size(0) * query.size(2)}, h3::DataType::BF16, h3::Backend::CUDA);
    view(result).view({query.size(1), query.size(0), query.size(2)}).copy_(output.squeeze(0).transpose(0, 1));
    return result;
}

h3::Tensor linear(const h3::Tensor& input, const h3::Tensor& weight, const h3::Tensor& bias, const h3::Tensor& scales) {
    c10::InferenceMode inference;
    c10::cuda::CUDAGuard device_guard(input.device());
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getDefaultCUDAStream(input.device()));
    if (use_sm75_fp16(input.device())) {
        const auto half_opts = at::TensorOptions().dtype(at::kHalf).device(at::Device(at::kCUDA, input.device()));
        at::Tensor unpacked;
        if (scales.data()) {
            unpacked = at::empty({weight.size(0), weight.size(1) * 2}, half_opts);
            vidu::unpack_int4_fp16(weight.data(), scales.data(), unpacked.data_ptr(), weight.numel(), stream.current_stream().stream());
        } else {
            unpacked = view(weight).to(at::kHalf);
        }
        const auto in_half = view(input).to(at::kHalf);
        const auto w_t = unpacked.transpose(0, 1);
        at::Tensor out_half = bias.data() ? at::addmm(view(bias).to(at::kHalf), in_half, w_t) : at::mm(in_half, w_t);
        h3::Tensor result({input.size(0), unpacked.size(0)}, h3::DataType::BF16, h3::Backend::CUDA);
        view(result).copy_(out_half);
        return result;
    }
    at::Tensor unpacked;
    if (scales.data()) {
        unpacked = at::empty({weight.size(0), weight.size(1) * 2}, view(input).options());
        vidu::unpack_int4(weight.data(), scales.data(), unpacked.data_ptr(), weight.numel(), stream.current_stream().stream());
    } else {
        unpacked = view(weight);
    }
    h3::Tensor result({input.size(0), unpacked.size(0)}, h3::DataType::BF16, h3::Backend::CUDA);
    auto output = view(result);
    const auto weight_transposed = unpacked.transpose(0, 1);
    if (bias.data()) at::addmm_out(output, view(bias), view(input), weight_transposed);
    else at::mm_out(output, view(input), weight_transposed);
    return result;
}

h3::Tensor unpacked_weight(const h3::Tensor& packed, const h3::Tensor& scales) {
    h3::Tensor result({packed.size(0), packed.size(1) * 2}, h3::DataType::BF16, h3::Backend::CUDA);
    vidu::unpack_int4(packed.data(), scales.data(), result.data(), packed.numel(), nullptr);
    return result;
}

h3::Tensor rms(const h3::Tensor& input, const h3::Tensor& scale) {
    c10::InferenceMode inference;
    c10::cuda::CUDAGuard device_guard(input.device());
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getDefaultCUDAStream(input.device()));
    return copy_device(normalize(view(input), view(scale)));
}

h3::Tensor scaled_rms(const h3::Tensor& input, const h3::Tensor& scale, const h3::Tensor& residual) {
    c10::InferenceMode inference;
    c10::cuda::CUDAGuard device_guard(input.device());
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getDefaultCUDAStream(input.device()));
    auto scaled = normalize(view(input)) * view(scale);
    return copy_device(residual.data() ? view(residual) + scaled : scaled);
}

h3::Tensor swiglu(const h3::Tensor& input) {
    c10::InferenceMode inference;
    c10::cuda::CUDAGuard device_guard(input.device());
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getDefaultCUDAStream(input.device()));
    const auto halves = view(input).chunk(2, -1);
    return copy_device((at::silu(halves[0].to(at::kFloat)) * halves[1].to(at::kFloat)).to(at::kBFloat16));
}

backbone::QKV unpack_qkv(const h3::Tensor& input, const h3::Tensor& qnorm, const h3::Tensor& knorm) {
    c10::InferenceMode inference;
    c10::cuda::CUDAGuard device_guard(input.device());
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getDefaultCUDAStream(input.device()));
    auto parts = view(input).reshape({input.size(0), input.size(1) / (3 * 128), 3, 128}).unbind(2);
    return {copy_device(normalize(parts[0], view(qnorm)).transpose(0, 1)),
            {copy_device(normalize(parts[1], view(knorm)).transpose(0, 1)), copy_device(parts[2].transpose(0, 1))}};
}
}
