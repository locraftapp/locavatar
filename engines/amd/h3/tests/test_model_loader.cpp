#include <cmath>
#include <cstring>
#include <iostream>
#include "models/model_loader.h"
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        if (std::fabs(h3::fp8_e4m3_to_float(0x38) - 1.0f) > 1e-6f ||
            std::fabs(h3::fp8_e4m3_to_float(0xc0) + 2.0f) > 1e-6f ||
            std::fabs(h3::fp16_to_float(0x3c00) - 1.0f) > 1e-6f ||
            std::fabs(h3::fp16_to_float(0x0001) - std::ldexp(1.0f, -24)) > 1e-12f ||
            std::fabs(h3::bf16_to_float(0x3f80) - 1.0f) > 1e-6f) {
            std::cerr << "floating-point conversion self-test failed\n";
            return 1;
        }
        return 0;
    }
    const bool fixture = argc == 3 && std::string(argv[2]) == "--fixture";
    const bool mmap_fixture = argc == 3 && std::string(argv[2]) == "--mmap-fixture";
    const bool vae = argc == 3 && std::string(argv[2]) == "--vae";
    if (argc != 2 && !fixture && !mmap_fixture && !vae) {
        std::cerr << "usage: test_model_loader MODEL.safetensors [--fixture|--mmap-fixture|--vae]\n";
        return 2;
    }
    try {
        h3::SafetensorsLoader loader;
        if (!loader.load(argv[1])) throw std::runtime_error("failed to validate safetensors file");
        if (vae) {
            if (loader.tensor_count() != 562) throw std::runtime_error("unexpected H3 Video VAE tensor count");
            for (const auto& name : loader.list_tensors()) {
                if (loader.tensor_dtype(name) != h3::DataType::FP16) throw std::runtime_error("expected FP16 VAE weights");
                const auto tensor = loader.get_tensor_as_float(name);
                const auto* v = static_cast<const float*>(tensor.data());
                for (int64_t i = 0; i < tensor.numel(); ++i)
                    if (!std::isfinite(v[i])) throw std::runtime_error("non-finite VAE weight: " + name);
            }
            std::cout << "Validated all 562 FP16 Video VAE tensors\n";
            return 0;
        }
        if (fixture || mmap_fixture) {
            const auto names = loader.list_tensors();
            if (names.size() != 2) throw std::runtime_error("safetensors fixture tensor count mismatch");
            std::vector<h3::Tensor> cpu, device;
            if (mmap_fixture) loader.enable_mmap_cuda();
            for (const auto& name : names) {
                const auto tensor = loader.get_tensor(name);
                if (tensor.numel() <= 0) throw std::runtime_error("fixture tensor is empty");
                if (mmap_fixture) {
                    cpu.push_back(tensor);
                    device.push_back(loader.get_tensor_cuda(name));
                    const auto copy = device.back().to_cpu();
                    if (std::memcmp(copy.data(), tensor.data(), tensor.size_bytes()) != 0)
                        throw std::runtime_error("mapped upload bytes differ");
                }
            }
            if (loader.load(std::string(argv[1]) + ".missing") || loader.tensor_count() != 0 || loader.has_tensor(names[0]))
                throw std::runtime_error("failed loader reuse retained old tensor index");
            if (mmap_fixture) {
                for (size_t i = 0; i < cpu.size(); ++i) {
                    const auto copy = device[i].to_cpu();
                    if (std::memcmp(copy.data(), cpu[i].data(), cpu[i].size_bytes()) != 0)
                        throw std::runtime_error("unmapping invalidated owning tensor bytes");
                }
                if (!loader.load(argv[1])) throw std::runtime_error("mapped loader reload failed");
                loader.enable_mmap_cuda();
                const auto copy = loader.get_tensor_cuda(names[0]).to_cpu();
                if (std::memcmp(copy.data(), cpu[0].data(), cpu[0].size_bytes()) != 0)
                    throw std::runtime_error("remapped reload bytes differ");
            }
            std::cout << "Parsed and read " << names.size() << " fixture tensors; reuse state cleared\n";
            return 0;
        }
        const auto names = loader.list_tensors();
        if (names.size() < 900) throw std::runtime_error("unexpectedly small H3 DiT tensor index");
        auto fp8 = loader.get_tensor("blocks.0.attn.qkv_proj.weight");
        if (fp8.dtype() != h3::DataType::FP8_E4M3 || fp8.shape() != std::vector<int64_t>({21504, 5376}))
            throw std::runtime_error("FP8 QKV tensor metadata mismatch");
        const auto fp8_float = loader.get_tensor_as_float("blocks.0.attn.qkv_proj.weight");
        const auto* fp8_values = static_cast<const float*>(fp8_float.data());
        for (int64_t i = 0; i < fp8.numel(); i += 4093) {
            if (!std::isfinite(fp8_values[i])) throw std::runtime_error("non-finite decoded FP8 weight");
        }
        auto fp32 = loader.get_tensor("audio_patch_proj.bias");
        if (fp32.dtype() != h3::DataType::FP32 || fp32.shape() != std::vector<int64_t>({5376}))
            throw std::runtime_error("FP32 bias tensor metadata mismatch");
        const auto* values = static_cast<const float*>(fp32.data());
        for (int64_t i = 0; i < fp32.numel(); ++i) {
            if (!std::isfinite(values[i])) throw std::runtime_error("non-finite loaded bias");
        }
        auto fp8_scale = loader.get_tensor("blocks.0.attn.qkv_proj.weight_scale");
        if (fp8_scale.dtype() != h3::DataType::FP32 || fp8_scale.numel() != 1 ||
            !std::isfinite(static_cast<const float*>(fp8_scale.data())[0]) ||
            static_cast<const float*>(fp8_scale.data())[0] <= 0.0f)
            throw std::runtime_error("FP8 QKV weight scale is invalid");
        std::cout << "Indexed " << names.size() << " tensors; read raw FP8 QKV ("
                  << fp8.size_bytes() << " bytes), validated FP32 conversion and bias from " << argv[1] << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
