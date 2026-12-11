#include "models/vidu_avatar.h"
#include "models/vidu_dac.h"
#include "cuda/flash_attention.h"

#include <chrono>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

namespace {
using Clock = std::chrono::steady_clock;

void synchronize() {
    const auto status = cudaDeviceSynchronize();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void open_checkpoint(h3::SafetensorsLoader& loader, const std::filesystem::path& path) {
    if (!loader.load(path.string())) throw std::runtime_error("Cannot load " + path.string());
    loader.enable_mmap_cuda();
}

template<class Forward>
void validate(const Forward& forward, const vidu::Tensor& input, const char* output_path,
              int repeats, Clock::time_point load_start) {
    synchronize();
    const auto seconds_since = [](Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now() - start).count();
    };
    const double load_seconds = seconds_since(load_start);
    auto output = forward(input);
    synchronize();
    std::vector<double> passes;
    for (int pass = 0; pass < repeats; ++pass) {
        const auto start = Clock::now();
        output = forward(input);
        synchronize();
        passes.push_back(seconds_since(start));
    }
    auto host = output.to_cpu();
    std::ofstream file(output_path, std::ios::binary);
    if (!file.write(static_cast<const char*>(host.data()), host.size_bytes()))
        throw std::runtime_error("Cannot write validator output");
    std::cout << nlohmann::json{{"load_seconds", load_seconds}, {"warm_seconds", passes},
        {"shape", output.shape()}, {"dtype", output.dtype() == h3::DataType::BF16 ? "bf16" : "fp32"}}.dump() << '\n';
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--probe") {
            int device_count = 0, major = 0, minor = 0;
            size_t free_mem = 0, total_mem = 0;
            if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
                cudaSetDevice(0);
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
                cudaMemGetInfo(&free_mem, &total_mem);
            }
            std::cout << nlohmann::json{
                {"device_count", device_count},
                {"compute_major", major},
                {"compute_minor", minor},
                {"total_vram_bytes", total_mem},
                {"free_vram_bytes", free_mem},
                {"mxfp8_supported", vidu::mxfp8_supported()}
            }.dump() << '\n';
            return 0;
        }
        if ((argc != 3 && argc != 7) || (argc == 3 && std::string(argv[2]) != "inspect")) {
            std::cerr << "Usage: vidu_validate --probe\n"
                      << "       vidu_validate MODEL_ROOT inspect\n"
                      << "       vidu_validate MODEL_ROOT {backbone|refiner|upscale|velocity|noise|attention|dac|swiglu|swiglu-unfused} NAME INPUT.safetensors OUTPUT.raw REPEATS\n";
            return 2;
        }
        const vidu::AvatarMiniBundle bundle(argv[1]);
        if (argc == 3) {
            nlohmann::json result;
            for (const auto& name : bundle.component_names()) result[name] = bundle.component(name).string();
            std::cout << result.dump(2) << '\n';
            return 0;
        }
        const std::string mode(argv[2]), projection(argv[3]);
        const int repeats = std::stoi(argv[6]);
        if (repeats < 1) throw std::invalid_argument("REPEATS must be positive");
        h3::configure_cuda_memory_pool(size_t{512} << 20);
        h3::SafetensorsLoader fixture, model;
        open_checkpoint(fixture, argv[4]);
        auto input = fixture.get_tensor_cuda("input");
        synchronize();
        const auto load_start = Clock::now();
        if (mode == "attention") {
            const auto key = fixture.get_tensor_cuda("key");
            const auto value = fixture.get_tensor_cuda("value");
            validate([&](const auto& query) { return h3::cuda::flash_attention_rect_bf16_output(query, key, value, true); },
                     input, argv[5], repeats, load_start);
        } else if (mode == "dac") {
            const vidu::AvatarDacEncoder encoder(bundle.component("audio_vae"));
            validate([&](const auto& waveform) { return encoder.encode(waveform); }, input, argv[5], repeats, load_start);
        } else if (mode == "noise") {
            if (input.ndim() != 5 || input.size(0) != 1 || input.size(1) != 48 || input.size(2) < 2 ||
                input.dtype() != h3::DataType::FP32 || !input.is_contiguous() || !input.numel())
                throw std::invalid_argument("Noise fixture must be contiguous FP32 [1,48,T,H,W] with T >= 2");
            const auto seed = std::stoull(projection);
            validate([&](const auto& value) {
                vidu::Tensor output(value.shape(), value.dtype(), value.backend());
                const auto status = cudaMemcpyAsync(output.data(), value.data(), value.size_bytes(), cudaMemcpyDeviceToDevice);
                if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
                vidu::kernels::refiner_noise(output, 1, seed);
                return output;
            }, input, argv[5], repeats, load_start);
        } else if (mode == "backbone" || mode == "refiner" || mode == "swiglu" || mode == "swiglu-unfused") {
            open_checkpoint(model, bundle.component(mode == "backbone" ? "backbone" : "refiner"));
            const vidu::PackedProjection linear(model, projection);
            validate([&](const auto& value) {
                if (mode == "swiglu") return linear.forward_swiglu(value);
                if (mode == "swiglu-unfused") return linear.forward(vidu::kernels::swiglu(value));
                return linear.forward(value);
            }, input, argv[5], repeats, load_start);
        } else if (mode == "upscale" && projection == "upscaler") {
            auto config_path = bundle.component("refiner");
            std::ifstream config_file(config_path.replace_extension(".json"));
            const auto config = nlohmann::json::parse(config_file);
            open_checkpoint(model, bundle.component("refiner"));
            const vidu::LatentUpscaler upscaler(model, config.at("video_channels"), config.at("upscaler_channels"),
                                                config.at("upscaler_blocks"));
            validate([&](const auto& value) { return upscaler.forward(value); }, input, argv[5], repeats, load_start);
        } else if (mode == "velocity" && projection == "refiner") {
            auto audio = fixture.get_tensor_cuda("audio");
            const vidu::AvatarRefiner refiner(bundle.component("refiner"));
            validate([&](const auto& value) { return refiner.velocity(value, audio); }, input, argv[5], repeats, load_start);
        } else {
            throw std::invalid_argument("Unknown validator operation: " + mode);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "vidu_validate: " << error.what() << '\n';
        return 1;
    }
}
