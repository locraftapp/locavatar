#include "models/vidu_avatar.h"
#include "models/vidu_dac.h"
#include "cuda/flash_attention.h"
#include "platform/platform.h"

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
                {"mxfp8_supported", vidu::mxfp8_supported()},
                {"nvfp4_supported", vidu::nvfp4_supported()}
            }.dump() << '\n';
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--nvfp4-selftest") {
            // Verify NVFP4 E2M1 packing, SWIZZLE_32_4_4 scale layout, and unpack round-trip on GPU.
            const int rows = 144, cols = 256, group = 64;
            vidu::Tensor w_cpu({rows, cols}, h3::DataType::INT8, h3::Backend::CPU);
            vidu::Tensor s_cpu({rows, cols / group}, h3::DataType::FP32, h3::Backend::CPU);
            auto* wp = static_cast<int8_t*>(w_cpu.data());
            auto* sp = static_cast<float*>(s_cpu.data());
            for (int r = 0; r < rows; ++r) {
                for (int g = 0; g < cols / group; ++g) sp[r * (cols / group) + g] = 0.01f * (1 + (r + g) % 5);
                for (int c = 0; c < cols; ++c) wp[r * cols + c] = static_cast<int8_t>(((r * 37 + c * 13) % 241) - 120);
            }
            auto w_gpu = w_cpu.to_cuda();
            auto s_gpu = s_cpu.to_cuda();
            auto [packed, scales, gscale] = vidu::pack_nvfp4(w_gpu, s_gpu);
            auto unpacked = vidu::nvfp4_unpack_bf16(packed, scales, gscale).to_cpu();
            synchronize();
            const auto* up = static_cast<const uint16_t*>(unpacked.data());
            double sq_err = 0, sq_ref = 0, max_err = 0;
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const float ref = wp[r * cols + c] * sp[r * (cols / group) + c / group];
                    const float got = h3::bf16_to_float(up[r * cols + c]);
                    const double diff = std::abs(double(got) - double(ref));
                    sq_err += diff * diff;
                    sq_ref += double(ref) * double(ref);
                    if (diff > max_err) max_err = diff;
                }
            }
            const double rel_l2 = std::sqrt(sq_err / sq_ref);
            std::cout << nlohmann::json{
                {"status", rel_l2 < 0.12 ? "passed" : "failed"},
                {"rows", rows}, {"cols", cols},
                {"packed_shape", packed.shape()}, {"scales_shape", scales.shape()},
                {"rel_l2_error", rel_l2}, {"max_abs_error", max_err},
                {"nvfp4_gemm_supported", vidu::nvfp4_supported()}
            }.dump() << '\n';
            return rel_l2 < 0.12 ? 0 : 1;
        }
        if (argc == 4 && std::string(argv[2]) == "export-nvfp4") {
            const vidu::AvatarMiniBundle bundle(argv[1]);
            const std::filesystem::path out_dir(argv[3]);
            std::filesystem::create_directories(out_dir);
            const auto tmp_cache = out_dir / ".nvfp4-export-tmp";
            std::filesystem::remove_all(tmp_cache);
            std::filesystem::create_directories(tmp_cache);
            vidu::platform::set_env("LOCAVATAR_WEIGHT_CACHE", tmp_cache.string());
            h3::configure_cuda_memory_pool(size_t{512} << 20);
            const auto move_single = [&](const std::filesystem::path& dst) {
                std::filesystem::path found;
                for (const auto& entry : std::filesystem::directory_iterator(tmp_cache)) {
                    if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                        found = entry.path();
                        break;
                    }
                }
                if (found.empty()) throw std::runtime_error("NVFP4 export did not produce " + dst.filename().string());
                std::filesystem::rename(found, dst);
            };
            const auto bb_dst = out_dir / "vidu_s3_avatar_mini_backbone_nvfp4.safetensors";
            const auto ref_dst = out_dir / "vidu_s3_avatar_refiner_nvfp4.safetensors";
            {
                const auto t0 = Clock::now();
                vidu::AvatarBackbone bb(bundle.component("backbone"), false, false, vidu::ProjectionCache::nvfp4);
                synchronize();
                move_single(bb_dst);
                std::cout << nlohmann::json{
                    {"exported", bb_dst.string()},
                    {"bytes", std::filesystem::file_size(bb_dst)},
                    {"seconds", std::chrono::duration<double>(Clock::now() - t0).count()}
                }.dump() << '\n' << std::flush;
            }
            h3::release_cuda_tensor_cache();
            {
                const auto t0 = Clock::now();
                vidu::AvatarRefiner ref(bundle.component("refiner"), vidu::ProjectionCache::nvfp4);
                synchronize();
                move_single(ref_dst);
                std::cout << nlohmann::json{
                    {"exported", ref_dst.string()},
                    {"bytes", std::filesystem::file_size(ref_dst)},
                    {"seconds", std::chrono::duration<double>(Clock::now() - t0).count()}
                }.dump() << '\n' << std::flush;
            }
            h3::release_cuda_tensor_cache();
            std::filesystem::remove_all(tmp_cache);
            return 0;
        }
        if (argc == 4 && std::string(argv[2]) == "pack-nvfp4-fixture") {
            h3::SafetensorsLoader fixture;
            if (!fixture.load(argv[1])) throw std::runtime_error("Cannot load fixture");
            auto w = fixture.get_tensor_cuda("weight");
            auto s = fixture.get_tensor_cuda("weight_scale");
            auto [packed, scales, gscale] = vidu::pack_nvfp4(w, s);
            synchronize();
            vidu::save_weight_cache(argv[3], {
                {"packed", packed}, {"scales", scales}, {"global_scale", gscale}
            });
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
