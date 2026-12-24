#include "models/nanovsr.h"

#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int run_nanovsr_upscale(int argc, char** argv) {
    if (argc < 7) {
        std::cerr << "usage: nanovsr_upscale <checkpoint.safetensors> <in.rgb> <out.rgb> <width> <height> <frames> [scale=2] [window=12]\n";
        return 2;
    }
    try {
        const std::filesystem::path ckpt = argv[1];
        const std::filesystem::path in_path = argv[2];
        const std::filesystem::path out_path = argv[3];
        const int width = std::stoi(argv[4]);
        const int height = std::stoi(argv[5]);
        const int frames = std::stoi(argv[6]);
        const int scale = argc >= 8 ? std::stoi(argv[7]) : 2;
        const int window = argc >= 9 ? std::stoi(argv[8]) : 12;

        if (width <= 0 || height <= 0 || frames <= 0 || (scale != 2 && scale != 4))
            throw std::invalid_argument("Invalid dimensions or scale");

        const size_t in_frame_bytes = size_t(height) * size_t(width) * 3;
        const size_t expected_bytes = size_t(frames) * in_frame_bytes;
        std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
        if (!fin || size_t(fin.tellg()) < expected_bytes)
            throw std::runtime_error("Input RGB file missing or smaller than expected");
        fin.seekg(0);

        if (out_path.has_parent_path()) {
            std::filesystem::create_directories(out_path.parent_path());
        }
        std::ofstream fout(out_path, std::ios::binary);
        if (!fout) throw std::runtime_error("Cannot open output RGB file");

        const auto load_t0 = std::chrono::steady_clock::now();
        vidu::NanoVsr vsr(ckpt);
        cudaDeviceSynchronize();
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();

        const int out_h = height * scale;
        const int out_w = width * scale;
        const size_t out_frame_bytes = size_t(out_h) * size_t(out_w) * 3;

        std::vector<uint8_t> in_buf;
        std::vector<uint8_t> out_buf;

        const auto run_t0 = std::chrono::steady_clock::now();
        for (int f0 = 0; f0 < frames; f0 += window) {
            const int cur_f = std::min(window, frames - f0);
            in_buf.resize(size_t(cur_f) * in_frame_bytes);
            fin.read(reinterpret_cast<char*>(in_buf.data()), std::streamsize(in_buf.size()));
            if (!fin) throw std::runtime_error("Failed reading input RGB chunk");

            auto inp_cpu = at::empty({cur_f, 3, height, width}, at::TensorOptions().dtype(at::kFloat));
            float* dst = inp_cpu.data_ptr<float>();
            const size_t hw = size_t(height) * size_t(width);
            for (int f = 0; f < cur_f; ++f) {
                const uint8_t* src = in_buf.data() + size_t(f) * in_frame_bytes;
                float* r_dst = dst + (size_t(f) * 3 + 0) * hw;
                float* g_dst = dst + (size_t(f) * 3 + 1) * hw;
                float* b_dst = dst + (size_t(f) * 3 + 2) * hw;
                for (size_t p = 0; p < hw; ++p) {
                    r_dst[p] = float(src[p * 3 + 0]) * (2.0f / 255.0f) - 1.0f;
                    g_dst[p] = float(src[p * 3 + 1]) * (2.0f / 255.0f) - 1.0f;
                    b_dst[p] = float(src[p * 3 + 2]) * (2.0f / 255.0f) - 1.0f;
                }
            }

            auto up_gpu = vsr.upscale(inp_cpu.to(at::kCUDA), scale);
            auto up_cpu = up_gpu.to(at::kCPU).contiguous();
            const float* up_ptr = up_cpu.data_ptr<float>();
            const size_t out_hw = size_t(out_h) * size_t(out_w);
            out_buf.resize(size_t(cur_f) * out_frame_bytes);
            for (int f = 0; f < cur_f; ++f) {
                uint8_t* o_dst = out_buf.data() + size_t(f) * out_frame_bytes;
                const float* r_src = up_ptr + (size_t(f) * 3 + 0) * out_hw;
                const float* g_src = up_ptr + (size_t(f) * 3 + 1) * out_hw;
                const float* b_src = up_ptr + (size_t(f) * 3 + 2) * out_hw;
                for (size_t p = 0; p < out_hw; ++p) {
                    auto to_u8 = [](float v) -> uint8_t {
                        float x = (v * 0.5f + 0.5f) * 255.0f;
                        if (x <= 0.0f) return 0;
                        if (x >= 255.0f) return 255;
                        return static_cast<uint8_t>(x + 0.5f);
                    };
                    o_dst[p * 3 + 0] = to_u8(r_src[p]);
                    o_dst[p * 3 + 1] = to_u8(g_src[p]);
                    o_dst[p * 3 + 2] = to_u8(b_src[p]);
                }
            }
            fout.write(reinterpret_cast<const char*>(out_buf.data()), std::streamsize(out_buf.size()));
            if (!fout) throw std::runtime_error("Failed writing output RGB chunk");
        }
        cudaDeviceSynchronize();
        const double run_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_t0).count();

        nlohmann::json res = {
            {"status", "ok"},
            {"in_width", width}, {"in_height", height},
            {"out_width", out_w}, {"out_height", out_h},
            {"frames", frames}, {"scale", scale},
            {"load_s", load_s}, {"nanovsr_s", run_s},
            {"nanovsr_fps", frames / std::max(run_s, 1e-6)}
        };
        std::cout << res.dump() << "\n" << std::flush;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "nanovsr_upscale error: " << e.what() << "\n";
        return 1;
    }
}

}  // namespace

#ifdef _WIN32
extern "C" __declspec(dllexport) int nanovsr_upscale_main(int argc, char** argv) {
    return run_nanovsr_upscale(argc, argv);
}
#else
int main(int argc, char** argv) {
    return run_nanovsr_upscale(argc, argv);
}
#endif
