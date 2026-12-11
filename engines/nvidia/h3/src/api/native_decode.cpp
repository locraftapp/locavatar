#include "models/h3_video_vae.h"
#include "cuda/kernels.h"
#include "cuda/flash_attention.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 8 && argc != 9) { std::cerr << "usage: h3_decode MODEL LATENTS.f32 FRAMES HEIGHT WIDTH OUTPUT.rgb OUTPUT_FRAME.ppm [PIXELS.f32]\n"; return 2; }
    try {
        if (const char* math = std::getenv("H3_DECODE_MATH_MODE")) h3::cuda::set_linear_math_mode(math);
        if (const char* attn = std::getenv("H3_DECODE_ATTENTION")) h3::cuda::set_attention_backend(attn);
        const int frames = std::stoi(argv[3]), height = std::stoi(argv[4]), width = std::stoi(argv[5]);
        if (frames < 5 || frames % 17 != 5 || height % 16 || width % 16) throw std::invalid_argument("Invalid decode dimensions");
        h3::Tensor latent({(frames - 5) / 17 * 5 + 2, height / 16, width / 16, 24}, h3::DataType::FP32, h3::Backend::CPU);
        std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
        if (!input || size_t(input.tellg()) != latent.size_bytes()) throw std::runtime_error("Latent size mismatch");
        input.seekg(0); input.read(static_cast<char*>(latent.data()), latent.size_bytes());
        if (!input) throw std::runtime_error("Latent read failed");
        h3::H3VideoVAE model(argv[1]);
        if (const char* tile = std::getenv("H3_VAE_DECODE_TILE")) model.set_decode_tile_size(std::stoi(tile));
        const auto t0 = std::chrono::steady_clock::now();
        auto pixels = model.decode(latent, frames);
        const double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (argc == 9) {
            std::ofstream diagnostic(argv[8], std::ios::binary);
            diagnostic.write(static_cast<const char*>(pixels.data()), pixels.size_bytes());
            if (!diagnostic) throw std::runtime_error("Diagnostic pixel write failed");
        }
        const auto* values = static_cast<const float*>(pixels.data());
        std::vector<uint8_t> bytes(pixels.numel());
        for (int64_t i = 0; i < pixels.numel(); ++i) {
            if (!std::isfinite(values[i])) throw std::runtime_error("Non-finite decoded pixel");
            bytes[i] = static_cast<uint8_t>(std::clamp(values[i] * 255 + .5f, 0.0f, 255.0f));
        }
        std::ofstream output(argv[6], std::ios::binary);
        output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        if (!output) throw std::runtime_error("RGB write failed");
        std::ofstream ppm(argv[7], std::ios::binary);
        ppm << "P6\n" << width << ' ' << height << "\n255\n";
        ppm.write(reinterpret_cast<const char*>(bytes.data()), size_t(height) * width * 3);
        std::cout << "Native tiled VAE decoded " << frames << " frames at " << width << 'x' << height << " in " << decode_s << " s\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
