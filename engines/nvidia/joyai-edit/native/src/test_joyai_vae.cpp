#include "joyai_vae.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace joyai;

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <vae_dir> <in_rgb_u8.bin> <T> <H> <W> <out_lat_f32.bin> <out_px_f32.bin>\n", argv[0]);
        return 1;
    }
    const std::string vae_dir = argv[1];
    const std::string in_path = argv[2];
    const int T = std::atoi(argv[3]);
    const int H = std::atoi(argv[4]);
    const int W = std::atoi(argv[5]);
    const std::string out_lat_path = argv[6];
    const std::string out_px_path = argv[7];

    BlasContext blas;
    JoyAIVae vae;
    auto t0 = std::chrono::steady_clock::now();
    vae.load(vae_dir, &blas);
    cudaDeviceSynchronize();
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[test_joyai_vae] Loaded XVAE in %.2fs\n", load_s);

    std::ifstream ifs(in_path, std::ios::binary);
    std::vector<uint8_t> h_rgb(size_t(T) * H * W * 3);
    ifs.read(reinterpret_cast<char*>(h_rgb.data()), h_rgb.size());

    uint8_t* d_rgb = nullptr;
    cudaMalloc(&d_rgb, h_rgb.size());
    cudaMemcpy(d_rgb, h_rgb.data(), h_rgb.size(), cudaMemcpyHostToDevice);

    const int lat_h = (H * 2 / 3) / vae.ffactor_spatial();
    const int lat_w = (W * 2 / 3) / vae.ffactor_spatial();
    const int T_lat = 1 + (T > 1 ? ((T - 1 + 7) / 8) : 0);
    __nv_bfloat16* d_lat = nullptr;
    cudaMalloc(&d_lat, size_t(64) * T_lat * lat_h * lat_w * 2);

    cudaStream_t stream = nullptr;
    auto te0 = std::chrono::steady_clock::now();
    int got_tlat = vae.encode_u8_to_latent(d_rgb, T, H, W, true, true, 42, d_lat, stream);
    cudaDeviceSynchronize();
    double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();

    __nv_bfloat16* d_px = nullptr;
    cudaMalloc(&d_px, size_t(T) * H * W * 3 * 2);
    auto td0 = std::chrono::steady_clock::now();
    int got_tpx = vae.decode_latent(d_lat, got_tlat, lat_h, lat_w, true, d_px, nullptr, stream);
    cudaDeviceSynchronize();
    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    printf("[test_joyai_vae] T_lat=%d (%dx%d) enc=%.3fs | T_px=%d dec=%.3fs\n", got_tlat, lat_h, lat_w, enc_s, got_tpx, dec_s);

    // Dump lat & px as FP32 for exact Python parity check
    std::vector<__nv_bfloat16> h_lat_bf(size_t(64) * got_tlat * lat_h * lat_w);
    cudaMemcpy(h_lat_bf.data(), d_lat, h_lat_bf.size() * 2, cudaMemcpyDeviceToHost);
    std::vector<float> h_lat_f32(h_lat_bf.size());
    for (size_t i = 0; i < h_lat_bf.size(); ++i) h_lat_f32[i] = __bfloat162float(h_lat_bf[i]);
    std::ofstream(out_lat_path, std::ios::binary).write(reinterpret_cast<const char*>(h_lat_f32.data()), h_lat_f32.size() * 4);

    std::vector<__nv_bfloat16> h_px_bf(size_t(got_tpx) * H * W * 3);
    cudaMemcpy(h_px_bf.data(), d_px, h_px_bf.size() * 2, cudaMemcpyDeviceToHost);
    std::vector<float> h_px_f32(h_px_bf.size());
    for (size_t i = 0; i < h_px_bf.size(); ++i) h_px_f32[i] = __bfloat162float(h_px_bf[i]);
    std::ofstream(out_px_path, std::ios::binary).write(reinterpret_cast<const char*>(h_px_f32.data()), h_px_f32.size() * 4);
    return 0;
}
