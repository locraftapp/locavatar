#include "joyai_dit.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace joyai;

int main(int argc, char** argv) {
    if (argc < 7) {
        fprintf(stderr, "Usage: %s <dit.safetensors> <in_lat.bin> <in_ref.bin> <in_txt.bin> <H> <W> <S_txt> <out_pred1.bin> <out_pred2.bin>\n", argv[0]);
        return 1;
    }
    const std::string ckpt = argv[1];
    const std::string lat_p = argv[2];
    const std::string ref_p = argv[3];
    const std::string txt_p = argv[4];
    const int H = std::atoi(argv[5]);
    const int W = std::atoi(argv[6]);
    const int S_txt = std::atoi(argv[7]);
    const std::string out1_p = argv[8];
    const std::string out2_p = argv[9];

    BlasContext blas;
    JoyAIDiT dit;
    auto t0 = std::chrono::steady_clock::now();
    dit.load(ckpt, &blas);
    cudaDeviceSynchronize();
    printf("[test_joyai_dit] Loaded 40-block DiT in %.2fs\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    auto load_f32_to_bf16_dev = [](const std::string& p, size_t n) {
        std::vector<float> h_f(n);
        std::ifstream(p, std::ios::binary).read(reinterpret_cast<char*>(h_f.data()), n * 4);
        std::vector<__nv_bfloat16> h_b(n);
        for (size_t i = 0; i < n; ++i) h_b[i] = __float2bfloat16(h_f[i]);
        __nv_bfloat16* d = nullptr;
        cudaMalloc(&d, n * 2);
        cudaMemcpy(d, h_b.data(), n * 2, cudaMemcpyHostToDevice);
        return d;
    };

    const size_t lat_n = size_t(64) * H * W;
    __nv_bfloat16* d_lat = load_f32_to_bf16_dev(lat_p, lat_n);
    __nv_bfloat16* d_ref = load_f32_to_bf16_dev(ref_p, lat_n);
    __nv_bfloat16* d_txt = load_f32_to_bf16_dev(txt_p, size_t(S_txt) * 4096);
    __nv_bfloat16* d_out = nullptr;
    cudaMalloc(&d_out, lat_n * 2);

    cudaStream_t stream = nullptr;

    // Pass 1: chunk 0 denoise (no cache)
    DitForwardArgs a1;
    a1.hidden_cthw = d_lat;
    a1.ref_video_cthw = d_ref;
    a1.T = 1; a1.H = H; a1.W = W;
    a1.timestep = 1000.0f;
    a1.prompt_embeds = d_txt;
    a1.S_txt = S_txt;
    a1.current_temporal_ids = {0};
    a1.kv_mode = KvCacheMode::Reuse;
    a1.kv_chunk_id = 0;
    a1.kv_cache_pre_rope = true;
    a1.skip_text_stream = false;
    a1.out_cthw = d_out;

    auto s1 = std::chrono::steady_clock::now();
    dit.forward(a1, stream);
    cudaDeviceSynchronize();
    double dt1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - s1).count();
    printf("[test_joyai_dit] Pass 1 (denoise chunk 0, %dx%d, S_txt=%d): %.3fs\n", H, W, S_txt, dt1);

    auto dump_bf16_to_f32 = [](const __nv_bfloat16* d, size_t n, const std::string& p) {
        std::vector<__nv_bfloat16> hb(n);
        cudaMemcpy(hb.data(), d, n * 2, cudaMemcpyDeviceToHost);
        std::vector<float> hf(n);
        for (size_t i = 0; i < n; ++i) hf[i] = __bfloat162float(hb[i]);
        std::ofstream(p, std::ios::binary).write(reinterpret_cast<const char*>(hf.data()), n * 4);
    };
    dump_bf16_to_f32(d_out, lat_n, out1_p);

    // Pass 2: store chunk 0 KV (skip_text_stream=true), then Pass 3: chunk 1 reuse!
    DitForwardArgs a_store;
    a_store.hidden_cthw = d_lat;
    a_store.T = 1; a_store.H = H; a_store.W = W;
    a_store.timestep = 0.0f;
    a_store.prompt_embeds = d_txt;
    a_store.S_txt = S_txt;
    a_store.current_temporal_ids = {0};
    a_store.kv_mode = KvCacheMode::Store;
    a_store.kv_chunk_id = 0;
    a_store.kv_cache_pre_rope = true;
    a_store.skip_text_stream = true;
    a_store.out_cthw = d_out;
    dit.forward(a_store, stream);

    DitForwardArgs a2 = a1;
    a2.timestep = 837.5f;
    a2.current_temporal_ids = {1};
    a2.cached_temporal_ids = {0};
    a2.kv_mode = KvCacheMode::Reuse;
    a2.kv_chunk_id = 1;
    a2.kv_selected_chunk_ids = {0};
    auto s2 = std::chrono::steady_clock::now();
    dit.forward(a2, stream);
    cudaDeviceSynchronize();
    double dt2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - s2).count();
    printf("[test_joyai_dit] Pass 2 (denoise chunk 1 with KV cache reuse): %.3fs\n", dt2);
    dump_bf16_to_f32(d_out, lat_n, out2_p);
    return 0;
}
