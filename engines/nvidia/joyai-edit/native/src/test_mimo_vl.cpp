#include "mimo_vl.h"
#include "qwen2_tokenizer.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

using namespace joyai;

int main(int argc, char** argv) {
    if (argc < 8) {
        fprintf(stderr, "Usage: %s <mimo_dir> <mimo_int4.safetensors> <rgb_u8.bin> <W> <H> <prompt> <out_embeds_f32.bin> [pe=0|1]\n", argv[0]);
        return 1;
    }
    const std::string mimo_dir = argv[1];
    const std::string mimo_ckpt = argv[2];
    const std::string rgb_path = argv[3];
    const int W = std::atoi(argv[4]);
    const int H = std::atoi(argv[5]);
    const std::string prompt = argv[6];
    const std::string out_path = argv[7];
    const bool do_pe = (argc >= 9 && std::atoi(argv[8]) != 0);

    // Quick tokenizer check
    Qwen2Tokenizer tok;
    if (!tok.load(mimo_dir)) {
        fprintf(stderr, "Failed to load tokenizer\n");
        return 1;
    }
    auto ids = tok.encode("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" + prompt + "<|im_end|>\n");
    printf("[test_mimo_vl] Tokenized (%zu ids):", ids.size());
    for (size_t i = 0; i < std::min<size_t>(16, ids.size()); ++i) printf(" %d", ids[i]);
    printf("\n");

    std::vector<uint8_t> rgb(size_t(W) * H * 3);
    std::ifstream(rgb_path, std::ios::binary).read(reinterpret_cast<char*>(rgb.data()), rgb.size());

    BlasContext blas;
    MimoVLEncoder mimo;
    auto t0 = std::chrono::steady_clock::now();
    mimo.load(mimo_dir, mimo_ckpt, &blas);
    cudaDeviceSynchronize();
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[test_mimo_vl] Loaded MiMo-VL-7B INT4 in %.2fs\n", load_s);

    RgbImageView view{rgb.data(), W, H};
    auto res = mimo.encode_for_joyai(prompt, view, do_pe, {view}, 1024, nullptr);
    printf("[test_mimo_vl] Encoded seq_len=%d in %.3fs | prompt='%s'\n",
           res.seq_len, res.encode_s, res.effective_prompt.c_str());

    std::vector<float> out_f32(res.prompt_embeds_cpu.size());
    for (size_t i = 0; i < out_f32.size(); ++i) out_f32[i] = __bfloat162float(res.prompt_embeds_cpu[i]);
    std::ofstream(out_path, std::ios::binary).write(reinterpret_cast<const char*>(out_f32.data()), out_f32.size() * 4);
    mimo.unload();
    return 0;
}
