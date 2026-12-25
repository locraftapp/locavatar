#pragma once

#include "cuda_ops.h"
#include "qwen2_tokenizer.h"
#include "safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace joyai {

struct RgbImageView {
    const uint8_t* data = nullptr;  // RGB uint8 [H, W, 3]
    int width = 0;
    int height = 0;
};

struct MimoEncodeResult {
    std::vector<__nv_bfloat16> prompt_embeds_cpu;  // [seq_len, 4096] BF16 on host
    int seq_len = 0;
    std::string effective_prompt;
    double encode_s = 0.0;
};

// Pure C++/CUDA MiMo-VL-7B (Qwen2.5-VL-7B: BF16 32L ViT + INT4-g128 36L LLM + CPU-mmap embed_tokens).
// Zero PyTorch, zero Python! Peak VRAM ~5.0 GiB; loads via mmap in ~1.5s.
class MimoVLEncoder {
public:
    MimoVLEncoder();
    ~MimoVLEncoder();
    MimoVLEncoder(const MimoVLEncoder&) = delete;
    MimoVLEncoder& operator=(const MimoVLEncoder&) = delete;

    // Load tokenizer from mimo_dir and weights from mimo_int4_safetensors (can be unloaded via unload() to free 100% GPU VRAM!).
    void load(const std::string& mimo_dir, const std::string& mimo_int4_safetensors, BlasContext* blas);
    void unload();

    // Encode (anchor_frame, prompt) into JoyAI DiT prompt_embeds [seq_len, 4096] BF16.
    // When enhance_prompt=true and prompt has <45 words, runs built-in MiMo-VL PE over pe_frames first.
    MimoEncodeResult encode_for_joyai(
        const std::string& prompt,
        const RgbImageView& anchor_frame,
        bool enhance_prompt,
        const std::vector<RgbImageView>& pe_frames,
        int max_seq_len,
        cudaStream_t stream);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace joyai
