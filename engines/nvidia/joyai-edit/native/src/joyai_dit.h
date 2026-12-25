#pragma once

#include "cuda_ops.h"
#include "safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace joyai {

enum class KvCacheMode : uint8_t {
    None = 0,
    Store = 1,
    Reuse = 2,
    ReuseStore = 3,
};

struct DitForwardArgs {
    const __nv_bfloat16* hidden_cthw = nullptr;       // [64, T, H, W]
    const __nv_bfloat16* ref_video_cthw = nullptr;    // optional [64, T, H, W]
    int T = 1, H = 0, W = 0;
    float timestep = 0.0f;
    const __nv_bfloat16* prompt_embeds = nullptr;     // [S_txt, 4096]
    int S_txt = 0;

    std::vector<int> current_temporal_ids;            // length T
    std::vector<int> cached_temporal_ids;             // length = number of pre_rope cached frames
    KvCacheMode kv_mode = KvCacheMode::None;
    int kv_chunk_id = 0;
    std::vector<int> kv_selected_chunk_ids;
    bool kv_cache_pre_rope = true;
    bool is_extra_ref_image = false;                  // true -> SOURCE_ID_EXTRA_REF_IMAGE (2.0), else TARGET (0.0)
    bool skip_text_stream = false;

    __nv_bfloat16* out_cthw = nullptr;                // [64, T, H, W]
};

// Pure C++/CUDA Causal MMDiT for JoyAI-Video-Edit-1.1 (FP8-Img + INT4-Txt, zero PyTorch).
class JoyAIDiT {
public:
    JoyAIDiT();
    ~JoyAIDiT();
    JoyAIDiT(const JoyAIDiT&) = delete;
    JoyAIDiT& operator=(const JoyAIDiT&) = delete;

    // Load joyai_video_edit_1101_face++_4090.safetensors directly via POSIX mmap.
    void load(const std::string& safetensors_path, BlasContext* blas);

    void reset_kv_cache();
    void evict_kv_cache(const std::set<int>& keep_ids);
    void release_scratch();

    void forward(const DitForwardArgs& args, cudaStream_t stream);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace joyai
