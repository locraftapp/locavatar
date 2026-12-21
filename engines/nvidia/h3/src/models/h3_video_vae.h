#pragma once
#include "model_loader.h"
#include <functional>
#include <unordered_map>
#include <unordered_set>

namespace h3 {
class H3VideoVAE {
public:
    explicit H3VideoVAE(const std::string& path);
    using Progress = std::function<void(int, const Tensor&)>;
    // Decode normalized diffusion latents [T,H,W,24] to raw 4T pixel frames.
    // Returns CUDA FP32 RGB [4T,16H,16W,3] in [0,1].
    Tensor decode_chunk(const Tensor& latents, const Progress& progress = {}, bool finalize = true);
    // CPU raw decoder values, before ImageNet de-normalization and clipping.
    Tensor decode_tiled_chunk(const Tensor& latents);
    // GPU-native tiled decode returning raw CUDA FP32 [4T,16H,16W,3] before denorm/clip.
    Tensor decode_tiled_chunk_gpu(const Tensor& latents_gpu);
    // Pre-upload decoder weights (and optional tile RoPE tables) onto GPU on the
    // current stream so subsequent worker-stream decodes perform zero weight uploads.
    void warmup_decoder_weights(int latent_t = 7, int tile_h = 0, int tile_w = 0);
    // Decoder-only spatial tile size in latent pixels. 16 is conservative;
    // larger values reduce repeated transformer work when VRAM allows.
    void set_decode_tile_size(int latent_pixels);
    // Opt-in FP16-input/FP32-accumulate GEMM for the standard decoder.  The
    // environment variable remains supported for frozen benchmark recipes.
    void set_fp16_gemm(bool enabled) { fp16_gemm_ = enabled; }
    // CPU-only preparation, before any decode. The caller must join
    // its worker before accessing this instance. Standard decoder only;
    // insufficient payload budget leaves the ordinary loading path intact.
    void prepare_decoder_host_weights(size_t budget_bytes,
        const std::function<void(size_t)>& progress = {});
    size_t host_preload_bytes() const { return host_preload_bytes_; }
    size_t host_preload_remaining_bytes() const { return host_preload_remaining_bytes_; }
    size_t host_preload_hits() const { return host_preload_hits_; }
    bool host_preload_is_mapped() const { return host_preload_mapped_; }
    size_t host_preload_mapped_page_bytes() const { return host_preload_mapped_page_bytes_; }
    // Apply released model's 7-latent chunks, 5-latent stride, crop/blend.
    // Input and output reside on CPU. Frame count must be 17n+5.
    Tensor decode(const Tensor& latents, int num_frames);
    // Streaming equivalent of decode(): decodes one 7-latent window [7,H,W,24],
    // blends its leading 5 frames with `overlap`, updates `overlap` with its trailing
    // 5 frames, and returns denormalized [emitted,16H,16W,3] in [0,1] (17 frames for
    // intermediate windows, up to 22 frames when is_last=true). Bit-exact with decode().
    Tensor decode_streaming_window(const Tensor& window_7, Tensor& overlap, bool is_last, int max_frames);
    // GPU-accelerated streaming decode returning CPU UINT8 RGB24 [emitted,16H,16W,3].
    // For single-tile resolutions (H,W <= decode_tile_size), keeps overlap blending,
    // ImageNet denorm, and FP32->UINT8 packing on GPU to avoid 50MB FP32 D2H copies.
    Tensor decode_streaming_window_rgb24(const Tensor& window_7, Tensor& overlap, bool is_last, int max_frames);
    bool is_fast_decoder() const { return fast_decoder_; }
    bool is_sol_noncausal_decoder() const { return sol_noncausal_decoder_; }
    // RGB CPU float [H,W,3] in [0,1] -> posterior mean [1,H/16,W/16,24].
    Tensor encode_image(const Tensor& rgb, bool sample_posterior = false);
    Tensor encode_image_chunk(const Tensor& normalized_nchw, bool moments = false);
    Tensor encode_video(const Tensor& rgb, bool sample_posterior = false); // CPU [F,H,W,3], F=17n+5
    Tensor encode_video_chunk(const Tensor& normalized_ncthw, bool moments = false); // one causal spatial/temporal tile
private:
    Tensor sample_reference(const Tensor& moments);
    SafetensorsLoader weights_;
    bool fast_decoder_ = false;
    bool sol_noncausal_decoder_ = false;
    int decoder_blocks_ = 36;
    int decode_tile_size_ = 16;
    bool fp16_gemm_ = false;
    bool cache_weights_ = false;
    std::unordered_map<std::string,Tensor> device_weights_;
    std::unordered_map<std::string,Tensor> host_weights_;
    std::unordered_set<std::string> mapped_host_weights_;
    Tensor rope_inv_gpu_;
    std::unordered_map<uint64_t, Tensor> rope_pos_cache_;
    const Tensor& get_rope_inv_gpu();
    const Tensor& get_rope_positions_gpu(int t, int h, int w);
    const Tensor& get_sol_rope_positions_gpu(int t, int h, int w, int nb, bool odd_layer);
    Tensor decode_sol_noncausal_gpu(const Tensor& latents_gpu, bool finalize);
    bool host_preload_mapped_ = false;
    size_t host_preload_mapped_page_bytes_ = 0;
    size_t host_preload_bytes_ = 0, host_preload_remaining_bytes_ = 0, host_preload_hits_ = 0;
    struct FastVaeScratch {
        int t = 0, h = 0, w = 0, tokens = 0;
        Tensor positions, inv;
        Tensor norm_bf16, qkv_bf16, q_bf16, k_bf16, v_bf16, branch_bf16, ff_bf16, act_bf16;
        Tensor sol_attended_bf16, sol_wq, sol_wk, sol_wv;
        int sol_win_cap = 0;
        std::unordered_map<std::string, std::pair<Tensor, float>> fp8_weights;
    } fast_scratch_;
    Tensor load_weight(const std::string& name);
    Tensor project(const Tensor& x, const std::string& prefix);
    Tensor norm(const Tensor& x, const std::string& prefix);
    Tensor load_float(const std::string& name);
    std::string map_name(const std::string& name) const;
};
}
