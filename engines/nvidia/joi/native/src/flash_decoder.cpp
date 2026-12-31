#include "flash_decoder.h"
#include "recavsr_kernels.h"
#include "safetensors.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace joi {

namespace {

inline void ck_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
T* alloc_dev(size_t count, std::vector<void*>& tracker) {
    void* ptr = nullptr;
    ck_cuda(cudaMalloc(&ptr, std::max<size_t>(1, count) * sizeof(T)), "cudaMalloc");
    ck_cuda(cudaMemset(ptr, 0, std::max<size_t>(1, count) * sizeof(T)), "cudaMemset");
    tracker.push_back(ptr);
    return static_cast<T*>(ptr);
}

}  // namespace

FlashDecoderS::~FlashDecoderS() {
    free_workspace();
    free_weights();
}

void FlashDecoderS::free_weights() {
    for (void* p : owned_weights_) {
        if (p) cudaFree(p);
    }
    owned_weights_.clear();
    backbone_.clear();
    refinement_.clear();
}

void FlashDecoderS::free_workspace() {
    for (void* p : owned_ws_) {
        if (p) cudaFree(p);
    }
    owned_ws_.clear();
    backbone_caches_.clear();
    refinement_caches_.clear();
}

void FlashDecoderS::load_safetensors(const std::string& path) {
    free_weights();
    wearact::SafetensorsFile sf;
    if (!sf.open(path)) {
        throw std::runtime_error("Cannot open FlashDecoder safetensors: " + path);
    }

    auto load_bf16 = [&](const std::string& k) -> __nv_bfloat16* {
        void* p = sf.upload_cuda(k, wearact::DType::BF16);
        owned_weights_.push_back(p);
        return static_cast<__nv_bfloat16*>(p);
    };
    auto load_lin = [&](const std::string& pfx, int N, int K) -> Bf16Linear {
        Bf16Linear w;
        w.weight = load_bf16(pfx + ".weight");
        if (sf.has(pfx + ".bias")) w.bias = load_bf16(pfx + ".bias");
        w.N = N;
        w.K = K;
        return w;
    };
    auto load_block = [&](const std::string& pfx) -> FlashDecoderBlockWeights {
        FlashDecoderBlockWeights b;
        b.attn_norm_w = load_bf16(pfx + ".attention_norm.weight");
        b.q_proj = load_lin(pfx + ".attention.query", DIM, DIM);
        b.k_proj = load_lin(pfx + ".attention.key", KV_HEADS * HEAD_DIM, DIM);
        b.v_proj = load_lin(pfx + ".attention.value", KV_HEADS * HEAD_DIM, DIM);
        b.k_norm_w = load_bf16(pfx + ".attention.key_norm.weight");
        b.v_norm_w = load_bf16(pfx + ".attention.value_norm.weight");
        b.o_proj = load_lin(pfx + ".attention.output", DIM, DIM);

        b.ffn_norm_w = load_bf16(pfx + ".feed_forward_norm.weight");
        b.gate_proj = load_lin(pfx + ".feed_forward.gate", HIDDEN, DIM);
        b.up_proj = load_lin(pfx + ".feed_forward.up", HIDDEN, DIM);
        b.down_proj = load_lin(pfx + ".feed_forward.down", DIM, HIDDEN);
        return b;
    };

    latent_proj_ = load_lin("latent_projection", DIM, 48);
    temporal_proj_ = load_lin("temporal_projection", 4 * DIM, DIM);
    spatial_fc1_ = load_lin("spatial_projection.0", HIDDEN, DIM);
    spatial_fc2_ = load_lin("spatial_projection.2", 768, HIDDEN);
    lr_stem_ = load_lin("lr_stem", 48, 768);
    lr_early_proj_ = load_lin("lr_early_projection", DIM, 192);
    lr_late_proj_ = load_lin("lr_late_projection", DIM, 48);

    backbone_.resize(12);
    for (int i = 0; i < 12; ++i) {
        backbone_[i] = load_block("backbone.blocks." + std::to_string(i));
    }
    refinement_.resize(2);
    for (int i = 0; i < 2; ++i) {
        refinement_[i] = load_block("temporal_refinement.blocks." + std::to_string(i));
    }
    std::printf("[flash_decoder] Loaded FlashDecoder-S (12 backbone + 2 refinement blocks) from %s\n", path.c_str());
}

void FlashDecoderS::prepare(int H_lat, int W_lat, int H_out, int W_out) {
    if (H_lat_ == H_lat && W_lat_ == W_lat && H_out_ == H_out && W_out_ == W_out && ws_hidden1_ != nullptr) {
        reset();
        return;
    }
    free_workspace();
    H_lat_ = H_lat;
    W_lat_ = W_lat;
    H_out_ = H_out;
    W_out_ = W_out;
    int HW = H_lat * W_lat;

    ws_lr_unshuf_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * 768, owned_ws_);
    ws_lr_feat48_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * 48, owned_ws_);
    ws_lr_early192_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(HW) * 192, owned_ws_);
    ws_lr_late48_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * 48, owned_ws_);
    ws_lr_early512_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(HW) * DIM, owned_ws_);
    ws_lr_late512_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * DIM, owned_ws_);

    ws_hidden1_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(HW) * DIM, owned_ws_);
    ws_temp2048_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(HW) * 4 * DIM, owned_ws_);
    ws_hidden4_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * DIM, owned_ws_);

    ws_norm_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * DIM, owned_ws_);
    ws_q_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * DIM, owned_ws_);
    ws_k_cur_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * 128, owned_ws_);
    ws_v_cur_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * 128, owned_ws_);
    ws_attn_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * DIM, owned_ws_);
    ws_proj_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * DIM, owned_ws_);
    ws_gate_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * HIDDEN, owned_ws_);
    ws_up_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * HIDDEN, owned_ws_);
    ws_pixels_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(4) * HW * 768, owned_ws_);

    backbone_caches_.resize(backbone_.size());
    for (auto& c : backbone_caches_) {
        c.key = alloc_dev<__nv_bfloat16>(static_cast<size_t>(2) * HW * 128, owned_ws_);
        c.value = alloc_dev<__nv_bfloat16>(static_cast<size_t>(2) * HW * 128, owned_ws_);
        c.stored_frames = 0;
    }
    refinement_caches_.resize(refinement_.size());
    for (auto& c : refinement_caches_) {
        c.key = alloc_dev<__nv_bfloat16>(static_cast<size_t>(8) * HW * 128, owned_ws_);
        c.value = alloc_dev<__nv_bfloat16>(static_cast<size_t>(8) * HW * 128, owned_ws_);
        c.stored_frames = 0;
    }
    reset();
}

void FlashDecoderS::reset() {
    frame_index_ = 0;
    for (auto& c : backbone_caches_) c.stored_frames = 0;
    for (auto& c : refinement_caches_) c.stored_frames = 0;
}

void FlashDecoderS::run_stack(
    wearact::BlasContext& blas,
    const std::vector<FlashDecoderBlockWeights>& blocks,
    std::vector<FDKVCache>& caches,
    __nv_bfloat16* hidden,
    int cur_frames,
    int max_frames,
    cudaStream_t stream) {
    int HW = H_lat_ * W_lat_;
    int cur_tokens = cur_frames * HW;
    int keep_frames = max_frames - cur_frames;
    int temporal_window = max_frames / cur_frames;
    size_t frame_kv_bytes = static_cast<size_t>(HW) * 128 * sizeof(__nv_bfloat16);

    for (size_t i = 0; i < blocks.size(); ++i) {
        const auto& blk = blocks[i];
        auto& cache = caches[i];

        // Trim cache to keep at most `keep_frames`
        if (cache.stored_frames > keep_frames) {
            int drop = cache.stored_frames - keep_frames;
            if (keep_frames > 0) {
                cudaMemcpyAsync(
                    cache.key, cache.key + static_cast<size_t>(drop) * HW * 128,
                    static_cast<size_t>(keep_frames) * frame_kv_bytes, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(
                    cache.value, cache.value + static_cast<size_t>(drop) * HW * 128,
                    static_cast<size_t>(keep_frames) * frame_kv_bytes, cudaMemcpyDeviceToDevice, stream);
            }
            cache.stored_frames = keep_frames;
        }
        int prev_frames = cache.stored_frames;
        int total_frames = prev_frames + cur_frames;

        // 1. Attention RMSNorm + Q, K, V projections
        launch_rmsnorm_eps_bf16(hidden, blk.attn_norm_w, ws_norm_, cur_tokens, DIM, NORM_EPS, stream);
        blas.bf16_gemm(ws_norm_, blk.q_proj.weight, blk.q_proj.bias, ws_q_, cur_tokens, DIM, DIM, stream);
        blas.bf16_gemm(ws_norm_, blk.k_proj.weight, blk.k_proj.bias, ws_k_cur_, cur_tokens, 128, DIM, stream);
        blas.bf16_gemm(ws_norm_, blk.v_proj.weight, blk.v_proj.bias, ws_v_cur_, cur_tokens, 128, DIM, stream);

        // Per-head RMSNorm on K and V (head_dim=64, 2 kv_heads -> cur_tokens * 2 rows of 64)
        launch_rmsnorm_eps_bf16(ws_k_cur_, blk.k_norm_w, ws_k_cur_, cur_tokens * KV_HEADS, HEAD_DIM, NORM_EPS, stream);
        launch_rmsnorm_eps_bf16(ws_v_cur_, blk.v_norm_w, ws_v_cur_, cur_tokens * KV_HEADS, HEAD_DIM, NORM_EPS, stream);

        // Append current unrotated normalized K/V directly to cache buffer
        cudaMemcpyAsync(
            cache.key + static_cast<size_t>(prev_frames) * HW * 128, ws_k_cur_,
            static_cast<size_t>(cur_frames) * frame_kv_bytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(
            cache.value + static_cast<size_t>(prev_frames) * HW * 128, ws_v_cur_,
            static_cast<size_t>(cur_frames) * frame_kv_bytes, cudaMemcpyDeviceToDevice, stream);
        cache.stored_frames = total_frames;

        // GQA Local 2D-Window Attention (with 3D-RoPE 16/24/24 applied on the fly)
        launch_fd_gqa_local_attn_bf16(
            ws_q_, cache.key, cache.value, ws_attn_,
            cur_frames, total_frames, H_lat_, W_lat_,
            HEADS, KV_HEADS, WIN_H, WIN_W, cur_frames, temporal_window, stream);

        // Output projection + residual
        blas.bf16_gemm(ws_attn_, blk.o_proj.weight, blk.o_proj.bias, ws_proj_, cur_tokens, DIM, DIM, stream);
        launch_add_inplace_bf16(hidden, ws_proj_, static_cast<int64_t>(cur_tokens) * DIM, stream);

        // 2. FeedForward RMSNorm + SwiGLU + residual
        launch_rmsnorm_eps_bf16(hidden, blk.ffn_norm_w, ws_norm_, cur_tokens, DIM, NORM_EPS, stream);
        blas.bf16_gemm(ws_norm_, blk.gate_proj.weight, blk.gate_proj.bias, ws_gate_, cur_tokens, HIDDEN, DIM, stream);
        blas.bf16_gemm(ws_norm_, blk.up_proj.weight, blk.up_proj.bias, ws_up_, cur_tokens, HIDDEN, DIM, stream);
        launch_swiglu_mul_bf16(ws_gate_, ws_up_, ws_gate_, static_cast<int64_t>(cur_tokens) * HIDDEN, stream);
        blas.bf16_gemm(ws_gate_, blk.down_proj.weight, blk.down_proj.bias, ws_proj_, cur_tokens, DIM, HIDDEN, stream);
        launch_add_inplace_bf16(hidden, ws_proj_, static_cast<int64_t>(cur_tokens) * DIM, stream);
    }
}

int FlashDecoderS::decode_step(
    wearact::BlasContext& blas,
    const __nv_bfloat16* latent_frame,
    const __nv_bfloat16* lq_cthw,
    int t_offset, int T_blk,
    float* out_rgb_f32,
    cudaStream_t stream) {
    int HW = H_lat_ * W_lat_;
    bool first = (frame_index_ == 0);
    int F_rgb = first ? 1 : 4;

    // 1. Encode LR conditioning
    launch_fd_lr_unshuffle16(lq_cthw, t_offset, F_rgb, T_blk, H_lat_ * 16, W_lat_ * 16, ws_lr_unshuf_, stream);
    blas.bf16_gemm(ws_lr_unshuf_, lr_stem_.weight, lr_stem_.bias, ws_lr_feat48_, F_rgb * HW, 48, 768, stream);
    launch_fd_lr_group4(ws_lr_feat48_, ws_lr_early192_, ws_lr_late48_, H_lat_, W_lat_, first, stream);
    blas.bf16_gemm(ws_lr_early192_, lr_early_proj_.weight, lr_early_proj_.bias, ws_lr_early512_, HW, DIM, 192, stream);
    blas.bf16_gemm(ws_lr_late48_, lr_late_proj_.weight, lr_late_proj_.bias, ws_lr_late512_, 4 * HW, DIM, 48, stream);

    // 2. Latent projection + LR early + 12 Backbone blocks
    blas.bf16_gemm(latent_frame, latent_proj_.weight, latent_proj_.bias, ws_hidden1_, HW, DIM, 48, stream);
    launch_add_inplace_bf16(ws_hidden1_, ws_lr_early512_, static_cast<int64_t>(HW) * DIM, stream);
    run_stack(blas, backbone_, backbone_caches_, ws_hidden1_, 1, 2, stream);

    // 3. Temporal upsample 1 -> 4 frames + LR late + 2 Refinement blocks
    blas.bf16_gemm(ws_hidden1_, temporal_proj_.weight, temporal_proj_.bias, ws_temp2048_, HW, 4 * DIM, DIM, stream);
    launch_fd_temporal_reorder(ws_temp2048_, ws_hidden4_, HW, DIM, stream);
    launch_add_inplace_bf16(ws_hidden4_, ws_lr_late512_, static_cast<int64_t>(4) * HW * DIM, stream);
    run_stack(blas, refinement_, refinement_caches_, ws_hidden4_, 4, 8, stream);

    // 4. Spatial MLP (512 -> 2048 -> SiLU -> 768) + PixelShuffle 16x16 + Crop -> FP32 [F_rgb, 3, H_out, W_out] in [0, 1]
    blas.bf16_gemm(ws_hidden4_, spatial_fc1_.weight, spatial_fc1_.bias, ws_gate_, 4 * HW, HIDDEN, DIM, stream);
    wearact::launch_silu_inplace_bf16(ws_gate_, static_cast<int64_t>(4) * HW * HIDDEN, stream);
    blas.bf16_gemm(ws_gate_, spatial_fc2_.weight, spatial_fc2_.bias, ws_pixels_, 4 * HW, 768, HIDDEN, stream);
    launch_fd_pixel_shuffle16_crop_f32(ws_pixels_, out_rgb_f32, H_lat_, W_lat_, H_out_, W_out_, first, stream);

    ++frame_index_;
    return F_rgb;
}

}  // namespace joi
