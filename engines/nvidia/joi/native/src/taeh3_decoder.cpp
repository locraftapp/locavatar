#include "taeh3_decoder.h"
#include "joi_h3_kernels.h"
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
    ck_cuda(cudaMalloc(&ptr, std::max<size_t>(1, count) * sizeof(T)), "taeh3 cudaMalloc");
    ck_cuda(cudaMemset(ptr, 0, std::max<size_t>(1, count) * sizeof(T)), "taeh3 cudaMemset");
    tracker.push_back(ptr);
    return static_cast<T*>(ptr);
}

}  // namespace

TAEH3DecoderNative::~TAEH3DecoderNative() {
    free_workspace();
    free_weights();
}

void TAEH3DecoderNative::free_weights() {
    for (void* p : owned_weights_) {
        if (p) cudaFree(p);
    }
    owned_weights_.clear();
}

void TAEH3DecoderNative::free_workspace() {
    for (void* p : owned_ws_) {
        if (p) cudaFree(p);
    }
    owned_ws_.clear();
    for (int i = 0; i < 9; ++i) {
        history_[i] = nullptr;
        has_history_[i] = false;
    }
    ws_a_ = ws_b_ = ws_cat_ = ws_col_ = ws_mc_ = nullptr;
}

void TAEH3DecoderNative::load_safetensors(const std::string& path) {
    free_weights();
    wearact::SafetensorsFile sf;
    if (!sf.open(path)) {
        throw std::runtime_error("Cannot open TAEH3 safetensors: " + path);
    }

    auto load_bf16 = [&](const std::string& k) -> __nv_bfloat16* {
        void* p = sf.upload_cuda(k, wearact::DType::BF16);
        owned_weights_.push_back(p);
        return static_cast<__nv_bfloat16*>(p);
    };
    auto load_conv = [&](const std::string& pfx, int C_out, int C_in) -> Conv2dWeights {
        Conv2dWeights w;
        w.weight = load_bf16(pfx + ".weight");
        if (sf.has(pfx + ".bias")) w.bias = load_bf16(pfx + ".bias");
        w.C_out = C_out;
        w.C_in = C_in;
        return w;
    };
    auto load_mb = [&](int layer_idx, int C) -> MemBlockWeights {
        std::string pfx = "decoder." + std::to_string(layer_idx) + ".conv";
        MemBlockWeights mb;
        mb.c0 = load_conv(pfx + ".0", C, 2 * C);
        mb.c1 = load_conv(pfx + ".2", C, C);
        mb.c2 = load_conv(pfx + ".4", C, C);
        return mb;
    };

    dec1_ = load_conv("decoder.1", 256, 24);
    mb_[0] = load_mb(3, 256);
    mb_[1] = load_mb(4, 256);
    mb_[2] = load_mb(5, 256);
    // Note: decoder.7.conv.weight has shape [256, 256, 1, 1] (stride=1); if larger, take last 256 rows (taehv patch_tgrow_layers).
    // On taeh3.safetensors, decoder.7.conv.weight is already [256, 256, 1, 1]!
    tgrow_[0] = load_conv("decoder.7.conv", 256, 256);
    down_[0] = load_conv("decoder.8", 128, 256);

    mb_[3] = load_mb(9, 128);
    mb_[4] = load_mb(10, 128);
    mb_[5] = load_mb(11, 128);
    tgrow_[1] = load_conv("decoder.13.conv", 256, 128);
    down_[1] = load_conv("decoder.14", 64, 128);

    mb_[6] = load_mb(15, 64);
    mb_[7] = load_mb(16, 64);
    mb_[8] = load_mb(17, 64);
    tgrow_[2] = load_conv("decoder.19.conv", 128, 64);
    down_[2] = load_conv("decoder.20", 64, 64);
    dec22_ = load_conv("decoder.22", 12, 64);

    std::printf("[taeh3_native] Loaded TAEH3 decoder (9 MemBlocks + 3 TGrow) from %s\n", path.c_str());
}

void TAEH3DecoderNative::prepare(int H_lat, int W_lat, int max_T_lat) {
    if (H_lat_ == H_lat && W_lat_ == W_lat && max_T_lat_ == max_T_lat && ws_a_ != nullptr) {
        reset();
        return;
    }
    free_workspace();
    H_lat_ = H_lat;
    W_lat_ = W_lat;
    max_T_lat_ = max_T_lat;

    // Max activation size across stages:
    // Stage 0: T=5,   C=256, H=H_lat,   W=W_lat   -> 5 * 256 * 880 = 1.1M
    // Stage 1: T=5,   C=128, H=2*H_lat, W=2*W_lat -> 5 * 128 * 3520 = 2.2M
    // Stage 2: T=10,  C=64,  H=4*H_lat, W=4*W_lat -> 10 * 64 * 14080 = 9.0M
    // Stage 3: T=20,  C=64,  H=8*H_lat, W=8*W_lat -> 20 * 64 * 56320 = 72M (process 1 frame or small microbatch for Stage 3!)
    // Actually 72M bf16 = 144 MB, and im2col for T=20 Stage 3 would be 72M * 9 = 1.3 GB!
    // Process Conv3x3 in temporal microbatches of at most 4 frames when H*W is large -> scratch stays <= 160 MB!!
    size_t max_act = static_cast<size_t>(max_T_lat * 4) * 64 * (H_lat * 8) * (W_lat * 8);
    max_act = std::max(max_act, static_cast<size_t>(max_T_lat * 2) * 128 * (H_lat * 4) * (W_lat * 4));
    ws_a_ = alloc_dev<__nv_bfloat16>(max_act, owned_ws_);
    ws_b_ = alloc_dev<__nv_bfloat16>(max_act, owned_ws_);
    // MemBlock cat max: Stage 2 has T=10, 2*C=128, 4*H_lat*4*W_lat -> 18M bf16 = 36 MB
    size_t max_cat = static_cast<size_t>(max_T_lat * 2) * 128 * (H_lat * 4) * (W_lat * 4);
    max_cat = std::max(max_cat, static_cast<size_t>(max_T_lat) * 512 * (H_lat * 2) * (W_lat * 2));
    ws_cat_ = alloc_dev<__nv_bfloat16>(max_cat, owned_ws_);

    // im2col max for 1 microbatch: max(10*14080*128*9 = 162M -> use mb=4 -> 65M bf16 = 130 MB; Stage 3 mb=4: 4*56320*64*9 = 130M bf16 = 260 MB; mb=2 -> 130 MB!)
    size_t max_col = std::max<size_t>(
        static_cast<size_t>(2) * (H_lat * 8) * (W_lat * 8) * 64 * 9,
        static_cast<size_t>(max_T_lat) * (H_lat * 2) * (W_lat * 2) * 256 * 9);
    max_col = std::max(max_col, static_cast<size_t>(4) * (H_lat * 4) * (W_lat * 4) * 128 * 9);
    ws_col_ = alloc_dev<__nv_bfloat16>(max_col, owned_ws_);

    size_t max_mc = std::max<size_t>(
        static_cast<size_t>(2) * (H_lat * 8) * (W_lat * 8) * 128,
        static_cast<size_t>(max_T_lat * 2) * (H_lat * 4) * (W_lat * 4) * 256);
    ws_mc_ = alloc_dev<__nv_bfloat16>(max_mc, owned_ws_);

    // Causal memory buffers for the 9 MemBlocks (single frame each)
    for (int i = 0; i < 3; ++i) history_[i] = alloc_dev<__nv_bfloat16>(static_cast<size_t>(256) * H_lat * W_lat, owned_ws_);
    for (int i = 3; i < 6; ++i) history_[i] = alloc_dev<__nv_bfloat16>(static_cast<size_t>(128) * (H_lat * 2) * (W_lat * 2), owned_ws_);
    for (int i = 6; i < 9; ++i) history_[i] = alloc_dev<__nv_bfloat16>(static_cast<size_t>(64) * (H_lat * 4) * (W_lat * 4), owned_ws_);
    reset();
}

void TAEH3DecoderNative::reset() {
    for (int i = 0; i < 9; ++i) has_history_[i] = false;
}

void TAEH3DecoderNative::run_conv3x3(
    wearact::BlasContext& blas,
    const Conv2dWeights& w,
    const __nv_bfloat16* in_tchw,
    const __nv_bfloat16* skip_tchw,
    __nv_bfloat16* out_tchw,
    int T, int H, int W, bool relu,
    cudaStream_t stream) {
    int HW = H * W;
    int K = w.C_in * 9;
    // Choose microbatch size so im2col fits comfortably in ws_col_ (<= 130 MB)
    int mb = T;
    if (HW >= 30000) mb = std::min(T, 2);
    else if (HW >= 8000) mb = std::min(T, 4);

    for (int t0 = 0; t0 < T; t0 += mb) {
        int tb = std::min(mb, T - t0);
        const __nv_bfloat16* x_sub = in_tchw + static_cast<size_t>(t0) * w.C_in * HW;
        const __nv_bfloat16* s_sub = skip_tchw ? (skip_tchw + static_cast<size_t>(t0) * w.C_out * HW) : nullptr;
        __nv_bfloat16* y_sub = out_tchw + static_cast<size_t>(t0) * w.C_out * HW;

        launch_conv2d_3x3_im2col_bf16(x_sub, ws_col_, tb, w.C_in, H, W, stream);
        blas.bf16_gemm(ws_col_, w.weight, w.bias, ws_mc_, tb * HW, w.C_out, K, stream);
        launch_tchw_from_mc_bf16(ws_mc_, s_sub, y_sub, tb, w.C_out, HW, relu, stream);
    }
}

void TAEH3DecoderNative::run_memblock(
    wearact::BlasContext& blas,
    const MemBlockWeights& mb,
    int hist_idx,
    __nv_bfloat16* x_tchw,
    int T, int C, int H, int W,
    cudaStream_t stream) {
    int HW = H * W;
    // 1. Concat [x, memory] -> ws_cat_ [T, 2*C, H, W]
    launch_taeh3_mem_concat_bf16(
        x_tchw, has_history_[hist_idx] ? history_[hist_idx] : nullptr,
        ws_cat_, T, C, HW, stream);
    // Save last frame of x into history_[hist_idx]
    cudaMemcpyAsync(
        history_[hist_idx],
        x_tchw + static_cast<size_t>(T - 1) * C * HW,
        static_cast<size_t>(C) * HW * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, stream);
    has_history_[hist_idx] = true;

    // 2. Conv0 (2*C -> C, ReLU) -> ws_b_, Conv1 (C -> C, ReLU) -> ws_cat_ (reused!), Conv2 (C -> C, + x_tchw, ReLU) -> ws_b_, copy back to x_tchw
    run_conv3x3(blas, mb.c0, ws_cat_, nullptr, ws_b_, T, H, W, true, stream);
    run_conv3x3(blas, mb.c1, ws_b_, nullptr, ws_cat_, T, H, W, true, stream);
    run_conv3x3(blas, mb.c2, ws_cat_, x_tchw, ws_b_, T, H, W, true, stream);
    cudaMemcpyAsync(x_tchw, ws_b_, static_cast<size_t>(T) * C * HW * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
}

void TAEH3DecoderNative::run_tgrow(
    wearact::BlasContext& blas,
    const Conv2dWeights& w,
    const __nv_bfloat16* in_tchw,
    __nv_bfloat16* out_tchw,
    int T, int stride, int C, int H, int W,
    cudaStream_t stream) {
    // 1x1 conv: in_tchw [T, C, HW] -> transpose each frame [HW, C] -> GEMM [HW, stride*C] -> reorder [T*stride, C, HW]
    int HW = H * W;
    int mb = (HW >= 30000) ? std::min(T, 2) : T;
    for (int t0 = 0; t0 < T; t0 += mb) {
        int tb = std::min(mb, T - t0);
        // Reuse conv2d layout: copy [tb, C, HW] -> [tb*HW, C] in ws_col_
        // Notice launch_tchw_from_mc_bf16 is MC->TCHW; for TCHW->MC we just loop frames or write simple transpose.
        // Wait: ws_col_ is [tb*HW, C] -> use launch_transpose_cm_to_mc_bf16 per frame!
        for (int f = 0; f < tb; ++f) {
            const __nv_bfloat16* src_f = in_tchw + static_cast<size_t>(t0 + f) * C * HW;
            __nv_bfloat16* dst_f = ws_col_ + static_cast<size_t>(f) * HW * C;
            // TCHW single frame [C, HW] -> [HW, C]
            extern void launch_transpose_cm_to_mc_bf16(const __nv_bfloat16*, __nv_bfloat16*, int, int, cudaStream_t);
            launch_transpose_cm_to_mc_bf16(src_f, dst_f, C, HW, stream);
        }
        blas.bf16_gemm(ws_col_, w.weight, nullptr, ws_mc_, tb * HW, stride * C, C, stream);
        launch_taeh3_tgrow_reorder_bf16(
            ws_mc_, out_tchw + static_cast<size_t>(t0) * stride * C * HW,
            tb, stride, C, HW, stream);
    }
}

int TAEH3DecoderNative::decode_chunk(
    wearact::BlasContext& blas,
    const float* latent_cthw_f32,
    int T_lat,
    bool is_final,
    uint8_t* out_u8_nhwc,
    cudaStream_t stream) {
    int H = H_lat_, W = W_lat_, T = T_lat;

    // 0. Clamp + Conv1 (24 -> 256, ReLU) -> ws_a_
    launch_taeh3_clamp_f32_to_bf16(latent_cthw_f32, ws_b_, T, 24, H * W, stream);
    run_conv3x3(blas, dec1_, ws_b_, nullptr, ws_a_, T, H, W, true, stream);

    // Stage 0: 3x MemBlock(256) -> Upsample 2x -> TGrow(256, s=1) -> Conv(256 -> 128)
    for (int i = 0; i < 3; ++i) run_memblock(blas, mb_[i], i, ws_a_, T, 256, H, W, stream);
    launch_upsample2x_nearest_bf16(ws_a_, ws_b_, T, 256, H, W, stream);
    H *= 2; W *= 2;
    run_tgrow(blas, tgrow_[0], ws_b_, ws_a_, T, 1, 256, H, W, stream);
    run_conv3x3(blas, down_[0], ws_a_, nullptr, ws_b_, T, H, W, false, stream);
    std::swap(ws_a_, ws_b_);

    // Stage 1: 3x MemBlock(128) -> Upsample 2x -> TGrow(128, s=2) -> Conv(128 -> 64)
    for (int i = 3; i < 6; ++i) run_memblock(blas, mb_[i], i, ws_a_, T, 128, H, W, stream);
    launch_upsample2x_nearest_bf16(ws_a_, ws_b_, T, 128, H, W, stream);
    H *= 2; W *= 2;
    run_tgrow(blas, tgrow_[1], ws_b_, ws_a_, T, 2, 128, H, W, stream);
    T *= 2;
    run_conv3x3(blas, down_[1], ws_a_, nullptr, ws_b_, T, H, W, false, stream);
    std::swap(ws_a_, ws_b_);

    // Stage 2: 3x MemBlock(64) -> Upsample 2x -> TGrow(64, s=2) -> Conv(64 -> 64, ReLU) -> Conv(64 -> 12)
    for (int i = 6; i < 9; ++i) run_memblock(blas, mb_[i], i, ws_a_, T, 64, H, W, stream);
    launch_upsample2x_nearest_bf16(ws_a_, ws_b_, T, 64, H, W, stream);
    H *= 2; W *= 2;
    run_tgrow(blas, tgrow_[2], ws_b_, ws_a_, T, 2, 64, H, W, stream);
    T *= 2;
    run_conv3x3(blas, down_[2], ws_a_, nullptr, ws_b_, T, H, W, true, stream);
    run_conv3x3(blas, dec22_, ws_b_, nullptr, ws_a_, T, H, W, false, stream);

    // Trim first 3 frames + PixelShuffle(2) -> GPU uint8 NHWC
    constexpr int trim_t = 3;
    launch_taeh3_pixel_shuffle2_u8(ws_a_, out_u8_nhwc, T, trim_t, H, W, stream);

    if (is_final) reset();
    return T - trim_t;
}

}  // namespace joi
