#include "recavsr_dit.h"
#include "recavsr_kernels.h"
#include "safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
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

inline int align16(int m) { return ((m + 15) / 16) * 16; }

void parse_action(const std::string& act, int& recent, bool& use_anchor) {
    if (act == "none") { recent = 0; use_anchor = false; }
    else if (act == "recent_1") { recent = 1; use_anchor = false; }
    else if (act == "recent_2") { recent = 2; use_anchor = false; }
    else if (act == "recent_4") { recent = 4; use_anchor = false; }
    else if (act == "anchor") { recent = 0; use_anchor = true; }
    else if (act == "recent_2_anchor") { recent = 2; use_anchor = true; }
    else if (act == "recent_4_anchor") { recent = 4; use_anchor = true; }
    else throw std::runtime_error("Unknown ReCaVSR KV router action: " + act);
}

std::vector<int> retained_frames(
    const std::vector<int>& candidates, int recent, bool use_anchor,
    int initial, int stride, int anchors) {
    std::set<int> keep;
    if (recent > 0) {
        int start = std::max(0, static_cast<int>(candidates.size()) - recent);
        for (int i = start; i < static_cast<int>(candidates.size()); ++i) keep.insert(candidates[i]);
    }
    if (use_anchor) {
        std::vector<int> anc;
        for (int id : candidates) {
            if (id >= initial && ((id - initial) % stride == 0)) anc.push_back(id);
        }
        int start = std::max(0, static_cast<int>(anc.size()) - anchors);
        for (int i = start; i < static_cast<int>(anc.size()); ++i) keep.insert(anc[i]);
    }
    std::vector<int> out;
    for (int id : candidates) {
        if (keep.count(id)) out.push_back(id);
    }
    return out;
}

}  // namespace

ReCaVSRDiT::~ReCaVSRDiT() {
    free_workspace();
    free_weights();
}

void ReCaVSRDiT::free_weights() {
    for (void* p : owned_weights_) {
        if (p) cudaFree(p);
    }
    owned_weights_.clear();
    blocks_.clear();
}

void ReCaVSRDiT::free_workspace() {
    for (void* p : owned_ws_) {
        if (p) cudaFree(p);
    }
    owned_ws_.clear();
    kv_caches_.clear();
    lq_st1_ = CausalConv3dState{};
    lq_st2_ = CausalConv3dState{};
}

void ReCaVSRDiT::load_fp8_safetensors(const std::string& path) {
    free_weights();
    wearact::SafetensorsFile sf;
    if (!sf.open(path)) {
        throw std::runtime_error("Cannot open ReCaVSR FP8 safetensors: " + path);
    }

    auto load_bf16 = [&](const std::string& k) -> __nv_bfloat16* {
        void* p = sf.upload_cuda(k, wearact::DType::BF16);
        owned_weights_.push_back(p);
        return static_cast<__nv_bfloat16*>(p);
    };
    auto load_fp8 = [&](const std::string& k) -> __nv_fp8_e4m3* {
        void* p = sf.upload_cuda_raw(k);
        owned_weights_.push_back(p);
        return static_cast<__nv_fp8_e4m3*>(p);
    };
    auto load_f32 = [&](const std::string& k) -> float* {
        void* p = sf.upload_cuda(k, wearact::DType::FP32);
        owned_weights_.push_back(p);
        return static_cast<float*>(p);
    };

    auto load_bf16_lin = [&](const std::string& pfx, int N, int K) -> Bf16Linear {
        Bf16Linear w;
        w.weight = load_bf16(pfx + ".weight");
        if (sf.has(pfx + ".bias")) w.bias = load_bf16(pfx + ".bias");
        w.N = N;
        w.K = K;
        return w;
    };
    auto load_fp8_lin = [&](const std::string& pfx, int N, int K) -> Fp8Linear {
        Fp8Linear w;
        w.weight = load_fp8(pfx + ".weight");
        w.scale = load_f32(pfx + ".weight_scale");
        if (sf.has(pfx + ".bias")) w.bias = load_bf16(pfx + ".bias");
        w.N = N;
        w.K = K;
        return w;
    };

    patch_emb_ = load_bf16_lin("patch_embedding", 3072, 192);
    sr_proj_ = load_bf16_lin("sr_proj", 3072, 3072);

    lq_conv1_w_ = load_bf16("lq_proj.conv1.weight");
    lq_conv1_b_ = load_bf16("lq_proj.conv1.bias");
    lq_norm1_w_ = load_f32("lq_proj.norm1.weight");
    lq_conv2_w_ = load_bf16("lq_proj.conv2.weight");
    lq_conv2_b_ = load_bf16("lq_proj.conv2.bias");
    lq_norm2_w_ = load_f32("lq_proj.norm2.weight");
    lq_out_proj_ = load_bf16_lin("lq_proj.out_proj", 3072, 3072);

    int n_layers = std::stoi(sf.metadata_value("num_layers", "30"));
    anchor_cap_ = std::stoi(sf.metadata_value("anchor_capacity", "2"));
    anchor_init_ = std::stoi(sf.metadata_value("anchor_initial", "5"));
    anchor_stride_ = std::stoi(sf.metadata_value("anchor_stride", "6"));
    std::string acts_json = sf.metadata_value("layer_actions", "[]");
    auto jacts = nlohmann::json::parse(acts_json);
    layer_actions_.clear();
    for (const auto& a : jacts) layer_actions_.push_back(a.get<std::string>());
    if (static_cast<int>(layer_actions_.size()) != n_layers) {
        throw std::runtime_error("ReCaVSR layer_actions count mismatch with num_layers");
    }

    blocks_.resize(n_layers);
    for (int i = 0; i < n_layers; ++i) {
        std::string pfx = "blocks." + std::to_string(i);
        auto& b = blocks_[i];
        b.modulation = load_f32(pfx + ".modulation");
        b.cross_k = load_bf16(pfx + ".cross_k");
        b.cross_v = load_bf16(pfx + ".cross_v");

        b.attn1_qkv = load_fp8_lin(pfx + ".attn1.qkv", 9216, 3072);
        b.attn1_norm_q = load_bf16(pfx + ".attn1.norm_q.weight");
        b.attn1_norm_k = load_bf16(pfx + ".attn1.norm_k.weight");
        b.attn1_out = load_fp8_lin(pfx + ".attn1.out", 3072, 3072);

        b.norm2_w = load_bf16(pfx + ".norm2.weight");
        b.norm2_b = load_bf16(pfx + ".norm2.bias");
        b.attn2_q = load_fp8_lin(pfx + ".attn2.q", 3072, 3072);
        b.attn2_norm_q = load_bf16(pfx + ".attn2.norm_q.weight");
        b.attn2_out = load_fp8_lin(pfx + ".attn2.out", 3072, 3072);

        b.ffn_up = load_fp8_lin(pfx + ".ffn.up", 14336, 3072);
        b.ffn_down = load_fp8_lin(pfx + ".ffn.down", 3072, 14336);
    }

    final_shift_ = load_f32("final_shift");
    final_scale_ = load_f32("final_scale");
    proj_out_ = load_bf16_lin("proj_out", 192, 3072);

    vae_mean_ = load_f32("vae.latents_mean");
    vae_std_ = load_f32("vae.latents_std");

    std::printf("[recavsr_dit] Loaded %d FP8 blocks from %s\n", n_layers, path.c_str());
}

void ReCaVSRDiT::build_rope_tables(cudaStream_t stream) {
    // Matches RollingRoPE(head_dim=128, H_tok, W_tok, training_frames=22):
    // spatial_dim = 2 * (128 // 6) = 42 -> 21 pairs each for H and W
    // temporal_dim = 128 - 84 = 44 -> 22 pairs
    constexpr int sp_dim = 42;
    constexpr int sp_pairs = sp_dim / 2;  // 21
    constexpr int t_dim = 44;
    constexpr int t_pairs = t_dim / 2;    // 22
    t_pairs_ = t_pairs;
    constexpr int max_t = 22;

    std::vector<float> h_tcos(max_t * t_pairs), h_tsin(max_t * t_pairs);
    for (int t = 0; t < max_t; ++t) {
        for (int p = 0; p < t_pairs; ++p) {
            double inv_f = 1.0 / std::pow(10000.0, static_cast<double>(2 * p) / static_cast<double>(t_dim));
            double ang = static_cast<double>(t) * inv_f;
            h_tcos[t * t_pairs + p] = static_cast<float>(std::cos(ang));
            h_tsin[t * t_pairs + p] = static_cast<float>(std::sin(ang));
        }
    }

    int span = H_tok_ * W_tok_;
    std::vector<float> h_scos(span * 64, 1.0f), h_ssin(span * 64, 0.0f);
    for (int y = 0; y < H_tok_; ++y) {
        for (int x = 0; x < W_tok_; ++x) {
            int idx = y * W_tok_ + x;
            for (int p = 0; p < sp_pairs; ++p) {
                double inv_f = 1.0 / std::pow(10000.0, static_cast<double>(2 * p) / static_cast<double>(sp_dim));
                double ay = static_cast<double>(y) * inv_f;
                h_scos[idx * 64 + t_pairs + p] = static_cast<float>(std::cos(ay));
                h_ssin[idx * 64 + t_pairs + p] = static_cast<float>(std::sin(ay));
                double ax = static_cast<double>(x) * inv_f;
                h_scos[idx * 64 + t_pairs + sp_pairs + p] = static_cast<float>(std::cos(ax));
                h_ssin[idx * 64 + t_pairs + sp_pairs + p] = static_cast<float>(std::sin(ax));
            }
        }
    }

    ck_cuda(cudaMemcpyAsync(temp_cos_, h_tcos.data(), h_tcos.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "tcos");
    ck_cuda(cudaMemcpyAsync(temp_sin_, h_tsin.data(), h_tsin.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "tsin");
    ck_cuda(cudaMemcpyAsync(spatial_cos_, h_scos.data(), h_scos.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "scos");
    ck_cuda(cudaMemcpyAsync(spatial_sin_, h_ssin.data(), h_ssin.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "ssin");
}

void ReCaVSRDiT::prepare(int H_pad, int W_pad, uint64_t seed, cudaStream_t stream) {
    if (H_pad % 32 != 0 || W_pad % 32 != 0) {
        throw std::runtime_error("ReCaVSRDiT H_pad/W_pad must be multiples of 32");
    }
    if (H_pad_ == H_pad && W_pad_ == W_pad && ws_hidden_ != nullptr) {
        reset(seed);
        return;
    }

    free_workspace();
    H_pad_ = H_pad;
    W_pad_ = W_pad;
    H_tok_ = H_pad / 32;
    W_tok_ = W_pad / 32;
    if (H_pad > W_pad) {
        win_h_ = 40;
        win_w_ = 22;
    } else {
        win_h_ = 22;
        win_w_ = 40;
    }

    int H_lat = H_pad / 16;
    int W_lat = W_pad / 16;
    int span = H_tok_ * W_tok_;
    constexpr int max_F = 6;  // prefix = 6 latent frames
    int max_S = max_F * span;
    int max_S_pad = align16(max_S);
    constexpr int C = 3072;
    constexpr int FFN = 14336;
    constexpr int H_heads = 24;

    spatial_cos_ = alloc_dev<float>(span * 64, owned_ws_);
    spatial_sin_ = alloc_dev<float>(span * 64, owned_ws_);
    temp_cos_ = alloc_dev<float>(22 * 22, owned_ws_);
    temp_sin_ = alloc_dev<float>(22 * 22, owned_ws_);
    build_rope_tables(stream);

    size_t max_lat_elems = static_cast<size_t>(max_F) * 48 * H_lat * W_lat;
    ws_noise_f32_ = alloc_dev<float>(max_lat_elems, owned_ws_);
    ws_noise_bf16_ = alloc_dev<__nv_bfloat16>(max_lat_elems, owned_ws_);
    ws_result_f32_ = alloc_dev<float>(max_lat_elems, owned_ws_);
    ws_result_bf16_ = alloc_dev<__nv_bfloat16>(max_lat_elems, owned_ws_);
    prev_latents_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(2) * 48 * H_lat * W_lat, owned_ws_);

    ws_patches_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_S) * 192, owned_ws_);
    ws_hidden_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_S_pad) * C, owned_ws_);
    ws_cond_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_S_pad) * C, owned_ws_);
    ws_tmp_bf16_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_S_pad) * C, owned_ws_);
    ws_qkv_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_S_pad) * 3 * C, owned_ws_);
    ws_q_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_S_pad) * C, owned_ws_);
    ws_k_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_S_pad) * C, owned_ws_);
    ws_v_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_S_pad) * C, owned_ws_);
    ws_attn_out_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_S_pad) * C, owned_ws_);
    ws_ffn_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_S_pad) * FFN, owned_ws_);
    ws_fp8_ = alloc_dev<__nv_fp8_e4m3>(static_cast<size_t>(max_S_pad) * FFN, owned_ws_);
    ws_amax_ = alloc_dev<uint32_t>(1, owned_ws_);
    ws_scale_ = alloc_dev<float>(1, owned_ws_);
    ws_lse_ = alloc_dev<float>(static_cast<size_t>(H_heads) * ((max_S + 127) / 128 * 128), owned_ws_);
    ws_slots_ = alloc_dev<int32_t>(16, owned_ws_);
    ws_ppos_ = alloc_dev<int32_t>(16, owned_ws_);
    ws_qpos_ = alloc_dev<int32_t>(16, owned_ws_);

    // LQ4xProj scratch (prefix T_rgb = 21 -> conv1 out T=11 [2048, 11, H_lat, W_lat] -> conv2 out T=6 [3072, 6, H_tok, W_tok])
    ws_lq_unshuf_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(768) * 21 * H_lat * W_lat, owned_ws_);
    size_t max_comb = std::max(
        static_cast<size_t>(768) * 24 * H_lat * W_lat,
        static_cast<size_t>(2048) * 14 * H_lat * W_lat);
    ws_lq_comb_ = alloc_dev<__nv_bfloat16>(max_comb, owned_ws_);
    // im2col: conv1 max M = 11*H_lat*W_lat, K = 768*36 = 27648 (~1.1B elems -> process 1 temporal slice at a time to keep VRAM tiny!)
    // Process conv3d 1 output frame at a time:
    //   conv1 1 frame: M = H_lat * W_lat (<= 3680), K = 768 * 36 = 27648 -> ~101M bf16 = 203 MB!
    //   conv2 1 frame: M = H_tok * W_tok (<= 920),  K = 2048 * 36 = 73728 -> ~68M bf16 = 136 MB!
    size_t col_1f_max = std::max(
        static_cast<size_t>(H_lat) * W_lat * 768 * 36,
        static_cast<size_t>(H_tok_) * W_tok_ * 2048 * 36);
    ws_lq_col_ = alloc_dev<__nv_bfloat16>(col_1f_max, owned_ws_);
    size_t gemm_max = std::max(
        static_cast<size_t>(H_lat) * W_lat * 2048,
        static_cast<size_t>(H_tok_) * W_tok_ * 3072);
    ws_lq_gemm_ = alloc_dev<__nv_bfloat16>(gemm_max, owned_ws_);
    ws_lq_c1_out_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(2048) * 11 * H_lat * W_lat, owned_ws_);
    ws_lq_c2_out_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(3072) * 6 * H_tok_ * W_tok_, owned_ws_);
    ws_lq_mc_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(6) * H_tok_ * W_tok_ * 3072, owned_ws_);

    // History buffers for conv1 (3 frames of [768, H_lat, W_lat]) and conv2 (3 frames of [2048, H_lat, W_lat])
    lq_st1_.history = alloc_dev<__nv_bfloat16>(static_cast<size_t>(768) * 3 * H_lat * W_lat, owned_ws_);
    lq_st1_.cap_elems = static_cast<size_t>(768) * 3 * H_lat * W_lat;
    lq_st2_.history = alloc_dev<__nv_bfloat16>(static_cast<size_t>(2048) * 3 * H_lat * W_lat, owned_ws_);
    lq_st2_.cap_elems = static_cast<size_t>(2048) * 3 * H_lat * W_lat;

    // FixedKVCache per layer
    kv_caches_.resize(blocks_.size());
    for (size_t i = 0; i < blocks_.size(); ++i) {
        auto& kc = kv_caches_[i];
        parse_action(layer_actions_[i], kc.recent, kc.use_anchor);
        kc.anchor_initial = anchor_init_;
        kc.anchor_stride = anchor_stride_;
        kc.anchor_count = anchor_cap_;
        kc.capacity = kc.recent + (kc.use_anchor ? anchor_cap_ : 0);
        if (kc.capacity > 0) {
            size_t elems = static_cast<size_t>(kc.capacity) * span * C;
            kc.key = alloc_dev<__nv_bfloat16>(elems, owned_ws_);
            kc.value = alloc_dev<__nv_bfloat16>(elems, owned_ws_);
            kc.cap_elems = elems;
        }
    }

    reset(seed);
}

void ReCaVSRDiT::reset(uint64_t seed) {
    seed_ = seed;
    noise_offset_ = 0;
    latent_offset_ = 0;
    has_prev_latents_ = false;
    lq_st1_.hist_len = 0;
    lq_st1_.seen_frames = 0;
    lq_st2_.hist_len = 0;
    lq_st2_.seen_frames = 0;
    for (auto& kc : kv_caches_) {
        kc.frame_to_slot.clear();
        kc.next_latent_frame = 0;
    }
}

void ReCaVSRDiT::run_causal_conv3d(
    wearact::BlasContext& blas,
    const __nv_bfloat16* in_cthw, int C_in, int T_in, int H_in, int W_in,
    const __nv_bfloat16* weight, const __nv_bfloat16* bias, const float* norm_w,
    int C_out, int stride_t, int stride_s,
    CausalConv3dState& st,
    __nv_bfloat16* out_cthw, int& T_out,
    cudaStream_t stream) {
    constexpr int kt = 4;
    int seen = st.seen_frames;
    int next_ep = ((seen + stride_t - 1) / stride_t) * stride_t;
    int last_idx = seen + T_in - 1;
    int last_ep = (last_idx / stride_t) * stride_t;
    T_out = 1 + (last_ep - next_ep) / stride_t;

    int comb_start = seen - st.hist_len;
    int T_comb_raw = st.hist_len + T_in;
    int needed_start = next_ep - (kt - 1);
    int left_pad = std::max(0, -needed_start);
    int actual_start = std::max(needed_start, 0);
    int local_start = actual_start - comb_start;
    int local_end = last_ep - comb_start + 1;
    int T_conv_in = left_pad + (local_end - local_start);

    // Build combined [C_in, T_conv_in, H_in, W_in] in ws_lq_comb_ in 1 GPU kernel launch
    int HW_in = H_in * W_in;
    launch_causal_conv3d_build_comb(
        st.history, in_cthw, ws_lq_comb_,
        C_in, st.hist_len, T_in, left_pad, local_start, T_conv_in, HW_in, stream);

    int H_out = H_in / stride_s;
    int W_out = W_in / stride_s;
    int M_1f = H_out * W_out;
    int K = C_in * 36;

    // Run 1 output temporal frame at a time to keep im2col scratch <= 200 MB!
    for (int to = 0; to < T_out; ++to) {
        int t_win_start = to * stride_t;
        const __nv_bfloat16* comb_shifted = ws_lq_comb_ + static_cast<size_t>(t_win_start) * HW_in;
        launch_conv3d_im2col_bf16(
            comb_shifted, ws_lq_col_,
            C_in, T_conv_in, H_in, W_in,
            1, H_out, W_out,
            stride_t, stride_s, stream);
        blas.bf16_gemm(ws_lq_col_, weight, bias, ws_lq_gemm_, M_1f, C_out, K, stream);
        launch_cthw_channel_rmsnorm_silu(ws_lq_gemm_, norm_w, ws_lq_col_, M_1f, C_out, 1e-6f, stream);
        launch_cthw_scatter_frame(ws_lq_col_, out_cthw, C_out, T_out, to, M_1f, stream);
    }

    // Save last min(3, T_comb_raw) frames into st.history in 1 GPU kernel launch
    int new_hist = std::min(kt - 1, T_comb_raw);
    int tail_start = T_comb_raw - new_hist;
    launch_causal_conv3d_save_hist(
        st.history, in_cthw, ws_lq_comb_, st.history,
        C_in, st.hist_len, T_in, tail_start, new_hist, HW_in, stream);
    st.hist_len = new_hist;
    st.seen_frames += T_in;
}

void ReCaVSRDiT::run_lq_proj(
    wearact::BlasContext& blas, const __nv_bfloat16* lq_cthw, int T_rgb, __nv_bfloat16* out_tokens, cudaStream_t stream) {
    int H_lat = H_pad_ / 16;
    int W_lat = W_pad_ / 16;
    launch_pixel_unshuffle16_cthw(lq_cthw, ws_lq_unshuf_, T_rgb, H_pad_, W_pad_, stream);

    int T1 = 0;
    run_causal_conv3d(
        blas, ws_lq_unshuf_, 768, T_rgb, H_lat, W_lat,
        lq_conv1_w_, lq_conv1_b_, lq_norm1_w_,
        2048, 2, 1, lq_st1_, ws_lq_c1_out_, T1, stream);

    int T2 = 0;
    run_causal_conv3d(
        blas, ws_lq_c1_out_, 2048, T1, H_lat, W_lat,
        lq_conv2_w_, lq_conv2_b_, lq_norm2_w_,
        3072, 2, 2, lq_st2_, ws_lq_c2_out_, T2, stream);

    int M = T2 * H_tok_ * W_tok_;
    launch_transpose_cm_to_mc_bf16(ws_lq_c2_out_, ws_lq_mc_, 3072, M, stream);
    blas.bf16_gemm(ws_lq_mc_, lq_out_proj_.weight, lq_out_proj_.bias, out_tokens, M, 3072, 3072, stream);
}

void ReCaVSRDiT::step(
    wearact::BlasContext& blas,
    const __nv_bfloat16* lq_cthw,
    int T_rgb,
    __nv_bfloat16* out_dec_latents,
    cudaStream_t stream) {
    int F = (latent_offset_ == 0) ? 6 : 2;
    int H_lat = H_pad_ / 16;
    int W_lat = W_pad_ / 16;
    int span = H_tok_ * W_tok_;
    int S = F * span;
    int S_pad = align16(S);
    constexpr int C = 3072;
    constexpr int FFN = 14336;
    constexpr int H_heads = 24;
    int64_t lat_elems = static_cast<int64_t>(F) * 48 * H_lat * W_lat;

    // 1. Deterministic Gaussian noise [F, 48, H_lat, W_lat]
    launch_fill_normal_f32_bf16(ws_noise_f32_, ws_noise_bf16_, lat_elems, seed_, noise_offset_, stream);
    noise_offset_ += static_cast<uint64_t>(lat_elems);

    // 2. Patch embedding of noise -> ws_hidden_ [S, 3072]
    wearact::launch_patchify_1x2x2(ws_noise_bf16_, ws_patches_, F, 48, H_lat, W_lat, stream);
    blas.bf16_gemm(ws_patches_, patch_emb_.weight, patch_emb_.bias, ws_hidden_, S, C, 192, stream);

    // 3. + LQ4xProj(lq)
    run_lq_proj(blas, lq_cthw, T_rgb, ws_cond_, stream);
    launch_add_inplace_bf16(ws_hidden_, ws_cond_, static_cast<int64_t>(S) * C, stream);

    // 4. + sr_proj(patch_embedding(recycle))
    if (has_prev_latents_) {
        wearact::launch_patchify_1x2x2(prev_latents_, ws_patches_, F, 48, H_lat, W_lat, stream);
    } else {
        cudaMemsetAsync(ws_patches_, 0, static_cast<size_t>(S) * 192 * sizeof(__nv_bfloat16), stream);
    }
    blas.bf16_gemm(ws_patches_, patch_emb_.weight, patch_emb_.bias, ws_tmp_bf16_, S, C, 192, stream);
    blas.bf16_gemm(ws_tmp_bf16_, sr_proj_.weight, sr_proj_.bias, ws_cond_, S, C, C, stream);
    launch_add_inplace_bf16(ws_hidden_, ws_cond_, static_cast<int64_t>(S) * C, stream);

    // 5. Rolling RoPE query positions
    int origin = std::max(0, latent_offset_ + F - 22);
    int32_t h_qpos[8] = {};
    for (int f = 0; f < F; ++f) h_qpos[f] = latent_offset_ + f - origin;
    cudaMemcpyAsync(ws_qpos_, h_qpos, F * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    // 6. 30 Transformer blocks (FP8 E4M3 cuBLASLt + Tensor Core FlashAttention-2 + FixedKVCache)
    for (size_t i = 0; i < blocks_.size(); ++i) {
        const auto& blk = blocks_[i];
        auto& kc = kv_caches_[i];

        // Self-attention norm1 + AdaLN -> FP8 QKV
        launch_recavsr_ln_mod_to_fp8(
            ws_hidden_, blk.modulation, ws_tmp_bf16_, ws_fp8_, ws_amax_, ws_scale_,
            S, S_pad, C, 0, 1, stream);
        blas.fp8_gemm(ws_fp8_, ws_scale_, blk.attn1_qkv.weight, blk.attn1_qkv.scale, blk.attn1_qkv.bias,
                      ws_qkv_, S_pad, 3 * C, C, stream);

        // Split QKV + full-C QK RMSNorm + 2D Spatial RoPE
        launch_recavsr_split_qkv_rmsnorm_srope(
            ws_qkv_, blk.attn1_norm_q, blk.attn1_norm_k, spatial_cos_, spatial_sin_,
            ws_q_, ws_k_, ws_v_, F, H_tok_, W_tok_, H_heads, stream);

        // Build past KV slots/positions metadata directly on host (zero cudaStreamSynchronize!)
        int32_t h_slots[16] = {};
        int32_t h_ppos[16] = {};
        int cap = kc.capacity;
        if (cap > 0 && !kc.frame_to_slot.empty()) {
            int idx = 0;
            for (const auto& kv : kc.frame_to_slot) {
                h_slots[idx] = kv.second;
                h_ppos[idx] = kv.first - origin;
                ++idx;
            }
            for (; idx < cap; ++idx) {
                h_slots[idx] = -1;
                h_ppos[idx] = 0;
            }
        } else {
            cap = 0;
        }

        // Exact ReCaVSR 2D-window / full-grid Tensor Core FlashAttention-2 with rolling temporal RoPE
        launch_recavsr_window_attn_bf16(
            ws_q_, ws_k_, ws_v_, kc.key, kc.value,
            cap > 0 ? h_slots : nullptr,
            cap > 0 ? h_ppos : nullptr,
            ws_qpos_, temp_cos_, temp_sin_,
            ws_attn_out_, F, cap, H_tok_, W_tok_, H_heads, t_pairs_, win_h_, win_w_, stream);

        // Commit newly retained spatial-RoPE'd KV planes to FixedKVCache
        {
            std::vector<int> candidates;
            for (const auto& kv : kc.frame_to_slot) candidates.push_back(kv.first);
            for (int f = 0; f < F; ++f) candidates.push_back(latent_offset_ + f);
            auto selected = retained_frames(candidates, kc.recent, kc.use_anchor, kc.anchor_initial, kc.anchor_stride, kc.anchor_count);
            kc.next_latent_frame += F;
            if (kc.capacity > 0) {
                std::set<int> sel_set(selected.begin(), selected.end());
                for (auto it = kc.frame_to_slot.begin(); it != kc.frame_to_slot.end(); ) {
                    if (!sel_set.count(it->first)) it = kc.frame_to_slot.erase(it);
                    else ++it;
                }
                std::set<int> used_slots;
                for (const auto& kv : kc.frame_to_slot) used_slots.insert(kv.second);
                size_t plane_bytes = static_cast<size_t>(span) * C * sizeof(__nv_bfloat16);
                for (int id : selected) {
                    if (kc.frame_to_slot.count(id)) continue;
                    int free_slot = 0;
                    while (used_slots.count(free_slot)) ++free_slot;
                    used_slots.insert(free_slot);
                    int off = id - latent_offset_;
                    cudaMemcpyAsync(
                        kc.key + static_cast<size_t>(free_slot) * span * C,
                        ws_k_ + static_cast<size_t>(off) * span * C,
                        plane_bytes, cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpyAsync(
                        kc.value + static_cast<size_t>(free_slot) * span * C,
                        ws_v_ + static_cast<size_t>(off) * span * C,
                        plane_bytes, cudaMemcpyDeviceToDevice, stream);
                    kc.frame_to_slot[id] = free_slot;
                }
            }
        }

        // attn1 out proj (FP8)
        wearact::launch_quant_bf16_to_fp8_pad(ws_attn_out_, ws_fp8_, ws_amax_, ws_scale_, S, S_pad, C, stream);
        blas.fp8_gemm(ws_fp8_, ws_scale_, blk.attn1_out.weight, blk.attn1_out.scale, blk.attn1_out.bias,
                      ws_cond_, S_pad, C, C, stream);

        // Residual gate (slot 2) + affine norm2 -> FP8 for Cross-Attention Q
        launch_recavsr_res_gate_ln2_to_fp8(
            ws_hidden_, ws_cond_, blk.modulation, blk.norm2_w, blk.norm2_b,
            ws_tmp_bf16_, ws_fp8_, ws_amax_, ws_scale_, S, S_pad, C, 2, stream);

        // Cross-Attention Q (FP8) + RMSNorm + FlashAttention-2 vs precomputed cross_k/cross_v [512, 24, 128]
        blas.fp8_gemm(ws_fp8_, ws_scale_, blk.attn2_q.weight, blk.attn2_q.scale, blk.attn2_q.bias,
                      ws_q_, S_pad, C, C, stream);
        wearact::launch_rmsnorm_bf16(ws_q_, blk.attn2_norm_q, ws_q_, S, C, stream);
        wearact::launch_flash_attn_bf16_shd(
            ws_q_, blk.cross_k, blk.cross_v, ws_attn_out_, ws_lse_, S, 512, H_heads, stream);
        wearact::launch_quant_bf16_to_fp8_pad(ws_attn_out_, ws_fp8_, ws_amax_, ws_scale_, S, S_pad, C, stream);
        blas.fp8_gemm(ws_fp8_, ws_scale_, blk.attn2_out.weight, blk.attn2_out.scale, blk.attn2_out.bias,
                      ws_cond_, S_pad, C, C, stream);

        // Plain residual + norm3 + AdaLN (slots 3, 4) -> FP8 for FFN
        launch_recavsr_res_ln_mod_to_fp8(
            ws_hidden_, ws_cond_, blk.modulation, ws_tmp_bf16_, ws_fp8_, ws_amax_, ws_scale_,
            S, S_pad, C, 3, 4, stream);

        // FFN up (3072 -> 14336) + GELU(tanh) -> FP8 + FFN down (14336 -> 3072) + Residual gate (slot 5)
        blas.fp8_gemm(ws_fp8_, ws_scale_, blk.ffn_up.weight, blk.ffn_up.scale, blk.ffn_up.bias,
                      ws_ffn_, S_pad, FFN, C, stream);
        wearact::launch_fused_gelu_to_fp8(ws_ffn_, ws_fp8_, ws_amax_, ws_scale_, S, S_pad, FFN, stream);
        blas.fp8_gemm(ws_fp8_, ws_scale_, blk.ffn_down.weight, blk.ffn_down.scale, blk.ffn_down.bias,
                      ws_cond_, S_pad, C, FFN, stream);
        launch_recavsr_res_gate_bf16(ws_hidden_, ws_cond_, blk.modulation, S, C, 5, stream);
    }

    // 7. Final head norm + proj_out + unpatchify (result = noise - pred) + denorm for FlashDecoder
    launch_recavsr_final_ln_mod_bf16(ws_hidden_, final_shift_, final_scale_, ws_tmp_bf16_, S, C, stream);
    blas.bf16_gemm(ws_tmp_bf16_, proj_out_.weight, proj_out_.bias, ws_patches_, S, 192, C, stream);
    launch_recavsr_unpatchify_and_denorm(
        ws_patches_, ws_noise_f32_, vae_mean_, vae_std_,
        ws_result_f32_, ws_result_bf16_, out_dec_latents, F, H_lat, W_lat, stream);

    // 8. Save last 2 latent frames for recycle conditioning in next step
    size_t one_lat = static_cast<size_t>(48) * H_lat * W_lat;
    cudaMemcpyAsync(
        prev_latents_,
        ws_result_bf16_ + static_cast<size_t>(F - 2) * one_lat,
        2 * one_lat * sizeof(__nv_bfloat16),
        cudaMemcpyDeviceToDevice, stream);
    has_prev_latents_ = true;
    latent_offset_ += F;
}

}  // namespace joi
