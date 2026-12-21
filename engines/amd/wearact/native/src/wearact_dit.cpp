#include "wearact_dit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace wearact {

namespace {

template <typename T>
T* alloc_dev(size_t count, std::vector<void*>& tracker) {
    void* ptr = nullptr;
    hip_check(hipMalloc(&ptr, count * sizeof(T)), "hipMalloc");
    hip_check(hipMemset(ptr, 0, count * sizeof(T)), "hipMemset");
    tracker.push_back(ptr);
    return static_cast<T*>(ptr);
}

inline int align16(int m) { return ((m + 15) / 16) * 16; }

}  // namespace

WearActDiT::WearActDiT(const WearActDiTConfig& cfg) : cfg_(cfg) {
    build_scheduler_tables();
}

WearActDiT::~WearActDiT() {
    free_workspace();
    free_weights();
}

void WearActDiT::free_weights() {
    for (auto& kv : time_cache_) {
        if (kv.second.e_proj) hipFree(kv.second.e_proj);
        if (kv.second.e_head) hipFree(kv.second.e_head);
    }
    time_cache_.clear();
    for (void* p : owned_weight_ptrs_) {
        if (p) hipFree(p);
    }
    owned_weight_ptrs_.clear();
    blocks_.clear();
}

void WearActDiT::free_workspace() {
    for (void* p : owned_ws_ptrs_) {
        if (p) hipFree(p);
    }
    owned_ws_ptrs_.clear();
    rope_denoise_cache_.clear();
    kv_k_.clear();
    kv_v_.clear();
    kv_k_roped_.clear();
    ca_k_cache_.clear();
    ca_v_cache_.clear();
    rope_cos_ = nullptr;
    rope_sin_ = nullptr;
}

void WearActDiT::build_scheduler_tables() {
    constexpr int N = 1000;
    sched_sigmas_.resize(N);
    sched_timesteps_.resize(N);
    const double shift = static_cast<double>(cfg_.timestep_shift);
    for (int i = 0; i < N; ++i) {
        const double s = 1.0 - static_cast<double>(i) / static_cast<double>(N);
        const double shifted = (shift * s) / (1.0 + (shift - 1.0) * s);
        sched_sigmas_[i] = shifted;
        sched_timesteps_[i] = shifted * 1000.0;
    }
}

float WearActDiT::sigma_for_timestep(int timestep) const {
    const double target = static_cast<double>(timestep);
    int best_idx = 0;
    double best_dist = std::abs(sched_timesteps_[0] - target);
    for (int i = 1; i < static_cast<int>(sched_timesteps_.size()); ++i) {
        const double d = std::abs(sched_timesteps_[i] - target);
        if (d < best_dist) {
            best_dist = d;
            best_idx = i;
        }
    }
    return static_cast<float>(sched_sigmas_[best_idx]);
}

std::vector<int> WearActDiT::schedule(bool first_chunk) const {
    const std::vector<int> raw = first_chunk ? std::vector<int>{1000, 750, 500, 250} : std::vector<int>{1000, 500};
    std::vector<int> warped;
    warped.reserve(raw.size());
    for (int t : raw) {
        const int idx = 1000 - t;
        const double val = (idx >= 0 && idx < static_cast<int>(sched_timesteps_.size())) ? sched_timesteps_[idx] : 0.0;
        warped.push_back(static_cast<int>(val));
    }
    return warped;
}

void WearActDiT::load_fp8_safetensors(const std::string& path) {
    free_weights();
    SafetensorsFile sf;
    if (!sf.open(path)) {
        throw std::runtime_error("Cannot open WearAct FP8 safetensors: " + path);
    }

    auto load_bf16 = [&](const std::string& k) -> bf16_t* {
        void* p = sf.upload_hip(k, DType::BF16);
        owned_weight_ptrs_.push_back(p);
        return static_cast<bf16_t*>(p);
    };
    auto load_fp8 = [&](const std::string& k) -> fp8_e4m3_t* {
        void* p = sf.upload_hip_raw(k);
        owned_weight_ptrs_.push_back(p);
        return static_cast<fp8_e4m3_t*>(p);
    };
    auto load_f32 = [&](const std::string& k) -> float* {
        void* p = sf.upload_hip(k, DType::FP32);
        owned_weight_ptrs_.push_back(p);
        return static_cast<float*>(p);
    };

    auto load_bf16_linear = [&](const std::string& prefix, int N, int K) -> Bf16Weight {
        Bf16Weight w;
        w.weight = load_bf16(prefix + ".weight");
        if (sf.has(prefix + ".bias")) w.bias = load_bf16(prefix + ".bias");
        w.N = N;
        w.K = K;
        return w;
    };

    auto load_fp8_linear = [&](const std::string& prefix, int N, int K) -> Fp8Weight {
        Fp8Weight w;
        w.weight = load_fp8(prefix + ".weight");
        w.scale = load_f32(prefix + ".weight_scale");
        if (sf.has(prefix + ".bias")) w.bias = load_bf16(prefix + ".bias");
        w.N = N;
        w.K = K;
        return w;
    };

    const int C = cfg_.dim;
    const int FFN = cfg_.ffn_dim;

    patch_embed_ = load_bf16_linear("model.patch_embedding", C, cfg_.in_dim * 4);
    text_emb_0_ = load_bf16_linear("model.text_embedding.0", C, cfg_.text_dim);
    text_emb_2_ = load_bf16_linear("model.text_embedding.2", C, C);
    time_emb_0_ = load_bf16_linear("model.time_embedding.0", C, cfg_.freq_dim);
    time_emb_2_ = load_bf16_linear("model.time_embedding.2", C, C);
    time_proj_ = load_bf16_linear("model.time_projection.1", 6 * C, C);
    head_linear_ = load_bf16_linear("model.head.head", cfg_.out_dim * 4, C);
    head_mod_ = load_bf16("model.head.modulation");

    blocks_.resize(cfg_.num_layers);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        const std::string p = "model.blocks." + std::to_string(i);
        auto& b = blocks_[i];
        b.modulation = load_bf16(p + ".modulation");
        b.norm3_w = load_bf16(p + ".norm3.weight");
        b.norm3_b = load_bf16(p + ".norm3.bias");
        b.sa_norm_q = load_bf16(p + ".self_attn.norm_q.weight");
        b.sa_norm_k = load_bf16(p + ".self_attn.norm_k.weight");
        b.ca_norm_q = load_bf16(p + ".cross_attn.norm_q.weight");
        b.ca_norm_k = load_bf16(p + ".cross_attn.norm_k.weight");

        b.sa_qkv = load_fp8_linear(p + ".self_attn.qkv", 3 * C, C);
        b.sa_o = load_fp8_linear(p + ".self_attn.o", C, C);
        b.ca_q = load_fp8_linear(p + ".cross_attn.q", C, C);
        b.ca_k = load_bf16_linear(p + ".cross_attn.k", C, C);
        b.ca_v = load_bf16_linear(p + ".cross_attn.v", C, C);
        b.ca_o = load_fp8_linear(p + ".cross_attn.o", C, C);
        b.ffn_0 = load_fp8_linear(p + ".ffn.0", FFN, C);
        b.ffn_2 = load_fp8_linear(p + ".ffn.2", C, FFN);
    }

    precompute_time_embeddings(nullptr);
    hip_check(hipDeviceSynchronize(), "sync after load_fp8_safetensors");
}

void WearActDiT::precompute_time_embeddings(hipStream_t stream) {
    std::vector<int> timesteps = {0, 250, 500, 750, 1000};
    for (int t : schedule(true)) {
        if (std::find(timesteps.begin(), timesteps.end(), t) == timesteps.end()) timesteps.push_back(t);
    }
    for (int t : schedule(false)) {
        if (std::find(timesteps.begin(), timesteps.end(), t) == timesteps.end()) timesteps.push_back(t);
    }
    const int C = cfg_.dim;
    const int half = cfg_.freq_dim / 2;

    std::vector<bf16_t> sin_host(timesteps.size() * cfg_.freq_dim);
    for (size_t ti = 0; ti < timesteps.size(); ++ti) {
        const double pos = static_cast<double>(timesteps[ti]);
        for (int i = 0; i < half; ++i) {
            const double angle = pos * std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half));
            sin_host[ti * cfg_.freq_dim + i] = f32_to_bf16(static_cast<float>(std::cos(angle)));
            sin_host[ti * cfg_.freq_dim + half + i] = f32_to_bf16(static_cast<float>(std::sin(angle)));
        }
    }

    const int NT = static_cast<int>(timesteps.size());
    bf16_t* d_sin = nullptr;
    bf16_t* d_h1 = nullptr;
    bf16_t* d_emb = nullptr;
    bf16_t* d_silu = nullptr;
    bf16_t* d_proj = nullptr;
    hip_check(hipMalloc(&d_sin, NT * cfg_.freq_dim * sizeof(bf16_t)), "d_sin");
    hip_check(hipMalloc(&d_h1, NT * C * sizeof(bf16_t)), "d_h1");
    hip_check(hipMalloc(&d_emb, NT * C * sizeof(bf16_t)), "d_emb");
    hip_check(hipMalloc(&d_silu, NT * C * sizeof(bf16_t)), "d_silu");
    hip_check(hipMalloc(&d_proj, NT * 6 * C * sizeof(bf16_t)), "d_proj");

    hip_check(hipMemcpyAsync(d_sin, sin_host.data(), NT * cfg_.freq_dim * sizeof(bf16_t), hipMemcpyHostToDevice, stream), "H2D sin");
    blas_.bf16_gemm(d_sin, time_emb_0_.weight, time_emb_0_.bias, d_h1, NT, C, cfg_.freq_dim, stream);
    launch_silu_inplace_bf16(d_h1, static_cast<int64_t>(NT) * C, stream);
    blas_.bf16_gemm(d_h1, time_emb_2_.weight, time_emb_2_.bias, d_emb, NT, C, C, stream);

    hip_check(hipMemcpyAsync(d_silu, d_emb, NT * C * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream), "copy emb");
    launch_silu_inplace_bf16(d_silu, static_cast<int64_t>(NT) * C, stream);
    blas_.bf16_gemm(d_silu, time_proj_.weight, time_proj_.bias, d_proj, NT, 6 * C, C, stream);

    for (int ti = 0; ti < NT; ++ti) {
        TimeCacheEntry entry;
        hip_check(hipMalloc(&entry.e_head, C * sizeof(bf16_t)), "e_head");
        hip_check(hipMalloc(&entry.e_proj, 6 * C * sizeof(bf16_t)), "e_proj");
        hip_check(hipMemcpyAsync(entry.e_head, d_emb + ti * C, C * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream), "cp e_head");
        hip_check(hipMemcpyAsync(entry.e_proj, d_proj + ti * 6 * C, 6 * C * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream), "cp e_proj");
        time_cache_[timesteps[ti]] = entry;
    }

    hip_check(hipStreamSynchronize(stream), "sync precompute_time_embeddings");
    hipFree(d_sin);
    hipFree(d_h1);
    hipFree(d_emb);
    hipFree(d_silu);
    hipFree(d_proj);
}

void WearActDiT::build_rope_table(int max_f) {
    constexpr int c_t = 22, c_h = 21, c_w = 21;
    constexpr int d_t = 44, d_h = 42, d_w = 42;
    constexpr int c_tot = 64;

    auto inv_freqs = [](int dim, int count) {
        std::vector<double> f(count);
        for (int i = 0; i < count; ++i) {
            f[i] = 1.0 / std::pow(10000.0, static_cast<double>(2 * i) / static_cast<double>(dim));
        }
        return f;
    };
    const auto ft = inv_freqs(d_t, c_t);
    const auto fh = inv_freqs(d_h, c_h);
    const auto fw = inv_freqs(d_w, c_w);

    const size_t total = static_cast<size_t>(max_f) * frame_seqlen_ * c_tot;
    std::vector<float> h_cos(total), h_sin(total);

    for (int f = 0; f < max_f; ++f) {
        const double pt = static_cast<double>(f - num_ref_);
        for (int y = 0; y < h_p_; ++y) {
            for (int x = 0; x < w_p_; ++x) {
                const size_t base = (static_cast<size_t>(f) * frame_seqlen_ + y * w_p_ + x) * c_tot;
                for (int i = 0; i < c_t; ++i) {
                    const double ang = pt * ft[i];
                    h_cos[base + i] = static_cast<float>(std::cos(ang));
                    h_sin[base + i] = static_cast<float>(std::sin(ang));
                }
                for (int i = 0; i < c_h; ++i) {
                    const double ang = static_cast<double>(y) * fh[i];
                    h_cos[base + c_t + i] = static_cast<float>(std::cos(ang));
                    h_sin[base + c_t + i] = static_cast<float>(std::sin(ang));
                }
                for (int i = 0; i < c_w; ++i) {
                    const double ang = static_cast<double>(x) * fw[i];
                    h_cos[base + c_t + c_h + i] = static_cast<float>(std::cos(ang));
                    h_sin[base + c_t + c_h + i] = static_cast<float>(std::sin(ang));
                }
            }
        }
    }

    rope_cos_ = alloc_dev<float>(total, owned_ws_ptrs_);
    rope_sin_ = alloc_dev<float>(total, owned_ws_ptrs_);
    hip_check(hipMemcpy(rope_cos_, h_cos.data(), total * sizeof(float), hipMemcpyHostToDevice), "H2D rope_cos");
    hip_check(hipMemcpy(rope_sin_, h_sin.data(), total * sizeof(float), hipMemcpyHostToDevice), "H2D rope_sin");

    const int blk_tok = cfg_.num_frame_per_block * frame_seqlen_;
    const size_t seg_elems = static_cast<size_t>(blk_tok) * c_tot;
    for (int cf = 0; cf <= physical_cache_frames_; ++cf) {
        float* dc = alloc_dev<float>(2 * seg_elems, owned_ws_ptrs_);
        float* ds = alloc_dev<float>(2 * seg_elems, owned_ws_ptrs_);
        const size_t off = static_cast<size_t>(cf) * frame_seqlen_ * c_tot;
        hip_check(hipMemcpy(dc, rope_cos_ + off, seg_elems * sizeof(float), hipMemcpyDeviceToDevice), "rope dbl c0");
        hip_check(hipMemcpy(dc + seg_elems, rope_cos_ + off, seg_elems * sizeof(float), hipMemcpyDeviceToDevice), "rope dbl c1");
        hip_check(hipMemcpy(ds, rope_sin_ + off, seg_elems * sizeof(float), hipMemcpyDeviceToDevice), "rope dbl s0");
        hip_check(hipMemcpy(ds + seg_elems, rope_sin_ + off, seg_elems * sizeof(float), hipMemcpyDeviceToDevice), "rope dbl s1");
        rope_denoise_cache_[cf] = {dc, ds};
    }
}

void WearActDiT::prepare(int lat_h, int lat_w, int num_ref_frames, hipStream_t /*stream*/) {
    if (lat_h_ == lat_h && lat_w_ == lat_w && num_ref_ == num_ref_frames && buf_x_ != nullptr) {
        reset_kv_cache();
        return;
    }
    free_workspace();

    lat_h_ = lat_h;
    lat_w_ = lat_w;
    h_p_ = lat_h / 2;
    w_p_ = lat_w / 2;
    frame_seqlen_ = h_p_ * w_p_;
    num_ref_ = num_ref_frames;

    const int pin = cfg_.pin_first_chunk ? cfg_.num_frame_per_block : 0;
    sink_tokens_ = (num_ref_ + pin) * frame_seqlen_;
    physical_cache_frames_ = num_ref_ + pin + cfg_.local_attn_size;
    physical_cache_tokens_ = physical_cache_frames_ * frame_seqlen_;

    const int max_tok = 2 * cfg_.num_frame_per_block * frame_seqlen_;
    const int max_tok_pad = align16(max_tok);
    const int C = cfg_.dim;
    const int FFN = cfg_.ffn_dim;

    build_rope_table(physical_cache_frames_ + 2 * cfg_.num_frame_per_block + 4);

    const int kv_cap_tokens = physical_cache_tokens_ + max_tok;
    kv_k_.resize(cfg_.num_layers);
    kv_v_.resize(cfg_.num_layers);
    kv_k_roped_.resize(cfg_.num_layers);
    ca_k_cache_.resize(cfg_.num_layers);
    ca_v_cache_.resize(cfg_.num_layers);
    for (int i = 0; i < cfg_.num_layers; ++i) {
        kv_k_[i] = alloc_dev<bf16_t>(static_cast<size_t>(physical_cache_tokens_) * C, owned_ws_ptrs_);
        kv_v_[i] = alloc_dev<bf16_t>(static_cast<size_t>(kv_cap_tokens) * C, owned_ws_ptrs_);
        kv_k_roped_[i] = alloc_dev<bf16_t>(static_cast<size_t>(kv_cap_tokens) * C, owned_ws_ptrs_);
        ca_k_cache_[i] = alloc_dev<bf16_t>(static_cast<size_t>(cfg_.text_len) * C, owned_ws_ptrs_);
        ca_v_cache_[i] = alloc_dev<bf16_t>(static_cast<size_t>(cfg_.text_len) * C, owned_ws_ptrs_);
    }

    buf_patches_ = alloc_dev<bf16_t>(static_cast<size_t>(max_tok) * (cfg_.in_dim * 4), owned_ws_ptrs_);
    buf_x_ = alloc_dev<bf16_t>(static_cast<size_t>(max_tok) * C, owned_ws_ptrs_);
    buf_tmp_ = alloc_dev<bf16_t>(static_cast<size_t>(max_tok_pad) * C, owned_ws_ptrs_);
    buf_qkv_ = alloc_dev<bf16_t>(static_cast<size_t>(max_tok_pad) * (3 * C), owned_ws_ptrs_);
    buf_q_ = alloc_dev<bf16_t>(static_cast<size_t>(max_tok) * C, owned_ws_ptrs_);
    buf_k_attn_ = alloc_dev<bf16_t>(static_cast<size_t>(max_tok) * C, owned_ws_ptrs_);
    buf_v_attn_ = alloc_dev<bf16_t>(static_cast<size_t>(max_tok) * C, owned_ws_ptrs_);
    buf_attn_out_ = alloc_dev<bf16_t>(static_cast<size_t>(max_tok) * C, owned_ws_ptrs_);
    buf_proj_out_ = alloc_dev<bf16_t>(static_cast<size_t>(max_tok_pad) * C, owned_ws_ptrs_);
    buf_ffn_ = alloc_dev<bf16_t>(static_cast<size_t>(max_tok_pad) * FFN, owned_ws_ptrs_);
    buf_head_out_ = alloc_dev<bf16_t>(static_cast<size_t>(cfg_.num_frame_per_block * frame_seqlen_) * (cfg_.out_dim * 4), owned_ws_ptrs_);
    buf_e_frame_ = alloc_dev<bf16_t>(static_cast<size_t>(2 * cfg_.num_frame_per_block) * 6 * C, owned_ws_ptrs_);
    buf_e_head_ = alloc_dev<bf16_t>(static_cast<size_t>(cfg_.num_frame_per_block) * C, owned_ws_ptrs_);
    buf_fp8_ = alloc_dev<fp8_e4m3_t>(static_cast<size_t>(max_tok_pad) * FFN, owned_ws_ptrs_);
    buf_amax_ = alloc_dev<uint32_t>(1, owned_ws_ptrs_);
    buf_scale_ = alloc_dev<float>(1, owned_ws_ptrs_);
    buf_lse_ = nullptr;

    hip_check(hipDeviceSynchronize(), "sync after prepare allocs");
    reset_kv_cache();
}

void WearActDiT::reset_kv_cache() {
    local_end_tokens_ = 0;
    global_end_tokens_ = 0;
}

void WearActDiT::set_prompt_embeds(const bf16_t* prompt_embeds_dev, hipStream_t stream) {
    const int T = cfg_.text_len;
    const int C = cfg_.dim;
    bf16_t* d_ctx0 = nullptr;
    bf16_t* d_ctx = nullptr;
    hip_check(hipMalloc(&d_ctx0, static_cast<size_t>(T) * C * sizeof(bf16_t)), "d_ctx0");
    hip_check(hipMalloc(&d_ctx, static_cast<size_t>(T) * C * sizeof(bf16_t)), "d_ctx");

    blas_.bf16_gemm(prompt_embeds_dev, text_emb_0_.weight, text_emb_0_.bias, d_ctx0, T, C, cfg_.text_dim, stream);
    launch_gelu_tanh_inplace_bf16(d_ctx0, static_cast<int64_t>(T) * C, stream);
    blas_.bf16_gemm(d_ctx0, text_emb_2_.weight, text_emb_2_.bias, d_ctx, T, C, C, stream);

    for (int i = 0; i < cfg_.num_layers; ++i) {
        const auto& b = blocks_[i];
        blas_.bf16_gemm(d_ctx, b.ca_k.weight, b.ca_k.bias, d_ctx0, T, C, C, stream);
        launch_rmsnorm_bf16(d_ctx0, b.ca_norm_k, ca_k_cache_[i], T, C, stream);
        blas_.bf16_gemm(d_ctx, b.ca_v.weight, b.ca_v.bias, ca_v_cache_[i], T, C, C, stream);
    }

    hip_check(hipStreamSynchronize(stream), "sync set_prompt_embeds");
    hipFree(d_ctx0);
    hipFree(d_ctx);
}

void WearActDiT::forward_denoise_core(
    const bf16_t* noisy_x,
    const bf16_t* src_y,
    int timestep,
    int step_idx,
    bf16_t* pred_x0_out,
    hipStream_t stream) {
    const int blk = cfg_.num_frame_per_block;
    const int C = cfg_.dim;
    const int FFN = cfg_.ffn_dim;
    const int H = cfg_.num_heads;
    const int blk_tok = blk * frame_seqlen_;
    const int S = 2 * blk_tok;
    const int S_pad = align16(S);

    const int cached_tokens = local_end_tokens_;
    const int cached_frames = cached_tokens / frame_seqlen_;
    const int S_kv = cached_tokens + S;

    launch_patchify_1x2x2(noisy_x, buf_patches_, blk, cfg_.in_dim, lat_h_, lat_w_, stream);
    launch_patchify_1x2x2(src_y, buf_patches_ + static_cast<size_t>(blk_tok) * (cfg_.in_dim * 4), blk, cfg_.in_dim, lat_h_, lat_w_, stream);
    blas_.bf16_gemm(buf_patches_, patch_embed_.weight, patch_embed_.bias, buf_x_, S, C, cfg_.in_dim * 4, stream);

    const auto& tc_noisy = time_cache_.at(timestep);
    const auto& tc_zero = time_cache_.at(0);
    for (int f = 0; f < blk; ++f) {
        hipMemcpyAsync(buf_e_frame_ + static_cast<size_t>(f) * 6 * C, tc_noisy.e_proj, 6 * C * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
        hipMemcpyAsync(buf_e_frame_ + static_cast<size_t>(blk + f) * 6 * C, tc_zero.e_proj, 6 * C * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
        hipMemcpyAsync(buf_e_head_ + static_cast<size_t>(f) * C, tc_noisy.e_head, C * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
    }

    const auto& rope_dbl = rope_denoise_cache_.at(cached_frames);
    const float* cos_cur = rope_dbl.first;
    const float* sin_cur = rope_dbl.second;

    for (int li = 0; li < cfg_.num_layers; ++li) {
        const auto& b = blocks_[li];

        launch_fused_ln_mod_to_fp8(
            buf_x_, buf_e_frame_, b.modulation, buf_tmp_, buf_fp8_, buf_amax_, buf_scale_,
            S, S_pad, C, frame_seqlen_, 0, 1, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.sa_qkv.weight, b.sa_qkv.scale, b.sa_qkv.bias, buf_qkv_, S_pad, 3 * C, C, stream);

        if (step_idx == 0 && cached_tokens > 0) {
            launch_apply_rope_bf16(kv_k_[li], rope_cos_, rope_sin_, kv_k_roped_[li], cached_tokens, H, stream);
        }
        launch_fused_split_qkv_rmsnorm_rope(
            buf_qkv_, b.sa_norm_q, b.sa_norm_k, cos_cur, sin_cur,
            buf_q_,
            kv_k_roped_[li] + static_cast<size_t>(cached_tokens) * C,
            kv_v_[li] + static_cast<size_t>(cached_tokens) * C,
            nullptr, nullptr,
            S, C, H, stream);

        launch_flash_attn_bf16_shd(buf_q_, kv_k_roped_[li], kv_v_[li], buf_attn_out_, buf_lse_, S, S_kv, H, stream);
        launch_quant_bf16_to_fp8_pad(buf_attn_out_, buf_fp8_, buf_amax_, buf_scale_, S, S_pad, C, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.sa_o.weight, b.sa_o.scale, b.sa_o.bias, buf_proj_out_, S_pad, C, C, stream);

        launch_fused_res_gate_ln3_to_fp8(
            buf_x_, buf_proj_out_, buf_e_frame_, b.modulation, b.norm3_w, b.norm3_b,
            buf_tmp_, buf_fp8_, buf_amax_, buf_scale_, S, S_pad, C, frame_seqlen_, 2, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ca_q.weight, b.ca_q.scale, b.ca_q.bias, buf_proj_out_, S_pad, C, C, stream);
        launch_rmsnorm_bf16(buf_proj_out_, b.ca_norm_q, buf_q_, S, C, stream);
        launch_flash_attn_bf16_shd(buf_q_, ca_k_cache_[li], ca_v_cache_[li], buf_attn_out_, buf_lse_, S, cfg_.text_len, H, stream);
        launch_quant_bf16_to_fp8_pad(buf_attn_out_, buf_fp8_, buf_amax_, buf_scale_, S, S_pad, C, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ca_o.weight, b.ca_o.scale, b.ca_o.bias, buf_proj_out_, S_pad, C, C, stream);

        launch_fused_res_ln_mod_to_fp8(
            buf_x_, buf_proj_out_, buf_e_frame_, b.modulation, buf_tmp_, buf_fp8_, buf_amax_, buf_scale_,
            S, S_pad, C, frame_seqlen_, 3, 4, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ffn_0.weight, b.ffn_0.scale, b.ffn_0.bias, buf_ffn_, S_pad, FFN, C, stream);
        launch_fused_gelu_to_fp8(buf_ffn_, buf_fp8_, buf_amax_, buf_scale_, S, S_pad, FFN, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ffn_2.weight, b.ffn_2.scale, b.ffn_2.bias, buf_proj_out_, S_pad, C, FFN, stream);
        launch_fused_res_gate_bf16(buf_x_, buf_proj_out_, buf_e_frame_, b.modulation, S, C, frame_seqlen_, 5, stream);
    }

    launch_head_ln_mod_bf16(buf_x_, buf_e_head_, head_mod_, buf_tmp_, blk_tok, C, frame_seqlen_, stream);
    blas_.bf16_gemm(buf_tmp_, head_linear_.weight, head_linear_.bias, buf_head_out_, blk_tok, cfg_.out_dim * 4, C, stream);
    const float sigma_t = sigma_for_timestep(timestep);
    launch_unpatchify_and_flow_to_x0(buf_head_out_, noisy_x, pred_x0_out, sigma_t, blk, cfg_.out_dim, lat_h_, lat_w_, stream);
}

void WearActDiT::forward_commit_core(
    const bf16_t* clean_x,
    int num_frames,
    int /*start_frame*/,
    bool roll_cache,
    hipStream_t stream) {
    const int C = cfg_.dim;
    const int FFN = cfg_.ffn_dim;
    const int H = cfg_.num_heads;
    const int S = num_frames * frame_seqlen_;
    const int S_pad = align16(S);

    launch_patchify_1x2x2(clean_x, buf_patches_, num_frames, cfg_.in_dim, lat_h_, lat_w_, stream);
    blas_.bf16_gemm(buf_patches_, patch_embed_.weight, patch_embed_.bias, buf_x_, S, C, cfg_.in_dim * 4, stream);

    const auto& tc_zero = time_cache_.at(0);
    for (int f = 0; f < num_frames; ++f) {
        hipMemcpyAsync(buf_e_frame_ + static_cast<size_t>(f) * 6 * C, tc_zero.e_proj, 6 * C * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
    }

    const int write_offset = roll_cache ? (physical_cache_tokens_ - S) : local_end_tokens_;
    const int num_evicted = roll_cache ? (local_end_tokens_ + S - physical_cache_tokens_) : 0;
    const int num_rolled = roll_cache ? (local_end_tokens_ - num_evicted - sink_tokens_) : 0;

    for (int li = 0; li < cfg_.num_layers; ++li) {
        const auto& b = blocks_[li];

        launch_fused_ln_mod_to_fp8(
            buf_x_, buf_e_frame_, b.modulation, buf_tmp_, buf_fp8_, buf_amax_, buf_scale_,
            S, S_pad, C, frame_seqlen_, 0, 1, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.sa_qkv.weight, b.sa_qkv.scale, b.sa_qkv.bias, buf_qkv_, S_pad, 3 * C, C, stream);

        if (roll_cache && num_rolled > 0) {
            if (num_rolled <= num_evicted) {
                hipMemcpyAsync(
                    kv_k_[li] + static_cast<size_t>(sink_tokens_) * C,
                    kv_k_[li] + static_cast<size_t>(sink_tokens_ + num_evicted) * C,
                    static_cast<size_t>(num_rolled) * C * sizeof(bf16_t),
                    hipMemcpyDeviceToDevice, stream);
                hipMemcpyAsync(
                    kv_v_[li] + static_cast<size_t>(sink_tokens_) * C,
                    kv_v_[li] + static_cast<size_t>(sink_tokens_ + num_evicted) * C,
                    static_cast<size_t>(num_rolled) * C * sizeof(bf16_t),
                    hipMemcpyDeviceToDevice, stream);
            } else {
                hipMemcpyAsync(buf_tmp_, kv_k_[li] + static_cast<size_t>(sink_tokens_ + num_evicted) * C,
                               static_cast<size_t>(num_rolled) * C * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
                hipMemcpyAsync(kv_k_[li] + static_cast<size_t>(sink_tokens_) * C, buf_tmp_,
                               static_cast<size_t>(num_rolled) * C * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
                hipMemcpyAsync(buf_tmp_, kv_v_[li] + static_cast<size_t>(sink_tokens_ + num_evicted) * C,
                               static_cast<size_t>(num_rolled) * C * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
                hipMemcpyAsync(kv_v_[li] + static_cast<size_t>(sink_tokens_) * C, buf_tmp_,
                               static_cast<size_t>(num_rolled) * C * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
            }
        }

        launch_fused_split_qkv_rmsnorm_rope(
            buf_qkv_, b.sa_norm_q, b.sa_norm_k, rope_cos_, rope_sin_,
            buf_q_, buf_k_attn_, buf_v_attn_,
            kv_k_[li] + static_cast<size_t>(write_offset) * C,
            kv_v_[li] + static_cast<size_t>(write_offset) * C,
            S, C, H, stream);

        if (li == cfg_.num_layers - 1) break;

        launch_flash_attn_bf16_shd(buf_q_, buf_k_attn_, buf_v_attn_, buf_attn_out_, buf_lse_, S, S, H, stream);
        launch_quant_bf16_to_fp8_pad(buf_attn_out_, buf_fp8_, buf_amax_, buf_scale_, S, S_pad, C, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.sa_o.weight, b.sa_o.scale, b.sa_o.bias, buf_proj_out_, S_pad, C, C, stream);

        launch_fused_res_gate_ln3_to_fp8(
            buf_x_, buf_proj_out_, buf_e_frame_, b.modulation, b.norm3_w, b.norm3_b,
            buf_tmp_, buf_fp8_, buf_amax_, buf_scale_, S, S_pad, C, frame_seqlen_, 2, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ca_q.weight, b.ca_q.scale, b.ca_q.bias, buf_proj_out_, S_pad, C, C, stream);
        launch_rmsnorm_bf16(buf_proj_out_, b.ca_norm_q, buf_q_, S, C, stream);
        launch_flash_attn_bf16_shd(buf_q_, ca_k_cache_[li], ca_v_cache_[li], buf_attn_out_, buf_lse_, S, cfg_.text_len, H, stream);
        launch_quant_bf16_to_fp8_pad(buf_attn_out_, buf_fp8_, buf_amax_, buf_scale_, S, S_pad, C, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ca_o.weight, b.ca_o.scale, b.ca_o.bias, buf_proj_out_, S_pad, C, C, stream);

        launch_fused_res_ln_mod_to_fp8(
            buf_x_, buf_proj_out_, buf_e_frame_, b.modulation, buf_tmp_, buf_fp8_, buf_amax_, buf_scale_,
            S, S_pad, C, frame_seqlen_, 3, 4, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ffn_0.weight, b.ffn_0.scale, b.ffn_0.bias, buf_ffn_, S_pad, FFN, C, stream);
        launch_fused_gelu_to_fp8(buf_ffn_, buf_fp8_, buf_amax_, buf_scale_, S, S_pad, FFN, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ffn_2.weight, b.ffn_2.scale, b.ffn_2.bias, buf_proj_out_, S_pad, C, FFN, stream);
        launch_fused_res_gate_bf16(buf_x_, buf_proj_out_, buf_e_frame_, b.modulation, S, C, frame_seqlen_, 5, stream);
    }
}

void WearActDiT::commit_reference(const bf16_t* ref_latent_dev, hipStream_t stream) {
    forward_commit_core(ref_latent_dev, num_ref_, 0, false, stream);
    const int S = num_ref_ * frame_seqlen_;
    local_end_tokens_ += S;
    global_end_tokens_ += S;
}

void WearActDiT::denoise_step(
    const bf16_t* noisy_x_dev,
    const bf16_t* src_y_dev,
    int timestep,
    int /*start_frame*/,
    int step_idx,
    bf16_t* pred_x0_out,
    bool /*use_cuda_graph*/,
    hipStream_t stream) {
    forward_denoise_core(noisy_x_dev, src_y_dev, timestep, step_idx, pred_x0_out, stream);
}

void WearActDiT::commit_chunk(
    const bf16_t* clean_x_dev,
    int start_frame,
    bool /*use_cuda_graph*/,
    hipStream_t stream) {
    const int S = cfg_.num_frame_per_block * frame_seqlen_;
    const bool roll = (local_end_tokens_ + S > physical_cache_tokens_);
    forward_commit_core(clean_x_dev, cfg_.num_frame_per_block, start_frame, roll, stream);
    global_end_tokens_ = (start_frame + cfg_.num_frame_per_block) * frame_seqlen_;
    local_end_tokens_ = roll ? physical_cache_tokens_ : (local_end_tokens_ + S);
}

}  // namespace wearact
