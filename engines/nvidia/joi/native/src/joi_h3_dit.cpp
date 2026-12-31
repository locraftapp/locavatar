#include "joi_h3_dit.h"
#include "recavsr_kernels.h"
#include "safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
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
    ck_cuda(cudaMalloc(&ptr, std::max<size_t>(1, count) * sizeof(T)), "joi_h3 cudaMalloc");
    ck_cuda(cudaMemset(ptr, 0, std::max<size_t>(1, count) * sizeof(T)), "joi_h3 cudaMemset");
    tracker.push_back(ptr);
    return static_cast<T*>(ptr);
}

inline int align16(int v) { return ((v + 15) / 16) * 16; }

void build_frame_grid(int H, int W, std::vector<double>& hh, std::vector<double>& ww, std::vector<double>& w_axis) {
    double sqrt_area = std::sqrt(static_cast<double>(H) * static_cast<double>(W));
    auto axis = [&](int dim, std::vector<double>& out) {
        int n = dim / 2;
        double ratio = static_cast<double>(dim) / sqrt_area;
        double left = (1.0 - ratio) * 0.5;
        out.resize(n);
        for (int i = 0; i < n; ++i) {
            out[i] = (left + ratio * static_cast<double>(i) / static_cast<double>(n)) * 32.0;
        }
    };
    std::vector<double> h_axis;
    axis(H, h_axis);
    axis(W, w_axis);
    int nh = H / 2, nw = W / 2;
    hh.resize(nh * nw);
    ww.resize(nh * nw);
    for (int y = 0; y < nh; ++y) {
        for (int x = 0; x < nw; ++x) {
            hh[y * nw + x] = h_axis[y];
            ww[y * nw + x] = w_axis[x];
        }
    }
}

void build_h3_rope_tables(
    const std::vector<double>& pos_t,
    const std::vector<double>& pos_y,
    const std::vector<double>& pos_x,
    std::vector<float>& cos96,
    std::vector<float>& sin96) {
    size_t M = pos_t.size();
    cos96.resize(M * 96);
    sin96.resize(M * 96);
    float inv_freq[16];
    for (int k = 0; k < 16; ++k) {
        inv_freq[k] = static_cast<float>(1.0 / std::pow(10000.0, static_cast<double>(2 * k) / 32.0));
    }
    for (size_t m = 0; m < M; ++m) {
        float t = static_cast<float>(pos_t[m]);
        float y = static_cast<float>(pos_y[m]);
        float x = static_cast<float>(pos_x[m]);
        for (int k = 0; k < 16; ++k) {
            float ft = t * inv_freq[k];
            float fy = y * inv_freq[k];
            float fx = x * inv_freq[k];
            float ct = std::cos(ft), st = std::sin(ft);
            float cy = std::cos(fy), sy = std::sin(fy);
            float cx = std::cos(fx), sx = std::sin(fx);
            cos96[m * 96 + k] = ct;       sin96[m * 96 + k] = st;
            cos96[m * 96 + 16 + k] = cy;  sin96[m * 96 + 16 + k] = sy;
            cos96[m * 96 + 32 + k] = cx;  sin96[m * 96 + 32 + k] = sx;
            cos96[m * 96 + 48 + k] = ct;  sin96[m * 96 + 48 + k] = st;
            cos96[m * 96 + 64 + k] = cy;  sin96[m * 96 + 64 + k] = sy;
            cos96[m * 96 + 80 + k] = cx;  sin96[m * 96 + 80 + k] = sx;
        }
    }
}

}  // namespace

JoiH3DiT::~JoiH3DiT() { release_all(); }

void JoiH3DiT::release_all() {
    free_clip();
    free_weights();
}

void JoiH3DiT::free_weights() {
    for (void* p : owned_weights_) {
        if (p) cudaFree(p);
    }
    owned_weights_.clear();
    blocks_.clear();
    block_mods_.clear();
}

void JoiH3DiT::free_clip() {
    for (void* p : owned_clip_) {
        if (p) cudaFree(p);
    }
    owned_clip_.clear();
    chunks_.clear();
    sink_rotations_.clear();
    kv_caches_.clear();
    kv_scales_.clear();
    prefix_kv_.clear();
    prefix_scales_.clear();
    step_res_.clear();
    skip_first_.clear();
    skip_second_.clear();
    reuse_ends_.clear();
    clean_schedule_.clear();
    spans_.clear();
    ws_w_i8_ = nullptr;
    ws_x_i8_ = nullptr;
    ws_x_scale_ = nullptr;
    ws_y_i32_ = nullptr;
    ws_hidden_ = nullptr;
    ws_before_ = nullptr;
    ws_q_ = ws_k_ = ws_v_ = ws_attn_out_ = ws_kv_bf16_ = nullptr;
    ws_lse_ = nullptr;
    ws_patches_ = ws_vid_emb_ = ws_norm_out_ = ws_pred_ = nullptr;
    ws_video_f32_ = nullptr;
    kv_len_ = 0;
    prefix_len_ = 0;
    active_sink_cos_ = active_sink_sin_ = nullptr;
}

void JoiH3DiT::load_safetensors(const std::string& path) {
    free_weights();
    wearact::SafetensorsFile sf;
    if (!sf.open(path)) {
        throw std::runtime_error("Cannot open Joi 44L W4A8 safetensors: " + path);
    }

    // 1. Codebook (16 FP32 entries -> constant memory)
    const float* cb_ptr = static_cast<const float*>(sf.data_ptr("codebook"));
    joi_upload_w4a8_codebook(cb_ptr);

    // 2. AdaLN keys & FlowMatchScheduler(3, shift=4.0, final_step_size_scale=0.85)
    const auto& km = sf.meta("adaln.keys");
    adaln_keys_.resize(static_cast<size_t>(km.numel()));
    std::memcpy(adaln_keys_.data(), sf.data_ptr("adaln.keys"), adaln_keys_.size() * sizeof(int32_t));

    auto find_key_idx = [&](int32_t target) -> int {
        for (size_t i = 0; i < adaln_keys_.size(); ++i) {
            if (adaln_keys_[i] == target) return static_cast<int>(i);
        }
        throw std::runtime_error("Missing adaln key " + std::to_string(target));
    };

    float shift = 4.0f;
    float final_scale = 0.85f;
    for (int s = 0; s < 3; ++s) {
        float base = 1.0f - static_cast<float>(s) / (2.0f + final_scale);
        sigmas_[s] = (shift * base) / (1.0f + (shift - 1.0f) * base);
    }
    deltas_[0] = sigmas_[1] - sigmas_[0];
    deltas_[1] = sigmas_[2] - sigmas_[1];
    deltas_[2] = -sigmas_[2];
    for (int s = 0; s < 3; ++s) {
        int32_t tk = static_cast<int32_t>(std::llround((1.0 - static_cast<double>(sigmas_[s])) * 1000000.0));
        step_key_idx_[s] = find_key_idx(tk);
    }
    clean_key_idx_ = find_key_idx(1000000);

    auto load_bf16 = [&](const std::string& k) -> __nv_bfloat16* {
        void* p = sf.upload_cuda(k, wearact::DType::BF16);
        owned_weights_.push_back(p);
        return static_cast<__nv_bfloat16*>(p);
    };
    auto load_raw = [&](const std::string& k) -> void* {
        void* p = sf.upload_cuda_raw(k);
        owned_weights_.push_back(p);
        return p;
    };
    auto load_bf16_lin = [&](const std::string& pfx, int N, int K) -> Bf16LinearH3 {
        Bf16LinearH3 w;
        w.weight = load_bf16(pfx + ".weight");
        if (sf.has(pfx + ".bias")) w.bias = load_bf16(pfx + ".bias");
        w.N = N;
        w.K = K;
        return w;
    };
    auto load_int8_lin = [&](const std::string& pfx, int N, int K) -> Int8Linear {
        Int8Linear w;
        w.weight = static_cast<int8_t*>(load_raw(pfx + ".weight"));
        w.scale = static_cast<float*>(load_raw(pfx + ".scale"));
        w.N = N;
        w.K = K;
        return w;
    };
    auto load_w4a8_lin = [&](const std::string& pfx, int N, int K) -> W4A8Linear {
        W4A8Linear w;
        w.qdata = static_cast<uint8_t*>(load_raw(pfx + ".qdata"));
        w.gscale = static_cast<__nv_fp8_e4m3*>(load_raw(pfx + ".gscale"));
        w.inv_rm = static_cast<float*>(load_raw(pfx + ".inv_rm"));
        w.w_scale = static_cast<float*>(load_raw(pfx + ".w_scale"));
        w.N = N;
        w.K = K;
        return w;
    };

    proj_in_ = load_bf16_lin("proj_in", HIDDEN, 96);
    audio_proj_in_ = load_bf16_lin("audio_proj_in", HIDDEN, 32);
    context_embedder_ = load_bf16_lin("context_embedder", HIDDEN, 5120);
    proj_out_ = load_bf16_lin("proj_out", 96, HIDDEN);
    refiner_final_norm_ = load_bf16("token_refiner.final_norm.weight");
    norm_out_w_ = load_bf16("norm_out.weight");
    norm_out_shift_ = load_bf16("norm_out.shift");
    norm_out_scale_ = load_bf16("norm_out.scale");

    for (int r = 0; r < 2; ++r) {
        std::string pfx = "refiner." + std::to_string(r);
        refiner_[r].norm1 = load_bf16(pfx + ".norm1");
        refiner_[r].norm2 = load_bf16(pfx + ".norm2");
        refiner_[r].norm_q = load_bf16(pfx + ".norm_q");
        refiner_[r].norm_k = load_bf16(pfx + ".norm_k");
        refiner_[r].qkv = load_int8_lin(pfx + ".qkv", 3 * INNER_DIM, HIDDEN);
        refiner_[r].out = load_int8_lin(pfx + ".out", HIDDEN, INNER_DIM);
        refiner_[r].ff_up = load_int8_lin(pfx + ".ff_up", 2 * FFN_DIM, HIDDEN);
        refiner_[r].ff_down = load_int8_lin(pfx + ".ff_down", HIDDEN, FFN_DIM);
    }

    num_layers_ = std::stoi(sf.metadata_value("num_layers", "44"));
    blocks_.resize(num_layers_);
    block_mods_.resize(num_layers_);

    // Build pre-sliced [6, HIDDEN] modulation tables on GPU for step 0, 1, 2, 3(clean)
    size_t row3_bytes = static_cast<size_t>(3) * HIDDEN * sizeof(__nv_bfloat16);
    for (int i = 0; i < num_layers_; ++i) {
        std::string pfx = "b." + std::to_string(i);
        auto& b = blocks_[i];
        b.norm1 = load_bf16(pfx + ".norm1");
        b.norm2 = load_bf16(pfx + ".norm2");
        b.norm_q = load_bf16(pfx + ".norm_q");
        b.norm_k = load_bf16(pfx + ".norm_k");
        b.qkv = load_w4a8_lin(pfx + ".qkv", 3 * INNER_DIM, HIDDEN);
        b.out = load_w4a8_lin(pfx + ".out", HIDDEN, INNER_DIM);
        b.ff_up = load_w4a8_lin(pfx + ".ff_up", 2 * FFN_DIM, HIDDEN);
        b.ff_down = load_w4a8_lin(pfx + ".ff_down", HIDDEN, FFN_DIM);

        // Slice adaln [7, 6, 3*HIDDEN] directly from host mmap into compact GPU [4 steps][6 slots][6 rows, HIDDEN]
        const uint16_t* h_adaln = static_cast<const uint16_t*>(sf.data_ptr(pfx + ".adaln"));
        block_mods_[i].resize(4);
        int keys_for_step[4] = {step_key_idx_[0], step_key_idx_[1], step_key_idx_[2], clean_key_idx_};
        for (int st = 0; st < 4; ++st) {
            block_mods_[i][st].resize(6);
            int k_noisy = keys_for_step[st];
            int k_clean = clean_key_idx_;
            for (int sl = 0; sl < 6; ++sl) {
                __nv_bfloat16* dev_m = alloc_dev<__nv_bfloat16>(6 * HIDDEN, owned_weights_);
                const uint16_t* src_noisy = h_adaln + (static_cast<size_t>(k_noisy) * 6 + sl) * (3 * HIDDEN);
                const uint16_t* src_clean = h_adaln + (static_cast<size_t>(k_clean) * 6 + sl) * (3 * HIDDEN);
                ck_cuda(cudaMemcpy(dev_m, src_noisy, row3_bytes, cudaMemcpyHostToDevice), "adaln noisy");
                ck_cuda(cudaMemcpy(dev_m + 3 * HIDDEN, src_clean, row3_bytes, cudaMemcpyHostToDevice), "adaln clean");
                block_mods_[i][st][sl] = dev_m;
            }
        }
    }

    std::printf("[joi_h3_dit] Loaded %d W4A8 blocks + 2 INT8 refiner blocks from %s\n", num_layers_, path.c_str());
}

JoiConditioningSample JoiH3DiT::load_sample(const std::string& path) {
    wearact::SafetensorsFile sf;
    if (!sf.open(path)) {
        throw std::runtime_error("Cannot open sample safetensors: " + path);
    }
    JoiConditioningSample s;
    const int32_t* vs = static_cast<const int32_t*>(sf.data_ptr("video_latent_shape"));
    const int32_t* as = static_cast<const int32_t*>(sf.data_ptr("audio_latent_shape"));
    s.video_t = vs[2];
    int src_h = vs[3], src_w = vs[4];
    // Match profiles.py target_latent_hw(352, src_h, src_w): (40, 22) / (22, 40) / (22, 22)
    if (src_h > src_w) { s.latent_h = 40; s.latent_w = 22; }
    else if (src_h < src_w) { s.latent_h = 22; s.latent_w = 40; }
    else { s.latent_h = 22; s.latent_w = 22; }

    s.audio_ch = as[0];
    s.audio_t = as[2];
    s.ref_latent_t = std::stoi(sf.metadata_value("ref_latent_t", "1"));
    s.ref_latent_h = std::stoi(sf.metadata_value("ref_latent_h", std::to_string(src_h)));
    s.ref_latent_w = std::stoi(sf.metadata_value("ref_latent_w", std::to_string(src_w)));

    auto copy_f32 = [&](const std::string& k, std::vector<float>& dst) {
        const auto& m = sf.meta(k);
        dst.resize(static_cast<size_t>(m.numel()));
        std::memcpy(dst.data(), sf.data_ptr(k), dst.size() * sizeof(float));
    };
    copy_f32("audio_latents", s.audio_latents);
    copy_f32("visual_anchor_aug", s.visual_anchor_aug);
    copy_f32("input_audio", s.input_audio);
    const auto& ia_m = sf.meta("input_audio");
    if (ia_m.shape.size() == 2) {
        s.input_audio_channels = static_cast<int>(ia_m.shape[0]);
        s.input_audio_samples = static_cast<int>(ia_m.shape[1]);
    } else {
        s.input_audio_channels = 1;
        s.input_audio_samples = static_cast<int>(ia_m.numel());
    }

    const auto& pm = sf.meta("prompt_embeds");
    s.text_len = static_cast<int>(pm.shape[0]);
    s.prompt_embeds_bf16.resize(static_cast<size_t>(pm.numel()));
    std::memcpy(s.prompt_embeds_bf16.data(), sf.data_ptr("prompt_embeds"), s.prompt_embeds_bf16.size() * sizeof(uint16_t));

    const auto& tm = sf.meta("text_tags");
    s.text_tags.resize(static_cast<size_t>(tm.numel()));
    std::memcpy(s.text_tags.data(), sf.data_ptr("text_tags"), s.text_tags.size() * sizeof(int32_t));
    return s;
}

void JoiH3DiT::run_w4a8_linear(Int8BlasContext& i8_blas, const W4A8Linear& w, int M_pad, cudaStream_t stream) {
    launch_w4a8_unpack_to_s8(w.qdata, w.gscale, w.inv_rm, ws_w_i8_, w.N, w.K, stream);
    i8_blas.int8_gemm(ws_x_i8_, ws_w_i8_, ws_y_i32_, M_pad, w.N, w.K, stream);
}

void JoiH3DiT::run_token_refiner(
    wearact::BlasContext& bf16_blas, Int8BlasContext& i8_blas,
    __nv_bfloat16* x, int M, cudaStream_t stream) {
    int M_pad = align16(M);
    for (int r = 0; r < 2; ++r) {
        const auto& b = refiner_[r];
        launch_rms_fwht256_quant_s8(x, b.norm1, ws_x_i8_, ws_x_scale_, M, M_pad, HIDDEN, NORM_EPS, stream);
        i8_blas.int8_gemm(ws_x_i8_, b.qkv.weight, ws_y_i32_, M_pad, b.qkv.N, b.qkv.K, stream);
        launch_dequant_i32_qkv_norm_rope(
            ws_y_i32_, ws_x_scale_, b.qkv.scale, b.norm_q, b.norm_k,
            nullptr, nullptr, ws_q_, ws_k_, ws_v_, M, HEADS, NORM_EPS, stream);
        wearact::launch_flash_attn_bf16_shd(ws_q_, ws_k_, ws_v_, ws_attn_out_, ws_lse_, M, M, HEADS, stream);
        launch_fwht256_quant_s8(ws_attn_out_, ws_x_i8_, ws_x_scale_, M, M_pad, INNER_DIM, stream);
        i8_blas.int8_gemm(ws_x_i8_, b.out.weight, ws_y_i32_, M_pad, b.out.N, b.out.K, stream);
        launch_dequant_i32_res_add(x, ws_y_i32_, ws_x_scale_, b.out.scale, M, HIDDEN, stream);

        launch_rms_fwht256_quant_s8(x, b.norm2, ws_x_i8_, ws_x_scale_, M, M_pad, HIDDEN, NORM_EPS, stream);
        i8_blas.int8_gemm(ws_x_i8_, b.ff_up.weight, ws_y_i32_, M_pad, b.ff_up.N, b.ff_up.K, stream);
        launch_dequant_swiglu_fwht256_quant_s8(ws_y_i32_, ws_x_scale_, b.ff_up.scale, ws_x_i8_, ws_x_scale_, M, M_pad, FFN_DIM, stream);
        i8_blas.int8_gemm(ws_x_i8_, b.ff_down.weight, ws_y_i32_, M_pad, b.ff_down.N, b.ff_down.K, stream);
        launch_dequant_i32_res_add(x, ws_y_i32_, ws_x_scale_, b.ff_down.scale, M, HIDDEN, stream);
    }
    launch_rmsnorm_eps_bf16(x, refiner_final_norm_, x, M, HIDDEN, NORM_EPS, stream);
}

void JoiH3DiT::run_blocks(
    Int8BlasContext& i8_blas,
    __nv_bfloat16* hidden,
    const int32_t* d_tags,
    const float* d_rope_cos,
    const float* d_rope_sin,
    int M,
    int step_idx,
    bool write_kv,
    bool is_prefix,
    bool record_probe,
    int probe_step,
    cudaStream_t stream) {
    int M_pad = align16(M);
    int mod_step = is_prefix ? 3 : step_idx;  // prefix uses clean key (step 3)
    size_t hidden_bytes = static_cast<size_t>(M) * HIDDEN * sizeof(__nv_bfloat16);

    std::vector<uint16_t> h_probe_before, h_probe_after;
    if (record_probe) {
        h_probe_before.resize(probe_rows_.size() * HIDDEN);
        h_probe_after.resize(probe_rows_.size() * HIDDEN);
    }

    for (int idx = 0; idx < num_layers_; ++idx) {
        if (!is_prefix && ((step_idx == 0 && skip_first_.count(idx)) || (step_idx == 1 && skip_second_.count(idx)))) {
            if (step_idx == 1) {
                auto it = step_res_.find(idx);
                if (it != step_res_.end()) {
                    launch_add_inplace_bf16(hidden, it->second, static_cast<int64_t>(M) * HIDDEN, stream);
                }
            }
            continue;
        }

        if (!is_prefix && step_idx == 0 && step_res_.count(idx)) {
            cudaMemcpyAsync(ws_before_, hidden, hidden_bytes, cudaMemcpyDeviceToDevice, stream);
        }

        if (record_probe && (probe_step == 0 || probe_step == 1)) {
            for (size_t pr = 0; pr < probe_rows_.size(); ++pr) {
                cudaMemcpyAsync(
                    h_probe_before.data() + pr * HIDDEN,
                    hidden + static_cast<size_t>(probe_rows_[pr]) * HIDDEN,
                    HIDDEN * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream);
            }
            cudaStreamSynchronize(stream);
        }

        const auto& b = blocks_[idx];
        const auto& mods = block_mods_[idx][mod_step];
        // mods: 0=shift1, 1=scale1, 2=gate1, 3=shift2, 4=scale2, 5=gate2

        // 1. RMSNorm1 + AdaLN1 + Sylvester FWHT-256 + INT8 quant -> W4A8 QKV -> QK-RMSNorm + 3D-MRoPE
        launch_rms_adaln_fwht256_quant_s8(
            hidden, b.norm1, mods[1], mods[0], d_tags, ws_x_i8_, ws_x_scale_, M, M_pad, HIDDEN, NORM_EPS, stream);
        run_w4a8_linear(i8_blas, b.qkv, M_pad, stream);
        launch_dequant_i32_qkv_norm_rope(
            ws_y_i32_, ws_x_scale_, b.qkv.w_scale, b.norm_q, b.norm_k,
            d_rope_cos, d_rope_sin, ws_q_, ws_k_, ws_v_, M, HEADS, NORM_EPS, stream);

        // 2. FP8 KV Cache pack / expand + FlashAttention-2
        if (is_prefix) {
            launch_h3_fp8_kv_pack(ws_k_, ws_v_, kv_caches_[idx], kv_scales_[idx], M, 0, capacity_, HEADS, stream);
            wearact::launch_flash_attn_bf16_shd(ws_q_, ws_k_, ws_v_, ws_attn_out_, ws_lse_, M, M, HEADS, stream);
        } else {
            if (write_kv) {
                launch_h3_fp8_kv_pack(ws_k_, ws_v_, kv_caches_[idx], kv_scales_[idx], M, kv_len_, capacity_, HEADS, stream);
            }
            launch_h3_fp8_kv_expand_and_append(
                kv_caches_[idx], kv_scales_[idx], ws_k_, ws_v_,
                active_sink_cos_, active_sink_sin_,
                ws_kv_bf16_, kv_len_, M, capacity_, HEADS, sink_start_, sink_end_, stream);
            __nv_bfloat16* k_full = ws_kv_bf16_;
            __nv_bfloat16* v_full = ws_kv_bf16_ + static_cast<size_t>(capacity_) * INNER_DIM;
            wearact::launch_flash_attn_bf16_shd(
                ws_q_, k_full, v_full, ws_attn_out_, ws_lse_, M, kv_len_ + M, HEADS, stream);
        }

        // 3. Attention output W4A8 -> Fused gated residual + RMSNorm2 + AdaLN2 + FWHT-256 + INT8 quant
        launch_fwht256_quant_s8(ws_attn_out_, ws_x_i8_, ws_x_scale_, M, M_pad, INNER_DIM, stream);
        run_w4a8_linear(i8_blas, b.out, M_pad, stream);
        launch_dequant_gated_res_rms_adaln_fwht256_quant_s8(
            hidden, ws_y_i32_, ws_x_scale_, b.out.w_scale, mods[2],
            b.norm2, mods[4], mods[3], d_tags, ws_x_i8_, ws_x_scale_, M, M_pad, HIDDEN, NORM_EPS, stream);

        // 4. FFN up W4A8 -> Fused SwiGLU + FWHT-256 + INT8 quant -> FFN down W4A8 -> Fused gated residual
        run_w4a8_linear(i8_blas, b.ff_up, M_pad, stream);
        launch_dequant_swiglu_fwht256_quant_s8(
            ws_y_i32_, ws_x_scale_, b.ff_up.w_scale, ws_x_i8_, ws_x_scale_, M, M_pad, FFN_DIM, stream);
        run_w4a8_linear(i8_blas, b.ff_down, M_pad, stream);
        launch_dequant_i32_gated_add(hidden, ws_y_i32_, ws_x_scale_, b.ff_down.w_scale, mods[5], d_tags, M, HIDDEN, stream);

        // Save step-0 span residual for step-1 reuse
        if (!is_prefix && step_idx == 0) {
            auto it = reuse_ends_.find(idx);
            if (it != reuse_ends_.end()) {
                launch_sub_bf16(hidden, ws_before_, step_res_[it->second], static_cast<int64_t>(M) * HIDDEN, stream);
            }
        }

        if (record_probe && (probe_step == 0 || probe_step == 1)) {
            for (size_t pr = 0; pr < probe_rows_.size(); ++pr) {
                cudaMemcpyAsync(
                    h_probe_after.data() + pr * HIDDEN,
                    hidden + static_cast<size_t>(probe_rows_[pr]) * HIDDEN,
                    HIDDEN * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream);
            }
            cudaStreamSynchronize(stream);
            std::vector<float> diff(probe_rows_.size() * HIDDEN);
            for (size_t k = 0; k < diff.size(); ++k) {
                uint32_t ub = static_cast<uint32_t>(h_probe_before[k]) << 16;
                uint32_t ua = static_cast<uint32_t>(h_probe_after[k]) << 16;
                float fb, fa;
                std::memcpy(&fb, &ub, 4);
                std::memcpy(&fa, &ua, 4);
                diff[k] = fa - fb;
            }
            probe_diffs_[probe_step][idx] = std::move(diff);
        }
    }
}

void JoiH3DiT::commit_kv(int n_tokens, cudaStream_t stream) {
    spans_.push_back(n_tokens);
    if (static_cast<int>(spans_.size()) > cfg_.history) {
        int old = spans_[cfg_.sink];
        spans_.erase(spans_.begin() + cfg_.sink);
        int first = prefix_len_;
        for (int s = 0; s < cfg_.sink; ++s) first += spans_[s];
        int kept = 0;
        for (size_t s = cfg_.sink; s < spans_.size(); ++s) kept += spans_[s];
        if (kept > 0) {
            size_t kv_bytes = static_cast<size_t>(kept) * INNER_DIM * sizeof(__nv_fp8_e4m3);
            size_t sc_bytes = static_cast<size_t>(kept) * HEADS * sizeof(__half);
            // Use ws_kv_bf16_ as non-overlapping staging buffer!
            auto* tmp_kv = reinterpret_cast<__nv_fp8_e4m3*>(ws_kv_bf16_);
            auto* tmp_sc = reinterpret_cast<__half*>(ws_kv_bf16_);
            for (int i = 0; i < num_layers_; ++i) {
                for (int side = 0; side < 2; ++side) {
                    __nv_fp8_e4m3* base = kv_caches_[i] + static_cast<size_t>(side) * capacity_ * INNER_DIM;
                    cudaMemcpyAsync(tmp_kv, base + static_cast<size_t>(first + old) * INNER_DIM, kv_bytes, cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpyAsync(base + static_cast<size_t>(first) * INNER_DIM, tmp_kv, kv_bytes, cudaMemcpyDeviceToDevice, stream);

                    __half* sbase = kv_scales_[i] + static_cast<size_t>(side) * capacity_ * HEADS;
                    cudaMemcpyAsync(tmp_sc, sbase + static_cast<size_t>(first + old) * HEADS, sc_bytes, cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpyAsync(sbase + static_cast<size_t>(first) * HEADS, tmp_sc, sc_bytes, cudaMemcpyDeviceToDevice, stream);
                }
            }
        }
    }
    kv_len_ = prefix_len_;
    for (int sp : spans_) kv_len_ += sp;
}

void JoiH3DiT::prepare_clip(
    wearact::BlasContext& bf16_blas,
    Int8BlasContext& i8_blas,
    const JoiConditioningSample& sample,
    const JoiScheduleConfig& cfg,
    cudaStream_t stream) {
    free_clip();
    cfg_ = cfg;
    video_t_ = sample.video_t;
    latent_h_ = sample.latent_h;
    latent_w_ = sample.latent_w;
    noise_counter_ = 0;

    if (cfg_.reuse_count > 0) {
        for (int s : cfg_.skip_s0) skip_first_.insert(s);
    }

    // 1. Build ar_chunks(video_t, audio_t, chunk_size=5) matching model.py
    constexpr int chunk_size = 5;
    constexpr int lookahead_chunks = 2;
    const int frame_pat[5] = {1, 4, 4, 4, 4};
    int a_start = 0;
    struct SlicePair { int vs, ve, as, ae; };
    std::vector<SlicePair> spairs;
    for (int vs = 0; vs < sample.video_t; vs += chunk_size) {
        int ve = std::min(vs + chunk_size, sample.video_t);
        int ae = sample.audio_t;
        if (ve < sample.video_t) {
            int groups = ve / 5, tail = ve % 5;
            int pf = groups * 17;
            for (int t = 0; t < tail; ++t) pf += frame_pat[t];
            ae = std::min((5 * pf + 2) / 3, sample.audio_t);
        }
        spairs.push_back({vs, ve, a_start, ae});
        a_start = ae;
    }
    int n_chunks = static_cast<int>(spairs.size());
    for (int c = 0; c < n_chunks - 1; c += std::max(1, cfg_.clean_interval)) {
        clean_schedule_.insert(c);
    }

    // 2. Build spatial grids & video/audio timestamps
    std::vector<double> ref_hh, ref_ww, ref_w_axis;
    build_frame_grid(sample.ref_latent_h, sample.ref_latent_w, ref_hh, ref_ww, ref_w_axis);
    std::vector<double> tgt_hh, tgt_ww, tgt_w_axis;
    build_frame_grid(latent_h_, latent_w_, tgt_hh, tgt_ww, tgt_w_axis);

    int ref_rows = (sample.ref_latent_h / 2) * (sample.ref_latent_w / 2);
    int frame_rows = (latent_h_ / 2) * (latent_w_ / 2);
    prefix_len_ = sample.text_len + ref_rows;
    double time_cursor = static_cast<double>(sample.text_len) + 1.0;

    std::vector<double> v_times(sample.video_t, time_cursor);
    for (int t = 1; t < sample.video_t; ++t) {
        v_times[t] = v_times[t - 1] + (5.0 / 3.0) * static_cast<double>(frame_pat[(t - 1) % 5]);
    }

    // Determine max rows & capacity across all chunks
    int max_commit = 0;
    max_rows_ = prefix_len_;
    int max_vid = ref_rows;
    for (int j = 0; j < n_chunks; ++j) {
        int nv = (spairs[j].ve - spairs[j].vs) * frame_rows;
        int na = 2 * (spairs[j].ae - spairs[j].as);
        int la_end = spairs[std::min(n_chunks - 1, j + lookahead_chunks)].ae;
        int n_la = 2 * (la_end - spairs[j].ae);
        int commit = na + nv;
        int total = commit + n_la;
        max_commit = std::max(max_commit, commit);
        max_rows_ = std::max(max_rows_, total);
        max_vid = std::max(max_vid, nv);
    }
    capacity_ = prefix_len_ + cfg_.history * max_commit + max_rows_;

    // 3. Allocate FP8 KV caches (44 layers) + prefix backup + reusable scratch
    int max_rows_pad = align16(max_rows_);
    kv_caches_.resize(num_layers_);
    kv_scales_.resize(num_layers_);
    prefix_kv_.resize(num_layers_);
    prefix_scales_.resize(num_layers_);
    for (int i = 0; i < num_layers_; ++i) {
        kv_caches_[i] = alloc_dev<__nv_fp8_e4m3>(static_cast<size_t>(2) * capacity_ * INNER_DIM, owned_clip_);
        kv_scales_[i] = alloc_dev<__half>(static_cast<size_t>(2) * capacity_ * HEADS, owned_clip_);
        prefix_kv_[i] = alloc_dev<__nv_fp8_e4m3>(static_cast<size_t>(2) * prefix_len_ * INNER_DIM, owned_clip_);
        prefix_scales_[i] = alloc_dev<__half>(static_cast<size_t>(2) * prefix_len_ * HEADS, owned_clip_);
    }

    ws_w_i8_ = alloc_dev<int8_t>(static_cast<size_t>(2 * FFN_DIM) * HIDDEN, owned_clip_);
    ws_x_i8_ = alloc_dev<int8_t>(static_cast<size_t>(max_rows_pad) * FFN_DIM, owned_clip_);
    ws_x_scale_ = alloc_dev<float>(max_rows_pad, owned_clip_);
    ws_y_i32_ = alloc_dev<int32_t>(static_cast<size_t>(max_rows_pad) * (2 * FFN_DIM), owned_clip_);
    ws_hidden_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_rows_) * HIDDEN, owned_clip_);
    ws_before_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_rows_) * HIDDEN, owned_clip_);
    ws_q_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_rows_) * INNER_DIM, owned_clip_);
    ws_k_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_rows_) * INNER_DIM, owned_clip_);
    ws_v_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_rows_) * INNER_DIM, owned_clip_);
    ws_attn_out_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_rows_) * INNER_DIM, owned_clip_);
    ws_kv_bf16_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(2) * capacity_ * INNER_DIM, owned_clip_);
    ws_lse_ = alloc_dev<float>(static_cast<size_t>(HEADS) * ((max_rows_ + 127) / 128 * 128), owned_clip_);
    ws_patches_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_vid) * 96, owned_clip_);
    ws_vid_emb_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_vid) * HIDDEN, owned_clip_);
    ws_norm_out_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_vid) * HIDDEN, owned_clip_);
    ws_pred_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_vid) * 96, owned_clip_);
    ws_video_f32_ = alloc_dev<float>(static_cast<size_t>(24) * chunk_size * latent_h_ * latent_w_, owned_clip_);

    // 4. Prefill Prefix (text + visual_anchor_aug) into FP8 KV cache + snapshot into prefix_kv_
    {
        std::vector<double> pt(prefix_len_), py(prefix_len_, 0.0), px(prefix_len_, 0.0);
        std::vector<int32_t> ptags(prefix_len_, 0);
        for (int i = 0; i < sample.text_len; ++i) {
            pt[i] = static_cast<double>(i);
            ptags[i] = sample.text_tags[i];
        }
        for (int k = 0; k < ref_rows; ++k) {
            pt[sample.text_len + k] = static_cast<double>(sample.text_len);
            py[sample.text_len + k] = ref_hh[k];
            px[sample.text_len + k] = ref_ww[k];
            ptags[sample.text_len + k] = 0;
        }
        std::vector<float> pcos, psin;
        build_h3_rope_tables(pt, py, px, pcos, psin);
        float* d_pcos = alloc_dev<float>(pcos.size(), owned_clip_);
        float* d_psin = alloc_dev<float>(psin.size(), owned_clip_);
        int32_t* d_ptags = alloc_dev<int32_t>(ptags.size(), owned_clip_);
        ck_cuda(cudaMemcpyAsync(d_pcos, pcos.data(), pcos.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "pcos");
        ck_cuda(cudaMemcpyAsync(d_psin, psin.data(), psin.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "psin");
        ck_cuda(cudaMemcpyAsync(d_ptags, ptags.data(), ptags.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "ptags");

        // Context embedder + 2-layer INT8 TokenRefiner -> ws_hidden_[0 .. text_len)
        __nv_bfloat16* d_prompt_in = alloc_dev<__nv_bfloat16>(sample.prompt_embeds_bf16.size(), owned_clip_);
        ck_cuda(cudaMemcpyAsync(d_prompt_in, sample.prompt_embeds_bf16.data(),
                                sample.prompt_embeds_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "prompt");
        bf16_blas.bf16_gemm(d_prompt_in, context_embedder_.weight, context_embedder_.bias,
                            ws_hidden_, sample.text_len, HIDDEN, 5120, stream);
        run_token_refiner(bf16_blas, i8_blas, ws_hidden_, sample.text_len, stream);

        // Visual anchor proj_in -> ws_hidden_[text_len .. prefix_len)
        std::vector<uint16_t> h_vanch_bf16(sample.visual_anchor_aug.size());
        for (size_t k = 0; k < sample.visual_anchor_aug.size(); ++k) {
            __nv_bfloat16 b = __float2bfloat16(sample.visual_anchor_aug[k]);
            std::memcpy(&h_vanch_bf16[k], &b, 2);
        }
        ck_cuda(cudaMemcpyAsync(ws_patches_, h_vanch_bf16.data(), h_vanch_bf16.size() * 2, cudaMemcpyHostToDevice, stream), "vanch");
        bf16_blas.bf16_gemm(ws_patches_, proj_in_.weight, proj_in_.bias,
                            ws_hidden_ + static_cast<size_t>(sample.text_len) * HIDDEN,
                            ref_rows, HIDDEN, 96, stream);

        // Run all 44 layers for prefix prefill -> packs into kv_caches_[i][0..prefix_len)
        run_blocks(i8_blas, ws_hidden_, d_ptags, d_pcos, d_psin, prefix_len_, 3, true, true, false, -1, stream);

        // Snapshot prefix KV so reset_to_prefix() is instant
        size_t pkv_bytes = static_cast<size_t>(prefix_len_) * INNER_DIM * sizeof(__nv_fp8_e4m3);
        size_t psc_bytes = static_cast<size_t>(prefix_len_) * HEADS * sizeof(__half);
        for (int i = 0; i < num_layers_; ++i) {
            for (int side = 0; side < 2; ++side) {
                cudaMemcpyAsync(
                    prefix_kv_[i] + static_cast<size_t>(side) * prefix_len_ * INNER_DIM,
                    kv_caches_[i] + static_cast<size_t>(side) * capacity_ * INNER_DIM,
                    pkv_bytes, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(
                    prefix_scales_[i] + static_cast<size_t>(side) * prefix_len_ * HEADS,
                    kv_scales_[i] + static_cast<size_t>(side) * capacity_ * HEADS,
                    psc_bytes, cudaMemcpyDeviceToDevice, stream);
            }
        }
        kv_len_ = prefix_len_;
        spans_.clear();
    }

    // 5. Precompute per-chunk templates (projected audio + lookahead audio), tags, video_pos, RoPE tables
    // Pack full audio_latents [2, 32, audio_t] -> [2 * audio_t, 32] BF16 on GPU, project ONCE through audio_proj_in!
    std::vector<uint16_t> h_aud_bf16(static_cast<size_t>(2) * sample.audio_t * 32);
    for (int ch = 0; ch < 2; ++ch) {
        for (int s = 0; s < sample.audio_t; ++s) {
            for (int d = 0; d < 32; ++d) {
                float v = sample.audio_latents[(ch * 32 + d) * sample.audio_t + s];
                __nv_bfloat16 b = __float2bfloat16(v);
                std::memcpy(&h_aud_bf16[(ch * sample.audio_t + s) * 32 + d], &b, 2);
            }
        }
    }
    __nv_bfloat16* d_aud_in = alloc_dev<__nv_bfloat16>(h_aud_bf16.size(), owned_clip_);
    __nv_bfloat16* d_aud_emb = alloc_dev<__nv_bfloat16>(static_cast<size_t>(2) * sample.audio_t * HIDDEN, owned_clip_);
    ck_cuda(cudaMemcpyAsync(d_aud_in, h_aud_bf16.data(), h_aud_bf16.size() * 2, cudaMemcpyHostToDevice, stream), "aud_in");
    bf16_blas.bf16_gemm(d_aud_in, audio_proj_in_.weight, audio_proj_in_.bias, d_aud_emb, 2 * sample.audio_t, HIDDEN, 32, stream);

    chunks_.resize(n_chunks);
    for (int j = 0; j < n_chunks; ++j) {
        auto& cp = chunks_[j];
        cp.v_start = spairs[j].vs;
        cp.v_end = spairs[j].ve;
        cp.a_start = spairs[j].as;
        cp.a_end = spairs[j].ae;
        int na_step = cp.a_end - cp.a_start;
        int na_rows = 2 * na_step;
        int nv_rows = (cp.v_end - cp.v_start) * frame_rows;
        int la_end = spairs[std::min(n_chunks - 1, j + lookahead_chunks)].ae;
        int nla_step = la_end - cp.a_end;
        int nla_rows = 2 * nla_step;

        cp.commit_rows = na_rows + nv_rows;
        cp.total_rows = cp.commit_rows + nla_rows;
        cp.n_vid = nv_rows;

        std::vector<double> pt(cp.total_rows), py(cp.total_rows, 0.0), px(cp.total_rows, 0.0);
        std::vector<int32_t> tags(cp.total_rows);
        std::vector<int32_t> vpos(nv_rows);

        // Current audio rows [0 .. na_rows): ch=0 then ch=1
        int cursor = 0;
        for (int ch = 0; ch < 2; ++ch) {
            double wx = (ch == 0) ? tgt_w_axis.front() : tgt_w_axis.back();
            for (int s = cp.a_start; s < cp.a_end; ++s, ++cursor) {
                pt[cursor] = time_cursor + static_cast<double>(s);
                py[cursor] = 0.0;
                px[cursor] = wx;
                tags[cursor] = 2 + 3;  // tag 2 (audio) + ADALN_MODALITIES(3) = 5 (clean modality 2!)
            }
        }
        // Current video rows [na_rows .. na_rows + nv_rows)
        int v_idx = 0;
        for (int vt = cp.v_start; vt < cp.v_end; ++vt) {
            for (int k = 0; k < frame_rows; ++k, ++cursor, ++v_idx) {
                pt[cursor] = v_times[vt];
                py[cursor] = tgt_hh[k];
                px[cursor] = tgt_ww[k];
                tags[cursor] = 0;  // noisy video modality 0
                vpos[v_idx] = cursor;
            }
        }
        // Lookahead audio rows [commit_rows .. total_rows): ch=0 then ch=1
        for (int ch = 0; ch < 2; ++ch) {
            double wx = (ch == 0) ? tgt_w_axis.front() : tgt_w_axis.back();
            for (int s = cp.a_end; s < la_end; ++s, ++cursor) {
                pt[cursor] = time_cursor + static_cast<double>(s);
                py[cursor] = 0.0;
                px[cursor] = wx;
                tags[cursor] = 2 + 3;  // clean audio modality 2
            }
        }

        double mt = pt[0];
        for (double v : pt) mt = std::min(mt, v);
        cp.min_time = static_cast<float>(mt);

        std::vector<float> ccos, csin;
        build_h3_rope_tables(pt, py, px, ccos, csin);
        cp.d_rope_cos = alloc_dev<float>(ccos.size(), owned_clip_);
        cp.d_rope_sin = alloc_dev<float>(csin.size(), owned_clip_);
        cp.d_tags = alloc_dev<int32_t>(tags.size(), owned_clip_);
        cp.d_video_pos = alloc_dev<int32_t>(vpos.size(), owned_clip_);
        cp.d_template = alloc_dev<__nv_bfloat16>(static_cast<size_t>(cp.total_rows) * HIDDEN, owned_clip_);

        ck_cuda(cudaMemcpyAsync(cp.d_rope_cos, ccos.data(), ccos.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "ccos");
        ck_cuda(cudaMemcpyAsync(cp.d_rope_sin, csin.data(), csin.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "csin");
        ck_cuda(cudaMemcpyAsync(cp.d_tags, tags.data(), tags.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "ctags");
        ck_cuda(cudaMemcpyAsync(cp.d_video_pos, vpos.data(), vpos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "vpos");

        // Populate audio embeddings directly into cp.d_template
        size_t row_bytes = static_cast<size_t>(HIDDEN) * sizeof(__nv_bfloat16);
        // Current audio ch=0 and ch=1
        cudaMemcpyAsync(cp.d_template, d_aud_emb + static_cast<size_t>(cp.a_start) * HIDDEN,
                        static_cast<size_t>(na_step) * row_bytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(cp.d_template + static_cast<size_t>(na_step) * HIDDEN,
                        d_aud_emb + static_cast<size_t>(sample.audio_t + cp.a_start) * HIDDEN,
                        static_cast<size_t>(na_step) * row_bytes, cudaMemcpyDeviceToDevice, stream);
        // Lookahead audio ch=0 and ch=1
        if (nla_step > 0) {
            cudaMemcpyAsync(cp.d_template + static_cast<size_t>(cp.commit_rows) * HIDDEN,
                            d_aud_emb + static_cast<size_t>(cp.a_end) * HIDDEN,
                            static_cast<size_t>(nla_step) * row_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(cp.d_template + static_cast<size_t>(cp.commit_rows + nla_step) * HIDDEN,
                            d_aud_emb + static_cast<size_t>(sample.audio_t + cp.a_end) * HIDDEN,
                            static_cast<size_t>(nla_step) * row_bytes, cudaMemcpyDeviceToDevice, stream);
        }
    }

    // 6. Precompute sink rotations for chunk > cfg.history
    if (cfg_.sink > 0) {
        for (int j = cfg_.history + 1; j < n_chunks; ++j) {
            double dt = static_cast<double>(chunks_[j].min_time) - static_cast<double>(chunks_[cfg_.history].min_time);
            std::vector<double> st = {dt}, sy = {0.0}, sx = {0.0};
            std::vector<float> scos, ssin;
            build_h3_rope_tables(st, sy, sx, scos, ssin);
            float* d_sc = alloc_dev<float>(96, owned_clip_);
            float* d_ss = alloc_dev<float>(96, owned_clip_);
            ck_cuda(cudaMemcpyAsync(d_sc, scos.data(), 96 * sizeof(float), cudaMemcpyHostToDevice, stream), "sink_cos");
            ck_cuda(cudaMemcpyAsync(d_ss, ssin.data(), 96 * sizeof(float), cudaMemcpyHostToDevice, stream), "sink_sin");
            sink_rotations_[j] = {d_sc, d_ss};
        }
    }

    // 7. Calibrate step-1 reuse on chunk 0 (if cfg.reuse_count > 0)
    if (cfg_.reuse_count > 0) {
        const auto& c0 = chunks_[0];
        probe_rows_.clear();
        int step_stride = std::max(1, c0.n_vid / 64);
        int na0 = 2 * (c0.a_end - c0.a_start);
        for (int k = 0; k < c0.n_vid && static_cast<int>(probe_rows_.size()) < 64; k += step_stride) {
            probe_rows_.push_back(na0 + k);
        }
        probe_diffs_[0].clear();
        probe_diffs_[1].clear();

        int T_c = c0.v_end - c0.v_start;
        int64_t lat_elems = static_cast<int64_t>(24) * T_c * latent_h_ * latent_w_;
        launch_fill_normal_f32_bf16(ws_video_f32_, ws_patches_, lat_elems, cfg_.seed, 0, stream);
        for (int s = 0; s < 3; ++s) {
            cudaMemcpyAsync(ws_hidden_, c0.d_template, static_cast<size_t>(c0.total_rows) * HIDDEN * sizeof(__nv_bfloat16),
                            cudaMemcpyDeviceToDevice, stream);
            launch_h3_patchify_video_f32_to_bf16(ws_video_f32_, ws_patches_, T_c, latent_h_, latent_w_, stream);
            bf16_blas.bf16_gemm(ws_patches_, proj_in_.weight, proj_in_.bias, ws_vid_emb_, c0.n_vid, HIDDEN, 96, stream);
            launch_h3_scatter_rows_bf16(ws_vid_emb_, c0.d_video_pos, ws_hidden_, c0.n_vid, HIDDEN, stream);

            run_blocks(i8_blas, ws_hidden_, c0.d_tags, c0.d_rope_cos, c0.d_rope_sin,
                       c0.total_rows, s, false, false, (s < 2), s, stream);

            int kidx = step_key_idx_[s];
            launch_h3_gather_final_norm_bf16(
                ws_hidden_, c0.d_video_pos, norm_out_w_,
                norm_out_scale_ + static_cast<size_t>(kidx) * HIDDEN,
                norm_out_shift_ + static_cast<size_t>(kidx) * HIDDEN,
                ws_norm_out_, c0.n_vid, HIDDEN, NORM_EPS, stream);
            bf16_blas.bf16_gemm(ws_norm_out_, proj_out_.weight, proj_out_.bias, ws_pred_, c0.n_vid, 96, HIDDEN, stream);
            launch_h3_unpatchify_euler_step(ws_pred_, ws_video_f32_, T_c, latent_h_, latent_w_, deltas_[s], stream);
        }

        // Rank eligible layers [3 .. num_layers - 4] not in skip_first_
        std::vector<std::pair<double, int>> ranked;
        for (int i = 3; i < num_layers_ - 3; ++i) {
            if (skip_first_.count(i)) continue;
            const auto& d0 = probe_diffs_[0][i];
            const auto& d1 = probe_diffs_[1][i];
            double sq = 0.0;
            for (size_t k = 0; k < d0.size(); ++k) {
                double e = static_cast<double>(d1[k]) - static_cast<double>(d0[k]);
                sq += e * e;
            }
            ranked.push_back({std::sqrt(sq / static_cast<double>(d0.size())), i});
        }
        std::sort(ranked.begin(), ranked.end());
        int take = std::min(cfg_.reuse_count, static_cast<int>(ranked.size()));
        std::vector<int> chosen;
        for (int k = 0; k < take; ++k) chosen.push_back(ranked[k].second);
        std::sort(chosen.begin(), chosen.end());
        for (int id : chosen) skip_second_.insert(id);

        std::vector<std::pair<int, int>> r_spans;
        for (int id : chosen) {
            if (!r_spans.empty() && r_spans.back().second + 1 == id) r_spans.back().second = id;
            else r_spans.push_back({id, id});
        }
        for (auto [first, last] : r_spans) {
            reuse_ends_[last] = first;
            step_res_[first] = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_rows_) * HIDDEN, owned_clip_);
        }
        probe_diffs_[0].clear();
        probe_diffs_[1].clear();
        std::printf("[joi_h3_dit] Calibrated step-1 reuse: %d layers in %zu contiguous spans (skip_s0=%zu)\n",
                    take, r_spans.size(), skip_first_.size());
    }

    reset_to_prefix(stream);
    ck_cuda(cudaStreamSynchronize(stream), "prepare_clip sync");
}

void JoiH3DiT::reset_to_prefix(cudaStream_t stream) {
    size_t pkv_bytes = static_cast<size_t>(prefix_len_) * INNER_DIM * sizeof(__nv_fp8_e4m3);
    size_t psc_bytes = static_cast<size_t>(prefix_len_) * HEADS * sizeof(__half);
    for (int i = 0; i < num_layers_; ++i) {
        for (int side = 0; side < 2; ++side) {
            cudaMemcpyAsync(
                kv_caches_[i] + static_cast<size_t>(side) * capacity_ * INNER_DIM,
                prefix_kv_[i] + static_cast<size_t>(side) * prefix_len_ * INNER_DIM,
                pkv_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(
                kv_scales_[i] + static_cast<size_t>(side) * capacity_ * HEADS,
                prefix_scales_[i] + static_cast<size_t>(side) * prefix_len_ * HEADS,
                psc_bytes, cudaMemcpyDeviceToDevice, stream);
        }
    }
    kv_len_ = prefix_len_;
    spans_.clear();
    sink_start_ = 0;
    sink_end_ = 0;
    active_sink_cos_ = nullptr;
    active_sink_sin_ = nullptr;
    noise_counter_ = 0;
}

int JoiH3DiT::run_chunk(
    wearact::BlasContext& bf16_blas,
    Int8BlasContext& i8_blas,
    int chunk_idx,
    float* out_latent_f32,
    cudaStream_t stream) {
    const auto& cp = chunks_[chunk_idx];
    int T_c = cp.v_end - cp.v_start;
    bool do_clean = (clean_schedule_.count(chunk_idx) > 0);
    bool reuse_denoise_kv = (static_cast<int>(clean_schedule_.size()) < static_cast<int>(chunks_.size()) - 1);

    // Update sink rotation metadata if chunk > history
    auto sit = sink_rotations_.find(chunk_idx);
    if (sit != sink_rotations_.end() && cfg_.sink > 0 && static_cast<int>(spans_.size()) >= cfg_.sink) {
        sink_start_ = prefix_len_;
        sink_end_ = prefix_len_;
        for (int s = 0; s < cfg_.sink; ++s) sink_end_ += spans_[s];
        active_sink_cos_ = sit->second.first;
        active_sink_sin_ = sit->second.second;
    } else {
        sink_start_ = 0;
        sink_end_ = 0;
        active_sink_cos_ = nullptr;
        active_sink_sin_ = nullptr;
    }

    // 1. Initial Gaussian noise [24, T_c, H_lat, W_lat]
    int64_t lat_elems = static_cast<int64_t>(24) * T_c * latent_h_ * latent_w_;
    launch_fill_normal_f32_bf16(out_latent_f32, ws_patches_, lat_elems, cfg_.seed, noise_counter_, stream);
    noise_counter_ += static_cast<uint64_t>(lat_elems);

    // 2. 3-step FlowMatch denoising
    size_t tmpl_bytes = static_cast<size_t>(cp.total_rows) * HIDDEN * sizeof(__nv_bfloat16);
    for (int s = 0; s < 3; ++s) {
        cudaMemcpyAsync(ws_hidden_, cp.d_template, tmpl_bytes, cudaMemcpyDeviceToDevice, stream);
        launch_h3_patchify_video_f32_to_bf16(out_latent_f32, ws_patches_, T_c, latent_h_, latent_w_, stream);
        bf16_blas.bf16_gemm(ws_patches_, proj_in_.weight, proj_in_.bias, ws_vid_emb_, cp.n_vid, HIDDEN, 96, stream);
        launch_h3_scatter_rows_bf16(ws_vid_emb_, cp.d_video_pos, ws_hidden_, cp.n_vid, HIDDEN, stream);

        bool write_kv = (!do_clean && reuse_denoise_kv && s == 2);
        run_blocks(i8_blas, ws_hidden_, cp.d_tags, cp.d_rope_cos, cp.d_rope_sin,
                   cp.total_rows, s, write_kv, false, false, -1, stream);

        int kidx = step_key_idx_[s];
        launch_h3_gather_final_norm_bf16(
            ws_hidden_, cp.d_video_pos, norm_out_w_,
            norm_out_scale_ + static_cast<size_t>(kidx) * HIDDEN,
            norm_out_shift_ + static_cast<size_t>(kidx) * HIDDEN,
            ws_norm_out_, cp.n_vid, HIDDEN, NORM_EPS, stream);
        bf16_blas.bf16_gemm(ws_norm_out_, proj_out_.weight, proj_out_.bias, ws_pred_, cp.n_vid, 96, HIDDEN, stream);
        launch_h3_unpatchify_euler_step(ws_pred_, out_latent_f32, T_c, latent_h_, latent_w_, deltas_[s], stream);
    }

    // 3. Optional clean KV pass (clean_interval)
    if (do_clean) {
        cudaMemcpyAsync(ws_hidden_, cp.d_template, tmpl_bytes, cudaMemcpyDeviceToDevice, stream);
        launch_h3_patchify_video_f32_to_bf16(out_latent_f32, ws_patches_, T_c, latent_h_, latent_w_, stream);
        bf16_blas.bf16_gemm(ws_patches_, proj_in_.weight, proj_in_.bias, ws_vid_emb_, cp.n_vid, HIDDEN, 96, stream);
        launch_h3_scatter_rows_bf16(ws_vid_emb_, cp.d_video_pos, ws_hidden_, cp.n_vid, HIDDEN, stream);
        run_blocks(i8_blas, ws_hidden_, cp.d_tags, cp.d_rope_cos, cp.d_rope_sin,
                   cp.total_rows, 3, true, false, false, -1, stream);
    }

    // 4. Commit non-lookahead tokens (`commit_rows`) to rolling FP8 KV cache
    if (chunk_idx + 1 < static_cast<int>(chunks_.size())) {
        commit_kv(cp.commit_rows, stream);
    }
    return T_c;
}

}  // namespace joi
