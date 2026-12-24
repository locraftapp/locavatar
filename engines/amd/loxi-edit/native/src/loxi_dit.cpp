#include "loxi_dit.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace loxi {

namespace {

template <typename T>
T* alloc_dev(size_t count, std::vector<void*>& tracker) {
    T* p = nullptr;
    hip_check(hipMalloc(&p, count * sizeof(T)), "hipMalloc");
    hip_check(hipMemset(p, 0, count * sizeof(T)), "hipMemset");
    tracker.push_back(p);
    return p;
}

void build_sinusoidal(float t, int freq_dim, std::vector<uint16_t>& out_bf16) {
    const int half = freq_dim / 2;
    out_bf16.resize(freq_dim);
    for (int i = 0; i < half; ++i) {
        const double inv = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half));
        const double ang = static_cast<double>(t) * inv;
        out_bf16[i] = f32_to_bf16(static_cast<float>(std::cos(ang)));
        out_bf16[half + i] = f32_to_bf16(static_cast<float>(std::sin(ang)));
    }
}

}  // namespace

LoxiDiT::~LoxiDiT() {
    free_workspace();
    for (void* p : owned_weight_ptrs_) (void)hipFree(p);
    owned_weight_ptrs_.clear();
}

void LoxiDiT::free_workspace() {
    for (void* p : owned_ws_ptrs_) (void)hipFree(p);
    owned_ws_ptrs_.clear();
    for (int s = 0; s < 2; ++s) {
        shared_k_[s].clear();
        shared_v_[s].clear();
        sink_even_k_[s].clear();
        sink_even_v_[s].clear();
        sink_odd_v_[s].clear();
    }
    buf_x_ = nullptr;
}

void LoxiDiT::load_stage(const std::string& path, StageModel& st, const float ts[2], hipStream_t stream) {
    SafetensorsFile sf(path);
    auto up_bf16 = [&](const std::string& name) -> bf16_t* {
        auto* p = sf.upload_hip_bf16(name);
        owned_weight_ptrs_.push_back(p);
        return p;
    };
    auto up_fp8 = [&](const std::string& name) -> fp8_e4m3_t* {
        auto* p = sf.upload_hip_fp8(name);
        owned_weight_ptrs_.push_back(p);
        return p;
    };
    auto up_f32 = [&](const std::string& name) -> float* {
        auto* p = sf.upload_hip_f32(name);
        owned_weight_ptrs_.push_back(p);
        return p;
    };
    auto load_fp8_lin = [&](const std::string& prefix) -> Fp8LinearWeights {
        Fp8LinearWeights w;
        w.weight = up_fp8(prefix + ".weight");
        w.scale = up_f32(prefix + ".weight_scale");
        w.bias = up_bf16(prefix + ".bias");
        return w;
    };
    auto load_bf16_lin = [&](const std::string& prefix) -> Bf16LinearWeights {
        Bf16LinearWeights w;
        w.weight = up_bf16(prefix + ".weight");
        w.bias = up_bf16(prefix + ".bias");
        return w;
    };

    st.patch_embed = load_bf16_lin("patch_embedding");
    st.time_emb_0 = load_bf16_lin("time_embedding.0");
    st.time_emb_2 = load_bf16_lin("time_embedding.2");
    st.time_proj = load_bf16_lin("time_projection.1");
    st.head_linear = load_bf16_lin("head.head");
    st.head_mod = up_bf16("head.modulation");

    st.blocks.resize(kNumLayers);
    for (int i = 0; i < kNumLayers; ++i) {
        const std::string p = "blocks." + std::to_string(i) + ".";
        auto& b = st.blocks[i];
        b.sa_qkv = load_fp8_lin(p + "self_attn.qkv");
        b.sa_o = load_fp8_lin(p + "self_attn.o");
        b.sa_norm_q = up_bf16(p + "self_attn.norm_q.weight");
        b.sa_norm_k = up_bf16(p + "self_attn.norm_k.weight");

        b.ca_q = load_fp8_lin(p + "cross_attn.q");
        b.ca_o = load_fp8_lin(p + "cross_attn.o");
        b.ca_norm_q = up_bf16(p + "cross_attn.norm_q.weight");

        {
            const std::string kn = p + "cross_attn.k_cache";
            const std::string vn = p + "cross_attn.v_cache";
            const auto& km = sf.meta(kn);
            const auto& vm = sf.meta(vn);
            if (km.dtype == "BF16" && vm.dtype == "BF16" && km.shape.size() == 2 &&
                km.shape[0] == kTextLen && km.shape[1] == kDim) {
                const uint16_t* kh = reinterpret_cast<const uint16_t*>(sf.raw_ptr(kn));
                const uint16_t* vh = reinterpret_cast<const uint16_t*>(sf.raw_ptr(vn));
                const uint16_t* k_last = kh + static_cast<size_t>(kTextLen - 1) * kDim;
                const uint16_t* v_last = vh + static_cast<size_t>(kTextLen - 1) * kDim;
                int u = kTextLen - 1;
                while (u > 0) {
                    const uint16_t* kp = kh + static_cast<size_t>(u - 1) * kDim;
                    const uint16_t* vp = vh + static_cast<size_t>(u - 1) * kDim;
                    if (std::memcmp(kp, k_last, kDim * sizeof(uint16_t)) == 0 &&
                        std::memcmp(vp, v_last, kDim * sizeof(uint16_t)) == 0) {
                        --u;
                    } else {
                        break;
                    }
                }
                const int n_unique = u + 1;
                if (n_unique <= 64) {
                    b.ca_kv_len = n_unique;
                    b.ca_pad_logw = std::log(static_cast<float>(kTextLen - u));
                    std::vector<uint16_t> khnd(static_cast<size_t>(kNumHeads) * n_unique * 128);
                    std::vector<uint16_t> vhnd(static_cast<size_t>(kNumHeads) * n_unique * 128);
                    for (int h = 0; h < kNumHeads; ++h) {
                        for (int j = 0; j < n_unique; ++j) {
                            const size_t src_off = static_cast<size_t>(j) * kDim + static_cast<size_t>(h) * 128;
                            const size_t dst_off = (static_cast<size_t>(h) * n_unique + j) * 128;
                            std::memcpy(khnd.data() + dst_off, kh + src_off, 128 * sizeof(uint16_t));
                            std::memcpy(vhnd.data() + dst_off, vh + src_off, 128 * sizeof(uint16_t));
                        }
                    }
                    b.ca_k_compact = alloc_dev<bf16_t>(khnd.size(), owned_weight_ptrs_);
                    b.ca_v_compact = alloc_dev<bf16_t>(vhnd.size(), owned_weight_ptrs_);
                    hip_check(hipMemcpy(b.ca_k_compact, khnd.data(), khnd.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "H2D ca_k_compact");
                    hip_check(hipMemcpy(b.ca_v_compact, vhnd.data(), vhnd.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "H2D ca_v_compact");
                }
            }
            if (b.ca_kv_len == 0) {
                b.ca_k_cache = up_bf16(kn);
                b.ca_v_cache = up_bf16(vn);
            }
        }

        b.norm3_w = up_bf16(p + "norm3.weight");
        b.norm3_b = up_bf16(p + "norm3.bias");
        b.ffn_0 = load_fp8_lin(p + "ffn.0");
        b.ffn_2 = load_fp8_lin(p + "ffn.2");
        b.modulation = up_bf16(p + "modulation");
    }

    bf16_t *d_sin = nullptr, *d_h1 = nullptr, *d_emb = nullptr, *d_silu = nullptr, *d_proj = nullptr;
    hip_check(hipMalloc(&d_sin, 2 * kFreqDim * sizeof(bf16_t)), "d_sin");
    hip_check(hipMalloc(&d_h1, 2 * kDim * sizeof(bf16_t)), "d_h1");
    hip_check(hipMalloc(&d_emb, 2 * kDim * sizeof(bf16_t)), "d_emb");
    hip_check(hipMalloc(&d_silu, 2 * kDim * sizeof(bf16_t)), "d_silu");
    hip_check(hipMalloc(&d_proj, 2 * 6 * kDim * sizeof(bf16_t)), "d_proj");

    std::vector<uint16_t> h_sin(2 * kFreqDim);
    for (int ti = 0; ti < 2; ++ti) {
        std::vector<uint16_t> one;
        build_sinusoidal(ts[ti], kFreqDim, one);
        std::memcpy(h_sin.data() + ti * kFreqDim, one.data(), kFreqDim * sizeof(uint16_t));
    }
    hip_check(hipMemcpyAsync(d_sin, h_sin.data(), 2 * kFreqDim * sizeof(bf16_t), hipMemcpyHostToDevice, stream), "H2D sin");
    blas_.bf16_gemm(d_sin, st.time_emb_0.weight, st.time_emb_0.bias, d_h1, 2, kDim, kFreqDim, stream);
    launch_silu_inplace_bf16(d_h1, 2 * kDim, stream);
    blas_.bf16_gemm(d_h1, st.time_emb_2.weight, st.time_emb_2.bias, d_emb, 2, kDim, kDim, stream);
    hip_check(hipMemcpyAsync(d_silu, d_emb, 2 * kDim * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream), "cp emb");
    launch_silu_inplace_bf16(d_silu, 2 * kDim, stream);
    blas_.bf16_gemm(d_silu, st.time_proj.weight, st.time_proj.bias, d_proj, 2, 6 * kDim, kDim, stream);

    for (int ti = 0; ti < 2; ++ti) {
        st.e_head[ti] = alloc_dev<bf16_t>(kDim, owned_weight_ptrs_);
        st.e_proj[ti] = alloc_dev<bf16_t>(6 * kDim, owned_weight_ptrs_);
    }
    hip_check(hipDeviceSynchronize(), "sync after load_stage allocs");
    for (int ti = 0; ti < 2; ++ti) {
        hip_check(hipMemcpyAsync(st.e_head[ti], d_emb + ti * kDim, kDim * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream), "e_head");
        hip_check(hipMemcpyAsync(st.e_proj[ti], d_proj + ti * 6 * kDim, 6 * kDim * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream), "e_proj");
    }
    hip_check(hipStreamSynchronize(stream), "sync load_stage");
    (void)hipFree(d_sin);
    (void)hipFree(d_h1);
    (void)hipFree(d_emb);
    (void)hipFree(d_silu);
    (void)hipFree(d_proj);
}

void LoxiDiT::load(const std::string& high_fp8_path, const std::string& low_fp8_path, hipStream_t stream) {
    const float ts_high[2] = {kTimesteps[0], kTimesteps[1]};
    const float ts_low[2] = {kTimesteps[2], kTimesteps[3]};
    load_stage(high_fp8_path, high_, ts_high, stream);
    load_stage(low_fp8_path, low_, ts_low, stream);
}

void LoxiDiT::build_rope_tables() {
    constexpr int c_t = 22, c_h = 21, c_w = 21, c_tot = 64;
    constexpr int d_t = 44, d_h = 42, d_w = 42, d_full = 128;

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
    const auto fid = inv_freqs(d_full, c_tot);

    auto fill_frame = [&](int t_idx, int vid_id, std::vector<float>& cos_out, std::vector<float>& sin_out, size_t dst_frame_off) {
        for (int y = 0; y < h_p_; ++y) {
            for (int x = 0; x < w_p_; ++x) {
                const size_t base = (dst_frame_off + static_cast<size_t>(y) * w_p_ + x) * c_tot;
                for (int i = 0; i < c_t; ++i) {
                    const double ang = static_cast<double>(t_idx) * ft[i] + static_cast<double>(vid_id) * fid[i];
                    cos_out[base + i] = static_cast<float>(std::cos(ang));
                    sin_out[base + i] = static_cast<float>(std::sin(ang));
                }
                for (int i = 0; i < c_h; ++i) {
                    const double ang = static_cast<double>(y) * fh[i] + static_cast<double>(vid_id) * fid[c_t + i];
                    cos_out[base + c_t + i] = static_cast<float>(std::cos(ang));
                    sin_out[base + c_t + i] = static_cast<float>(std::sin(ang));
                }
                for (int i = 0; i < c_w; ++i) {
                    const double ang = static_cast<double>(x) * fw[i] + static_cast<double>(vid_id) * fid[c_t + c_h + i];
                    cos_out[base + c_t + c_h + i] = static_cast<float>(std::cos(ang));
                    sin_out[base + c_t + c_h + i] = static_cast<float>(std::sin(ang));
                }
            }
        }
    };

    auto upload_vec = [&](const std::vector<float>& v) -> float* {
        float* d = alloc_dev<float>(v.size(), owned_ws_ptrs_);
        hip_check(hipMemcpy(d, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice), "H2D rope");
        return d;
    };

    {
        const size_t ntok = 5 * frame_len_;
        std::vector<float> hc(ntok * c_tot), hs(ntok * c_tot);
        fill_frame(0, 2, hc, hs, 0 * frame_len_);
        fill_frame(0, 0, hc, hs, 1 * frame_len_);
        fill_frame(1, 0, hc, hs, 2 * frame_len_);
        fill_frame(0, 1, hc, hs, 3 * frame_len_);
        fill_frame(1, 1, hc, hs, 4 * frame_len_);
        rope_tbl_[0].cos_q = rope_tbl_[0].cos_k = upload_vec(hc);
        rope_tbl_[0].sin_q = rope_tbl_[0].sin_k = upload_vec(hs);
    }

    for (int ri = 1; ri <= 5; ++ri) {
        std::vector<float> hcq(2 * frame_len_ * c_tot), hsq(2 * frame_len_ * c_tot);
        fill_frame(ri, 0, hcq, hsq, 0 * frame_len_);
        fill_frame(ri, 1, hcq, hsq, 1 * frame_len_);
        rope_tbl_[ri].cos_q = upload_vec(hcq);
        rope_tbl_[ri].sin_q = upload_vec(hsq);

        const int kf = 3 + ri;
        std::vector<float> hck(kf * frame_len_ * c_tot), hsk(kf * frame_len_ * c_tot);
        fill_frame(0, 2, hck, hsk, 0 * frame_len_);
        for (int t = 0; t <= ri; ++t) {
            fill_frame(t, 0, hck, hsk, static_cast<size_t>(1 + t) * frame_len_);
        }
        fill_frame(ri, 1, hck, hsk, static_cast<size_t>(2 + ri) * frame_len_);
        rope_tbl_[ri].cos_k = upload_vec(hck);
        rope_tbl_[ri].sin_k = upload_vec(hsk);
    }
    rope_tbl_[6] = rope_tbl_[5];
}

void LoxiDiT::prepare(int lat_h, int lat_w, hipStream_t stream) {
    if (lat_h_ == lat_h && lat_w_ == lat_w && buf_x_ != nullptr) {
        reset_kv_cache(stream);
        return;
    }
    free_workspace();
    lat_h_ = lat_h;
    lat_w_ = lat_w;
    h_p_ = lat_h / 2;
    w_p_ = lat_w / 2;
    frame_len_ = h_p_ * w_p_;

    build_rope_tables();

    const int max_kv_tok = 8 * frame_len_;
    const int max_q_tok = 5 * frame_len_;
    const int max_q_pad = align16(max_q_tok);

    for (int s = 0; s < 2; ++s) {
        shared_k_[s].resize(kNumLayers);
        shared_v_[s].resize(kNumLayers);
        sink_even_k_[s].resize(kNumLayers);
        sink_even_v_[s].resize(kNumLayers);
        sink_odd_v_[s].resize(kNumLayers);
        for (int li = 0; li < kNumLayers; ++li) {
            shared_k_[s][li] = alloc_dev<bf16_t>(static_cast<size_t>(max_kv_tok) * kDim, owned_ws_ptrs_);
            shared_v_[s][li] = alloc_dev<bf16_t>(static_cast<size_t>(max_kv_tok) * kDim, owned_ws_ptrs_);
            sink_even_k_[s][li] = alloc_dev<bf16_t>(static_cast<size_t>(2 * frame_len_) * kDim, owned_ws_ptrs_);
            sink_even_v_[s][li] = alloc_dev<bf16_t>(static_cast<size_t>(2 * frame_len_) * kDim, owned_ws_ptrs_);
            sink_odd_v_[s][li] = alloc_dev<bf16_t>(static_cast<size_t>(2 * frame_len_) * kDim, owned_ws_ptrs_);
        }
    }

    const size_t one_lat_elems = static_cast<size_t>(kInDim) * lat_h_ * lat_w_;
    buf_inp_cfhw_ = alloc_dev<bf16_t>(5 * one_lat_elems, owned_ws_ptrs_);
    buf_npred_cfhw_ = alloc_dev<bf16_t>(5 * one_lat_elems, owned_ws_ptrs_);
    buf_lat_cur_ = alloc_dev<bf16_t>(2 * one_lat_elems, owned_ws_ptrs_);

    buf_patches_ = alloc_dev<bf16_t>(static_cast<size_t>(max_q_tok) * (kInDim * 4), owned_ws_ptrs_);
    buf_x_ = alloc_dev<bf16_t>(static_cast<size_t>(max_q_tok) * kDim, owned_ws_ptrs_);
    buf_tmp_ = alloc_dev<bf16_t>(static_cast<size_t>(max_q_pad) * kDim, owned_ws_ptrs_);
    buf_qkv_ = alloc_dev<bf16_t>(static_cast<size_t>(max_q_pad) * (3 * kDim), owned_ws_ptrs_);
    buf_q_ = alloc_dev<bf16_t>(static_cast<size_t>(max_q_tok) * kDim, owned_ws_ptrs_);
    buf_k_raw_ = alloc_dev<bf16_t>(static_cast<size_t>(max_q_tok) * kDim, owned_ws_ptrs_);
    buf_v_raw_ = alloc_dev<bf16_t>(static_cast<size_t>(max_q_tok) * kDim, owned_ws_ptrs_);
    buf_k_roped_ = alloc_dev<bf16_t>(static_cast<size_t>(max_kv_tok) * kDim, owned_ws_ptrs_);
    buf_attn_out_ = alloc_dev<bf16_t>(static_cast<size_t>(max_q_tok) * kDim, owned_ws_ptrs_);
    buf_proj_out_ = alloc_dev<bf16_t>(static_cast<size_t>(max_q_pad) * kDim, owned_ws_ptrs_);
    buf_ffn_ = alloc_dev<bf16_t>(static_cast<size_t>(max_q_pad) * kFfnDim, owned_ws_ptrs_);
    buf_head_out_ = alloc_dev<bf16_t>(static_cast<size_t>(max_q_tok) * (kOutDim * 4), owned_ws_ptrs_);
    buf_fp8_ = alloc_dev<fp8_e4m3_t>(static_cast<size_t>(max_q_pad) * kFfnDim, owned_ws_ptrs_);
    buf_amax_ = alloc_dev<uint32_t>(1, owned_ws_ptrs_);
    buf_scale_ = alloc_dev<float>(1, owned_ws_ptrs_);

    hip_check(hipDeviceSynchronize(), "sync after prepare allocs");
    reset_kv_cache(stream);
}

void LoxiDiT::reset_kv_cache(hipStream_t stream) {
    const size_t full_bytes = static_cast<size_t>(8 * frame_len_) * kDim * sizeof(bf16_t);
    const size_t sink_bytes = static_cast<size_t>(2 * frame_len_) * kDim * sizeof(bf16_t);
    for (int s = 0; s < 2; ++s) {
        for (int li = 0; li < kNumLayers; ++li) {
            (void)hipMemsetAsync(shared_k_[s][li], 0, full_bytes, stream);
            (void)hipMemsetAsync(shared_v_[s][li], 0, full_bytes, stream);
            (void)hipMemsetAsync(sink_even_k_[s][li], 0, sink_bytes, stream);
            (void)hipMemsetAsync(sink_even_v_[s][li], 0, sink_bytes, stream);
            (void)hipMemsetAsync(sink_odd_v_[s][li], 0, sink_bytes, stream);
        }
    }
}

void LoxiDiT::forward_step(
    int step_idx,
    int start_idx,
    int f_total,
    const bf16_t* input_cfhw,
    bf16_t* npred_cfhw,
    hipStream_t stream) {
    const StageModel& mdl = (step_idx < 2) ? high_ : low_;
    const int sub_ti = step_idx & 1;
    const bf16_t* e_head = mdl.e_head[sub_ti];
    const bf16_t* e6 = mdl.e_proj[sub_ti];

    const int S_q = f_total * frame_len_;
    const int S_pad = align16(S_q);
    const int S_kv = (start_idx == 0) ? (5 * frame_len_) : (std::min(3 + start_idx, 8) * frame_len_);
    const auto& rp = rope_tbl_[std::min(start_idx, 6)];

    launch_patchify_1x2x2_cfhw(input_cfhw, buf_patches_, kInDim, f_total, lat_h_, lat_w_, stream);
    blas_.bf16_gemm(buf_patches_, mdl.patch_embed.weight, mdl.patch_embed.bias, buf_x_, S_q, kDim, kInDim * 4, stream);

    for (int li = 0; li < kNumLayers; ++li) {
        const auto& b = mdl.blocks[li];

        launch_fused_ln_mod_to_fp8(
            buf_x_, e6, b.modulation, buf_tmp_, buf_fp8_, buf_amax_, buf_scale_,
            S_q, S_pad, kDim, 0, 1, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.sa_qkv.weight, b.sa_qkv.scale, b.sa_qkv.bias, buf_qkv_, S_pad, 3 * kDim, kDim, stream);

        launch_fused_split_qkv_rmsnorm_qrope(
            buf_qkv_, b.sa_norm_q, b.sa_norm_k, rp.cos_q, rp.sin_q,
            buf_q_, buf_k_raw_, buf_v_raw_, S_q, kDim, stream);

        const int stage = step_idx >> 1;
        const bool is_even = ((step_idx & 1) == 0);
        bf16_t* sk = shared_k_[stage][li];
        bf16_t* sv = shared_v_[stage][li];
        bf16_t* ek = sink_even_k_[stage][li];
        bf16_t* ev = sink_even_v_[stage][li];
        bf16_t* ov = sink_odd_v_[stage][li];
        const size_t sink_tok = static_cast<size_t>(2 * frame_len_);
        const size_t sink_bytes = sink_tok * kDim * sizeof(bf16_t);
        const bf16_t* v_attn = nullptr;

        if (start_idx == 0) {
            launch_apply_rope_bf16(buf_k_raw_, rp.cos_k, rp.sin_k, buf_k_roped_, S_kv, kNumHeads, stream);
            if (is_even) {
                (void)hipMemcpyAsync(ek, buf_k_roped_, sink_bytes, hipMemcpyDeviceToDevice, stream);
                (void)hipMemcpyAsync(ev, buf_v_raw_, sink_bytes, hipMemcpyDeviceToDevice, stream);
            } else {
                const size_t fl_bytes = static_cast<size_t>(frame_len_) * kDim * sizeof(bf16_t);
                (void)hipMemcpyAsync(sk, buf_k_roped_, sink_bytes, hipMemcpyDeviceToDevice, stream);
                (void)hipMemcpyAsync(sk + sink_tok * kDim, buf_k_raw_ + sink_tok * kDim, fl_bytes, hipMemcpyDeviceToDevice, stream);
                (void)hipMemcpyAsync(ov, buf_v_raw_, sink_bytes, hipMemcpyDeviceToDevice, stream);
                (void)hipMemcpyAsync(sv + sink_tok * kDim, buf_v_raw_ + sink_tok * kDim, fl_bytes, hipMemcpyDeviceToDevice, stream);
            }
            v_attn = buf_v_raw_;
        } else if (start_idx >= 6) {
            launch_fused_kv_update_rope_steady_c1536(
                sk, sv, is_even ? ek : sk, is_even ? ev : ov,
                buf_k_raw_, buf_v_raw_, rp.cos_k, rp.sin_k,
                buf_k_roped_, frame_len_, is_even, stream);
            v_attn = sv;
        } else {
            const size_t new_bytes = static_cast<size_t>(S_q) * kDim * sizeof(bf16_t);
            const size_t off = static_cast<size_t>((1 + start_idx) * frame_len_) * kDim;
            (void)hipMemcpyAsync(sk + off, buf_k_raw_, new_bytes, hipMemcpyDeviceToDevice, stream);
            (void)hipMemcpyAsync(sv + off, buf_v_raw_, new_bytes, hipMemcpyDeviceToDevice, stream);

            (void)hipMemcpyAsync(buf_k_roped_, is_even ? ek : sk, sink_bytes, hipMemcpyDeviceToDevice, stream);
            launch_apply_rope_bf16(sk + sink_tok * kDim, rp.cos_k + sink_tok * 64, rp.sin_k + sink_tok * 64,
                                   buf_k_roped_ + sink_tok * kDim, S_kv - static_cast<int>(sink_tok), kNumHeads, stream);
            (void)hipMemcpyAsync(sv, is_even ? ev : ov, sink_bytes, hipMemcpyDeviceToDevice, stream);
            v_attn = sv;
        }

        launch_flash_attn_bf16_shd(buf_q_, buf_k_roped_, v_attn, buf_attn_out_, nullptr, S_q, S_kv, kNumHeads, stream);

        launch_quant_bf16_to_fp8_pad(buf_attn_out_, buf_fp8_, buf_amax_, buf_scale_, S_q, S_pad, kDim, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.sa_o.weight, b.sa_o.scale, b.sa_o.bias, buf_proj_out_, S_pad, kDim, kDim, stream);

        launch_fused_res_gate_ln3_to_fp8(
            buf_x_, buf_proj_out_, e6, b.modulation, b.norm3_w, b.norm3_b,
            buf_tmp_, buf_fp8_, buf_amax_, buf_scale_, S_q, S_pad, kDim, 2, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ca_q.weight, b.ca_q.scale, b.ca_q.bias, buf_proj_out_, S_pad, kDim, kDim, stream);
        if (b.ca_kv_len > 0) {
            launch_fused_rmsnorm_compact_ca_to_fp8(
                buf_proj_out_, b.ca_norm_q, b.ca_k_compact, b.ca_v_compact,
                buf_attn_out_, buf_fp8_, buf_amax_, buf_scale_,
                S_q, S_pad, b.ca_kv_len, b.ca_pad_logw, stream);
        } else {
            launch_rmsnorm_bf16(buf_proj_out_, b.ca_norm_q, buf_q_, S_q, kDim, stream);
            launch_flash_attn_bf16_shd(buf_q_, b.ca_k_cache, b.ca_v_cache, buf_attn_out_, nullptr, S_q, kTextLen, kNumHeads, stream);
            launch_quant_bf16_to_fp8_pad(buf_attn_out_, buf_fp8_, buf_amax_, buf_scale_, S_q, S_pad, kDim, stream);
        }
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ca_o.weight, b.ca_o.scale, b.ca_o.bias, buf_proj_out_, S_pad, kDim, kDim, stream);

        launch_fused_res_ln_mod_to_fp8(
            buf_x_, buf_proj_out_, e6, b.modulation, buf_tmp_, buf_fp8_, buf_amax_, buf_scale_,
            S_q, S_pad, kDim, 3, 4, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ffn_0.weight, b.ffn_0.scale, b.ffn_0.bias, buf_ffn_, S_pad, kFfnDim, kDim, stream);
        launch_fused_gelu_to_fp8(buf_ffn_, buf_fp8_, buf_amax_, buf_scale_, S_q, S_pad, kFfnDim, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ffn_2.weight, b.ffn_2.scale, b.ffn_2.bias, buf_proj_out_, S_pad, kDim, kFfnDim, stream);
        launch_fused_res_gate_bf16(buf_x_, buf_proj_out_, e6, b.modulation, S_q, kDim, 5, stream);
    }

    launch_head_ln_mod_bf16(buf_x_, e_head, mdl.head_mod, buf_tmp_, S_q, kDim, stream);
    blas_.bf16_gemm(buf_tmp_, mdl.head_linear.weight, mdl.head_linear.bias, buf_head_out_, S_q, kOutDim * 4, kDim, stream);
    launch_unpatchify_1x2x2_cfhw(buf_head_out_, npred_cfhw, kOutDim, f_total, lat_h_, lat_w_, stream);
}

void LoxiDiT::run_chunk(
    int cid,
    const bf16_t* ref_lat,
    const bf16_t* cond_lat,
    const bf16_t* noise0,
    const bf16_t* const eps_steps[4],
    bf16_t* clean_out,
    hipStream_t stream) {
    const int start_idx = (cid == 0) ? 0 : std::min(cid + 1, 6);
    const int f = (cid == 0) ? 2 : 1;
    const int f_total = (cid == 0) ? 5 : 2;
    const size_t hw = static_cast<size_t>(lat_h_) * lat_w_;
    const size_t lat_elems = static_cast<size_t>(kInDim) * f * hw;

    (void)hipMemcpyAsync(buf_lat_cur_, noise0, lat_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);

    auto pack_f_slice = [&](bf16_t* dst_cfhw, int F_dst, int f_off, const bf16_t* src_cfhw, int F_src) {
        const size_t row_bytes = static_cast<size_t>(F_src) * hw * sizeof(bf16_t);
        const size_t dst_pitch = static_cast<size_t>(F_dst) * hw * sizeof(bf16_t);
        (void)hipMemcpy2DAsync(
            dst_cfhw + static_cast<size_t>(f_off) * hw, dst_pitch,
            src_cfhw, row_bytes, row_bytes, kInDim, hipMemcpyDeviceToDevice, stream);
    };
    auto extract_f_slice = [&](const bf16_t* src_cfhw, int F_src, int f_off, bf16_t* dst_cfhw, int F_dst) {
        const size_t row_bytes = static_cast<size_t>(F_dst) * hw * sizeof(bf16_t);
        const size_t src_pitch = static_cast<size_t>(F_src) * hw * sizeof(bf16_t);
        (void)hipMemcpy2DAsync(
            dst_cfhw, row_bytes,
            src_cfhw + static_cast<size_t>(f_off) * hw, src_pitch, row_bytes, kInDim, hipMemcpyDeviceToDevice, stream);
    };

    if (cid == 0) {
        pack_f_slice(buf_inp_cfhw_, 5, 0, ref_lat, 1);
        pack_f_slice(buf_inp_cfhw_, 5, 3, cond_lat, 2);
    } else {
        pack_f_slice(buf_inp_cfhw_, 2, 1, cond_lat, 1);
    }

    const int lat_f_off = (cid == 0) ? 1 : 0;

    for (int i = 0; i < 4; ++i) {
        pack_f_slice(buf_inp_cfhw_, f_total, lat_f_off, buf_lat_cur_, f);
        forward_step(i, start_idx, f_total, buf_inp_cfhw_, buf_npred_cfhw_, stream);

        extract_f_slice(buf_npred_cfhw_, f_total, lat_f_off, buf_tmp_, f);
        bf16_t* dst = (i == 3) ? clean_out : buf_lat_cur_;
        launch_flow_step_bf16(
            buf_lat_cur_, buf_tmp_, eps_steps[i], dst,
            kTimesteps[i] / 1000.0f, kTimesteps[i + 1] / 1000.0f,
            static_cast<int64_t>(lat_elems), stream);
    }
}

}  // namespace loxi
