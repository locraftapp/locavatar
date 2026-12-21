#include "loxi_dit.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace loxi {

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

template <typename T>
T* alloc_dev(size_t count, std::vector<void*>& tracker) {
    T* p = nullptr;
    cuda_check(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc");
    cuda_check(cudaMemset(p, 0, count * sizeof(T)), "cudaMemset");
    tracker.push_back(p);
    return p;
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    uint32_t bias = 0x7fffU + ((u >> 16) & 1U);
    return static_cast<uint16_t>((u + bias) >> 16);
}

void build_sinusoidal(float t, int freq_dim, std::vector<uint16_t>& out_bf16) {
    const int half = freq_dim / 2;
    out_bf16.resize(freq_dim);
    for (int i = 0; i < half; ++i) {
        const double inv = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half));
        const double ang = static_cast<double>(t) * inv;
        out_bf16[i] = f32_to_bf16_bits(static_cast<float>(std::cos(ang)));
        out_bf16[half + i] = f32_to_bf16_bits(static_cast<float>(std::sin(ang)));
    }
}

}  // namespace

LoxiDiT::~LoxiDiT() {
    free_workspace();
    for (void* p : owned_weight_ptrs_) cudaFree(p);
    owned_weight_ptrs_.clear();
}

void LoxiDiT::free_workspace() {
    if (steady_graph_exec_) {
        cudaGraphExecDestroy(steady_graph_exec_);
        steady_graph_exec_ = nullptr;
    }
    for (void* p : owned_ws_ptrs_) cudaFree(p);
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

void LoxiDiT::load_stage(const std::string& path, StageModel& st, const float ts[2], cudaStream_t stream) {
    SafetensorsFile sf(path);
    auto up_bf16 = [&](const std::string& name) -> __nv_bfloat16* {
        auto* p = sf.upload_cuda_bf16(name);
        owned_weight_ptrs_.push_back(p);
        return p;
    };
    auto up_fp8 = [&](const std::string& name) -> __nv_fp8_e4m3* {
        auto* p = sf.upload_cuda_fp8(name);
        owned_weight_ptrs_.push_back(p);
        return p;
    };
    auto up_f32 = [&](const std::string& name) -> float* {
        auto* p = sf.upload_cuda_f32(name);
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

        // Exact lossless compression of identical trailing cross-attn text padding tokens:
        // If rows [u..511] are bit-identical in both K & V, collapse them into 1 token with +ln(512-u) logit bias!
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
                    // Repack [n_unique, 12, 128] -> [12, n_unique, 128] HND for coalesced warp loads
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
                    b.ca_k_compact = alloc_dev<__nv_bfloat16>(khnd.size(), owned_weight_ptrs_);
                    b.ca_v_compact = alloc_dev<__nv_bfloat16>(vhnd.size(), owned_weight_ptrs_);
                    cuda_check(cudaMemcpy(b.ca_k_compact, khnd.data(), khnd.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D ca_k_compact");
                    cuda_check(cudaMemcpy(b.ca_v_compact, vhnd.data(), vhnd.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D ca_v_compact");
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

    // Precompute the 2 timestep embeddings for this stage once!
    __nv_bfloat16 *d_sin = nullptr, *d_h1 = nullptr, *d_emb = nullptr, *d_silu = nullptr, *d_proj = nullptr;
    cuda_check(cudaMalloc(&d_sin, 2 * kFreqDim * sizeof(__nv_bfloat16)), "d_sin");
    cuda_check(cudaMalloc(&d_h1, 2 * kDim * sizeof(__nv_bfloat16)), "d_h1");
    cuda_check(cudaMalloc(&d_emb, 2 * kDim * sizeof(__nv_bfloat16)), "d_emb");
    cuda_check(cudaMalloc(&d_silu, 2 * kDim * sizeof(__nv_bfloat16)), "d_silu");
    cuda_check(cudaMalloc(&d_proj, 2 * 6 * kDim * sizeof(__nv_bfloat16)), "d_proj");

    std::vector<uint16_t> h_sin(2 * kFreqDim);
    for (int ti = 0; ti < 2; ++ti) {
        std::vector<uint16_t> one;
        build_sinusoidal(ts[ti], kFreqDim, one);
        std::memcpy(h_sin.data() + ti * kFreqDim, one.data(), kFreqDim * sizeof(uint16_t));
    }
    cuda_check(cudaMemcpyAsync(d_sin, h_sin.data(), 2 * kFreqDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream), "H2D sin");
    blas_.bf16_gemm(d_sin, st.time_emb_0.weight, st.time_emb_0.bias, d_h1, 2, kDim, kFreqDim, stream);
    launch_silu_inplace_bf16(d_h1, 2 * kDim, stream);
    blas_.bf16_gemm(d_h1, st.time_emb_2.weight, st.time_emb_2.bias, d_emb, 2, kDim, kDim, stream);
    cuda_check(cudaMemcpyAsync(d_silu, d_emb, 2 * kDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "cp emb");
    launch_silu_inplace_bf16(d_silu, 2 * kDim, stream);
    blas_.bf16_gemm(d_silu, st.time_proj.weight, st.time_proj.bias, d_proj, 2, 6 * kDim, kDim, stream);

    for (int ti = 0; ti < 2; ++ti) {
        st.e_head[ti] = alloc_dev<__nv_bfloat16>(kDim, owned_weight_ptrs_);
        st.e_proj[ti] = alloc_dev<__nv_bfloat16>(6 * kDim, owned_weight_ptrs_);
        cuda_check(cudaMemcpyAsync(st.e_head[ti], d_emb + ti * kDim, kDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "e_head");
        cuda_check(cudaMemcpyAsync(st.e_proj[ti], d_proj + ti * 6 * kDim, 6 * kDim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream), "e_proj");
    }
    cuda_check(cudaStreamSynchronize(stream), "sync load_stage");
    cudaFree(d_sin);
    cudaFree(d_h1);
    cudaFree(d_emb);
    cudaFree(d_silu);
    cudaFree(d_proj);
}

void LoxiDiT::load(const std::string& high_fp8_path, const std::string& low_fp8_path, cudaStream_t stream) {
    const float ts_high[2] = {kTimesteps[0], kTimesteps[1]};
    const float ts_low[2] = {kTimesteps[2], kTimesteps[3]};
    load_stage(high_fp8_path, high_, ts_high, stream);
    load_stage(low_fp8_path, low_, ts_low, stream);
}

void LoxiDiT::build_rope_tables() {
    // Matches WanModel: d=128 -> c=64: c_t=22 (d_t=44), c_h=21 (d_h=42), c_w=21 (d_w=42)
    // visual_id_freqs = rope_params(1024, 128) -> angle_id(k)[i] = k / 10000^(2*i / 128)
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

    // Build base angles [6, frame_len_, 64]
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
        cuda_check(cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D rope");
        return d;
    };

    // start_idx == 0: q = k = [freqs_img(t=0,id=2), freqs(t=0,id=0), freqs(t=1,id=0), freqs_ref(t=0,id=1), freqs_ref(t=1,id=1)]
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

    // start_idx in 1..5:
    //   q = [freqs(ri, id=0), freqs_ref(ri, id=1)]  (2 * frame_len)
    //   k = [freqs_img(0, id=2), freqs(0..ri, id=0), freqs_ref(ri, id=1)]  ((3 + ri) * frame_len)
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

void LoxiDiT::prepare(int lat_h, int lat_w, cudaStream_t stream) {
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
    const int max_q_round = ((max_q_tok + 127) / 128) * 128;

    for (int s = 0; s < 2; ++s) {
        shared_k_[s].resize(kNumLayers);
        shared_v_[s].resize(kNumLayers);
        sink_even_k_[s].resize(kNumLayers);
        sink_even_v_[s].resize(kNumLayers);
        sink_odd_v_[s].resize(kNumLayers);
        for (int li = 0; li < kNumLayers; ++li) {
            shared_k_[s][li] = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_kv_tok) * kDim, owned_ws_ptrs_);
            shared_v_[s][li] = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_kv_tok) * kDim, owned_ws_ptrs_);
            sink_even_k_[s][li] = alloc_dev<__nv_bfloat16>(static_cast<size_t>(2 * frame_len_) * kDim, owned_ws_ptrs_);
            sink_even_v_[s][li] = alloc_dev<__nv_bfloat16>(static_cast<size_t>(2 * frame_len_) * kDim, owned_ws_ptrs_);
            sink_odd_v_[s][li] = alloc_dev<__nv_bfloat16>(static_cast<size_t>(2 * frame_len_) * kDim, owned_ws_ptrs_);
        }
    }

    const size_t one_lat_elems = static_cast<size_t>(kInDim) * lat_h_ * lat_w_;
    buf_inp_cfhw_ = alloc_dev<__nv_bfloat16>(5 * one_lat_elems, owned_ws_ptrs_);
    buf_npred_cfhw_ = alloc_dev<__nv_bfloat16>(5 * one_lat_elems, owned_ws_ptrs_);
    buf_lat_cur_ = alloc_dev<__nv_bfloat16>(2 * one_lat_elems, owned_ws_ptrs_);

    buf_patches_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_q_tok) * (kInDim * 4), owned_ws_ptrs_);
    buf_x_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_q_tok) * kDim, owned_ws_ptrs_);
    buf_tmp_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_q_pad) * kDim, owned_ws_ptrs_);
    buf_qkv_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_q_pad) * (3 * kDim), owned_ws_ptrs_);
    buf_q_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_q_tok) * kDim, owned_ws_ptrs_);
    buf_k_raw_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_q_tok) * kDim, owned_ws_ptrs_);
    buf_v_raw_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_q_tok) * kDim, owned_ws_ptrs_);
    buf_k_roped_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_kv_tok) * kDim, owned_ws_ptrs_);
    buf_attn_out_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_q_tok) * kDim, owned_ws_ptrs_);
    buf_proj_out_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_q_pad) * kDim, owned_ws_ptrs_);
    buf_ffn_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_q_pad) * kFfnDim, owned_ws_ptrs_);
    buf_head_out_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_q_tok) * (kOutDim * 4), owned_ws_ptrs_);
    buf_fp8_ = alloc_dev<__nv_fp8_e4m3>(static_cast<size_t>(max_q_pad) * kFfnDim, owned_ws_ptrs_);
    buf_amax_ = alloc_dev<uint32_t>(1, owned_ws_ptrs_);
    buf_scale_ = alloc_dev<float>(1, owned_ws_ptrs_);
    buf_lse_ = alloc_dev<float>(static_cast<size_t>(kNumHeads) * max_q_round, owned_ws_ptrs_);
    sage_ws_.ensure(kNumHeads, max_q_tok, max_kv_tok);

    buf_g_cond_ = alloc_dev<__nv_bfloat16>(one_lat_elems, owned_ws_ptrs_);
    buf_g_noise0_ = alloc_dev<__nv_bfloat16>(one_lat_elems, owned_ws_ptrs_);
    for (int i = 0; i < 4; ++i) buf_g_eps_[i] = alloc_dev<__nv_bfloat16>(one_lat_elems, owned_ws_ptrs_);
    buf_g_clean_ = alloc_dev<__nv_bfloat16>(one_lat_elems, owned_ws_ptrs_);

    reset_kv_cache(stream);
}

void LoxiDiT::reset_kv_cache(cudaStream_t stream) {
    const size_t full_bytes = static_cast<size_t>(8 * frame_len_) * kDim * sizeof(__nv_bfloat16);
    const size_t sink_bytes = static_cast<size_t>(2 * frame_len_) * kDim * sizeof(__nv_bfloat16);
    for (int s = 0; s < 2; ++s) {
        for (int li = 0; li < kNumLayers; ++li) {
            cudaMemsetAsync(shared_k_[s][li], 0, full_bytes, stream);
            cudaMemsetAsync(shared_v_[s][li], 0, full_bytes, stream);
            cudaMemsetAsync(sink_even_k_[s][li], 0, sink_bytes, stream);
            cudaMemsetAsync(sink_even_v_[s][li], 0, sink_bytes, stream);
            cudaMemsetAsync(sink_odd_v_[s][li], 0, sink_bytes, stream);
        }
    }
}

void LoxiDiT::forward_step(
    int step_idx,
    int start_idx,
    int f_total,
    const __nv_bfloat16* input_cfhw,
    __nv_bfloat16* npred_cfhw,
    bool use_sage_attn,
    cudaStream_t stream) {
    const StageModel& mdl = (step_idx < 2) ? high_ : low_;
    const int sub_ti = step_idx & 1;
    const __nv_bfloat16* e_head = mdl.e_head[sub_ti];
    const __nv_bfloat16* e6 = mdl.e_proj[sub_ti];

    const int S_q = f_total * frame_len_;
    const int S_pad = align16(S_q);
    const int S_kv = (start_idx == 0) ? (5 * frame_len_) : (std::min(3 + start_idx, 8) * frame_len_);
    const auto& rp = rope_tbl_[std::min(start_idx, 6)];

    // 1. Patchify [16, f_total, H_lat, W_lat] -> buf_x_[S_q, 1536]
    launch_patchify_1x2x2_cfhw(input_cfhw, buf_patches_, kInDim, f_total, lat_h_, lat_w_, stream);
    blas_.bf16_gemm(buf_patches_, mdl.patch_embed.weight, mdl.patch_embed.bias, buf_x_, S_q, kDim, kInDim * 4, stream);

    const bool do_prof = (std::getenv("LOXI_PROFILE") != nullptr) && (start_idx == 6) && (step_idx == 2 || step_idx == 3);
    cudaEvent_t pe[8]{};
    double acc[7]{};
    if (do_prof) {
        for (int k = 0; k < 8; ++k) cudaEventCreate(&pe[k]);
    }
    auto mark = [&](int idx) { if (do_prof) cudaEventRecord(pe[idx], stream); };

    // 2. 30 Transformer Blocks
    for (int li = 0; li < kNumLayers; ++li) {
        const auto& b = mdl.blocks[li];

        mark(0);
        // 2a. norm1 + mod(e0, e1) -> FP8 -> self_attn.qkv
        launch_fused_ln_mod_to_fp8(
            buf_x_, e6, b.modulation, buf_tmp_, buf_fp8_, buf_amax_, buf_scale_,
            S_q, S_pad, kDim, 0, 1, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.sa_qkv.weight, b.sa_qkv.scale, b.sa_qkv.bias, buf_qkv_, S_pad, 3 * kDim, kDim, stream);

        mark(1);
        // 2b. Split QKV + RMSNorm Q/K + RoPE Q
        launch_fused_split_qkv_rmsnorm_qrope(
            buf_qkv_, b.sa_norm_q, b.sa_norm_k, rp.cos_q, rp.sin_q,
            buf_q_, buf_k_raw_, buf_v_raw_, S_q, kDim, stream);

        // 2c. Stage-local shared KV cache update & RoPE K (zero Stage-Local Forcing copies!)
        const int stage = step_idx >> 1;  // 0=high, 1=low
        const bool is_even = ((step_idx & 1) == 0);
        __nv_bfloat16* sk = shared_k_[stage][li];
        __nv_bfloat16* sv = shared_v_[stage][li];
        __nv_bfloat16* ek = sink_even_k_[stage][li];
        __nv_bfloat16* ev = sink_even_v_[stage][li];
        __nv_bfloat16* ov = sink_odd_v_[stage][li];
        const size_t sink_tok = static_cast<size_t>(2 * frame_len_);
        const size_t sink_bytes = sink_tok * kDim * sizeof(__nv_bfloat16);
        const __nv_bfloat16* v_attn = nullptr;

        if (start_idx == 0) {
            launch_apply_rope_bf16(buf_k_raw_, rp.cos_k, rp.sin_k, buf_k_roped_, S_kv, kNumHeads, stream);
            if (is_even) {
                // Store pre-RoPEd sink K[0..2*FL) and sink V[0..2*FL)
                cudaMemcpyAsync(ek, buf_k_roped_, sink_bytes, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(ev, buf_v_raw_, sink_bytes, cudaMemcpyDeviceToDevice, stream);
            } else {
                // Store pre-RoPEd odd sink K[0..2*FL) into sk[0..2*FL), raw un-RoPEd frame-2 K into sk[2*FL..3*FL)
                const size_t fl_bytes = static_cast<size_t>(frame_len_) * kDim * sizeof(__nv_bfloat16);
                cudaMemcpyAsync(sk, buf_k_roped_, sink_bytes, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(sk + sink_tok * kDim, buf_k_raw_ + sink_tok * kDim, fl_bytes, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(ov, buf_v_raw_, sink_bytes, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(sv + sink_tok * kDim, buf_v_raw_ + sink_tok * kDim, fl_bytes, cudaMemcpyDeviceToDevice, stream);
            }
            v_attn = buf_v_raw_;
        } else if (start_idx >= 6) {
            // Steady state (S_kv = 8*FL): single fused coalesced uint4 kernel does in-place shift + sink + append + RoPE!
            launch_fused_kv_update_rope_steady_c1536(
                sk, sv, is_even ? ek : sk, is_even ? ev : ov,
                buf_k_raw_, buf_v_raw_, rp.cos_k, rp.sin_k,
                buf_k_roped_, frame_len_, is_even, stream);
            v_attn = sv;
        } else {
            const size_t new_bytes = static_cast<size_t>(S_q) * kDim * sizeof(__nv_bfloat16);
            const size_t off = static_cast<size_t>((1 + start_idx) * frame_len_) * kDim;
            cudaMemcpyAsync(sk + off, buf_k_raw_, new_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(sv + off, buf_v_raw_, new_bytes, cudaMemcpyDeviceToDevice, stream);

            // Copy pre-RoPEd sink K[0..2*FL) and RoPE ONLY the dynamic tail [2*FL..S_kv) (-25% RoPE work!)
            cudaMemcpyAsync(buf_k_roped_, is_even ? ek : sk, sink_bytes, cudaMemcpyDeviceToDevice, stream);
            launch_apply_rope_bf16(sk + sink_tok * kDim, rp.cos_k + sink_tok * 64, rp.sin_k + sink_tok * 64,
                                   buf_k_roped_ + sink_tok * kDim, S_kv - static_cast<int>(sink_tok), kNumHeads, stream);
            cudaMemcpyAsync(sv, is_even ? ev : ov, sink_bytes, cudaMemcpyDeviceToDevice, stream);
            v_attn = sv;
        }

        mark(2);
        // 2d. Self-Attention: Pure C++/CUDA SageAttention INT8 (default) or FlashAttention-2 BF16
        if (use_sage_attn) {
            launch_sage_attn_bf16_shd(buf_q_, buf_k_roped_, v_attn, buf_attn_out_, sage_ws_, S_q, S_kv, kNumHeads, stream);
        } else {
            launch_flash_attn_bf16_shd(buf_q_, buf_k_roped_, v_attn, buf_attn_out_, buf_lse_, S_q, S_kv, kNumHeads, stream);
        }

        mark(3);
        // 2e. self_attn.o
        launch_quant_bf16_to_fp8_pad(buf_attn_out_, buf_fp8_, buf_amax_, buf_scale_, S_q, S_pad, kDim, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.sa_o.weight, b.sa_o.scale, b.sa_o.bias, buf_proj_out_, S_pad, kDim, kDim, stream);

        mark(4);
        // 2f. Fused x += sa_out * e2 + norm3 -> FP8 -> cross_attn.q -> RMSNorm -> FlashAttn(512) -> cross_attn.o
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
            launch_flash_attn_bf16_shd(buf_q_, b.ca_k_cache, b.ca_v_cache, buf_attn_out_, buf_lse_, S_q, kTextLen, kNumHeads, stream);
            launch_quant_bf16_to_fp8_pad(buf_attn_out_, buf_fp8_, buf_amax_, buf_scale_, S_q, S_pad, kDim, stream);
        }
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ca_o.weight, b.ca_o.scale, b.ca_o.bias, buf_proj_out_, S_pad, kDim, kDim, stream);

        mark(5);
        // 2g. Fused x += ca_out + norm2 + mod(e3, e4) -> FP8 -> ffn.0 -> GELU+FP8 -> ffn.2 -> x += ffn_out * e5
        launch_fused_res_ln_mod_to_fp8(
            buf_x_, buf_proj_out_, e6, b.modulation, buf_tmp_, buf_fp8_, buf_amax_, buf_scale_,
            S_q, S_pad, kDim, 3, 4, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ffn_0.weight, b.ffn_0.scale, b.ffn_0.bias, buf_ffn_, S_pad, kFfnDim, kDim, stream);
        launch_fused_gelu_to_fp8(buf_ffn_, buf_fp8_, buf_amax_, buf_scale_, S_q, S_pad, kFfnDim, stream);
        blas_.fp8_gemm(buf_fp8_, buf_scale_, b.ffn_2.weight, b.ffn_2.scale, b.ffn_2.bias, buf_proj_out_, S_pad, kDim, kFfnDim, stream);
        launch_fused_res_gate_bf16(buf_x_, buf_proj_out_, e6, b.modulation, S_q, kDim, 5, stream);
        mark(6);

        if (do_prof) {
            cudaEventSynchronize(pe[6]);
            for (int k = 0; k < 6; ++k) {
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, pe[k], pe[k + 1]);
                acc[k] += ms;
            }
        }
    }
    if (do_prof) {
        static int prof_printed = 0;
        if (prof_printed < 2) {
            prof_printed++;
            const double tot = acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5];
            std::printf("[PROF step=%d S_q=%d S_kv=%d] qkv=%.2f kv_rope=%.2f sa=%.2f sa_o=%.2f ca=%.2f ffn=%.2f | sum=%.2f ms\n",
                        step_idx, S_q, S_kv, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], tot);
        }
        for (int k = 0; k < 8; ++k) cudaEventDestroy(pe[k]);
    }

    // 3. Head -> unpatchify [16, f_total, H_lat, W_lat]
    launch_head_ln_mod_bf16(buf_x_, e_head, mdl.head_mod, buf_tmp_, S_q, kDim, stream);
    blas_.bf16_gemm(buf_tmp_, mdl.head_linear.weight, mdl.head_linear.bias, buf_head_out_, S_q, kOutDim * 4, kDim, stream);
    launch_unpatchify_1x2x2_cfhw(buf_head_out_, npred_cfhw, kOutDim, f_total, lat_h_, lat_w_, stream);
}

void LoxiDiT::run_chunk(
    int cid,
    const __nv_bfloat16* ref_lat,
    const __nv_bfloat16* cond_lat,
    const __nv_bfloat16* noise0,
    const __nv_bfloat16* const eps_steps[4],
    __nv_bfloat16* clean_out,
    bool use_sage_attn,
    cudaStream_t stream) {
    const int start_idx = (cid == 0) ? 0 : std::min(cid + 1, 6);
    const int f = (cid == 0) ? 2 : 1;
    const int f_total = (cid == 0) ? 5 : 2;
    const size_t hw = static_cast<size_t>(lat_h_) * lat_w_;
    const size_t lat_elems = static_cast<size_t>(kInDim) * f * hw;

    auto run_body = [&](const __nv_bfloat16* c_lat, const __nv_bfloat16* n0,
                        const __nv_bfloat16* const eps4[4], __nv_bfloat16* c_out) {
        // Copy initial noise -> buf_lat_cur_ [16, f, H, W]
        cudaMemcpyAsync(buf_lat_cur_, n0, lat_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);

        // Helper: pack/extract channel-first [16, F_dst, H, W] slice along F!
        auto pack_f_slice = [&](__nv_bfloat16* dst_cfhw, int F_dst, int f_off, const __nv_bfloat16* src_cfhw, int F_src) {
            const size_t row_bytes = static_cast<size_t>(F_src) * hw * sizeof(__nv_bfloat16);
            const size_t dst_pitch = static_cast<size_t>(F_dst) * hw * sizeof(__nv_bfloat16);
            cudaMemcpy2DAsync(
                dst_cfhw + static_cast<size_t>(f_off) * hw, dst_pitch,
                src_cfhw, row_bytes, row_bytes, kInDim, cudaMemcpyDeviceToDevice, stream);
        };
        auto extract_f_slice = [&](const __nv_bfloat16* src_cfhw, int F_src, int f_off, __nv_bfloat16* dst_cfhw, int F_dst) {
            const size_t row_bytes = static_cast<size_t>(F_dst) * hw * sizeof(__nv_bfloat16);
            const size_t src_pitch = static_cast<size_t>(F_src) * hw * sizeof(__nv_bfloat16);
            cudaMemcpy2DAsync(
                dst_cfhw, row_bytes,
                src_cfhw + static_cast<size_t>(f_off) * hw, src_pitch, row_bytes, kInDim, cudaMemcpyDeviceToDevice, stream);
        };

        // Pack static slots of buf_inp_cfhw_ (ref & cond)
        if (cid == 0) {
            pack_f_slice(buf_inp_cfhw_, 5, 0, ref_lat, 1);
            pack_f_slice(buf_inp_cfhw_, 5, 3, c_lat, 2);
        } else {
            pack_f_slice(buf_inp_cfhw_, 2, 1, c_lat, 1);
        }

        const int lat_f_off = (cid == 0) ? 1 : 0;

        for (int i = 0; i < 4; ++i) {
            pack_f_slice(buf_inp_cfhw_, f_total, lat_f_off, buf_lat_cur_, f);
            forward_step(i, start_idx, f_total, buf_inp_cfhw_, buf_npred_cfhw_, use_sage_attn, stream);

            // Extract noise_pred slice & Euler flow step -> buf_lat_cur_ (or c_out on final step i==3)
            extract_f_slice(buf_npred_cfhw_, f_total, lat_f_off, buf_tmp_, f);
            __nv_bfloat16* dst = (i == 3) ? c_out : buf_lat_cur_;
            launch_flow_step_bf16(
                buf_lat_cur_, buf_tmp_, eps4[i], dst,
                kTimesteps[i] / 1000.0f, kTimesteps[i + 1] / 1000.0f,
                static_cast<int64_t>(lat_elems), stream);
        }
    };

    if (start_idx == 6 && use_cuda_graph_ && std::getenv("LOXI_PROFILE") == nullptr) {
        if (steady_graph_exec_ != nullptr && steady_graph_sage_ != use_sage_attn) {
            cudaGraphExecDestroy(steady_graph_exec_);
            steady_graph_exec_ = nullptr;
        }
        const size_t lat_bytes = lat_elems * sizeof(__nv_bfloat16);
        cudaMemcpyAsync(buf_g_cond_, cond_lat, lat_bytes, cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(buf_g_noise0_, noise0, lat_bytes, cudaMemcpyDeviceToDevice, stream);
        for (int i = 0; i < 4; ++i) {
            cudaMemcpyAsync(buf_g_eps_[i], eps_steps[i], lat_bytes, cudaMemcpyDeviceToDevice, stream);
        }
        if (steady_graph_exec_ == nullptr) {
            cudaGraph_t graph = nullptr;
            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
            const __nv_bfloat16* const geps[4] = {buf_g_eps_[0], buf_g_eps_[1], buf_g_eps_[2], buf_g_eps_[3]};
            run_body(buf_g_cond_, buf_g_noise0_, geps, buf_g_clean_);
            cuda_check(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
            cuda_check(cudaGraphInstantiate(&steady_graph_exec_, graph, nullptr, nullptr, 0), "cudaGraphInstantiate");
            cudaGraphDestroy(graph);
            steady_graph_sage_ = use_sage_attn;
        }
        cuda_check(cudaGraphLaunch(steady_graph_exec_, stream), "cudaGraphLaunch");
        cudaMemcpyAsync(clean_out, buf_g_clean_, lat_bytes, cudaMemcpyDeviceToDevice, stream);
        return;
    }

    run_body(cond_lat, noise0, eps_steps, clean_out);
}

}  // namespace loxi
