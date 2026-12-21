#include "wan21_vae.h"
#include "safetensors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace loxi {

namespace {

constexpr std::array<float, 16> kWan21Mean = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f,
};
constexpr std::array<float, 16> kWan21Std = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f,
};

struct ConvWeight {
    bf16_t* w = nullptr;  // NDHWC [Cout, kT, kH, kW, Cin]
    bf16_t* b = nullptr;
    int Cout = 0, Cin = 0, kT = 1, kH = 1, kW = 1, ndim = 5;
};

struct FeatCacheSlot {
    bf16_t* ptr = nullptr;
    size_t cap_elems = 0;
    int T = 0, H = 0, W = 0, C = 0;
    bool is_rep = false;
    void clear() { T = H = W = C = 0; is_rep = false; }
    void ensure(size_t elems) {
        if (elems <= cap_elems && ptr) return;
        if (ptr) (void)hipFree(ptr);
        hip_check(hipMalloc(&ptr, elems * sizeof(bf16_t)), "FeatCacheSlot");
        cap_elems = elems;
    }
    ~FeatCacheSlot() { if (ptr) (void)hipFree(ptr); }
};

struct BufPool {
    struct Entry { bf16_t* ptr = nullptr; size_t cap = 0; bool in_use = false; };
    std::vector<Entry> entries;
    bf16_t* acquire(size_t elems) {
        int best = -1;
        for (int i = 0; i < static_cast<int>(entries.size()); ++i) {
            if (!entries[i].in_use && entries[i].cap >= elems) {
                if (best < 0 || entries[i].cap < entries[best].cap) best = i;
            }
        }
        if (best >= 0) { entries[best].in_use = true; return entries[best].ptr; }
        Entry e;
        e.cap = std::max<size_t>(elems, 1024);
        hip_check(hipMalloc(&e.ptr, e.cap * sizeof(bf16_t)), "BufPool");
        e.in_use = true;
        entries.push_back(e);
        return e.ptr;
    }
    void release(bf16_t* p) {
        if (!p) return;
        for (auto& e : entries) if (e.ptr == p) { e.in_use = false; return; }
    }
    ~BufPool() { for (auto& e : entries) if (e.ptr) (void)hipFree(e.ptr); }
};

struct ManagedBuf {
    BufPool* pool = nullptr;
    bf16_t* ptr = nullptr;
    int T = 0, H = 0, W = 0, C = 0;
    ManagedBuf() = default;
    ManagedBuf(BufPool& bp, int t, int h, int w, int c) : pool(&bp), T(t), H(h), W(w), C(c) {
        ptr = pool->acquire(static_cast<size_t>(t) * h * w * c);
    }
    ManagedBuf(ManagedBuf&& o) noexcept : pool(o.pool), ptr(o.ptr), T(o.T), H(o.H), W(o.W), C(o.C) {
        o.ptr = nullptr; o.pool = nullptr;
    }
    ManagedBuf& operator=(ManagedBuf&& o) noexcept {
        if (this != &o) {
            if (ptr && pool) pool->release(ptr);
            pool = o.pool; ptr = o.ptr; T = o.T; H = o.H; W = o.W; C = o.C;
            o.ptr = nullptr; o.pool = nullptr;
        }
        return *this;
    }
    ManagedBuf(const ManagedBuf&) = delete;
    ManagedBuf& operator=(const ManagedBuf&) = delete;
    ~ManagedBuf() { if (ptr && pool) pool->release(ptr); }
    size_t numel() const { return static_cast<size_t>(T) * H * W * C; }
};

std::vector<uint16_t> read_host_bf16(const SafetensorsFile& sf, const std::string& name) {
    const auto& m = sf.meta(name);
    const size_t n = static_cast<size_t>(m.numel());
    std::vector<uint16_t> out(n);
    if (m.dtype == "BF16") {
        std::memcpy(out.data(), sf.raw_ptr(name), m.nbytes);
    } else if (m.dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(sf.raw_ptr(name));
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(src[i]);
    } else {
        throw std::runtime_error("Unsupported VAE tensor dtype " + m.dtype + " on " + name);
    }
    return out;
}

}  // namespace

struct Wan21Vae::Impl {
    BlasContext blas;
    static constexpr size_t kIm2ColMaxElems = 64ULL * 1024ULL * 1024ULL;
    bf16_t* d_im2col = nullptr;
    size_t im2col_cap = 0;

    float* d_mean16 = nullptr;
    float* d_inv_std16 = nullptr;
    float* attn_scores_f32 = nullptr;
    size_t attn_scores_cap = 0;
    bf16_t* d_attn_q = nullptr;
    bf16_t* d_attn_k = nullptr;
    bf16_t* d_attn_vt = nullptr;
    size_t attn_split_cap = 0;

    int enc_dim = 0;
    int dec_dim = 0;
    std::unordered_map<std::string, ConvWeight> convs;
    std::unordered_map<std::string, bf16_t*> gammas;
    std::vector<void*> owned_ptrs;
    BufPool pool;

    std::vector<FeatCacheSlot> enc_cache;
    std::vector<FeatCacheSlot> dec_cache;

    Impl() {
        hip_check(hipMalloc(&d_mean16, 16 * sizeof(float)), "d_mean16");
        hip_check(hipMalloc(&d_inv_std16, 16 * sizeof(float)), "d_inv_std16");
        std::array<float, 16> inv_std;
        for (int i = 0; i < 16; ++i) inv_std[i] = 1.0f / kWan21Std[i];
        hip_check(hipMemcpy(d_mean16, kWan21Mean.data(), 16 * sizeof(float), hipMemcpyHostToDevice), "H2D mean16");
        hip_check(hipMemcpy(d_inv_std16, inv_std.data(), 16 * sizeof(float), hipMemcpyHostToDevice), "H2D inv_std16");
        enc_cache.resize(40);
        dec_cache.resize(40);
    }

    ~Impl() {
        if (d_im2col) (void)hipFree(d_im2col);
        if (d_attn_q) (void)hipFree(d_attn_q);
        if (d_attn_k) (void)hipFree(d_attn_k);
        if (d_attn_vt) (void)hipFree(d_attn_vt);
        if (attn_scores_f32) (void)hipFree(attn_scores_f32);
        if (d_inv_std16) (void)hipFree(d_inv_std16);
        if (d_mean16) (void)hipFree(d_mean16);
        for (void* p : owned_ptrs) (void)hipFree(p);
    }

    void ensure_im2col(size_t need) {
        if (need <= im2col_cap && d_im2col) return;
        if (d_im2col) (void)hipFree(d_im2col);
        hip_check(hipMalloc(&d_im2col, need * sizeof(bf16_t)), "d_im2col");
        im2col_cap = need;
    }

    bf16_t* upload_bf16_vec(const std::vector<uint16_t>& v) {
        bf16_t* d = nullptr;
        hip_check(hipMalloc(&d, v.size() * sizeof(uint16_t)), "upload_bf16_vec");
        hip_check(hipMemcpy(d, v.data(), v.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "H2D bf16");
        owned_ptrs.push_back(d);
        return d;
    }

    void load_from_sf(const SafetensorsFile& sf, const std::string& prefix_filter) {
        for (const auto& kv : sf.tensors()) {
            const std::string& k = kv.first;
            const auto& m = kv.second;
            const bool match = (prefix_filter == "enc")
                ? (k.rfind("encoder.", 0) == 0 || k.rfind("conv1.", 0) == 0)
                : (k.rfind("decoder.", 0) == 0 || k.rfind("conv2.", 0) == 0);
            if (!match) continue;

            if (k.size() > 6 && k.compare(k.size() - 6, 6, ".gamma") == 0) {
                auto host = read_host_bf16(sf, k);
                gammas[k.substr(0, k.size() - 6)] = upload_bf16_vec(host);
            } else if (k.size() > 7 && k.compare(k.size() - 7, 7, ".weight") == 0) {
                const std::string base = k.substr(0, k.size() - 7);
                auto& cw = convs[base];
                auto host = read_host_bf16(sf, k);
                cw.ndim = static_cast<int>(m.shape.size());
                if (cw.ndim == 5) {
                    cw.Cout = static_cast<int>(m.shape[0]);
                    cw.Cin = static_cast<int>(m.shape[1]);
                    cw.kT = static_cast<int>(m.shape[2]);
                    cw.kH = static_cast<int>(m.shape[3]);
                    cw.kW = static_cast<int>(m.shape[4]);
                    std::vector<uint16_t> tr(host.size());
                    for (int co = 0; co < cw.Cout; ++co)
                        for (int ci = 0; ci < cw.Cin; ++ci)
                            for (int kt = 0; kt < cw.kT; ++kt)
                                for (int kh = 0; kh < cw.kH; ++kh)
                                    for (int kw = 0; kw < cw.kW; ++kw) {
                                        size_t s = ((((size_t(co)*cw.Cin + ci)*cw.kT + kt)*cw.kH + kh)*cw.kW) + kw;
                                        size_t d = ((((size_t(co)*cw.kT + kt)*cw.kH + kh)*cw.kW + kw)*cw.Cin) + ci;
                                        tr[d] = host[s];
                                    }
                    cw.w = upload_bf16_vec(tr);
                } else if (cw.ndim == 4) {
                    cw.Cout = static_cast<int>(m.shape[0]);
                    cw.Cin = static_cast<int>(m.shape[1]);
                    cw.kT = 1;
                    cw.kH = static_cast<int>(m.shape[2]);
                    cw.kW = static_cast<int>(m.shape[3]);
                    std::vector<uint16_t> tr(host.size());
                    for (int co = 0; co < cw.Cout; ++co)
                        for (int ci = 0; ci < cw.Cin; ++ci)
                            for (int kh = 0; kh < cw.kH; ++kh)
                                for (int kw = 0; kw < cw.kW; ++kw) {
                                    size_t s = (((size_t(co)*cw.Cin + ci)*cw.kH + kh)*cw.kW) + kw;
                                    size_t d = (((size_t(co)*cw.kH + kh)*cw.kW + kw)*cw.Cin) + ci;
                                    tr[d] = host[s];
                                }
                    cw.w = upload_bf16_vec(tr);
                } else {
                    throw std::runtime_error("Unexpected VAE weight ndim for " + k);
                }
            } else if (k.size() > 5 && k.compare(k.size() - 5, 5, ".bias") == 0) {
                const std::string base = k.substr(0, k.size() - 5);
                convs[base].b = upload_bf16_vec(read_host_bf16(sf, k));
            }
        }
    }

    void gemm_1x1(const bf16_t* x, const ConvWeight& cw, bf16_t* y, int N_pix, hipStream_t stream, bool apply_bias = true) {
        blas.bf16_gemm(x, cw.w, apply_bias ? cw.b : nullptr, y, N_pix, cw.Cout, cw.Cin, stream);
    }

    void run_conv_ndhwc(
        const ManagedBuf& in, const ConvWeight& cw, ManagedBuf& out,
        int st, int sy, int sx, int pt, int py, int px,
        hipStream_t stream, bool apply_bias = true) {
        if (cw.kT == 1 && cw.kH == 1 && cw.kW == 1 && st == 1 && sy == 1 && sx == 1 && pt == 0 && py == 0 && px == 0) {
            gemm_1x1(in.ptr, cw, out.ptr, in.T * in.H * in.W, stream, apply_bias);
            return;
        }
        const int M_total = out.T * out.H * out.W;
        const int K = cw.kT * cw.kH * cw.kW * cw.Cin;
        const int max_chunk_m = std::max(1, static_cast<int>(kIm2ColMaxElems / static_cast<size_t>(K)));
        const int chunk_cap = std::min(M_total, max_chunk_m);
        ensure_im2col(static_cast<size_t>(chunk_cap) * K);

        for (int m0 = 0; m0 < M_total; m0 += chunk_cap) {
            const int cm = std::min(chunk_cap, M_total - m0);
            vae21_im2col_3d_chunk_ndhwc(
                in.ptr, d_im2col,
                in.T, in.H, in.W, cw.Cin,
                out.H, out.W, cw.kT, cw.kH, cw.kW,
                st, sy, sx, pt, py, px,
                m0, cm, stream);
            blas.bf16_gemm(
                d_im2col, cw.w, apply_bias ? cw.b : nullptr,
                out.ptr + static_cast<size_t>(m0) * cw.Cout,
                cm, cw.Cout, K, stream);
        }
    }

    void run_conv3d_raw(const ManagedBuf& in, const ConvWeight& cw, ManagedBuf& out, int st, int py, int px,
                        hipStream_t stream, bool apply_bias = true) {
        run_conv_ndhwc(in, cw, out, st, 1, 1, 0, py, px, stream, apply_bias);
    }

    void run_conv2d(const ManagedBuf& in, const std::string& name, ManagedBuf& out, int stride, int pad, hipStream_t stream) {
        const auto& cw = convs.at(name);
        run_conv_ndhwc(in, cw, out, 1, stride, stride, 0, pad, pad, stream, true);
    }

    ManagedBuf run_causal_conv3d(
        const ManagedBuf& x, const std::string& name,
        std::vector<FeatCacheSlot>& cache, int& idx,
        int pad_t, int pad_h, int pad_w, int stride_t, hipStream_t stream, bool apply_bias = true) {
        const auto& cw = convs.at(name);
        const int left_pad = 2 * pad_t;
        auto& slot = cache[idx++];
        const size_t frame_elems = static_cast<size_t>(x.H) * x.W * x.C;

        int T_pad = x.T + left_pad;
        ManagedBuf x_cat(pool, T_pad, x.H, x.W, x.C);
        int zero_frames = left_pad;
        int copied_cache = 0;
        if (slot.T > 0 && !slot.is_rep && left_pad > 0) {
            copied_cache = std::min(slot.T, left_pad);
            zero_frames = left_pad - copied_cache;
        }
        if (zero_frames > 0) {
            (void)hipMemsetAsync(x_cat.ptr, 0, static_cast<size_t>(zero_frames) * frame_elems * sizeof(bf16_t), stream);
        }
        if (copied_cache > 0) {
            const int src_off = (slot.T - copied_cache);
            (void)hipMemcpyAsync(
                x_cat.ptr + static_cast<size_t>(zero_frames) * frame_elems,
                slot.ptr + static_cast<size_t>(src_off) * frame_elems,
                static_cast<size_t>(copied_cache) * frame_elems * sizeof(bf16_t),
                hipMemcpyDeviceToDevice, stream);
        }
        (void)hipMemcpyAsync(
            x_cat.ptr + static_cast<size_t>(left_pad) * frame_elems,
            x.ptr,
            static_cast<size_t>(x.T) * frame_elems * sizeof(bf16_t),
            hipMemcpyDeviceToDevice, stream);

        if (left_pad > 0) {
            const int keep = std::min(2, x.T);
            if (keep == 1 && slot.T > 0 && !slot.is_rep) {
                ManagedBuf tmp_c(pool, 2, x.H, x.W, x.C);
                (void)hipMemcpyAsync(tmp_c.ptr, slot.ptr + static_cast<size_t>(slot.T - 1) * frame_elems,
                                     frame_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
                (void)hipMemcpyAsync(tmp_c.ptr + frame_elems, x.ptr + static_cast<size_t>(x.T - 1) * frame_elems,
                                     frame_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
                slot.ensure(2 * frame_elems);
                (void)hipMemcpyAsync(slot.ptr, tmp_c.ptr, 2 * frame_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
                slot.T = 2; slot.H = x.H; slot.W = x.W; slot.C = x.C; slot.is_rep = false;
            } else {
                slot.ensure(static_cast<size_t>(keep) * frame_elems);
                (void)hipMemcpyAsync(slot.ptr, x.ptr + static_cast<size_t>(x.T - keep) * frame_elems,
                                     static_cast<size_t>(keep) * frame_elems * sizeof(bf16_t),
                                     hipMemcpyDeviceToDevice, stream);
                slot.T = keep; slot.H = x.H; slot.W = x.W; slot.C = x.C; slot.is_rep = false;
            }
        }

        const int out_T = (T_pad - cw.kT) / stride_t + 1;
        ManagedBuf out(pool, out_T, x.H, x.W, cw.Cout);
        run_conv3d_raw(x_cat, cw, out, stride_t, pad_h, pad_w, stream, apply_bias);
        return out;
    }

    ManagedBuf run_resblock(const ManagedBuf& x, const std::string& prefix,
                            std::vector<FeatCacheSlot>& cache, int& idx, hipStream_t stream) {
        ManagedBuf h(pool, x.T, x.H, x.W, x.C);
        vae21_rms_norm_ndhwc(x.ptr, gammas.at(prefix + ".residual.0"), h.ptr, x.T * x.H * x.W, x.C, true, stream);
        const std::string c1_name = prefix + ".residual.2";
        const std::string c2_name = prefix + ".residual.6";
        h = run_causal_conv3d(h, c1_name, cache, idx, 1, 1, 1, 1, stream, false);

        ManagedBuf h2(pool, h.T, h.H, h.W, h.C);
        vae21_bias_rms_norm_ndhwc(h.ptr, convs.at(c1_name).b, gammas.at(prefix + ".residual.3"),
                                  h2.ptr, h.T * h.H * h.W, h.C, true, stream);
        h2 = run_causal_conv3d(h2, c2_name, cache, idx, 1, 1, 1, 1, stream, false);

        if (convs.count(prefix + ".shortcut")) {
            ManagedBuf sc(pool, x.T, x.H, x.W, h2.C);
            gemm_1x1(x.ptr, convs.at(prefix + ".shortcut"), sc.ptr, x.T * x.H * x.W, stream);
            vae21_add_bias_and_res_ndhwc(h2.ptr, convs.at(c2_name).b, sc.ptr, h2.T * h2.H * h2.W, h2.C, stream);
        } else {
            vae21_add_bias_and_res_ndhwc(h2.ptr, convs.at(c2_name).b, x.ptr, h2.T * h2.H * h2.W, h2.C, stream);
        }
        return h2;
    }

    void run_middle_attention(ManagedBuf& x, const std::string& prefix, hipStream_t stream) {
        const int T = x.T, H = x.H, W = x.W, C = x.C;
        const int S = H * W;
        ManagedBuf norm(pool, T, H, W, C);
        vae21_rms_norm_ndhwc(x.ptr, gammas.at(prefix + ".norm"), norm.ptr, T * S, C, false, stream);

        ManagedBuf qkv(pool, T, H, W, 3 * C);
        gemm_1x1(norm.ptr, convs.at(prefix + ".to_qkv"), qkv.ptr, T * S, stream);

        const size_t need_scores = static_cast<size_t>(S) * S;
        if (need_scores > attn_scores_cap) {
            if (attn_scores_f32) (void)hipFree(attn_scores_f32);
            hip_check(hipMalloc(&attn_scores_f32, need_scores * sizeof(float)), "attn_scores");
            attn_scores_cap = need_scores;
        }
        const size_t split_need = static_cast<size_t>(S) * C;
        if (split_need > attn_split_cap) {
            if (d_attn_q) (void)hipFree(d_attn_q);
            if (d_attn_k) (void)hipFree(d_attn_k);
            if (d_attn_vt) (void)hipFree(d_attn_vt);
            hip_check(hipMalloc(&d_attn_q, split_need * sizeof(bf16_t)), "d_attn_q");
            hip_check(hipMalloc(&d_attn_k, split_need * sizeof(bf16_t)), "d_attn_k");
            hip_check(hipMalloc(&d_attn_vt, split_need * sizeof(bf16_t)), "d_attn_vt");
            attn_split_cap = split_need;
        }
        ManagedBuf probs_bf16(pool, 1, S, S, 1);
        ManagedBuf attn_out(pool, T, H, W, C);

        const float scale = 1.0f / std::sqrt(static_cast<float>(C));
        for (int t = 0; t < T; ++t) {
            const bf16_t* qkv_t = qkv.ptr + static_cast<size_t>(t) * S * 3 * C;
            bf16_t* ot = attn_out.ptr + static_cast<size_t>(t) * S * C;
            vae21_split_qkv_pack_ndhwc(qkv_t, d_attn_q, d_attn_k, d_attn_vt, S, C, stream);
            blas.bf16_gemm_f32out(d_attn_q, d_attn_k, attn_scores_f32, S, S, C, stream);
            vae21_softmax_inplace_f32(attn_scores_f32, S, S, scale, stream);
            vae21_f32_to_bf16(attn_scores_f32, probs_bf16.ptr, need_scores, stream);
            blas.bf16_gemm(probs_bf16.ptr, d_attn_vt, nullptr, ot, S, C, S, stream);
        }

        ManagedBuf proj(pool, T, H, W, C);
        gemm_1x1(attn_out.ptr, convs.at(prefix + ".proj"), proj.ptr, T * S, stream);
        vae21_add_inplace_bf16(x.ptr, proj.ptr, x.numel(), stream);
    }

    ManagedBuf run_downsample(const ManagedBuf& x, const std::string& prefix, bool temporal,
                              std::vector<FeatCacheSlot>& cache, int& idx, hipStream_t stream) {
        ManagedBuf x_pad(pool, x.T, x.H + 1, x.W + 1, x.C);
        vae21_pad_spatial_0101_ndhwc(x.ptr, x_pad.ptr, x.T, x.H, x.W, x.C, stream);
        ManagedBuf y(pool, x.T, x.H / 2, x.W / 2, x.C);
        run_conv2d(x_pad, prefix + ".resample.1", y, 2, 0, stream);

        if (!temporal) return y;
        auto& slot = cache[idx++];
        const size_t frame_elems = static_cast<size_t>(y.H) * y.W * y.C;
        if (slot.T == 0) {
            slot.ensure(static_cast<size_t>(y.T) * frame_elems);
            (void)hipMemcpyAsync(slot.ptr, y.ptr, static_cast<size_t>(y.T) * frame_elems * sizeof(bf16_t),
                                 hipMemcpyDeviceToDevice, stream);
            slot.T = y.T; slot.H = y.H; slot.W = y.W; slot.C = y.C; slot.is_rep = false;
            return y;
        }
        ManagedBuf y_cat(pool, y.T + 1, y.H, y.W, y.C);
        (void)hipMemcpyAsync(y_cat.ptr, slot.ptr + static_cast<size_t>(slot.T - 1) * frame_elems,
                             frame_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
        (void)hipMemcpyAsync(y_cat.ptr + frame_elems, y.ptr,
                             static_cast<size_t>(y.T) * frame_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
        slot.ensure(frame_elems);
        (void)hipMemcpyAsync(slot.ptr, y.ptr + static_cast<size_t>(y.T - 1) * frame_elems,
                             frame_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
        slot.T = 1; slot.H = y.H; slot.W = y.W; slot.C = y.C; slot.is_rep = false;

        const auto& cw = convs.at(prefix + ".time_conv");
        ManagedBuf out(pool, (y_cat.T - 3) / 2 + 1, y.H, y.W, cw.Cout);
        run_conv3d_raw(y_cat, cw, out, 2, 0, 0, stream);
        return out;
    }

    ManagedBuf run_upsample(const ManagedBuf& x, const std::string& prefix, bool temporal,
                            std::vector<FeatCacheSlot>& cache, int& idx, hipStream_t stream) {
        ManagedBuf cur(pool, x.T, x.H, x.W, x.C);
        (void)hipMemcpyAsync(cur.ptr, x.ptr, x.numel() * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);

        if (temporal) {
            auto& slot = cache[idx++];
            if (slot.T == 0 && !slot.is_rep) {
                slot.is_rep = true;
            } else {
                const size_t frame_elems = static_cast<size_t>(x.H) * x.W * x.C;
                const auto& cw = convs.at(prefix + ".time_conv");
                ManagedBuf x_cat(pool, x.T + 2, x.H, x.W, x.C);
                if (slot.is_rep) {
                    (void)hipMemsetAsync(x_cat.ptr, 0, 2 * frame_elems * sizeof(bf16_t), stream);
                } else {
                    const int cp = std::min(slot.T, 2);
                    const int zf = 2 - cp;
                    if (zf > 0) (void)hipMemsetAsync(x_cat.ptr, 0, static_cast<size_t>(zf) * frame_elems * sizeof(bf16_t), stream);
                    (void)hipMemcpyAsync(x_cat.ptr + static_cast<size_t>(zf) * frame_elems,
                                         slot.ptr + static_cast<size_t>(slot.T - cp) * frame_elems,
                                         static_cast<size_t>(cp) * frame_elems * sizeof(bf16_t),
                                         hipMemcpyDeviceToDevice, stream);
                }
                (void)hipMemcpyAsync(x_cat.ptr + 2 * frame_elems, x.ptr,
                                     static_cast<size_t>(x.T) * frame_elems * sizeof(bf16_t),
                                     hipMemcpyDeviceToDevice, stream);

                ManagedBuf new_c(pool, 2, x.H, x.W, x.C);
                if (x.T == 1) {
                    if (slot.is_rep || slot.T == 0) {
                        (void)hipMemsetAsync(new_c.ptr, 0, frame_elems * sizeof(bf16_t), stream);
                    } else {
                        (void)hipMemcpyAsync(new_c.ptr, slot.ptr + static_cast<size_t>(slot.T - 1) * frame_elems,
                                             frame_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
                    }
                    (void)hipMemcpyAsync(new_c.ptr + frame_elems, x.ptr, frame_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
                } else {
                    (void)hipMemcpyAsync(new_c.ptr, x.ptr + static_cast<size_t>(x.T - 2) * frame_elems,
                                         2 * frame_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
                }
                slot.ensure(2 * frame_elems);
                (void)hipMemcpyAsync(slot.ptr, new_c.ptr, 2 * frame_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);
                slot.T = 2; slot.H = x.H; slot.W = x.W; slot.C = x.C; slot.is_rep = false;

                ManagedBuf tc_out(pool, x.T, x.H, x.W, cw.Cout);
                run_conv3d_raw(x_cat, cw, tc_out, 1, 0, 0, stream);
                ManagedBuf unpacked(pool, x.T * 2, x.H, x.W, x.C);
                vae21_temporal_unpack_ndhwc(tc_out.ptr, unpacked.ptr, x.T, x.H, x.W, x.C, stream);
                cur = std::move(unpacked);
            }
        }

        ManagedBuf up(pool, cur.T, cur.H * 2, cur.W * 2, cur.C);
        vae21_upsample_nearest2d_ndhwc(cur.ptr, up.ptr, cur.T, cur.H, cur.W, cur.C, stream);
        const auto& rw = convs.at(prefix + ".resample.1");
        ManagedBuf out(pool, up.T, up.H, up.W, rw.Cout);
        run_conv2d(up, prefix + ".resample.1", out, 1, 1, stream);
        return out;
    }
};

Wan21Vae::Wan21Vae() : impl_(new Impl()) {}
Wan21Vae::~Wan21Vae() { delete impl_; }

void Wan21Vae::load(const std::string& enc_safetensors, const std::string& dec_safetensors) {
    SafetensorsFile sf_enc(enc_safetensors);
    impl_->load_from_sf(sf_enc, "enc");
    if (dec_safetensors == enc_safetensors) {
        impl_->load_from_sf(sf_enc, "dec");
    } else {
        SafetensorsFile sf_dec(dec_safetensors);
        impl_->load_from_sf(sf_dec, "dec");
    }
    impl_->enc_dim = impl_->convs.at("encoder.conv1").Cout;
    impl_->dec_dim = impl_->convs.at("decoder.head.2").Cin;
}

int Wan21Vae::enc_base_dim() const { return impl_->enc_dim; }
int Wan21Vae::dec_base_dim() const { return impl_->dec_dim; }

void Wan21Vae::clear_encode_cache() { for (auto& s : impl_->enc_cache) s.clear(); }
void Wan21Vae::clear_decode_cache() { for (auto& s : impl_->dec_cache) s.clear(); }
void Wan21Vae::clear_all_caches() { clear_encode_cache(); clear_decode_cache(); }

void Wan21Vae::encode_u8_to_latent(
    const uint8_t* rgb_u8_dev, int T_pix, int H, int W,
    bf16_t* out_lat_cfhw_dev, hipStream_t stream) {
    int idx = 0;
    ManagedBuf x(impl_->pool, T_pix, H, W, 3);
    vae21_u8_to_ndhwc(rgb_u8_dev, x.ptr, T_pix, H, W, stream);

    x = impl_->run_causal_conv3d(x, "encoder.conv1", impl_->enc_cache, idx, 1, 1, 1, 1, stream);
    x = impl_->run_resblock(x, "encoder.downsamples.0", impl_->enc_cache, idx, stream);
    x = impl_->run_resblock(x, "encoder.downsamples.1", impl_->enc_cache, idx, stream);
    x = impl_->run_downsample(x, "encoder.downsamples.2", false, impl_->enc_cache, idx, stream);
    x = impl_->run_resblock(x, "encoder.downsamples.3", impl_->enc_cache, idx, stream);
    x = impl_->run_resblock(x, "encoder.downsamples.4", impl_->enc_cache, idx, stream);
    x = impl_->run_downsample(x, "encoder.downsamples.5", true, impl_->enc_cache, idx, stream);
    x = impl_->run_resblock(x, "encoder.downsamples.6", impl_->enc_cache, idx, stream);
    x = impl_->run_resblock(x, "encoder.downsamples.7", impl_->enc_cache, idx, stream);
    x = impl_->run_downsample(x, "encoder.downsamples.8", true, impl_->enc_cache, idx, stream);
    x = impl_->run_resblock(x, "encoder.downsamples.9", impl_->enc_cache, idx, stream);
    x = impl_->run_resblock(x, "encoder.downsamples.10", impl_->enc_cache, idx, stream);

    x = impl_->run_resblock(x, "encoder.middle.0", impl_->enc_cache, idx, stream);
    impl_->run_middle_attention(x, "encoder.middle.1", stream);
    x = impl_->run_resblock(x, "encoder.middle.2", impl_->enc_cache, idx, stream);

    ManagedBuf h(impl_->pool, x.T, x.H, x.W, x.C);
    vae21_rms_norm_ndhwc(x.ptr, impl_->gammas.at("encoder.head.0"), h.ptr, x.T * x.H * x.W, x.C, true, stream);
    h = impl_->run_causal_conv3d(h, "encoder.head.2", impl_->enc_cache, idx, 1, 1, 1, 1, stream);

    ManagedBuf c1(impl_->pool, h.T, h.H, h.W, 32);
    impl_->gemm_1x1(h.ptr, impl_->convs.at("conv1"), c1.ptr, h.T * h.H * h.W, stream);
    vae21_norm_mu_ndhwc_to_cfhw(c1.ptr, out_lat_cfhw_dev, impl_->d_mean16, impl_->d_inv_std16, c1.T, c1.H, c1.W, stream);
}

int Wan21Vae::decode_latent_to_u8(
    const bf16_t* in_lat_cfhw_dev, int F_lat, int H_lat, int W_lat,
    uint8_t* out_rgb_u8_dev, hipStream_t stream) {
    ManagedBuf z_ndhwc(impl_->pool, F_lat, H_lat, W_lat, 16);
    vae21_unnorm_cfhw_to_ndhwc(in_lat_cfhw_dev, z_ndhwc.ptr, impl_->d_mean16, impl_->d_inv_std16, F_lat, H_lat, W_lat, stream);
    ManagedBuf z_c2(impl_->pool, F_lat, H_lat, W_lat, 16);
    impl_->gemm_1x1(z_ndhwc.ptr, impl_->convs.at("conv2"), z_c2.ptr, F_lat * H_lat * W_lat, stream);

    int total_out_frames = 0;
    const size_t lat_frame_elems = static_cast<size_t>(H_lat) * W_lat * 16;
    const int out_H = H_lat * 8, out_W = W_lat * 8;
    const size_t rgb_frame_bytes = static_cast<size_t>(out_H) * out_W * 3;

    for (int fi = 0; fi < F_lat; ++fi) {
        int idx = 0;
        ManagedBuf x(impl_->pool, 1, H_lat, W_lat, 16);
        (void)hipMemcpyAsync(x.ptr, z_c2.ptr + static_cast<size_t>(fi) * lat_frame_elems,
                             lat_frame_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream);

        x = impl_->run_causal_conv3d(x, "decoder.conv1", impl_->dec_cache, idx, 1, 1, 1, 1, stream);
        x = impl_->run_resblock(x, "decoder.middle.0", impl_->dec_cache, idx, stream);
        impl_->run_middle_attention(x, "decoder.middle.1", stream);
        x = impl_->run_resblock(x, "decoder.middle.2", impl_->dec_cache, idx, stream);

        x = impl_->run_resblock(x, "decoder.upsamples.0", impl_->dec_cache, idx, stream);
        x = impl_->run_resblock(x, "decoder.upsamples.1", impl_->dec_cache, idx, stream);
        x = impl_->run_resblock(x, "decoder.upsamples.2", impl_->dec_cache, idx, stream);
        x = impl_->run_upsample(x, "decoder.upsamples.3", true, impl_->dec_cache, idx, stream);
        x = impl_->run_resblock(x, "decoder.upsamples.4", impl_->dec_cache, idx, stream);
        x = impl_->run_resblock(x, "decoder.upsamples.5", impl_->dec_cache, idx, stream);
        x = impl_->run_resblock(x, "decoder.upsamples.6", impl_->dec_cache, idx, stream);
        x = impl_->run_upsample(x, "decoder.upsamples.7", true, impl_->dec_cache, idx, stream);
        x = impl_->run_resblock(x, "decoder.upsamples.8", impl_->dec_cache, idx, stream);
        x = impl_->run_resblock(x, "decoder.upsamples.9", impl_->dec_cache, idx, stream);
        x = impl_->run_resblock(x, "decoder.upsamples.10", impl_->dec_cache, idx, stream);
        x = impl_->run_upsample(x, "decoder.upsamples.11", false, impl_->dec_cache, idx, stream);
        x = impl_->run_resblock(x, "decoder.upsamples.12", impl_->dec_cache, idx, stream);
        x = impl_->run_resblock(x, "decoder.upsamples.13", impl_->dec_cache, idx, stream);
        x = impl_->run_resblock(x, "decoder.upsamples.14", impl_->dec_cache, idx, stream);

        ManagedBuf h(impl_->pool, x.T, x.H, x.W, x.C);
        vae21_rms_norm_ndhwc(x.ptr, impl_->gammas.at("decoder.head.0"), h.ptr, x.T * x.H * x.W, x.C, true, stream);
        h = impl_->run_causal_conv3d(h, "decoder.head.2", impl_->dec_cache, idx, 1, 1, 1, 1, stream);

        vae21_ndhwc_to_u8(h.ptr, out_rgb_u8_dev + static_cast<size_t>(total_out_frames) * rgb_frame_bytes,
                          h.T, h.H, h.W, stream);
        total_out_frames += h.T;
    }
    return total_out_frames;
}

}  // namespace loxi
