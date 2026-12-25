#include "joyai_dit.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>

namespace joyai {

namespace {

constexpr int kHidden = 4096;
constexpr int kHeads = 32;
constexpr int kHeadDim = 128;
constexpr int kMlpHidden = 16384;
constexpr int kInCh = 64;
constexpr int kOutCh = 64;
constexpr int kDepth = 40;
constexpr float kNormEps = 1e-6f;
constexpr float kRopeTheta = 256.0f;

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

inline int pad16(int m) { return ((m + 15) / 16) * 16; }

struct Fp8LinearW {
    __nv_fp8_e4m3* w = nullptr;
    float* scale = nullptr;
    __nv_bfloat16* bias = nullptr;
};

struct Int4LinearW {
    uint8_t* w = nullptr;
    __half* scale = nullptr;
    __nv_bfloat16* bias = nullptr;
};

struct Bf16LinearW {
    __nv_bfloat16* w = nullptr;
    __nv_bfloat16* bias = nullptr;
};

struct DoubleBlockW {
    __nv_bfloat16* img_mod_table = nullptr;  // [6, 4096]
    Fp8LinearW img_qkv;
    __nv_bfloat16* img_q_norm = nullptr;     // [128]
    __nv_bfloat16* img_k_norm = nullptr;     // [128]
    Fp8LinearW img_proj;
    Fp8LinearW img_mlp_in;
    Fp8LinearW img_mlp_out;

    __nv_bfloat16* txt_mod_table = nullptr;  // [6, 4096]
    bool txt_is_fp8 = false;
    Int4LinearW txt_qkv_i4, txt_proj_i4, txt_mlp_in_i4, txt_mlp_out_i4;
    Fp8LinearW txt_qkv_f8, txt_proj_f8, txt_mlp_in_f8, txt_mlp_out_f8;
    __nv_bfloat16* txt_q_norm = nullptr;     // [128]
    __nv_bfloat16* txt_k_norm = nullptr;     // [128]
};

struct KvEntry {
    __nv_bfloat16* k = nullptr;
    __nv_bfloat16* v = nullptr;
    int seq_len = 0;
    bool pre_rope = false;
};

struct KvChunk {
    std::vector<KvEntry> layers;  // size kDepth
    void free_all() {
        for (auto& e : layers) {
            if (e.k) cudaFree(e.k);
            if (e.v) cudaFree(e.v);
            e.k = nullptr;
            e.v = nullptr;
            e.seq_len = 0;
        }
        layers.clear();
    }
    ~KvChunk() { free_all(); }
};

void build_1d_rope(int dim, const std::vector<float>& pos, float theta, std::vector<float>& cos_out, std::vector<float>& sin_out, int stride, int col_off) {
    const int half = dim / 2;
    std::vector<float> inv_freq(half);
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = 1.0f / std::pow(theta, float(2 * i) / float(dim));
    }
    const int S = int(pos.size());
    for (int s = 0; s < S; ++s) {
        const float p = pos[s];
        float* cr = cos_out.data() + size_t(s) * stride + col_off;
        float* sr = sin_out.data() + size_t(s) * stride + col_off;
        for (int i = 0; i < half; ++i) {
            float ang = p * inv_freq[i];
            float c = std::cos(ang);
            float sn = std::sin(ang);
            cr[2 * i] = c;
            cr[2 * i + 1] = c;
            sr[2 * i] = sn;
            sr[2 * i + 1] = sn;
        }
    }
}

void build_3d_rope_with_role(
    const std::vector<int>& temporal_ids, int H, int W,
    float role_id, bool apply_role,
    std::vector<float>& cos_out, std::vector<float>& sin_out, int row_off) {
    const int T = int(temporal_ids.size());
    const int S = T * H * W;
    std::vector<float> t_pos(S), h_pos(S), w_pos(S);
    int idx = 0;
    for (int t = 0; t < T; ++t) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                t_pos[idx] = float(temporal_ids[t]);
                h_pos[idx] = float(y);
                w_pos[idx] = float(x);
                ++idx;
            }
        }
    }
    std::vector<float> c3(size_t(S) * kHeadDim), s3(size_t(S) * kHeadDim);
    build_1d_rope(16, t_pos, kRopeTheta, c3, s3, kHeadDim, 0);
    build_1d_rope(56, h_pos, kRopeTheta, c3, s3, kHeadDim, 16);
    build_1d_rope(56, w_pos, kRopeTheta, c3, s3, kHeadDim, 72);

    if (!apply_role || role_id == 0.0f) {
        std::memcpy(cos_out.data() + size_t(row_off) * kHeadDim, c3.data(), c3.size() * sizeof(float));
        std::memcpy(sin_out.data() + size_t(row_off) * kHeadDim, s3.data(), s3.size() * sizeof(float));
        return;
    }

    float c_role[kHeadDim], s_role[kHeadDim];
    for (int i = 0; i < kHeadDim / 2; ++i) {
        float inv_f = 1.0f / std::pow(kRopeTheta, float(2 * i) / float(kHeadDim));
        float ang = role_id * inv_f;
        float c = std::cos(ang), sn = std::sin(ang);
        c_role[2 * i] = c_role[2 * i + 1] = c;
        s_role[2 * i] = s_role[2 * i + 1] = sn;
    }
    for (int s = 0; s < S; ++s) {
        float* cd = cos_out.data() + size_t(row_off + s) * kHeadDim;
        float* sd = sin_out.data() + size_t(row_off + s) * kHeadDim;
        const float* cs = c3.data() + size_t(s) * kHeadDim;
        const float* ss = s3.data() + size_t(s) * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d) {
            cd[d] = cs[d] * c_role[d] - ss[d] * s_role[d];
            sd[d] = ss[d] * c_role[d] + cs[d] * s_role[d];
        }
    }
}

}  // namespace

struct JoyAIDiT::Impl {
    BlasContext* blas = nullptr;
    std::vector<void*> owned_ptrs;

    Bf16LinearW img_in;
    Bf16LinearW time_lin1, time_lin2, time_proj;
    Bf16LinearW text_lin1, text_lin2;
    DoubleBlockW blocks[kDepth];
    Bf16LinearW proj_out;

    std::unordered_map<int, std::unique_ptr<KvChunk>> kv_cache;

    // Reusable dynamic workspace buffers (monotonic grow, zero per-step malloc)
    struct DynBuf {
        void* ptr = nullptr;
        size_t cap = 0;
        void free_buf() { if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; } }
        ~DynBuf() { free_buf(); }
        template <typename T>
        T* ensure(size_t count) {
            size_t bytes = count * sizeof(T);
            if (bytes > cap || !ptr) {
                if (ptr) cudaFree(ptr);
                cuda_check(cudaMalloc(&ptr, bytes), "DitDynBuf cudaMalloc");
                cap = bytes;
            }
            return static_cast<T*>(ptr);
        }
    };

    DynBuf b_lat_t, b_img, b_txt, b_txt_tmp;
    DynBuf b_t256, b_temb1, b_temb2, b_vec, b_img_m, b_txt_m;
    DynBuf b_fp8_x, b_fp8_s, b_fp8_mlp_x, b_fp8_mlp_s;
    DynBuf b_img_qkv, b_txt_mod, b_txt_qkv, b_txt_mlp_h, b_txt_out;
    DynBuf b_q_attn, b_k_attn, b_v_attn, b_attn_out, b_lse;
    DynBuf b_vis_cos, b_vis_sin, b_cache_cos, b_cache_sin;
    DynBuf b_norm_out, b_proj_out;

    ~Impl() {
        kv_cache.clear();
        for (void* p : owned_ptrs) cudaFree(p);
    }

    template <typename T>
    T* track(T* p) {
        if (p) owned_ptrs.push_back(p);
        return p;
    }

    Bf16LinearW load_bf16(const SafetensorsFile& sf, const std::string& p) {
        Bf16LinearW w;
        w.w = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".weight", DType::BF16)));
        if (sf.has(p + ".bias")) {
            w.bias = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".bias", DType::BF16)));
        }
        return w;
    }

    Fp8LinearW load_fp8(const SafetensorsFile& sf, const std::string& p) {
        Fp8LinearW w;
        w.w = track(static_cast<__nv_fp8_e4m3*>(sf.upload_cuda_raw(p + ".weight")));
        w.scale = track(static_cast<float*>(sf.upload_cuda(p + ".weight_scale", DType::FP32)));
        if (sf.has(p + ".bias")) {
            w.bias = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".bias", DType::BF16)));
        }
        return w;
    }

    Int4LinearW load_int4(const SafetensorsFile& sf, const std::string& p) {
        Int4LinearW w;
        w.w = track(static_cast<uint8_t*>(sf.upload_cuda_raw(p + ".weight")));
        w.scale = track(static_cast<__half*>(sf.upload_cuda_raw(p + ".weight_scale")));
        if (sf.has(p + ".bias")) {
            w.bias = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".bias", DType::BF16)));
        }
        return w;
    }

    void run_txt_linear(const DoubleBlockW& blk, int which, const __nv_bfloat16* x, __nv_bfloat16* y, int M, int N, int K, cudaStream_t stream) {
        if (!blk.txt_is_fp8) {
            const Int4LinearW* lw = (which == 0) ? &blk.txt_qkv_i4 : (which == 1) ? &blk.txt_proj_i4 : (which == 2) ? &blk.txt_mlp_in_i4 : &blk.txt_mlp_out_i4;
            blas->int4_gemm_bf16(x, lw->w, lw->scale, lw->bias, y, M, N, K, stream);
        } else {
            const Fp8LinearW* lw = (which == 0) ? &blk.txt_qkv_f8 : (which == 1) ? &blk.txt_proj_f8 : (which == 2) ? &blk.txt_mlp_in_f8 : &blk.txt_mlp_out_f8;
            int M_pad = pad16(M);
            auto* xq = b_fp8_x.ensure<__nv_fp8_e4m3>(size_t(M_pad) * K);
            auto* xs = b_fp8_s.ensure<float>(M_pad);
            launch_per_token_quant_fp8(x, xq, xs, M, M_pad, K, stream);
            blas->fp8_gemm_rowcol_bf16(xq, xs, lw->w, lw->scale, lw->bias, y, M, M_pad, N, K, stream);
        }
    }
};

JoyAIDiT::JoyAIDiT() : impl_(new Impl()) {}
JoyAIDiT::~JoyAIDiT() { delete impl_; }

void JoyAIDiT::load(const std::string& safetensors_path, BlasContext* blas) {
    impl_->blas = blas;
    SafetensorsFile sf;
    if (!sf.open(safetensors_path)) {
        throw std::runtime_error("Cannot open JoyAI DiT safetensors: " + safetensors_path);
    }
    const bool txt_fp8 = (sf.metadata_value("txt_quant") == "fp8_e4m3_per_channel");

    impl_->img_in = impl_->load_bf16(sf, "img_in");
    impl_->time_lin1 = impl_->load_bf16(sf, "condition_embedder.time_embedder.linear_1");
    impl_->time_lin2 = impl_->load_bf16(sf, "condition_embedder.time_embedder.linear_2");
    impl_->time_proj = impl_->load_bf16(sf, "condition_embedder.time_proj");
    impl_->text_lin1 = impl_->load_bf16(sf, "condition_embedder.text_embedder.linear_1");
    impl_->text_lin2 = impl_->load_bf16(sf, "condition_embedder.text_embedder.linear_2");
    impl_->proj_out = impl_->load_bf16(sf, "proj_out");

    for (int i = 0; i < kDepth; ++i) {
        std::string p = "double_blocks." + std::to_string(i);
        auto& b = impl_->blocks[i];
        b.img_mod_table = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".img_mod.modulate_table", DType::BF16)));
        b.img_qkv = impl_->load_fp8(sf, p + ".img_attn_qkv");
        b.img_q_norm = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".img_attn_q_norm.weight", DType::BF16)));
        b.img_k_norm = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".img_attn_k_norm.weight", DType::BF16)));
        b.img_proj = impl_->load_fp8(sf, p + ".img_attn_proj");
        b.img_mlp_in = impl_->load_fp8(sf, p + ".img_mlp.net.0.proj");
        b.img_mlp_out = impl_->load_fp8(sf, p + ".img_mlp.net.2");

        b.txt_mod_table = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".txt_mod.modulate_table", DType::BF16)));
        b.txt_q_norm = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".txt_attn_q_norm.weight", DType::BF16)));
        b.txt_k_norm = impl_->track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".txt_attn_k_norm.weight", DType::BF16)));
        b.txt_is_fp8 = txt_fp8;
        if (!txt_fp8) {
            b.txt_qkv_i4 = impl_->load_int4(sf, p + ".txt_attn_qkv");
            b.txt_proj_i4 = impl_->load_int4(sf, p + ".txt_attn_proj");
            b.txt_mlp_in_i4 = impl_->load_int4(sf, p + ".txt_mlp.net.0.proj");
            b.txt_mlp_out_i4 = impl_->load_int4(sf, p + ".txt_mlp.net.2");
        } else {
            b.txt_qkv_f8 = impl_->load_fp8(sf, p + ".txt_attn_qkv");
            b.txt_proj_f8 = impl_->load_fp8(sf, p + ".txt_attn_proj");
            b.txt_mlp_in_f8 = impl_->load_fp8(sf, p + ".txt_mlp.net.0.proj");
            b.txt_mlp_out_f8 = impl_->load_fp8(sf, p + ".txt_mlp.net.2");
        }
    }
}

void JoyAIDiT::reset_kv_cache() {
    impl_->kv_cache.clear();
}

void JoyAIDiT::release_scratch() {
    impl_->b_lat_t.free_buf(); impl_->b_img.free_buf(); impl_->b_txt.free_buf(); impl_->b_txt_tmp.free_buf();
    impl_->b_t256.free_buf(); impl_->b_temb1.free_buf(); impl_->b_temb2.free_buf(); impl_->b_vec.free_buf();
    impl_->b_img_m.free_buf(); impl_->b_txt_m.free_buf();
    impl_->b_fp8_x.free_buf(); impl_->b_fp8_s.free_buf(); impl_->b_fp8_mlp_x.free_buf(); impl_->b_fp8_mlp_s.free_buf();
    impl_->b_img_qkv.free_buf(); impl_->b_txt_mod.free_buf(); impl_->b_txt_qkv.free_buf(); impl_->b_txt_mlp_h.free_buf();
    impl_->b_txt_out.free_buf(); impl_->b_q_attn.free_buf(); impl_->b_k_attn.free_buf(); impl_->b_v_attn.free_buf();
    impl_->b_attn_out.free_buf(); impl_->b_lse.free_buf();
    impl_->b_vis_cos.free_buf(); impl_->b_vis_sin.free_buf(); impl_->b_cache_cos.free_buf(); impl_->b_cache_sin.free_buf();
    impl_->b_norm_out.free_buf(); impl_->b_proj_out.free_buf();
}

void JoyAIDiT::evict_kv_cache(const std::set<int>& keep_ids) {
    for (auto it = impl_->kv_cache.begin(); it != impl_->kv_cache.end(); ) {
        if (keep_ids.find(it->first) == keep_ids.end()) {
            it = impl_->kv_cache.erase(it);
        } else {
            ++it;
        }
    }
}

void JoyAIDiT::forward(const DitForwardArgs& args, cudaStream_t stream) {
    const int T = args.T, H = args.H, W = args.W;
    const int S_cur = T * H * W;
    const bool has_ref = (args.ref_video_cthw != nullptr);
    const int S_img = has_ref ? (2 * S_cur) : S_cur;
    const int S_img_pad = pad16(S_img);
    const int S_txt = args.skip_text_stream ? 0 : args.S_txt;

    // 1. Patch embed (1x1x1 conv): [64, S_cur] -> transpose [S_cur, 64] -> GEMM [S_cur, 4096]
    auto* lat_t = impl_->b_lat_t.ensure<__nv_bfloat16>(size_t(S_cur) * kInCh);
    auto* img = impl_->b_img.ensure<__nv_bfloat16>(size_t(S_img) * kHidden);
    launch_transpose_2d_bf16(args.hidden_cthw, lat_t, kInCh, S_cur, stream);
    impl_->blas->bf16_gemm(lat_t, impl_->img_in.w, impl_->img_in.bias, img, S_cur, kHidden, kInCh, stream);
    if (has_ref) {
        launch_transpose_2d_bf16(args.ref_video_cthw, lat_t, kInCh, S_cur, stream);
        impl_->blas->bf16_gemm(lat_t, impl_->img_in.w, impl_->img_in.bias, img + size_t(S_cur) * kHidden, S_cur, kHidden, kInCh, stream);
    }

    // 2. Build 3D+Role RoPE on host and H2D
    std::vector<int> cur_t = args.current_temporal_ids;
    if (cur_t.empty()) {
        cur_t.resize(T);
        for (int i = 0; i < T; ++i) cur_t[i] = i;
    }
    std::vector<float> h_vis_cos(size_t(S_img) * kHeadDim), h_vis_sin(size_t(S_img) * kHeadDim);
    build_3d_rope_with_role(cur_t, H, W, args.is_extra_ref_image ? 2.0f : 0.0f, true, h_vis_cos, h_vis_sin, 0);
    if (has_ref) {
        build_3d_rope_with_role(cur_t, H, W, 1.0f, true, h_vis_cos, h_vis_sin, S_cur);
    }
    auto* d_vis_cos = impl_->b_vis_cos.ensure<float>(h_vis_cos.size());
    auto* d_vis_sin = impl_->b_vis_sin.ensure<float>(h_vis_sin.size());
    cuda_check(cudaMemcpyAsync(d_vis_cos, h_vis_cos.data(), h_vis_cos.size() * 4, cudaMemcpyHostToDevice, stream), "H2D vis_cos");
    cuda_check(cudaMemcpyAsync(d_vis_sin, h_vis_sin.data(), h_vis_sin.size() * 4, cudaMemcpyHostToDevice, stream), "H2D vis_sin");

    // 3. Cached K RoPE if needed
    float* d_cache_cos = nullptr;
    float* d_cache_sin = nullptr;
    if (args.kv_cache_pre_rope && !args.cached_temporal_ids.empty()) {
        const int S_ct = int(args.cached_temporal_ids.size()) * H * W;
        std::vector<float> h_cc(size_t(S_ct) * kHeadDim), h_cs(size_t(S_ct) * kHeadDim);
        build_3d_rope_with_role(args.cached_temporal_ids, H, W, 0.0f, false, h_cc, h_cs, 0);
        d_cache_cos = impl_->b_cache_cos.ensure<float>(h_cc.size());
        d_cache_sin = impl_->b_cache_sin.ensure<float>(h_cs.size());
        cuda_check(cudaMemcpyAsync(d_cache_cos, h_cc.data(), h_cc.size() * 4, cudaMemcpyHostToDevice, stream), "H2D cache_cos");
        cuda_check(cudaMemcpyAsync(d_cache_sin, h_cs.data(), h_cs.size() * 4, cudaMemcpyHostToDevice, stream), "H2D cache_sin");
    }

    // 4. Condition embedder (timestep + text)
    auto* t256 = impl_->b_t256.ensure<__nv_bfloat16>(256);
    auto* temb1 = impl_->b_temb1.ensure<__nv_bfloat16>(kHidden);
    auto* temb2 = impl_->b_temb2.ensure<__nv_bfloat16>(kHidden);
    auto* vec = impl_->b_vec.ensure<__nv_bfloat16>(6 * kHidden);
    launch_sinusoidal_t_emb(args.timestep, t256, stream);
    impl_->blas->bf16_gemm(t256, impl_->time_lin1.w, impl_->time_lin1.bias, temb1, 1, kHidden, 256, stream);
    launch_silu_inplace_bf16(temb1, kHidden, stream);
    impl_->blas->bf16_gemm(temb1, impl_->time_lin2.w, impl_->time_lin2.bias, temb2, 1, kHidden, kHidden, stream);
    launch_silu_inplace_bf16(temb2, kHidden, stream);
    impl_->blas->bf16_gemm(temb2, impl_->time_proj.w, impl_->time_proj.bias, vec, 1, 6 * kHidden, kHidden, stream);

    __nv_bfloat16* txt = nullptr;
    if (!args.skip_text_stream) {
        auto* txt_tmp = impl_->b_txt_tmp.ensure<__nv_bfloat16>(size_t(S_txt) * kHidden);
        txt = impl_->b_txt.ensure<__nv_bfloat16>(size_t(S_txt) * kHidden);
        impl_->blas->bf16_gemm(args.prompt_embeds, impl_->text_lin1.w, impl_->text_lin1.bias, txt_tmp, S_txt, kHidden, kHidden, stream);
        launch_gelu_tanh_inplace_bf16(txt_tmp, int64_t(S_txt) * kHidden, stream);
        impl_->blas->bf16_gemm(txt_tmp, impl_->text_lin2.w, impl_->text_lin2.bias, txt, S_txt, kHidden, kHidden, stream);
    }

    // 5. Compute total cached K/V length
    const bool do_read = (args.kv_mode == KvCacheMode::Reuse || args.kv_mode == KvCacheMode::ReuseStore) && !args.kv_selected_chunk_ids.empty();
    const bool do_write = (args.kv_mode == KvCacheMode::Store || args.kv_mode == KvCacheMode::ReuseStore);
    int S_cache = 0;
    if (do_read) {
        for (int cid : args.kv_selected_chunk_ids) {
            auto it = impl_->kv_cache.find(cid);
            if (it != impl_->kv_cache.end() && !it->second->layers.empty()) {
                S_cache += it->second->layers[0].seq_len;
            }
        }
    }
    const int S_q = S_img + S_txt;
    const int S_kv = S_cache + S_img + S_txt;

    // Pre-allocate destination KV chunk if storing
    KvChunk* write_chunk = nullptr;
    if (do_write) {
        auto& up = impl_->kv_cache[args.kv_chunk_id];
        if (!up) up = std::make_unique<KvChunk>();
        if (up->layers.size() != kDepth || (up->layers.size() == kDepth && up->layers[0].seq_len != S_img)) {
            up->free_all();
            up->layers.resize(kDepth);
            const size_t bytes = size_t(S_img) * kHidden * sizeof(__nv_bfloat16);
            for (int l = 0; l < kDepth; ++l) {
                cuda_check(cudaMalloc(&up->layers[l].k, bytes), "kv_cache k malloc");
                cuda_check(cudaMalloc(&up->layers[l].v, bytes), "kv_cache v malloc");
                up->layers[l].seq_len = S_img;
            }
        }
        for (int l = 0; l < kDepth; ++l) up->layers[l].pre_rope = args.kv_cache_pre_rope;
        write_chunk = up.get();
    }

    // Ensure layer workspaces
    auto* img_m = impl_->b_img_m.ensure<__nv_bfloat16>(6 * kHidden);
    auto* txt_m = impl_->b_txt_m.ensure<__nv_bfloat16>(6 * kHidden);
    auto* fp8_x = impl_->b_fp8_x.ensure<__nv_fp8_e4m3>(size_t(S_img_pad) * kHidden);
    auto* fp8_s = impl_->b_fp8_s.ensure<float>(S_img_pad);
    auto* fp8_mlp_x = impl_->b_fp8_mlp_x.ensure<__nv_fp8_e4m3>(size_t(S_img_pad) * kMlpHidden);
    auto* fp8_mlp_s = impl_->b_fp8_mlp_s.ensure<float>(S_img_pad);
    auto* img_qkv = impl_->b_img_qkv.ensure<__nv_bfloat16>(size_t(S_img) * 3 * kHidden);

    auto* q_attn = impl_->b_q_attn.ensure<__nv_bfloat16>(size_t(S_q) * kHidden);
    auto* k_attn = impl_->b_k_attn.ensure<__nv_bfloat16>(size_t(S_kv) * kHidden);
    auto* v_attn = impl_->b_v_attn.ensure<__nv_bfloat16>(size_t(S_kv) * kHidden);
    auto* attn_out = impl_->b_attn_out.ensure<__nv_bfloat16>(size_t(S_q) * kHidden);
    const int S_q_rnd = ((S_q + 127) / 128) * 128;
    auto* lse = impl_->b_lse.ensure<float>(size_t(kHeads) * S_q_rnd);

    __nv_bfloat16* txt_mod = nullptr;
    __nv_bfloat16* txt_qkv = nullptr;
    __nv_bfloat16* txt_mlp_h = nullptr;
    __nv_bfloat16* txt_out = nullptr;
    if (!args.skip_text_stream) {
        txt_mod = impl_->b_txt_mod.ensure<__nv_bfloat16>(size_t(S_txt) * kHidden);
        txt_qkv = impl_->b_txt_qkv.ensure<__nv_bfloat16>(size_t(S_txt) * 3 * kHidden);
        txt_mlp_h = impl_->b_txt_mlp_h.ensure<__nv_bfloat16>(size_t(S_txt) * kMlpHidden);
        txt_out = impl_->b_txt_out.ensure<__nv_bfloat16>(size_t(S_txt) * kHidden);
    }

    // 6. Run 40 DoubleStream blocks
    for (int l = 0; l < kDepth; ++l) {
        const auto& blk = impl_->blocks[l];

        // Image QKV
        launch_modulate_add_bf16(blk.img_mod_table, vec, img_m, kHidden, stream);
        const __nv_bfloat16* img_m1_sh = img_m + 0 * kHidden;
        const __nv_bfloat16* img_m1_sc = img_m + 1 * kHidden;
        const __nv_bfloat16* img_m1_g  = img_m + 2 * kHidden;
        const __nv_bfloat16* img_m2_sh = img_m + 3 * kHidden;
        const __nv_bfloat16* img_m2_sc = img_m + 4 * kHidden;
        const __nv_bfloat16* img_m2_g  = img_m + 5 * kHidden;

        launch_fused_ln_mod_to_fp8(img, img_m1_sh, img_m1_sc, fp8_x, fp8_s, S_img, S_img_pad, kHidden, kNormEps, stream);
        impl_->blas->fp8_gemm_rowcol_bf16(
            fp8_x, fp8_s, blk.img_qkv.w, blk.img_qkv.scale, blk.img_qkv.bias,
            img_qkv, S_img, S_img_pad, 3 * kHidden, kHidden, stream);

        // Fill cached K/V prefix in k_attn[0..S_cache-1], v_attn[0..S_cache-1]
        if (do_read && S_cache > 0) {
            int dst_off = 0;
            int rope_off = 0;
            for (int cid : args.kv_selected_chunk_ids) {
                auto it = impl_->kv_cache.find(cid);
                if (it == impl_->kv_cache.end() || int(it->second->layers.size()) <= l) continue;
                const auto& entry = it->second->layers[l];
                const int seg = entry.seq_len;
                __nv_bfloat16* kd = k_attn + size_t(dst_off) * kHidden;
                __nv_bfloat16* vd = v_attn + size_t(dst_off) * kHidden;
                if (entry.pre_rope && d_cache_cos != nullptr) {
                    launch_apply_rope3d_bf16(entry.k, d_cache_cos + size_t(rope_off) * kHeadDim,
                                             d_cache_sin + size_t(rope_off) * kHeadDim, kd, seg, kHeads, stream);
                    rope_off += seg;
                } else {
                    cuda_check(cudaMemcpyAsync(kd, entry.k, size_t(seg) * kHidden * 2, cudaMemcpyDeviceToDevice, stream), "copy cached k");
                }
                cuda_check(cudaMemcpyAsync(vd, entry.v, size_t(seg) * kHidden * 2, cudaMemcpyDeviceToDevice, stream), "copy cached v");
                dst_off += seg;
            }
        }

        __nv_bfloat16* kv_save_k = write_chunk ? write_chunk->layers[l].k : nullptr;
        __nv_bfloat16* kv_save_v = write_chunk ? write_chunk->layers[l].v : nullptr;
        launch_fused_split_qkv_rmsnorm_rope3d(
            img_qkv, blk.img_q_norm, blk.img_k_norm, d_vis_cos, d_vis_sin,
            q_attn,
            k_attn + size_t(S_cache) * kHidden,
            v_attn + size_t(S_cache) * kHidden,
            kv_save_k, kv_save_v, args.kv_cache_pre_rope,
            S_img, kHeads, kNormEps, stream);

        // Text QKV (if active)
        const __nv_bfloat16* txt_m1_g = nullptr;
        const __nv_bfloat16* txt_m2_sh = nullptr;
        const __nv_bfloat16* txt_m2_sc = nullptr;
        const __nv_bfloat16* txt_m2_g = nullptr;
        if (!args.skip_text_stream) {
            launch_modulate_add_bf16(blk.txt_mod_table, vec, txt_m, kHidden, stream);
            const __nv_bfloat16* txt_m1_sh = txt_m + 0 * kHidden;
            const __nv_bfloat16* txt_m1_sc = txt_m + 1 * kHidden;
            txt_m1_g  = txt_m + 2 * kHidden;
            txt_m2_sh = txt_m + 3 * kHidden;
            txt_m2_sc = txt_m + 4 * kHidden;
            txt_m2_g  = txt_m + 5 * kHidden;

            launch_fused_ln_mod_bf16(txt, txt_m1_sh, txt_m1_sc, txt_mod, S_txt, kHidden, kNormEps, stream);
            impl_->run_txt_linear(blk, 0, txt_mod, txt_qkv, S_txt, 3 * kHidden, kHidden, stream);
            launch_fused_split_qkv_rmsnorm_txt(
                txt_qkv, blk.txt_q_norm, blk.txt_k_norm,
                q_attn + size_t(S_img) * kHidden,
                k_attn + size_t(S_cache + S_img) * kHidden,
                v_attn + size_t(S_cache + S_img) * kHidden,
                S_txt, kHeads, kNormEps, stream);
        }

        // FlashAttention-2 (non-causal, head_dim=128)
        launch_flash_attn_bf16_shd(q_attn, k_attn, v_attn, attn_out, lse, S_q, S_kv, kHeads, kHeads, false, stream);

        // Image output proj (fused residual+gate) + Image MLP (fused GELU->FP8 + fused residual+gate)
        launch_per_token_quant_fp8(attn_out, fp8_x, fp8_s, S_img, S_img_pad, kHidden, stream);
        impl_->blas->fp8_gemm_rowcol_add_gate_bf16(
            fp8_x, fp8_s, blk.img_proj.w, blk.img_proj.scale, blk.img_proj.bias,
            img_m1_g, img, S_img, S_img_pad, kHidden, kHidden, stream);

        launch_fused_ln_mod_to_fp8(img, img_m2_sh, img_m2_sc, fp8_x, fp8_s, S_img, S_img_pad, kHidden, kNormEps, stream);
        impl_->blas->fp8_gemm_rowcol_gelu_to_fp8(
            fp8_x, fp8_s, blk.img_mlp_in.w, blk.img_mlp_in.scale, blk.img_mlp_in.bias,
            fp8_mlp_x, fp8_mlp_s, S_img, S_img_pad, kMlpHidden, kHidden, stream);
        impl_->blas->fp8_gemm_rowcol_add_gate_bf16(
            fp8_mlp_x, fp8_mlp_s, blk.img_mlp_out.w, blk.img_mlp_out.scale, blk.img_mlp_out.bias,
            img_m2_g, img, S_img, S_img_pad, kHidden, kMlpHidden, stream);

        // Text output proj + Text MLP
        if (!args.skip_text_stream) {
            impl_->run_txt_linear(blk, 1, attn_out + size_t(S_img) * kHidden, txt_out, S_txt, kHidden, kHidden, stream);
            launch_fused_add_gate_bf16(txt, txt_out, txt_m1_g, S_txt, kHidden, stream);

            launch_fused_ln_mod_bf16(txt, txt_m2_sh, txt_m2_sc, txt_mod, S_txt, kHidden, kNormEps, stream);
            impl_->run_txt_linear(blk, 2, txt_mod, txt_mlp_h, S_txt, kMlpHidden, kHidden, stream);
            launch_gelu_tanh_inplace_bf16(txt_mlp_h, int64_t(S_txt) * kMlpHidden, stream);
            impl_->run_txt_linear(blk, 3, txt_mlp_h, txt_out, S_txt, kHidden, kMlpHidden, stream);
            launch_fused_add_gate_bf16(txt, txt_out, txt_m2_g, S_txt, kHidden, stream);
        }
    }

    // 7. Final LayerNorm(no-affine) + proj_out on target tokens [0..S_cur-1] -> transpose to [64, S_cur]
    auto* norm_out = impl_->b_norm_out.ensure<__nv_bfloat16>(size_t(S_cur) * kHidden);
    auto* pout = impl_->b_proj_out.ensure<__nv_bfloat16>(size_t(S_cur) * kOutCh);
    launch_layernorm_noaffine_bf16(img, norm_out, S_cur, kHidden, kNormEps, stream);
    impl_->blas->bf16_gemm(norm_out, impl_->proj_out.w, impl_->proj_out.bias, pout, S_cur, kOutCh, kHidden, stream);
    launch_transpose_2d_bf16(pout, args.out_cthw, S_cur, kOutCh, stream);
}

}  // namespace joyai
