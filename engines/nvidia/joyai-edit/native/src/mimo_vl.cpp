#include "mimo_vl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace joyai {

namespace {

constexpr int kVisDepth = 32;
constexpr int kVisHidden = 1280;
constexpr int kVisInter = 3456;
constexpr int kVisHeads = 16;
constexpr int kVisHeadDim = 80;
constexpr int kVisPatch = 14;
constexpr int kVisMerge = 2;
constexpr int kVisWindow = 112;
constexpr float kVisEps = 1e-6f;

constexpr int kLlmDepth = 36;
constexpr int kLlmHidden = 4096;
constexpr int kLlmInter = 11008;
constexpr int kLlmHeads = 32;
constexpr int kLlmKvHeads = 8;
constexpr int kLlmHeadDim = 128;
constexpr int kVocabSize = 151680;
constexpr float kLlmEps = 1e-5f;
constexpr float kLlmRopeTheta = 640000.0f;

constexpr int32_t kTokImagePad = 151655;
constexpr int32_t kTokImEnd = 151645;
constexpr int32_t kTokEos = 151643;

constexpr float kImgMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kImgStd[3]  = {0.26862954f, 0.26130258f, 0.27577711f};

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

inline void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + " cublasStatus=" + std::to_string(int(st)));
}

int count_words(const std::string& s) {
    std::istringstream iss(s);
    std::string w;
    int c = 0;
    while (iss >> w) ++c;
    return c;
}

// Exact PIL Image.BILINEAR / Qwen2VL smart_resize on CPU (tiny <=512x512 image, <1ms)
std::vector<uint8_t> resize_rgb_bilinear(const RgbImageView& src, int dst_w, int dst_h) {
    std::vector<uint8_t> out(size_t(dst_h) * dst_w * 3);
    const float sx = float(src.width) / float(dst_w);
    const float sy = float(src.height) / float(dst_h);
    for (int y = 0; y < dst_h; ++y) {
        float fy = (float(y) + 0.5f) * sy - 0.5f;
        fy = std::clamp(fy, 0.0f, float(src.height - 1));
        int y0 = int(std::floor(fy)), y1 = std::min(y0 + 1, src.height - 1);
        float wy = fy - float(y0);
        for (int x = 0; x < dst_w; ++x) {
            float fx = (float(x) + 0.5f) * sx - 0.5f;
            fx = std::clamp(fx, 0.0f, float(src.width - 1));
            int x0 = int(std::floor(fx)), x1 = std::min(x0 + 1, src.width - 1);
            float wx = fx - float(x0);
            for (int c = 0; c < 3; ++c) {
                float v00 = src.data[(y0 * src.width + x0) * 3 + c];
                float v01 = src.data[(y0 * src.width + x1) * 3 + c];
                float v10 = src.data[(y1 * src.width + x0) * 3 + c];
                float v11 = src.data[(y1 * src.width + x1) * 3 + c];
                float v = (v00 + (v01 - v00) * wx) * (1.0f - wy) + (v10 + (v11 - v10) * wx) * wy;
                out[(y * dst_w + x) * 3 + c] = static_cast<uint8_t>(std::clamp(int(std::lrint(v)), 0, 255));
            }
        }
    }
    return out;
}

std::pair<int, int> qwen2_smart_resize(int h, int w, int factor = 28, int min_px = 3136, int max_px = 12845056) {
    int h_bar = int(std::lrint(double(h) / factor)) * factor;
    int w_bar = int(std::lrint(double(w) / factor)) * factor;
    if (h_bar * w_bar > max_px) {
        double beta = std::sqrt(double(h) * w / max_px);
        h_bar = std::max(factor, int(std::floor(h / beta / factor)) * factor);
        w_bar = std::max(factor, int(std::floor(w / beta / factor)) * factor);
    } else if (h_bar * w_bar < min_px) {
        double beta = std::sqrt(double(min_px) / (double(h) * w));
        h_bar = int(std::ceil(h * beta / factor)) * factor;
        w_bar = int(std::ceil(w * beta / factor)) * factor;
    }
    return {h_bar, w_bar};
}

struct PreparedImage {
    int grid_t = 1, grid_h = 0, grid_w = 0;
    std::vector<__nv_bfloat16> patches;  // [grid_h * grid_w, 1176]
};

// Exact PIL Image.BICUBIC (Keys cubic a=-0.5) resize for Qwen2VL smart_resize parity
float bicubic_weight(float x) {
    x = std::fabs(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

std::vector<uint8_t> resize_rgb_bicubic(const RgbImageView& src, int dst_w, int dst_h) {
    std::vector<uint8_t> out(size_t(dst_h) * dst_w * 3);
    const float sx = float(src.width) / float(dst_w);
    const float sy = float(src.height) / float(dst_h);
    const float sup_x = std::max(1.0f, sx);
    const float sup_y = std::max(1.0f, sy);
    const float inv_sx = 1.0f / sup_x;
    const float inv_sy = 1.0f / sup_y;
    const int rad_x = int(std::ceil(2.0f * sup_x));
    const int rad_y = int(std::ceil(2.0f * sup_y));

    // Separable horizontal -> vertical bicubic
    std::vector<float> tmp(size_t(src.height) * dst_w * 3, 0.0f);
    for (int x = 0; x < dst_w; ++x) {
        float cx = (float(x) + 0.5f) * sx - 0.5f;
        int x0 = std::max(0, int(std::floor(cx)) - rad_x);
        int x1 = std::min(src.width - 1, int(std::ceil(cx)) + rad_x);
        std::vector<float> wx(size_t(x1 - x0 + 1));
        float wsum = 0.0f;
        for (int ix = x0; ix <= x1; ++ix) {
            float w = bicubic_weight((float(ix) - cx) * inv_sx);
            wx[size_t(ix - x0)] = w;
            wsum += w;
        }
        float inv_sum = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;
        for (int y = 0; y < src.height; ++y) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
            for (int ix = x0; ix <= x1; ++ix) {
                float w = wx[size_t(ix - x0)] * inv_sum;
                const uint8_t* p = src.data + (size_t(y) * src.width + ix) * 3;
                c0 += float(p[0]) * w;
                c1 += float(p[1]) * w;
                c2 += float(p[2]) * w;
            }
            float* d = tmp.data() + (size_t(y) * dst_w + x) * 3;
            d[0] = c0; d[1] = c1; d[2] = c2;
        }
    }
    for (int y = 0; y < dst_h; ++y) {
        float cy = (float(y) + 0.5f) * sy - 0.5f;
        int y0 = std::max(0, int(std::floor(cy)) - rad_y);
        int y1 = std::min(src.height - 1, int(std::ceil(cy)) + rad_y);
        std::vector<float> wy(size_t(y1 - y0 + 1));
        float wsum = 0.0f;
        for (int iy = y0; iy <= y1; ++iy) {
            float w = bicubic_weight((float(iy) - cy) * inv_sy);
            wy[size_t(iy - y0)] = w;
            wsum += w;
        }
        float inv_sum = (wsum > 1e-8f) ? (1.0f / wsum) : 1.0f;
        for (int x = 0; x < dst_w; ++x) {
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
            for (int iy = y0; iy <= y1; ++iy) {
                float w = wy[size_t(iy - y0)] * inv_sum;
                const float* p = tmp.data() + (size_t(iy) * dst_w + x) * 3;
                c0 += p[0] * w;
                c1 += p[1] * w;
                c2 += p[2] * w;
            }
            uint8_t* d = out.data() + (size_t(y) * dst_w + x) * 3;
            d[0] = static_cast<uint8_t>(std::clamp(int(std::lrint(c0)), 0, 255));
            d[1] = static_cast<uint8_t>(std::clamp(int(std::lrint(c1)), 0, 255));
            d[2] = static_cast<uint8_t>(std::clamp(int(std::lrint(c2)), 0, 255));
        }
    }
    return out;
}

PreparedImage prepare_image_for_vit(const RgbImageView& img, int area_side) {
    // 1. Area resize (matching joyai_edit_generate.py:184-188: target_area = area_side^2)
    double scale = std::sqrt(double(area_side) * area_side / std::max(1, img.width * img.height));
    int rh = std::max(1, int(std::lrint(img.height * scale)));
    int rw = std::max(1, int(std::lrint(img.width * scale)));
    auto mid = resize_rgb_bilinear(img, rw, rh);
    auto [sh, sw] = qwen2_smart_resize(rh, rw);
    RgbImageView mid_view{mid.data(), rw, rh};
    auto rgb = (sw == rw && sh == rh) ? std::move(mid) : resize_rgb_bicubic(mid_view, sw, sh);

    PreparedImage out;
    out.grid_t = 1;
    out.grid_h = sh / kVisPatch;
    out.grid_w = sw / kVisPatch;
    const int n_patches = out.grid_h * out.grid_w;
    out.patches.resize(size_t(n_patches) * 1176);

    // Exact Qwen2VLImageProcessor patch ordering:
    // (by, bx, dy, dx) for merged 2x2 blocks, each patch [C=3, t=2 (duplicated), py=14, px=14]
    int p_idx = 0;
    for (int by = 0; by < out.grid_h / kVisMerge; ++by) {
        for (int bx = 0; bx < out.grid_w / kVisMerge; ++bx) {
            for (int dy = 0; dy < kVisMerge; ++dy) {
                for (int dx = 0; dx < kVisMerge; ++dx, ++p_idx) {
                    const int gy = by * kVisMerge + dy;
                    const int gx = bx * kVisMerge + dx;
                    __nv_bfloat16* dst = out.patches.data() + size_t(p_idx) * 1176;
                    int feat = 0;
                    for (int c = 0; c < 3; ++c) {
                        for (int t = 0; t < 2; ++t) {
                            for (int py = 0; py < kVisPatch; ++py) {
                                for (int px = 0; px < kVisPatch; ++px) {
                                    int y = gy * kVisPatch + py;
                                    int x = gx * kVisPatch + px;
                                    float v = (float(rgb[(y * sw + x) * 3 + c]) / 255.0f - kImgMean[c]) / kImgStd[c];
                                    dst[feat++] = __float2bfloat16(v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

struct Bf16Lin {
    __nv_bfloat16* w = nullptr;
    __nv_bfloat16* b = nullptr;
};

struct Int4Lin {
    uint8_t* w = nullptr;
    __half* s = nullptr;
    __nv_bfloat16* b = nullptr;
};

struct Fp8Lin {
    __nv_fp8_e4m3* w = nullptr;
    float* s = nullptr;
    __nv_bfloat16* b = nullptr;
};

struct VisBlockW {
    __nv_bfloat16* norm1 = nullptr;
    __nv_bfloat16* norm2 = nullptr;
    Bf16Lin qkv, proj, gate, up, down;
};

struct LlmLayerW {
    __nv_bfloat16* norm1 = nullptr;
    __nv_bfloat16* norm2 = nullptr;
    bool is_fp8 = false;
    Int4Lin q, k, v, o, gate, up, down;
    Fp8Lin q_f8, k_f8, v_f8, o_f8, gate_f8, up_f8, down_f8;
};

}  // namespace

struct MimoVLEncoder::Impl {
    BlasContext* blas = nullptr;
    Qwen2Tokenizer tok;
    SafetensorsFile sf;
    bool loaded = false;
    std::vector<void*> owned_ptrs;

    // CPU-mmap pointer to model.embed_tokens.weight [151680, 4096] BF16 (0 MiB VRAM!)
    const __nv_bfloat16* embed_tokens_cpu = nullptr;

    // Vision tower weights (BF16 on GPU)
    __nv_bfloat16* patch_embed_w = nullptr;  // [1280, 1176]
    VisBlockW vis_blocks[kVisDepth];
    __nv_bfloat16* merger_ln_q = nullptr;
    Bf16Lin merger_mlp0, merger_mlp2;

    // LLM weights (FP8 or INT4 g128 on GPU)
    bool llm_is_fp8 = false;
    LlmLayerW llm_layers[kLlmDepth];
    __nv_bfloat16* llm_norm = nullptr;
    Int4Lin lm_head;
    Fp8Lin lm_head_f8;

    // Reusable FP8 activation quant scratch for LLM
    __nv_fp8_e4m3* fp8_act_buf = nullptr;
    float* fp8_scale_buf = nullptr;
    size_t fp8_act_cap = 0;
    size_t fp8_scale_cap = 0;

    ~Impl() { unload(); }

    void unload() {
        for (void* p : owned_ptrs) cudaFree(p);
        owned_ptrs.clear();
        if (fp8_act_buf) { cudaFree(fp8_act_buf); fp8_act_buf = nullptr; fp8_act_cap = 0; }
        if (fp8_scale_buf) { cudaFree(fp8_scale_buf); fp8_scale_buf = nullptr; fp8_scale_cap = 0; }
        sf.close();
        embed_tokens_cpu = nullptr;
        loaded = false;
    }

    Fp8Lin load_fp8(const std::string& p) {
        Fp8Lin l;
        l.w = track(static_cast<__nv_fp8_e4m3*>(sf.upload_cuda_raw(p + ".weight")));
        l.s = track(static_cast<float*>(sf.upload_cuda(p + ".weight_scale", DType::FP32)));
        if (sf.has(p + ".bias")) l.b = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".bias", DType::BF16)));
        return l;
    }

    void run_llm_lin(const Int4Lin& i4, const Fp8Lin& f8, const __nv_bfloat16* x, __nv_bfloat16* y, int M, int N, int K, cudaStream_t stream) {
        if (!llm_is_fp8) {
            blas->int4_gemm_bf16(x, i4.w, i4.s, i4.b, y, M, N, K, stream);
            return;
        }
        const int M_pad = ((M + 15) / 16) * 16;
        const size_t need_a = size_t(M_pad) * K;
        if (need_a > fp8_act_cap || !fp8_act_buf) {
            if (fp8_act_buf) cudaFree(fp8_act_buf);
            cuda_check(cudaMalloc(&fp8_act_buf, need_a), "mimo fp8_act");
            fp8_act_cap = need_a;
        }
        if (size_t(M_pad) > fp8_scale_cap || !fp8_scale_buf) {
            if (fp8_scale_buf) cudaFree(fp8_scale_buf);
            cuda_check(cudaMalloc(&fp8_scale_buf, size_t(M_pad) * 4), "mimo fp8_scale");
            fp8_scale_cap = size_t(M_pad);
        }
        launch_per_token_quant_fp8(x, fp8_act_buf, fp8_scale_buf, M, M_pad, K, stream);
        blas->fp8_gemm_rowcol_bf16(fp8_act_buf, fp8_scale_buf, f8.w, f8.s, f8.b, y, M, M_pad, N, K, stream);
    }

    template <typename T>
    T* track(T* p) {
        if (p) owned_ptrs.push_back(p);
        return p;
    }

    Bf16Lin load_bf16(const std::string& p) {
        Bf16Lin l;
        l.w = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".weight", DType::BF16)));
        if (sf.has(p + ".bias")) l.b = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".bias", DType::BF16)));
        return l;
    }

    Int4Lin load_int4(const std::string& p) {
        Int4Lin l;
        l.w = track(static_cast<uint8_t*>(sf.upload_cuda_raw(p + ".weight")));
        l.s = track(static_cast<__half*>(sf.upload_cuda_raw(p + ".weight_scale")));
        if (sf.has(p + ".bias")) l.b = track(static_cast<__nv_bfloat16*>(sf.upload_cuda(p + ".bias", DType::BF16)));
        return l;
    }

    // Run Vision Tower over one or more prepared images -> returns concatenated merged embeddings [N_vis_tok, 4096] on GPU (caller frees)
    __nv_bfloat16* run_vision(const std::vector<PreparedImage>& imgs, int& out_vis_tokens, cudaStream_t stream) {
        int total_patches = 0;
        for (const auto& im : imgs) total_patches += im.grid_h * im.grid_w;
        const int total_merged = total_patches / 4;
        out_vis_tokens = total_merged;

        // 1. Build window_index, cu_window_seqlens, cu_full_seqlens, and 2D Vision RoPE on CPU
        const int vit_merger_win = kVisWindow / kVisMerge / kVisPatch;  // 112/2/14 = 4
        std::vector<int> window_index;
        std::vector<int> cu_win_seqlens = {0};
        std::vector<int> cu_full_seqlens = {0};
        int win_id_base = 0;

        // Also build pre-window 2D pos_ids (h, w) for each patch
        std::vector<int> pos_h, pos_w;
        pos_h.reserve(total_patches);
        pos_w.reserve(total_patches);

        for (const auto& im : imgs) {
            const int gh = im.grid_h, gw = im.grid_w;
            const int lgh = gh / kVisMerge, lgw = gw / kVisMerge;
            for (int by = 0; by < lgh; ++by)
                for (int bx = 0; bx < lgw; ++bx)
                    for (int dy = 0; dy < kVisMerge; ++dy)
                        for (int dx = 0; dx < kVisMerge; ++dx) {
                            pos_h.push_back(by * kVisMerge + dy);
                            pos_w.push_back(bx * kVisMerge + dx);
                        }
            cu_full_seqlens.push_back(cu_full_seqlens.back() + gh * gw);

            const int pad_h = vit_merger_win - (lgh % vit_merger_win);
            const int pad_w = vit_merger_win - (lgw % vit_merger_win);
            const int nwh = (lgh + pad_h) / vit_merger_win;
            const int nww = (lgw + pad_w) / vit_merger_win;
            for (int wy = 0; wy < nwh; ++wy) {
                for (int wx = 0; wx < nww; ++wx) {
                    int cnt = 0;
                    for (int iy = 0; iy < vit_merger_win; ++iy) {
                        for (int ix = 0; ix < vit_merger_win; ++ix) {
                            int r = wy * vit_merger_win + iy;
                            int c = wx * vit_merger_win + ix;
                            if (r < lgh && c < lgw) {
                                window_index.push_back(win_id_base + r * lgw + c);
                                ++cnt;
                            }
                        }
                    }
                    if (cnt > 0) {
                        cu_win_seqlens.push_back(cu_win_seqlens.back() + cnt * 4);
                    }
                }
            }
            win_id_base += lgh * lgw;
        }

        // Reorder patches according to window_index right on CPU (super fast & clean!)
        std::vector<__nv_bfloat16> all_patches(size_t(total_patches) * 1176);
        {
            size_t off = 0;
            for (const auto& im : imgs) {
                std::memcpy(all_patches.data() + off, im.patches.data(), im.patches.size() * 2);
                off += im.patches.size();
            }
        }
        std::vector<__nv_bfloat16> reordered_patches(size_t(total_patches) * 1176);
        std::vector<float> h_cos(size_t(total_patches) * 40), h_sin(size_t(total_patches) * 40);
        float inv_f[20];
        for (int i = 0; i < 20; ++i) inv_f[i] = 1.0f / std::pow(10000.0f, float(2 * i) / 40.0f);

        for (int m = 0; m < total_merged; ++m) {
            int src_m = window_index[m];
            std::memcpy(reordered_patches.data() + size_t(m) * 4 * 1176,
                        all_patches.data() + size_t(src_m) * 4 * 1176,
                        4 * 1176 * sizeof(__nv_bfloat16));
            for (int u = 0; u < 4; ++u) {
                int dst_p = m * 4 + u;
                int src_p = src_m * 4 + u;
                float ph = float(pos_h[src_p]);
                float pw = float(pos_w[src_p]);
                for (int i = 0; i < 20; ++i) {
                    h_cos[size_t(dst_p) * 40 + i]      = std::cos(ph * inv_f[i]);
                    h_sin[size_t(dst_p) * 40 + i]      = std::sin(ph * inv_f[i]);
                    h_cos[size_t(dst_p) * 40 + 20 + i] = std::cos(pw * inv_f[i]);
                    h_sin[size_t(dst_p) * 40 + 20 + i] = std::sin(pw * inv_f[i]);
                }
            }
        }

        // Upload patches + cos/sin
        __nv_bfloat16 *d_patches, *d_h, *d_norm, *d_qkv, *d_q, *d_k, *d_v, *d_attn, *d_proj, *d_gate, *d_up, *d_swi, *d_down;
        float *d_cos, *d_sin, *d_scores;
        __nv_bfloat16* d_probs;
        int max_seg = 0;
        for (size_t i = 0; i + 1 < cu_full_seqlens.size(); ++i) max_seg = std::max(max_seg, cu_full_seqlens[i + 1] - cu_full_seqlens[i]);

        cuda_check(cudaMalloc(&d_patches, reordered_patches.size() * 2), "vit patches");
        cuda_check(cudaMalloc(&d_h, size_t(total_patches) * kVisHidden * 2), "vit h");
        cuda_check(cudaMalloc(&d_norm, size_t(total_patches) * kVisHidden * 2), "vit norm");
        cuda_check(cudaMalloc(&d_qkv, size_t(total_patches) * 3 * kVisHidden * 2), "vit qkv");
        cuda_check(cudaMalloc(&d_q, size_t(total_patches) * kVisHidden * 2), "vit q");
        cuda_check(cudaMalloc(&d_k, size_t(total_patches) * kVisHidden * 2), "vit k");
        cuda_check(cudaMalloc(&d_v, size_t(total_patches) * kVisHidden * 2), "vit v");
        cuda_check(cudaMalloc(&d_attn, size_t(total_patches) * kVisHidden * 2), "vit attn");
        cuda_check(cudaMalloc(&d_proj, size_t(total_patches) * kVisHidden * 2), "vit proj");
        cuda_check(cudaMalloc(&d_gate, size_t(total_patches) * kVisInter * 2), "vit gate");
        cuda_check(cudaMalloc(&d_up, size_t(total_patches) * kVisInter * 2), "vit up");
        cuda_check(cudaMalloc(&d_swi, size_t(total_patches) * kVisInter * 2), "vit swi");
        cuda_check(cudaMalloc(&d_down, size_t(total_patches) * kVisHidden * 2), "vit down");
        cuda_check(cudaMalloc(&d_cos, h_cos.size() * 4), "vit cos");
        cuda_check(cudaMalloc(&d_sin, h_sin.size() * 4), "vit sin");
        cuda_check(cudaMalloc(&d_scores, size_t(kVisHeads) * max_seg * max_seg * 4), "vit scores");
        cuda_check(cudaMalloc(&d_probs, size_t(kVisHeads) * max_seg * max_seg * 2), "vit probs");

        cuda_check(cudaMemcpyAsync(d_patches, reordered_patches.data(), reordered_patches.size() * 2, cudaMemcpyHostToDevice, stream), "H2D patches");
        cuda_check(cudaMemcpyAsync(d_cos, h_cos.data(), h_cos.size() * 4, cudaMemcpyHostToDevice, stream), "H2D vit cos");
        cuda_check(cudaMemcpyAsync(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice, stream), "H2D vit sin");

        // Patch embed: [total_patches, 1176] @ [1280, 1176]^T
        blas->bf16_gemm(d_patches, patch_embed_w, nullptr, d_h, total_patches, kVisHidden, 1176, stream);

        // Helper buffers for [H, seg, D] attention
        __nv_bfloat16 *d_qh, *d_kh, *d_vh, *d_oh;
        cuda_check(cudaMalloc(&d_qh, size_t(kVisHeads) * max_seg * kVisHeadDim * 2), "vit qh");
        cuda_check(cudaMalloc(&d_kh, size_t(kVisHeads) * max_seg * kVisHeadDim * 2), "vit kh");
        cuda_check(cudaMalloc(&d_vh, size_t(kVisHeads) * max_seg * kVisHeadDim * 2), "vit vh");
        cuda_check(cudaMalloc(&d_oh, size_t(kVisHeads) * max_seg * kVisHeadDim * 2), "vit oh");

        // Run 32 Vision Transformer blocks
        const float alpha = 1.0f, beta = 0.0f;
        const float attn_scale = 1.0f / std::sqrt(float(kVisHeadDim));
        for (int l = 0; l < kVisDepth; ++l) {
            const auto& blk = vis_blocks[l];
            launch_rmsnorm_bf16(d_h, blk.norm1, d_norm, total_patches, kVisHidden, kVisEps, stream);
            blas->bf16_gemm(d_norm, blk.qkv.w, blk.qkv.b, d_qkv, total_patches, 3 * kVisHidden, kVisHidden, stream);

            // Split [S, 3, H*D] -> q, k, v [S, H*D] via strided 2D copy
            cuda_check(cudaMemcpy2DAsync(d_q, kVisHidden * 2, d_qkv, 3 * kVisHidden * 2, kVisHidden * 2, total_patches, cudaMemcpyDeviceToDevice, stream), "split q");
            cuda_check(cudaMemcpy2DAsync(d_k, kVisHidden * 2, d_qkv + kVisHidden, 3 * kVisHidden * 2, kVisHidden * 2, total_patches, cudaMemcpyDeviceToDevice, stream), "split k");
            cuda_check(cudaMemcpy2DAsync(d_v, kVisHidden * 2, d_qkv + 2 * kVisHidden, 3 * kVisHidden * 2, kVisHidden * 2, total_patches, cudaMemcpyDeviceToDevice, stream), "split v");

            // Apply 2D Vision RoPE (half-split D=80)
            launch_qwen_mrope_bf16(d_q, d_k, d_cos, d_sin, total_patches, kVisHeads, kVisHeads, kVisHeadDim, stream);

            const bool is_full = (l == 7 || l == 15 || l == 23 || l == 31);
            const auto& cu = is_full ? cu_full_seqlens : cu_win_seqlens;
            cublas_check(cublasSetStream(blas->cublas_handle(), stream), "vit cublas stream");

            for (size_t seg_i = 0; seg_i + 1 < cu.size(); ++seg_i) {
                const int st = cu[seg_i];
                const int len = cu[seg_i + 1] - st;
                if (len <= 0) continue;
                // Transpose [len, H, D] -> [H, len, D] per head using 2D D2D copies
                for (int hd = 0; hd < kVisHeads; ++hd) {
                    cudaMemcpy2DAsync(d_qh + size_t(hd) * len * kVisHeadDim, kVisHeadDim * 2,
                                      d_q + size_t(st) * kVisHidden + hd * kVisHeadDim, kVisHidden * 2,
                                      kVisHeadDim * 2, len, cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpy2DAsync(d_kh + size_t(hd) * len * kVisHeadDim, kVisHeadDim * 2,
                                      d_k + size_t(st) * kVisHidden + hd * kVisHeadDim, kVisHidden * 2,
                                      kVisHeadDim * 2, len, cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpy2DAsync(d_vh + size_t(hd) * len * kVisHeadDim, kVisHeadDim * 2,
                                      d_v + size_t(st) * kVisHidden + hd * kVisHeadDim, kVisHidden * 2,
                                      kVisHeadDim * 2, len, cudaMemcpyDeviceToDevice, stream);
                }
                // Strided batched Q @ K^T -> [H, len, len] FP32
                cublas_check(cublasGemmStridedBatchedEx(
                    blas->cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    len, len, kVisHeadDim, &alpha,
                    d_kh, CUDA_R_16BF, kVisHeadDim, int64_t(len) * kVisHeadDim,
                    d_qh, CUDA_R_16BF, kVisHeadDim, int64_t(len) * kVisHeadDim,
                    &beta,
                    d_scores, CUDA_R_32F, len, int64_t(len) * len,
                    kVisHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "vit qk");
                launch_softmax_f32_to_bf16(d_scores, d_probs, kVisHeads * len, len, attn_scale, stream);
                // Strided batched probs @ V -> [H, len, D] BF16
                cublas_check(cublasGemmStridedBatchedEx(
                    blas->cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                    kVisHeadDim, len, len, &alpha,
                    d_vh, CUDA_R_16BF, kVisHeadDim, int64_t(len) * kVisHeadDim,
                    d_probs, CUDA_R_16BF, len, int64_t(len) * len,
                    &beta,
                    d_oh, CUDA_R_16BF, kVisHeadDim, int64_t(len) * kVisHeadDim,
                    kVisHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "vit pv");
                // Copy [H, len, D] -> d_attn[st..st+len-1, H, D]
                for (int hd = 0; hd < kVisHeads; ++hd) {
                    cudaMemcpy2DAsync(d_attn + size_t(st) * kVisHidden + hd * kVisHeadDim, kVisHidden * 2,
                                      d_oh + size_t(hd) * len * kVisHeadDim, kVisHeadDim * 2,
                                      kVisHeadDim * 2, len, cudaMemcpyDeviceToDevice, stream);
                }
            }
            blas->bf16_gemm(d_attn, blk.proj.w, blk.proj.b, d_proj, total_patches, kVisHidden, kVisHidden, stream);
            launch_add_inplace_bf16(d_h, d_proj, int64_t(total_patches) * kVisHidden, stream);

            // SwiGLU MLP
            launch_rmsnorm_bf16(d_h, blk.norm2, d_norm, total_patches, kVisHidden, kVisEps, stream);
            blas->bf16_gemm(d_norm, blk.gate.w, blk.gate.b, d_gate, total_patches, kVisInter, kVisHidden, stream);
            blas->bf16_gemm(d_norm, blk.up.w, blk.up.b, d_up, total_patches, kVisInter, kVisHidden, stream);
            launch_swiglu_bf16(d_gate, d_up, d_swi, int64_t(total_patches) * kVisInter, stream);
            blas->bf16_gemm(d_swi, blk.down.w, blk.down.b, d_down, total_patches, kVisHidden, kVisInter, stream);
            launch_add_inplace_bf16(d_h, d_down, int64_t(total_patches) * kVisHidden, stream);
        }

        // PatchMerger: ln_q(1280) -> view [total_merged, 5120] -> mlp0(5120->5120) -> GELU -> mlp2(5120->4096)
        launch_rmsnorm_bf16(d_h, merger_ln_q, d_norm, total_patches, kVisHidden, kVisEps, stream);
        __nv_bfloat16 *d_m0, *d_m2, *d_vis_out;
        cuda_check(cudaMalloc(&d_m0, size_t(total_merged) * 5120 * 2), "vit m0");
        cuda_check(cudaMalloc(&d_m2, size_t(total_merged) * kLlmHidden * 2), "vit m2");
        cuda_check(cudaMalloc(&d_vis_out, size_t(total_merged) * kLlmHidden * 2), "vit out");
        blas->bf16_gemm(d_norm, merger_mlp0.w, merger_mlp0.b, d_m0, total_merged, 5120, 5120, stream);
        launch_gelu_tanh_inplace_bf16(d_m0, int64_t(total_merged) * 5120, stream);
        blas->bf16_gemm(d_m0, merger_mlp2.w, merger_mlp2.b, d_m2, total_merged, kLlmHidden, 5120, stream);

        // Un-reorder via reverse_indices = argsort(window_index)
        for (int m = 0; m < total_merged; ++m) {
            int orig_pos = window_index[m];
            cudaMemcpyAsync(d_vis_out + size_t(orig_pos) * kLlmHidden,
                            d_m2 + size_t(m) * kLlmHidden,
                            kLlmHidden * 2, cudaMemcpyDeviceToDevice, stream);
        }

        cudaFree(d_m2); cudaFree(d_m0);
        cudaFree(d_oh); cudaFree(d_vh); cudaFree(d_kh); cudaFree(d_qh);
        cudaFree(d_probs); cudaFree(d_scores); cudaFree(d_sin); cudaFree(d_cos);
        cudaFree(d_down); cudaFree(d_swi); cudaFree(d_up); cudaFree(d_gate);
        cudaFree(d_proj); cudaFree(d_attn); cudaFree(d_v); cudaFree(d_k); cudaFree(d_q);
        cudaFree(d_qkv); cudaFree(d_norm); cudaFree(d_h); cudaFree(d_patches);
        return d_vis_out;
    }

    // Build exact 3D M-RoPE cos/sin [S, 64] matching Qwen2_5_VLModel.get_rope_index + apply_multimodal_rotary_pos_emb
    void build_mrope_tables(
        const std::vector<int32_t>& input_ids,
        const std::vector<PreparedImage>& imgs,
        std::vector<float>& cos_out,
        std::vector<float>& sin_out,
        int& out_next_pos) {
        const int S = int(input_ids.size());
        std::vector<int> pos_t(S), pos_h(S), pos_w(S);
        int st = 0;
        int cur_max_plus1 = 0;
        size_t img_idx = 0;
        while (st < S) {
            if (img_idx < imgs.size() && input_ids[st] == kTokImagePad) {
                const int lgh = imgs[img_idx].grid_h / kVisMerge;
                const int lgw = imgs[img_idx].grid_w / kVisMerge;
                const int n_vis = lgh * lgw;
                for (int r = 0; r < lgh; ++r) {
                    for (int c = 0; c < lgw; ++c) {
                        int p = st + r * lgw + c;
                        pos_t[p] = cur_max_plus1;
                        pos_h[p] = cur_max_plus1 + r;
                        pos_w[p] = cur_max_plus1 + c;
                    }
                }
                cur_max_plus1 += std::max(lgh, lgw);
                st += n_vis;
                ++img_idx;
            } else {
                pos_t[st] = pos_h[st] = pos_w[st] = cur_max_plus1;
                ++cur_max_plus1;
                ++st;
            }
        }
        out_next_pos = cur_max_plus1;

        float inv_f[64];
        for (int d = 0; d < 64; ++d) {
            inv_f[d] = 1.0f / std::pow(kLlmRopeTheta, float(2 * d) / 128.0f);
        }
        cos_out.resize(size_t(S) * 64);
        sin_out.resize(size_t(S) * 64);
        for (int s = 0; s < S; ++s) {
            for (int d = 0; d < 64; ++d) {
                int p = (d < 16) ? pos_t[s] : (d < 40 ? pos_h[s] : pos_w[s]);
                float ang = float(p) * inv_f[d];
                cos_out[size_t(s) * 64 + d] = std::cos(ang);
                sin_out[size_t(s) * 64 + d] = std::sin(ang);
            }
        }
    }

    // Run 36-layer Qwen2.5 LLM prefill (and optionally return last hidden state [S, 4096] on GPU, or run greedy decode for PE)
    std::vector<__nv_bfloat16> run_llm_prefill_hidden(
        const std::vector<int32_t>& input_ids,
        const std::vector<PreparedImage>& imgs,
        const __nv_bfloat16* d_vis_embeds,
        int drop_idx,
        int max_seq_len,
        cudaStream_t stream) {
        const int S = int(input_ids.size());
        // 1. Gather token embeddings from CPU mmap -> upload to GPU
        std::vector<__nv_bfloat16> h_emb(size_t(S) * kLlmHidden);
        for (int s = 0; s < S; ++s) {
            std::memcpy(h_emb.data() + size_t(s) * kLlmHidden,
                        embed_tokens_cpu + size_t(input_ids[s]) * kLlmHidden,
                        kLlmHidden * sizeof(__nv_bfloat16));
        }

        __nv_bfloat16 *d_h, *d_norm, *d_q, *d_k, *d_v, *d_attn, *d_o, *d_gate, *d_up, *d_swi, *d_down;
        float *d_cos, *d_sin, *d_lse;
        const int S_rnd = ((S + 127) / 128) * 128;
        cuda_check(cudaMalloc(&d_h, size_t(S) * kLlmHidden * 2), "llm h");
        cuda_check(cudaMalloc(&d_norm, size_t(S) * kLlmHidden * 2), "llm norm");
        cuda_check(cudaMalloc(&d_q, size_t(S) * kLlmHidden * 2), "llm q");
        cuda_check(cudaMalloc(&d_k, size_t(S) * (kLlmKvHeads * kLlmHeadDim) * 2), "llm k");
        cuda_check(cudaMalloc(&d_v, size_t(S) * (kLlmKvHeads * kLlmHeadDim) * 2), "llm v");
        cuda_check(cudaMalloc(&d_attn, size_t(S) * kLlmHidden * 2), "llm attn");
        cuda_check(cudaMalloc(&d_o, size_t(S) * kLlmHidden * 2), "llm o");
        cuda_check(cudaMalloc(&d_gate, size_t(S) * kLlmInter * 2), "llm gate");
        cuda_check(cudaMalloc(&d_up, size_t(S) * kLlmInter * 2), "llm up");
        cuda_check(cudaMalloc(&d_swi, size_t(S) * kLlmInter * 2), "llm swi");
        cuda_check(cudaMalloc(&d_down, size_t(S) * kLlmHidden * 2), "llm down");
        cuda_check(cudaMalloc(&d_cos, size_t(S) * 64 * 4), "llm cos");
        cuda_check(cudaMalloc(&d_sin, size_t(S) * 64 * 4), "llm sin");
        cuda_check(cudaMalloc(&d_lse, size_t(kLlmHeads) * S_rnd * 4), "llm lse");

        cuda_check(cudaMemcpyAsync(d_h, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice, stream), "H2D emb");

        // Scatter vision embeddings into <|image_pad|> spans
        if (d_vis_embeds != nullptr) {
            int vis_cursor = 0;
            int s = 0;
            while (s < S) {
                if (input_ids[s] == kTokImagePad) {
                    int e = s;
                    while (e < S && input_ids[e] == kTokImagePad) ++e;
                    int span = e - s;
                    cudaMemcpyAsync(d_h + size_t(s) * kLlmHidden,
                                    d_vis_embeds + size_t(vis_cursor) * kLlmHidden,
                                    size_t(span) * kLlmHidden * 2, cudaMemcpyDeviceToDevice, stream);
                    vis_cursor += span;
                    s = e;
                } else {
                    ++s;
                }
            }
        }

        std::vector<float> h_cos, h_sin;
        int next_pos = 0;
        build_mrope_tables(input_ids, imgs, h_cos, h_sin, next_pos);
        cuda_check(cudaMemcpyAsync(d_cos, h_cos.data(), h_cos.size() * 4, cudaMemcpyHostToDevice, stream), "H2D mrope cos");
        cuda_check(cudaMemcpyAsync(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice, stream), "H2D mrope sin");

        for (int l = 0; l < kLlmDepth; ++l) {
            const auto& ly = llm_layers[l];
            launch_rmsnorm_bf16(d_h, ly.norm1, d_norm, S, kLlmHidden, kLlmEps, stream);
            run_llm_lin(ly.q, ly.q_f8, d_norm, d_q, S, kLlmHidden, kLlmHidden, stream);
            run_llm_lin(ly.k, ly.k_f8, d_norm, d_k, S, kLlmKvHeads * kLlmHeadDim, kLlmHidden, stream);
            run_llm_lin(ly.v, ly.v_f8, d_norm, d_v, S, kLlmKvHeads * kLlmHeadDim, kLlmHidden, stream);
            launch_qwen_mrope_bf16(d_q, d_k, d_cos, d_sin, S, kLlmHeads, kLlmKvHeads, kLlmHeadDim, stream);
            launch_flash_attn_bf16_shd(d_q, d_k, d_v, d_attn, d_lse, S, S, kLlmHeads, kLlmKvHeads, true, stream);
            run_llm_lin(ly.o, ly.o_f8, d_attn, d_o, S, kLlmHidden, kLlmHidden, stream);
            launch_add_inplace_bf16(d_h, d_o, int64_t(S) * kLlmHidden, stream);

            launch_rmsnorm_bf16(d_h, ly.norm2, d_norm, S, kLlmHidden, kLlmEps, stream);
            run_llm_lin(ly.gate, ly.gate_f8, d_norm, d_gate, S, kLlmInter, kLlmHidden, stream);
            run_llm_lin(ly.up, ly.up_f8, d_norm, d_up, S, kLlmInter, kLlmHidden, stream);
            launch_swiglu_bf16(d_gate, d_up, d_swi, int64_t(S) * kLlmInter, stream);
            run_llm_lin(ly.down, ly.down_f8, d_swi, d_down, S, kLlmHidden, kLlmInter, stream);
            launch_add_inplace_bf16(d_h, d_down, int64_t(S) * kLlmHidden, stream);
        }

        launch_rmsnorm_bf16(d_h, llm_norm, d_norm, S, kLlmHidden, kLlmEps, stream);

        int start = std::min(drop_idx, S);
        int keep = S - start;
        if (keep > max_seq_len) {
            start = S - max_seq_len;
            keep = max_seq_len;
        }
        std::vector<__nv_bfloat16> out_cpu(size_t(keep) * kLlmHidden);
        cuda_check(cudaMemcpyAsync(out_cpu.data(), d_norm + size_t(start) * kLlmHidden,
                                   out_cpu.size() * 2, cudaMemcpyDeviceToHost, stream), "D2H prompt_embeds");
        cuda_check(cudaStreamSynchronize(stream), "sync llm prefill");

        cudaFree(d_lse); cudaFree(d_sin); cudaFree(d_cos);
        cudaFree(d_down); cudaFree(d_swi); cudaFree(d_up); cudaFree(d_gate);
        cudaFree(d_o); cudaFree(d_attn); cudaFree(d_v); cudaFree(d_k); cudaFree(d_q);
        cudaFree(d_norm); cudaFree(d_h);
        return out_cpu;
    }

    // Greedy autoregressive generation for built-in Prompt Enhancer (PE) using INT4 KV-cached decode!
    std::string run_pe_generate(
        const std::string& user_prompt,
        const std::vector<RgbImageView>& pe_frames,
        cudaStream_t stream) {
        std::vector<PreparedImage> imgs;
        for (size_t i = 0; i < std::min<size_t>(3, pe_frames.size()); ++i) {
            imgs.push_back(prepare_image_for_vit(pe_frames[i], 384));
        }
        int vis_toks = 0;
        __nv_bfloat16* d_vis = run_vision(imgs, vis_toks, stream);

        std::string pe_text =
            "<|im_start|>system\n"
            "You write precise English instructions for video-to-video editing. "
            "Use the source frame to interpret the user's requested changes. "
            "Preserve the user's intent and explicit exceptions, and return only the final editing prompt.<|im_end|>\n"
            "<|im_start|>user\n";
        for (size_t i = 0; i < imgs.size(); ++i) {
            pe_text += "<|vision_start|>";
            int n_pad = (imgs[i].grid_h / kVisMerge) * (imgs[i].grid_w / kVisMerge);
            for (int k = 0; k < n_pad; ++k) pe_text += "<|image_pad|>";
            pe_text += "<|vision_end|>";
        }
        pe_text +=
            "User request: " + user_prompt + "\n"
            "The provided images are sampled SOURCE VIDEO FRAMES showing the video to edit across its shots.\n"
            "Return ONLY one cohesive English paragraph (55-105 words), starting directly with an action verb (e.g., Transform / Turn / Make / Dress / Remove). "
            "Never start with 'In the source frame'. No thinking tags, no labels, no lists, no preamble.\n"
            "Rules:\n"
            "- Inspect ALL provided frames carefully to ground every visible person, animal, outfit, accessory, and scene detail.\n"
            "- Never add extra people, animals, or objects that do not exist in the source video; strictly preserve the exact count and positions of all subjects.\n"
            "- For style/era/scene transformations (e.g. aristocratic castle style), explicitly specify period outfits, hairstyles, and architectural background details while preserving original faces, poses, and framing.\n"
            "- When adding colorful items (e.g. colorful hats), explicitly name varied colors (such as red, blue, green, purple, yellow) so another edit's color (such as hot pink sunglasses) does not bleed onto them, and keep hats small and perched on top of heads so faces and eyes remain completely visible.\n"
            "- For attribute/color edits on existing accessories (e.g. turning sunglasses hot pink), ONLY modify the specific subject(s) that visibly wear that accessory in the source frames; keep all other subjects' eyes bare and natural.\n"
            "- End with one brief clause preserving unedited motion, expressions, and camera framing.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n</think>\n";

        auto input_ids = tok.encode(pe_text);
        const int S0 = int(input_ids.size());
        const int max_new = 150;
        const int max_total = S0 + max_new;
        const int kv_dim = kLlmKvHeads * kLlmHeadDim;

        // Allocate KV cache [kLlmDepth][max_total, kv_dim]
        std::vector<__nv_bfloat16*> kv_k(kLlmDepth), kv_v(kLlmDepth);
        for (int l = 0; l < kLlmDepth; ++l) {
            cuda_check(cudaMalloc(&kv_k[l], size_t(max_total) * kv_dim * 2), "pe kv_k");
            cuda_check(cudaMalloc(&kv_v[l], size_t(max_total) * kv_dim * 2), "pe kv_v");
        }

        // Prefill
        std::vector<__nv_bfloat16> h_emb(size_t(S0) * kLlmHidden);
        for (int s = 0; s < S0; ++s) {
            std::memcpy(h_emb.data() + size_t(s) * kLlmHidden,
                        embed_tokens_cpu + size_t(input_ids[s]) * kLlmHidden, kLlmHidden * 2);
        }
        __nv_bfloat16 *d_h, *d_norm, *d_q, *d_attn, *d_o, *d_gate, *d_up, *d_swi, *d_down, *d_logits;
        float *d_cos, *d_sin, *d_lse;
        const int S_rnd = ((S0 + 127) / 128) * 128;
        cuda_check(cudaMalloc(&d_h, size_t(S0) * kLlmHidden * 2), "pe h");
        cuda_check(cudaMalloc(&d_norm, size_t(S0) * kLlmHidden * 2), "pe norm");
        cuda_check(cudaMalloc(&d_q, size_t(S0) * kLlmHidden * 2), "pe q");
        cuda_check(cudaMalloc(&d_attn, size_t(S0) * kLlmHidden * 2), "pe attn");
        cuda_check(cudaMalloc(&d_o, size_t(S0) * kLlmHidden * 2), "pe o");
        cuda_check(cudaMalloc(&d_gate, size_t(S0) * kLlmInter * 2), "pe gate");
        cuda_check(cudaMalloc(&d_up, size_t(S0) * kLlmInter * 2), "pe up");
        cuda_check(cudaMalloc(&d_swi, size_t(S0) * kLlmInter * 2), "pe swi");
        cuda_check(cudaMalloc(&d_down, size_t(S0) * kLlmHidden * 2), "pe down");
        cuda_check(cudaMalloc(&d_logits, size_t(kVocabSize) * 2), "pe logits");
        cuda_check(cudaMalloc(&d_cos, size_t(max_total) * 64 * 4), "pe cos");
        cuda_check(cudaMalloc(&d_sin, size_t(max_total) * 64 * 4), "pe sin");
        cuda_check(cudaMalloc(&d_lse, size_t(kLlmHeads) * S_rnd * 4), "pe lse");

        cuda_check(cudaMemcpyAsync(d_h, h_emb.data(), h_emb.size() * 2, cudaMemcpyHostToDevice, stream), "H2D pe emb");
        {
            int vis_cursor = 0, s = 0;
            while (s < S0) {
                if (input_ids[s] == kTokImagePad) {
                    int e = s;
                    while (e < S0 && input_ids[e] == kTokImagePad) ++e;
                    cudaMemcpyAsync(d_h + size_t(s) * kLlmHidden, d_vis + size_t(vis_cursor) * kLlmHidden,
                                    size_t(e - s) * kLlmHidden * 2, cudaMemcpyDeviceToDevice, stream);
                    vis_cursor += (e - s);
                    s = e;
                } else ++s;
            }
        }
        cudaFree(d_vis);

        std::vector<float> h_cos, h_sin;
        int next_pos = 0;
        build_mrope_tables(input_ids, imgs, h_cos, h_sin, next_pos);
        // Append 1D RoPE entries for decode positions next_pos .. next_pos + max_new - 1
        float inv_f[64];
        for (int d = 0; d < 64; ++d) inv_f[d] = 1.0f / std::pow(kLlmRopeTheta, float(2 * d) / 128.0f);
        h_cos.resize(size_t(max_total) * 64);
        h_sin.resize(size_t(max_total) * 64);
        for (int step = 0; step < max_new; ++step) {
            float p = float(next_pos + step);
            for (int d = 0; d < 64; ++d) {
                h_cos[size_t(S0 + step) * 64 + d] = std::cos(p * inv_f[d]);
                h_sin[size_t(S0 + step) * 64 + d] = std::sin(p * inv_f[d]);
            }
        }
        cuda_check(cudaMemcpyAsync(d_cos, h_cos.data(), h_cos.size() * 4, cudaMemcpyHostToDevice, stream), "H2D pe cos");
        cuda_check(cudaMemcpyAsync(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice, stream), "H2D pe sin");

        for (int l = 0; l < kLlmDepth; ++l) {
            const auto& ly = llm_layers[l];
            launch_rmsnorm_bf16(d_h, ly.norm1, d_norm, S0, kLlmHidden, kLlmEps, stream);
            run_llm_lin(ly.q, ly.q_f8, d_norm, d_q, S0, kLlmHidden, kLlmHidden, stream);
            run_llm_lin(ly.k, ly.k_f8, d_norm, kv_k[l], S0, kv_dim, kLlmHidden, stream);
            run_llm_lin(ly.v, ly.v_f8, d_norm, kv_v[l], S0, kv_dim, kLlmHidden, stream);
            launch_qwen_mrope_bf16(d_q, kv_k[l], d_cos, d_sin, S0, kLlmHeads, kLlmKvHeads, kLlmHeadDim, stream);
            launch_flash_attn_bf16_shd(d_q, kv_k[l], kv_v[l], d_attn, d_lse, S0, S0, kLlmHeads, kLlmKvHeads, true, stream);
            run_llm_lin(ly.o, ly.o_f8, d_attn, d_o, S0, kLlmHidden, kLlmHidden, stream);
            launch_add_inplace_bf16(d_h, d_o, int64_t(S0) * kLlmHidden, stream);

            launch_rmsnorm_bf16(d_h, ly.norm2, d_norm, S0, kLlmHidden, kLlmEps, stream);
            run_llm_lin(ly.gate, ly.gate_f8, d_norm, d_gate, S0, kLlmInter, kLlmHidden, stream);
            run_llm_lin(ly.up, ly.up_f8, d_norm, d_up, S0, kLlmInter, kLlmHidden, stream);
            launch_swiglu_bf16(d_gate, d_up, d_swi, int64_t(S0) * kLlmInter, stream);
            run_llm_lin(ly.down, ly.down_f8, d_swi, d_down, S0, kLlmHidden, kLlmInter, stream);
            launch_add_inplace_bf16(d_h, d_down, int64_t(S0) * kLlmHidden, stream);
        }

        // Greedy argmax helper
        std::vector<__nv_bfloat16> h_logits(kVocabSize);
        auto sample_greedy = [&](const __nv_bfloat16* d_last_h) -> int32_t {
            launch_rmsnorm_bf16(d_last_h, llm_norm, d_norm, 1, kLlmHidden, kLlmEps, stream);
            run_llm_lin(lm_head, lm_head_f8, d_norm, d_logits, 1, kVocabSize, kLlmHidden, stream);
            cudaMemcpyAsync(h_logits.data(), d_logits, kVocabSize * 2, cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            int32_t best = 0;
            float best_v = -1e30f;
            for (int32_t i = 0; i < kVocabSize; ++i) {
                float v = __bfloat162float(h_logits[i]);
                if (v > best_v) { best_v = v; best = i; }
            }
            return best;
        };

        std::vector<int32_t> gen_ids;
        int32_t tok_id = sample_greedy(d_h + size_t(S0 - 1) * kLlmHidden);
        for (int step = 0; step < max_new; ++step) {
            if (tok_id == kTokImEnd || tok_id == kTokEos) break;
            gen_ids.push_back(tok_id);
            const int cur_kv_len = S0 + step + 1;
            cudaMemcpyAsync(d_h, embed_tokens_cpu + size_t(tok_id) * kLlmHidden, kLlmHidden * 2, cudaMemcpyHostToDevice, stream);
            const float* c_ptr = d_cos + size_t(S0 + step) * 64;
            const float* s_ptr = d_sin + size_t(S0 + step) * 64;
            for (int l = 0; l < kLlmDepth; ++l) {
                const auto& ly = llm_layers[l];
                __nv_bfloat16* k_slot = kv_k[l] + size_t(S0 + step) * kv_dim;
                __nv_bfloat16* v_slot = kv_v[l] + size_t(S0 + step) * kv_dim;
                launch_rmsnorm_bf16(d_h, ly.norm1, d_norm, 1, kLlmHidden, kLlmEps, stream);
                run_llm_lin(ly.q, ly.q_f8, d_norm, d_q, 1, kLlmHidden, kLlmHidden, stream);
                run_llm_lin(ly.k, ly.k_f8, d_norm, k_slot, 1, kv_dim, kLlmHidden, stream);
                run_llm_lin(ly.v, ly.v_f8, d_norm, v_slot, 1, kv_dim, kLlmHidden, stream);
                launch_qwen_mrope_bf16(d_q, k_slot, c_ptr, s_ptr, 1, kLlmHeads, kLlmKvHeads, kLlmHeadDim, stream);
                launch_flash_attn_bf16_shd(d_q, kv_k[l], kv_v[l], d_attn, d_lse, 1, cur_kv_len, kLlmHeads, kLlmKvHeads, false, stream);
                run_llm_lin(ly.o, ly.o_f8, d_attn, d_o, 1, kLlmHidden, kLlmHidden, stream);
                launch_add_inplace_bf16(d_h, d_o, kLlmHidden, stream);

                launch_rmsnorm_bf16(d_h, ly.norm2, d_norm, 1, kLlmHidden, kLlmEps, stream);
                run_llm_lin(ly.gate, ly.gate_f8, d_norm, d_gate, 1, kLlmInter, kLlmHidden, stream);
                run_llm_lin(ly.up, ly.up_f8, d_norm, d_up, 1, kLlmInter, kLlmHidden, stream);
                launch_swiglu_bf16(d_gate, d_up, d_swi, kLlmInter, stream);
                run_llm_lin(ly.down, ly.down_f8, d_swi, d_down, 1, kLlmHidden, kLlmInter, stream);
                launch_add_inplace_bf16(d_h, d_down, kLlmHidden, stream);
            }
            tok_id = sample_greedy(d_h);
        }

        for (int l = 0; l < kLlmDepth; ++l) { cudaFree(kv_k[l]); cudaFree(kv_v[l]); }
        cudaFree(d_lse); cudaFree(d_sin); cudaFree(d_cos); cudaFree(d_logits);
        cudaFree(d_down); cudaFree(d_swi); cudaFree(d_up); cudaFree(d_gate);
        cudaFree(d_o); cudaFree(d_attn); cudaFree(d_q); cudaFree(d_norm); cudaFree(d_h);

        std::string decoded = tok.decode(gen_ids, true);
        auto pos = decoded.rfind("</think>");
        if (pos != std::string::npos) decoded = decoded.substr(pos + 8);
        // Pick first non-empty line with >=12 words
        std::istringstream iss(decoded);
        std::string line;
        while (std::getline(iss, line)) {
            size_t a = line.find_first_not_of(" \t\r\n");
            if (a == std::string::npos) continue;
            size_t b = line.find_last_not_of(" \t\r\n");
            std::string cand = line.substr(a, b - a + 1);
            if (count_words(cand) >= 12) return cand;
        }
        return user_prompt;
    }
};

MimoVLEncoder::MimoVLEncoder() : impl_(new Impl()) {}
MimoVLEncoder::~MimoVLEncoder() { delete impl_; }

void MimoVLEncoder::load(const std::string& mimo_dir, const std::string& mimo_int4_safetensors, BlasContext* blas) {
    impl_->unload();
    impl_->blas = blas;
    if (!impl_->tok.load(mimo_dir)) {
        throw std::runtime_error("Failed to load Qwen2Tokenizer from " + mimo_dir);
    }
    if (!impl_->sf.open(mimo_int4_safetensors)) {
        throw std::runtime_error("Failed to open MiMo-VL INT4 safetensors: " + mimo_int4_safetensors);
    }

    // Keep embed_tokens on CPU mmap (0 MiB VRAM!)
    impl_->embed_tokens_cpu = static_cast<const __nv_bfloat16*>(impl_->sf.data_ptr("model.embed_tokens.weight"));

    // Vision tower (BF16 on GPU)
    impl_->patch_embed_w = impl_->track(static_cast<__nv_bfloat16*>(impl_->sf.upload_cuda("visual.patch_embed.proj.weight", DType::BF16)));
    for (int i = 0; i < kVisDepth; ++i) {
        std::string p = "visual.blocks." + std::to_string(i);
        auto& b = impl_->vis_blocks[i];
        b.norm1 = impl_->track(static_cast<__nv_bfloat16*>(impl_->sf.upload_cuda(p + ".norm1.weight", DType::BF16)));
        b.norm2 = impl_->track(static_cast<__nv_bfloat16*>(impl_->sf.upload_cuda(p + ".norm2.weight", DType::BF16)));
        b.qkv  = impl_->load_bf16(p + ".attn.qkv");
        b.proj = impl_->load_bf16(p + ".attn.proj");
        b.gate = impl_->load_bf16(p + ".mlp.gate_proj");
        b.up   = impl_->load_bf16(p + ".mlp.up_proj");
        b.down = impl_->load_bf16(p + ".mlp.down_proj");
    }
    impl_->merger_ln_q = impl_->track(static_cast<__nv_bfloat16*>(impl_->sf.upload_cuda("visual.merger.ln_q.weight", DType::BF16)));
    impl_->merger_mlp0 = impl_->load_bf16("visual.merger.mlp.0");
    impl_->merger_mlp2 = impl_->load_bf16("visual.merger.mlp.2");

    // LLM 36 layers (auto-detect FP8 E4M3 or INT4 g128)
    impl_->llm_is_fp8 = (impl_->sf.metadata_value("llm_quant") == "fp8_e4m3_per_channel");
    for (int i = 0; i < kLlmDepth; ++i) {
        std::string p = "model.layers." + std::to_string(i);
        auto& ly = impl_->llm_layers[i];
        ly.norm1 = impl_->track(static_cast<__nv_bfloat16*>(impl_->sf.upload_cuda(p + ".input_layernorm.weight", DType::BF16)));
        ly.norm2 = impl_->track(static_cast<__nv_bfloat16*>(impl_->sf.upload_cuda(p + ".post_attention_layernorm.weight", DType::BF16)));
        ly.is_fp8 = impl_->llm_is_fp8;
        if (impl_->llm_is_fp8) {
            ly.q_f8    = impl_->load_fp8(p + ".self_attn.q_proj");
            ly.k_f8    = impl_->load_fp8(p + ".self_attn.k_proj");
            ly.v_f8    = impl_->load_fp8(p + ".self_attn.v_proj");
            ly.o_f8    = impl_->load_fp8(p + ".self_attn.o_proj");
            ly.gate_f8 = impl_->load_fp8(p + ".mlp.gate_proj");
            ly.up_f8   = impl_->load_fp8(p + ".mlp.up_proj");
            ly.down_f8 = impl_->load_fp8(p + ".mlp.down_proj");
        } else {
            ly.q    = impl_->load_int4(p + ".self_attn.q_proj");
            ly.k    = impl_->load_int4(p + ".self_attn.k_proj");
            ly.v    = impl_->load_int4(p + ".self_attn.v_proj");
            ly.o    = impl_->load_int4(p + ".self_attn.o_proj");
            ly.gate = impl_->load_int4(p + ".mlp.gate_proj");
            ly.up   = impl_->load_int4(p + ".mlp.up_proj");
            ly.down = impl_->load_int4(p + ".mlp.down_proj");
        }
    }
    impl_->llm_norm = impl_->track(static_cast<__nv_bfloat16*>(impl_->sf.upload_cuda("model.norm.weight", DType::BF16)));
    if (impl_->llm_is_fp8) impl_->lm_head_f8 = impl_->load_fp8("lm_head");
    else impl_->lm_head = impl_->load_int4("lm_head");
    impl_->loaded = true;
}

void MimoVLEncoder::unload() {
    impl_->unload();
}

MimoEncodeResult MimoVLEncoder::encode_for_joyai(
    const std::string& prompt,
    const RgbImageView& anchor_frame,
    bool enhance_prompt,
    const std::vector<RgbImageView>& pe_frames,
    int max_seq_len,
    cudaStream_t stream) {
    auto t0 = std::chrono::steady_clock::now();
    std::string effective = prompt;
    if (enhance_prompt && count_words(effective) < 45) {
        const auto& frames = pe_frames.empty() ? std::vector<RgbImageView>{anchor_frame} : pe_frames;
        effective = impl_->run_pe_generate(effective, frames, stream);
    }

    // Exact JoyAI template & drop_idx calculation (joyai_edit_generate.py:175-182)
    const std::string sys_prefix =
        "<|im_start|>system\n \\nDescribe the image by detailing the color, shape, size, texture, "
        "quantity, text, spatial relationships of the objects and background:<|im_end|>\n";
    auto prefix_ids = impl_->tok.encode(sys_prefix + "<|im_start|>user\n");
    const int32_t user_id = impl_->tok.token_to_id("user");
    int drop_idx = 0;
    for (size_t i = 0; i < prefix_ids.size(); ++i) {
        if (prefix_ids[i] == user_id) { drop_idx = int(i); break; }
    }

    // Prepare anchor image (VIT_FIXED_SIZE = 512)
    PreparedImage anchor = prepare_image_for_vit(anchor_frame, 512);
    const int n_vis_pad = (anchor.grid_h / kVisMerge) * (anchor.grid_w / kVisMerge);

    std::string formatted = sys_prefix + "<|im_start|>user\n<|vision_start|>";
    for (int i = 0; i < n_vis_pad; ++i) formatted += "<|image_pad|>";
    formatted += "<|vision_end|>" + effective + "<|im_end|>\n<|im_start|>assistant\n";

    auto input_ids = impl_->tok.encode(formatted);
    int vis_toks = 0;
    std::vector<PreparedImage> imgs = {anchor};
    __nv_bfloat16* d_vis = impl_->run_vision(imgs, vis_toks, stream);
    auto embeds = impl_->run_llm_prefill_hidden(input_ids, imgs, d_vis, drop_idx, max_seq_len, stream);
    cudaFree(d_vis);

    MimoEncodeResult res;
    res.seq_len = int(embeds.size() / kLlmHidden);
    res.prompt_embeds_cpu = std::move(embeds);
    res.effective_prompt = effective;
    res.encode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

}  // namespace joyai
