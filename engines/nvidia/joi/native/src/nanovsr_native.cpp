#include "nanovsr_native.h"
#include "joi_h3_kernels.h"
#include "safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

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
    ck_cuda(cudaMalloc(&ptr, std::max<size_t>(1, count) * sizeof(T)), "nanovsr cudaMalloc");
    tracker.push_back(ptr);
    return static_cast<T*>(ptr);
}

std::vector<float> read_f32(const wearact::SafetensorsFile& sf, const std::string& key) {
    const auto& m = sf.meta(key);
    std::vector<float> v(static_cast<size_t>(m.numel()));
    std::memcpy(v.data(), sf.data_ptr(key), v.size() * sizeof(float));
    return v;
}

// Convert PyTorch [C_out, C_in, 3, 3] FP32 -> BF16 [C_out, 9 * C_in] matching im2col_nhwc_3x3 layout (ky*3+kx)*C_in + ci
__nv_bfloat16* upload_conv3x3_nhwc_bf16(
    const std::vector<float>& w_oihw, int c_out, int c_in, std::vector<void*>& tracker) {
    std::vector<uint16_t> packed(static_cast<size_t>(c_out) * 9 * c_in);
    for (int oc = 0; oc < c_out; ++oc) {
        for (int ky = 0; ky < 3; ++ky) {
            for (int kx = 0; kx < 3; ++kx) {
                int sub = ky * 3 + kx;
                for (int ic = 0; ic < c_in; ++ic) {
                    float val = w_oihw[((static_cast<size_t>(oc) * c_in + ic) * 3 + ky) * 3 + kx];
                    __nv_bfloat16 b = __float2bfloat16(val);
                    std::memcpy(&packed[static_cast<size_t>(oc) * (9 * c_in) + sub * c_in + ic], &b, 2);
                }
            }
        }
    }
    __nv_bfloat16* d = alloc_dev<__nv_bfloat16>(packed.size(), tracker);
    ck_cuda(cudaMemcpy(d, packed.data(), packed.size() * 2, cudaMemcpyHostToDevice), "nanovsr upload w");
    return d;
}

__nv_bfloat16* upload_vec_bf16(const std::vector<float>& v, std::vector<void*>& tracker) {
    std::vector<uint16_t> b16(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        __nv_bfloat16 b = __float2bfloat16(v[i]);
        std::memcpy(&b16[i], &b, 2);
    }
    __nv_bfloat16* d = alloc_dev<__nv_bfloat16>(v.size(), tracker);
    ck_cuda(cudaMemcpy(d, b16.data(), v.size() * 2, cudaMemcpyHostToDevice), "nanovsr upload b");
    return d;
}

// RepVGG branch fusion: dense 3x3+BN + 1x1+BN + optional identity BN -> single [C_out, C_in, 3, 3] + bias [C_out]
void fuse_repvgg_block(
    const wearact::SafetensorsFile& sf, const std::string& prefix,
    std::vector<float>& out_w, std::vector<float>& out_b, int& c_out, int& c_in) {
    const auto& dm = sf.meta(prefix + ".rbr_dense.0.weight");
    c_out = static_cast<int>(dm.shape[0]);
    c_in = static_cast<int>(dm.shape[1]);

    auto fold_bn = [&](const std::string& bn_pfx, std::vector<float>& k, int kh, int kw, std::vector<float>& b_acc) {
        auto gamma = read_f32(sf, bn_pfx + ".weight");
        auto beta = read_f32(sf, bn_pfx + ".bias");
        auto mean = read_f32(sf, bn_pfx + ".running_mean");
        auto var = read_f32(sf, bn_pfx + ".running_var");
        for (int oc = 0; oc < c_out; ++oc) {
            float scale = gamma[oc] / std::sqrt(var[oc] + 1e-5f);
            b_acc[oc] += beta[oc] - mean[oc] * scale;
            int stride = c_in * kh * kw;
            for (int i = 0; i < stride; ++i) {
                k[static_cast<size_t>(oc) * stride + i] *= scale;
            }
        }
    };

    out_w = read_f32(sf, prefix + ".rbr_dense.0.weight");
    out_b.assign(c_out, 0.0f);
    fold_bn(prefix + ".rbr_dense.1", out_w, 3, 3, out_b);

    auto w1 = read_f32(sf, prefix + ".rbr_1x1.0.weight");
    fold_bn(prefix + ".rbr_1x1.1", w1, 1, 1, out_b);
    for (int oc = 0; oc < c_out; ++oc) {
        for (int ic = 0; ic < c_in; ++ic) {
            out_w[((static_cast<size_t>(oc) * c_in + ic) * 3 + 1) * 3 + 1] += w1[static_cast<size_t>(oc) * c_in + ic];
        }
    }

    const std::string id_pfx = prefix + ".rbr_identity";
    if (sf.has(id_pfx + ".weight")) {
        auto gamma = read_f32(sf, id_pfx + ".weight");
        auto beta = read_f32(sf, id_pfx + ".bias");
        auto mean = read_f32(sf, id_pfx + ".running_mean");
        auto var = read_f32(sf, id_pfx + ".running_var");
        for (int oc = 0; oc < c_out; ++oc) {
            float scale = gamma[oc] / std::sqrt(var[oc] + 1e-5f);
            out_b[oc] += beta[oc] - mean[oc] * scale;
            out_w[((static_cast<size_t>(oc) * c_in + oc) * 3 + 1) * 3 + 1] += scale;
        }
    }
}

// Exact fold_rgb_downsample matching engines/nvidia/vidu-s3/src/models/nanovsr.cpp:
// [3, 32, 3, 3] -> [3, 128, 3, 3] for 2x mode (average-pooling 2x2 phase tile directly into Conv3x3!)
std::vector<float> fold_rgb_downsample_2x(const std::vector<float>& w, int c_out, int c_in) {
    std::vector<float> folded(static_cast<size_t>(c_out) * (c_in * 4) * 9, 0.0f);
    for (int oc = 0; oc < c_out; ++oc) {
        for (int ic = 0; ic < c_in; ++ic) {
            for (int py = 0; py < 2; ++py) {
                for (int px = 0; px < 2; ++px) {
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            int y = py + ky + 1;
                            int x = px + kx + 1;
                            int phase = (y % 2) * 2 + (x % 2);
                            int fy = y / 2;
                            int fx = x / 2;
                            int fc = ic * 4 + phase;
                            float val = w[((static_cast<size_t>(oc) * c_in + ic) * 3 + ky) * 3 + kx] * 0.25f;
                            folded[((static_cast<size_t>(oc) * (c_in * 4) + fc) * 3 + fy) * 3 + fx] += val;
                        }
                    }
                }
            }
        }
    }
    return folded;
}

}  // namespace

NanoVSRNative::~NanoVSRNative() { release(); }

void NanoVSRNative::release() {
    free_scratch();
    for (void* p : owned_weights_) {
        if (p) cudaFree(p);
    }
    owned_weights_.clear();
    fwd_blocks_.clear();
    bwd_blocks_.clear();
}

void NanoVSRNative::free_scratch() {
    for (void* p : owned_scratch_) {
        if (p) cudaFree(p);
    }
    owned_scratch_.clear();
    ws_in_bf16_ = ws_feat_ = ws_fwd_ = ws_bwd_ = nullptr;
    ws_buf_a_ = ws_buf_b_ = ws_cat_ = nullptr;
    ws_up1_ = ws_shuf_ = ws_up2_ = ws_rgb_ = ws_col_ = nullptr;
    ws_cas_tmp_ = nullptr;
    in_h_ = in_w_ = max_win_ = 0;
}

void NanoVSRNative::load_safetensors(const std::string& path) {
    release();
    wearact::SafetensorsFile sf;
    if (!sf.open(path)) {
        throw std::runtime_error("Cannot open NanoVSR safetensors: " + path);
    }

    auto load_repvgg = [&](const std::string& pfx) -> Conv2d {
        std::vector<float> w, b;
        int co = 0, ci = 0;
        fuse_repvgg_block(sf, pfx, w, b, co, ci);
        Conv2d c;
        c.c_out = co;
        c.c_in = ci;
        c.k_dim = ci * 9;
        c.weight = upload_conv3x3_nhwc_bf16(w, co, ci, owned_weights_);
        c.bias = upload_vec_bf16(b, owned_weights_);
        return c;
    };

    auto load_conv3x3 = [&](const std::string& pfx) -> Conv2d {
        const auto& m = sf.meta(pfx + ".weight");
        int co = static_cast<int>(m.shape[0]);
        int ci = static_cast<int>(m.shape[1]);
        auto w = read_f32(sf, pfx + ".weight");
        auto b = read_f32(sf, pfx + ".bias");
        Conv2d c;
        c.c_out = co;
        c.c_in = ci;
        c.k_dim = ci * 9;
        c.weight = upload_conv3x3_nhwc_bf16(w, co, ci, owned_weights_);
        c.bias = upload_vec_bf16(b, owned_weights_);
        return c;
    };

    feat_extract_ = load_repvgg("feat_extract");
    if (feat_extract_.c_out != 48) {
        throw std::runtime_error("Expected NanoVSR-644k (feat_c=48)");
    }
    fwd_blocks_.resize(12);
    bwd_blocks_.resize(12);
    for (int i = 0; i < 12; ++i) {
        fwd_blocks_[i] = load_repvgg("forward_net." + std::to_string(i));
        bwd_blocks_[i] = load_repvgg("backward_net." + std::to_string(i));
    }

    // fusion 1x1 [48, 96, 1, 1] -> [48, 96]
    {
        auto w = read_f32(sf, "fusion.weight");
        auto b = read_f32(sf, "fusion.bias");
        fusion_.c_out = 48;
        fusion_.c_in = 96;
        fusion_.k_dim = 96;
        fusion_.weight = upload_vec_bf16(w, owned_weights_);
        fusion_.bias = upload_vec_bf16(b, owned_weights_);
    }

    upsample1_ = load_conv3x3("upsample1.conv");
    upsample2_ = load_conv3x3("upsample2.conv");
    prelu1_slope_ = read_f32(sf, "upsample1.prelu.weight")[0];
    prelu2_slope_ = read_f32(sf, "upsample2.prelu.weight")[0];

    // Fold conv_last [3, 32, 3, 3] -> image_2x [3, 128, 3, 3]
    {
        auto w = read_f32(sf, "conv_last.weight");
        auto b = read_f32(sf, "conv_last.bias");
        auto wf = fold_rgb_downsample_2x(w, 3, 32);
        image_2x_.c_out = 3;
        image_2x_.c_in = 128;
        image_2x_.k_dim = 128 * 9;
        image_2x_.weight = upload_conv3x3_nhwc_bf16(wf, 3, 128, owned_weights_);
        image_2x_.bias = upload_vec_bf16(b, owned_weights_);
    }

    std::printf("[nanovsr_native] Loaded NanoVSR-644k 2x (RepVGG fused, pure CUDA BF16) from %s\n", path.c_str());
}

void NanoVSRNative::prepare(int in_h, int in_w, int max_window) {
    if (in_h_ == in_h && in_w_ == in_w && max_win_ == max_window && ws_col_ != nullptr) return;
    free_scratch();
    in_h_ = in_h;
    in_w_ = in_w;
    max_win_ = max_window;

    size_t hw = static_cast<size_t>(in_h) * in_w;
    size_t hw2 = hw * 4;
    ws_in_bf16_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_window) * hw * 3, owned_scratch_);
    ws_feat_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_window) * hw * 48, owned_scratch_);
    ws_fwd_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_window) * hw * 48, owned_scratch_);
    ws_bwd_ = alloc_dev<__nv_bfloat16>(static_cast<size_t>(max_window) * hw * 48, owned_scratch_);
    ws_buf_a_ = alloc_dev<__nv_bfloat16>(hw * 48, owned_scratch_);
    ws_buf_b_ = alloc_dev<__nv_bfloat16>(hw * 48, owned_scratch_);
    ws_cat_ = alloc_dev<__nv_bfloat16>(hw * 96, owned_scratch_);
    ws_up1_ = alloc_dev<__nv_bfloat16>(hw * 192, owned_scratch_);
    ws_shuf_ = alloc_dev<__nv_bfloat16>(hw2 * 48, owned_scratch_);
    ws_up2_ = alloc_dev<__nv_bfloat16>(hw2 * 128, owned_scratch_);
    ws_rgb_ = alloc_dev<__nv_bfloat16>(hw2 * 3, owned_scratch_);
    // Capped shared im2col buffer (~192 MiB max; image_2x uses direct zero-im2col kernel!)
    constexpr size_t kMaxColElems = 96ULL * 1024 * 1024;
    size_t need_col = std::min(kMaxColElems, hw2 * (48 * 9));
    ws_col_ = alloc_dev<__nv_bfloat16>(need_col, owned_scratch_);
    ws_cas_tmp_ = alloc_dev<uint8_t>(static_cast<size_t>(max_window) * hw2 * 3, owned_scratch_);
}

void NanoVSRNative::run_conv3x3(
    wearact::BlasContext& blas, const Conv2d& c,
    const __nv_bfloat16* in_hwc, __nv_bfloat16* out_hwc,
    int H, int W, float lrelu_slope, cudaStream_t stream) {
    constexpr size_t kMaxColElems = 96ULL * 1024 * 1024;
    size_t row_elems = static_cast<size_t>(W) * c.k_dim;
    int max_rows = std::max(1, static_cast<int>(kMaxColElems / std::max<size_t>(1, row_elems)));
    for (int y0 = 0; y0 < H; y0 += max_rows) {
        int yr = std::min(max_rows, H - y0);
        launch_im2col_nhwc_3x3_bf16(in_hwc, ws_col_, H, W, c.c_in, y0, yr, stream);
        blas.bf16_gemm(ws_col_, c.weight, c.bias,
                       out_hwc + static_cast<size_t>(y0) * W * c.c_out,
                       yr * W, c.c_out, c.k_dim, stream);
    }
    if (lrelu_slope >= 0.0f) {
        launch_leaky_relu_inplace_bf16(out_hwc, static_cast<int64_t>(H) * W * c.c_out, lrelu_slope, stream);
    }
}

void NanoVSRNative::upscale_2x_u8(
    wearact::BlasContext& blas,
    const uint8_t* d_in_u8,
    uint8_t* d_out_u8,
    int num_frames,
    float cas_strength,
    cudaStream_t stream) {
    if (num_frames <= 0 || num_frames > max_win_) {
        throw std::runtime_error("NanoVSRNative: invalid num_frames");
    }
    const int H = in_h_, W = in_w_;
    const int H2 = H * 2, W2 = W * 2;
    const size_t hw = static_cast<size_t>(H) * W;
    const size_t hw2 = static_cast<size_t>(H2) * W2;

    // 1. Convert input u8 RGB24 [N, H, W, 3] -> BF16 [0, 1] and extract per-frame 48-ch features
    launch_u8_nhwc_to_bf16_01(d_in_u8, ws_in_bf16_, static_cast<int64_t>(num_frames) * hw * 3, stream);
    for (int f = 0; f < num_frames; ++f) {
        run_conv3x3(blas, feat_extract_,
                    ws_in_bf16_ + static_cast<size_t>(f) * hw * 3,
                    ws_feat_ + static_cast<size_t>(f) * hw * 48,
                    H, W, 0.1f, stream);
    }

    // 2. Forward & backward bidirectional 12-block recurrent trunks
    for (int dir = 0; dir < 2; ++dir) {
        const auto& blocks = (dir == 0) ? fwd_blocks_ : bwd_blocks_;
        __nv_bfloat16* ctx_base = (dir == 0) ? ws_fwd_ : ws_bwd_;
        const __nv_bfloat16* prev_out = nullptr;
        for (int pos = 0; pos < num_frames; ++pos) {
            int idx = (dir == 0) ? pos : (num_frames - 1 - pos);
            const __nv_bfloat16* feat_i = ws_feat_ + static_cast<size_t>(idx) * hw * 48;
            const __nv_bfloat16* cur_in = feat_i;
            if (pos > 0) {
                launch_add_bf16_out(feat_i, prev_out, ws_buf_a_, static_cast<int64_t>(hw) * 48, stream);
                cur_in = ws_buf_a_;
            }
            __nv_bfloat16* dst_ctx = ctx_base + static_cast<size_t>(idx) * hw * 48;
            for (int b = 0; b < 12; ++b) {
                __nv_bfloat16* cur_out = (b == 11) ? dst_ctx : ((b % 2 == 0) ? ws_buf_b_ : ws_buf_a_);
                run_conv3x3(blas, blocks[b], cur_in, cur_out, H, W, 0.1f, stream);
                cur_in = cur_out;
            }
            prev_out = dst_ctx;
        }
    }

    // 3. Per-frame Fusion (1x1) -> Upsample1 (3x3 + PReLU + PixelShuffle 2x) -> Upsample2 -> Folded ConvLast + Bilinear Residual
    uint8_t* raw_dst = (cas_strength > 0.0f) ? ws_cas_tmp_ : d_out_u8;
    for (int f = 0; f < num_frames; ++f) {
        launch_concat_nhwc_bf16(
            ws_fwd_ + static_cast<size_t>(f) * hw * 48,
            ws_bwd_ + static_cast<size_t>(f) * hw * 48,
            ws_cat_, static_cast<int>(hw), 48, stream);
        blas.bf16_gemm(ws_cat_, fusion_.weight, fusion_.bias, ws_buf_a_, static_cast<int>(hw), 48, 96, stream);

        // upsample1: 48 -> 192 -> fused PReLU + PixelShuffle 2x -> [2H, 2W, 48]
        run_conv3x3(blas, upsample1_, ws_buf_a_, ws_up1_, H, W, -1.0f, stream);
        launch_pixel_shuffle_2x_lrelu_nhwc_bf16(ws_up1_, ws_shuf_, H, W, 48, prelu1_slope_, stream);

        // upsample2: 48 -> 128 + PReLU
        run_conv3x3(blas, upsample2_, ws_shuf_, ws_up2_, H2, W2, prelu2_slope_, stream);

        // Fused direct folded conv_last 2x (128 -> 3) + bilinear 2x input residual -> uint8 RGB24 (zero im2col!)
        launch_nanovsr_conv3x3_128to3_bilinear_res_u8(
            ws_up2_, image_2x_.weight, image_2x_.bias,
            d_in_u8 + static_cast<size_t>(f) * hw * 3,
            raw_dst + static_cast<size_t>(f) * hw2 * 3,
            H, W, stream);
    }

    // 4. Optional halo-free AMD FidelityFX CAS sharpening
    if (cas_strength > 0.0f) {
        launch_cas_u8_nhwc(ws_cas_tmp_, d_out_u8, num_frames, H2, W2, cas_strength, stream);
    }
}

}  // namespace joi
