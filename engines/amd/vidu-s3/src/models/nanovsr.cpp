#include "models/nanovsr.h"
#include "models/model_loader.h"
#include "models/vidu_avatar.h"
#include "core/hip_runtime_ctx.h"
#include "hip/gfx1151_wmma.h"
#include "hip/hip_ops.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace vidu {
namespace {
using h3::Backend;
using h3::DataType;
using h3::Tensor;
using CpuWeights = std::unordered_map<std::string, Tensor>;

CpuWeights load_cpu_weights(const std::filesystem::path& path) {
    h3::SafetensorsLoader checkpoint;
    if (!checkpoint.load(path)) throw std::runtime_error("Cannot load NanoVSR Safetensors: " + path.string());
    CpuWeights weights;
    for (const auto& name : checkpoint.list_tensors()) {
        auto val = checkpoint.get_tensor(name);
        if (val.dtype() != DataType::FP32) throw std::runtime_error("Expected FP32 NanoVSR tensor: " + name);
        weights.emplace(name, std::move(val));
    }
    return weights;
}

struct Conv {
    Tensor weight_ohwi; // HIP FP16 [Cout, Kh, Kw, Cin] (or packed [9, 3, 48, 16] when packed_48)
    Tensor bias;        // HIP FP16 [Cout]
    int pad = 0;
    bool packed_48 = false;

    void fused_lrelu_into(const Tensor& in, Tensor& out, float slope) const {
        h3::hip::conv2d_fp16_nhwc_into(in, weight_ohwi, bias, out, pad, true, slope, packed_48);
    }

    Tensor operator()(const Tensor& in) const {
        return h3::hip::conv2d_fp16_nhwc(in, weight_ohwi, bias, pad, false, 0.f, packed_48);
    }
};

Conv upload_conv(const Tensor& w_f32_oihw, const Tensor& b_f32) {
    const int pad = static_cast<int>(w_f32_oihw.size(2) / 2);
    auto w_gpu = h3::hip::cast_fp32_to_fp16(w_f32_oihw.to_hip());
    auto b_gpu = h3::hip::cast_fp32_to_fp16(b_f32.to_hip());
    auto w_ohwi = h3::hip::transpose_weight_oihw_to_ohwi(w_gpu);
    bool packed_48 = false;
    if (h3::hip::wmma::supported() && pad == 1 &&
        w_ohwi.size(0) == 48 && w_ohwi.size(1) == 3 && w_ohwi.size(2) == 3 && w_ohwi.size(3) == 48) {
        h3::hip::wmma::pack_conv3x3_fp16_48to48_inplace(w_ohwi.data());
        packed_48 = true;
    }
    return {std::move(w_ohwi), std::move(b_gpu), pad, packed_48};
}

// Fold RepVGG (3x3 dense + 1x1 + optional identity BN) on CPU in FP32
Conv fuse_repvgg(const CpuWeights& state, const std::string& prefix) {
    const auto fold_bn = [&](const std::string& bn, const Tensor& k_in, Tensor& k_out, std::vector<float>& b_out) {
        const auto& gamma = state.at(bn + ".weight");
        const auto& beta = state.at(bn + ".bias");
        const auto& mean = state.at(bn + ".running_mean");
        const auto& var = state.at(bn + ".running_var");
        const int64_t Cout = k_in.size(0);
        const int64_t inner = k_in.numel() / Cout;
        k_out = Tensor(k_in.shape(), DataType::FP32, Backend::CPU);
        b_out.resize(static_cast<size_t>(Cout));
        const auto* g = static_cast<const float*>(gamma.data());
        const auto* bt = static_cast<const float*>(beta.data());
        const auto* mn = static_cast<const float*>(mean.data());
        const auto* vr = static_cast<const float*>(var.data());
        const auto* src = static_cast<const float*>(k_in.data());
        auto* dst = static_cast<float*>(k_out.data());
        for (int64_t co = 0; co < Cout; ++co) {
            const float inv_std = 1.f / std::sqrt(vr[co] + 1e-5f);
            const float scale = g[co] * inv_std;
            b_out[co] = bt[co] - mn[co] * scale;
            for (int64_t j = 0; j < inner; ++j) dst[co * inner + j] = src[co * inner + j] * scale;
        }
    };

    Tensor dense_k, point_k;
    std::vector<float> dense_b, point_b;
    fold_bn(prefix + ".rbr_dense.1", state.at(prefix + ".rbr_dense.0.weight"), dense_k, dense_b);
    fold_bn(prefix + ".rbr_1x1.1", state.at(prefix + ".rbr_1x1.0.weight"), point_k, point_b);

    const int64_t Cout = dense_k.size(0), Cin = dense_k.size(1);
    auto* dk = static_cast<float*>(dense_k.data());
    const auto* pk = static_cast<const float*>(point_k.data());
    // Add 1x1 into center (1, 1) of 3x3
    for (int64_t co = 0; co < Cout; ++co) {
        dense_b[co] += point_b[co];
        for (int64_t ci = 0; ci < Cin; ++ci) {
            dk[((co * Cin + ci) * 3 + 1) * 3 + 1] += pk[co * Cin + ci];
        }
    }
    const auto id_key = prefix + ".rbr_identity";
    if (state.contains(id_key + ".weight")) {
        Tensor eye({Cout, Cout, 1, 1}, DataType::FP32, Backend::CPU);
        eye.zero_();
        auto* ep = static_cast<float*>(eye.data());
        for (int64_t c = 0; c < Cout; ++c) ep[c * Cout + c] = 1.f;
        Tensor id_k;
        std::vector<float> id_b;
        fold_bn(id_key, eye, id_k, id_b);
        const auto* ik = static_cast<const float*>(id_k.data());
        for (int64_t co = 0; co < Cout; ++co) {
            dense_b[co] += id_b[co];
            for (int64_t ci = 0; ci < Cin; ++ci) {
                dk[((co * Cin + ci) * 3 + 1) * 3 + 1] += ik[co * Cin + ci];
            }
        }
    }
    Tensor bias_t({Cout}, DataType::FP32, Backend::CPU);
    std::memcpy(bias_t.data(), dense_b.data(), static_cast<size_t>(Cout) * sizeof(float));
    return upload_conv(dense_k, bias_t);
}

Tensor fold_rgb_downsample(const Tensor& w) {
    // w: [Cout, Cin, 3, 3] FP32 -> [Cout, Cin * 4, 3, 3] FP32
    const int64_t Cout = w.size(0), Cin = w.size(1);
    Tensor folded({Cout, Cin * 4, 3, 3}, DataType::FP32, Backend::CPU);
    folded.zero_();
    const auto* src = static_cast<const float*>(w.data());
    auto* dst = static_cast<float*>(folded.data());
    for (int64_t co = 0; co < Cout; ++co) {
        for (int64_t ci = 0; ci < Cin; ++ci) {
            for (int py = 0; py < 2; ++py) {
                for (int px = 0; px < 2; ++px) {
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            const int y = py + ky + 1, x = px + kx + 1;
                            const int phase = (y % 2) * 2 + (x % 2);
                            const int oy = y / 2, ox = x / 2;
                            const int64_t src_i = ((co * Cin + ci) * 3 + ky) * 3 + kx;
                            const int64_t dst_i = (((co * (Cin * 4) + ci * 4 + phase) * 3 + oy) * 3 + ox);
                            dst[dst_i] += src[src_i] * 0.25f;
                        }
                    }
                }
            }
        }
    }
    return folded;
}

} // namespace

struct NanoVsr::Impl {
    Conv extract, merge, first, second, image, image_2x;
    std::array<std::vector<Conv>, 2> recurrent;
    Tensor first_slope, second_slope, second_slope_per_phase;
    Tensor merge_w0_t, merge_w1_t, merge_bias;
    float first_slope_scalar = 0.f, second_slope_scalar = 0.f;
    bool first_scalar = false, second_scalar = false, merge_is_1x1 = false;

    explicit Impl(const CpuWeights& weights) {
        const auto conv = [&](const std::string& key) {
            return upload_conv(weights.at(key + ".weight"), weights.at(key + ".bias"));
        };
        extract = fuse_repvgg(weights, "feat_extract");
        if (extract.weight_ohwi.size(0) != 48) throw std::invalid_argument("Expected NanoVSR-644k weights");
        for (size_t dir = 0; dir < 2; ++dir) {
            const std::string name = dir ? "backward_net." : "forward_net.";
            for (int b = 0; b < 12; ++b) recurrent[dir].push_back(fuse_repvgg(weights, name + std::to_string(b)));
        }
        merge = conv("fusion");
        const auto& mw = weights.at("fusion.weight");
        if (mw.size(2) == 1 && mw.size(3) == 1 && mw.size(1) == 96) {
            merge_is_1x1 = true;
            const int64_t Cout = mw.size(0); // 48
            // Store as [Cout, 48] (NT layout) for WMMA fp16_addmm_pair_nt
            Tensor w0_cpu({Cout, 48}, DataType::FP32, Backend::CPU);
            Tensor w1_cpu({Cout, 48}, DataType::FP32, Backend::CPU);
            const auto* src = static_cast<const float*>(mw.data());
            auto* d0 = static_cast<float*>(w0_cpu.data());
            auto* d1 = static_cast<float*>(w1_cpu.data());
            for (int64_t co = 0; co < Cout; ++co) {
                std::memcpy(d0 + co * 48, src + co * 96, 48 * sizeof(float));
                std::memcpy(d1 + co * 48, src + co * 96 + 48, 48 * sizeof(float));
            }
            merge_w0_t = h3::hip::cast_fp32_to_fp16(w0_cpu.to_hip());
            merge_w1_t = h3::hip::cast_fp32_to_fp16(w1_cpu.to_hip());
            merge_bias = h3::hip::cast_fp32_to_fp16(weights.at("fusion.bias").to_hip());
        }
        first = conv("upsample1.conv");
        second = conv("upsample2.conv");
        image = conv("conv_last");
        image_2x = upload_conv(fold_rgb_downsample(weights.at("conv_last.weight")), weights.at("conv_last.bias"));

        const auto& fs = weights.at("upsample1.prelu.weight");
        const auto& ss = weights.at("upsample2.prelu.weight");
        first_scalar = (fs.numel() == 1);
        second_scalar = (ss.numel() == 1);
        if (first_scalar) first_slope_scalar = *static_cast<const float*>(fs.data());
        if (second_scalar) second_slope_scalar = *static_cast<const float*>(ss.data());
        first_slope = h3::hip::cast_fp32_to_fp16(fs.to_hip());
        second_slope = h3::hip::cast_fp32_to_fp16(ss.to_hip());
        if (ss.numel() == 1) {
            second_slope_per_phase = second_slope;
        } else {
            Tensor rep({ss.numel() * 4}, DataType::FP32, Backend::CPU);
            const auto* ssrc = static_cast<const float*>(ss.data());
            auto* sdst = static_cast<float*>(rep.data());
            for (int64_t i = 0; i < ss.numel(); ++i)
                for (int p = 0; p < 4; ++p) sdst[i * 4 + p] = ssrc[i];
            second_slope_per_phase = h3::hip::cast_fp32_to_fp16(rep.to_hip());
        }
    }

    void upscale_into(const Tensor& frames, int scale, Tensor& result) const {
        const bool prof = std::getenv("LOCAVATAR_PROFILE") != nullptr;
        auto now = [] { return std::chrono::steady_clock::now(); };
        auto ms_since = [](auto t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
        if (prof) h3::gpu_sync();
        auto t0 = now();
        Tensor inputs_nchw, inputs_nhwc;
        h3::hip::nanovsr_prep_input(frames, inputs_nchw, inputs_nhwc);
        const int64_t length = frames.size(0), height = frames.size(2), width = frames.size(3);
        const int feat_c = static_cast<int>(extract.weight_ohwi.size(0));
        const int c1_out = static_cast<int>(first.weight_ohwi.size(0) / 4);
        const int c2_out = static_cast<int>(second.weight_ohwi.size(0));

        Tensor features({length, height, width, feat_c}, DataType::FP16, Backend::HIP);
        extract.fused_lrelu_into(inputs_nhwc, features, 0.1f);
        double t_ext = 0, t_rec = 0, t_up = 0;
        if (prof) { h3::gpu_sync(); t_ext = ms_since(t0); t0 = now(); }

        Tensor buf_a({1, height, width, feat_c}, DataType::FP16, Backend::HIP);
        Tensor buf_b({1, height, width, feat_c}, DataType::FP16, Backend::HIP);
        std::array<Tensor, 2> context{
            Tensor({length, height, width, feat_c}, DataType::FP16, Backend::HIP),
            Tensor({length, height, width, feat_c}, DataType::FP16, Backend::HIP)
        };

        const size_t num_blocks = recurrent[0].size();
        for (size_t dir = 0; dir < 2; ++dir) {
            Tensor prev_out;
            for (int64_t pos = 0; pos < length; ++pos) {
                const int64_t idx = dir ? (length - pos - 1) : pos;
                auto feat_i = features.slice_first_dim(idx, 1);
                Tensor cur_in;
                if (pos == 0) {
                    cur_in = feat_i;
                } else {
                    h3::hip::add_fp16_into(feat_i, prev_out, buf_a);
                    cur_in = buf_a;
                }
                auto dst_ctx = context[dir].slice_first_dim(idx, 1);
                for (size_t b = 0; b < num_blocks; ++b) {
                    const bool last = (b + 1 == num_blocks);
                    Tensor& cur_out = last ? dst_ctx : ((b % 2 == 0) ? buf_b : buf_a);
                    recurrent[dir][b].fused_lrelu_into(cur_in, cur_out, 0.1f);
                    cur_in = cur_out;
                }
                prev_out = dst_ctx;
            }
        }
        if (prof) { h3::gpu_sync(); t_rec = ms_since(t0); t0 = now(); }

        Tensor merged = merge_is_1x1 ? Tensor({1, height, width, feat_c}, DataType::FP16, Backend::HIP) : Tensor{};
        Tensor joined = merge_is_1x1 ? Tensor{} : Tensor({1, height, width, feat_c * 2}, DataType::FP16, Backend::HIP);
        Tensor first_full({1, height, width, c1_out * 4}, DataType::FP16, Backend::HIP);
        Tensor shuf_full({1, height * 2, width * 2, c1_out}, DataType::FP16, Backend::HIP);
        Tensor sec_full({1, height * 2, width * 2, c2_out}, DataType::FP16, Backend::HIP);

        const int64_t in_pixels = height * width;
        for (int64_t f = 0; f < length; ++f) {
            auto c0 = context[0].slice_first_dim(f, 1);
            auto c1 = context[1].slice_first_dim(f, 1);
            Tensor hidden;
            if (merge_is_1x1) {
                auto m2d = merged.reshape({in_pixels, feat_c});
                h3::hip::fp16_addmm_pair(c0.reshape({in_pixels, feat_c}), merge_w0_t,
                                         c1.reshape({in_pixels, feat_c}), merge_w1_t, merge_bias, m2d);
                hidden = merged;
            } else {
                concat_nhwc_fp16(c0.data(), c1.data(), joined.data(), in_pixels, feat_c);
                hidden = merge(joined);
            }

            if (first_scalar) {
                first.fused_lrelu_into(hidden, first_full, first_slope_scalar);
                pixel_shuffle_2x_prelu_nhwc_fp16(first_full.data(), nullptr, shuf_full.data(),
                                                 1, c1_out, static_cast<int>(height), static_cast<int>(width), 0);
            } else {
                auto ftmp = first(hidden);
                pixel_shuffle_2x_prelu_nhwc_fp16(ftmp.data(), first_slope.data(), shuf_full.data(),
                                                 1, c1_out, static_cast<int>(height), static_cast<int>(width),
                                                 static_cast<int>(first_slope.numel()));
            }

            if (scale == 2) {
                if (second_scalar) {
                    second.fused_lrelu_into(shuf_full, sec_full, second_slope_scalar);
                } else {
                    h3::hip::conv2d_fp16_nhwc_into(shuf_full, second.weight_ohwi, second.bias, sec_full, second.pad);
                    prelu_inplace_nhwc_fp16(sec_full.data(), second_slope_per_phase.data(),
                                            (height * 2) * (width * 2), c2_out,
                                            static_cast<int>(second_slope_per_phase.numel()));
                }
                if (h3::hip::wmma::supported() && c2_out == 128 &&
                    image_2x.weight_ohwi.size(0) == 3 && image_2x.weight_ohwi.size(1) == 3 &&
                    image_2x.weight_ohwi.size(2) == 3 && image_2x.pad == 1) {
                    h3::hip::wmma::direct_conv3x3_fp16_128to3_finalize_2x(
                        sec_full.data(), image_2x.weight_ohwi.data(), image_2x.bias.data(),
                        inputs_nchw.slice_first_dim(f, 1).data(),
                        static_cast<float*>(result.slice_first_dim(f, 1).data()),
                        static_cast<int>(height), static_cast<int>(width));
                } else {
                    auto img_out = image_2x(sec_full);
                    nanovsr_finalize_2x_fp16_to_fp32_nchw(
                        img_out.data(), inputs_nchw.slice_first_dim(f, 1).data(),
                        static_cast<float*>(result.slice_first_dim(f, 1).data()),
                        static_cast<int>(height), static_cast<int>(width));
                }
            } else {
                // scale == 4
                h3::hip::conv2d_fp16_nhwc_into(shuf_full, second.weight_ohwi, second.bias, sec_full, second.pad);
                const int c2_shuf = c2_out / 4;
                Tensor shuf2({1, height * 4, width * 4, c2_shuf}, DataType::FP16, Backend::HIP);
                pixel_shuffle_2x_prelu_nhwc_fp16(sec_full.data(), second_slope.data(), shuf2.data(),
                                                 1, c2_shuf, static_cast<int>(height * 2), static_cast<int>(width * 2),
                                                 static_cast<int>(second_slope.numel()));
                auto img_out = image(shuf2);
                auto dst_frame = result.slice_first_dim(f, 1);
                h3::hip::nanovsr_finalize_4x_fp16_to_fp32_nchw(img_out, inputs_nchw.slice_first_dim(f, 1), dst_frame);
            }
        }
        if (prof) {
            h3::gpu_sync();
            t_up = ms_since(t0);
            std::fprintf(stderr, "[vsr-prof] L=%lld %lldx%lld | extract=%.1fms recurrent=%.1fms upsample+img2x=%.1fms\n",
                         (long long)length, (long long)height, (long long)width, t_ext, t_rec, t_up);
        }
    }
};

NanoVsr::NanoVsr(const std::filesystem::path& checkpoint)
    : impl_(std::make_unique<Impl>(load_cpu_weights(checkpoint))) {}

NanoVsr::~NanoVsr() = default;

Tensor NanoVsr::upscale(const Tensor& frames, int scale) const {
    if (frames.backend() != Backend::HIP || frames.ndim() != 4 || frames.size(1) != 3 ||
        frames.size(0) < 1 || (scale != 2 && scale != 4))
        throw std::invalid_argument("Expected HIP RGB frames and NanoVSR scale 2 or 4");
    Tensor result({frames.size(0), 3, frames.size(2) * scale, frames.size(3) * scale}, DataType::FP32, Backend::HIP);
    impl_->upscale_into(frames, scale, result);
    return result;
}

Tensor NanoVsr::upscale_windows(const Tensor& frames, int scale, int window_size) const {
    if (frames.backend() != Backend::HIP || frames.ndim() != 4 || frames.size(1) != 3 ||
        frames.size(0) < 1 || (scale != 2 && scale != 4))
        throw std::invalid_argument("Expected HIP RGB frames and NanoVSR scale 2 or 4");
    const int64_t total = frames.size(0);
    if (window_size < 1 || total <= window_size) return upscale(frames, scale);
    Tensor result({total, 3, frames.size(2) * scale, frames.size(3) * scale}, DataType::FP32, Backend::HIP);
    for (int64_t start = 0; start < total; start += window_size) {
        const int64_t cnt = std::min<int64_t>(window_size, total - start);
        auto dst = result.slice_first_dim(start, cnt);
        impl_->upscale_into(frames.slice_first_dim(start, cnt), scale, dst);
    }
    return result;
}

} // namespace vidu
