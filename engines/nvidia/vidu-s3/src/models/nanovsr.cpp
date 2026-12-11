#include "models/nanovsr.h"
#include "cuda/h3_conv.h"
#include "models/model_loader.h"
#include "models/vidu_avatar.h"

#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <unordered_map>

namespace vidu {
namespace {
using Weights = std::unordered_map<std::string, at::Tensor>;

Weights load(const std::filesystem::path& path) {
    h3::SafetensorsLoader checkpoint;
    if (!checkpoint.load(path.string())) throw std::runtime_error("Cannot load NanoVSR Safetensors: " + path.string());
    Weights weights;
    for (const auto& name : checkpoint.list_tensors()) {
        auto value = checkpoint.get_tensor(name);
        if (value.dtype() != h3::DataType::FP32) throw std::runtime_error("Expected FP32 NanoVSR tensor: " + name);
        weights.emplace(name, at::from_blob(value.data(), value.shape(), at::kFloat).clone());
    }
    return weights;
}

struct Conv {
    at::Tensor weight, bias;
    at::Tensor operator()(const at::Tensor& input) const {
        const int padding = weight.size(2) / 2;
        return at::conv2d(input, weight, bias, {1, 1}, {padding, padding}, {1, 1}, 1);
    }
    void fused_lrelu_into(const at::Tensor& input, at::Tensor& out, float slope, void* stream) const {
        const int n = static_cast<int>(input.size(0));
        const int ci = static_cast<int>(input.size(1));
        const int h = static_cast<int>(input.size(2));
        const int w = static_cast<int>(input.size(3));
        const int co = static_cast<int>(weight.size(0));
        const int kh = static_cast<int>(weight.size(2));
        const int kw = static_cast<int>(weight.size(3));
        const int pad = kh / 2;
        if (input.is_contiguous(at::MemoryFormat::ChannelsLast) &&
            out.is_contiguous(at::MemoryFormat::ChannelsLast) &&
            h3::cuda::cudnn_conv2d_bias_lrelu_fp16_nhwc(
                input.data_ptr(), weight.data_ptr(), bias.data_ptr(), out.data_ptr(),
                n, ci, co, h, w, kh, kw, pad, slope, stream)) {
            return;
        }
        auto fallback = (*this)(input);
        at::leaky_relu_(fallback, slope);
        out.copy_(fallback);
    }
    at::Tensor fused_lrelu(const at::Tensor& input, float slope, void* stream) const {
        auto out = at::empty({input.size(0), weight.size(0), input.size(2), input.size(3)},
                             input.options(), at::MemoryFormat::ChannelsLast);
        fused_lrelu_into(input, out, slope, stream);
        return out;
    }
};

Conv upload(at::Tensor weight, at::Tensor bias, int device) {
    const auto opts = at::TensorOptions().device(at::Device(at::kCUDA, device)).dtype(at::kHalf);
    return {weight.to(opts).contiguous(at::MemoryFormat::ChannelsLast), bias.to(opts)};
}

Conv fuse(const Weights& state, const std::string& prefix, int device) {
    const auto fold = [&](const std::string& bn, const at::Tensor& kernel) {
        const auto gamma = state.at(bn + ".weight");
        const auto deviation = (state.at(bn + ".running_var") + 1e-5).sqrt();
        const auto bias = state.at(bn + ".bias") - state.at(bn + ".running_mean") * gamma / deviation;
        return std::pair{kernel * (gamma / deviation).view({-1, 1, 1, 1}), bias};
    };
    const auto [dense, dense_bias] = fold(prefix + ".rbr_dense.1", state.at(prefix + ".rbr_dense.0.weight"));
    const auto [point, point_bias] = fold(prefix + ".rbr_1x1.1", state.at(prefix + ".rbr_1x1.0.weight"));
    auto kernel = dense + at::constant_pad_nd(point, {1, 1, 1, 1});
    auto bias = dense_bias + point_bias;
    const auto identity = prefix + ".rbr_identity";
    if (state.contains(identity + ".weight")) {
        auto basis = at::eye(dense.size(0), at::TensorOptions().dtype(at::kFloat)).view({dense.size(0), dense.size(0), 1, 1});
        const auto [skip, skip_bias] = fold(identity, at::constant_pad_nd(basis, {1, 1, 1, 1}));
        kernel += skip;
        bias += skip_bias;
    }
    return upload(kernel, bias, device);
}

// Average pooling one 2x2 phase tile after the RGB convolution is a single
// convolution on the four channels produced for each PixelShuffle phase.
at::Tensor fold_rgb_downsample(const at::Tensor& weight) {
    const auto out_channels = weight.size(0), channels = weight.size(1);
    auto folded = at::zeros({out_channels, channels, 4, 3, 3}, weight.options());
    for (int phase_y = 0; phase_y < 2; ++phase_y) {
        for (int phase_x = 0; phase_x < 2; ++phase_x) {
            for (int ky = 0; ky < 3; ++ky) {
                for (int kx = 0; kx < 3; ++kx) {
                    const int y = phase_y + ky + 1, x = phase_x + kx + 1;
                    folded.select(2, y % 2 * 2 + x % 2).select(2, y / 2).select(2, x / 2)
                        .add_(weight.select(2, ky).select(2, kx), 0.25);
                }
            }
        }
    }
    return folded.flatten(1, 2);
}
}

struct NanoVsr::Impl {
    int device = 0;
    Conv extract, merge, first, second, image, image_2x;
    std::array<std::vector<Conv>, 2> recurrent;
    at::Tensor first_slope, second_slope, second_slope_per_phase;
    at::Tensor merge_w0_t, merge_w1_t, merge_bias;
    float first_slope_scalar = 0.f, second_slope_scalar = 0.f;
    bool first_scalar = false, second_scalar = false, merge_is_1x1 = false;

    explicit Impl(const Weights& weights) {
        cudaGetDevice(&device);
        c10::cuda::CUDAGuard guard(device);
        const auto conv = [&](const std::string& key) { return upload(weights.at(key + ".weight"), weights.at(key + ".bias"), device); };
        extract = fuse(weights, "feat_extract", device);
        if (extract.weight.size(0) != 48) throw std::invalid_argument("Expected NanoVSR-644k weights");
        for (size_t direction = 0; direction < recurrent.size(); ++direction) {
            const std::string name = direction ? "backward_net." : "forward_net.";
            for (int block = 0; block < 12; ++block)
                recurrent[direction].push_back(fuse(weights, name + std::to_string(block), device));
        }
        merge = conv("fusion");
        const auto& mw = weights.at("fusion.weight");
        if (mw.size(2) == 1 && mw.size(3) == 1 && mw.size(1) == 96) {
            merge_is_1x1 = true;
            auto w2d = mw.squeeze(3).squeeze(2).to(at::kCUDA, at::kHalf);
            merge_w0_t = w2d.narrow(1, 0, 48).transpose(0, 1).contiguous();
            merge_w1_t = w2d.narrow(1, 48, 48).transpose(0, 1).contiguous();
            merge_bias = weights.at("fusion.bias").to(at::kCUDA, at::kHalf);
        }
        first = conv("upsample1.conv");
        second = conv("upsample2.conv");
        image = conv("conv_last");
        image_2x = upload(fold_rgb_downsample(weights.at("conv_last.weight")), weights.at("conv_last.bias"), device);
        const auto half_opts = at::TensorOptions().device(at::Device(at::kCUDA, device)).dtype(at::kHalf);
        const auto& fs = weights.at("upsample1.prelu.weight");
        const auto& ss = weights.at("upsample2.prelu.weight");
        first_scalar = fs.numel() == 1;
        second_scalar = ss.numel() == 1;
        if (first_scalar) first_slope_scalar = fs.item<float>();
        if (second_scalar) second_slope_scalar = ss.item<float>();
        first_slope = fs.to(half_opts);
        second_slope = ss.to(half_opts);
        second_slope_per_phase = second_slope.numel() == 1 ? second_slope : at::repeat_interleave(second_slope, 4);
    }
    struct Scratch {
        int64_t len = 0, h = 0, w = 0;
        at::Tensor buf_a, buf_b, merged, joined;
        std::array<at::Tensor, 2> context;
        at::Tensor first_strip, shuf_strip, sec_strip;
        at::Tensor first_full, shuf_full, sec_full;
    };
    mutable Scratch scratch;

    void ensure_scratch(int64_t length, int64_t height, int64_t width, int feat_c, int c1_out, int c2_out, bool tiled) const {
        if (scratch.len == length && scratch.h == height && scratch.w == width &&
            scratch.buf_a.defined() && (tiled ? scratch.sec_strip.defined() : scratch.shuf_full.defined())) {
            return;
        }
        const auto opts = at::TensorOptions().device(at::kCUDA).dtype(at::kHalf);
        scratch.len = length;
        scratch.h = height;
        scratch.w = width;
        scratch.buf_a = at::empty({1, feat_c, height, width}, opts, at::MemoryFormat::ChannelsLast);
        scratch.buf_b = at::empty({1, feat_c, height, width}, opts, at::MemoryFormat::ChannelsLast);
        scratch.context[0] = at::empty({length, feat_c, height, width}, opts, at::MemoryFormat::ChannelsLast);
        scratch.context[1] = at::empty({length, feat_c, height, width}, opts, at::MemoryFormat::ChannelsLast);
        if (merge_is_1x1) {
            scratch.merged = at::empty({1, feat_c, height, width}, opts, at::MemoryFormat::ChannelsLast);
        } else {
            scratch.joined = at::empty({1, feat_c * 2, height, width}, opts, at::MemoryFormat::ChannelsLast);
        }
        if (tiled) {
            const int64_t strip_h = height / 4;
            scratch.first_strip = at::empty({1, c1_out * 4, strip_h + 4, width}, opts, at::MemoryFormat::ChannelsLast);
            scratch.shuf_strip = at::empty({1, c1_out, (strip_h + 2) * 2, width * 2}, opts, at::MemoryFormat::ChannelsLast);
            scratch.sec_strip = at::empty({1, c2_out, (strip_h + 2) * 2, width * 2}, opts, at::MemoryFormat::ChannelsLast);
        } else {
            scratch.first_full = at::empty({1, c1_out * 4, height, width}, opts, at::MemoryFormat::ChannelsLast);
            scratch.shuf_full = at::empty({1, c1_out, height * 2, width * 2}, opts, at::MemoryFormat::ChannelsLast);
            scratch.sec_full = at::empty({1, c2_out, height * 2, width * 2}, opts, at::MemoryFormat::ChannelsLast);
        }
    }

    void upscale_into(const at::Tensor& frames, int scale, at::Tensor& result) const {
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        const auto inputs = ((frames.clamp(-1, 1) + 1) * 0.5).to(at::kHalf);
        const auto inputs_cl = inputs.contiguous(at::MemoryFormat::ChannelsLast);
        const auto length = frames.size(0);
        const auto height = frames.size(2), width = frames.size(3);
        const int feat_c = static_cast<int>(extract.weight.size(0));
        // Run feature extraction at N=1 per frame so cuDNN compiles a single plan regardless of window length.
        auto features = at::empty({length, feat_c, height, width}, inputs_cl.options(), at::MemoryFormat::ChannelsLast);
        for (int64_t frame = 0; frame < length; ++frame) {
            auto src = inputs_cl.narrow(0, frame, 1);
            auto dst = features.narrow(0, frame, 1);
            extract.fused_lrelu_into(src, dst, 0.1f, stream);
        }
        const int c1_out = static_cast<int>(first.weight.size(0) / 4);
        const int c2_out = static_cast<int>(second.weight.size(0));
        const bool tiled = (scale == 2 && height >= 320 && height % 4 == 0);
        ensure_scratch(length, height, width, feat_c, c1_out, c2_out, tiled);

        const size_t num_blocks = recurrent[0].size();
        for (size_t direction = 0; direction < 2; ++direction) {
            at::Tensor prev_out;
            for (int64_t position = 0; position < length; ++position) {
                const auto index = direction ? length - position - 1 : position;
                auto feat_i = features.narrow(0, index, 1);
                at::Tensor cur_in;
                if (position == 0) {
                    cur_in = feat_i;
                } else {
                    at::add_out(scratch.buf_a, feat_i, prev_out);
                    cur_in = scratch.buf_a;
                }
                auto dst_ctx = scratch.context[direction].narrow(0, index, 1);
                for (size_t b = 0; b < num_blocks; ++b) {
                    const bool last = (b + 1 == num_blocks);
                    at::Tensor& cur_out = last ? dst_ctx : ((b % 2 == 0) ? scratch.buf_b : scratch.buf_a);
                    recurrent[direction][b].fused_lrelu_into(cur_in, cur_out, 0.1f, stream);
                    cur_in = cur_out;
                }
                prev_out = dst_ctx;
            }
        }

        const auto cl_opts = at::TensorOptions().device(at::kCUDA).dtype(at::kHalf);
        const auto inputs_nchw = inputs.contiguous();
        const int64_t in_pixels = height * width;
        const std::array<int64_t, 2> output_size{height * scale, width * scale};
        for (int64_t frame = 0; frame < length; ++frame) {
            auto c0 = scratch.context[0].narrow(0, frame, 1);
            auto c1 = scratch.context[1].narrow(0, frame, 1);
            at::Tensor hidden;
            if (merge_is_1x1) {
                auto a2d = at::from_blob(c0.data_ptr(), {in_pixels, feat_c}, cl_opts);
                auto b2d = at::from_blob(c1.data_ptr(), {in_pixels, feat_c}, cl_opts);
                auto m2d = at::from_blob(scratch.merged.data_ptr(), {in_pixels, feat_c}, cl_opts);
                at::addmm_out(m2d, merge_bias, a2d, merge_w0_t);
                m2d.addmm_(b2d, merge_w1_t);
                hidden = scratch.merged;
            } else {
                vidu::concat_nhwc_fp16(c0.data_ptr(), c1.data_ptr(), scratch.joined.data_ptr(), in_pixels, feat_c, stream);
                hidden = merge(scratch.joined);
            }

            if (tiled) {
                const int64_t strip_h = height / 4;
                const void* in_frame_ptr = inputs_nchw.narrow(0, frame, 1).data_ptr();
                float* out_frame_ptr = result.narrow(0, frame, 1).data_ptr<float>();
                for (int s = 0; s < 4; ++s) {
                    const int64_t h0 = s * strip_h;
                    const int64_t top1 = (h0 > 0) ? 2 : 0;
                    const int64_t bot1 = (h0 + strip_h < height) ? 2 : 0;
                    const int64_t in_h1 = strip_h + top1 + bot1;
                    const int64_t drop_top = (top1 > 0) ? 1 : 0;
                    const int64_t drop_bot = (bot1 > 0) ? 1 : 0;
                    const int64_t exact_h1 = in_h1 - drop_top - drop_bot;
                    const int64_t shuf_h = exact_h1 * 2;
                    const int64_t sec_exact_h = shuf_h - drop_top - drop_bot;

                    auto in_slice = hidden.narrow(2, h0 - top1, in_h1);
                    auto first_out = scratch.first_strip.narrow(2, 0, in_h1);
                    auto shuf_out = scratch.shuf_strip.narrow(2, 0, shuf_h);
                    auto sec_out = scratch.sec_strip.narrow(2, 0, shuf_h);

                    if (first_scalar) {
                        first.fused_lrelu_into(in_slice, first_out, first_slope_scalar, stream);
                        auto first_exact = first_out.narrow(2, drop_top, exact_h1);
                        vidu::pixel_shuffle_2x_prelu_nhwc_fp16(
                            first_exact.data_ptr(), nullptr, shuf_out.data_ptr(),
                            1, c1_out, static_cast<int>(exact_h1), static_cast<int>(width), 0, stream);
                    } else {
                        auto ftmp = first(in_slice).contiguous(at::MemoryFormat::ChannelsLast);
                        auto first_exact = ftmp.narrow(2, drop_top, exact_h1);
                        vidu::pixel_shuffle_2x_prelu_nhwc_fp16(
                            first_exact.data_ptr(), first_slope.data_ptr(), shuf_out.data_ptr(),
                            1, c1_out, static_cast<int>(exact_h1), static_cast<int>(width),
                            static_cast<int>(first_slope.numel()), stream);
                    }

                    if (second_scalar) {
                        second.fused_lrelu_into(shuf_out, sec_out, second_slope_scalar, stream);
                    } else {
                        auto stmp = second(shuf_out).contiguous(at::MemoryFormat::ChannelsLast);
                        sec_out.copy_(stmp);
                        if (c2_out % 8 == 0) {
                            vidu::prelu_inplace_nhwc_fp16(
                                sec_out.data_ptr(), second_slope_per_phase.data_ptr(),
                                shuf_h * (width * 2), c2_out,
                                static_cast<int>(second_slope_per_phase.numel()), stream);
                        } else {
                            sec_out.copy_(at::prelu(sec_out, second_slope_per_phase));
                        }
                    }

                    auto sec_exact = sec_out.narrow(2, drop_top, sec_exact_h);
                    auto img_strip = image_2x(sec_exact).contiguous(at::MemoryFormat::ChannelsLast);
                    vidu::nanovsr_finalize_2x_fp16_to_fp32_nchw(
                        img_strip.data_ptr(), in_frame_ptr, out_frame_ptr,
                        static_cast<int>(height), static_cast<int>(width), stream,
                        static_cast<int>(h0 * 2), static_cast<int>(strip_h * 2), static_cast<int>(drop_top));
                }
            } else {
                if (first_scalar) {
                    first.fused_lrelu_into(hidden, scratch.first_full, first_slope_scalar, stream);
                    vidu::pixel_shuffle_2x_prelu_nhwc_fp16(
                        scratch.first_full.data_ptr(), nullptr, scratch.shuf_full.data_ptr(),
                        1, c1_out, static_cast<int>(height), static_cast<int>(width), 0, stream);
                } else {
                    auto ftmp = first(hidden).contiguous(at::MemoryFormat::ChannelsLast);
                    vidu::pixel_shuffle_2x_prelu_nhwc_fp16(
                        ftmp.data_ptr(), first_slope.data_ptr(), scratch.shuf_full.data_ptr(),
                        1, c1_out, static_cast<int>(height), static_cast<int>(width),
                        static_cast<int>(first_slope.numel()), stream);
                }
                if (scale == 2) {
                    if (second_scalar) {
                        second.fused_lrelu_into(scratch.shuf_full, scratch.sec_full, second_slope_scalar, stream);
                    } else {
                        auto stmp = second(scratch.shuf_full).contiguous(at::MemoryFormat::ChannelsLast);
                        scratch.sec_full.copy_(stmp);
                        if (c2_out % 8 == 0) {
                            vidu::prelu_inplace_nhwc_fp16(
                                scratch.sec_full.data_ptr(), second_slope_per_phase.data_ptr(),
                                (height * 2) * (width * 2), c2_out,
                                static_cast<int>(second_slope_per_phase.numel()), stream);
                        } else {
                            scratch.sec_full.copy_(at::prelu(scratch.sec_full, second_slope_per_phase));
                        }
                    }
                    auto img_out = image_2x(scratch.sec_full).contiguous(at::MemoryFormat::ChannelsLast);
                    vidu::nanovsr_finalize_2x_fp16_to_fp32_nchw(
                        img_out.data_ptr(), inputs_nchw.narrow(0, frame, 1).data_ptr(),
                        result.narrow(0, frame, 1).data_ptr<float>(),
                        static_cast<int>(height), static_cast<int>(width), stream);
                } else {
                    auto stmp = second(scratch.shuf_full).contiguous(at::MemoryFormat::ChannelsLast);
                    auto output = image(at::prelu(at::pixel_shuffle(stmp, 2), second_slope));
                    output.add_(at::upsample_bilinear2d(inputs_nchw.narrow(0, frame, 1), output_size, false,
                                                        double(scale), double(scale)));
                    result.narrow(0, frame, 1).copy_(output.to(at::kFloat).mul_(2.0).sub_(1.0));
                }
            }
        }
    }
};

NanoVsr::NanoVsr(const std::filesystem::path& checkpoint) : impl_(std::make_unique<Impl>(load(checkpoint))) {}
NanoVsr::~NanoVsr() = default;

at::Tensor NanoVsr::upscale(const at::Tensor& frames, int scale) const {
    c10::InferenceMode inference;
    c10::cuda::CUDAGuard guard(impl_->device);
    if (!frames.is_cuda() || frames.dim() != 4 || frames.size(1) != 3 || frames.size(0) < 1 || (scale != 2 && scale != 4))
        throw std::invalid_argument("Expected CUDA RGB frames and NanoVSR scale 2 or 4");
    const auto length = frames.size(0), height = frames.size(2), width = frames.size(3);
    auto result = at::empty({length, 3, height * scale, width * scale},
                            at::TensorOptions().device(at::Device(at::kCUDA, impl_->device)).dtype(at::kFloat));
    impl_->upscale_into(frames, scale, result);
    return result;
}

at::Tensor NanoVsr::upscale_windows(const at::Tensor& frames, int scale, int window_size) const {
    c10::InferenceMode inference;
    if (!frames.is_cuda() || frames.dim() != 4 || frames.size(1) != 3 || frames.size(0) < 1 || (scale != 2 && scale != 4))
        throw std::invalid_argument("Expected CUDA RGB frames and NanoVSR scale 2 or 4");
    c10::cuda::CUDAGuard guard(impl_->device);
    const int64_t total = frames.size(0);
    if (window_size < 1 || total <= window_size) return upscale(frames, scale);
    const auto height = frames.size(2), width = frames.size(3);
    auto result = at::empty({total, 3, height * scale, width * scale},
                            at::TensorOptions().device(at::Device(at::kCUDA, impl_->device)).dtype(at::kFloat));
    int64_t start = 0;
    for (const auto& window : frames.split(window_size)) {
        auto out_slice = result.narrow(0, start, window.size(0));
        impl_->upscale_into(window, scale, out_slice);
        start += window.size(0);
    }
    return result;
}
}
