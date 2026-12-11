#include "models/vidu_encoders.h"
#include "models/model_loader.h"
#include "models/vidu_avatar.h"
#include "core/hip_runtime_ctx.h"
#include "hip/gfx1151_wmma.h"
#include "hip/hip_ops.h"

#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vidu {
namespace {
using h3::Backend;
using h3::DataType;
using h3::Tensor;

constexpr int kChannels = VideoVae::channels;
constexpr std::array<float, kChannels> kMean{
    -.2289f, -.0052f, -.1323f, -.2339f, -.2799f, .0174f, .1838f, .1557f,
    -.1382f, .0542f, .2813f, .0891f, .1570f, -.0098f, .0375f, -.1825f,
    -.2246f, -.1207f, -.0698f, .5109f, .2665f, -.2108f, -.2158f, .2502f,
    -.2055f, -.0322f, .1109f, .1567f, -.0729f, .0899f, -.2799f, -.1230f,
    -.0313f, -.1649f, .0117f, .0723f, -.2839f, -.2083f, -.0520f, .3748f,
    .0152f, .1957f, .1433f, -.2944f, .3573f, -.0548f, -.1681f, -.0667f,
};
constexpr std::array<float, kChannels> kStd{
    .4765f, 1.0364f, .4514f, 1.1677f, .5313f, .4990f, .4818f, .5013f,
    .8158f, 1.0344f, .5894f, 1.0901f, .6885f, .6165f, .8454f, .4978f,
    .5759f, .3523f, .7135f, .6804f, .5833f, 1.4146f, .8986f, .5659f,
    .7069f, .5338f, .4889f, .4917f, .4069f, .4999f, .6866f, .4093f,
    .5709f, .6065f, .6415f, .4944f, .5726f, 1.2042f, .5458f, 1.6887f,
    .3971f, 1.0600f, .3943f, .5537f, .5444f, .4089f, .7468f, .7744f,
};

Tensor make_bf16_vec(const std::array<float, kChannels>& vals, bool invert) {
    Tensor cpu({kChannels}, DataType::BF16, Backend::CPU);
    auto* p = static_cast<uint16_t*>(cpu.data());
    for (int i = 0; i < kChannels; ++i) {
        p[i] = h3::float_to_bf16(invert ? (1.f / vals[i]) : vals[i]);
    }
    return cpu.to_hip();
}

} // namespace

struct VideoVae::Impl {
    std::unordered_map<std::string, Tensor> weights, history;
    std::unordered_set<std::string> packed_weights;
    Tensor center_bf16, std_bf16, inv_std_bf16;
    std::string prefix;
    bool decoder = false, ema = false, first = true;
    std::array<int64_t, 2> resolution{};

    Impl(const std::filesystem::path& path, bool is_decoder)
        : center_bf16(make_bf16_vec(kMean, false)),
          std_bf16(make_bf16_vec(kStd, false)),
          inv_std_bf16(make_bf16_vec(kStd, true)),
          decoder(is_decoder) {
        if (decoder) {
            auto config = path;
            config.replace_extension(".json");
            if (std::ifstream file(config); file) {
                ema = nlohmann::json::parse(file).value("use_ema", true);
            } else {
                ema = true;
            }
        }
        h3::SafetensorsLoader loader;
        if (!loader.load(path)) throw std::runtime_error("Cannot load Vidu video VAE checkpoint: " + path.string());
        for (const auto& key : loader.list_tensors()) {
            if (decoder && !key.starts_with(ema ? "model_ema.aestudent" : "ae.student.")) continue;
            Tensor t = loader.get_tensor_hip(key);
            if (t.dtype() == DataType::FP32) t = h3::hip::cast_fp32_to_bf16(t);
            else if (t.dtype() == DataType::FP16) t = h3::hip::cast_fp16_to_bf16(t);
            else if (t.dtype() != DataType::BF16)
                throw std::runtime_error("Unsupported Vidu video VAE weight dtype: " + key);
            // Convert conv weights to channels-last once at load time (OHWI for 4D, OTHWI for 5D).
            // For 3x3 / 3x3x3 convs with Cin % 32 == 0, pre-pack into [Kt*9, Cin/32, Cout, 32]
            // for 100% coalesced 4 KB weight bursts in direct_conv3d_chunk32_kernel.
            if (!key.ends_with("gamma")) {
                if (t.ndim() == 5) {
                    t = h3::hip::transpose_weight_oithw_to_othwi(t);
                    const int Cout = static_cast<int>(t.size(0));
                    const int Kt = static_cast<int>(t.size(1));
                    const int Kh = static_cast<int>(t.size(2));
                    const int Kw = static_cast<int>(t.size(3));
                    const int Cin = static_cast<int>(t.size(4));
                    if (h3::hip::wmma::supported() && (Kt == 1 || Kt == 3) && Kh == 3 && Kw == 3 &&
                        Cin >= 32 && (Cin % 32 == 0)) {
                        h3::hip::wmma::pack_conv3d_bf16_ck32_inplace(t.data(), Cout, Kt, Cin);
                        packed_weights.insert(key);
                    }
                } else if (t.ndim() == 4) {
                    t = h3::hip::transpose_weight_oihw_to_ohwi(t);
                    // Only pack 4D 3x3 convs on decoder (resample.1, stride=1 pad=1).
                    // Encoder 4D 3x3 convs use stride=2 (im2col path).
                    const int Cout = static_cast<int>(t.size(0));
                    const int Kh = static_cast<int>(t.size(1));
                    const int Kw = static_cast<int>(t.size(2));
                    const int Cin = static_cast<int>(t.size(3));
                    if (decoder && h3::hip::wmma::supported() && Kh == 3 && Kw == 3 &&
                        Cin >= 32 && (Cin % 32 == 0)) {
                        h3::hip::wmma::pack_conv3d_bf16_ck32_inplace(t.data(), Cout, 1, Cin);
                        packed_weights.insert(key);
                    }
                }
            } else {
                t = t.reshape({t.numel()});
            }
            weights.emplace(key, std::move(t));
        }
        prefix = decoder ? (ema ? "model_ema.aestudent" : "ae.student.") : "";
        weight(decoder ? "decoder.conv1.weight" : "encoder.conv1.weight");
    }

    std::string checkpoint_key(const std::string& name) const {
        auto key = name;
        if (ema) key.erase(std::remove(key.begin(), key.end(), '.'), key.end());
        return prefix + key;
    }

    const Tensor& weight(const std::string& name) const {
        auto it = weights.find(checkpoint_key(name));
        if (it == weights.end()) throw std::runtime_error("Missing Vidu video VAE tensor: " + name);
        return it->second;
    }

    Tensor norm_cl(const Tensor& x, const std::string& name, bool apply_silu) const {
        const auto& gamma = weight(name + ".gamma");
        const int C = static_cast<int>(x.size(x.ndim() - 1));
        const int64_t pixels = x.numel() / C;
        Tensor out(x.shape(), DataType::BF16, Backend::HIP);
        vae_rms_norm_bf16_cl(x.data(), gamma.data(), out.data(), pixels, C, apply_silu);
        return out;
    }

    // x: [N, H, W, Cin] -> [N, out_H, out_W, Cout]
    Tensor conv2(const Tensor& x, const std::string& name, int stride,
                 int pad_t, int pad_b, int pad_l, int pad_r) const {
        const bool packed = packed_weights.contains(checkpoint_key(name + ".weight"));
        return h3::hip::conv2d_bf16_nhwc(x, weight(name + ".weight"), weight(name + ".bias"),
                                         stride, pad_t, pad_b, pad_l, pad_r, packed);
    }

    // x: [1, T, H, W, Cin] -> [1, out_T, H, W, Cout]
    Tensor conv3(const Tensor& x, const std::string& name, bool cache = false) {
        const auto& kernel = weight(name + ".weight"); // [Cout, Kt, Kh, Kw, Cin]
        const bool packed = packed_weights.contains(checkpoint_key(name + ".weight"));
        // Fast exact path for single-frame uncached causal Conv3D (VideoVae::encode!):
        // When pad_front == Kt - 1 and cur_t == 1, frames 0..Kt-2 are identically zero,
        // so only the last temporal slice (kt = Kt - 1) contributes — 3x fewer FLOPs & weight reads!
        if (!cache && x.size(1) == 1 && kernel.size(1) > 1 && packed) {
            const int Cout = static_cast<int>(kernel.size(0));
            const int Kt = static_cast<int>(kernel.size(1));
            const int H = static_cast<int>(x.size(2));
            const int W = static_cast<int>(x.size(3));
            const int Cin = static_cast<int>(x.size(4));
            const size_t slice_elems = size_t(9) * Cin * Cout;
            const auto* w_last_kt = static_cast<const uint16_t*>(kernel.data()) + size_t(Kt - 1) * slice_elems;
            Tensor out({1, 1, H, W, Cout}, DataType::BF16, Backend::HIP);
            h3::hip::wmma::direct_conv3d_bf16_ndhwc(
                x.data(), w_last_kt, weight(name + ".bias").data(), out.data(),
                1, 1, H, W, Cin, Cout, 1, true, 0);
            return out;
        }
        int64_t front = kernel.size(1) - 1;
        Tensor previous;
        if (cache) {
            auto it = history.find(name);
            if (it != history.end() && it->second.defined()) previous = it->second;
        }
        const int64_t prev_t = previous.defined() ? previous.size(1) : 0;
        const int64_t cur_t = x.size(1);
        if (previous.defined()) front -= prev_t;
        const int64_t pad_front = std::max<int64_t>(front, 0);
        const int64_t drop = front < 0 ? -front : 0;
        const int64_t prev_used = std::max<int64_t>(prev_t - drop, 0);

        Tensor hidden = x;
        if (pad_front > 0 || prev_used > 0) {
            const int64_t H = x.size(2), W = x.size(3), C = x.size(4);
            const int64_t total_t = pad_front + prev_used + cur_t;
            hidden = Tensor({1, total_t, H, W, C}, DataType::BF16, Backend::HIP);
            const size_t frame_bytes = static_cast<size_t>(H * W * C) * 2;
            auto* dst = static_cast<char*>(hidden.data());
            if (pad_front > 0) {
                h3::hip_check(hipMemsetAsync(dst, 0, pad_front * frame_bytes, nullptr), "vae conv3 pad");
            }
            if (prev_used > 0) {
                const auto* src = static_cast<const char*>(previous.data()) + drop * frame_bytes;
                h3::hip_check(hipMemcpyAsync(dst + pad_front * frame_bytes, src, prev_used * frame_bytes,
                                             hipMemcpyDeviceToDevice, nullptr), "vae conv3 prev");
            }
            h3::hip_check(hipMemcpyAsync(dst + (pad_front + prev_used) * frame_bytes, x.data(),
                                         cur_t * frame_bytes, hipMemcpyDeviceToDevice, nullptr), "vae conv3 cur");
        }
        if (cache) {
            const int64_t keep = std::min<int64_t>(2, hidden.size(1));
            const int64_t start_t = hidden.size(1) - keep;
            const int64_t H = hidden.size(2), W = hidden.size(3), C = hidden.size(4);
            Tensor hist({1, keep, H, W, C}, DataType::BF16, Backend::HIP);
            const size_t frame_bytes = static_cast<size_t>(H * W * C) * 2;
            h3::hip_check(hipMemcpyAsync(hist.data(),
                                         static_cast<const char*>(hidden.data()) + start_t * frame_bytes,
                                         keep * frame_bytes, hipMemcpyDeviceToDevice, nullptr), "vae conv3 save hist");
            history[name] = std::move(hist);
        }
        const int py = static_cast<int>(kernel.size(2) / 2);
        const int px = static_cast<int>(kernel.size(3) / 2);
        return h3::hip::conv3d_bf16_ndhwc(hidden, kernel, weight(name + ".bias"), 0, py, px, packed);
    }

    Tensor temporal_up(const Tensor& x, const std::string& name) {
        if (first) return x;
        if (!history.contains(name) && x.size(1) == 1) {
            Tensor z(x.shape(), DataType::BF16, Backend::HIP);
            z.zero_();
            history[name] = std::move(z);
        }
        auto out = conv3(x, name, true); // [1, T, H, W, 2*C]
        const int frames = static_cast<int>(x.size(1));
        const int H = static_cast<int>(x.size(2));
        const int W = static_cast<int>(x.size(3));
        const int C = static_cast<int>(x.size(4));
        Tensor unpacked({1, frames * 2, H, W, C}, DataType::BF16, Backend::HIP);
        vae_temporal_unpack_bf16_cl(out.data(), unpacked.data(), frames, H, W, C);
        return unpacked;
    }

    Tensor residual(const Tensor& x, const std::string& group) {
        const auto name = group + ".residual.";
        const auto proj = group + ".shortcut";
        auto shortcut = weights.contains(checkpoint_key(proj + ".weight")) ? conv3(x, proj) : x;
        auto hidden = conv3(norm_cl(x, name + "0", true), name + "2", decoder);
        auto out = conv3(norm_cl(hidden, name + "3", true), name + "6", decoder);
        return h3::hip::add_bf16(out, shortcut);
    }

    Tensor middle(const Tensor& x, const std::string& name) {
        auto identity = residual(x, name + "0"); // [1, T, H, W, C]
        const auto group = name + "1";
        const int64_t frames = identity.size(1), H = identity.size(2), W = identity.size(3), C = identity.size(4);
        auto spatial = identity.reshape({frames, H, W, C});
        auto qkv = conv2(norm_cl(spatial, group + ".norm", false), group + ".to_qkv", 1, 0, 0, 0, 0);
        // qkv is [frames, H, W, 3*C] -> reshape to [frames, H*W, 3*C] -> split into Q, K, V [frames, 1, H*W, C]
        Tensor q, k, v;
        h3::hip::split_qkv_nhwc_bf16(qkv.reshape({frames, H * W, 3 * C}), q, k, v);
        auto attended = h3::hip::sdpa_bf16(q, k, v); // [frames, 1, H*W, C] -> already NHWC [frames, H, W, C]!
        auto projected = conv2(attended.reshape({frames, H, W, C}), group + ".proj", 1, 0, 0, 0, 0);
        auto added = h3::hip::add_bf16(projected.reshape({1, frames, H, W, C}), identity);
        return residual(added, name + "2");
    }

    Tensor encode(const Tensor& pixels) {
        // pixels: [1, 3, 1, H, W] FP32
        auto hidden = h3::hip::vae_encode_patchify_bf16_ndhwc(pixels); // [1, 1, H/2, W/2, 12]
        hidden = conv3(hidden, "encoder.conv1");
        for (int level = 0; level < 4; ++level) {
            const auto group = "encoder.downsamples." + std::to_string(level) + ".downsamples.";
            const auto input = hidden;
            for (int block = 0; block < 2; ++block)
                hidden = residual(hidden, group + std::to_string(block));
            const int spatial = level < 3 ? 2 : 1;
            const int temporal = (level == 1 || level == 2) ? 2 : 1;
            if (spatial == 2) {
                // constant_pad_nd({0, 1, 0, 1}) = pad_right=1, pad_bottom=1
                auto frames = hidden.reshape({hidden.size(1), hidden.size(2), hidden.size(3), hidden.size(4)});
                auto down = conv2(frames, group + "2.resample.1", 2, 0, 1, 0, 1);
                hidden = down.reshape({1, down.size(0), down.size(1), down.size(2), down.size(3)});
            }
            auto shortcut = h3::hip::vae_encode_shortcut_bf16_ndhwc(
                input, static_cast<int>(hidden.size(4)), spatial, temporal);
            hidden = h3::hip::add_bf16(hidden, shortcut);
        }
        hidden = middle(hidden, "encoder.middle.");
        hidden = conv3(norm_cl(hidden, "encoder.head.0", true), "encoder.head.2");
        hidden = conv3(hidden, "conv1");
        return h3::hip::vae_encode_finish_ndhwc_to_ncthw_fp32(hidden, center_bf16, inv_std_bf16, kChannels);
    }

    Tensor decode(const Tensor& latent) {
        // latent: [1, 48, T, H, W] FP32 or BF16
        const std::array<int64_t, 2> dims{latent.size(3), latent.size(4)};
        if (!first && resolution != dims) throw std::invalid_argument("Vidu video VAE stream changed resolution");
        resolution = dims;
        auto prepped = h3::hip::vae_decode_prep_ncthw_to_ndhwc_bf16(latent, center_bf16, std_bf16);
        auto projected = conv3(prepped, "conv2"); // [1, T, H, W, C]
        const int64_t total_lat_t = projected.size(1);
        const int64_t pH = projected.size(2), pW = projected.size(3), pC = projected.size(4);
        const size_t proj_frame_bytes = static_cast<size_t>(pH * pW * pC) * 2;

        std::vector<Tensor> decoded;
        decoded.reserve(static_cast<size_t>(total_lat_t));
        const bool prof = std::getenv("LOCAVATAR_PROFILE") != nullptr;
        double t_conv1 = 0, t_mid = 0, t_lvl[4] = {0, 0, 0, 0}, t_head = 0;
        auto now = [] { return std::chrono::steady_clock::now(); };
        auto ms_since = [](auto t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
        for (int64_t index = 0; index < total_lat_t; ++index) {
            if (prof) h3::gpu_sync();
            auto t0 = now();
            Tensor single_t({1, 1, pH, pW, pC}, DataType::BF16, Backend::HIP);
            h3::hip_check(hipMemcpyAsync(single_t.data(),
                                         static_cast<const char*>(projected.data()) + index * proj_frame_bytes,
                                         proj_frame_bytes, hipMemcpyDeviceToDevice, nullptr), "vae slice frame");
            auto hidden = conv3(single_t, "decoder.conv1", true);
            if (prof) { h3::gpu_sync(); t_conv1 += ms_since(t0); t0 = now(); }
            hidden = middle(hidden, "decoder.middle.");
            if (prof) { h3::gpu_sync(); t_mid += ms_since(t0); t0 = now(); }
            for (int level = 0; level < 4; ++level) {
                const auto group = "decoder.upsamples." + std::to_string(level) + ".upsamples.";
                const auto input = hidden;
                for (int block = 0; block < 3; ++block)
                    hidden = residual(hidden, group + std::to_string(block));
                if (level == 3) {
                    if (prof) { h3::gpu_sync(); t_lvl[level] += ms_since(t0); t0 = now(); }
                    break;
                }
                const int temporal = level < 2 ? 2 : 1;
                if (temporal == 2) hidden = temporal_up(hidden, group + "3.time_conv");
                const int64_t frames = hidden.size(1), H = hidden.size(2), W = hidden.size(3), C = hidden.size(4);
                auto up = h3::hip::upsample_nearest_2x_nhwc_bf16(hidden.reshape({frames, H, W, C}));
                auto conv_out = conv2(up, group + "3.resample.1", 1, 1, 1, 1, 1);
                hidden = conv_out.reshape({1, frames, H * 2, W * 2, conv_out.size(3)});
                const int skip_t = first ? (temporal - 1) : 0;
                vae_add_upsample_shortcut_bf16_cl(
                    input.data(), hidden.data(),
                    static_cast<int>(input.size(4)), static_cast<int>(hidden.size(4)),
                    static_cast<int>(input.size(1)), static_cast<int>(hidden.size(1)),
                    skip_t, temporal, static_cast<int>(H), static_cast<int>(W));
                if (prof) { h3::gpu_sync(); t_lvl[level] += ms_since(t0); t0 = now(); }
            }
            decoded.push_back(conv3(norm_cl(hidden, "decoder.head.0", true), "decoder.head.2", true));
            if (prof) { h3::gpu_sync(); t_head += ms_since(t0); }
            first = false;
        }
        if (prof) {
            std::fprintf(stderr, "[vae-prof] T=%lld | conv1=%.1fms mid=%.1fms L0=%.1fms L1=%.1fms L2=%.1fms L3=%.1fms head=%.1fms\n",
                         (long long)total_lat_t, t_conv1, t_mid, t_lvl[0], t_lvl[1], t_lvl[2], t_lvl[3], t_head);
        }

        int64_t total_frames = 0;
        for (const auto& entry : decoded) total_frames += entry.size(1);
        const int64_t out_h2 = decoded.front().size(2), out_w2 = decoded.front().size(3);
        Tensor output({total_frames, 3, out_h2 * 2, out_w2 * 2}, DataType::FP32, Backend::HIP);
        int64_t frame_offset = 0;
        for (const auto& entry : decoded) {
            const int f = static_cast<int>(entry.size(1));
            float* dst_ptr = static_cast<float*>(output.data()) + frame_offset * 3 * (out_h2 * 2) * (out_w2 * 2);
            vae_decode_finalize_bf16_cl_to_fp32_nchw(entry.data(), dst_ptr, f,
                                                     static_cast<int>(out_h2), static_cast<int>(out_w2));
            frame_offset += f;
        }
        return output;
    }

    void reset() {
        first = true;
        history.clear();
    }
};

VideoVae::VideoVae(const std::filesystem::path& checkpoint, bool decoder)
    : impl_(std::make_unique<Impl>(checkpoint, decoder)) {}

VideoVae::~VideoVae() = default;

Tensor VideoVae::encode(const Tensor& pixels) { return impl_->encode(pixels); }
Tensor VideoVae::decode(const Tensor& latent) { return impl_->decode(latent); }
bool VideoVae::is_first() const { return impl_->first; }
void VideoVae::reset() { impl_->reset(); }

} // namespace vidu
