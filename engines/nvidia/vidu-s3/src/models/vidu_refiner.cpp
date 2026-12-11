#include "models/vidu_avatar.h"

#include "cuda/flash_attention.h"
#ifdef LOCRAFT_VIDU_USE_ATEN
#include "models/vidu_backbone_aten.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <nlohmann/json.hpp>
#include <openssl/sha.h>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace vidu {
using h3::Backend;
using h3::DataType;

namespace {
int refiner_sage_mode() {
    static const int mode = [] {
        const char* v = std::getenv("VIDU_SAGE_ATTN");
        return v ? std::atoi(v) : 0;
    }();
    return mode;
}

bool valid_fp32(const Tensor& value) {
    return value.backend() == Backend::CUDA && value.dtype() == DataType::FP32 &&
           value.is_contiguous() && value.data() && value.numel() > 0;
}

void check_cuda_ref(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int current_device_major_ref() {
    int dev = 0, major = 8;
    check_cuda_ref(cudaGetDevice(&dev));
    check_cuda_ref(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    return major;
}

std::vector<int> choose_refiner_devices() {
    int count = 1;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 1) return {0};
    if (const char* env = std::getenv("LOCAVATAR_REFINER_DEVICES"); env && *env) {
        std::vector<int> list;
        std::stringstream ss(env);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                int d = std::stoi(item);
                if (d >= 0 && d < count) list.push_back(d);
            }
        }
        if (!list.empty()) return list;
    }
    size_t free_mem = 0, total_mem = 0;
    check_cuda_ref(cudaSetDevice(0));
    check_cuda_ref(cudaMemGetInfo(&free_mem, &total_mem));
    constexpr size_t single_gpu_threshold = size_t{20} << 30;
    if (total_mem >= single_gpu_threshold) return {0};
    std::vector<int> all(count);
    for (int i = 0; i < count; ++i) all[i] = i;
    return all;
}

// Env-gated per-section timing for the refiner. Sections are delimited on the host clock after
// synchronising every device the refiner owns, because its blocks are sharded across more than
// one GPU and CUDA events are bound to the device they were created on. Fully inert unless
// LOCAVATAR_REFINER_PROFILE is set.
struct RefProf {
    static bool on() {
        static const bool enabled = std::getenv("LOCAVATAR_REFINER_PROFILE") != nullptr;
        return enabled;
    }
    std::chrono::steady_clock::time_point mark = std::chrono::steady_clock::now();
    std::vector<const char*> names;
    std::vector<double> ms;
    void begin(const std::vector<int>& devices) {
        if (!on()) return;
        int previous = 0;
        cudaGetDevice(&previous);
        for (int device : devices) {
            if (cudaSetDevice(device) != cudaSuccess) continue;
            cudaDeviceSynchronize();
        }
        cudaSetDevice(previous);
        names.clear();
        ms.clear();
        mark = std::chrono::steady_clock::now();
    }
    void lap(const std::vector<int>& devices, const char* name) {
        if (!on()) return;
        int previous = 0;
        cudaGetDevice(&previous);
        for (int device : devices) {
            if (cudaSetDevice(device) != cudaSuccess) continue;
            cudaDeviceSynchronize();
        }
        cudaSetDevice(previous);
        const auto now = std::chrono::steady_clock::now();
        names.push_back(name);
        ms.push_back(std::chrono::duration<double, std::milli>(now - mark).count());
        mark = now;
    }
    void report(const char* tag) {
        if (!on()) return;
        double total = 0;
        for (double value : ms) total += value;
        for (size_t index = 0; index < names.size(); ++index)
            std::fprintf(stderr, "[ref-prof] %-6s %-18s %8.2f ms (%4.1f%%)\n", tag, names[index], ms[index],
                         100.0 * ms[index] / total);
        std::fprintf(stderr, "[ref-prof] %-6s %-18s %8.2f ms\n", tag, "TOTAL", total);
        names.clear();
        ms.clear();
        mark = std::chrono::steady_clock::now();
    }
};

RefProf& ref_prof() {
    static thread_local RefProf profiler;
    return profiler;
}

void copy_rows(Tensor& output, int64_t output_offset, int64_t output_pitch,
               const Tensor& input, int64_t input_offset, int64_t input_pitch, int64_t columns, int64_t rows) {
    const auto status = cudaMemcpy2DAsync(static_cast<float*>(output.data()) + output_offset, output_pitch * sizeof(float),
        static_cast<const float*>(input.data()) + input_offset, input_pitch * sizeof(float), columns * sizeof(float),
        rows, cudaMemcpyDeviceToDevice);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

uint64_t frame_seed(int64_t seed, int64_t frame) {
    const auto key = "astra-windowed-refiner-v1:" + std::to_string(seed) + ":" + std::to_string(frame);
    std::array<unsigned char, SHA256_DIGEST_LENGTH> digest;
    if (!SHA256(reinterpret_cast<const unsigned char*>(key.data()), key.size(), digest.data()))
        throw std::runtime_error("Cannot hash Vidu Refiner seed");
    uint64_t result = 0;
    for (size_t index = 0; index < sizeof(result); ++index) result |= uint64_t(digest[index]) << (8 * index);
    return result & INT64_MAX;
}

Tensor weight(h3::SafetensorsLoader& checkpoint, const std::string& key, const std::vector<int64_t>& shape) {
    if (checkpoint.tensor_dtype(key) != DataType::BF16 || checkpoint.tensor_shape(key) != shape)
        throw std::runtime_error("Invalid Vidu Refiner weight: " + key);
    return checkpoint.get_tensor_cuda(key);
}

struct Linear {
    Tensor matrix, bias;
    Linear(h3::SafetensorsLoader& checkpoint, const std::string& prefix, int input, int output)
        : matrix(weight(checkpoint, prefix + ".weight", {output, input})),
          bias(weight(checkpoint, prefix + ".bias", {output})) {}

    Tensor forward(const Tensor& input) const { return kernels::bf16_linear(input, matrix, bias); }
};

struct Embedding {
    Linear linear;
    Tensor scale;
    Embedding(h3::SafetensorsLoader& checkpoint, const std::string& prefix, int input, int hidden)
        : linear(checkpoint, prefix + ".0", input, hidden), scale(weight(checkpoint, prefix + ".1.weight", {hidden})) {}

    Tensor forward(const Tensor& input) const { return kernels::rms(linear.forward(input), scale); }
};

Tensor timestep(h3::SafetensorsLoader& checkpoint, int hidden) {
    Tensor features({2, 256}, DataType::BF16, Backend::CPU);
    auto* buffer = static_cast<uint16_t*>(features.data());
    for (int row = 0; row < 2; ++row) {
        for (int index = 0; index < 128; ++index) {
            const float angle = row * 500.f * std::exp(-std::log(10000.f) * index / 128.f);
            const auto bf16 = [](float value) {
                uint32_t bits;
                std::memcpy(&bits, &value, sizeof(bits));
                return uint16_t((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
            };
            buffer[row * 256 + index] = bf16(std::cos(angle));
            buffer[row * 256 + 128 + index] = bf16(std::sin(angle));
        }
    }
    const Linear first(checkpoint, "timestep_embed.linear1", 256, hidden);
    const Linear second(checkpoint, "timestep_embed.linear2", hidden, hidden);
    return kernels::silu(second.forward(kernels::silu(first.forward(features.to_cuda()))));
}

std::array<Tensor, 4> adaln(h3::SafetensorsLoader& checkpoint, const std::string& prefix,
                          const Tensor& embedding, int hidden) {
    const Linear linear(checkpoint, prefix, hidden, hidden * 4);
    const auto table = kernels::modulation(linear.forward(embedding), true);
    const auto bytes = size_t(hidden) * sizeof(float);
    std::array<Tensor, 4> output;
    for (int index = 0; index < 4; ++index) {
        output[index] = Tensor({embedding.size(0), hidden}, DataType::FP32, Backend::CUDA);
        const auto* src = static_cast<const float*>(table.data()) + index * hidden;
        const auto status = cudaMemcpy2DAsync(output[index].data(), bytes, src, bytes * 4, bytes,
                                              embedding.size(0), cudaMemcpyDeviceToDevice);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    return output;
}

struct RefinerBranch {
    PackedProjection qkv, project, fc1, fc2;
    Tensor qnorm, knorm;
    std::array<Tensor, 4> modulation;

    RefinerBranch(h3::SafetensorsLoader& checkpoint, const std::string& prefix, const std::string& modality,
                  const Tensor& embedding, int hidden, int ffn, ProjectionCache cache, bool cached = false)
        : qkv(cached ? PackedProjection::from_cache(checkpoint, prefix + ".self_attention." + modality + "_qkv", false)
                     : PackedProjection(checkpoint, prefix + ".self_attention." + modality + "_qkv", cache)),
          project(cached ? PackedProjection::from_cache(checkpoint, prefix + ".self_attention." + modality + "_proj", false)
                         : PackedProjection(checkpoint, prefix + ".self_attention." + modality + "_proj", cache)),
          fc1(cached ? PackedProjection::from_cache(checkpoint, prefix + "." + modality + "_mlp.linear_fc1", false)
                     : PackedProjection(checkpoint, prefix + "." + modality + "_mlp.linear_fc1", cache)),
          fc2(cached ? PackedProjection::from_cache(checkpoint, prefix + "." + modality + "_mlp.linear_fc2", false)
                     : PackedProjection(checkpoint, prefix + "." + modality + "_mlp.linear_fc2", cache)),
          qnorm(weight(checkpoint, prefix + ".self_attention." + (modality == "a" ? "a_" : "") + "q_layernorm.weight", {128})),
          knorm(weight(checkpoint, prefix + ".self_attention." + (modality == "a" ? "a_" : "") + "k_layernorm.weight", {128})) {
        if (cached) {
            for (int k = 0; k < 4; ++k) {
                modulation[k] = checkpoint.get_tensor_cuda(
                    "__cache__." + prefix + "." + modality + ".mod." + std::to_string(k));
            }
        } else {
            modulation = adaln(checkpoint, prefix + "." + modality + "_adamod.modulate_proj", embedding, hidden);
        }
        if (qkv.is_int4() || project.is_int4() || fc1.is_int4() || fc2.is_int4() ||
            qkv.input_width() != hidden || qkv.output_width() != hidden * 3 || project.input_width() != hidden ||
            project.output_width() != hidden || fc1.input_width() != hidden || fc1.output_width() != ffn * 2 ||
            fc2.input_width() != ffn || fc2.output_width() != hidden)
            throw std::runtime_error("Invalid packed projection dimensions: " + prefix);
    }

    void export_cached(const std::string& prefix, const std::string& modality,
                       std::vector<std::pair<std::string, Tensor>>& out) const {
        qkv.export_cached(prefix + ".self_attention." + modality + "_qkv", out);
        project.export_cached(prefix + ".self_attention." + modality + "_proj", out);
        fc1.export_cached(prefix + "." + modality + "_mlp.linear_fc1", out);
        fc2.export_cached(prefix + "." + modality + "_mlp.linear_fc2", out);
        out.emplace_back(prefix + ".self_attention." + (modality == "a" ? "a_" : "") + "q_layernorm.weight", qnorm);
        out.emplace_back(prefix + ".self_attention." + (modality == "a" ? "a_" : "") + "k_layernorm.weight", knorm);
        for (int k = 0; k < 4; ++k) {
            out.emplace_back("__cache__." + prefix + "." + modality + ".mod." + std::to_string(k), modulation[k]);
        }
    }

    Tensor forward_mlp(const Tensor& residual, const Tensor& attention, int prefix,
                       Tensor* deferred_proj = nullptr, Tensor* deferred_res = nullptr) const {
        constexpr int64_t tile_rows = 4096;
        if (residual.size(0) <= tile_rows && (fc1.is_mxfp8() || fc1.is_w8())) {
            auto [updated, expanded] = fc1.forward_rms_residual(
                project.forward(attention), residual, modulation[1], modulation[2], prefix);
            auto fc2_out = fc2.forward_swiglu(expanded);
            if (deferred_proj && deferred_res) {
                *deferred_proj = std::move(fc2_out);
                *deferred_res = std::move(updated);
                return {};
            }
            return kernels::rms(fc2_out, modulation[3], prefix, updated);
        }
        auto updated = kernels::rms(project.forward(attention), modulation[1], prefix, residual);
        const auto apply_mlp = [&](const Tensor& rows, int start) {
            const auto expanded = (start == 0 && (fc1.is_mxfp8() || fc1.is_w8()))
                ? fc1.forward_rms(rows, modulation[2], prefix)
                : fc1.forward(kernels::rms(rows, modulation[2], prefix, {}, start));
            return kernels::rms(fc2.forward_swiglu(expanded), modulation[3], prefix, rows, start);
        };

        if (updated.size(0) <= tile_rows) return apply_mlp(updated, 0);
        Tensor result(updated.shape(), DataType::BF16, Backend::CUDA);
        for (int64_t start = 0; start < updated.size(0); start += tile_rows) {
            const int64_t count = std::min(tile_rows, updated.size(0) - start);
            const auto part = apply_mlp(updated.slice_first_dim(start, count), start);
            auto target = result.slice_first_dim(start, count);
            const auto status = cudaMemcpyAsync(target.data(), part.data(), part.size_bytes(), cudaMemcpyDeviceToDevice);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
        return result;
    }
};

struct RefinerBlock {
    RefinerBranch video, audio;

    RefinerBlock(h3::SafetensorsLoader& checkpoint, int index, const Tensor& embedding, int hidden, int ffn,
                 ProjectionCache cache, bool cached = false)
        : video(checkpoint, "vidu_blocks." + std::to_string(index), "x", embedding, hidden, ffn, cache, cached),
          audio(checkpoint, "vidu_blocks." + std::to_string(index), "a",
                cached ? Tensor{} : embedding.slice_first_dim(0, 1), hidden, ffn, cache, cached) {}

    void export_cached(int index, std::vector<std::pair<std::string, Tensor>>& out) const {
        const std::string p = "vidu_blocks." + std::to_string(index);
        video.export_cached(p, "x", out);
        audio.export_cached(p, "a", out);
    }

    void forward(Tensor& visual, Tensor& sound, Tensor& query, Tensor& key, Tensor& value,
                 int prefix, const std::pair<Tensor, Tensor>& video_rope, const std::pair<Tensor, Tensor>& audio_rope,
                 bool update_audio, Tensor& v_def_proj, Tensor& v_def_res, const Tensor* prev_v_mod3,
                 Tensor& a_def_proj, Tensor& a_def_res, const Tensor* prev_a_mod3, bool defer_next) const {
        const int tokens = v_def_res.data() ? v_def_res.size(0) : visual.size(0);
        {
            Tensor input;
            if (v_def_proj.data() && prev_v_mod3 && (video.qkv.is_mxfp8() || video.qkv.is_w8())) {
                std::tie(visual, input) = video.qkv.forward_rms_residual(
                    v_def_proj, v_def_res, *prev_v_mod3, video.modulation[0], prefix);
                v_def_proj = {};
                v_def_res = {};
            } else {
                input = (video.qkv.is_mxfp8() || video.qkv.is_w8())
                    ? video.qkv.forward_rms(visual, video.modulation[0], prefix)
                    : video.qkv.forward(kernels::rms(visual, video.modulation[0], prefix));
            }
            kernels::refiner_qkv(input, video.qnorm, video.knorm, query, key, value, 0, video_rope);
        }
        {
            Tensor input;
            if (a_def_proj.data() && prev_a_mod3 && (audio.qkv.is_mxfp8() || audio.qkv.is_w8())) {
                std::tie(sound, input) = audio.qkv.forward_rms_residual(
                    a_def_proj, a_def_res, *prev_a_mod3, audio.modulation[0], 0);
                a_def_proj = {};
                a_def_res = {};
            } else {
                input = (audio.qkv.is_mxfp8() || audio.qkv.is_w8())
                    ? audio.qkv.forward_rms(sound, audio.modulation[0], 0)
                    : audio.qkv.forward(kernels::rms(sound, audio.modulation[0]));
            }
            kernels::refiner_qkv(input, audio.qnorm, audio.knorm, query, key, value, tokens, audio_rope);
        }
        Tensor attention;
        const bool sm75 = current_device_major_ref() < 8;
        static const bool disable_sm75_sage = std::getenv("LOCAVATAR_SM75_NO_SAGE") != nullptr;
        if (sm75 && !disable_sm75_sage && query.size(1) >= 128 && key.size(1) >= 128 && query.size(2) == 128) {
            attention = h3::cuda::sage_attention_sm75_d128(query, key, value);
        } else if (refiner_sage_mode() >= 1) {
            attention = h3::cuda::sage_attention_rect_bf16_output(query, key, value);
        } else {
#ifdef LOCRAFT_VIDU_USE_ATEN
            attention = sm75
                ? backbone_aten::attend(query, {&key}, {&value})
                : backbone_aten::cudnn_attend(query, key, value);
#else
            attention = h3::cuda::flash_attention_rect_bf16_output(query, key, value);
#endif
        }
        if (defer_next && (video.fc1.is_mxfp8() || video.fc1.is_w8()) && tokens <= 4096) {
            video.forward_mlp(visual, attention.slice_first_dim(0, tokens), prefix, &v_def_proj, &v_def_res);
        } else {
            visual = video.forward_mlp(visual, attention.slice_first_dim(0, tokens), prefix);
        }
        if (update_audio) {
            if (defer_next && (audio.fc1.is_mxfp8() || audio.fc1.is_w8()) && sound.size(0) <= 4096) {
                audio.forward_mlp(sound, attention.slice_first_dim(tokens, sound.size(0)), 0, &a_def_proj, &a_def_res);
            } else {
                sound = audio.forward_mlp(sound, attention.slice_first_dim(tokens, sound.size(0)), 0);
            }
        }
    }
};
}

struct AvatarRefiner::Impl {
    std::vector<int> devices;
    int home_device = 0;
    int channels, dac_channels, heads;
    float inverse_interpolation;
    Embedding video, audio;
    Linear output;
    LatentUpscaler upscaler;
    Tensor final_scale;
    std::vector<RefinerBlock> blocks;
    std::vector<int> block_device;
    Tensor previous_lr, dac_tail;
    Tensor prefetched_state;
    int64_t prefetched_start = -1;
    int64_t next_start = 0;
    cudaEvent_t tail_event = nullptr;
    int tail_event_device = -1;

    static int init_home_device(const std::vector<int>& devs) {
        check_cuda_ref(cudaSetDevice(devs.front()));
        return devs.front();
    }

    ~Impl() {
        if (tail_event) {
            int prev = 0;
            cudaGetDevice(&prev);
            cudaSetDevice(tail_event_device);
            cudaEventDestroy(tail_event);
            cudaSetDevice(prev);
        }
    }

    Impl(h3::SafetensorsLoader& checkpoint, const nlohmann::json& config, ProjectionCache cache, bool cached = false)
        : devices(choose_refiner_devices()), home_device(init_home_device(devices)),
          channels(config.at("video_channels")), dac_channels(config.at("dac_channels")),
          heads(config.at("num_attention_heads")),
          inverse_interpolation(1.0 / config.at("rope_interpolate_factor").get<double>()),
          video(checkpoint, "patch_embed", channels, heads * 128), audio(checkpoint, "a_embed", dac_channels, heads * 128),
          output(checkpoint, "final_layer.linear", heads * 128, channels),
          upscaler(checkpoint, channels, config.at("upscaler_channels"), config.at("upscaler_blocks")) {
        check_cuda_ref(cudaSetDevice(home_device));
        Tensor embedding;
        if (cached) {
            final_scale = checkpoint.get_tensor_cuda("__cache__.final_scale");
        } else {
            embedding = timestep(checkpoint, heads * 128);
            const Linear final_mod(checkpoint, "final_layer.adaln_modulation.1", heads * 128, heads * 128);
            final_scale = kernels::modulation(final_mod.forward(embedding), false);
        }
        const auto depth = config.at("num_layers").get<int>();
        std::unordered_map<int, Tensor> embedding_dev;
        if (!cached) {
            for (int dev : devices) embedding_dev.emplace(dev, embedding.to_device(dev));
        }
        blocks.reserve(depth);
        block_device.resize(depth, home_device);
        const int num_devs = static_cast<int>(devices.size());
        for (int index = 0; index < depth; ++index) {
            const int dev = devices[(index * num_devs) / depth];
            block_device[index] = dev;
            check_cuda_ref(cudaSetDevice(dev));
            blocks.emplace_back(checkpoint, index, cached ? Tensor{} : embedding_dev.at(dev),
                                heads * 128, config.at("ffn_hidden_size"), cache, cached);
        }
        if (devices.size() > 1 && devices.back() != home_device) {
            tail_event_device = devices.back();
            check_cuda_ref(cudaSetDevice(tail_event_device));
            output.matrix = output.matrix.to_device(tail_event_device);
            output.bias = output.bias.to_device(tail_event_device);
            final_scale = final_scale.to_device(tail_event_device);
            check_cuda_ref(cudaEventCreateWithFlags(&tail_event, cudaEventDisableTiming));
        }
        check_cuda_ref(cudaSetDevice(home_device));
    }

    void export_cached(std::vector<std::pair<std::string, Tensor>>& out) const {
        out.emplace_back("patch_embed.0.weight", video.linear.matrix);
        out.emplace_back("patch_embed.0.bias", video.linear.bias);
        out.emplace_back("patch_embed.1.weight", video.scale);
        out.emplace_back("a_embed.0.weight", audio.linear.matrix);
        out.emplace_back("a_embed.0.bias", audio.linear.bias);
        out.emplace_back("a_embed.1.weight", audio.scale);
        out.emplace_back("final_layer.linear.weight", output.matrix);
        out.emplace_back("final_layer.linear.bias", output.bias);
        out.emplace_back("__cache__.final_scale", final_scale);
        upscaler.export_cached(out);
        for (size_t index = 0; index < blocks.size(); ++index) {
            blocks[index].export_cached(static_cast<int>(index), out);
        }
    }
};

namespace {
const char* refiner_cache_mode_name(ProjectionCache cache) {
    switch (cache) {
        case ProjectionCache::packed: return "packed";
        case ProjectionCache::bf16: return "bf16";
        case ProjectionCache::mxfp8: return "mxfp8";
        case ProjectionCache::nvfp4: return "nvfp4";
        case ProjectionCache::int8: return "int8";
    }
    return "packed";
}
}

AvatarRefiner::AvatarRefiner(const std::filesystem::path& checkpoint_path, ProjectionCache cache) {
    auto config_path = checkpoint_path;
    std::ifstream file(config_path.replace_extension(".json"));
    const auto config = nlohmann::json::parse(file);
    if (config.at("task") != "avatar" || config.at("gemm_backend") != "int8" ||
        config.at("hidden_size") != 4096 || config.at("num_attention_heads") != 32 || config.at("num_layers") != 24 ||
        config.at("video_channels") != 48 || config.at("dac_channels") != 64 || config.at("ffn_hidden_size") != 10880 ||
        !std::isfinite(config.at("rope_interpolate_factor").get<double>()) || config.at("rope_interpolate_factor") <= 0)
        throw std::runtime_error("Unsupported Vidu Avatar Mini Refiner configuration");

    if (cache == ProjectionCache::nvfp4) {
        const auto prebuilt = checkpoint_path.parent_path() / "vidu_s3_avatar_refiner_nvfp4.safetensors";
        if (std::filesystem::is_regular_file(prebuilt)) {
            h3::SafetensorsLoader cached_ckpt;
            if (cached_ckpt.load(prebuilt.string())) {
                cached_ckpt.enable_mmap_cuda();
                impl_ = std::make_unique<Impl>(cached_ckpt, config, cache, true);
                return;
            }
        }
    }

    int dev = 0, major = 8, minor = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    }
    const std::string tag = std::string("ref_") + refiner_cache_mode_name(cache) +
                            "_sm" + std::to_string(major) + std::to_string(minor);
    const auto cache_file = weight_cache_path(checkpoint_path, tag);
    if (!cache_file.empty() && std::filesystem::is_regular_file(cache_file)) {
        try {
            h3::SafetensorsLoader cached_ckpt;
            if (cached_ckpt.load(cache_file.string())) {
                cached_ckpt.enable_mmap_cuda();
                impl_ = std::make_unique<Impl>(cached_ckpt, config, cache, true);
                return;
            }
        } catch (...) {
            impl_.reset();
        }
    }

    h3::SafetensorsLoader checkpoint;
    if (!checkpoint.load(checkpoint_path.string())) throw std::runtime_error("Cannot load Vidu Refiner checkpoint");
    checkpoint.enable_mmap_cuda();
    impl_ = std::make_unique<Impl>(checkpoint, config, cache, false);
    if (!cache_file.empty()) {
        std::vector<std::pair<std::string, Tensor>> tensors;
        impl_->export_cached(tensors);
        save_weight_cache(cache_file, tensors);
    }
}

AvatarRefiner::~AvatarRefiner() = default;

Tensor AvatarRefiner::upscale(const Tensor& input) const {
    check_cuda_ref(cudaSetDevice(impl_->home_device));
    return impl_->upscaler.forward(input);
}

Tensor AvatarRefiner::velocity(const Tensor& state, const Tensor& audio,
                               const std::function<void(const BusyQuery&)>& on_tail_launched) const {
    if (!valid_fp32(state) || state.ndim() != 5 || state.size(0) != 1 || state.size(1) != impl_->channels ||
        state.size(2) < 2 || state.size(2) > 4 || !valid_fp32(audio) || audio.ndim() != 2 ||
        audio.size(1) != impl_->dac_channels)
        throw std::invalid_argument("Expected Vidu Refiner state [1,48,T,H,W] and DAC audio [A,64]");
    const int home = impl_->home_device;
    check_cuda_ref(cudaSetDevice(home));
    auto visual = impl_->video.forward(kernels::tokens(state));
    auto sound = impl_->audio.forward(kernels::to_bf16(audio));
    ref_prof().lap({impl_->home_device}, "embed");
    const int visual_tokens = int(visual.size(0)), sound_tokens = int(sound.size(0));
    const std::vector<int64_t> dimensions{impl_->heads, visual_tokens + sound_tokens, 128};
    const int height = state.size(3), width = state.size(4);
    int active_dev = -1;
    Tensor query, key, value;
    std::pair<Tensor, Tensor> video_rope, audio_rope;
    Tensor v_def_proj, v_def_res, a_def_proj, a_def_res;
    for (size_t index = 0; index < impl_->blocks.size(); ++index) {
        const int dev = impl_->block_device[index];
        if (dev != active_dev) {
            query = {}; key = {}; value = {};
            video_rope = {}; audio_rope = {};
            check_cuda_ref(cudaSetDevice(dev));
            if (visual.device() != dev) visual = visual.to_device(dev);
            if (sound.device() != dev) sound = sound.to_device(dev);
            const auto qkv_dtype = (refiner_sage_mode() < 1 && current_device_major_ref() < 8)
                ? DataType::FP16 : DataType::BF16;
            query = Tensor(dimensions, qkv_dtype, Backend::CUDA);
            key = Tensor(dimensions, qkv_dtype, Backend::CUDA);
            value = Tensor(dimensions, qkv_dtype, Backend::CUDA);
            video_rope = kernels::refiner_rope(visual_tokens, height, width, 1.f);
            audio_rope = kernels::refiner_rope(sound_tokens, 0, 0, impl_->inverse_interpolation);
            active_dev = dev;
        }
        const bool has_next = (index + 1 < impl_->blocks.size());
        const bool defer_next = has_next && (impl_->block_device[index + 1] == dev);
        const Tensor* prev_v_mod3 = (index > 0 && v_def_proj.data()) ? &impl_->blocks[index - 1].video.modulation[3] : nullptr;
        const Tensor* prev_a_mod3 = (index > 0 && a_def_proj.data()) ? &impl_->blocks[index - 1].audio.modulation[3] : nullptr;
        impl_->blocks[index].forward(visual, sound, query, key, value, height * width, video_rope, audio_rope,
                                     has_next, v_def_proj, v_def_res, prev_v_mod3,
                                     a_def_proj, a_def_res, prev_a_mod3, defer_next);
    }
    query = {}; key = {}; value = {};
    video_rope = {}; audio_rope = {};
    const int tail_dev = impl_->devices.back();
    check_cuda_ref(cudaSetDevice(tail_dev));
    if (visual.device() != tail_dev) visual = visual.to_device(tail_dev);
    auto velocity_out = kernels::latent(
        impl_->output.forward(kernels::rms(visual, impl_->final_scale, height * width)), state.shape());
    if (on_tail_launched && tail_dev != home && impl_->tail_event && tail_dev == impl_->tail_event_device) {
        check_cuda_ref(cudaEventRecord(impl_->tail_event, nullptr));
        check_cuda_ref(cudaSetDevice(home));
        on_tail_launched([ev = impl_->tail_event] { return cudaEventQuery(ev) == cudaErrorNotReady; });
    }
    ref_prof().lap(impl_->devices, "blocks");
    check_cuda_ref(cudaSetDevice(home));
    if (velocity_out.device() != home) velocity_out = velocity_out.to_device(home);
    return velocity_out;
}

void AvatarRefiner::reset() {
    impl_->previous_lr = {};
    impl_->dac_tail = {};
    impl_->prefetched_state = {};
    impl_->prefetched_start = -1;
    impl_->next_start = 0;
}

Tensor AvatarRefiner::infer(const Tensor& video, const Tensor& audio, const Tensor& reference, int64_t start, int64_t seed,
                            const PrefetchCallback& prefetch_next) {
    auto& model = *impl_;
    check_cuda_ref(cudaSetDevice(model.home_device));
    ref_prof().begin({model.home_device});
    const bool first = model.next_start == 0;
    if (start != model.next_start || !valid_fp32(video) || video.ndim() != 5 ||
        video.size(0) != 1 || video.size(1) != model.channels)
        throw std::invalid_argument("Invalid Vidu Refiner video or latent_start");
    const int64_t frames = video.size(2), height = video.size(3), width = video.size(4);
    const int64_t body = frames - first, pixels = height * width;
    const int64_t samples = (25 * body + 1) / 3;
    const std::vector<int64_t> head_shape{1, model.channels, 1, height, width};
    if (body < 1 || body > 3 || start > INT64_MAX - frames || !valid_fp32(audio) ||
        audio.shape() != std::vector<int64_t>{samples, model.dac_channels} || !valid_fp32(reference) ||
        reference.shape() != std::vector<int64_t>{1, model.channels, 1, 2 * height, 2 * width} ||
        (!first && model.previous_lr.shape() != head_shape))
        throw std::invalid_argument("Invalid Vidu Refiner window geometry, reference or DAC samples");

    Tensor sound = audio;
    if (!first) {
        sound = Tensor({samples + 2, model.dac_channels}, DataType::FP32, Backend::CUDA);
        copy_rows(sound, 0, sound.numel(), model.dac_tail, 0, model.dac_tail.numel(), model.dac_tail.numel(), 1);
        copy_rows(sound, model.dac_tail.numel(), sound.numel(), audio, 0, audio.numel(), audio.numel(), 1);
    }

    const std::vector<int64_t> expected_hr_shape{1, model.channels, body + 1, 2 * height, 2 * width};
    Tensor state;
    if (!first && model.prefetched_start == start && model.prefetched_state.data() &&
        model.prefetched_state.shape() == expected_hr_shape) {
        state = std::move(model.prefetched_state);
        model.prefetched_start = -1;
    } else {
        model.prefetched_state = {};
        model.prefetched_start = -1;
        Tensor window = video;
        if (!first) {
            const int64_t pitch = (frames + 1) * pixels;
            window = Tensor({1, model.channels, frames + 1, height, width}, DataType::FP32, Backend::CUDA);
            copy_rows(window, 0, pitch, model.previous_lr, 0, pixels, pixels, model.channels);
            copy_rows(window, pixels, pitch, video, 0, frames * pixels, frames * pixels, model.channels);
        }
        state = upscale(window);
    }
    ref_prof().lap({model.home_device}, "upscale");

    const int64_t hr_pixels = 4 * pixels, state_pitch = (body + 1) * hr_pixels;
    copy_rows(state, 0, state_pitch, reference, 0, hr_pixels, hr_pixels, model.channels);
    for (int64_t offset = 0; offset < body; ++offset)
        kernels::refiner_noise(state, offset + 1, frame_seed(seed, start + first + offset));

    Tensor next_head(head_shape, DataType::FP32, Backend::CUDA);
    copy_rows(next_head, 0, pixels, video, (frames - 1) * pixels, frames * pixels, pixels, model.channels);

    std::function<void(const BusyQuery&)> tail_hook;
    if (prefetch_next) {
        tail_hook = [&](const BusyQuery& is_busy) {
            if (!is_busy()) return;
            constexpr int next_frames = 3;
            Tensor next_low({1, model.channels, next_frames, height, width}, DataType::FP32, Backend::CUDA);
            if (!prefetch_next(is_busy, next_frames, int(height), int(width), next_low.data())) return;
            const int64_t next_pitch = (next_frames + 1) * pixels;
            Tensor next_window({1, model.channels, next_frames + 1, height, width}, DataType::FP32, Backend::CUDA);
            copy_rows(next_window, 0, next_pitch, next_head, 0, pixels, pixels, model.channels);
            copy_rows(next_window, pixels, next_pitch, next_low, 0, next_frames * pixels, next_frames * pixels, model.channels);
            model.prefetched_state = upscale(next_window);
            model.prefetched_start = start + frames;
        };
    }
    kernels::refiner_euler(state, velocity(state, sound, tail_hook));
    ref_prof().lap({model.home_device}, "euler");

    if (!first) {
        Tensor output({1, model.channels, body, 2 * height, 2 * width}, DataType::FP32, Backend::CUDA);
        copy_rows(output, 0, body * hr_pixels, state, hr_pixels, state_pitch, body * hr_pixels, model.channels);
        state = std::move(output);
    }
    Tensor next_tail({2, model.dac_channels}, DataType::FP32, Backend::CUDA);
    copy_rows(next_tail, 0, next_tail.numel(), audio, (samples - 2) * model.dac_channels, audio.numel(), next_tail.numel(), 1);
    model.previous_lr = std::move(next_head);
    model.dac_tail = std::move(next_tail);
    model.next_start = start + frames;
    ref_prof().lap({model.home_device}, "pack");
    ref_prof().report("chunk");
    return state;
}

} // namespace vidu
