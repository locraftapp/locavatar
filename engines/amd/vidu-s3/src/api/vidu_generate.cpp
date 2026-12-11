#include "api/vidu_native_media.h"
#include "core/hip_runtime_ctx.h"
#include "core/sha256.h"
#include "hip/hip_ops.h"
#include "models/nanovsr.h"
#include "models/vidu_avatar.h"
#include "models/vidu_dac.h"
#include "models/vidu_encoders.h"

#include <fcntl.h>
#include <io.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace media = vidu::media;
using h3::Backend;
using h3::DataType;
using h3::Tensor;
using nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr int fps = 24;
constexpr int sample_rate = 48000;
constexpr int frame_samples = sample_rate / fps;
constexpr int dac_stride = 960;
constexpr int head_samples = 8000;
constexpr int head_tokens = 8;
constexpr int chunk_tokens = 25;
constexpr int vae_scale = 16;
constexpr double pi = 3.14159265358979323846;

struct Options {
    fs::path root, image, audio, prompt_file, reference_file, output, nanovsr;
    std::string prompt;
    int width = 0, height = 0, preset = 512, threads = 12, sr_scale = 4;
    int64_t seed = 42;
    double duration = 1.0;
    bool exact = false, benchmark = false, inference_only = false;
    bool live_worker = false;
};

Options parse_options(int argc, char** argv) {
    Options args;
    for (int index = 1; index < argc; ++index) {
        std::string name = argv[index];
        const auto equal = name.find('=');
        auto next = [&]() -> std::string {
            if (equal != std::string::npos) return name.substr(equal + 1);
            if (++index == argc) throw std::invalid_argument("Missing value for " + name);
            return argv[index];
        };
        const auto key = name.substr(0, equal);
        if (key == "--model-root") args.root = next();
        else if (key == "--image") args.image = next();
        else if (key == "--audio") args.audio = next();
        else if (key == "--prompt") args.prompt = next();
        else if (key == "--prompt-file") args.prompt_file = next();
        else if (key == "--reference-timeline") args.reference_file = next();
        else if (key == "--output") args.output = next();
        else if (key == "--nanovsr") args.nanovsr = next();
        else if (key == "--upscale") args.sr_scale = std::stoi(next());
        else if (key == "--seed") args.seed = std::stoll(next());
        else if (key == "--cpu-threads") args.threads = std::stoi(next());
        else if (key == "--duration") args.duration = std::stod(next());
        else if (key == "--avatar-size" && equal == std::string::npos) {
            args.width = std::stoi(next());
            args.height = std::stoi(next());
            if (args.width < 32 || args.height < 32 || args.width % 32 || args.height % 32)
                throw std::invalid_argument("Avatar dimensions must be positive multiples of 32");
        } else if (key == "--resolution") {
            const std::map<std::string, int> presets{
                {"384", 384}, {"512", 512}, {"768", 768}, {"360p", 480},
                {"480p", 640}, {"540p", 720}, {"720p", 960}, {"1080p", 1440}
            };
            args.preset = presets.at(next());
        } else if (key == "--benchmark") args.benchmark = true;
        else if (key == "--live-worker") args.live_worker = true;
        else if (key == "--exact-duration") args.exact = true;
        else if (key == "--inference-only") args.inference_only = true;
        // Accept NVIDIA-only flags gracefully as no-ops on AMD HIP backend
        else if (key == "--fast-math" || key == "--split-kv" ||
                 key == "--cache-backbone-bf16" || key == "--cache-backbone-mxfp8" || key == "--cache-backbone-nvfp4" ||
                 key == "--cache-text-bf16" || key == "--pipeline" || key == "--no-pipeline" ||
                 key == "--cache-refiner-bf16" || key == "--cache-refiner-mxfp8" || key == "--cache-refiner-nvfp4" ||
                 key == "--no-weight-cache") {
            continue;
        } else if (key == "--weight-cache" || key == "--sage-attention") {
            (void)next();
        } else if ((key == "--task" && next() == "avatar") || (key == "--variant" && next() == "mini") ||
                   ((key == "--text-device" || key == "--dac-device") && (next() == "cuda" || true))) {
            continue;
        } else {
            throw std::invalid_argument("Unknown or unsupported option " + key);
        }
    }
    if (args.live_worker) {
        if (args.root.empty() || args.image.empty() || args.output.empty() ||
            !args.width || args.threads < 1 || (!args.nanovsr.empty() && args.sr_scale != 2) || args.benchmark)
            throw std::invalid_argument("Live worker requires model root, image, explicit size, optional NanoVSR x2 and scratch directory in --output");
        return args;
    }
    if (args.root.empty() || args.image.empty() || args.audio.empty() ||
        (args.prompt.empty() == args.prompt_file.empty()) ||
        args.output.extension() != ".mp4" || !std::isfinite(args.duration) || args.duration < 1.0 ||
        args.duration > INT_MAX / sample_rate || args.duration * 2.0 != std::round(args.duration * 2.0) ||
        args.threads < 1 || args.seed < 0 || (args.sr_scale != 2 && args.sr_scale != 4))
        throw std::invalid_argument("Expected model, image, audio, prompt, output (.mp4) and duration in 0.5-second steps");
    auto report = args.output;
    if (fs::exists(args.output) || fs::exists(report.replace_extension(".json")))
        throw std::invalid_argument("Output or timing report already exists");
    return args;
}

double elapsed_sec(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

bool live_trace = false;
void trace(const json& entry) {
    (live_trace ? std::cerr : std::cout) << entry.dump() << std::endl;
}

struct Timing {
    json cold = json::object(), warm = json::object(), stages = json::object();
    double total = 0.0;
    bool second = false;
    bool benchmark = false;

    template <class Run>
    auto model(const std::string& name, const std::string& operation, Run run) {
        const auto start = Clock::now();
        auto result = run();
        h3::gpu_sync();
        const double sec = elapsed_sec(start);
        auto& entry = (second ? warm : cold)[name][operation];
        const double previous = entry.is_object() ? entry.at("seconds").get<double>() : 0.0;
        const int count = entry.is_object() ? entry.at("calls").get<int>() : 0;
        entry = {{"seconds", previous + sec}, {"calls", count + 1}};
        if (operation.starts_with("load"))
            trace({{"model", name}, {"operation", operation}, {"seconds", sec},
                   {"gpu_live_gb", double(h3::gpu_live_bytes()) / double(size_t{1} << 30)}});
        return result;
    }

    template <class Run>
    auto stage(const std::string& name, Run run) {
        trace({{"stage_start", name}});
        h3::gpu_sync();
        auto start = Clock::now();
        auto result = run();
        h3::gpu_sync();
        auto& entry = stages[name];
        entry["first_pass_seconds"] = elapsed_sec(start);
        if (benchmark) {
            result = decltype(result){};
            second = true;
            start = Clock::now();
            result = run();
            h3::gpu_sync();
            const double sec = elapsed_sec(start);
            entry["warm_seconds"] = sec;
            total += sec;
            second = false;
        }
        auto progress = entry;
        progress["stage_complete"] = name;
        trace(progress);
        return result;
    }
};

struct Caption { double begin, end; std::string text; };
struct Reference { double start; std::vector<fs::path> paths; };

std::vector<Caption> load_captions(const Options& args) {
    if (args.prompt_file.empty()) return {{0.0, args.duration, args.prompt}};
    auto input = media::read(args.prompt_file);
    const auto first = input.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) throw std::invalid_argument("Empty prompt file");
    if (input[first] != '[' && input[first] != '{') return {{0.0, args.duration, input}};
    auto payload = json::parse(input);
    if (payload.is_object()) {
        if (!payload.contains("start") && !payload.contains("time_range"))
            return {{0.0, args.duration, payload.dump()}};
        payload = json::array({payload});
    }
    std::vector<Caption> result;
    for (auto item : payload) {
        Caption segment;
        if (item.is_array() && item.size() == 3) segment = {item[0], item[1], item[2]};
        else if (item.contains("time_range")) {
            const auto bounds = item.at("time_range");
            item.erase("time_range");
            segment = {bounds.at(0), bounds.at(1),
                       item.size() == 1 && item.contains("prompt") ? item.at("prompt").get<std::string>() : item.dump()};
        } else {
            segment = {item.at("start"), item.at("end"), item.at("prompt")};
        }
        if (!std::isfinite(segment.begin) || !std::isfinite(segment.end) || segment.begin < 0 ||
            segment.begin >= segment.end || segment.text.find_first_not_of(" \t\r\n") == std::string::npos ||
            (!result.empty() && segment.begin + 1e-6 < result.back().end))
            throw std::invalid_argument("Invalid or overlapping prompt segment");
        result.push_back(std::move(segment));
    }
    if (result.empty()) throw std::invalid_argument("Empty prompt timeline");
    result.back().end = std::max(result.back().end, args.duration);
    result.erase(std::remove_if(result.begin(), result.end(),
                                [&](const auto& s) { return s.begin >= args.duration; }), result.end());
    for (auto& s : result) s.end = std::min(s.end, args.duration);
    return result;
}

std::vector<Reference> load_references(const Options& args) {
    if (args.reference_file.empty()) return {};
    std::vector<Reference> result;
    double previous = -1.0;
    auto input = json::parse(media::read(args.reference_file));
    if (!input.is_array()) throw std::invalid_argument("Reference timeline must be an array");
    for (const auto& item : input) {
        Reference entry{item.at("start"), {}};
        const auto& images = item.at("images");
        if (!images.is_array() || images.size() > 3 || !std::isfinite(entry.start) ||
            entry.start < 0 || entry.start <= previous)
            throw std::invalid_argument("Invalid reference timeline segment");
        previous = entry.start;
        if (entry.start >= args.duration) continue;
        for (const auto& img : images)
            entry.paths.push_back(fs::canonical(args.reference_file.parent_path() / img.get<std::string>()));
        result.push_back(std::move(entry));
    }
    return result;
}

size_t active_caption(const std::vector<Caption>& sequence, double timestamp) {
    for (size_t i = 0; i < sequence.size(); ++i)
        if (sequence[i].begin <= timestamp && timestamp < sequence[i].end) return i;
    throw std::invalid_argument("Prompt timeline has a gap at " + std::to_string(timestamp));
}

std::pair<int, int> scaled_size(const fs::path& path, int preset, const media::Scratch& tmp) {
    const auto [width, height] = media::image_size(path, tmp);
    const auto ratio = preset / std::sqrt(double(width) * height);
    return {std::max(1, int(std::nearbyint(width * ratio / 16.0))) * 16,
            std::max(1, int(std::nearbyint(height * ratio / 16.0))) * 16};
}

// ---- Gaussian RNG for Backbone noise ----
struct NoiseGen {
    std::mt19937_64 rng;
    std::normal_distribution<float> dist{0.f, 1.f};
    explicit NoiseGen(uint64_t seed) : rng(seed) {}
    Tensor fill(int64_t tokens) {
        Tensor cpu({tokens, 48}, DataType::FP32, Backend::CPU);
        auto* p = static_cast<float*>(cpu.data());
        for (int64_t i = 0; i < tokens * 48; ++i) {
            p[i] = h3::bf16_to_float(h3::float_to_bf16(dist(rng)));
        }
        return cpu.to_hip();
    }
};

// ---- Text Encoding (T5-Gemma 9B INT4, freed immediately after) ----
std::vector<Tensor> encode_text(const fs::path& path, const std::vector<Caption>& sequence,
                                Timing& timing, const media::Scratch& tmp) {
    const auto tokenizer = media::exe_dir() / "vidu-tokenizer.exe";
    const auto input = tmp.path / "prompts.json", output = tmp.path / "tokens.json";
    json text = json::array();
    for (const auto& segment : sequence) text.push_back(segment.text);
    media::write(input, text.dump());
    media::run({tokenizer.string(), (path / "tokenizer.json").string()}, input, output);
    const auto token_rows = json::parse(media::read(output)).get<std::vector<std::vector<int64_t>>>();
    if (token_rows.size() != sequence.size()) throw std::runtime_error("Unexpected token batch");

    const int64_t batch = static_cast<int64_t>(token_rows.size());
    int64_t length = 0;
    for (const auto& row : token_rows) length = std::max<int64_t>(length, static_cast<int64_t>(row.size()));
    const auto tok_cfg = json::parse(media::read(path / "config.json"));
    const int64_t pad = tok_cfg.at("encoder").value("pad_token_id", int64_t(0));

    Tensor ids_cpu({batch, length}, DataType::INT64, Backend::CPU);
    Tensor mask_cpu({batch, length}, DataType::UINT8, Backend::CPU);
    mask_cpu.zero_();
    auto* ids_p = static_cast<int64_t*>(ids_cpu.data());
    auto* mask_p = static_cast<uint8_t*>(mask_cpu.data());
    std::fill_n(ids_p, batch * length, pad);
    for (int64_t row = 0; row < batch; ++row) {
        if (token_rows[row].empty()) throw std::runtime_error("Empty tokenized caption");
        std::copy(token_rows[row].begin(), token_rows[row].end(), ids_p + row * length);
        std::fill_n(mask_p + row * length, token_rows[row].size(), uint8_t(1));
    }

    auto model = timing.model("text_encoder", "load", [&] {
        return std::make_unique<vidu::T5GemmaEncoder>(path);
    });
    auto encoded_list = timing.stage("text_conditioning", [&] {
        return timing.model("text_encoder", "encode", [&] {
            auto encoded = model->encode(ids_cpu.to_hip(), mask_cpu.to_hip()); // [B, L, 3584] BF16
            std::vector<Tensor> result;
            result.reserve(static_cast<size_t>(batch));
            for (int64_t row = 0; row < batch; ++row) {
                auto row_t = encoded.slice_first_dim(row, 1).reshape({length, vidu::T5GemmaEncoder::hidden_size});
                result.push_back(row_t.slice_first_dim(0, static_cast<int64_t>(token_rows[row].size())).clone());
            }
            return result;
        });
    });
    // Immediately free T5-Gemma 9B (~5.5 GB) before loading Backbone/Refiner!
    model.reset();
    h3::release_gpu_cache(true);
    return encoded_list;
}

// ---- Audio preprocessing for Wav2Vec2 (48 kHz -> 16 kHz sinc decimation) ----
float pairwise_sum(const float* data, int64_t length) {
    if (length < 8) {
        float sum = 0.f;
        for (int64_t i = 0; i < length; ++i) sum += data[i];
        return sum;
    }
    if (length > 128) {
        const int64_t mid = (length / 2 / 8) * 8;
        return pairwise_sum(data, mid) + pairwise_sum(data + mid, length - mid);
    }
    std::array<float, 8> sums;
    std::copy_n(data, 8, sums.begin());
    int64_t i = 8;
    for (; i + 8 <= length; i += 8)
        for (int lane = 0; lane < 8; ++lane) sums[lane] += data[i + lane];
    float sum = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    for (; i < length; ++i) sum += data[i];
    return sum;
}

float reference_mean(const std::vector<float>& vals) {
    constexpr int64_t block = 8192;
    float sum = 0.f;
    const int64_t n = static_cast<int64_t>(vals.size());
    for (int64_t start = 0; start < n; start += block)
        sum += pairwise_sum(vals.data() + start, std::min(block, n - start));
    return sum / float(n);
}

Tensor speech_input(const Tensor& stereo_cpu, int tokens) {
    constexpr int width = 19;
    constexpr double cutoff = 0.99;
    constexpr int klen = 2 * width + 3; // 41
    std::array<float, klen> filter{};
    for (int i = 0; i < klen; ++i) {
        const double x = std::clamp(double(i - width) / 3.0 * cutoff, -6.0, 6.0);
        const double c = std::cos(x * pi / 12.0);
        const double win = c * c;
        const double ang = x * pi;
        const double sinc = (ang == 0.0) ? 1.0 : (std::sin(ang) / ang);
        filter[i] = static_cast<float>(sinc * win * (cutoff / 3.0));
    }

    const int64_t src_len = stereo_cpu.size(2);
    const auto* ch0 = static_cast<const float*>(stereo_cpu.data());
    const auto* ch1 = ch0 + src_len;
    std::vector<float> padded(static_cast<size_t>(src_len + width + width + 3), 0.f);
    for (int64_t i = 0; i < src_len; ++i) padded[width + i] = 0.5f * (ch0[i] + ch1[i]);

    const int64_t out_len = (src_len + 2) / 3;
    const int64_t needed = std::max<int64_t>(out_len, 400 + int64_t(tokens - 1) * 320);
    std::vector<float> mono(static_cast<size_t>(needed), 0.f);
    for (int64_t o = 0; o < out_len; ++o) {
        double acc = 0.0;
        const int64_t base = o * 3;
        for (int k = 0; k < klen; ++k) acc += double(padded[base + k]) * double(filter[k]);
        mono[o] = static_cast<float>(acc);
    }

    const float mean = reference_mean(mono);
    std::vector<float> sq(mono.size());
    for (size_t i = 0; i < mono.size(); ++i) {
        mono[i] -= mean;
        sq[i] = mono[i] * mono[i];
    }
    const float dev = static_cast<float>(std::sqrt(double(reference_mean(sq)) + 1e-7));
    Tensor bf16_cpu({1, 1, needed}, DataType::BF16, Backend::CPU);
    auto* dst = static_cast<uint16_t*>(bf16_cpu.data());
    for (int64_t i = 0; i < needed; ++i) dst[i] = h3::float_to_bf16(mono[i] / dev);
    return bf16_cpu.to_hip();
}

// ---- Audio Conditioning (DAC FP32 + Wav2Vec2 BF16) ----
std::pair<Tensor, Tensor> encode_audio(const vidu::AvatarMiniBundle& bundle, const Tensor& audio_cpu,
                                       Timing& timing,
                                       const vidu::AvatarDacEncoder* resident_dac = nullptr,
                                       const vidu::Wav2Vec2Encoder* resident_speech = nullptr) {
    std::unique_ptr<vidu::AvatarDacEncoder> owned_dac;
    std::unique_ptr<vidu::Wav2Vec2Encoder> owned_speech;
    if (!resident_dac) {
        owned_dac = timing.model("audio_vae", "load", [&] {
            return std::make_unique<vidu::AvatarDacEncoder>(bundle.component("audio_vae"));
        });
    }
    if (!resident_speech) {
        owned_speech = timing.model("wav2vec", "load", [&] {
            return std::make_unique<vidu::Wav2Vec2Encoder>(bundle.component("wav2vec"));
        });
    }
    const auto* dac_ptr = resident_dac ? resident_dac : owned_dac.get();
    const auto* speech_ptr = resident_speech ? resident_speech : owned_speech.get();

    // Clamp stereo audio to [-1, 1] on CPU
    const int64_t total_samples = audio_cpu.size(2);
    Tensor waveform({1, 2, total_samples}, DataType::FP32, Backend::CPU);
    {
        const auto* s = static_cast<const float*>(audio_cpu.data());
        auto* d = static_cast<float*>(waveform.data());
        for (int64_t i = 0; i < waveform.numel(); ++i) d[i] = std::clamp(s[i], -1.f, 1.f);
    }
    const int64_t body = total_samples / dac_stride;

    // Prepend head zeros [1, 2, head_samples]
    Tensor head_cpu({1, 2, head_samples}, DataType::FP32, Backend::CPU);
    head_cpu.zero_();
    Tensor full_wave({1, 2, head_samples + total_samples}, DataType::FP32, Backend::CPU);
    full_wave.zero_();
    {
        const auto* w0 = static_cast<const float*>(waveform.data());
        const auto* w1 = w0 + total_samples;
        auto* f0 = static_cast<float*>(full_wave.data());
        auto* f1 = f0 + (head_samples + total_samples);
        std::memcpy(f0 + head_samples, w0, static_cast<size_t>(total_samples) * sizeof(float));
        std::memcpy(f1 + head_samples, w1, static_cast<size_t>(total_samples) * sizeof(float));
    }

    auto result = timing.stage("audio_conditioning", [&] {
        // 1) DAC encode windowed -> codes_cpu [1, 64, head_tokens + body] FP32 -> HIP
        auto codes_hip = timing.model("audio_vae", "encode", [&] {
            const int64_t total_tok = head_tokens + body;
            Tensor all_codes_cpu({1, 64, total_tok}, DataType::FP32, Backend::CPU);
            auto* dst = static_cast<float*>(all_codes_cpu.data());

            auto write_slice = [&](const Tensor& win_cpu, int64_t src_off, int64_t dst_off, int64_t cnt) {
                const int64_t win_len = win_cpu.size(2);
                const auto* src = static_cast<const float*>(win_cpu.data());
                for (int c = 0; c < 64; ++c) {
                    std::memcpy(dst + c * total_tok + dst_off, src + c * win_len + src_off,
                                static_cast<size_t>(cnt) * sizeof(float));
                }
            };

            auto head_out = dac_ptr->encode(head_cpu.to_hip()).to_cpu();
            write_slice(head_out, 0, 0, head_tokens);

            const auto* w0 = static_cast<const float*>(waveform.data());
            const auto* w1 = w0 + total_samples;
            for (int64_t start = 0; start < body; start += chunk_tokens) {
                const int64_t left = std::max<int64_t>(0, start - 5);
                const int64_t right = std::min<int64_t>(body, start + chunk_tokens + 5);
                const int64_t len_s = (right - left) * dac_stride;
                Tensor seg({1, 2, len_s}, DataType::FP32, Backend::CPU);
                auto* s0 = static_cast<float*>(seg.data());
                auto* s1 = s0 + len_s;
                std::memcpy(s0, w0 + left * dac_stride, static_cast<size_t>(len_s) * sizeof(float));
                std::memcpy(s1, w1 + left * dac_stride, static_cast<size_t>(len_s) * sizeof(float));
                auto seg_out = dac_ptr->encode(seg.to_hip()).to_cpu();
                write_slice(seg_out, start - left, head_tokens + start, chunk_tokens);
            }
            return all_codes_cpu.to_hip();
        });

        // 2) Wav2Vec2 encode -> phonemes [1, total_tok, 768] BF16
        auto phonemes = timing.model("wav2vec", "encode", [&] {
            auto inp = speech_input(full_wave, static_cast<int>(body + head_tokens));
            return speech_ptr->encode(inp, body + head_tokens);
        });

        // Concatenate [codes^T (64), phonemes (768)] -> [total_tok, 832] BF16 on CPU->HIP (tiny: < 1 MB)
        const int64_t total_tok = head_tokens + body;
        auto codes_cpu = codes_hip.to_cpu();
        auto phon_cpu = phonemes.to_cpu();
        Tensor combined_cpu({total_tok, 832}, DataType::BF16, Backend::CPU);
        const auto* c_f32 = static_cast<const float*>(codes_cpu.data());
        const auto* p_bf16 = static_cast<const uint16_t*>(phon_cpu.data());
        auto* out_bf16 = static_cast<uint16_t*>(combined_cpu.data());
        for (int64_t t = 0; t < total_tok; ++t) {
            for (int c = 0; c < 64; ++c) {
                out_bf16[t * 832 + c] = h3::float_to_bf16(c_f32[c * total_tok + t]);
            }
            std::memcpy(out_bf16 + t * 832 + 64, p_bf16 + t * 768, 768 * sizeof(uint16_t));
        }
        return std::pair{std::move(codes_hip), combined_cpu.to_hip()};
    });
    return result;
}

struct Anchors { Tensor low, high; std::map<fs::path, Tensor> references; };

Anchors encode_anchors(const Options& args, const vidu::AvatarMiniBundle& bundle,
                       const std::vector<Reference>& changes, Timing& timing, const media::Scratch& tmp) {
    auto low = media::image(args.image, args.width / 2, args.height / 2, tmp);
    auto high = media::image(args.image, args.width, args.height, tmp);
    std::map<fs::path, Tensor> refs;
    for (const auto& item : changes) {
        for (const auto& path : item.paths) {
            if (refs.contains(path)) continue;
            const auto [w, h] = scaled_size(path, args.preset, tmp);
            if (int64_t(w) * h > 2LL * args.preset * args.preset)
                throw std::invalid_argument("Reference exceeds the backbone grid");
            refs.emplace(path, media::image(path, w, h, tmp, true));
        }
    }
    auto model = timing.model("video_vae", "load_initial_encoder", [&] {
        return std::make_unique<vidu::VideoVae>(bundle.component("video_vae"), false);
    });
    return timing.stage("encode_pixels", [&] {
        return timing.model("video_vae", "encode_initial", [&] {
            Anchors res{model->encode(low.to_hip()), model->encode(high.to_hip()), {}};
            for (const auto& [path, input] : refs) res.references.emplace(path, model->encode(input.to_hip()));
            return res;
        });
    });
}

// Helper: transpose [1, 48, 1, H, W] FP32 -> [H*W, 48] FP32 on CPU (tiny anchor)
Tensor anchor_to_prefill_tokens(const Tensor& low_hip) {
    auto cpu = low_hip.to_cpu();
    const int64_t H = cpu.size(3), W = cpu.size(4), hw = H * W;
    Tensor out({hw, 48}, DataType::FP32, Backend::CPU);
    const auto* src = static_cast<const float*>(cpu.data());
    auto* dst = static_cast<float*>(out.data());
    for (int64_t p = 0; p < hw; ++p)
        for (int c = 0; c < 48; ++c) dst[p * 48 + c] = src[c * hw + p];
    return out.to_hip();
}

struct BackboneOutput { std::vector<Tensor> latents; json prompts, references; };

BackboneOutput run_backbone(const Options& args, const vidu::AvatarMiniBundle& bundle, const Anchors& anchors,
                            const Tensor& audio, const std::vector<Caption>& sequence,
                            const std::vector<Tensor>& captions, const std::vector<Reference>& images,
                            Timing& timing, vidu::AvatarBackbone* resident = nullptr,
                            const std::function<void()>& poll = {}) {
    std::unique_ptr<vidu::AvatarBackbone> owned;
    if (!resident) {
        owned = timing.model("backbone", "load", [&] {
            return std::make_unique<vidu::AvatarBackbone>(bundle.component("backbone"));
        });
    }
    auto* model = resident ? resident : owned.get();

    auto out = timing.stage("backbone", [&] {
        model->reset();
        NoiseGen noise(static_cast<uint64_t>(args.seed));
        const int height = args.height / 32, width = args.width / 32;
        BackboneOutput res{{}, json::array(), json::array()};
        size_t previous = sequence.size(), reference_index = 0;
        std::vector<Tensor> cur_refs;
        const auto prefill_tokens = anchor_to_prefill_tokens(anchors.low);

        for (int index = 0; index <= int(args.duration * 2.0); ++index) {
            if (poll) poll();
            const bool prefill = (index == 0);
            const double timestamp = std::max(0, index - 1) / 2.0;
            const size_t segment = active_caption(sequence, timestamp);
            Tensor caption;
            if (segment != previous) {
                const auto& selected = sequence[segment];
                caption = captions[segment];
                res.prompts.push_back({{"chunk", index}, {"body_seconds", timestamp}, {"segment", segment},
                                       {"start", selected.begin}, {"end", selected.end},
                                       {"sha256", vidu::Sha256::hex(selected.text)}});
                previous = segment;
            }
            size_t next_ref = reference_index;
            while (next_ref < images.size() && images[next_ref].start <= timestamp) ++next_ref;
            if (next_ref != reference_index) {
                reference_index = next_ref;
                const auto& change = images[reference_index - 1];
                json paths = json::array();
                cur_refs.clear();
                for (const auto& p : change.paths) {
                    paths.push_back(p.string());
                    cur_refs.push_back(anchors.references.at(p));
                }
                res.references.push_back({{"chunk", index}, {"body_seconds", timestamp},
                                          {"start", change.start}, {"images", paths}});
            }
            res.latents.push_back(timing.model("backbone", "infer", [&] {
                const int frames = prefill ? 1 : 3;
                Tensor input = prefill ? prefill_tokens : noise.fill(int64_t(frames) * height * width);
                auto sound = audio.slice_first_dim(prefill ? 0 : head_tokens + (index - 1) * chunk_tokens,
                                                   prefill ? head_tokens : chunk_tokens);
                auto state = model->infer(input, caption, sound, cur_refs, height, width, prefill);
                return h3::hip::cast_fp32_to_bf16(state);
            }));
        }
        return res;
    });
    if (!resident) {
        owned.reset();
        h3::release_gpu_cache(true);
    }
    return out;
}

struct RefinementModels {
    std::unique_ptr<vidu::VideoVae> encoder, decoder;
    std::unique_ptr<vidu::AvatarRefiner> refiner;
};

RefinementModels open_refinement(const vidu::AvatarMiniBundle& bundle, Timing& timing) {
    return {
        timing.model("video_vae", "load", [&] {
            return std::make_unique<vidu::VideoVae>(bundle.component("video_vae"), false);
        }),
        timing.model("lightvae", "load", [&] {
            return std::make_unique<vidu::VideoVae>(bundle.component("lightvae"), true);
        }),
        timing.model("refiner", "load", [&] {
            return std::make_unique<vidu::AvatarRefiner>(bundle.component("refiner"));
        })
    };
}

// Concatenate [1, 48, 1, H, W] and [1, 48, 3, H, W] along dim 2 (T)
Tensor concat_ncthw_t_f32(const Tensor& a_bf16, const Tensor& b_bf16) {
    auto a = h3::hip::cast_bf16_to_fp32(a_bf16).to_cpu();
    auto b = h3::hip::cast_bf16_to_fp32(b_bf16).to_cpu();
    const int64_t C = a.size(1), Ta = a.size(2), Tb = b.size(2), H = a.size(3), W = a.size(4);
    const int64_t hw = H * W;
    Tensor out({1, C, Ta + Tb, H, W}, DataType::FP32, Backend::CPU);
    const auto* pa = static_cast<const float*>(a.data());
    const auto* pb = static_cast<const float*>(b.data());
    auto* po = static_cast<float*>(out.data());
    for (int64_t c = 0; c < C; ++c) {
        std::memcpy(po + c * (Ta + Tb) * hw, pa + c * Ta * hw, static_cast<size_t>(Ta * hw) * sizeof(float));
        std::memcpy(po + (c * (Ta + Tb) + Ta) * hw, pb + c * Tb * hw, static_cast<size_t>(Tb * hw) * sizeof(float));
    }
    return out.to_hip();
}

// Extract DAC audio slice [1, 64, total_tok] -> [chunk_tokens, 64] FP32 HIP
Tensor slice_dac_chunk(const Tensor& dac_cpu, int64_t start, int64_t count) {
    const int64_t total_tok = dac_cpu.size(2);
    Tensor out({count, 64}, DataType::FP32, Backend::CPU);
    const auto* src = static_cast<const float*>(dac_cpu.data());
    auto* dst = static_cast<float*>(out.data());
    for (int64_t t = 0; t < count; ++t)
        for (int c = 0; c < 64; ++c) dst[t * 64 + c] = src[c * total_tok + start + t];
    return out.to_hip();
}

Tensor run_refine(const Options& args, const vidu::AvatarMiniBundle& bundle, const Anchors& anchors,
                  const std::vector<Tensor>& low, const Tensor& dac_hip, Timing& timing,
                  RefinementModels* resident = nullptr,
                  const std::function<void(const Tensor&)>& emit = {}) {
    std::optional<RefinementModels> owned;
    if (!resident) owned = open_refinement(bundle, timing);
    auto& models = resident ? *resident : *owned;

    const auto dac_cpu = dac_hip.to_cpu();
    const auto first_cat = concat_ncthw_t_f32(low[0], low[1]);
    const int64_t count = std::llround(args.duration * fps) + 1;

    return timing.stage("refiner_decode_feedback", [&] {
        models.refiner->reset();
        models.decoder->reset();
        auto anchor = anchors.high;
        Tensor output({count, 3, args.height, args.width}, DataType::FP32, Backend::HIP);
        int64_t start = 0, decoded = 0;
        for (size_t index = 1; index < low.size(); ++index) {
            const auto input = (index == 1) ? first_cat : h3::hip::cast_bf16_to_fp32(low[index]);
            const auto sound = slice_dac_chunk(dac_cpu, head_tokens + int64_t(index - 1) * chunk_tokens, chunk_tokens);
            const int64_t frames = input.size(2);
            auto latent = timing.model("refiner", "infer", [&] {
                auto state = models.refiner->infer(input, sound, anchor, start, args.seed);
                return h3::hip::cast_fp32_to_bf16(state);
            });
            const int64_t pixels = frames * 4 - (index == 1 ? 3 : 0);
            auto frames_view = timing.model("lightvae", "decode", [&] {
                auto chunk_frames = models.decoder->decode(latent);
                auto dest = output.slice_first_dim(decoded, pixels);
                dest.copy_from(chunk_frames);
                return dest;
            });
            if (index + 1 < low.size()) {
                anchor = timing.model("video_vae", "encode_feedback", [&] {
                    auto last_frame = frames_view.slice_first_dim(pixels - 1, 1)
                                                 .reshape({1, 3, 1, args.height, args.width});
                    return models.encoder->encode(last_frame);
                });
            }
            start += frames;
            decoded += pixels;
            if (emit) emit(frames_view);
        }
        if (decoded != count) throw std::runtime_error("Unexpected LightVAE frame count");
        models.decoder->reset();
        return output;
    });
}

void live_message(const json& message) {
    std::cout << message.dump() << '\n' << std::flush;
    if (!std::cout) throw std::runtime_error("Live output pipe closed");
}

int run_live_worker(Options args) {
    // CRITICAL on Windows: binary stdout so raw RGB24/PCM bytes are never mangled by CRLF conversion.
    _setmode(_fileno(stdout), _O_BINARY);
    live_trace = true;
    fs::create_directories(args.output);
    media::Scratch tmp(args.output);
    const vidu::AvatarMiniBundle bundle(args.root);
    Timing setup{.benchmark = false};

    const std::string appearance = args.prompt.empty()
        ? "Photorealistic portrait livestream. Preserve the reference person's face, clothes and room. A fixed camera and steady framing. "
        : args.prompt + " ";
    const std::vector<Caption> styles{
        {0, 30, appearance + "She looks at the viewer, smiles subtly and speaks naturally, with small head and shoulder movements."},
        {0, 30, appearance + "She listens quietly with her mouth closed. Natural breathing, a brief blink and a gentle nod. No talking."}
    };
    auto text = encode_text(bundle.component("text_encoder"), styles, setup, tmp);
    auto anchors = encode_anchors(args, bundle, {}, setup, tmp);
    auto dac = std::make_unique<vidu::AvatarDacEncoder>(bundle.component("audio_vae"));
    auto speech = std::make_unique<vidu::Wav2Vec2Encoder>(bundle.component("wav2vec"));
    // Both Backbone INT4 (~6.9 GiB) and Refiner INT8 (~9.9 GiB) plus VAEs/audio (~1.5 GiB)
    // total ~18.3 GiB resident (~20.5 GiB peak), fitting comfortably inside Radeon 8060S's
    // 29 GiB WDDM ceiling with zero reload latency between stages.
    auto denoiser = setup.model("backbone", "load", [&] {
        return std::make_unique<vidu::AvatarBackbone>(bundle.component("backbone"));
    });
    auto refinement = open_refinement(bundle, setup);
    const int live_scale = args.nanovsr.empty() ? 1 : args.sr_scale;
    std::unique_ptr<vidu::NanoVsr> upscaler;
    if (!args.nanovsr.empty()) upscaler = std::make_unique<vidu::NanoVsr>(args.nanovsr);

    live_message({{"event", "ready"}, {"width", args.width * live_scale},
                  {"height", args.height * live_scale}, {"fps", fps}});

    struct Cancelled {};
    std::mutex input_mutex;
    std::condition_variable input_ready;
    std::deque<std::string> lines;
    bool input_closed = false;
    std::atomic<int64_t> cancelled_id{-1};
    std::thread([&] {
        for (std::string line; std::getline(std::cin, line);) {
            const auto msg = json::parse(line, nullptr, false);
            if (msg.is_object() && msg.contains("cancel") && msg["cancel"].is_number_integer()) {
                cancelled_id = msg["cancel"].get<int64_t>();
                continue;
            }
            std::lock_guard<std::mutex> lock(input_mutex);
            lines.push_back(std::move(line));
            input_ready.notify_one();
        }
        std::lock_guard<std::mutex> lock(input_mutex);
        input_closed = true;
        input_ready.notify_one();
    }).detach();

    while (true) {
        std::string line;
        {
            std::unique_lock<std::mutex> lock(input_mutex);
            input_ready.wait(lock, [&] { return input_closed || !lines.empty(); });
            if (lines.empty()) break;
            line = std::move(lines.front());
            lines.pop_front();
        }
        bool refining = false;
        int64_t sent = 0;
        try {
            const auto request = json::parse(line);
            args.duration = request.at("duration").get<double>();
            args.seed = request.value("seed", int64_t(42));
            const auto id = request.value("id", int64_t(-1));
            const auto poll = [&] { if (id >= 0 && cancelled_id.load() == id) throw Cancelled{}; };
            if (!std::isfinite(args.duration) || args.duration < 1.0 || args.duration > 12.0 ||
                args.duration * 2.0 != std::round(args.duration * 2.0))
                throw std::invalid_argument("Live duration must be 1-12 seconds in half-second steps");

            const auto start = Clock::now();
            const bool quiet = request.value("quiet", false);
            const int64_t samples = std::llround(args.duration * sample_rate);
            Tensor waveform;
            if (quiet) {
                waveform = Tensor({1, 2, samples}, DataType::FP32, Backend::CPU);
                waveform.zero_();
            } else {
                waveform = media::audio(request.at("audio").get<std::string>(), static_cast<int>(samples), tmp);
            }
            Timing timing{.benchmark = false};
            auto [codes, audio] = encode_audio(bundle, waveform, timing, dac.get(), speech.get());
            const int style = quiet ? 1 : 0;
            auto generated = run_backbone(args, bundle, anchors, audio, {styles[style]}, {text[style]}, {},
                                          timing, denoiser.get(), poll);
            denoiser->reset();
            h3::release_gpu_cache(false);
            poll();
            refining = true;

            // Prepare 1-frame lead stereo PCM
            const auto* w0 = static_cast<const float*>(waveform.data());
            const auto* w1 = w0 + samples;
            const int64_t sync_len = frame_samples + samples;
            std::vector<int16_t> sync_pcm(static_cast<size_t>(sync_len) * 2, 0);
            for (int64_t i = 0; i < samples; ++i) {
                sync_pcm[(frame_samples + i) * 2 + 0] = static_cast<int16_t>(std::clamp(std::floor(w0[i] * 32768.f), -32768.f, 32767.f));
                sync_pcm[(frame_samples + i) * 2 + 1] = static_cast<int16_t>(std::clamp(std::floor(w1[i] * 32768.f), -32768.f, 32767.f));
            }

            double first_window_seconds = 0.0;
            run_refine(args, bundle, anchors, generated.latents, codes, timing, &refinement, [&](const Tensor& decoded) {
                poll();
                const int64_t count = std::min<int64_t>(decoded.size(0), samples / frame_samples - sent);
                if (!count) return;
                const auto window = decoded.slice_first_dim(0, count);
                const auto frames = upscaler ? upscaler->upscale(window, live_scale) : window;
                const auto rgb = h3::hip::fp32_nchw_to_rgb24_nhwc(frames).to_cpu();
                const size_t pcm_bytes = static_cast<size_t>(count * frame_samples) * 2 * sizeof(int16_t);
                const auto* pcm_ptr = reinterpret_cast<const char*>(sync_pcm.data() + sent * frame_samples * 2);
                if (sent == 0) first_window_seconds = elapsed_sec(start);
                live_message({{"event", "frames"}, {"count", count},
                              {"rgb_bytes", rgb.size_bytes()}, {"pcm_bytes", pcm_bytes}});
                std::cout.write(static_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size_bytes()));
                std::cout.write(pcm_ptr, static_cast<std::streamsize>(pcm_bytes));
                std::cout.flush();
                if (!std::cout) throw std::runtime_error("Live media pipe closed");
                sent += count;
            });
            h3::release_gpu_cache(false);

            const auto result = json{{"event", "done"}, {"frames", sent}, {"seconds", elapsed_sec(start)},
                                     {"first_window_seconds", first_window_seconds},
                                     {"refiner_transfer_seconds", 0.0}, {"stages", timing.stages}};
            trace(result);
            live_message(result);
        } catch (const Cancelled&) {
            live_message({{"event", "cancelled"}, {"frames", sent}});
            if (refining) {
                refinement.refiner->reset();
                refinement.decoder->reset();
            } else {
                denoiser->reset();
            }
            h3::release_gpu_cache(false);
        } catch (const std::exception& error) {
            live_message({{"event", "error"}, {"message", error.what()}});
            std::cout.flush();
            std::_Exit(1);
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "vidu_generate (Windows AMD HIP) --model-root DIR --image IMAGE --audio AUDIO "
                         "--prompt TEXT [--prompt-file FILE] --avatar-size WIDTH HEIGHT --duration SECONDS "
                         "--output FILE.mp4 [--exact-duration] [--benchmark] [--inference-only] "
                         "[--nanovsr WEIGHTS.safetensors --upscale 2|4]\n"
                         "vidu_generate --live-worker --model-root DIR --image IMAGE --avatar-size WIDTH HEIGHT "
                         "[--nanovsr WEIGHTS.safetensors --upscale 2] --output SCRATCH_DIR\n";
            return 0;
        }
        auto args = parse_options(argc, argv);
        if (args.live_worker) return run_live_worker(std::move(args));

        media::Scratch tmp(args.output.parent_path());
        const auto started = Clock::now();
        if (!args.width) {
            const auto [w, h] = scaled_size(args.image, args.preset, tmp);
            args.width = w * 2;
            args.height = h * 2;
        }
        const auto text = load_captions(args);
        const auto changes = load_references(args);
        for (int chunk = 0; chunk < int(args.duration * 2.0); ++chunk) active_caption(text, chunk / 2.0);

        vidu::AvatarMiniBundle bundle(args.root);
        const auto waveform = media::audio(args.audio, static_cast<int>(std::llround(args.duration * sample_rate)), tmp);
        Timing timing{.benchmark = args.benchmark};

        auto encoded_text = encode_text(bundle.component("text_encoder"), text, timing, tmp);
        auto [dac, audio] = encode_audio(bundle, waveform, timing);
        h3::release_gpu_cache(false);
        auto anchors = encode_anchors(args, bundle, changes, timing, tmp);
        h3::release_gpu_cache(false);

        auto generated = run_backbone(args, bundle, anchors, audio, text, encoded_text, changes, timing);
        auto frames = run_refine(args, bundle, anchors, generated.latents, dac, timing);
        if (args.exact) frames = frames.slice_first_dim(0, std::llround(args.duration * fps));
        if (!args.nanovsr.empty()) {
            h3::release_gpu_cache(false);
            auto sr = timing.model("nanovsr", "load", [&] { return std::make_unique<vidu::NanoVsr>(args.nanovsr); });
            frames = timing.stage("nanovsr", [&] {
                return timing.model("nanovsr", "infer", [&] {
                    return sr->upscale_windows(frames, args.sr_scale, 15);
                });
            });
        }

        json report{
            {"status", "passed"},
            {"backend", "locavatar-vidu-amd-hip"},
            {"seed", args.seed},
            {"base_size", {args.width, args.height}},
            {"backbone_size", {args.width / 2, args.height / 2}},
            {"output_size", {frames.size(3), frames.size(2)}},
            {"frames", frames.size(0)},
            {"fps", fps},
            {"peak_gpu_gb", double(h3::gpu_peak_bytes()) / double(size_t{1} << 30)},
            {"gpu_limit_gb", double(h3::gpu_memory_limit()) / double(size_t{1} << 30)},
            {"model_timings", timing.cold},
            {"stages", timing.stages},
            {"prompt_changes", generated.prompts},
            {"reference_changes", generated.references}
        };
        if (args.benchmark) {
            report["warm_seconds"] = timing.total;
            report["warm_generation_fps"] = double(frames.size(0)) / timing.total;
            report["warm_model_timings"] = timing.warm;
        }
        if (!args.inference_only) {
            const auto start = Clock::now();
            report["media"] = media::mux(args.output, frames, waveform, tmp);
            report["media"]["mux_probe_seconds"] = elapsed_sec(start);
        }
        report["seconds"] = elapsed_sec(started);
        auto report_path = args.output;
        media::write(report_path.replace_extension(".json"), report.dump(2) + "\n");
        report.erase("media");
        trace(report);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
