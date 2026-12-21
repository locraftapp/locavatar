#include "api/vidu_native_api.h"
#include "api/vidu_native_media.h"
#include "models/nanovsr.h"
#include "models/vidu_avatar.h"

#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <optional>
#include "platform/platform.h"
#include "platform/sha256.h"
#include <set>
#include <thread>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
namespace fs = std::filesystem;
using nlohmann::json;
using at::Tensor;
using Clock = std::chrono::steady_clock;
using Model = std::unique_ptr<void, void (*)(void*)>;
namespace media = vidu::media;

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
    double duration = 1;
    bool exact = false, benchmark = false, inference_only = false, cache_text_bf16 = false;
    bool live_worker = false;
    bool batch_daemon = false;
    int pipeline_mode = -1; // -1 = auto, 0 = off, 1 = on
    int backbone_math = 2, refiner_cache = 0, sage_attention = -1;
};

Options options(int argc, char** argv) {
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
            const std::map<std::string, int> presets{{"384", 384}, {"512", 512}, {"768", 768}, {"360p", 480},
                  {"480p", 640}, {"540p", 720}, {"720p", 960}, {"1080p", 1440}};
            args.preset = presets.at(next());
        } else if (key == "--benchmark") args.benchmark = true;
        else if (key == "--live-worker") args.live_worker = true;
        else if (key == "--batch-daemon") args.batch_daemon = true;
        else if (key == "--exact-duration") args.exact = true;
        else if (key == "--inference-only") args.inference_only = true;
        else if (key == "--fast-math") args.backbone_math = 0;
        else if (key == "--split-kv") args.backbone_math = 1;
        else if (key == "--cache-backbone-bf16") args.backbone_math = 3;
        else if (key == "--cache-backbone-mxfp8") args.backbone_math = 4;
        else if (key == "--cache-backbone-nvfp4") args.backbone_math = 5;
        else if (key == "--cache-text-bf16") args.cache_text_bf16 = true;
        else if (key == "--pipeline") args.pipeline_mode = 1;
        else if (key == "--no-pipeline") args.pipeline_mode = 0;
        else if (key == "--cache-refiner-bf16") args.refiner_cache = 1;
        else if (key == "--cache-refiner-mxfp8") args.refiner_cache = 2;
        else if (key == "--cache-refiner-nvfp4") args.refiner_cache = 3;
        else if (key == "--no-weight-cache") vidu::platform::set_env("LOCAVATAR_WEIGHT_CACHE", "0");
        else if (key == "--weight-cache") vidu::platform::set_env("LOCAVATAR_WEIGHT_CACHE", next());
        else if (key == "--sage-attention") {
            const auto v = next();
            if (v == "none" || v == "0") args.sage_attention = 0;
            else if (v == "refiner" || v == "1") args.sage_attention = 1;
            else if (v == "all" || v == "2") args.sage_attention = 2;
            else throw std::invalid_argument("Unsupported --sage-attention value: " + v);
        }
        else if ((key == "--task" && next() == "avatar") || (key == "--variant" && next() == "mini") ||
                 ((key == "--text-device" || key == "--dac-device") && next() == "cuda")) continue;
        else throw std::invalid_argument("Unknown or unsupported option " + key);
    }
    if (args.live_worker) {
        // NanoVSR is optional here: without it the worker streams the generated size directly,
        // which is how the larger avatar sizes stay within their frame budget.
        if (args.root.empty() || args.image.empty() || args.output.empty() ||
            !args.width || args.threads < 1 || (!args.nanovsr.empty() && args.sr_scale != 2) || args.benchmark)
            throw std::invalid_argument("Live worker requires model root, image, explicit size, NanoVSR x2 and a scratch directory in --output");
        return args;
    }
    if (args.batch_daemon) {
        if (args.root.empty() || args.output.empty() || args.threads < 1)
            throw std::invalid_argument("Batch daemon requires --model-root and --output scratch dir");
        return args;
    }
    if (args.root.empty() || args.image.empty() || args.audio.empty() || (args.prompt.empty() == args.prompt_file.empty()) ||
        args.output.extension() != ".mp4" || !std::isfinite(args.duration) || args.duration < 1 ||
        args.duration > INT_MAX / sample_rate || args.duration * 2 != std::round(args.duration * 2) || args.threads < 1 ||
        args.seed < 0 || (args.sr_scale != 2 && args.sr_scale != 4))
        throw std::invalid_argument("Expected model, image, audio, prompt, output and duration in 0.5-second steps");
    auto report = args.output;
    if (fs::exists(args.output) || fs::exists(report.replace_extension(".json")))
        throw std::invalid_argument("Output or timing report already exists");
    return args;
}

void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void sync() { cuda_check(cudaStreamSynchronize(nullptr)); }

void checked(int code, bool transformer = false) {
    if (code) throw std::runtime_error(transformer ? vidu_refiner_error() : vidu_conditioning_error());
}

Model handle(void* value, void (*close)(void*), bool transformer = false) {
    checked(!value, transformer);
    return Model(value, close);
}

double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

bool live_trace = false;
void trace(const json& entry) { (live_trace ? std::cerr : std::cout) << entry.dump() << std::endl; }

struct Timing {
    json cold = json::object(), warm = json::object(), stages = json::object();
    double total = 0;
    bool second = false;
    bool benchmark;

    template <class Run>
    auto model(const std::string& name, const std::string& operation, Run run) {
        const auto start = Clock::now();
        auto result = run();
        sync();
        const double elapsed = seconds(start);
        auto& entry = (second ? warm : cold)[name][operation];
        const double previous = entry.is_object() ? entry.at("seconds").get<double>() : 0;
        const int count = entry.is_object() ? entry.at("calls").get<int>() : 0;
        entry = {{"seconds", previous + elapsed}, {"calls", count + 1}};
        if (operation.starts_with("load")) trace({{"model", name}, {"operation", operation}, {"seconds", elapsed}});
        return result;
    }

    template <class Run>
    auto stage(const std::string& name, Run run) {
        trace({{"stage_start", name}});
        sync();
        auto start = Clock::now();
        auto result = run();
        sync();
        auto& entry = stages[name];
        entry["first_pass_seconds"] = seconds(start);
        if (benchmark) {
            result = decltype(result){};
            second = true;
            start = Clock::now();
            result = run();
            sync();
            const double elapsed = seconds(start);
            entry["warm_seconds"] = elapsed;
            total += elapsed;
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

std::vector<Caption> captions(const Options& args) {
    if (args.prompt_file.empty()) return {{0, args.duration, args.prompt}};
    auto input = media::read(args.prompt_file);
    const auto first = input.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) throw std::invalid_argument("Empty prompt file");
    if (input[first] != '[' && input[first] != '{') return {{0, args.duration, input}};
    auto payload = json::parse(input);
    if (payload.is_object()) {
        if (!payload.contains("start") && !payload.contains("time_range")) return {{0, args.duration, payload.dump()}};
        payload = json::array({payload});
    }
    std::vector<Caption> result;
    for (auto item : payload) {
        Caption segment;
        if (item.is_array() && item.size() == 3) segment = {item[0], item[1], item[2]};
        else if (item.contains("time_range")) {
            const auto bounds = item.at("time_range");
            item.erase("time_range");
            segment = {bounds.at(0), bounds.at(1), item.size() == 1 && item.contains("prompt") ?
                        item.at("prompt").get<std::string>() : item.dump()};
        } else segment = {item.at("start"), item.at("end"), item.at("prompt")};
        if (!std::isfinite(segment.begin) || !std::isfinite(segment.end) || segment.begin < 0 || segment.begin >= segment.end ||
            segment.text.find_first_not_of(" \t\r\n") == std::string::npos || (!result.empty() && segment.begin + 1e-6 < result.back().end))
            throw std::invalid_argument("Invalid or overlapping prompt segment");
        result.push_back(std::move(segment));
    }
    if (result.empty()) throw std::invalid_argument("Empty prompt timeline");
    result.back().end = std::max(result.back().end, args.duration);
    result.erase(std::remove_if(result.begin(), result.end(), [&](const auto& segment) { return segment.begin >= args.duration; }), result.end());
    for (auto& segment : result) segment.end = std::min(segment.end, args.duration);
    return result;
}

std::vector<Reference> references(const Options& args) {
    if (args.reference_file.empty()) return {};
    std::vector<Reference> result;
    double previous = -1;
    auto input = json::parse(media::read(args.reference_file));
    if (!input.is_array()) throw std::invalid_argument("Reference timeline must be an array");
    for (const auto& item : input) {
        Reference entry{item.at("start"), {}};
        const auto& images = item.at("images");
        if (!images.is_array() || images.size() > 3 || !std::isfinite(entry.start) || entry.start < 0 || entry.start <= previous)
            throw std::invalid_argument("Invalid reference timeline segment");
        previous = entry.start;
        if (entry.start >= args.duration) continue;
        for (const auto& image : images) entry.paths.push_back(fs::canonical(args.reference_file.parent_path() / image.get<std::string>()));
        result.push_back(std::move(entry));
    }
    return result;
}

size_t active_caption(const std::vector<Caption>& sequence, double timestamp) {
    for (size_t index = 0; index < sequence.size(); ++index)
        if (sequence[index].begin <= timestamp && timestamp < sequence[index].end) return index;
    throw std::invalid_argument("Prompt timeline has a gap at " + std::to_string(timestamp));
}

std::string digest(const std::string& text) {
    return vidu::sha256_hex(vidu::sha256(text));
}

std::pair<int, int> scaled_size(const fs::path& path, int preset, const media::Scratch& tmp) {
    const auto [width, height] = media::image_size(path, tmp);
    const auto ratio = preset / std::sqrt(double(width) * height);
    return {std::max(1, int(std::nearbyint(width * ratio / 16))) * 16,
            std::max(1, int(std::nearbyint(height * ratio / 16))) * 16};
}

at::TensorOptions gpu(at::ScalarType type = at::kFloat, int device = 0) {
    return at::TensorOptions().device(at::Device(at::kCUDA, device)).dtype(type);
}

Tensor encode_image(void* handle, const Tensor& pixels, int device = 0) {
    const auto height = pixels.size(3), width = pixels.size(4);
    auto input = pixels.to(at::Device(at::kCUDA, device)).contiguous();
    auto latent = at::empty({1, 48, 1, height / vae_scale, width / vae_scale}, gpu(at::kFloat, device));
    checked(vidu_video_vae_encode(handle, input.data_ptr(), latent.data_ptr(), height, width));
    return latent;
}

std::vector<Tensor> encode_text(const fs::path& path, const std::vector<Caption>& sequence, Timing& timing,
                                const media::Scratch& tmp, bool cache_bf16) {
#ifdef _WIN32
    const auto tokenizer = vidu::platform::executable_dir() / "vidu-tokenizer.exe";
#else
    const auto tokenizer = fs::read_symlink("/proc/self/exe").parent_path() / "vidu-tokenizer";
#endif
    const auto input = tmp.path / "prompts.json", output = tmp.path / "tokens.json";
    json text = json::array();
    for (const auto& segment : sequence) text.push_back(segment.text);
    media::write(input, text.dump());
    media::run({tokenizer.string(), (path / "tokenizer.json").string()}, input, output);
    const auto token_rows = json::parse(media::read(output)).get<std::vector<std::vector<int64_t>>>();
    if (token_rows.size() != sequence.size()) throw std::runtime_error("Unexpected token batch");
    const int64_t batch = token_rows.size();
    int64_t length = 0;
    for (const auto& row : token_rows) length = std::max(length, int64_t(row.size()));
    const auto tokenizer_config = json::parse(media::read(path / "config.json"));
    const auto pad = tokenizer_config.at("encoder").value("pad_token_id", int64_t(0));
    auto ids = at::full({batch, length}, pad, at::kLong);
    auto mask = at::zeros_like(ids);
    for (int64_t row = 0; row < batch; ++row) {
        if (token_rows[row].empty()) throw std::runtime_error("Empty tokenized caption");
        std::copy(token_rows[row].begin(), token_rows[row].end(), ids.data_ptr<int64_t>() + row * length);
        std::fill_n(mask.data_ptr<int64_t>() + row * length, token_rows[row].size(), 1);
    }
    auto model = timing.model("text_encoder", "load", [&] {
        return handle(cache_bf16 ? vidu_t5_open_cached(path.string().c_str()) : vidu_t5_open(path.string().c_str()), vidu_t5_close);
    });
    return timing.stage("text_conditioning", [&] { return timing.model("text_encoder", "encode", [&] {
        auto input_ids = ids.to(at::kCUDA), input_mask = mask.to(at::kCUDA);
        auto encoded = at::empty({batch, length, 3584}, gpu(at::kBFloat16));
        checked(vidu_t5_encode(model.get(), input_ids.data_ptr(), input_mask.data_ptr(), encoded.data_ptr(), batch, length));
        std::vector<Tensor> result;
        for (int64_t row = 0; row < batch; ++row) result.push_back(encoded.select(0, row).narrow(0, 0, token_rows[row].size()));
        return result;
    }); });
}

float pairwise_sum(const float* data, int64_t length) {
    if (length < 8) {
        float sum = -0.0f;
        for (int64_t index = 0; index < length; ++index) sum += data[index];
        return sum;
    }
    if (length > 128) {
        const auto middle = length / 2 / 8 * 8;
        return pairwise_sum(data, middle) + pairwise_sum(data + middle, length - middle);
    }
    std::array<float, 8> sums;
    std::copy_n(data, sums.size(), sums.begin());
    int64_t index = sums.size();
    for (; index + 8 <= length; index += 8) {
        for (size_t lane = 0; lane < sums.size(); ++lane) sums[lane] += data[index + lane];
    }
    float sum = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    for (; index < length; ++index) sum += data[index];
    return sum;
}

float reference_mean(const Tensor& values) {
    constexpr int64_t block_size = 8192;
    float sum = 0;
    const auto* data = values.const_data_ptr<float>();
    for (int64_t start = 0; start < values.numel(); start += block_size) {
        sum += pairwise_sum(data + start, std::min(block_size, values.numel() - start));
    }
    return sum / float(values.numel());
}

Tensor speech_input(const Tensor& audio, int tokens) {
    constexpr int width = 19;
    constexpr double cutoff = 0.99;
    const auto linear = (at::arange(-width, width + 3, at::kFloat) / 3 * cutoff).clamp(-6, 6);
    const auto window = (linear * pi / 6 / 2).cos().square();
    const auto angle = linear * pi;
    const auto filter = (at::where(angle == 0, 1.0, angle.sin() / angle) * window * (cutoff / 3)).view({1, 1, -1});
    auto mono = at::conv1d(at::constant_pad_nd(audio.mean(1, true), {width, width + 3}), filter, {}, {3}, at::IntArrayRef{0}, {1}, 1)
        .flatten(1).slice(1, 0, (audio.size(2) + 2) / 3);
    const int needed = 400 + (tokens - 1) * 320;
    if (mono.size(1) < needed) mono = at::constant_pad_nd(mono, {0, needed - mono.size(1)});
    const auto centered = mono - reference_mean(mono);
    const float deviation = std::sqrt(double(reference_mean(centered.square())) + 1e-7);
    auto* data = centered.data_ptr<float>();
    for (int64_t index = 0; index < centered.numel(); ++index) data[index] /= deviation;
    return centered.to(gpu(at::kBFloat16));
}

std::pair<Tensor, Tensor> encode_audio(const vidu::AvatarMiniBundle& bundle, const Tensor& audio, Timing& timing,
                                      const Model* resident_dac = nullptr, const Model* resident_speech = nullptr) {
    auto dac = resident_dac ? Model(nullptr, vidu_dac_close) : timing.model("audio_vae", "load", [&] {
        return handle(vidu_dac_open_with_math(bundle.component("audio_vae").string().c_str(), 1), vidu_dac_close, true);
    });
    auto speech = resident_speech ? Model(nullptr, vidu_wav2vec_close) : timing.model("wav2vec", "load", [&] {
        return handle(vidu_wav2vec_open(bundle.component("wav2vec").string().c_str()), vidu_wav2vec_close);
    });
    const auto waveform = audio.clamp(-1, 1);
    const auto body = waveform.size(2) / dac_stride;
    const auto head = at::zeros({1, 2, head_samples});
    return timing.stage("audio_conditioning", [&] {
        auto codes = timing.model("audio_vae", "encode", [&] {
            const auto encode = [&](const Tensor& slice) {
                const auto size = slice.size(2);
                auto input = slice.to(at::kCUDA).contiguous();
                auto out = at::empty({1, 64, (size + 4) / dac_stride}, gpu());
                checked(vidu_dac_encode((resident_dac ? resident_dac : &dac)->get(), input.data_ptr(), out.data_ptr(), 1, size, out.size(2)), true);
                return out;
            };
            std::vector<Tensor> windows{encode(head)};
            for (int64_t start = 0; start < body; start += chunk_tokens) {
                const auto left = std::max<int64_t>(0, start - 5), right = std::min<int64_t>(body, start + chunk_tokens + 5);
                windows.push_back(encode(waveform.slice(2, left * dac_stride, right * dac_stride)).narrow(2, start - left, chunk_tokens));
            }
            return at::cat(windows, 2);
        });
        auto phonemes = timing.model("wav2vec", "encode", [&] {
            auto input = speech_input(at::cat({head, waveform}, 2), body + head_tokens);
            auto result = at::empty({1, body + head_tokens, 768}, gpu(at::kBFloat16));
            checked(vidu_wav2vec_encode((resident_speech ? resident_speech : &speech)->get(), input.data_ptr(), result.data_ptr(), 1, input.size(1), result.size(1)));
            return result;
        });
        return std::pair{codes, at::cat({codes.to(at::kBFloat16).transpose(1, 2), phonemes}, 2).squeeze(0)};
    });
}

struct Anchors { Tensor low, high; std::map<fs::path, Tensor> references; };

Anchors encode_anchors(const Options& args, const vidu::AvatarMiniBundle& bundle, const std::vector<Reference>& changes,
                       Timing& timing, const media::Scratch& tmp) {
    auto low = media::image(args.image, args.width / 2, args.height / 2, tmp);
    auto high = media::image(args.image, args.width, args.height, tmp);
    std::map<fs::path, Tensor> refs;
    for (const auto& item : changes) for (const auto& path : item.paths) {
        if (refs.contains(path)) continue;
        const auto [width, height] = scaled_size(path, args.preset, tmp);
        if (int64_t(width) * height > 2 * args.preset * args.preset) throw std::invalid_argument("Reference exceeds the backbone grid");
        refs.emplace(path, media::image(path, width, height, tmp, true));
    }
    auto model = timing.model("video_vae", "load_initial_encoder", [&] {
        return handle(vidu_video_vae_open(bundle.component("video_vae").string().c_str(), false), vidu_video_vae_close);
    });
    return timing.stage("encode_pixels", [&] { return timing.model("video_vae", "encode_initial", [&] {
        Anchors result{encode_image(model.get(), low), encode_image(model.get(), high), {}};
        for (const auto& [path, input] : refs) result.references.emplace(path, encode_image(model.get(), input));
        return result;
    }); });
}

struct BackboneOutput { std::vector<Tensor> latents; json prompts, references; };

BackboneOutput backbone(const Options& args, const Anchors& anchors, const Tensor& audio, const std::vector<Caption>& sequence,
                        const std::vector<Tensor>& captions, const std::vector<Reference>& images, Timing& timing,
                        const Model* resident = nullptr, const std::function<void()>& poll = {}) {
    auto loaded = resident ? Model(nullptr, vidu_backbone_close) : timing.model("backbone", "load", [&] {
        return handle(vidu_backbone_open_with_attention(args.root.string().c_str(), args.backbone_math), vidu_backbone_close, true);
    });
    const auto& model = resident ? *resident : loaded;
    return timing.stage("backbone", [&] {
        vidu_backbone_reset(model.get());
        auto noise = handle(vidu_noise_open(args.seed), vidu_noise_close);
        const int height = args.height / 32, width = args.width / 32;
        BackboneOutput out{{}, json::array(), json::array()};
        size_t previous = sequence.size(), reference_index = 0;
        std::vector<const void*> pointers;
        std::vector<int> grids;
        for (int index = 0; index <= int(args.duration * 2); ++index) {
            if (poll) poll();
            const bool prefill = index == 0;
            const auto timestamp = std::max(0, index - 1) / 2.0;
            const auto segment = active_caption(sequence, timestamp);
            Tensor caption;
            if (segment != previous) {
                const auto& selected = sequence[segment];
                caption = captions[segment];
                out.prompts.push_back({{"chunk", index}, {"body_seconds", timestamp}, {"segment", segment},
                                       {"start", selected.begin}, {"end", selected.end}, {"sha256", digest(selected.text)}});
                previous = segment;
            }
            auto next_reference = reference_index;
            while (next_reference < images.size() && images[next_reference].start <= timestamp) ++next_reference;
            if (next_reference != reference_index) {
                reference_index = next_reference;
                const auto& change = images[reference_index - 1];
                json paths = json::array();
                pointers.clear();
                grids.clear();
                for (const auto& path : change.paths) {
                    const auto& ref = anchors.references.at(path);
                    paths.push_back(path.string());
                    pointers.push_back(ref.const_data_ptr());
                    grids.push_back(ref.size(3));
                    grids.push_back(ref.size(4));
                }
                out.references.push_back({{"chunk", index}, {"body_seconds", timestamp}, {"start", change.start}, {"images", paths}});
            }
            out.latents.push_back(timing.model("backbone", "infer", [&] {
                const int frames = prefill ? 1 : 3;
                auto input = prefill ? anchors.low.select(0, 0).select(1, 0).flatten(1).transpose(0, 1).contiguous() :
                                       at::empty({frames * height * width, 48}, gpu());
                if (!prefill) checked(vidu_noise_fill(noise.get(), input.data_ptr(), input.size(0)));
                auto state = at::empty({1, 48, frames, height, width}, gpu());
                auto sound = audio.narrow(0, prefill ? 0 : head_tokens + (index - 1) * chunk_tokens, prefill ? head_tokens : chunk_tokens);
                checked(vidu_backbone_infer(model.get(), input.data_ptr(), caption.defined() ? caption.const_data_ptr() : nullptr,
                                           sound.const_data_ptr(), state.data_ptr(), height, width,
                                           caption.defined() ? caption.size(0) : 0, prefill, pointers.data(), grids.data(), pointers.size()), true);
                return state.to(at::kBFloat16);
            }));
        }
        return out;
    });
}

struct Refinement {
    Model encoder, decoder, model;
};

Refinement open_refinement(const Options& args, const vidu::AvatarMiniBundle& bundle, Timing& timing) {
    return {
        timing.model("video_vae", "load", [&] { return handle(vidu_video_vae_open(bundle.component("video_vae").string().c_str(), false), vidu_video_vae_close); }),
        timing.model("lightvae", "load", [&] { return handle(vidu_video_vae_open(bundle.component("lightvae").string().c_str(), true), vidu_video_vae_close); }),
        timing.model("refiner", "load", [&] {
            return handle(vidu_refiner_open_with_cache(args.root.string().c_str(), args.refiner_cache), vidu_refiner_close, true);
        })
    };
}

Tensor refine(const Options& args, const vidu::AvatarMiniBundle& bundle, const Anchors& anchors,
              const std::vector<Tensor>& low, const Tensor& audio, Timing& timing,
              const Refinement* resident = nullptr, const std::function<void(const Tensor&)>& emit = {}) {
    std::optional<h3::CudaWeightSet> managed_refiner;
    if (!resident) {
        size_t free_mem = 0, total_mem = 0;
        cudaSetDevice(0);
        if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && total_mem < (size_t{20} << 30)) {
            int managed = 0;
            if (cudaDeviceGetAttribute(&managed, cudaDevAttrConcurrentManagedAccess, 0) == cudaSuccess && managed)
                managed_refiner.emplace();
        }
    }
    auto loaded = resident ? std::optional<Refinement>{} : open_refinement(args, bundle, timing);
    if (managed_refiner) managed_refiner->finish_allocation();
    const auto& [encoder, decoder, model] = resident ? *resident : *loaded;
    const auto first = at::cat({low[0], low[1]}, 2);
    const int height = args.height / 32, width = args.width / 32;
    const int64_t count = std::llround(args.duration * fps) + 1;
    return timing.stage("refiner_decode_feedback", [&] {
        vidu_refiner_reset(model.get());
        vidu_video_vae_reset(decoder.get());
        auto anchor = anchors.high;
        auto output = at::empty({count, 3, args.height, args.width}, gpu());
        int64_t start = 0, decoded = 0;
        for (size_t index = 1; index < low.size(); ++index) {
            const auto input = (index == 1 ? first : low[index]).to(at::kFloat);
            auto sound = audio.narrow(2, head_tokens + (index - 1) * chunk_tokens, chunk_tokens).squeeze(0).transpose(0, 1).contiguous();
            const int frames = input.size(2);
            auto latent = timing.model("refiner", "infer", [&] {
                auto state = at::empty({1, 48, frames, 2 * height, 2 * width}, gpu());
                checked(vidu_refiner_infer(model.get(), input.const_data_ptr(), sound.const_data_ptr(), anchor.const_data_ptr(),
                                          state.data_ptr(), frames, height, width, chunk_tokens, start, args.seed), true);
                return state.to(at::kBFloat16);
            });
            const int pixels = frames * 4 - (index == 1 ? 3 : 0);
            auto frames_view = timing.model("lightvae", "decode", [&] {
                auto dest = output.narrow(0, decoded, pixels);
                checked(vidu_video_vae_decode(decoder.get(), latent.data_ptr(), dest.data_ptr(), frames, 2 * height, 2 * width, true));
                return dest;
            });
            if (index + 1 < low.size()) anchor = timing.model("video_vae", "encode_feedback", [&] {
                return encode_image(encoder.get(), frames_view.narrow(0, pixels - 1, 1).unsqueeze(2));
            });
            start += frames;
            decoded += pixels;
            if (emit) emit(frames_view);
        }
        if (decoded != count) throw std::runtime_error("Unexpected LightVAE frame count");
        vidu_video_vae_reset(decoder.get());
        return output;
    });
}

template <typename T>
class Channel {
public:
    explicit Channel(size_t capacity = 4) : cap_(capacity) {}

    bool push(T item) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_full_.wait(lock, [&] { return closed_ || aborted_ || queue_.size() < cap_; });
        if (closed_ || aborted_) return false;
        queue_.push_back(std::move(item));
        cv_empty_.notify_one();
        return true;
    }

    bool pop(T& out) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_empty_.wait(lock, [&] { return closed_ || aborted_ || !queue_.empty(); });
        if (aborted_ || queue_.empty()) return false;
        out = std::move(queue_.front());
        queue_.pop_front();
        cv_full_.notify_one();
        return true;
    }

    template <typename Rep, typename Period>
    bool try_pop_for(T& out, const std::chrono::duration<Rep, Period>& timeout) {
        std::unique_lock<std::mutex> lock(mu_);
        if (!cv_empty_.wait_for(lock, timeout, [&] { return closed_ || aborted_ || !queue_.empty(); }))
            return false;
        if (aborted_ || queue_.empty()) return false;
        out = std::move(queue_.front());
        queue_.pop_front();
        cv_full_.notify_one();
        return true;
    }

    bool empty_and_done() {
        std::lock_guard<std::mutex> lock(mu_);
        return aborted_ || (closed_ && queue_.empty());
    }

    void close() {
        std::lock_guard<std::mutex> lock(mu_);
        closed_ = true;
        cv_empty_.notify_all();
        cv_full_.notify_all();
    }

    void abort() {
        std::lock_guard<std::mutex> lock(mu_);
        aborted_ = true;
        cv_empty_.notify_all();
        cv_full_.notify_all();
    }

private:
    size_t cap_;
    std::mutex mu_;
    std::condition_variable cv_empty_, cv_full_;
    std::deque<T> queue_;
    bool closed_ = false, aborted_ = false;
};

int select_pipeline_gpus(const Options& args) {
    if (args.pipeline_mode == 0) return 0;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
        if (args.pipeline_mode == 1) throw std::runtime_error("--pipeline requires at least 2 CUDA GPUs");
        return 0;
    }
    int requested = 0;
    if (const char* env = std::getenv("LOCAVATAR_PIPELINE_GPUS"); env && *env) {
        requested = std::atoi(env);
        if (requested != 2 && requested != 4)
            throw std::invalid_argument("LOCAVATAR_PIPELINE_GPUS must be 2 or 4");
        if (requested > count)
            throw std::runtime_error("LOCAVATAR_PIPELINE_GPUS exceeds visible CUDA GPUs");
    }
    if (args.pipeline_mode == 1) {
        if (requested) return requested;
        return count >= 4 ? 4 : 2;
    }
    // Auto mode: enable 4-GPU pipeline on <20 GiB multi-GPU hosts (e.g. 4x RTX 2080 Ti).
    size_t free_mem = 0, total_mem = 0;
    cudaSetDevice(0);
    if (count >= 4 && cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && total_mem < (size_t{20} << 30)) {
        return requested ? requested : 4;
    }
    return 0;
}

struct PipelineResult {
    Tensor frames;
    json prompts, references;
};

PipelineResult run_pipeline(int pipeline_gpus, const Options& args, const vidu::AvatarMiniBundle& bundle,
                            const Anchors& anchors, const Tensor& dac, const Tensor& audio,
                            const std::vector<Caption>& sequence, const std::vector<Tensor>& captions,
                            const std::vector<Reference>& images, Timing& timing) {
    // 2-GPU pipeline: GPU 0 Backbone; GPU 1 Refiner + LightVAE/VideoVAE + NanoVSR.
    // 4-GPU pipeline: GPU 0+1 Backbone; GPU 2+3 Refiner + LightVAE/VideoVAE(GPU 2) + NanoVSR(GPU 3).
    const bool two_gpu = (pipeline_gpus == 2);
    const int ref_home = two_gpu ? 1 : 2;
    const int sr_dev = two_gpu ? 1 : 3;
    vidu::platform::set_env("LOCAVATAR_BACKBONE_DEVICES", two_gpu ? "0" : "0,1");
    vidu::platform::set_env("LOCAVATAR_REFINER_DEVICES", two_gpu ? "1" : "2,3");

    Model backbone_model(nullptr, vidu_backbone_close);
    Model vae_encoder(nullptr, vidu_video_vae_close);
    Model lightvae_decoder(nullptr, vidu_video_vae_close);
    Model refiner_model(nullptr, vidu_refiner_close);
    std::unique_ptr<vidu::NanoVsr> upscaler;

    double load_bb_s = 0, load_vae_s = 0, load_lvae_s = 0, load_ref_s = 0, load_sr_s = 0;
    std::exception_ptr load_err;
    std::mutex err_mu;
    auto capture_err = [&](std::exception_ptr ep) {
        std::lock_guard<std::mutex> lock(err_mu);
        if (!load_err) load_err = ep;
    };

    const auto load_start = Clock::now();
    std::thread load_bb_thread([&] {
        try {
            c10::InferenceMode inf;
            cuda_check(cudaSetDevice(0));
            const auto t0 = Clock::now();
            backbone_model = handle(vidu_backbone_open_with_attention(args.root.string().c_str(), args.backbone_math),
                                    vidu_backbone_close, true);
            cuda_check(cudaSetDevice(0));
            cuda_check(cudaStreamSynchronize(nullptr));
            load_bb_s = seconds(t0);
        } catch (...) { capture_err(std::current_exception()); }
    });
    std::thread load_ref_thread([&] {
        try {
            c10::InferenceMode inf;
            cuda_check(cudaSetDevice(ref_home));
            c10::cuda::CUDAGuard g_ref(ref_home);
            auto t0 = Clock::now();
            vae_encoder = handle(vidu_video_vae_open(bundle.component("video_vae").string().c_str(), false), vidu_video_vae_close);
            cuda_check(cudaStreamSynchronize(nullptr));
            load_vae_s = seconds(t0);

            t0 = Clock::now();
            lightvae_decoder = handle(vidu_video_vae_open(bundle.component("lightvae").string().c_str(), true), vidu_video_vae_close);
            cuda_check(cudaStreamSynchronize(nullptr));
            load_lvae_s = seconds(t0);

            t0 = Clock::now();
            refiner_model = handle(vidu_refiner_open_with_cache(args.root.string().c_str(), args.refiner_cache),
                                   vidu_refiner_close, true);
            cuda_check(cudaSetDevice(ref_home));
            cuda_check(cudaStreamSynchronize(nullptr));
            load_ref_s = seconds(t0);

            if (!args.nanovsr.empty()) {
                t0 = Clock::now();
                cuda_check(cudaSetDevice(sr_dev));
                c10::cuda::CUDAGuard g_sr(sr_dev);
                upscaler = std::make_unique<vidu::NanoVsr>(args.nanovsr);
                cuda_check(cudaStreamSynchronize(nullptr));
                load_sr_s = seconds(t0);
                cuda_check(cudaSetDevice(ref_home));
            }
        } catch (...) { capture_err(std::current_exception()); }
    });
    load_bb_thread.join();
    load_ref_thread.join();
    if (load_err) std::rethrow_exception(load_err);
    const double parallel_load_s = seconds(load_start);
    timing.cold["backbone"]["load"] = {{"seconds", load_bb_s}, {"calls", 1}};
    timing.cold["video_vae"]["load"] = {{"seconds", load_vae_s}, {"calls", 1}};
    timing.cold["lightvae"]["load"] = {{"seconds", load_lvae_s}, {"calls", 1}};
    timing.cold["refiner"]["load"] = {{"seconds", load_ref_s}, {"calls", 1}};
    if (!args.nanovsr.empty()) timing.cold["nanovsr"]["load"] = {{"seconds", load_sr_s}, {"calls", 1}};
    timing.cold["pipeline"]["parallel_load"] = {{"seconds", parallel_load_s}, {"calls", 1}};
    trace({{"model", "pipeline"}, {"operation", "parallel_load"}, {"pipeline_gpus", pipeline_gpus},
           {"seconds", parallel_load_s}, {"backbone_load", load_bb_s}, {"refiner_load", load_ref_s}});

    cuda_check(cudaSetDevice(0));
    const auto anchors_high_ref = anchors.high.to(at::Device(at::kCUDA, ref_home)).contiguous();
    const auto dac_ref = dac.to(at::Device(at::kCUDA, ref_home)).contiguous();
    const int total_chunks = int(args.duration * 2);
    const int64_t raw_count = std::llround(args.duration * fps) + 1;
    const int64_t final_count = args.exact ? std::llround(args.duration * fps) : raw_count;
    const int out_h = args.nanovsr.empty() ? args.height : args.height * args.sr_scale;
    const int out_w = args.nanovsr.empty() ? args.width : args.width * args.sr_scale;
    const int bb_height = args.height / 32, bb_width = args.width / 32;

    PipelineResult result;
    result.frames = timing.stage(two_gpu ? "pipeline_2gpu" : "pipeline_4gpu", [&] {
        struct LatentMsg { int index; Tensor cpu_bf16; };
        struct FrameMsg { int64_t offset; int64_t count; Tensor frames; };
        Channel<LatentMsg> q_bb_ref(4);
        Channel<FrameMsg> q_ref_sr(4);

        // Pinned so the NanoVSR thread can land upscaled frames straight in this buffer with an
        // asynchronous device-to-host copy instead of staging through a pageable CPU tensor.
        Tensor frames_cpu = at::empty({final_count, 3, out_h, out_w},
                                      at::TensorOptions().dtype(at::kFloat).device(at::kCPU).pinned_memory(true));
        json prompts_out = json::array(), refs_out = json::array();
        double bb_s = 0, ref_s = 0, lvae_s = 0, fb_s = 0, sr_s = 0;
        double bb_thread_s = 0, ref_thread_s = 0, sr_thread_s = 0;
        int bb_calls = 0, ref_calls = 0, lvae_calls = 0, fb_calls = 0, sr_calls = 0;

        std::exception_ptr pipe_err;
        std::mutex pipe_err_mu;
        auto fail = [&](std::exception_ptr ep) {
            {
                std::lock_guard<std::mutex> lock(pipe_err_mu);
                if (!pipe_err) pipe_err = ep;
            }
            q_bb_ref.abort();
            q_ref_sr.abort();
        };

        std::thread t_backbone([&] {
            try {
                c10::InferenceMode inf;
                cuda_check(cudaSetDevice(0));
                c10::cuda::CUDAGuard g0(0);
                const auto th0 = Clock::now();
                vidu_backbone_reset(backbone_model.get());
                auto noise = handle(vidu_noise_open(args.seed), vidu_noise_close);
                size_t previous = sequence.size(), reference_index = 0;
                std::vector<const void*> pointers;
                std::vector<int> grids;
                for (int index = 0; index <= total_chunks; ++index) {
                    const bool prefill = index == 0;
                    const auto timestamp = std::max(0, index - 1) / 2.0;
                    const auto segment = active_caption(sequence, timestamp);
                    Tensor caption;
                    if (segment != previous) {
                        const auto& selected = sequence[segment];
                        caption = captions[segment];
                        prompts_out.push_back({{"chunk", index}, {"body_seconds", timestamp}, {"segment", segment},
                                               {"start", selected.begin}, {"end", selected.end}, {"sha256", digest(selected.text)}});
                        previous = segment;
                    }
                    auto next_reference = reference_index;
                    while (next_reference < images.size() && images[next_reference].start <= timestamp) ++next_reference;
                    if (next_reference != reference_index) {
                        reference_index = next_reference;
                        const auto& change = images[reference_index - 1];
                        json paths = json::array();
                        pointers.clear();
                        grids.clear();
                        for (const auto& path : change.paths) {
                            const auto& ref = anchors.references.at(path);
                            paths.push_back(path.string());
                            pointers.push_back(ref.const_data_ptr());
                            grids.push_back(ref.size(3));
                            grids.push_back(ref.size(4));
                        }
                        refs_out.push_back({{"chunk", index}, {"body_seconds", timestamp}, {"start", change.start}, {"images", paths}});
                    }
                    const auto t0 = Clock::now();
                    const int frames = prefill ? 1 : 3;
                    auto input = prefill ? anchors.low.select(0, 0).select(1, 0).flatten(1).transpose(0, 1).contiguous()
                                         : at::empty({frames * bb_height * bb_width, 48}, gpu(at::kFloat, 0));
                    if (!prefill) checked(vidu_noise_fill(noise.get(), input.data_ptr(), input.size(0)));
                    auto state = at::empty({1, 48, frames, bb_height, bb_width}, gpu(at::kFloat, 0));
                    auto sound = audio.narrow(0, prefill ? 0 : head_tokens + (index - 1) * chunk_tokens,
                                              prefill ? head_tokens : chunk_tokens);
                    checked(vidu_backbone_infer(backbone_model.get(), input.data_ptr(),
                                                caption.defined() ? caption.const_data_ptr() : nullptr,
                                                sound.const_data_ptr(), state.data_ptr(), bb_height, bb_width,
                                                caption.defined() ? caption.size(0) : 0, prefill,
                                                pointers.data(), grids.data(), pointers.size()), true);
                    auto state_cpu = state.to(at::kBFloat16).cpu();
                    cuda_check(cudaStreamSynchronize(nullptr));
                    bb_s += seconds(t0);
                    ++bb_calls;
                    if (!q_bb_ref.push({index, std::move(state_cpu)})) break;
                }
                bb_thread_s = seconds(th0);
                q_bb_ref.close();
            } catch (...) { fail(std::current_exception()); }
        });

        std::thread t_refiner([&] {
            try {
                c10::InferenceMode inf;
                cuda_check(cudaSetDevice(ref_home));
                c10::cuda::CUDAGuard g_ref(ref_home);
                const auto th0 = Clock::now();
                vidu_refiner_reset(refiner_model.get());
                vidu_video_vae_reset(lightvae_decoder.get());
                auto anchor = anchors_high_ref;
                int64_t start = 0, decoded = 0;

                LatentMsg msg0;
                if (!q_bb_ref.pop(msg0)) { q_ref_sr.close(); return; }
                auto low0 = msg0.cpu_bf16.to(at::Device(at::kCUDA, ref_home));

                struct PrefetchState {
                    Channel<LatentMsg>* queue;
                    int ref_home;
                    std::optional<std::pair<int, Tensor>> next_chunk;
                } pf{&q_bb_ref, ref_home, std::nullopt};

                auto prefetch_cb = [](void* ctx, vidu_refiner_busy_fn is_busy, void* busy_ctx,
                                      int next_frames, int h, int w, void* dst_fp32_device) -> int {
                    auto* state = static_cast<PrefetchState*>(ctx);
                    c10::cuda::CUDAGuard guard(state->ref_home);
                    while (is_busy(busy_ctx)) {
                        if (state->queue->empty_and_done()) return 0;
                        LatentMsg next_msg;
                        if (state->queue->try_pop_for(next_msg, std::chrono::microseconds(500))) {
                            auto next_fp32 = next_msg.cpu_bf16.to(at::Device(at::kCUDA, state->ref_home)).to(at::kFloat).contiguous();
                            const bool match = next_fp32.dim() == 5 && next_fp32.size(0) == 1 &&
                                               next_fp32.size(1) == 48 && next_fp32.size(2) == next_frames &&
                                               next_fp32.size(3) == h && next_fp32.size(4) == w;
                            if (match) {
                                cuda_check(cudaMemcpyAsync(dst_fp32_device, next_fp32.const_data_ptr(),
                                                           next_fp32.nbytes(), cudaMemcpyDeviceToDevice, nullptr));
                            }
                            state->next_chunk.emplace(next_msg.index, std::move(next_fp32));
                            return match ? 1 : 0;
                        }
                    }
                    return 0;
                };

                while (true) {
                    int index = 0;
                    Tensor input;
                    if (pf.next_chunk.has_value()) {
                        index = pf.next_chunk->first;
                        input = std::move(pf.next_chunk->second);
                        pf.next_chunk.reset();
                    } else {
                        LatentMsg msg;
                        if (!q_bb_ref.pop(msg)) break;
                        index = msg.index;
                        auto low_i = msg.cpu_bf16.to(at::Device(at::kCUDA, ref_home));
                        input = (index == 1 ? at::cat({low0, low_i}, 2) : low_i).to(at::kFloat).contiguous();
                    }
                    auto sound = dac_ref.narrow(2, head_tokens + (index - 1) * chunk_tokens, chunk_tokens)
                                        .squeeze(0).transpose(0, 1).contiguous();
                    const int frames = input.size(2);

                    auto t0 = Clock::now();
                    auto state = at::empty({1, 48, frames, 2 * bb_height, 2 * bb_width}, gpu(at::kFloat, ref_home));
                    checked(vidu_refiner_infer_with_prefetch(
                                refiner_model.get(), input.const_data_ptr(), sound.const_data_ptr(),
                                anchor.const_data_ptr(), state.data_ptr(), frames, bb_height, bb_width,
                                chunk_tokens, start, args.seed,
                                (!two_gpu && index < total_chunks) ? +prefetch_cb : nullptr,
                                (!two_gpu && index < total_chunks) ? &pf : nullptr),
                            true);
                    auto latent = state.to(at::kBFloat16);
                    cuda_check(cudaSetDevice(ref_home));
                    cuda_check(cudaStreamSynchronize(nullptr));
                    ref_s += seconds(t0);
                    ++ref_calls;

                    const int pixels = frames * 4 - (index == 1 ? 3 : 0);
                    t0 = Clock::now();
                    auto decoded_chunk = at::empty({pixels, 3, args.height, args.width}, gpu(at::kFloat, ref_home));
                    checked(vidu_video_vae_decode(lightvae_decoder.get(), latent.data_ptr(), decoded_chunk.data_ptr(),
                                                  frames, 2 * bb_height, 2 * bb_width, true));
                    cuda_check(cudaStreamSynchronize(nullptr));
                    lvae_s += seconds(t0);
                    ++lvae_calls;

                    if (index < total_chunks) {
                        t0 = Clock::now();
                        anchor = encode_image(vae_encoder.get(), decoded_chunk.narrow(0, pixels - 1, 1).unsqueeze(2), ref_home);
                        cuda_check(cudaStreamSynchronize(nullptr));
                        fb_s += seconds(t0);
                        ++fb_calls;
                    }

                    const int64_t emit_count = std::min<int64_t>(pixels, final_count - decoded);
                    if (emit_count > 0) {
                        if (!args.nanovsr.empty()) {
                            // Hand the decoded chunk over while it is still on the GPU; the
                            // NanoVSR thread copies device-to-device (or reuses the tensor on the
                            // same device in 2-GPU mode) instead of bouncing through host RAM.
                            if (!q_ref_sr.push({decoded, emit_count, decoded_chunk.narrow(0, 0, emit_count)})) break;
                        } else {
                            frames_cpu.narrow(0, decoded, emit_count).copy_(decoded_chunk.narrow(0, 0, emit_count));
                        }
                    }
                    start += frames;
                    decoded += pixels;
                }
                vidu_video_vae_reset(lightvae_decoder.get());
                ref_thread_s = seconds(th0);
                q_ref_sr.close();
            } catch (...) { fail(std::current_exception()); }
        });

        std::thread t_nanovsr;
        if (!args.nanovsr.empty()) {
            t_nanovsr = std::thread([&] {
                try {
                    c10::InferenceMode inf;
                    cuda_check(cudaSetDevice(sr_dev));
                    c10::cuda::CUDAGuard g_sr(sr_dev);
                    auto sr_stream = c10::cuda::getStreamFromPool(false, sr_dev);
                    c10::cuda::CUDAStreamGuard sguard(sr_stream);
                    const auto th0 = Clock::now();
                    FrameMsg fmsg;
                    while (q_ref_sr.pop(fmsg)) {
                        const auto t0 = Clock::now();
                        auto chunk_sr = (fmsg.frames.device().index() == sr_dev)
                            ? fmsg.frames
                            : fmsg.frames.to(at::Device(at::kCUDA, sr_dev), true);
                        auto up = upscaler->upscale(chunk_sr, args.sr_scale);
                        frames_cpu.narrow(0, fmsg.offset, fmsg.count).copy_(up, true);
                        sr_s += seconds(t0);
                        ++sr_calls;
                    }
                    // One barrier for the whole thread: each chunk writes a disjoint slice of
                    // the pinned destination, so the copies can stay in flight until now.
                    sr_stream.synchronize();
                    sr_thread_s = seconds(th0);
                } catch (...) { fail(std::current_exception()); }
            });
        }

        t_backbone.join();
        t_refiner.join();
        if (t_nanovsr.joinable()) t_nanovsr.join();
        cuda_check(cudaSetDevice(0));
        if (pipe_err) std::rethrow_exception(pipe_err);

        auto& bucket = timing.second ? timing.warm : timing.cold;
        bucket["backbone"]["infer"] = {{"seconds", bb_s}, {"calls", bb_calls}};
        bucket["refiner"]["infer"] = {{"seconds", ref_s}, {"calls", ref_calls}};
        bucket["lightvae"]["decode"] = {{"seconds", lvae_s}, {"calls", lvae_calls}};
        bucket["video_vae"]["encode_feedback"] = {{"seconds", fb_s}, {"calls", fb_calls}};
        if (!args.nanovsr.empty()) bucket["nanovsr"]["infer"] = {{"seconds", sr_s}, {"calls", sr_calls}};
        bucket["pipeline"]["threads"] = {{"backbone_thread_seconds", bb_thread_s},
                                         {"refiner_thread_seconds", ref_thread_s},
                                         {"nanovsr_thread_seconds", sr_thread_s}};
        result.prompts = std::move(prompts_out);
        result.references = std::move(refs_out);
        return frames_cpu;
    });
    return result;
}

void live_message(const json& message) {
    std::cout << message.dump() << '\n' << std::flush;
    if (!std::cout) throw std::runtime_error("Live output pipe closed");
}

#ifdef _WIN32
// Avatar Mini INT4 + INT8 reduces the modulation matrices at load time.
// Measured on a 4090: ~16.5 GiB retained after conditioning, plus transient
// activations. Limit the automatic fast path to the tested small profile.
constexpr bool fits_resident_profile(size_t available, int width, int height) {
    return available >= (size_t{21} << 30) &&
           std::min(width, height) <= 288 && std::max(width, height) <= 512;
}
static_assert(fits_resident_profile(size_t{21} << 30, 288, 512));
static_assert(!fits_resident_profile((size_t{21} << 30) - 1, 288, 480));
static_assert(!fits_resident_profile(size_t{24} << 30, 384, 672));

bool can_keep_device_weights(const Options& args) {
    if (args.backbone_math != 2 || args.refiner_cache != 0 ||
        !args.nanovsr.empty() || std::getenv("LOCAVATAR_WDDM_SEQUENTIAL")) return false;
    size_t available = 0, total = 0;
    cuda_check(cudaMemGetInfo(&available, &total));
    return fits_resident_profile(available, args.width, args.height);
}
#endif

double vram_used_mib() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0.0;
    return double(total_b - free_b) / (1024.0 * 1024.0);
}

int batch_daemon(Options args) {
    live_trace = true;
    fs::create_directories(args.output);
    media::Scratch tmp(args.output);
    const vidu::AvatarMiniBundle bundle(args.root);
    int device = 0;
    cuda_check(cudaGetDevice(&device));

    struct CachedPrompt {
        std::vector<Caption> segments;
        std::vector<Tensor> cpu_embeds;
        double text_encode_s = 0.0;
        double vram_mib = 0.0;
    };
    std::map<std::string, CachedPrompt> prompt_cache;

    struct PendingRefine {
        Options run_opt;
        std::string prompt_key;
        fs::path out_1x, out_2x;
        Tensor waveform, codes_cpu, anchor_high_cpu;
        std::vector<Tensor> low_cpu;
        double audio_s = 0.0, encode_pixels_s = 0.0, backbone_s = 0.0;
        double vram_audio_mib = 0.0, vram_pixels_mib = 0.0, vram_backbone_mib = 0.0;
    };
    std::map<std::string, PendingRefine> pending_jobs;

    Model dac(nullptr, vidu_dac_close);
    Model speech(nullptr, vidu_wav2vec_close);
    Model anchor_encoder(nullptr, vidu_video_vae_close);
    Model denoiser(nullptr, vidu_backbone_close);
    std::optional<Refinement> refinement;
    std::optional<vidu::NanoVsr> upscaler;
    std::set<std::pair<int, int>> warmed_sr_shapes;
    double text_load_s = 0.0;
    double vram_text_mib = 0.0;

    auto unload_all_cuda = [&]() {
        denoiser.reset();
        dac.reset();
        speech.reset();
        anchor_encoder.reset();
        refinement.reset();
        upscaler.reset();
        h3::release_cuda_tensor_cache();
        c10::cuda::CUDACachingAllocator::emptyCache();
    };

    auto ensure_backbone_stage = [&]() {
        if (denoiser) return;
        refinement.reset();
        upscaler.reset();
        h3::release_cuda_tensor_cache();
        c10::cuda::CUDACachingAllocator::emptyCache();
        dac = handle(vidu_dac_open_with_math(bundle.component("audio_vae").string().c_str(), 1), vidu_dac_close, true);
        speech = handle(vidu_wav2vec_open(bundle.component("wav2vec").string().c_str()), vidu_wav2vec_close);
        anchor_encoder = handle(vidu_video_vae_open(bundle.component("video_vae").string().c_str(), false), vidu_video_vae_close);
        denoiser = handle(vidu_backbone_open_with_attention(args.root.string().c_str(), args.backbone_math), vidu_backbone_close, true);
        h3::release_cuda_tensor_cache();
        c10::cuda::CUDACachingAllocator::emptyCache();
    };

    auto ensure_refiner_stage = [&]() {
        if (refinement) return;
        denoiser.reset();
        dac.reset();
        speech.reset();
        anchor_encoder.reset();
        h3::release_cuda_tensor_cache();
        c10::cuda::CUDACachingAllocator::emptyCache();
        Timing setup{.benchmark = false};
        refinement.emplace(open_refinement(args, bundle, setup));
        if (!args.nanovsr.empty()) upscaler.emplace(args.nanovsr);
        h3::release_cuda_tensor_cache();
        c10::cuda::CUDACachingAllocator::emptyCache();
    };

    live_message({{"event", "batch_daemon_started"}});

    for (std::string line; std::getline(std::cin, line);) {
        if (line.empty()) continue;
        const auto msg = json::parse(line);
        const std::string cmd = msg.value("cmd", std::string(""));
        if (cmd == "quit") {
            live_message({{"event", "bye"}});
            break;
        }
        if (cmd == "preencode_prompts") {
            const auto t0 = Clock::now();
            std::vector<Caption> all_segs;
            struct Span { std::string key; size_t offset; size_t count; std::vector<Caption> segs; };
            std::vector<Span> spans;
            for (const auto& item : msg.at("items")) {
                const std::string key = item.at("key").get<std::string>();
                Options opt = args;
                opt.prompt = item.value("prompt", std::string(""));
                if (item.contains("prompt_file") && !item.at("prompt_file").is_null() &&
                    !item.at("prompt_file").get<std::string>().empty()) {
                    opt.prompt_file = item.at("prompt_file").get<std::string>();
                    opt.prompt.clear();
                }
                opt.duration = item.value("duration", 5.0);
                auto segs = captions(opt);
                spans.push_back({key, all_segs.size(), segs.size(), segs});
                for (const auto& s : segs) all_segs.push_back(s);
            }
            Timing t_txt{.benchmark = false};
            auto encoded = encode_text(bundle.component("text_encoder"), all_segs, t_txt, tmp, args.cache_text_bf16);
            sync();
            vram_text_mib = vram_used_mib();
            text_load_s = t_txt.cold.contains("text_encoder") && t_txt.cold["text_encoder"].contains("load")
                ? t_txt.cold["text_encoder"]["load"]["seconds"].get<double>() : 0.0;
            const double enc_total_s = t_txt.cold.contains("text_encoder") && t_txt.cold["text_encoder"].contains("encode")
                ? t_txt.cold["text_encoder"]["encode"]["seconds"].get<double>() : 0.0;
            const double per_seg_s = all_segs.empty() ? 0.0 : (enc_total_s / double(all_segs.size()));
            for (const auto& sp : spans) {
                CachedPrompt cp;
                cp.segments = sp.segs;
                cp.text_encode_s = per_seg_s * double(sp.count);
                cp.vram_mib = vram_text_mib;
                for (size_t i = 0; i < sp.count; ++i) cp.cpu_embeds.push_back(encoded[sp.offset + i].cpu());
                prompt_cache[sp.key] = std::move(cp);
            }
            encoded.clear();
            c10::cuda::CUDACachingAllocator::emptyCache();
            live_message({{"event", "prompts_ready"}, {"count", spans.size()}, {"segments", all_segs.size()},
                          {"total_s", seconds(t0)}, {"text_load_s", text_load_s},
                          {"text_encode_total_s", enc_total_s}, {"vram_text_mib", vram_text_mib}});
            continue;
        }
        if (cmd == "load_models") {
            const auto t0 = Clock::now();
            ensure_backbone_stage();
            live_message({{"event", "ready"}, {"model_load_s", seconds(t0)}, {"vram_idle_mib", vram_used_mib()}});
            continue;
        }
        if (cmd == "unload_models") {
            unload_all_cuda();
            live_message({{"event", "unloaded"}, {"vram_idle_mib", vram_used_mib()}});
            continue;
        }
        auto run_backbone_impl = [&](const json& m) -> PendingRefine {
            ensure_backbone_stage();
            PendingRefine p;
            p.run_opt = args;
            p.run_opt.image = m.at("image").get<std::string>();
            p.run_opt.audio = m.at("audio").get<std::string>();
            p.run_opt.width = m.at("width").get<int>();
            p.run_opt.height = m.at("height").get<int>();
            p.run_opt.duration = m.value("duration", 5.0);
            p.run_opt.seed = m.value("seed", int64_t(42));
            p.run_opt.exact = true;
            p.prompt_key = m.at("prompt_key").get<std::string>();
            p.out_1x = m.at("output_1x").get<std::string>();
            p.out_2x = (m.contains("output_2x") && !m.at("output_2x").is_null())
                ? fs::path(m.at("output_2x").get<std::string>()) : fs::path();
            if (!p.out_1x.parent_path().empty()) fs::create_directories(p.out_1x.parent_path());
            if (!p.out_2x.empty() && !p.out_2x.parent_path().empty()) fs::create_directories(p.out_2x.parent_path());

            const auto& cp = prompt_cache.at(p.prompt_key);
            const auto samples = std::llround(p.run_opt.duration * sample_rate);
            p.waveform = media::audio(p.run_opt.audio, samples, tmp);
            Timing timing{.benchmark = false};

            auto [codes, audio] = encode_audio(bundle, p.waveform, timing, &dac, &speech);
            sync();
            p.vram_audio_mib = vram_used_mib();

            auto low_img = media::image(p.run_opt.image, p.run_opt.width / 2, p.run_opt.height / 2, tmp);
            auto high_img = media::image(p.run_opt.image, p.run_opt.width, p.run_opt.height, tmp);
            const auto px_t0 = Clock::now();
            Anchors anchors{encode_image(anchor_encoder.get(), low_img), encode_image(anchor_encoder.get(), high_img), {}};
            sync();
            p.encode_pixels_s = seconds(px_t0);
            p.vram_pixels_mib = vram_used_mib();

            std::vector<Tensor> gpu_embeds;
            gpu_embeds.reserve(cp.cpu_embeds.size());
            for (const auto& t : cp.cpu_embeds) gpu_embeds.push_back(t.to(gpu(at::kBFloat16)));
            auto generated = backbone(p.run_opt, anchors, audio, cp.segments, gpu_embeds, {}, timing, &denoiser);
            sync();
            p.vram_backbone_mib = vram_used_mib();
            vidu_backbone_reset(denoiser.get());

            p.low_cpu.reserve(generated.latents.size());
            for (auto& l : generated.latents) p.low_cpu.push_back(l.cpu());
            p.codes_cpu = codes.cpu();
            p.anchor_high_cpu = anchors.high.cpu();
            p.audio_s = timing.stages.contains("audio_conditioning")
                ? timing.stages["audio_conditioning"]["first_pass_seconds"].get<double>() : 0.0;
            p.backbone_s = timing.stages.contains("backbone")
                ? timing.stages["backbone"]["first_pass_seconds"].get<double>() : 0.0;

            generated.latents.clear();
            gpu_embeds.clear();
            audio = Tensor();
            codes = Tensor();
            anchors.low = Tensor();
            anchors.high = Tensor();
            h3::release_cuda_tensor_cache();
            c10::cuda::CUDACachingAllocator::emptyCache();
            return p;
        };

        auto run_refiner_impl = [&](PendingRefine p) -> json {
            ensure_refiner_stage();
            const auto wall_t0 = Clock::now();
            const auto& cp = prompt_cache.at(p.prompt_key);
            const auto& run_opt = p.run_opt;
            const int64_t final_frames = std::llround(run_opt.duration * fps);
            const bool keep_gpu = !p.out_2x.empty();
            Tensor frames = at::empty({final_frames, 3, run_opt.height, run_opt.width},
                                      keep_gpu ? gpu() : at::TensorOptions().dtype(at::kFloat));
            Tensor codes = p.codes_cpu.to(gpu());
            const auto ref_stage_t0 = Clock::now();
            double ref_infer_s = 0.0, lvae_dec_s = 0.0, fb_enc_s = 0.0;
            double vram_refiner_mib = 0.0;
            {
                vidu_refiner_reset(refinement->model.get());
                vidu_video_vae_reset(refinement->decoder.get());
                const int bb_h = run_opt.height / 32, bb_w = run_opt.width / 32;
                auto first = at::cat({p.low_cpu[0], p.low_cpu[1]}, 2);
                auto anchor = p.anchor_high_cpu.to(gpu());
                int64_t start = 0, decoded = 0;
                for (size_t idx = 1; idx < p.low_cpu.size(); ++idx) {
                    const auto input = (idx == 1 ? first : p.low_cpu[idx]).to(gpu());
                    auto sound = codes.narrow(2, head_tokens + (idx - 1) * chunk_tokens, chunk_tokens)
                                      .squeeze(0).transpose(0, 1).contiguous();
                    const int fcnt = input.size(2);
                    const auto rt0 = Clock::now();
                    auto state = at::empty({1, 48, fcnt, 2 * bb_h, 2 * bb_w}, gpu());
                    checked(vidu_refiner_infer(refinement->model.get(), input.const_data_ptr(), sound.const_data_ptr(),
                                               anchor.const_data_ptr(), state.data_ptr(), fcnt, bb_h, bb_w,
                                               chunk_tokens, start, run_opt.seed), true);
                    auto latent = state.to(at::kBFloat16);
                    sync();
                    ref_infer_s += seconds(rt0);
                    vram_refiner_mib = std::max(vram_refiner_mib, vram_used_mib());

                    const int pixels = fcnt * 4 - (idx == 1 ? 3 : 0);
                    const auto lt0 = Clock::now();
                    auto dec_gpu = at::empty({pixels, 3, run_opt.height, run_opt.width}, gpu());
                    checked(vidu_video_vae_decode(refinement->decoder.get(), latent.data_ptr(), dec_gpu.data_ptr(),
                                                  fcnt, 2 * bb_h, 2 * bb_w, true));
                    sync();
                    lvae_dec_s += seconds(lt0);
                    vram_refiner_mib = std::max(vram_refiner_mib, vram_used_mib());

                    if (idx + 1 < p.low_cpu.size()) {
                        const auto ft0 = Clock::now();
                        anchor = encode_image(refinement->encoder.get(), dec_gpu.narrow(0, pixels - 1, 1).unsqueeze(2));
                        sync();
                        fb_enc_s += seconds(ft0);
                    }
                    const int64_t emit_cnt = std::min<int64_t>(pixels, final_frames - decoded);
                    if (emit_cnt > 0) {
                        frames.narrow(0, decoded, emit_cnt).copy_(
                            keep_gpu ? dec_gpu.narrow(0, 0, emit_cnt) : dec_gpu.narrow(0, 0, emit_cnt).cpu());
                    }
                    start += fcnt;
                    decoded += pixels;
                }
                vidu_video_vae_reset(refinement->decoder.get());
            }
            const double refiner_stage_s = seconds(ref_stage_t0);
            codes = Tensor();
            h3::release_cuda_tensor_cache();
            c10::cuda::CUDACachingAllocator::emptyCache();

            const auto mux1_t0 = Clock::now();
            media::mux(p.out_1x, frames, p.waveform, tmp);
            const double mux_1x_s = seconds(mux1_t0);

            double nanovsr_2x_s = 0.0, mux_2x_s = 0.0, vram_nanovsr_mib = 0.0;
            if (!p.out_2x.empty() && upscaler) {
                const std::pair<int, int> sr_shape{run_opt.height, run_opt.width};
                if (!warmed_sr_shapes.contains(sr_shape)) {
                    (void)upscaler->upscale(frames.narrow(0, 0, std::min<int64_t>(15, final_frames)), 2);
                    sync();
                    warmed_sr_shapes.insert(sr_shape);
                }
                const auto sr_t0 = Clock::now();
                auto frames_2x = upscaler->upscale_windows(frames, 2, 15);
                sync();
                nanovsr_2x_s = seconds(sr_t0);
                vram_nanovsr_mib = vram_used_mib();
                frames = Tensor();
                c10::cuda::CUDACachingAllocator::emptyCache();
                const auto mux2_t0 = Clock::now();
                media::mux(p.out_2x, frames_2x, p.waveform, tmp);
                mux_2x_s = seconds(mux2_t0);
                frames_2x = Tensor();
                h3::release_cuda_tensor_cache();
                c10::cuda::CUDACachingAllocator::emptyCache();
            } else {
                frames = Tensor();
                h3::release_cuda_tensor_cache();
                c10::cuda::CUDACachingAllocator::emptyCache();
            }

            const double gen_1x_s = cp.text_encode_s + p.audio_s + p.encode_pixels_s + p.backbone_s + refiner_stage_s;
            const double gen_2x_s = gen_1x_s + nanovsr_2x_s;
            return {
                {"event", "done"},
                {"status", "passed"},
                {"width", run_opt.width},
                {"height", run_opt.height},
                {"frames", final_frames},
                {"fps", fps},
                {"stages", {
                    {"text_encode_s", cp.text_encode_s},
                    {"audio_encode_s", p.audio_s},
                    {"encode_pixels_s", p.encode_pixels_s},
                    {"backbone_prefetch_s", 0.0},
                    {"backbone_s", p.backbone_s},
                    {"refiner_prefetch_s", 0.0},
                    {"refiner_infer_s", ref_infer_s},
                    {"lightvae_decode_s", lvae_dec_s},
                    {"feedback_encode_s", fb_enc_s},
                    {"refiner_stage_s", refiner_stage_s},
                    {"mux_1x_s", mux_1x_s},
                    {"nanovsr_2x_s", nanovsr_2x_s},
                    {"mux_2x_s", mux_2x_s},
                    {"gen_1x_s", gen_1x_s},
                    {"gen_2x_s", gen_2x_s},
                    {"wall_s", seconds(wall_t0)}
                }},
                {"vram_mib", {
                    {"text_encoder", cp.vram_mib},
                    {"audio", p.vram_audio_mib},
                    {"encode_pixels", p.vram_pixels_mib},
                    {"backbone", p.vram_backbone_mib},
                    {"refiner_decode", vram_refiner_mib},
                    {"nanovsr_2x", vram_nanovsr_mib},
                    {"peak", std::max({cp.vram_mib, p.vram_audio_mib, p.vram_pixels_mib, p.vram_backbone_mib, vram_refiner_mib, vram_nanovsr_mib})}
                }},
                {"fps_1x", double(final_frames) / std::max(gen_1x_s, 1e-6)},
                {"fps_2x", nanovsr_2x_s > 0.0 ? (double(final_frames) / std::max(gen_2x_s, 1e-6)) : 0.0},
                {"output_1x", p.out_1x.string()},
                {"output_2x", p.out_2x.string()}
            };
        };

        if (cmd == "run_backbone") {
            try {
                const std::string job_id = msg.at("job_id").get<std::string>();
                auto p = run_backbone_impl(msg);
                const double bb_s = p.backbone_s;
                const double bb_vram = p.vram_backbone_mib;
                pending_jobs[job_id] = std::move(p);
                live_message({{"event", "backbone_done"}, {"status", "passed"}, {"job_id", job_id},
                              {"backbone_s", bb_s}, {"vram_backbone_mib", bb_vram}});
            } catch (const std::exception& err) {
                h3::release_cuda_tensor_cache();
                c10::cuda::CUDACachingAllocator::emptyCache();
                live_message({{"event", "error"}, {"status", "failed"}, {"error", err.what()}});
            }
            continue;
        }
        if (cmd == "run_refiner") {
            try {
                const std::string job_id = msg.at("job_id").get<std::string>();
                auto it = pending_jobs.find(job_id);
                if (it == pending_jobs.end()) throw std::runtime_error("Unknown pending job_id: " + job_id);
                auto p = std::move(it->second);
                pending_jobs.erase(it);
                auto res = run_refiner_impl(std::move(p));
                res["job_id"] = job_id;
                live_message(res);
            } catch (const std::exception& err) {
                h3::release_cuda_tensor_cache();
                c10::cuda::CUDACachingAllocator::emptyCache();
                live_message({{"event", "error"}, {"status", "failed"}, {"error", err.what()}});
            }
            continue;
        }
        if (cmd == "run") {
            try {
                auto p = run_backbone_impl(msg);
                live_message(run_refiner_impl(std::move(p)));
            } catch (const std::exception& err) {
                h3::release_cuda_tensor_cache();
                c10::cuda::CUDACachingAllocator::emptyCache();
                live_message({{"event", "error"}, {"status", "failed"}, {"error", err.what()}});
            }
            continue;
        }
    }
    return 0;
}

int live_worker(Options args) {
#ifdef _WIN32
    // One pipe contains JSON headers followed by raw RGB/PCM. Text mode
    // converts LF bytes to CRLF even inside the binary payload.
    if (_setmode(_fileno(stdout), _O_BINARY) == -1)
        throw std::runtime_error("Cannot enable binary mode for the media pipe");
#endif
    live_trace = true;
    fs::create_directories(args.output);
    media::Scratch tmp(args.output);
    const vidu::AvatarMiniBundle bundle(args.root);
    Timing setup{.benchmark = false};
    const std::string appearance = args.prompt.empty() ?
        "Photorealistic portrait livestream. Preserve the reference person's face, clothes and room. A fixed camera and steady framing. " : args.prompt + " ";
    const std::vector<Caption> styles{
        {0, 30, appearance + "She looks at the viewer, smiles subtly and speaks naturally, with small head and shoulder movements."},
        {0, 30, appearance + "She listens quietly with her mouth closed. Natural breathing, a brief blink and a gentle nod. No talking."}
    };
    auto text = encode_text(bundle.component("text_encoder"), styles, setup, tmp, args.cache_text_bf16);
    c10::cuda::CUDACachingAllocator::emptyCache();
    auto anchors = encode_anchors(args, bundle, {}, setup, tmp);
    auto dac = handle(vidu_dac_open_with_math(bundle.component("audio_vae").string().c_str(), 1), vidu_dac_close, true);
    auto speech = handle(vidu_wav2vec_open(bundle.component("wav2vec").string().c_str()), vidu_wav2vec_close);
    int device = 0;
    cuda_check(cudaGetDevice(&device));
    size_t free_vram = 0, total_vram = 0;
    cuda_check(cudaMemGetInfo(&free_vram, &total_vram));
    // On high-VRAM GPUs (>= 28 GiB, e.g. RTX 5090 32 GB) with compressed MXFP8/NVFP4 caches,
    // both Backbone (~11.7 GiB) and Refiner (~9.6 GiB) fit permanently in native device HBM
    // without Unified Memory page-table overhead or per-turn PCIe swapping.
    bool keep_both_resident = (total_vram >= (size_t(28) << 30)) &&
                              (args.backbone_math >= 4) &&
                              (args.refiner_cache >= 2);
    if (const char* env_keep = std::getenv("VIDU_LIVE_KEEP_RESIDENT")) {
        keep_both_resident = (std::strcmp(env_keep, "1") == 0);
    }
    int managed = 0;
    cuda_check(cudaDeviceGetAttribute(&managed, cudaDevAttrConcurrentManagedAccess, device));
    // WDDM cannot migrate managed pages concurrently. Use ordinary device
    // allocations for both models only when there is enough headroom. For
    // other profiles leave the handles null: the normal offline loader
    // constructs and releases each stage separately, even on cancellation.
    bool resident = keep_both_resident;
#ifdef _WIN32
    if (!resident && !managed) resident = can_keep_device_weights(args);
#endif
    const bool use_managed_swap = (managed != 0) && !resident;
    std::optional<h3::CudaWeightSet> backbone_weights, refiner_weights;
    Model denoiser(nullptr, vidu_backbone_close);
    std::optional<Refinement> refinement;
    if (use_managed_swap || resident) {
        if (use_managed_swap) backbone_weights.emplace();
        denoiser = handle(vidu_backbone_open_with_attention(args.root.string().c_str(), args.backbone_math), vidu_backbone_close, true);
        if (use_managed_swap) {
            backbone_weights->finish_allocation();
            backbone_weights->prefetch(cudaCpuDeviceId);
            refiner_weights.emplace();
        }
        refinement.emplace(open_refinement(args, bundle, setup));
        if (use_managed_swap) {
            refiner_weights->finish_allocation();
            refiner_weights->prefetch(cudaCpuDeviceId);
        }
    }
    const auto release_temporary = [&] {
        h3::release_cuda_tensor_cache();
        c10::cuda::CUDACachingAllocator::emptyCache();
        if (!managed) {
            // cudaFreeAsync returns blocks to the pool in stream order.
            // Return them to the driver before loading the next stage.
            sync();
            cudaMemPool_t pool{};
            cuda_check(cudaDeviceGetDefaultMemPool(&pool, device));
            cuda_check(cudaMemPoolTrimTo(pool, 0));
        }
    };
    const auto restore_backbone = [&] {
        if (use_managed_swap) refiner_weights->prefetch(cudaCpuDeviceId);
        if (keep_both_resident && !use_managed_swap) {
            c10::cuda::CUDACachingAllocator::emptyCache();
        } else {
            release_temporary();
        }
        if (use_managed_swap) backbone_weights->prefetch(device);
    };
    const int live_scale = args.nanovsr.empty() ? 1 : args.sr_scale;
    std::optional<vidu::NanoVsr> upscaler;
    if (!args.nanovsr.empty()) upscaler.emplace(args.nanovsr);
    if (use_managed_swap) backbone_weights->prefetch(device);
    else if (!keep_both_resident) release_temporary();
    if (resident && !keep_both_resident) {
        // Another process can allocate between the preflight and completion
        // of the cold load. Leave room for a full 12-second request.
        size_t available = 0, total = 0;
        cuda_check(cudaMemGetInfo(&available, &total));
        if (available < (size_t{4} << 30)) {
            refinement.reset();
            denoiser.reset();
            release_temporary();
            resident = false;
        }
    }
    size_t free_after = 0;
    (void)cudaMemGetInfo(&free_after, &total_vram);
    trace({{"stage_complete", "live_residency_setup"}, {"keep_both_resident", resident},
           {"weight_strategy", use_managed_swap ? "managed" : resident ? "resident" : "sequential"},
           {"total_vram_mib", double(total_vram) / (1024.0 * 1024.0)},
           {"free_after_mib", double(free_after) / (1024.0 * 1024.0)}});
    live_message({{"event", "ready"},
                  {"weight_strategy", use_managed_swap ? "managed" : resident ? "resident" : "sequential"},
                  {"keep_both_resident", resident},
                  {"width", args.width * live_scale},
                  {"height", args.height * live_scale}, {"fps", fps}});
    // Requests are read on a separate thread so that {"cancel": id} can stop the active request between 0.5 s chunks.
    struct Cancelled {};
    std::mutex input_mutex;
    std::condition_variable input_ready;
    std::deque<std::string> lines;
    bool input_closed = false;
    std::atomic<int64_t> cancelled_id{-1};
    std::thread([&] {
        for (std::string line; std::getline(std::cin, line);) {
            const auto message = json::parse(line, nullptr, false);
            if (message.is_object() && message.contains("cancel") && message["cancel"].is_number_integer()) {
                cancelled_id = message["cancel"].get<int64_t>();
                continue;
            }
            std::lock_guard lock(input_mutex);
            lines.push_back(std::move(line));
            input_ready.notify_one();
        }
        std::lock_guard lock(input_mutex);
        input_closed = true;
        input_ready.notify_one();
    }).detach();
    while (true) {
        std::string line;
        {
            std::unique_lock lock(input_mutex);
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
            if (!std::isfinite(args.duration) || args.duration < 1 || args.duration > 12 || args.duration * 2 != std::round(args.duration * 2))
                throw std::invalid_argument("Live duration must be 1–12 seconds in half-second steps");
            const auto start = Clock::now();
            const bool quiet = request.value("quiet", false);
            const auto samples = std::llround(args.duration * sample_rate);
            const auto waveform = quiet ? at::zeros({1, 2, samples}) : media::audio(request.at("audio").get<std::string>(), samples, tmp);
            Timing timing{.benchmark = false};
            auto [codes, audio] = encode_audio(bundle, waveform, timing, &dac, &speech);
            const int style = quiet ? 1 : 0;
            auto generated = backbone(args, anchors, audio, {styles[style]}, {text[style]}, {}, timing, denoiser ? &denoiser : nullptr, poll);
            if (denoiser) vidu_backbone_reset(denoiser.get());
            poll();
            const auto transfer_start = Clock::now();
            refining = true;
            if (use_managed_swap) {
                backbone_weights->prefetch(cudaCpuDeviceId);
                release_temporary();
                refiner_weights->prefetch(device);
            } else if (keep_both_resident) {
                c10::cuda::CUDACachingAllocator::emptyCache();
            } else {
                release_temporary();
            }
            const auto transfer_seconds = seconds(transfer_start);
            Tensor sync_audio = at::cat({at::zeros({1, 2, frame_samples}), waveform}, 2).transpose(1, 2).contiguous();
            double first_window_seconds = 0;
            // Overlap stdout pipe writes (~44 MB/window at 960x1280) with GPU refiner+NanoVSR compute.
            struct OutPacket { int64_t count; Tensor rgb; Tensor pcm; };
            std::mutex out_mu;
            std::condition_variable out_cv;
            std::deque<OutPacket> out_q;
            bool out_done = false;
            std::exception_ptr out_err;
            std::thread out_thread([&] {
                try {
                    while (true) {
                        OutPacket pkt;
                        {
                            std::unique_lock lk(out_mu);
                            out_cv.wait(lk, [&] { return out_done || !out_q.empty(); });
                            if (out_q.empty()) break;
                            pkt = std::move(out_q.front());
                            out_q.pop_front();
                        }
                        out_cv.notify_one();
                        live_message({{"event", "frames"}, {"count", pkt.count},
                                      {"rgb_bytes", pkt.rgb.nbytes()}, {"pcm_bytes", pkt.pcm.nbytes()}});
                        std::cout.write(static_cast<const char*>(pkt.rgb.const_data_ptr()), pkt.rgb.nbytes());
                        std::cout.write(static_cast<const char*>(pkt.pcm.const_data_ptr()), pkt.pcm.nbytes());
                        std::cout.flush();
                        if (!std::cout) throw std::runtime_error("Live media pipe closed");
                    }
                } catch (...) {
                    std::lock_guard lk(out_mu);
                    out_err = std::current_exception();
                    out_done = true;
                    out_cv.notify_all();
                }
            });
            auto join_out = [&] {
                {
                    std::lock_guard lk(out_mu);
                    out_done = true;
                }
                out_cv.notify_all();
                if (out_thread.joinable()) out_thread.join();
            };
            try {
                refine(args, bundle, anchors, generated.latents, codes, timing, refinement ? &*refinement : nullptr, [&](const Tensor& decoded) {
                    poll();
                    const auto count = std::min<int64_t>(decoded.size(0), samples / frame_samples - sent);
                    if (!count) return;
                    const auto window = decoded.narrow(0, 0, count);
                    const auto frames = upscaler ? upscaler->upscale(window, live_scale) : window;
                    const auto rgb_gpu = frames.clamp(-1, 1).add_(1).mul_(127.5).round_().to(at::kByte)
                        .permute({0, 2, 3, 1}).contiguous();
                    auto rgb = at::empty(rgb_gpu.sizes(), at::TensorOptions().dtype(at::kByte).device(at::kCPU).pinned_memory(true));
                    rgb.copy_(rgb_gpu, /*non_blocking=*/false);
                    const auto pcm = (sync_audio.narrow(1, sent * frame_samples, count * frame_samples) * 32768)
                        .floor().clamp(-32768, 32767).to(at::kShort).contiguous();
                    if (sent == 0) first_window_seconds = seconds(start);
                    {
                        std::unique_lock lk(out_mu);
                        out_cv.wait(lk, [&] { return out_q.size() < 3 || out_err != nullptr; });
                        if (out_err) std::rethrow_exception(out_err);
                        out_q.push_back({count, std::move(rgb), std::move(pcm)});
                    }
                    out_cv.notify_one();
                    sent += count;
                });
            } catch (...) {
                join_out();
                throw;
            }
            join_out();
            if (out_err) std::rethrow_exception(out_err);
            const auto result = json{{"event", "done"}, {"frames", sent}, {"seconds", seconds(start)},
                                     {"first_window_seconds", first_window_seconds}, {"refiner_transfer_seconds", transfer_seconds},
                                     {"stages", timing.stages}};
            trace(result);
            live_message(result);
            const auto preload_start = Clock::now();
            restore_backbone();
            if (use_managed_swap || !keep_both_resident) {
                trace({{"stage_complete", use_managed_swap ? "preload_next_backbone" : "release_temporary"}, {"seconds", seconds(preload_start)}});
            }
        } catch (const Cancelled&) {
            live_message({{"event", "cancelled"}, {"frames", sent}});
            const auto restore_start = Clock::now();
            if (refining) {
                if (refinement) {
                    vidu_refiner_reset(refinement->model.get());
                    vidu_video_vae_reset(refinement->decoder.get());
                }
                restore_backbone();
            } else {
                if (denoiser) vidu_backbone_reset(denoiser.get());
                if (keep_both_resident && !use_managed_swap) {
                    c10::cuda::CUDACachingAllocator::emptyCache();
                } else {
                    release_temporary();
                }
            }
            trace({{"stage_complete", "cancel_restore"}, {"seconds", seconds(restore_start)}, {"refining", refining}});
        } catch (const std::exception& error) {
            live_message({{"event", "error"}, {"message", error.what()}});
            // The detached reader thread borrows this frame, so leave without unwinding it.
            std::cout.flush();
            std::_Exit(1);
        }
    }
    return 0;
}
}

#ifdef _WIN32
extern "C" __declspec(dllexport) int vidu_worker_main(int argc, char** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "vidu_generate --model-root DIR --image IMAGE --audio AUDIO --prompt TEXT [--prompt-file FILE instead] "
                         "--avatar-size WIDTH HEIGHT --duration SECONDS --output FILE.mp4 "
                         "[--exact-duration] [--benchmark] [--inference-only] [--pipeline|--no-pipeline] [--weight-cache DIR|--no-weight-cache] "
                         "[--cache-backbone-bf16|--cache-backbone-mxfp8|--cache-backbone-nvfp4] [--cache-text-bf16] "
                         "[--cache-refiner-bf16|--cache-refiner-mxfp8|--cache-refiner-nvfp4] "
                         "[--nanovsr WEIGHTS.safetensors --upscale 2|4]\n"
                         "vidu_generate --live-worker --model-root DIR --image IMAGE --avatar-size WIDTH HEIGHT "
                         "[--nanovsr WEIGHTS.safetensors --upscale 2] --output SCRATCH_DIR\n";
            return 0;
        }
        auto args = options(argc, argv);
        if (args.sage_attention >= 0) {
            const std::string val = std::to_string(args.sage_attention);
            vidu::platform::set_env("VIDU_SAGE_ATTN", val);
        } else if (const char* env_sage = std::getenv("VIDU_SAGE_ATTN")) {
            args.sage_attention = std::atoi(env_sage);
        } else {
            args.sage_attention = 0;
        }
        c10::InferenceMode inference;
        const bool fast_cudnn = std::getenv("VIDU_FAST_CUDNN") != nullptr;
        at::globalContext().setBenchmarkCuDNN(fast_cudnn);
        at::globalContext().setAllowTF32CuDNN(fast_cudnn);
        at::globalContext().setAllowTF32CuBLAS(fast_cudnn);
        at::set_num_threads(args.threads);
        at::set_num_interop_threads(1);
        if (args.live_worker) return live_worker(std::move(args));
        if (args.batch_daemon) return batch_daemon(std::move(args));
        media::Scratch tmp(args.output.parent_path());
        const auto started = Clock::now();
        if (!args.width) {
            const auto [width, height] = scaled_size(args.image, args.preset, tmp);
            args.width = width * 2;
            args.height = height * 2;
        }
        const auto text = captions(args);
        const auto changes = references(args);
        for (int chunk = 0; chunk < args.duration * 2; ++chunk) active_caption(text, chunk / 2.0);
        vidu::AvatarMiniBundle bundle(args.root);
        const auto waveform = media::audio(args.audio, std::llround(args.duration * sample_rate), tmp);
        Timing timing{.benchmark = args.benchmark};
        auto encoded_text = encode_text(bundle.component("text_encoder"), text, timing, tmp, args.cache_text_bf16);
        c10::cuda::CUDACachingAllocator::emptyCache();
        auto [dac, audio] = encode_audio(bundle, waveform, timing);
        c10::cuda::CUDACachingAllocator::emptyCache();
        auto anchors = encode_anchors(args, bundle, changes, timing, tmp);
        Tensor frames;
        json prompt_changes, reference_changes;
        const int pipeline_gpus = select_pipeline_gpus(args);
        if (pipeline_gpus > 0) {
            auto pipelined = run_pipeline(pipeline_gpus, args, bundle, anchors, dac, audio, text, encoded_text, changes, timing);
            frames = std::move(pipelined.frames);
            prompt_changes = std::move(pipelined.prompts);
            reference_changes = std::move(pipelined.references);
        } else {
            auto generated = backbone(args, anchors, audio, text, encoded_text, changes, timing);
            prompt_changes = std::move(generated.prompts);
            reference_changes = std::move(generated.references);
            frames = refine(args, bundle, anchors, generated.latents, dac, timing);
            if (args.exact) frames = frames.narrow(0, 0, std::llround(args.duration * fps));
            if (!args.nanovsr.empty()) {
                c10::cuda::CUDACachingAllocator::emptyCache();
                auto model = timing.model("nanovsr", "load", [&] { return std::make_unique<vidu::NanoVsr>(args.nanovsr); });
                frames = timing.stage("nanovsr", [&] { return timing.model("nanovsr", "infer", [&] {
                    return model->upscale_windows(frames, args.sr_scale, 15);
                }); });
            }
        }
        json report{{"status", "passed"}, {"backend", "locavatar-vidu-native"}, {"seed", args.seed},
                    {"pipeline_gpus", pipeline_gpus}, {"pipeline_4gpu", pipeline_gpus == 4},
                    {"base_size", {args.width, args.height}}, {"backbone_size", {args.width / 2, args.height / 2}},
                    {"output_size", {frames.size(3), frames.size(2)}}, {"frames", frames.size(0)}, {"fps", fps},
                    {"backbone_math", args.backbone_math}, {"cache_text_bf16", args.cache_text_bf16},
                    {"refiner_cache", args.refiner_cache}, {"sage_attention", args.sage_attention},
                    {"model_timings", timing.cold}, {"stages", timing.stages},
                    {"prompt_changes", prompt_changes}, {"reference_changes", reference_changes}};
        if (args.benchmark) {
            report["warm_seconds"] = timing.total;
            report["warm_generation_fps"] = frames.size(0) / timing.total;
            report["warm_model_timings"] = timing.warm;
        }
        if (!args.inference_only) {
            const auto start = Clock::now();
            report["media"] = media::mux(args.output, frames, waveform, tmp);
            report["media"]["mux_probe_seconds"] = seconds(start);
        }
        report["seconds"] = seconds(started);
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
