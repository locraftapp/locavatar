#include "api/vidu_native_api.h"
#include "api/vidu_native_media.h"
#include "models/nanovsr.h"
#include "models/vidu_avatar.h"

#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <iostream>
#include <mutex>
#include <optional>
#include <openssl/sha.h>
#include <thread>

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
        else if (key == "--exact-duration") args.exact = true;
        else if (key == "--inference-only") args.inference_only = true;
        else if (key == "--fast-math") args.backbone_math = 0;
        else if (key == "--split-kv") args.backbone_math = 1;
        else if (key == "--cache-backbone-bf16") args.backbone_math = 3;
        else if (key == "--cache-backbone-mxfp8") args.backbone_math = 4;
        else if (key == "--cache-text-bf16") args.cache_text_bf16 = true;
        else if (key == "--cache-refiner-bf16") args.refiner_cache = 1;
        else if (key == "--cache-refiner-mxfp8") args.refiner_cache = 2;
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
    std::array<unsigned char, SHA256_DIGEST_LENGTH> value{};
    SHA256(reinterpret_cast<const unsigned char*>(text.data()), text.size(), value.data());
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    for (const auto byte : value) { result += hex[byte >> 4]; result += hex[byte & 15]; }
    return result;
}

std::pair<int, int> scaled_size(const fs::path& path, int preset, const media::Scratch& tmp) {
    const auto [width, height] = media::image_size(path, tmp);
    const auto ratio = preset / std::sqrt(double(width) * height);
    return {std::max(1, int(std::nearbyint(width * ratio / 16))) * 16,
            std::max(1, int(std::nearbyint(height * ratio / 16))) * 16};
}

at::TensorOptions gpu(at::ScalarType type = at::kFloat) { return at::TensorOptions().device(at::kCUDA).dtype(type); }

Tensor encode_image(void* handle, const Tensor& pixels) {
    const auto height = pixels.size(3), width = pixels.size(4);
    auto input = pixels.to(at::kCUDA).contiguous();
    auto latent = at::empty({1, 48, 1, height / vae_scale, width / vae_scale}, gpu());
    checked(vidu_video_vae_encode(handle, input.data_ptr(), latent.data_ptr(), height, width));
    return latent;
}

std::vector<Tensor> encode_text(const fs::path& path, const std::vector<Caption>& sequence, Timing& timing,
                                const media::Scratch& tmp, bool cache_bf16) {
    const auto tokenizer = fs::read_symlink("/proc/self/exe").parent_path() / "vidu-tokenizer";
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
        return handle(cache_bf16 ? vidu_t5_open_cached(path.c_str()) : vidu_t5_open(path.c_str()), vidu_t5_close);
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
        return handle(vidu_dac_open_with_math(bundle.component("audio_vae").c_str(), 1), vidu_dac_close, true);
    });
    auto speech = resident_speech ? Model(nullptr, vidu_wav2vec_close) : timing.model("wav2vec", "load", [&] {
        return handle(vidu_wav2vec_open(bundle.component("wav2vec").c_str()), vidu_wav2vec_close);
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
        return handle(vidu_video_vae_open(bundle.component("video_vae").c_str(), false), vidu_video_vae_close);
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
        return handle(vidu_backbone_open_with_attention(args.root.c_str(), args.backbone_math), vidu_backbone_close, true);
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
        timing.model("video_vae", "load", [&] { return handle(vidu_video_vae_open(bundle.component("video_vae").c_str(), false), vidu_video_vae_close); }),
        timing.model("lightvae", "load", [&] { return handle(vidu_video_vae_open(bundle.component("lightvae").c_str(), true), vidu_video_vae_close); }),
        timing.model("refiner", "load", [&] {
            return handle(vidu_refiner_open_with_cache(args.root.c_str(), args.refiner_cache), vidu_refiner_close, true);
        })
    };
}

Tensor refine(const Options& args, const vidu::AvatarMiniBundle& bundle, const Anchors& anchors,
              const std::vector<Tensor>& low, const Tensor& audio, Timing& timing,
              const Refinement* resident = nullptr, const std::function<void(const Tensor&)>& emit = {}) {
    auto loaded = resident ? std::optional<Refinement>{} : open_refinement(args, bundle, timing);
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

void live_message(const json& message) {
    std::cout << message.dump() << '\n' << std::flush;
    if (!std::cout) throw std::runtime_error("Live output pipe closed");
}

int live_worker(Options args) {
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
    auto dac = handle(vidu_dac_open_with_math(bundle.component("audio_vae").c_str(), 1), vidu_dac_close, true);
    auto speech = handle(vidu_wav2vec_open(bundle.component("wav2vec").c_str()), vidu_wav2vec_close);
    int device = 0;
    cuda_check(cudaGetDevice(&device));
    int managed = 0;
    cuda_check(cudaDeviceGetAttribute(&managed, cudaDevAttrConcurrentManagedAccess, device));
    if (!managed) throw std::runtime_error("Live worker needs CUDA concurrent managed memory");
    h3::CudaWeightSet backbone_weights;
    auto denoiser = handle(vidu_backbone_open_with_attention(args.root.c_str(), args.backbone_math), vidu_backbone_close, true);
    backbone_weights.finish_allocation();
    backbone_weights.prefetch(cudaCpuDeviceId);
    h3::CudaWeightSet refiner_weights;
    auto refinement = open_refinement(args, bundle, setup);
    refiner_weights.finish_allocation();
    refiner_weights.prefetch(cudaCpuDeviceId);
    const int live_scale = args.nanovsr.empty() ? 1 : args.sr_scale;
    std::optional<vidu::NanoVsr> upscaler;
    if (!args.nanovsr.empty()) upscaler.emplace(args.nanovsr);
    backbone_weights.prefetch(device);
    live_message({{"event", "ready"}, {"width", args.width * live_scale},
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
            auto generated = backbone(args, anchors, audio, {styles[style]}, {text[style]}, {}, timing, &denoiser, poll);
            vidu_backbone_reset(denoiser.get());
            poll();
            const auto transfer_start = Clock::now();
            refining = true;
            backbone_weights.prefetch(cudaCpuDeviceId);
            c10::cuda::CUDACachingAllocator::emptyCache();
            refiner_weights.prefetch(device);
            const auto transfer_seconds = seconds(transfer_start);
            Tensor sync_audio = at::cat({at::zeros({1, 2, frame_samples}), waveform}, 2).transpose(1, 2).contiguous();
            double first_window_seconds = 0;
            refine(args, bundle, anchors, generated.latents, codes, timing, &refinement, [&](const Tensor& decoded) {
                poll();
                const auto count = std::min<int64_t>(decoded.size(0), samples / frame_samples - sent);
                if (!count) return;
                const auto window = decoded.narrow(0, 0, count);
                const auto frames = upscaler ? upscaler->upscale(window, live_scale) : window;
                const auto rgb = ((frames.clamp(-1, 1) + 1) * 127.5).round().to(at::kByte)
                    .permute({0, 2, 3, 1}).contiguous().cpu();
                const auto pcm = (sync_audio.narrow(1, sent * frame_samples, count * frame_samples) * 32768)
                    .floor().clamp(-32768, 32767).to(at::kShort).contiguous();
                if (sent == 0) first_window_seconds = seconds(start);
                live_message({{"event", "frames"}, {"count", count}, {"rgb_bytes", rgb.nbytes()}, {"pcm_bytes", pcm.nbytes()}});
                std::cout.write(static_cast<const char*>(rgb.const_data_ptr()), rgb.nbytes());
                std::cout.write(static_cast<const char*>(pcm.const_data_ptr()), pcm.nbytes());
                std::cout.flush();
                if (!std::cout) throw std::runtime_error("Live media pipe closed");
                sent += count;
            });
            const auto result = json{{"event", "done"}, {"frames", sent}, {"seconds", seconds(start)},
                                     {"first_window_seconds", first_window_seconds}, {"refiner_transfer_seconds", transfer_seconds},
                                     {"stages", timing.stages}};
            trace(result);
            live_message(result);
            const auto preload_start = Clock::now();
            refiner_weights.prefetch(cudaCpuDeviceId);
            backbone_weights.prefetch(device);
            trace({{"stage_complete", "preload_next_backbone"}, {"seconds", seconds(preload_start)}});
        } catch (const Cancelled&) {
            live_message({{"event", "cancelled"}, {"frames", sent}});
            const auto restore_start = Clock::now();
            if (refining) {
                vidu_refiner_reset(refinement.model.get());
                vidu_video_vae_reset(refinement.decoder.get());
                refiner_weights.prefetch(cudaCpuDeviceId);
                c10::cuda::CUDACachingAllocator::emptyCache();
                backbone_weights.prefetch(device);
            } else {
                vidu_backbone_reset(denoiser.get());
                c10::cuda::CUDACachingAllocator::emptyCache();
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

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "vidu_generate --model-root DIR --image IMAGE --audio AUDIO --prompt TEXT [--prompt-file FILE instead] "
                         "--avatar-size WIDTH HEIGHT --duration SECONDS --output FILE.mp4 "
                         "[--exact-duration] [--benchmark] [--inference-only] [--cache-backbone-bf16|--cache-backbone-mxfp8] [--cache-text-bf16] [--cache-refiner-bf16|--cache-refiner-mxfp8] "
                         "[--nanovsr WEIGHTS.safetensors --upscale 2|4]\n"
                         "vidu_generate --live-worker --model-root DIR --image IMAGE --avatar-size WIDTH HEIGHT "
                         "--nanovsr WEIGHTS.safetensors --upscale 2 --output SCRATCH_DIR\n";
            return 0;
        }
        auto args = options(argc, argv);
        if (args.sage_attention >= 0) {
            const std::string val = std::to_string(args.sage_attention);
            setenv("VIDU_SAGE_ATTN", val.c_str(), 1);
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
        auto generated = backbone(args, anchors, audio, text, encoded_text, changes, timing);
        auto frames = refine(args, bundle, anchors, generated.latents, dac, timing);
        if (args.exact) frames = frames.narrow(0, 0, std::llround(args.duration * fps));
        if (!args.nanovsr.empty()) {
            c10::cuda::CUDACachingAllocator::emptyCache();
            auto model = timing.model("nanovsr", "load", [&] { return std::make_unique<vidu::NanoVsr>(args.nanovsr); });
            frames = timing.stage("nanovsr", [&] { return timing.model("nanovsr", "infer", [&] {
                return model->upscale_windows(frames, args.sr_scale, 15);
            }); });
        }
        json report{{"status", "passed"}, {"backend", "locavatar-vidu-native"}, {"seed", args.seed},
                    {"base_size", {args.width, args.height}}, {"backbone_size", {args.width / 2, args.height / 2}},
                    {"output_size", {frames.size(3), frames.size(2)}}, {"frames", frames.size(0)}, {"fps", fps},
                    {"backbone_math", args.backbone_math}, {"cache_text_bf16", args.cache_text_bf16},
                    {"refiner_cache", args.refiner_cache}, {"sage_attention", args.sage_attention},
                    {"model_timings", timing.cold}, {"stages", timing.stages},
                    {"prompt_changes", generated.prompts}, {"reference_changes", generated.references}};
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
