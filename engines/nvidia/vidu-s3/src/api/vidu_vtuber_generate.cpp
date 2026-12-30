#include "api/vidu_native_api.h"
#include "api/vidu_native_media.h"
#include "models/model_loader.h"
#include "models/nanovsr.h"
#include "models/vidu_avatar.h"
#include "platform/platform.h"

#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace media = vidu::media;
using at::Tensor;
using nlohmann::json;
using Clock = std::chrono::steady_clock;
using Model = std::unique_ptr<void, void (*)(void*)>;

constexpr int kFps = 24;
constexpr int kSampleRate = 48000;
constexpr int kDacStride = 960;
constexpr int kHeadSamples = 8000;
constexpr int kHeadTokens = 8;
constexpr int kChunkTokens = 25;
constexpr int kVaeScale = 16;
constexpr double kPi = 3.14159265358979323846;

struct Options {
    fs::path root;
    fs::path image;
    fs::path pose_video;
    fs::path audio;
    fs::path static_audio;
    fs::path prompt_file;
    fs::path nanovsr;
    fs::path output;
    std::string prompt;
    int width = 0;
    int height = 0;
    int max_pixels = 512 * 512;
    int64_t seed = 42;
    double duration = 0.0; // 0 = full pose video
    int max_chunks = 0;    // 0 = full pose video
    int threads = 12;
    int backbone_math = 0; // 0 = packed INT4 fast-math (best for 24GB 4090)
    int refiner_cache = 0;
    int sage_attention = 2; // default all
    bool use_refiner = false;
    bool use_pose_audio = false;
    bool cache_text_bf16 = false;
    bool overwrite = false;
};

struct Caption {
    double begin = 0.0;
    double end = 1e9;
    std::string text;
};

void cuda_check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
void sync() { cuda_check(cudaStreamSynchronize(nullptr)); }
void checked(int code, bool transformer = false) {
    if (code) throw std::runtime_error(transformer ? vidu_refiner_error() : vidu_conditioning_error());
}
Model handle(void* value, void (*close)(void*), bool transformer = false) {
    checked(!value, transformer);
    return Model(value, close);
}
double seconds(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
at::TensorOptions gpu(at::ScalarType t = at::kFloat) {
    return at::TensorOptions().device(at::kCUDA, 0).dtype(t);
}
double vram_used_gib() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0.0;
    return double(total_b - free_b) / double(1ULL << 30);
}

Options parse_args(int argc, char** argv) {
    Options a;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto eq = arg.find('=');
        auto next = [&]() -> std::string {
            if (eq != std::string::npos) return arg.substr(eq + 1);
            if (++i == argc) throw std::invalid_argument("Missing value for " + arg);
            return argv[i];
        };
        const auto key = arg.substr(0, eq);
        if (key == "--model-root") a.root = next();
        else if (key == "--image") a.image = next();
        else if (key == "--pose-video") a.pose_video = next();
        else if (key == "--audio") a.audio = next();
        else if (key == "--static-audio") a.static_audio = next();
        else if (key == "--prompt") a.prompt = next();
        else if (key == "--prompt-file") a.prompt_file = next();
        else if (key == "--nanovsr") a.nanovsr = next();
        else if (key == "--output") a.output = next();
        else if (key == "--width") a.width = std::stoi(next());
        else if (key == "--height") a.height = std::stoi(next());
        else if (key == "--max-pixels") a.max_pixels = std::stoi(next());
        else if (key == "--seed") a.seed = std::stoll(next());
        else if (key == "--duration") a.duration = std::stod(next());
        else if (key == "--max-chunks") a.max_chunks = std::stoi(next());
        else if (key == "--cpu-threads") a.threads = std::stoi(next());
        else if (key == "--use-refiner") a.use_refiner = true;
        else if (key == "--no-refiner") a.use_refiner = false;
        else if (key == "--use-pose-audio") a.use_pose_audio = true;
        else if (key == "--overwrite") a.overwrite = true;
        else if (key == "--fast-math") a.backbone_math = 0;
        else if (key == "--split-kv") a.backbone_math = 1;
        else if (key == "--cache-backbone-bf16") a.backbone_math = 3;
        else if (key == "--cache-backbone-mxfp8") a.backbone_math = 4;
        else if (key == "--cache-backbone-nvfp4") a.backbone_math = 5;
        else if (key == "--cache-refiner-bf16") a.refiner_cache = 1;
        else if (key == "--cache-text-bf16") a.cache_text_bf16 = true;
        else if (key == "--sage-attention") {
            const auto v = next();
            if (v == "none" || v == "0") a.sage_attention = 0;
            else if (v == "refiner" || v == "1") a.sage_attention = 1;
            else if (v == "all" || v == "2") a.sage_attention = 2;
            else throw std::invalid_argument("Unsupported --sage-attention: " + v);
        } else if (key == "--help" || key == "-h") {
            std::cout << "Usage: vidu_vtuber_generate --model-root DIR --image IMG --pose-video MP4 "
                         "--prompt STR|--prompt-file FILE --output MP4 [--use-refiner] [--use-pose-audio] "
                         "[--audio WAV] [--max-pixels 262144] [--duration SEC] [--nanovsr PATH] [--overwrite]\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown option: " + key);
        }
    }
    if (a.root.empty() || a.image.empty() || a.pose_video.empty() || a.output.empty() ||
        (a.prompt.empty() && a.prompt_file.empty())) {
        throw std::invalid_argument("Requires --model-root, --image, --pose-video, --prompt/--prompt-file, and --output");
    }
    if ((a.width != 0) != (a.height != 0)) {
        throw std::invalid_argument("--width and --height must be specified together");
    }
    if (a.width && (a.width < 64 || a.height < 64 || a.width % 16 != 0 || a.height % 16 != 0)) {
        throw std::invalid_argument("--width and --height must be multiples of 16 >= 64");
    }
    if (!a.overwrite && fs::exists(a.output)) {
        throw std::invalid_argument("Output already exists (pass --overwrite): " + a.output.string());
    }
    return a;
}

std::vector<Caption> load_captions(const Options& args, double total_duration) {
    if (args.prompt_file.empty()) return {{0.0, total_duration + 1.0, args.prompt}};
    auto text = media::read(args.prompt_file);
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) throw std::invalid_argument("Empty prompt file");
    if (text[first] != '[' && text[first] != '{') return {{0.0, total_duration + 1.0, text}};
    auto payload = json::parse(text);
    if (payload.is_object()) {
        if (!payload.contains("start") && !payload.contains("time_range"))
            return {{0.0, total_duration + 1.0, payload.dump()}};
        payload = json::array({payload});
    }
    std::vector<Caption> out;
    for (auto item : payload) {
        Caption c;
        if (item.is_array() && item.size() == 3) {
            c = {item[0].get<double>(), item[1].get<double>(), item[2].get<std::string>()};
        } else if (item.contains("time_range")) {
            auto b = item.at("time_range");
            item.erase("time_range");
            c = {b.at(0).get<double>(), b.at(1).get<double>(),
                 (item.size() == 1 && item.contains("prompt")) ? item.at("prompt").get<std::string>() : item.dump()};
        } else {
            c = {item.at("start").get<double>(), item.at("end").get<double>(), item.at("prompt").get<std::string>()};
        }
        out.push_back(std::move(c));
    }
    if (out.empty()) throw std::invalid_argument("Empty prompt timeline");
    out.back().end = std::max(out.back().end, total_duration + 1.0);
    return out;
}

size_t active_caption(const std::vector<Caption>& seq, double ts) {
    for (size_t i = 0; i < seq.size(); ++i) {
        if (seq[i].begin <= ts && ts < seq[i].end) return i;
    }
    return seq.size() - 1;
}

std::pair<int, int> compute_vtuber_size(const fs::path& img_path, int max_pixels, const media::Scratch& tmp) {
    const auto [ow, oh] = media::image_size(img_path, tmp);
    const double area = double(ow) * double(oh);
    double w = double(ow), h = double(oh);
    if (area > double(max_pixels)) {
        const double scale = std::sqrt(double(max_pixels) / area);
        w *= scale;
        h *= scale;
    }
    // Match DiffSynth ImageCropAndResize(height_division_factor=16, width_division_factor=16, max_pixels)
    int iw = std::max(16, int(std::floor(w / 16.0)) * 16);
    int ih = std::max(16, int(std::floor(h / 16.0)) * 16);
    return {iw, ih};
}

std::vector<Tensor> encode_text(const fs::path& t5_dir, const std::vector<Caption>& seq,
                                const media::Scratch& tmp, bool cache_bf16,
                                double& out_load_s, double& out_enc_s) {
    const auto tokenizer = fs::read_symlink("/proc/self/exe").parent_path() / "vidu-tokenizer";
    const auto in_p = tmp.path / "prompts.json";
    const auto out_p = tmp.path / "tokens.json";
    json arr = json::array();
    for (const auto& s : seq) arr.push_back(s.text);
    media::write(in_p, arr.dump());
    media::run({tokenizer.string(), (t5_dir / "tokenizer.json").string()}, in_p, out_p);
    const auto rows = json::parse(media::read(out_p)).get<std::vector<std::vector<int64_t>>>();
    const int64_t batch = rows.size();
    int64_t max_len = 0;
    for (const auto& r : rows) max_len = std::max(max_len, int64_t(r.size()));
    const auto cfg = json::parse(media::read(t5_dir / "config.json"));
    const auto pad = cfg.at("encoder").value("pad_token_id", int64_t(0));
    auto ids = at::full({batch, max_len}, pad, at::kLong);
    auto mask = at::zeros_like(ids);
    for (int64_t r = 0; r < batch; ++r) {
        std::copy(rows[r].begin(), rows[r].end(), ids.data_ptr<int64_t>() + r * max_len);
        std::fill_n(mask.data_ptr<int64_t>() + r * max_len, rows[r].size(), 1);
    }
    auto t0 = Clock::now();
    auto model = handle(cache_bf16 ? vidu_t5_open_cached(t5_dir.string().c_str()) : vidu_t5_open(t5_dir.string().c_str()),
                        vidu_t5_close);
    sync();
    out_load_s = seconds(t0);

    t0 = Clock::now();
    auto g_ids = ids.to(at::kCUDA), g_mask = mask.to(at::kCUDA);
    auto enc = at::empty({batch, max_len, 3584}, gpu(at::kBFloat16));
    checked(vidu_t5_encode(model.get(), g_ids.data_ptr(), g_mask.data_ptr(), enc.data_ptr(), batch, max_len));
    sync();
    out_enc_s = seconds(t0);

    std::vector<Tensor> result;
    for (int64_t r = 0; r < batch; ++r) result.push_back(enc.select(0, r).narrow(0, 0, rows[r].size()).cpu());
    return result;
}

float pairwise_sum(const float* data, int64_t len) {
    if (len < 8) {
        float s = -0.0f;
        for (int64_t i = 0; i < len; ++i) s += data[i];
        return s;
    }
    if (len > 128) {
        const auto mid = len / 2 / 8 * 8;
        return pairwise_sum(data, mid) + pairwise_sum(data + mid, len - mid);
    }
    std::array<float, 8> sums;
    std::copy_n(data, 8, sums.begin());
    int64_t i = 8;
    for (; i + 8 <= len; i += 8) for (int l = 0; l < 8; ++l) sums[l] += data[i + l];
    float s = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    for (; i < len; ++i) s += data[i];
    return s;
}

float reference_mean(const Tensor& values) {
    constexpr int64_t bs = 8192;
    float sum = 0.0f;
    const auto* d = values.const_data_ptr<float>();
    for (int64_t st = 0; st < values.numel(); st += bs)
        sum += pairwise_sum(d + st, std::min(bs, values.numel() - st));
    return sum / float(values.numel());
}

Tensor speech_input(const Tensor& audio, int tokens) {
    constexpr int width = 19;
    constexpr double cutoff = 0.99;
    const auto linear = (at::arange(-width, width + 3, at::kFloat) / 3 * cutoff).clamp(-6, 6);
    const auto window = (linear * kPi / 6 / 2).cos().square();
    const auto angle = linear * kPi;
    const auto filter = (at::where(angle == 0, 1.0, angle.sin() / angle) * window * (cutoff / 3)).view({1, 1, -1});
    auto mono = at::conv1d(at::constant_pad_nd(audio.mean(1, true), {width, width + 3}), filter, {}, {3},
                           at::IntArrayRef{0}, {1}, 1)
                    .flatten(1).slice(1, 0, (audio.size(2) + 2) / 3);
    const int needed = 400 + (tokens - 1) * 320;
    if (mono.size(1) < needed) mono = at::constant_pad_nd(mono, {0, needed - mono.size(1)});
    const auto centered = mono - reference_mean(mono);
    const float dev = std::sqrt(double(reference_mean(centered.square())) + 1e-7);
    auto* data = centered.data_ptr<float>();
    for (int64_t i = 0; i < centered.numel(); ++i) data[i] /= dev;
    return centered.to(gpu(at::kBFloat16));
}

bool has_audio_stream(const fs::path& path, const media::Scratch& tmp) {
    const auto out_p = tmp.path / "probe_audio.json";
    try {
        media::run({"ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type",
                    "-of", "json", path.string()}, {}, out_p);
        auto j = json::parse(media::read(out_p));
        return j.contains("streams") && !j["streams"].empty();
    } catch (...) {
        return false;
    }
}

// Decode pose video at 24 fps directly to RGB24 uint8 buffer [N, H, W, 3] on CPU
std::vector<uint8_t> decode_pose_video_rgb(const fs::path& path, int width, int height, int max_frames,
                                           int& out_frames) {
    std::string cmd = "ffmpeg -v error -i \"" + path.string() + "\" -vf \"fps=24,scale=" +
                      std::to_string(width) + ":" + std::to_string(height) +
                      ":flags=bicubic\" -pix_fmt rgb24 -f rawvideo";
    if (max_frames > 0) cmd += " -frames:v " + std::to_string(max_frames);
    cmd += " -";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) throw std::runtime_error("Failed to open ffmpeg pipe for pose video: " + path.string());
    const size_t frame_bytes = size_t(width) * height * 3;
    std::vector<uint8_t> buf;
    std::vector<uint8_t> chunk(frame_bytes);
    out_frames = 0;
    while (true) {
        size_t got = 0;
        while (got < frame_bytes) {
            size_t r = std::fread(chunk.data() + got, 1, frame_bytes - got, pipe);
            if (r == 0) break;
            got += r;
        }
        if (got < frame_bytes) break;
        buf.insert(buf.end(), chunk.begin(), chunk.end());
        ++out_frames;
        if (max_frames > 0 && out_frames >= max_frames) break;
    }
    pclose(pipe);
    if (out_frames < 13) throw std::runtime_error("Pose video has fewer than 13 frames at 24 fps");
    return buf;
}

Tensor encode_image(void* vae, const Tensor& pixels) {
    const auto h = pixels.size(3), w = pixels.size(4);
    auto in = pixels.to(gpu(at::kFloat)).contiguous();
    auto lat = at::empty({1, 48, 1, h / kVaeScale, w / kVaeScale}, gpu(at::kFloat));
    checked(vidu_video_vae_encode(vae, in.data_ptr(), lat.data_ptr(), int(h), int(w)));
    return lat;
}

Tensor encode_video_13(void* vae, const Tensor& pixels) {
    const auto t = pixels.size(2), h = pixels.size(3), w = pixels.size(4);
    auto in = pixels.to(gpu(at::kFloat)).contiguous();
    auto lat = at::empty({1, 48, 1 + (t - 1) / 4, h / kVaeScale, w / kVaeScale}, gpu(at::kFloat));
    checked(vidu_video_vae_encode_video(vae, in.data_ptr(), lat.data_ptr(), int(t), int(h), int(w)));
    return lat;
}

struct StaticAudioEmbeds {
    Tensor head_sound;   // [8, 832] BF16 CUDA
    Tensor body_sound_0; // [25, 832] BF16 CUDA
    Tensor body_sound;   // [25, 832] BF16 CUDA
    Tensor ref_dac_0;    // [25, 64] FP32 CUDA
    Tensor ref_dac;      // [25, 64] FP32 CUDA
};

StaticAudioEmbeds load_static_audio(const fs::path& path) {
    h3::SafetensorsLoader sf;
    if (!sf.load(path.string())) throw std::runtime_error("Cannot load audio_embedding.safetensors: " + path.string());
    auto load_bf16 = [&](const std::string& key) -> Tensor {
        auto h = sf.get_tensor_cuda(key);
        auto t = at::empty(h.shape(), gpu(at::kBFloat16));
        cuda_check(cudaMemcpy(t.data_ptr(), h.data(), h.size_bytes(), cudaMemcpyDeviceToDevice));
        return t;
    };
    auto head_dac = load_bf16("head_dac").select(0, 0).transpose(0, 1).contiguous();       // [8, 64]
    auto head_sp = load_bf16("head_speech").select(0, 0).transpose(0, 1).contiguous();     // [8, 768]
    auto dac_first = load_bf16("dac_first").select(0, 0).transpose(0, 1).contiguous();     // [25, 64]
    auto dac = load_bf16("dac").select(0, 0).transpose(0, 1).contiguous();                 // [25, 64]
    auto sp = load_bf16("speech").select(0, 0).transpose(0, 1).contiguous();               // [25, 768]
    StaticAudioEmbeds out;
    out.head_sound = at::cat({head_dac, head_sp}, 1).contiguous();
    out.body_sound_0 = at::cat({dac_first, sp}, 1).contiguous();
    out.body_sound = at::cat({dac, sp}, 1).contiguous();
    out.ref_dac_0 = dac_first.to(at::kFloat).contiguous();
    out.ref_dac = dac.to(at::kFloat).contiguous();
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto wall_t0 = Clock::now();
        Options args = parse_args(argc, argv);
        at::set_num_threads(args.threads);
        at::set_num_interop_threads(std::min(4, args.threads));
        vidu::platform::set_env("VIDU_SAGE_ATTN", std::to_string(args.sage_attention));
        vidu::platform::set_env("LOCAVATAR_WEIGHT_CACHE", "0");

        if (!args.output.parent_path().empty()) fs::create_directories(args.output.parent_path());
        media::Scratch tmp(args.output.parent_path());
        vidu::AvatarMiniBundle bundle(args.root);

        int width = args.width, height = args.height;
        if (width == 0) {
            std::tie(width, height) = compute_vtuber_size(args.image, args.max_pixels, tmp);
        }
        const int bb_w = width / kVaeScale;
        const int bb_h = height / kVaeScale;
        const int out_w = (args.use_refiner || !args.nanovsr.empty()) ? width * 2 : width;
        const int out_h = (args.use_refiner || !args.nanovsr.empty()) ? height * 2 : height;

        int max_decode_frames = 0;
        if (args.max_chunks > 0) max_decode_frames = 1 + args.max_chunks * 12;
        else if (args.duration > 0.0) max_decode_frames = 1 + std::max(1, int(std::round(args.duration * 2.0))) * 12;

        int pose_n = 0;
        auto pose_rgb = decode_pose_video_rgb(args.pose_video, width, height, max_decode_frames, pose_n);
        int num_chunks = (pose_n - 1) / 12;
        if (args.max_chunks > 0) num_chunks = std::min(num_chunks, args.max_chunks);
        if (num_chunks < 1) throw std::runtime_error("Need at least 1 chunk (13 pose frames)");
        const double total_duration = num_chunks * 0.5;
        const int total_out_frames = 1 + num_chunks * 12;

        auto cap_seq = load_captions(args, total_duration);

        double peak_vram = 0.0;
        auto track_vram = [&]() { peak_vram = std::max(peak_vram, vram_used_gib()); };

        // 1. Encode text captions with T5Gemma (then immediately unload T5!)
        double t5_load_s = 0.0, t5_encode_s = 0.0;
        auto cap_embeds_cpu = encode_text(bundle.component("text_encoder"), cap_seq, tmp,
                                          args.cache_text_bf16, t5_load_s, t5_encode_s);
        track_vram();
        c10::cuda::CUDACachingAllocator::emptyCache();

        // 2. Audio conditioning: static embedding OR real Wav2Vec2 + DAC
        bool audio_driven = !args.audio.empty() || args.use_pose_audio;
        fs::path mux_audio_src;
        if (!args.audio.empty()) mux_audio_src = args.audio;
        else if (has_audio_stream(args.pose_video, tmp)) mux_audio_src = args.pose_video;

        std::optional<StaticAudioEmbeds> static_aud;
        Tensor real_audio_cond; // [8 + 25*num_chunks, 832] BF16 CUDA
        Tensor real_dac_codes;  // [1, 64, 8 + 25*num_chunks] FP32 CUDA
        double audio_load_s = 0.0, audio_encode_s = 0.0;

        if (audio_driven && !mux_audio_src.empty()) {
            const int64_t body_samples = int64_t(num_chunks) * (kSampleRate / 2);
            const int64_t lead_skip = args.audio.empty() ? (kSampleRate / kFps) : 0; // 2000 samples when from pose_video
            auto full_wav = media::audio(mux_audio_src, int(lead_skip + body_samples), tmp);
            auto wav = full_wav.slice(2, lead_skip, lead_skip + body_samples).clamp(-1.0f, 1.0f).contiguous();

            auto t0 = Clock::now();
            auto dac_m = handle(vidu_dac_open_with_math(bundle.component("audio_vae").string().c_str(), 1),
                                vidu_dac_close, true);
            auto w2v_m = handle(vidu_wav2vec_open(bundle.component("wav2vec").string().c_str()), vidu_wav2vec_close);
            sync();
            audio_load_s = seconds(t0);
            track_vram();

            t0 = Clock::now();
            const int64_t body_tok = wav.size(2) / kDacStride;
            auto head_z = at::zeros({1, 2, kHeadSamples});
            auto enc_dac = [&](const Tensor& sl) {
                const int64_t sz = sl.size(2);
                auto in = sl.to(gpu(at::kFloat)).contiguous();
                auto out = at::empty({1, 64, (sz + 4) / kDacStride}, gpu(at::kFloat));
                checked(vidu_dac_encode(dac_m.get(), in.data_ptr(), out.data_ptr(), 1, int(sz), int(out.size(2))), true);
                return out;
            };
            std::vector<Tensor> dac_wins{enc_dac(head_z)};
            for (int64_t st = 0; st < body_tok; st += kChunkTokens) {
                const int64_t l = std::max<int64_t>(0, st - 5);
                const int64_t r = std::min<int64_t>(body_tok, st + kChunkTokens + 5);
                dac_wins.push_back(enc_dac(wav.slice(2, l * kDacStride, r * kDacStride)).narrow(2, st - l, kChunkTokens));
            }
            real_dac_codes = at::cat(dac_wins, 2).contiguous();
            auto sp_in = speech_input(at::cat({head_z, wav}, 2), int(body_tok + kHeadTokens));
            auto sp_out = at::empty({1, body_tok + kHeadTokens, 768}, gpu(at::kBFloat16));
            checked(vidu_wav2vec_encode(w2v_m.get(), sp_in.data_ptr(), sp_out.data_ptr(), 1,
                                        int(sp_in.size(1)), int(sp_out.size(1))));
            real_audio_cond = at::cat({real_dac_codes.select(0, 0).transpose(0, 1).to(at::kBFloat16),
                                       sp_out.select(0, 0)}, 1).contiguous();
            sync();
            audio_encode_s = seconds(t0);
            track_vram();
        } else {
            audio_driven = false;
            fs::path emb_path = args.static_audio.empty() ? (args.root / "audio_embedding.safetensors") : args.static_audio;
            static_aud = load_static_audio(emb_path);
        }
        c10::cuda::CUDACachingAllocator::emptyCache();

        // 3. Load streaming models: Wan VAE encoder + LightVAE decoder + VTuber Backbone (+ optional Refiner / NanoVSR)
        auto t0 = Clock::now();
        auto vae_enc = handle(vidu_video_vae_open(bundle.component("video_vae").string().c_str(), false),
                              vidu_video_vae_close);
        sync();
        const double vae_enc_load_s = seconds(t0);

        t0 = Clock::now();
        auto lightvae = handle(vidu_video_vae_open(bundle.component("lightvae").string().c_str(), true),
                               vidu_video_vae_close);
        sync();
        const double lightvae_load_s = seconds(t0);

        t0 = Clock::now();
        auto backbone = handle(vidu_backbone_open_with_attention(args.root.string().c_str(), args.backbone_math),
                               vidu_backbone_close, true);
        sync();
        const double backbone_load_s = seconds(t0);
        track_vram();

        Model refiner(nullptr, vidu_refiner_close);
        double refiner_load_s = 0.0;
        if (args.use_refiner) {
            t0 = Clock::now();
            refiner = handle(vidu_refiner_open_with_cache(args.root.string().c_str(), args.refiner_cache),
                             vidu_refiner_close, true);
            sync();
            refiner_load_s = seconds(t0);
            track_vram();
        }

        std::unique_ptr<vidu::NanoVsr> upscaler;
        double nanovsr_load_s = 0.0;
        if (!args.use_refiner && !args.nanovsr.empty()) {
            t0 = Clock::now();
            upscaler = std::make_unique<vidu::NanoVsr>(args.nanovsr);
            sync();
            nanovsr_load_s = seconds(t0);
            track_vram();
        }

        // Move caption embeddings to GPU
        std::vector<Tensor> cap_embeds_gpu;
        cap_embeds_gpu.reserve(cap_embeds_cpu.size());
        for (const auto& t : cap_embeds_cpu) cap_embeds_gpu.push_back(t.to(gpu(at::kBFloat16)));

        // Encode character portrait (head_latent at 1x, and hr_anchor at 2x if using refiner)
        auto first_frame_lr = media::image(args.image, width, height, tmp); // [1, 3, 1, H, W] FP32 CPU
        t0 = Clock::now();
        auto head_latent = encode_image(vae_enc.get(), first_frame_lr); // [1, 48, 1, bb_h, bb_w] FP32 CUDA
        Tensor hr_anchor;
        if (args.use_refiner) {
            auto first_frame_hr = media::image(args.image, 2 * width, 2 * height, tmp);
            hr_anchor = encode_image(vae_enc.get(), first_frame_hr);
        }
        sync();
        const double image_encode_s = seconds(t0);

        // Open streaming ffmpeg encoder pipe directly to output MP4 (muxing audio if available!)
        const fs::path tmp_mp4 = tmp.path / "vtuber_out.mp4";
        std::string ff_cmd = "ffmpeg -v error -y -f rawvideo -pixel_format rgb24 -video_size " +
                             std::to_string(out_w) + "x" + std::to_string(out_h) +
                             " -framerate 24 -i - ";
        if (!mux_audio_src.empty()) {
            ff_cmd += "-i \"" + mux_audio_src.string() +
                      "\" -map 0:v:0 -map 1:a:0 -c:a aac -shortest ";
        } else {
            ff_cmd += "-map 0:v:0 ";
        }
        ff_cmd += "-c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart \"" + tmp_mp4.string() + "\"";
        FILE* ff_out = popen(ff_cmd.c_str(), "w");
        if (!ff_out) throw std::runtime_error("Failed to open ffmpeg output pipe");

        // 4. Streaming VTuber generation loop!
        vidu_backbone_reset(backbone.get());
        vidu_video_vae_reset(lightvae.get());
        if (args.use_refiner) vidu_refiner_reset(refiner.get());
        auto noise = handle(vidu_noise_open(args.seed), vidu_noise_close);

        Tensor last_lr_frame = first_frame_lr.to(gpu(at::kFloat)).contiguous(); // [1, 3, 1, H, W]
        size_t prev_cap = cap_seq.size();
        int64_t ref_start = 0;

        double ctx_enc_s = 0.0, bb_prefill_s = 0.0, bb_infer_s = 0.0;
        double ref_infer_s = 0.0, lvae_dec_s = 0.0, fb_enc_s = 0.0, sr_s = 0.0, pipe_write_s = 0.0;
        double ttff_s = 0.0;
        double steady_s = 0.0;
        int steady_frames = 0;
        const auto infer_t0 = Clock::now();
        const size_t frame_bytes = size_t(width) * height * 3;

        for (int ci = 0; ci < num_chunks; ++ci) {
            const auto chunk_t0 = Clock::now();
            const double ts = ci * 0.5;
            const size_t cap_idx = active_caption(cap_seq, ts);
            const bool cap_changed = (cap_idx != prev_cap);
            const Tensor& cap_t = cap_embeds_gpu[cap_idx];

            // Build 13-frame context clip: [last_lr_frame] + pose_video[1 + ci*12 : 1 + (ci+1)*12]
            auto t_ctx0 = Clock::now();
            auto pose_cpu = at::empty({12, height, width, 3}, at::TensorOptions().dtype(at::kByte));
            for (int f = 0; f < 12; ++f) {
                const int src_f = 1 + ci * 12 + f;
                uint8_t* dst = pose_cpu.data_ptr<uint8_t>() + size_t(f) * frame_bytes;
                if (src_f < pose_n) {
                    std::memcpy(dst, pose_rgb.data() + size_t(src_f) * frame_bytes, frame_bytes);
                } else {
                    std::memset(dst, 0, frame_bytes);
                }
            }
            auto pose_gpu = (pose_cpu.to(gpu(at::kFloat)) / 127.5f - 1.0f)
                                .permute({3, 0, 1, 2}).unsqueeze(0).contiguous(); // [1, 3, 12, H, W]
            auto ctx_pixels = at::cat({last_lr_frame, pose_gpu}, 2).contiguous(); // [1, 3, 13, H, W]
            auto ctx_lat_4 = encode_video_13(vae_enc.get(), ctx_pixels);          // [1, 48, 4, bb_h, bb_w]
            auto ctx_body = ctx_lat_4.slice(2, 1, 4).contiguous();                // [1, 48, 3, bb_h, bb_w]
            sync();
            ctx_enc_s += seconds(t_ctx0);

            // Chunk 0 prefill
            if (ci == 0) {
                auto tp0 = Clock::now();
                auto head_in = head_latent.select(0, 0).select(1, 0).flatten(1).transpose(0, 1).contiguous();
                auto head_out = at::empty({1, 48, 1, bb_h, bb_w}, gpu(at::kFloat));
                auto head_sound = audio_driven ? real_audio_cond.narrow(0, 0, kHeadTokens) : static_aud->head_sound;
                checked(vidu_backbone_infer_with_context(
                            backbone.get(), head_in.const_data_ptr(),
                            cap_t.const_data_ptr(), head_sound.const_data_ptr(), nullptr,
                            head_out.data_ptr(), bb_h, bb_w, int(cap_t.size(0)), 1, nullptr, nullptr, 0),
                        true);
                prev_cap = cap_idx;
                sync();
                bb_prefill_s = seconds(tp0);
            }

            // Body chunk denoise with pose context!
            auto tb0 = Clock::now();
            auto body_in = at::empty({3 * bb_h * bb_w, 48}, gpu(at::kFloat));
            checked(vidu_noise_fill(noise.get(), body_in.data_ptr(), body_in.size(0)));
            auto body_out = at::empty({1, 48, 3, bb_h, bb_w}, gpu(at::kFloat));
            auto body_sound = audio_driven
                                  ? real_audio_cond.narrow(0, kHeadTokens + ci * kChunkTokens, kChunkTokens)
                                  : (ci == 0 ? static_aud->body_sound_0 : static_aud->body_sound);
            const bool send_cap = (ci > 0 && cap_changed);
            checked(vidu_backbone_infer_with_context(
                        backbone.get(), body_in.const_data_ptr(),
                        send_cap ? cap_t.const_data_ptr() : nullptr,
                        body_sound.const_data_ptr(), ctx_body.const_data_ptr(),
                        body_out.data_ptr(), bb_h, bb_w, send_cap ? int(cap_t.size(0)) : 0, 0,
                        nullptr, nullptr, 0),
                    true);
            if (send_cap) prev_cap = cap_idx;
            sync();
            bb_infer_s += seconds(tb0);
            track_vram();

            // Decode (1x LightVAE OR 2x Refiner + LightVAE)
            Tensor chunk_lat = (ci == 0) ? at::cat({head_latent, body_out}, 2).contiguous() : body_out;
            const int fcnt = int(chunk_lat.size(2));
            const int pix_t = fcnt * 4 - (ci == 0 ? 3 : 0);
            Tensor decoded_gpu;

            if (args.use_refiner) {
                auto tr0 = Clock::now();
                auto ref_dac = audio_driven
                                   ? real_dac_codes.narrow(2, kHeadTokens + ci * kChunkTokens, kChunkTokens)
                                         .squeeze(0).transpose(0, 1).contiguous()
                                   : (ci == 0 ? static_aud->ref_dac_0 : static_aud->ref_dac);
                auto ref_out = at::empty({1, 48, fcnt, 2 * bb_h, 2 * bb_w}, gpu(at::kFloat));
                checked(vidu_refiner_infer(refiner.get(), chunk_lat.const_data_ptr(), ref_dac.const_data_ptr(),
                                           hr_anchor.const_data_ptr(), ref_out.data_ptr(),
                                           fcnt, bb_h, bb_w, kChunkTokens, ref_start, args.seed),
                        true);
                sync();
                ref_infer_s += seconds(tr0);
                ref_start += fcnt;

                auto tl0 = Clock::now();
                auto ref_bf16 = ref_out.to(at::kBFloat16);
                decoded_gpu = at::empty({pix_t, 3, 2 * height, 2 * width}, gpu(at::kFloat));
                checked(vidu_video_vae_decode(lightvae.get(), ref_bf16.data_ptr(), decoded_gpu.data_ptr(),
                                              fcnt, 2 * bb_h, 2 * bb_w, true));
                sync();
                lvae_dec_s += seconds(tl0);
                track_vram();

                if (ci + 1 < num_chunks) {
                    auto tf0 = Clock::now();
                    auto last_hr = decoded_gpu.narrow(0, pix_t - 1, 1).clamp(-1.0f, 1.0f).contiguous();
                    hr_anchor = encode_image(vae_enc.get(), last_hr.unsqueeze(2));
                    last_lr_frame = at::upsample_bicubic2d(last_hr, {height, width}, false)
                                        .clamp(-1.0f, 1.0f).unsqueeze(2).contiguous();
                    sync();
                    fb_enc_s += seconds(tf0);
                }
            } else {
                auto tl0 = Clock::now();
                auto lat_bf16 = chunk_lat.to(at::kBFloat16);
                decoded_gpu = at::empty({pix_t, 3, height, width}, gpu(at::kFloat));
                checked(vidu_video_vae_decode(lightvae.get(), lat_bf16.data_ptr(), decoded_gpu.data_ptr(),
                                              fcnt, bb_h, bb_w, true));
                sync();
                lvae_dec_s += seconds(tl0);
                track_vram();

                if (ci + 1 < num_chunks) {
                    last_lr_frame = decoded_gpu.narrow(0, pix_t - 1, 1).clamp(-1.0f, 1.0f).unsqueeze(2).contiguous();
                }

                if (upscaler) {
                    auto ts0 = Clock::now();
                    decoded_gpu = upscaler->upscale(decoded_gpu, 2);
                    sync();
                    sr_s += seconds(ts0);
                    track_vram();
                }
            }

            const double chunk_dt = seconds(chunk_t0);
            if (ci == 0) {
                ttff_s = chunk_dt;
            } else {
                steady_s += chunk_dt;
                steady_frames += pix_t;
            }

            // Stream RGB24 chunk to ffmpeg pipe
            auto tw0 = Clock::now();
            auto rgb = ((decoded_gpu.clamp(-1.0f, 1.0f) + 1.0f) * 127.5f)
                           .round().to(at::kByte).permute({0, 2, 3, 1}).contiguous().cpu();
            if (std::fwrite(rgb.const_data_ptr(), 1, rgb.nbytes(), ff_out) != rgb.nbytes()) {
                throw std::runtime_error("Failed writing RGB frame chunk to ffmpeg pipe");
            }
            pipe_write_s += seconds(tw0);

            if ((ci + 1) % 10 == 0 || ci + 1 == num_chunks) {
                std::cerr << "[vtuber] chunk " << (ci + 1) << "/" << num_chunks
                          << " (" << (ci == 0 ? 13 : 13 + ci * 12) << "/" << total_out_frames << "f)"
                          << " chunk_s=" << chunk_dt << " steady_fps="
                          << (steady_s > 0 ? steady_frames / steady_s : pix_t / std::max(chunk_dt, 1e-6))
                          << std::endl;
            }
        }

        const double infer_total_s = seconds(infer_t0);
        const int ff_rc = pclose(ff_out);
        if (ff_rc != 0) throw std::runtime_error("ffmpeg output encoding failed (rc=" + std::to_string(ff_rc) + ")");
        if (fs::exists(args.output)) fs::remove(args.output);
        fs::rename(tmp_mp4, args.output);

        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);
        const double steady_fps = steady_s > 0.0 ? (steady_frames / steady_s) : (total_out_frames / std::max(infer_total_s, 1e-6));
        const double e2e_infer_fps = total_out_frames / std::max(infer_total_s - pipe_write_s, 1e-6);

        json report = {
            {"ok", true},
            {"engine", "vidu-s3-vtuber-native-cpp"},
            {"gpu", prop.name},
            {"mode", args.use_refiner ? "streaming_highres_refiner" : (!args.nanovsr.empty() ? "streaming_nanovsr_2x" : "streaming_1x_fast")},
            {"audio_driven", audio_driven},
            {"sage_attention", args.sage_attention},
            {"backbone_size", {width, height}},
            {"output_size", {out_w, out_h}},
            {"frames", total_out_frames},
            {"chunks", num_chunks},
            {"fps", kFps},
            {"steady_fps", steady_fps},
            {"e2e_infer_fps", e2e_infer_fps},
            {"ttff_s", ttff_s},
            {"infer_total_s", infer_total_s - pipe_write_s},
            {"wall_total_s", seconds(wall_t0)},
            {"peak_vram_gib", peak_vram},
            {"output", args.output.string()},
            {"timings", {
                {"t5_load_s", t5_load_s},
                {"t5_encode_s", t5_encode_s},
                {"audio_load_s", audio_load_s},
                {"audio_encode_s", audio_encode_s},
                {"vae_enc_load_s", vae_enc_load_s},
                {"lightvae_load_s", lightvae_load_s},
                {"backbone_load_s", backbone_load_s},
                {"refiner_load_s", refiner_load_s},
                {"nanovsr_load_s", nanovsr_load_s},
                {"image_encode_s", image_encode_s},
                {"context_encode_s", ctx_enc_s},
                {"backbone_prefill_s", bb_prefill_s},
                {"backbone_infer_s", bb_infer_s},
                {"refiner_infer_s", ref_infer_s},
                {"lightvae_decode_s", lvae_dec_s},
                {"feedback_encode_s", fb_enc_s},
                {"nanovsr_s", sr_s},
                {"ffmpeg_pipe_s", pipe_write_s},
            }},
        };
        fs::path rep_path = args.output;
        rep_path.replace_extension(".json");
        media::write(rep_path, report.dump(2) + "\n");
        std::cout << report.dump() << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "vidu_vtuber_generate error: " << e.what() << std::endl;
        return 1;
    }
}
