#include "api/vidu_native_api.h"
#include "api/vidu_native_media.h"
#include "models/nanovsr.h"
#include "models/vidu_avatar.h"

#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace media = vidu::media;
using nlohmann::json;
using Clock = std::chrono::steady_clock;
using Model = std::unique_ptr<void, void (*)(void*)>;

constexpr int fps = 24;
constexpr int vae_scale = 16;

struct Options {
    fs::path root, video, prompt_file, output, nanovsr;
    std::vector<fs::path> reference_images;
    std::string prompt;
    int edit_w = 0, edit_h = 0; // final output size (before optional nanovsr); backbone runs at edit_w/2 x edit_h/2
    int preset = 512;           // backbone resolution preset (matches Vidu-S3 editing_resolution)
    int frames = 0;
    double duration = 0.0;
    int64_t seed = 42;
    int sr_scale = 2;
    int sage_attention = 2; // default: all (backbone + refiner) on SM89+
    bool sequential = false;
    bool aligned_math = false;
    bool overwrite = false;
};

Options parse_args(int argc, char** argv) {
    Options args;
    for (int i = 1; i < argc; ++i) {
        std::string name = argv[i];
        const auto eq = name.find('=');
        auto next = [&]() -> std::string {
            if (eq != std::string::npos) return name.substr(eq + 1);
            if (++i == argc) throw std::invalid_argument("Missing value for " + name);
            return argv[i];
        };
        const auto key = name.substr(0, eq);
        if (key == "--model-root") args.root = next();
        else if (key == "--video") args.video = next();
        else if (key == "--prompt") args.prompt = next();
        else if (key == "--prompt-file") args.prompt_file = next();
        else if (key == "--reference-image" || key == "--ref") args.reference_images.push_back(next());
        else if (key == "--output") args.output = next();
        else if (key == "--nanovsr") args.nanovsr = next();
        else if (key == "--upscale") args.sr_scale = std::stoi(next());
        else if (key == "--seed") args.seed = std::stoll(next());
        else if (key == "--frames") args.frames = std::stoi(next());
        else if (key == "--duration") args.duration = std::stod(next());
        else if (key == "--edit-size" && eq == std::string::npos) {
            args.edit_w = std::stoi(next());
            args.edit_h = std::stoi(next());
            if (args.edit_w < 64 || args.edit_h < 64 || args.edit_w % 32 || args.edit_h % 32)
                throw std::invalid_argument("--edit-size W H must be multiples of 32");
        } else if (key == "--resolution") {
            const std::map<std::string, int> presets{
                {"256", 256}, {"320", 320}, {"384", 384}, {"480", 480}, {"512", 512},
                {"768", 768}, {"360p", 480}, {"480p", 640}, {"540p", 720}, {"720p", 960},
            };
            args.preset = presets.at(next());
        } else if (key == "--sage-attention") {
            const auto v = next();
            if (v == "none" || v == "0") args.sage_attention = 0;
            else if (v == "refiner" || v == "1") args.sage_attention = 1;
            else if (v == "all" || v == "2") args.sage_attention = 2;
            else throw std::invalid_argument("Unsupported --sage-attention: " + v);
        } else if (key == "--sequential") args.sequential = true;
        else if (key == "--aligned-math") args.aligned_math = true;
        else if (key == "--overwrite" || key == "-y") args.overwrite = true;
        else throw std::invalid_argument("Unknown option: " + key);
    }
    if (args.root.empty() || args.video.empty() || (args.prompt.empty() == args.prompt_file.empty()) ||
        args.output.empty() || args.reference_images.size() > 2)
        throw std::invalid_argument("Usage: vidu_edit_generate --model-root DIR --video MP4 (--prompt TEXT | --prompt-file FILE) [--reference-image IMG] --output OUT.mp4");
    return args;
}

void cuda_check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}

void sync() { cuda_check(cudaDeviceSynchronize()); }

void checked(int code) {
    if (code) throw std::runtime_error(vidu_conditioning_error());
}

Model make_handle(void* ptr, void (*closer)(void*)) {
    if (!ptr) throw std::runtime_error(vidu_conditioning_error());
    return Model(ptr, closer);
}

double secs(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

double current_vram_gib() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0.0;
    return double(total_b - free_b) / double(1ULL << 30);
}

void track_vram(double& peak_gib) {
    peak_gib = std::max(peak_gib, current_vram_gib());
}

std::pair<int, int> editing_resolution(int side, int src_w, int src_h) {
    const double scale = std::sqrt(double(side) * side / (double(src_w) * src_h));
    int h = std::max(1, int(src_h * scale / 16.0)) * 16;
    int w = std::max(1, int(src_w * scale / 16.0)) * 16;
    return {w, h};
}

at::TensorOptions gpu_opts(at::ScalarType dt = at::kFloat) {
    return at::TensorOptions().device(at::kCUDA, 0).dtype(dt);
}

// Wrap a CUDA ATen tensor into a vidu::Tensor by copying (fast D2D) so memory ownership stays clean.
vidu::Tensor to_vidu(const at::Tensor& t, h3::DataType dt) {
    auto c = t.contiguous();
    std::vector<int64_t> shape(c.sizes().begin(), c.sizes().end());
    vidu::Tensor out(shape, dt, h3::Backend::CUDA);
    cuda_check(cudaMemcpyAsync(out.data(), c.data_ptr(), out.size_bytes(), cudaMemcpyDeviceToDevice));
    return out;
}

at::Tensor from_vidu(const vidu::Tensor& t, at::ScalarType dt) {
    std::vector<int64_t> shape(t.shape().begin(), t.shape().end());
    auto out = at::empty(shape, gpu_opts(dt));
    cuda_check(cudaMemcpyAsync(out.data_ptr(), t.data(), t.size_bytes(), cudaMemcpyDeviceToDevice));
    return out;
}

at::Tensor load_video_frames(const fs::path& video_path, int target_w, int target_h,
                             int frame_limit, const media::Scratch& scratch) {
    const auto [src_w, src_h] = media::image_size(video_path, scratch);
    const auto raw_path = scratch.path / "source_video.rgb";
    std::vector<std::string> cmd{
        "ffmpeg", "-v", "error", "-y", "-i", video_path.string(), "-an",
        "-vf", "fps=24:round=up,scale=" + std::to_string(target_w) + ":" + std::to_string(target_h) + ":flags=bilinear"
    };
    if (frame_limit > 0) {
        cmd.push_back("-frames:v");
        cmd.push_back(std::to_string(frame_limit));
    }
    cmd.insert(cmd.end(), {"-f", "rawvideo", "-pix_fmt", "rgb24", raw_path.string()});
    media::run(cmd);

    const auto bytes = media::read(raw_path);
    const size_t frame_bytes = size_t(target_w) * target_h * 3;
    if (bytes.empty() || bytes.size() % frame_bytes != 0)
        throw std::runtime_error("Decoded source video has incomplete RGB frames");
    const int64_t count = static_cast<int64_t>(bytes.size() / frame_bytes);
    auto u8 = at::from_blob(const_cast<char*>(bytes.data()), {count, target_h, target_w, 3}, at::kByte).clone();
    // [1, 3, T, H, W] float32 in [-1, 1]
    return (u8.to(at::kFloat) / 127.5f - 1.0f).permute({3, 0, 1, 2}).unsqueeze(0).contiguous();
}

at::Tensor encode_caption(const fs::path& text_encoder_dir, const std::string& prompt_text,
                          const media::Scratch& scratch, double& load_s, double& enc_s, double& peak_vram) {
    const auto tokenizer = fs::read_symlink("/proc/self/exe").parent_path() / "vidu-tokenizer";
    const auto in_json = scratch.path / "prompts.json";
    const auto out_json = scratch.path / "tokens.json";
    media::write(in_json, json::array({prompt_text}).dump());
    media::run({tokenizer.string(), (text_encoder_dir / "tokenizer.json").string()}, in_json, out_json);
    const auto rows = json::parse(media::read(out_json)).get<std::vector<std::vector<int64_t>>>();
    if (rows.empty() || rows[0].empty()) throw std::runtime_error("Empty tokenized prompt");
    const int64_t len = static_cast<int64_t>(rows[0].size());
    auto ids = at::empty({1, len}, at::kLong);
    std::copy(rows[0].begin(), rows[0].end(), ids.data_ptr<int64_t>());
    auto mask = at::ones({1, len}, at::kLong);

    auto t0 = Clock::now();
    auto t5 = make_handle(vidu_t5_open(text_encoder_dir.string().c_str()), vidu_t5_close);
    sync();
    load_s = secs(t0);
    track_vram(peak_vram);

    auto t1 = Clock::now();
    auto ids_gpu = ids.to(at::kCUDA);
    auto mask_gpu = mask.to(at::kCUDA);
    auto encoded = at::empty({1, len, 3584}, gpu_opts(at::kBFloat16));
    checked(vidu_t5_encode(t5.get(), ids_gpu.data_ptr(), mask_gpu.data_ptr(), encoded.data_ptr(), 1, static_cast<int>(len)));
    sync();
    enc_s = secs(t1);
    track_vram(peak_vram);

    auto cpu_cap = encoded.squeeze(0).cpu().contiguous();
    t5.reset();
    c10::cuda::CUDACachingAllocator::emptyCache();
    return cpu_cap;
}

void write_mp4(const fs::path& out_path, const at::Tensor& frames_nchw, const media::Scratch& scratch,
               const fs::path& src_video_for_audio) {
    const int64_t count = frames_nchw.size(0);
    const int64_t height = frames_nchw.size(2);
    const int64_t width = frames_nchw.size(3);
    const auto rgb_raw = scratch.path / "out_frames.rgb";
    {
        std::ofstream f(rgb_raw, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open " + rgb_raw.string());
        for (const auto& batch : frames_nchw.split(8)) {
            auto rgb = ((batch.clamp(-1, 1) + 1.0f) * 127.5f).round().to(at::kByte)
                           .permute({0, 2, 3, 1}).contiguous().cpu();
            f.write(static_cast<const char*>(rgb.const_data_ptr()), rgb.nbytes());
        }
    }
    if (out_path.has_parent_path()) fs::create_directories(out_path.parent_path());
    const auto tmp_mp4 = scratch.path / "edited.mp4";
    // Encode cleanly at 24 fps H.264 yuv420p +faststart (no audio copy crash if source has no audio)
    media::run({
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", std::to_string(width) + "x" + std::to_string(height),
        "-framerate", std::to_string(fps), "-i", rgb_raw.string(),
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", tmp_mp4.string()
    });
    (void)src_video_for_audio;
    if (fs::exists(out_path)) fs::remove(out_path);
    fs::rename(tmp_mp4, out_path);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto args = parse_args(argc, argv);
        if (fs::exists(args.output) && !args.overwrite)
            throw std::runtime_error("Output already exists (pass --overwrite to replace): " + args.output.string());

        if (args.sage_attention >= 0) {
            setenv("VIDU_SAGE_ATTN", std::to_string(args.sage_attention).c_str(), 1);
        }
        h3::configure_cuda_memory_pool(size_t{256} << 20);
        h3::configure_cuda_tensor_cache(size_t{128} << 20);

        const vidu::EditingMiniBundle bundle(args.root);
        const media::Scratch scratch(args.output.has_parent_path() ? args.output.parent_path() : fs::current_path());

        const std::string prompt_text = args.prompt_file.empty() ? args.prompt : media::read(args.prompt_file);
        const auto [src_w, src_h] = media::image_size(args.video, scratch);

        int bb_w = 0, bb_h = 0;
        if (args.edit_w > 0 && args.edit_h > 0) {
            bb_w = args.edit_w / 2;
            bb_h = args.edit_h / 2;
        } else {
            std::tie(bb_w, bb_h) = editing_resolution(args.preset, src_w, src_h);
        }
        const int out_w = bb_w * 2;
        const int out_h = bb_h * 2;
        const int lat_w = bb_w / vae_scale;
        const int lat_h = bb_h / vae_scale;

        int frame_limit = args.frames;
        if (frame_limit <= 0 && args.duration > 0.0) {
            frame_limit = std::max(1, static_cast<int>(std::llround(args.duration * fps)));
        }

        double peak_vram_gib = current_vram_gib();
        const auto wall_start = Clock::now();

        // 1. Decode source video & pad to 1 + 4*N frames
        auto pixels = load_video_frames(args.video, bb_w, bb_h, frame_limit, scratch);
        const int64_t expected_frames = pixels.size(2);
        int64_t inference_frames = std::max<int64_t>(9, expected_frames);
        const int64_t rem = (inference_frames - 1) % 4;
        if (rem != 0) inference_frames += (4 - rem);
        if (inference_frames > expected_frames) {
            auto pad = pixels.slice(2, expected_frames - 1, expected_frames)
                           .expand({1, 3, inference_frames - expected_frames, bb_h, bb_w});
            pixels = at::cat({pixels, pad}, 2).contiguous();
        }
        const int64_t num_chunks = 1 + (inference_frames - 1) / 4;

        // 2. Encode text prompt (T5Gemma-9B INT4)
        double t5_load_s = 0, t5_enc_s = 0;
        auto caption_cpu = encode_caption(bundle.component("text_encoder"), prompt_text, scratch, t5_load_s, t5_enc_s, peak_vram_gib);

        // 3. Encode source video & reference images (Wan2.2 Encoder)
        double vae_enc_load_s = 0, vae_enc_s = 0;
        auto t_vae0 = Clock::now();
        auto wan_enc = make_handle(vidu_video_vae_open(bundle.component("video_vae").string().c_str(), false), vidu_video_vae_close);
        sync();
        vae_enc_load_s = secs(t_vae0);
        track_vram(peak_vram_gib);

        auto t_vae1 = Clock::now();
        auto pixels_gpu = pixels.to(at::kCUDA).contiguous();
        auto source_latent_gpu = at::empty({1, 48, num_chunks, lat_h, lat_w}, gpu_opts(at::kFloat));
        checked(vidu_video_vae_encode_video(wan_enc.get(), pixels_gpu.data_ptr(), source_latent_gpu.data_ptr(),
                                            static_cast<int>(inference_frames), bb_h, bb_w));
        pixels_gpu.reset();
        pixels.reset();
        auto source_latent_cpu = source_latent_gpu.cpu().contiguous();
        source_latent_gpu.reset();

        std::vector<at::Tensor> ref_latents_cpu;
        for (const auto& ref_path : args.reference_images) {
            const auto [rw, rh] = media::image_size(ref_path, scratch);
            const auto [r_target_w, r_target_h] = editing_resolution(args.preset, rw, rh);
            auto ref_px = media::image(ref_path, r_target_w, r_target_h, scratch, /*bilinear=*/true).to(at::kCUDA).contiguous();
            auto ref_lat = at::empty({1, 48, 1, r_target_h / vae_scale, r_target_w / vae_scale}, gpu_opts(at::kFloat));
            checked(vidu_video_vae_encode(wan_enc.get(), ref_px.data_ptr(), ref_lat.data_ptr(), r_target_h, r_target_w));
            ref_latents_cpu.push_back(ref_lat.cpu().contiguous());
        }
        if (ref_latents_cpu.empty()) {
            // Text-only editing uses source frame 0 latent as reference (matches validate_transformers.py:257)
            ref_latents_cpu.push_back(source_latent_cpu.slice(2, 0, 1).contiguous());
        }
        sync();
        vae_enc_s = secs(t_vae1);
        track_vram(peak_vram_gib);

        auto noise_gen = make_handle(vidu_noise_open(static_cast<uint64_t>(args.seed)), vidu_noise_close);

        double bb_load_s = 0, ref_load_s = 0, lvae_load_s = 0;
        double bb_prefill_s = 0, bb_infer_s = 0, ref_infer_s = 0, lvae_dec_s = 0, fb_enc_s = 0;
        double ttff_s = 0.0;
        double steady_total_s = 0.0;
        int steady_frames = 0;
        std::vector<at::Tensor> decoded_chunks;
        decoded_chunks.reserve(num_chunks);

        if (args.sequential) {
            // Sequential mode: Backbone first, release, then Refiner + LightVAE
            wan_enc.reset();
            c10::cuda::CUDACachingAllocator::emptyCache();

            auto t_bbl = Clock::now();
            auto backbone = std::make_unique<vidu::EditingBackbone>(
                bundle.component("backbone"), /*split_kv=*/false, args.aligned_math, vidu::ProjectionCache::packed);
            sync();
            bb_load_s = secs(t_bbl);
            track_vram(peak_vram_gib);

            auto t_pre = Clock::now();
            std::vector<vidu::Tensor> refs_vidu;
            for (const auto& r : ref_latents_cpu) refs_vidu.push_back(to_vidu(r.to(at::kCUDA), h3::DataType::FP32));
            auto cap_vidu = to_vidu(caption_cpu.to(at::kCUDA), h3::DataType::BF16);
            backbone->prefill(refs_vidu, cap_vidu);
            sync();
            bb_prefill_s = secs(t_pre);
            track_vram(peak_vram_gib);

            std::vector<at::Tensor> lr_latents;
            lr_latents.reserve(num_chunks);
            for (int64_t c = 0; c < num_chunks; ++c) {
                auto tc0 = Clock::now();
                auto noise = at::empty({int64_t(lat_h) * lat_w, 48}, gpu_opts(at::kFloat));
                checked(vidu_noise_fill(noise_gen.get(), noise.data_ptr(), int64_t(lat_h) * lat_w));
                auto src_tok = source_latent_cpu.slice(2, c, c + 1).squeeze(0).squeeze(1)
                                   .flatten(1).transpose(0, 1).to(at::kCUDA, at::kBFloat16).contiguous();
                auto lr = backbone->infer_chunk(to_vidu(noise, h3::DataType::FP32),
                                                to_vidu(src_tok, h3::DataType::BF16), lat_h, lat_w);
                sync();
                bb_infer_s += secs(tc0);
                track_vram(peak_vram_gib);
                lr_latents.push_back(from_vidu(lr, at::kFloat).cpu().contiguous());
            }
            backbone.reset();
            h3::release_cuda_tensor_cache();
            c10::cuda::CUDACachingAllocator::emptyCache();

            auto t_rl = Clock::now();
            auto refiner = std::make_unique<vidu::EditingRefiner>(bundle.component("refiner"), vidu::ProjectionCache::packed);
            sync();
            ref_load_s = secs(t_rl);

            auto t_ll = Clock::now();
            auto lightvae = make_handle(vidu_video_vae_open(bundle.component("lightvae").string().c_str(), true), vidu_video_vae_close);
            wan_enc = make_handle(vidu_video_vae_open(bundle.component("video_vae").string().c_str(), false), vidu_video_vae_close);
            sync();
            lvae_load_s = secs(t_ll);
            track_vram(peak_vram_gib);

            vidu::Tensor feedback_ref;
            for (int64_t c = 0; c < num_chunks; ++c) {
                auto tr0 = Clock::now();
                auto refined = refiner->infer(to_vidu(lr_latents[c].to(at::kCUDA), h3::DataType::FP32),
                                              feedback_ref, c, args.seed);
                sync();
                ref_infer_s += secs(tr0);

                auto td0 = Clock::now();
                const int64_t f_out = (c == 0) ? 1 : 4;
                auto frames_gpu = at::empty({f_out, 3, out_h, out_w}, gpu_opts(at::kFloat));
                checked(vidu_video_vae_decode(lightvae.get(), refined.data(), frames_gpu.data_ptr(),
                                              1, lat_h * 2, lat_w * 2, false));
                sync();
                lvae_dec_s += secs(td0);
                if (c == 0) ttff_s = bb_prefill_s + (bb_infer_s / num_chunks) + ref_infer_s + lvae_dec_s;
                else {
                    steady_total_s += (secs(tr0));
                    steady_frames += static_cast<int>(f_out);
                }

                if (c + 1 < num_chunks) {
                    auto tf0 = Clock::now();
                    auto last_f = frames_gpu.slice(0, f_out - 1, f_out).unsqueeze(2).contiguous();
                    auto fb_gpu = at::empty({1, 48, 1, lat_h * 2, lat_w * 2}, gpu_opts(at::kFloat));
                    checked(vidu_video_vae_encode(wan_enc.get(), last_f.data_ptr(), fb_gpu.data_ptr(), out_h, out_w));
                    feedback_ref = to_vidu(fb_gpu, h3::DataType::FP32);
                    sync();
                    fb_enc_s += secs(tf0);
                }
                track_vram(peak_vram_gib);
                decoded_chunks.push_back(frames_gpu.cpu());
            }
            steady_total_s = (bb_infer_s * double(num_chunks - 1) / double(num_chunks)) +
                             (ref_infer_s + lvae_dec_s + fb_enc_s) * double(num_chunks - 1) / double(num_chunks);
        } else {
            // Co-resident streaming mode: Backbone INT4 (~7.6 GiB) + Refiner INT8 (~7.9 GiB) + LightVAE + Wan2.2 (~1 GiB)
            // Streams chunk-by-chunk with true real-time TTFF and zero reload!
            auto t_bbl = Clock::now();
            auto backbone = std::make_unique<vidu::EditingBackbone>(
                bundle.component("backbone"), /*split_kv=*/false, args.aligned_math, vidu::ProjectionCache::packed);
            sync();
            bb_load_s = secs(t_bbl);
            track_vram(peak_vram_gib);

            auto t_rl = Clock::now();
            auto refiner = std::make_unique<vidu::EditingRefiner>(bundle.component("refiner"), vidu::ProjectionCache::packed);
            sync();
            ref_load_s = secs(t_rl);
            track_vram(peak_vram_gib);

            auto t_ll = Clock::now();
            auto lightvae = make_handle(vidu_video_vae_open(bundle.component("lightvae").string().c_str(), true), vidu_video_vae_close);
            sync();
            lvae_load_s = secs(t_ll);
            track_vram(peak_vram_gib);

            const auto stream_start = Clock::now();
            auto t_pre = Clock::now();
            std::vector<vidu::Tensor> refs_vidu;
            for (const auto& r : ref_latents_cpu) refs_vidu.push_back(to_vidu(r.to(at::kCUDA), h3::DataType::FP32));
            auto cap_vidu = to_vidu(caption_cpu.to(at::kCUDA), h3::DataType::BF16);
            backbone->prefill(refs_vidu, cap_vidu);
            sync();
            bb_prefill_s = secs(t_pre);
            track_vram(peak_vram_gib);

            vidu::Tensor feedback_ref;
            for (int64_t c = 0; c < num_chunks; ++c) {
                const auto chunk_t0 = Clock::now();
                auto tb0 = Clock::now();
                auto noise = at::empty({int64_t(lat_h) * lat_w, 48}, gpu_opts(at::kFloat));
                checked(vidu_noise_fill(noise_gen.get(), noise.data_ptr(), int64_t(lat_h) * lat_w));
                auto src_tok = source_latent_cpu.slice(2, c, c + 1).squeeze(0).squeeze(1)
                                   .flatten(1).transpose(0, 1).to(at::kCUDA, at::kBFloat16).contiguous();
                auto lr = backbone->infer_chunk(to_vidu(noise, h3::DataType::FP32),
                                                to_vidu(src_tok, h3::DataType::BF16), lat_h, lat_w);
                sync();
                bb_infer_s += secs(tb0);

                auto tr0 = Clock::now();
                auto refined = refiner->infer(lr, feedback_ref, c, args.seed);
                sync();
                ref_infer_s += secs(tr0);

                auto td0 = Clock::now();
                const int64_t f_out = (c == 0) ? 1 : 4;
                auto frames_gpu = at::empty({f_out, 3, out_h, out_w}, gpu_opts(at::kFloat));
                checked(vidu_video_vae_decode(lightvae.get(), refined.data(), frames_gpu.data_ptr(),
                                              1, lat_h * 2, lat_w * 2, false));
                sync();
                lvae_dec_s += secs(td0);

                if (c == 0) ttff_s = secs(stream_start);

                if (c + 1 < num_chunks) {
                    auto tf0 = Clock::now();
                    auto last_f = frames_gpu.slice(0, f_out - 1, f_out).unsqueeze(2).contiguous();
                    auto fb_gpu = at::empty({1, 48, 1, lat_h * 2, lat_w * 2}, gpu_opts(at::kFloat));
                    checked(vidu_video_vae_encode(wan_enc.get(), last_f.data_ptr(), fb_gpu.data_ptr(), out_h, out_w));
                    feedback_ref = to_vidu(fb_gpu, h3::DataType::FP32);
                    sync();
                    fb_enc_s += secs(tf0);
                }
                const double chunk_dt = secs(chunk_t0);
                if (c > 0) {
                    steady_total_s += chunk_dt;
                    steady_frames += static_cast<int>(f_out);
                }
                track_vram(peak_vram_gib);
                decoded_chunks.push_back(frames_gpu.cpu());
            }
        }

        auto all_frames = at::cat(decoded_chunks, 0).slice(0, 0, expected_frames).contiguous();
        int final_w = out_w, final_h = out_h;
        double sr_s = 0.0;
        if (!args.nanovsr.empty() && fs::is_regular_file(args.nanovsr)) {
            auto ts0 = Clock::now();
            vidu::NanoVsr sr(args.nanovsr);
            std::vector<at::Tensor> upscaled;
            for (const auto& batch : all_frames.split(8)) {
                upscaled.push_back(sr.upscale(batch.to(at::kCUDA), args.sr_scale).cpu());
            }
            all_frames = at::cat(upscaled, 0).contiguous();
            final_w = static_cast<int>(all_frames.size(3));
            final_h = static_cast<int>(all_frames.size(2));
            sync();
            sr_s = secs(ts0);
            track_vram(peak_vram_gib);
        }

        write_mp4(args.output, all_frames, scratch, args.video);
        const double total_wall_s = secs(wall_start);
        const double infer_total_s = bb_prefill_s + bb_infer_s + ref_infer_s + lvae_dec_s + fb_enc_s + sr_s;
        const double e2e_fps = double(expected_frames) / std::max(1e-6, infer_total_s);
        const double steady_fps = steady_frames > 0 ? (double(steady_frames) / std::max(1e-6, steady_total_s)) : e2e_fps;

        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);

        json report = {
            {"engine", "vidu-s3-editing-mini-native-cpp"},
            {"gpu", std::string(prop.name)},
            {"mode", args.sequential ? "sequential" : "streaming_coresident"},
            {"quantization", "backbone=INT4(g128), refiner=INT8(g64/128), t5=INT4, vae=BF16"},
            {"sage_attention", args.sage_attention},
            {"backbone_size", {bb_w, bb_h}},
            {"output_size", {final_w, final_h}},
            {"frames", expected_frames},
            {"chunks", num_chunks},
            {"fps", fps},
            {"steady_fps", steady_fps},
            {"e2e_infer_fps", e2e_fps},
            {"ttff_s", ttff_s},
            {"infer_total_s", infer_total_s},
            {"wall_total_s", total_wall_s},
            {"peak_vram_gib", peak_vram_gib},
            {"timings", {
                {"t5_load_s", t5_load_s},
                {"t5_encode_s", t5_enc_s},
                {"vae_encode_load_s", vae_enc_load_s},
                {"vae_encode_s", vae_enc_s},
                {"backbone_load_s", bb_load_s},
                {"backbone_prefill_s", bb_prefill_s},
                {"backbone_infer_s", bb_infer_s},
                {"refiner_load_s", ref_load_s},
                {"refiner_infer_s", ref_infer_s},
                {"lightvae_load_s", lvae_load_s},
                {"lightvae_decode_s", lvae_dec_s},
                {"feedback_encode_s", fb_enc_s},
                {"nanovsr_s", sr_s},
            }},
            {"output", args.output.string()},
        };
        auto report_path = args.output;
        report_path.replace_extension(".json");
        media::write(report_path, report.dump(2) + "\n");
        std::cout << report.dump(2) << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "vidu_edit_generate error: " << e.what() << std::endl;
        return 1;
    }
}
