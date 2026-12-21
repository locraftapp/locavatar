#include "wan22_vae.h"
#include "wearact_dit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace wearact;

namespace {

std::string win_quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}

std::string resolve_ffmpeg_exe() {
    if (const char* env = std::getenv("FFMPEG_PATH")) {
        if (*env && std::filesystem::exists(env)) return std::string(env);
    }
#ifdef _WIN32
    if (std::filesystem::exists("C:\\ffmpeg\\bin\\ffmpeg.exe")) {
        return "C:\\ffmpeg\\bin\\ffmpeg.exe";
    }
#endif
    return "ffmpeg";
}

FILE* open_pipe_read(const std::string& cmd) {
#ifdef _WIN32
    std::string wrapped = "\"" + cmd + "\"";
    return _popen(wrapped.c_str(), "rb");
#else
    return popen(cmd.c_str(), "r");
#endif
}

FILE* open_pipe_write(const std::string& cmd) {
#ifdef _WIN32
    std::string wrapped = "\"" + cmd + "\"";
    return _popen(wrapped.c_str(), "wb");
#else
    return popen(cmd.c_str(), "w");
#endif
}

int close_pipe(FILE* p) {
#ifdef _WIN32
    return _pclose(p);
#else
    return pclose(p);
#endif
}

std::vector<uint8_t> read_rgb_via_ffmpeg(
    const std::string& path, int W, int H, int max_frames, bool pad_mode, int& out_frames) {
    std::string vf = pad_mode
        ? ("scale=" + std::to_string(W) + ":" + std::to_string(H) +
           ":force_original_aspect_ratio=decrease,pad=" + std::to_string(W) + ":" + std::to_string(H) +
           ":(ow-iw)/2:(oh-ih)/2:black")
        : ("scale=" + std::to_string(W) + ":" + std::to_string(H) +
           ":force_original_aspect_ratio=increase,crop=" + std::to_string(W) + ":" + std::to_string(H));
    std::string cmd = win_quote(resolve_ffmpeg_exe()) + " -v error -i " + win_quote(path) + " -vf " + win_quote(vf);
    if (max_frames > 0) cmd += " -frames:v " + std::to_string(max_frames);
    cmd += " -f rawvideo -pix_fmt rgb24 -";

    FILE* pipe = open_pipe_read(cmd);
    if (!pipe) throw std::runtime_error("Failed to run ffmpeg for input: " + path);
    const size_t frame_bytes = static_cast<size_t>(W) * H * 3;
    std::vector<uint8_t> data;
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
        data.insert(data.end(), chunk.begin(), chunk.end());
        out_frames++;
        if (max_frames > 0 && out_frames >= max_frames) break;
    }
    close_pipe(pipe);
    if (out_frames == 0) throw std::runtime_error("ffmpeg returned 0 frames for: " + path);
    return data;
}

void write_mp4_via_ffmpeg(const std::string& path, const uint8_t* rgb, int num_frames, int W, int H, double fps) {
    std::string cmd = win_quote(resolve_ffmpeg_exe()) + " -y -v error -f rawvideo -pix_fmt rgb24 -s " +
                      std::to_string(W) + "x" + std::to_string(H) +
                      " -r " + std::to_string(fps) +
                      " -i - -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart " + win_quote(path);
    FILE* pipe = open_pipe_write(cmd);
    if (!pipe) throw std::runtime_error("Failed to run ffmpeg for output: " + path);
    const size_t total = static_cast<size_t>(num_frames) * W * H * 3;
    size_t written = std::fwrite(rgb, 1, total, pipe);
    int rc = close_pipe(pipe);
    if (written != total || rc != 0) {
        throw std::runtime_error("ffmpeg write failed for: " + path);
    }
}

void fill_normal_bf16(std::mt19937& rng, std::vector<bf16_t>& host_buf) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto& v : host_buf) v = f32_to_bf16(dist(rng));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string dit_ckpt, vae_enc, vae_dec, cond_path, input_video, ref_image, out_mp4;
        int width = 480, height = 832, max_frames = 125, seed = 42, warmup_runs = 0;
        double fps = 22.0;
        bool async_overlap = false;  // Safe default on Windows WDDM APU (avoids shared CU contention)

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto need = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("Missing arg for ") + flag);
                return argv[++i];
            };
            if (a == "--dit") dit_ckpt = need("--dit");
            else if (a == "--vae-enc") vae_enc = need("--vae-enc");
            else if (a == "--vae-dec") vae_dec = need("--vae-dec");
            else if (a == "--cond") cond_path = need("--cond");
            else if (a == "--input-video") input_video = need("--input-video");
            else if (a == "--ref-image") ref_image = need("--ref-image");
            else if (a == "--out-mp4") out_mp4 = need("--out-mp4");
            else if (a == "--width") width = std::stoi(need("--width"));
            else if (a == "--height") height = std::stoi(need("--height"));
            else if (a == "--max-frames") max_frames = std::stoi(need("--max-frames"));
            else if (a == "--fps") fps = std::stod(need("--fps"));
            else if (a == "--seed") seed = std::stoi(need("--seed"));
            else if (a == "--warmup") warmup_runs = std::stoi(need("--warmup"));
            else if (a == "--overlap") async_overlap = true;
            else if (a == "--no-overlap") async_overlap = false;
            else if (a == "--no-cuda-graph" || a == "--cuda-graph") { /* ignored on HIP */ }
            else {
                std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
                return 2;
            }
        }

        if (dit_ckpt.empty() || vae_enc.empty() || vae_dec.empty() ||
            input_video.empty() || ref_image.empty()) {
            std::fprintf(stderr,
                "Usage: %s --dit <fp8.safetensors> --vae-enc <enc.safetensors> --vae-dec <lightvae.safetensors>\n"
                "          [--cond <prompt_embeds.safetensors>] --input-video <in.mp4> --ref-image <ref.png>\n"
                "          [--out-mp4 <out.mp4>] [--width 480] [--height 832] [--max-frames 125] [--fps 22]\n",
                argv[0]);
            return 2;
        }

        // Auto-discover default_cond.safetensors next to --dit if --cond not provided.
        if (cond_path.empty()) {
            std::filesystem::path candidate = std::filesystem::path(dit_ckpt).parent_path() / "default_cond.safetensors";
            if (std::filesystem::exists(candidate)) {
                cond_path = candidate.string();
            }
        }

        auto t_load0 = std::chrono::steady_clock::now();
        WearActDiT dit;
        dit.load_fp8_safetensors(dit_ckpt);
        Wan22Vae vae;
        vae.load(vae_enc, vae_dec);

        bf16_t* d_prompt = nullptr;
        if (!cond_path.empty()) {
            SafetensorsFile cond_sf;
            if (!cond_sf.open(cond_path)) throw std::runtime_error("Cannot open cond safetensors: " + cond_path);
            d_prompt = static_cast<bf16_t*>(cond_sf.upload_hip("prompt_embeds", DType::BF16));
        } else {
            const size_t prompt_bytes = static_cast<size_t>(dit.config().text_len) * dit.config().text_dim * sizeof(bf16_t);
            hip_check(hipMalloc(&d_prompt, prompt_bytes), "alloc null prompt_embeds");
            hip_check(hipMemset(d_prompt, 0, prompt_bytes), "zero prompt_embeds");
            std::fprintf(stderr, "[WARN] --cond not provided and default_cond.safetensors not found; using zero prompt embeds.\n");
        }

        int n_vid = 0, n_ref_f = 0;
        auto vid_rgb = read_rgb_via_ffmpeg(input_video, width, height, max_frames, false, n_vid);
        auto ref_rgb = read_rgb_via_ffmpeg(ref_image, width, height, 1, true, n_ref_f);

        const int lat_h = height / 16;
        const int lat_w = width / 16;
        const int block = 2;
        const int orig_count = n_vid;

        const int pad_needed = (orig_count <= 5) ? (5 - orig_count) : ((8 - ((orig_count - 5) % 8)) % 8);
        const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
        for (int p = 0; p < pad_needed; ++p) {
            vid_rgb.insert(vid_rgb.end(), vid_rgb.end() - frame_bytes, vid_rgb.end());
        }
        const int total_pix = orig_count + pad_needed;
        const int total_chunks = 1 + (total_pix - 5) / 8;

        hipStream_t dit_stream = nullptr, vae_stream = nullptr;
        hip_check(hipStreamCreateWithFlags(&dit_stream, hipStreamNonBlocking), "create dit_stream");
        hip_check(hipStreamCreateWithFlags(&vae_stream, hipStreamNonBlocking), "create vae_stream");

        dit.prepare(lat_h, lat_w, 1, dit_stream);
        dit.set_prompt_embeds(d_prompt, dit_stream);
        hip_check(hipDeviceSynchronize(), "sync after prepare");
        auto t_load1 = std::chrono::steady_clock::now();
        const double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();
        std::printf("[LOAD] %.2fs | vram_used=%.2f GiB | video=%dx%d (%d frames -> %d chunks) | cond=%s\n",
                    load_s, query_dxgi_vram_used_gib(), width, height, orig_count, total_chunks,
                    cond_path.empty() ? "zero" : cond_path.c_str());
        std::fflush(stdout);

        const size_t lat_elems = static_cast<size_t>(block) * 48 * lat_h * lat_w;
        uint8_t* d_ref_pix = nullptr;
        uint8_t* d_enc_pix = nullptr;
        uint8_t* d_dec_pix = nullptr;
        bf16_t* d_ref_lat = nullptr;
        bf16_t* d_src_lat[2] = {nullptr, nullptr};
        bf16_t* d_clean_lat[2] = {nullptr, nullptr};
        bf16_t* d_x = nullptr;
        bf16_t* d_noise = nullptr;

        hip_check(hipMalloc(&d_ref_pix, frame_bytes), "d_ref_pix");
        hip_check(hipMalloc(&d_enc_pix, 8 * frame_bytes), "d_enc_pix");
        hip_check(hipMalloc(&d_dec_pix, 8 * frame_bytes), "d_dec_pix");
        hip_check(hipMalloc(&d_ref_lat, static_cast<size_t>(48) * lat_h * lat_w * sizeof(bf16_t)), "d_ref_lat");
        for (int s = 0; s < 2; ++s) {
            hip_check(hipMalloc(&d_src_lat[s], lat_elems * sizeof(bf16_t)), "d_src_lat");
            hip_check(hipMalloc(&d_clean_lat[s], lat_elems * sizeof(bf16_t)), "d_clean_lat");
        }
        hip_check(hipMalloc(&d_x, lat_elems * sizeof(bf16_t)), "d_x");
        hip_check(hipMalloc(&d_noise, lat_elems * sizeof(bf16_t)), "d_noise");
        hip_check(hipMemcpy(d_ref_pix, ref_rgb.data(), frame_bytes, hipMemcpyHostToDevice), "H2D ref_pix");
        hip_check(hipDeviceSynchronize(), "sync after ref_pix H2D");

        std::mt19937 rng(seed);
        std::vector<std::vector<bf16_t>> noise_pool(total_chunks * 4, std::vector<bf16_t>(lat_elems));
        for (auto& nv : noise_pool) fill_normal_bf16(rng, nv);

        uint8_t* h_pinned_in = nullptr;
        uint8_t* h_pinned_out = nullptr;
        hip_check(hipHostMalloc(&h_pinned_in, 8 * frame_bytes), "h_pinned_in");
        hip_check(hipHostMalloc(&h_pinned_out, 8 * frame_bytes), "h_pinned_out");

        std::vector<uint8_t> out_rgb(static_cast<size_t>(orig_count) * frame_bytes);

        struct ChunkStat { int ci, frames; double enc_ms, dit_ms, dec_ms, wall_ms; };

        auto run_stream = [&](int n_chunks, std::vector<ChunkStat>& stats, double& total_s) {
            stats.clear();
            vae.clear_all_caches();
            dit.reset_kv_cache();

            vae.encode_u8_to_latent(d_ref_pix, 1, height, width, true, false, d_ref_lat, dit_stream);
            dit.commit_reference(d_ref_lat, dit_stream);
            vae.clear_all_caches();
            hip_check(hipDeviceSynchronize(), "sync after ref");

            const auto steps_first = dit.schedule(true);
            const auto steps_steady = dit.schedule(false);

            auto run_dit_chunk = [&](int ci, const bf16_t* src_lat, bf16_t* clean_out) {
                const auto& steps = (ci == 0) ? steps_first : steps_steady;
                const int sf = 1 + ci * block;
                hipMemcpyAsync(d_x, noise_pool[ci * 4].data(), lat_elems * sizeof(bf16_t), hipMemcpyHostToDevice, dit_stream);
                for (size_t si = 0; si < steps.size(); ++si) {
                    dit.denoise_step(d_x, src_lat, steps[si], sf, static_cast<int>(si), clean_out, false, dit_stream);
                    if (si + 1 < steps.size()) {
                        hipMemcpyAsync(d_noise, noise_pool[ci * 4 + 1 + si].data(), lat_elems * sizeof(bf16_t), hipMemcpyHostToDevice, dit_stream);
                        launch_add_noise(clean_out, d_noise, d_x, dit.sigma_for_timestep(steps[si + 1]), static_cast<int64_t>(lat_elems), dit_stream);
                    }
                }
                dit.commit_chunk(clean_out, sf, false, dit_stream);
            };

            auto t0_all = std::chrono::steady_clock::now();
            int cursor = 0;
            for (int ci = 0; ci < n_chunks; ++ci) {
                const bool is_first = (ci == 0);
                const int n_pix = is_first ? 5 : 8;
                const int valid_n = std::min(n_pix, std::max(0, orig_count - cursor));

                hipDeviceSynchronize();
                auto t0 = std::chrono::steady_clock::now();
                std::memcpy(h_pinned_in, vid_rgb.data() + static_cast<size_t>(cursor) * frame_bytes, n_pix * frame_bytes);
                hipMemcpyAsync(d_enc_pix, h_pinned_in, n_pix * frame_bytes, hipMemcpyHostToDevice, vae_stream);
                vae.encode_u8_to_latent(d_enc_pix, n_pix, height, width, is_first, true, d_src_lat[0], vae_stream);
                hipStreamSynchronize(vae_stream);
                auto t1 = std::chrono::steady_clock::now();

                run_dit_chunk(ci, d_src_lat[0], d_clean_lat[0]);
                hipStreamSynchronize(dit_stream);
                auto t2 = std::chrono::steady_clock::now();

                vae.decode_latent_to_u8(d_clean_lat[0], block, lat_h, lat_w, is_first, d_dec_pix, height, width, vae_stream);
                hipMemcpyAsync(h_pinned_out, d_dec_pix, valid_n * frame_bytes, hipMemcpyDeviceToHost, vae_stream);
                hipStreamSynchronize(vae_stream);
                std::memcpy(out_rgb.data() + static_cast<size_t>(cursor) * frame_bytes, h_pinned_out, valid_n * frame_bytes);
                auto t3 = std::chrono::steady_clock::now();

                stats.push_back({
                    ci, valid_n,
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    std::chrono::duration<double, std::milli>(t2 - t1).count(),
                    std::chrono::duration<double, std::milli>(t3 - t2).count(),
                    std::chrono::duration<double, std::milli>(t3 - t0).count(),
                });
                cursor += n_pix;
            }
            hipDeviceSynchronize();
            total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count();
        };

        std::vector<ChunkStat> stats;
        double dummy_s = 0.0;
        if (warmup_runs > 0) {
            auto tw0 = std::chrono::steady_clock::now();
            for (int w = 0; w < warmup_runs; ++w) {
                run_stream(std::min(total_chunks, 2), stats, dummy_s);
            }
            auto tw1 = std::chrono::steady_clock::now();
            std::printf("[WARMUP] %.2fs\n", std::chrono::duration<double>(tw1 - tw0).count());
        }

        double total_s = 0.0;
        run_stream(total_chunks, stats, total_s);
        const double peak_vram_gib = query_dxgi_vram_used_gib();

        for (size_t i = 0; i < stats.size(); ++i) {
            if (i < 4 || i + 2 >= stats.size()) {
                const auto& c = stats[i];
                std::printf("  chunk %02d (%df): enc=%.1fms dit=%.1fms dec=%.1fms wall=%.1fms (%.2f fps)\n",
                            c.ci, c.frames, c.enc_ms, c.dit_ms, c.dec_ms, c.wall_ms,
                            c.frames * 1000.0 / std::max(c.wall_ms, 1e-6));
            }
        }

        const size_t s_begin = (stats.size() > 1) ? 1 : 0;
        int steady_frames = 0;
        double steady_ms = 0.0;
        for (size_t i = s_begin; i < stats.size(); ++i) {
            steady_frames += stats[i].frames;
            steady_ms += stats[i].wall_ms;
        }
        const double steady_fps = steady_frames * 1000.0 / std::max(steady_ms, 1e-6);
        const double e2e_fps = orig_count / std::max(total_s, 1e-6);

        if (!out_mp4.empty()) {
            write_mp4_via_ffmpeg(out_mp4, out_rgb.data(), orig_count, width, height, fps);
        }

        hipDeviceProp_t prop{};
        hipGetDeviceProperties(&prop, 0);
        std::printf("\n=== NATIVE C++/HIP SUMMARY ===\n{\n"
                    "  \"gpu\": \"%s\",\n"
                    "  \"engine\": \"pure_cpp_hip_fp8_wmma\",\n"
                    "  \"async_overlap\": %s,\n"
                    "  \"frames\": %d,\n"
                    "  \"total_s\": %.3f,\n"
                    "  \"e2e_fps\": %.2f,\n"
                    "  \"steady_fps\": %.2f,\n"
                    "  \"mean_steady_ms\": %.1f,\n"
                    "  \"vram_used_gib\": %.2f\n"
                    "}\n",
                    prop.name,
                    async_overlap ? "true" : "false",
                    orig_count, total_s, e2e_fps, steady_fps,
                    steady_ms / std::max<size_t>(1, stats.size() - s_begin),
                    peak_vram_gib);

        hipHostFree(h_pinned_in);
        hipHostFree(h_pinned_out);
        hipFree(d_ref_pix);
        hipFree(d_enc_pix);
        hipFree(d_dec_pix);
        hipFree(d_ref_lat);
        hipFree(d_src_lat[0]);
        hipFree(d_src_lat[1]);
        hipFree(d_clean_lat[0]);
        hipFree(d_clean_lat[1]);
        hipFree(d_x);
        hipFree(d_noise);
        hipFree(d_prompt);
        hipStreamDestroy(dit_stream);
        hipStreamDestroy(vae_stream);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ERROR] %s\n", e.what());
        return 1;
    }
}
