#include "loxi_dit.h"
#include "safetensors.h"
#include "wan21_vae.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace loxi;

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

void fill_normal_bf16(std::mt19937& rng, std::vector<bf16_t>& dst) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto& v : dst) v = f32_to_bf16(dist(rng));
}

std::vector<uint8_t> decode_video_via_ffmpeg(const std::string& path, int W, int H, int max_frames, int& out_count) {
    std::string vf = "scale=" + std::to_string(W) + ":" + std::to_string(H) +
                     ":force_original_aspect_ratio=increase:flags=bicubic,crop=" +
                     std::to_string(W) + ":" + std::to_string(H);
    std::string cmd = win_quote(resolve_ffmpeg_exe()) + " -v error -i " + win_quote(path) + " -vf " + win_quote(vf) +
                      " -f rawvideo -pix_fmt rgb24";
    if (max_frames > 0) cmd += " -frames:v " + std::to_string(max_frames);
    cmd += " -";
    FILE* fp = open_pipe_read(cmd);
    if (!fp) throw std::runtime_error("popen ffmpeg failed for " + path);
    const size_t frame_bytes = static_cast<size_t>(W) * H * 3;
    std::vector<uint8_t> buf;
    std::vector<uint8_t> tmp(frame_bytes);
    out_count = 0;
    while (true) {
        size_t got = 0;
        while (got < frame_bytes) {
            size_t r = std::fread(tmp.data() + got, 1, frame_bytes - got, fp);
            if (r == 0) break;
            got += r;
        }
        if (got < frame_bytes) break;
        buf.insert(buf.end(), tmp.begin(), tmp.end());
        out_count++;
    }
    close_pipe(fp);
    if (out_count == 0) throw std::runtime_error("ffmpeg decoded 0 frames from " + path);
    return buf;
}

std::vector<uint8_t> decode_ref_image_pad_via_ffmpeg(const std::string& path, int W, int H) {
    std::string vf = "scale=" + std::to_string(W) + ":" + std::to_string(H) +
                     ":force_original_aspect_ratio=decrease:flags=bicubic,pad=" +
                     std::to_string(W) + ":" + std::to_string(H) + ":(ow-iw)/2:(oh-ih)/2:color=white";
    std::string cmd = win_quote(resolve_ffmpeg_exe()) + " -v error -i " + win_quote(path) + " -vf " + win_quote(vf) +
                      " -frames:v 1 -f rawvideo -pix_fmt rgb24 -";
    FILE* fp = open_pipe_read(cmd);
    if (!fp) throw std::runtime_error("popen ffmpeg ref failed for " + path);
    const size_t frame_bytes = static_cast<size_t>(W) * H * 3;
    std::vector<uint8_t> buf(frame_bytes);
    size_t got = 0;
    while (got < frame_bytes) {
        size_t r = std::fread(buf.data() + got, 1, frame_bytes - got, fp);
        if (r == 0) break;
        got += r;
    }
    close_pipe(fp);
    if (got < frame_bytes) throw std::runtime_error("ffmpeg failed reading ref image " + path);
    return buf;
}

void write_mp4_via_ffmpeg(const std::string& path, const uint8_t* rgb, int num_frames, int W, int H, double fps) {
    std::string cmd = win_quote(resolve_ffmpeg_exe()) + " -y -v error -f rawvideo -pix_fmt rgb24 -s " +
                      std::to_string(W) + "x" + std::to_string(H) +
                      " -r " + std::to_string(fps) +
                      " -i - -c:v libx264 -crf 18 -preset fast -pix_fmt yuv420p -movflags +faststart " +
                      win_quote(path);
    FILE* fp = open_pipe_write(cmd);
    if (!fp) throw std::runtime_error("popen ffmpeg writer failed for " + path);
    const size_t total = static_cast<size_t>(num_frames) * W * H * 3;
    size_t written = std::fwrite(rgb, 1, total, fp);
    int rc = close_pipe(fp);
    if (written != total || rc != 0) throw std::runtime_error("ffmpeg write failed for " + path);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string high_ckpt, low_ckpt, vae_enc_ckpt, vae_dec_ckpt, input_video, ref_image, out_mp4, active_segments_arg;
        int width = 480, height = 832, out_width = 0, out_height = 0, max_frames = 125, seed = 43, warmup_runs = 0;
        float cas_strength = -1.0f;
        double fps = 24.0;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto need = [&](const char* f) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("Missing arg for ") + f);
                return argv[++i];
            };
            if (a == "--high") high_ckpt = need("--high");
            else if (a == "--low") low_ckpt = need("--low");
            else if (a == "--vae") { vae_enc_ckpt = vae_dec_ckpt = need("--vae"); }
            else if (a == "--vae-enc") vae_enc_ckpt = need("--vae-enc");
            else if (a == "--vae-dec") vae_dec_ckpt = need("--vae-dec");
            else if (a == "--input-video") input_video = need("--input-video");
            else if (a == "--ref-image") ref_image = need("--ref-image");
            else if (a == "--out-mp4") out_mp4 = need("--out-mp4");
            else if (a == "--width") width = std::stoi(need("--width"));
            else if (a == "--height") height = std::stoi(need("--height"));
            else if (a == "--out-width") out_width = std::stoi(need("--out-width"));
            else if (a == "--out-height") out_height = std::stoi(need("--out-height"));
            else if (a == "--cas") cas_strength = std::stof(need("--cas"));
            else if (a == "--max-frames") max_frames = std::stoi(need("--max-frames"));
            else if (a == "--fps") fps = std::stod(need("--fps"));
            else if (a == "--seed") seed = std::stoi(need("--seed"));
            else if (a == "--warmup") warmup_runs = std::stoi(need("--warmup"));
            else if (a == "--no-overlap" || a == "--no-sage" || a == "--no-graph") { /* ignored on HIP */ }
            else if (a == "--active-segments") active_segments_arg = need("--active-segments");
            else {
                std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
                return 2;
            }
        }
        if (out_width <= 0) out_width = width;
        if (out_height <= 0) out_height = height;
        const bool need_post = (out_width != width || out_height != height || cas_strength > 1e-4f);
        if (cas_strength < 0.0f) {
            cas_strength = (out_width != width || out_height != height) ? 0.38f : 0.0f;
        }

        if (high_ckpt.empty() || low_ckpt.empty() || vae_enc_ckpt.empty() || vae_dec_ckpt.empty() ||
            input_video.empty() || ref_image.empty()) {
            std::fprintf(stderr, "Usage: loxi_native --high <fp8> --low <fp8> --vae <wan21_vae> --input-video <mp4> --ref-image <img.png> [--out-mp4 out.mp4]\n");
            return 2;
        }

        hipDeviceProp_t prop{};
        (void)hipGetDeviceProperties(&prop, 0);
        const int lat_h = height / 8, lat_w = width / 8;

        auto t_load0 = std::chrono::steady_clock::now();
        hipStream_t dit_stream = nullptr, vae_stream = nullptr;
        hip_check(hipStreamCreateWithFlags(&dit_stream, hipStreamNonBlocking), "dit_stream");
        hip_check(hipStreamCreateWithFlags(&vae_stream, hipStreamNonBlocking), "vae_stream");

        LoxiDiT dit;
        dit.load(high_ckpt, low_ckpt, dit_stream);
        dit.prepare(lat_h, lat_w, dit_stream);

        Wan21Vae vae;
        vae.load(vae_enc_ckpt, vae_dec_ckpt);

        int orig_count = 0;
        std::vector<uint8_t> vid_rgb = decode_video_via_ffmpeg(input_video, width, height, max_frames, orig_count);
        std::vector<uint8_t> ref_rgb = decode_ref_image_pad_via_ffmpeg(ref_image, width, height);

        const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
        const size_t out_frame_bytes = static_cast<size_t>(out_width) * out_height * 3;
        const int total_lat = 1 + (orig_count - 1) / 4;
        const int total_chunks = std::max(1, total_lat - 1);
        const bool use_segments = !active_segments_arg.empty();
        const int out_pix_total = use_segments ? orig_count : (5 + (total_chunks - 1) * 4);

        // Pad vid_rgb if orig_count < 5
        while (static_cast<int>(vid_rgb.size() / frame_bytes) < 5) {
            vid_rgb.insert(vid_rgb.end(), vid_rgb.end() - frame_bytes, vid_rgb.end());
        }

        std::vector<std::pair<int, int>> active_segs;
        if (use_segments) {
            if (active_segments_arg != "none") {
                size_t pos = 0;
                while (pos < active_segments_arg.size()) {
                    size_t comma = active_segments_arg.find(',', pos);
                    std::string tok = (comma == std::string::npos) ? active_segments_arg.substr(pos)
                                                                   : active_segments_arg.substr(pos, comma - pos);
                    size_t colon = tok.find(':');
                    if (colon != std::string::npos) {
                        int s = std::clamp(std::stoi(tok.substr(0, colon)), 0, std::max(0, orig_count - 1));
                        int e = std::clamp(std::stoi(tok.substr(colon + 1)), s, std::max(0, orig_count - 1));
                        active_segs.emplace_back(s, e);
                    }
                    if (comma == std::string::npos) break;
                    pos = comma + 1;
                }
            }
        } else {
            active_segs.emplace_back(0, out_pix_total - 1);
        }

        int max_seg_chunks = total_chunks;
        for (const auto& seg : active_segs) {
            const int L = seg.second - seg.first + 1;
            const int L_pad = std::max(5, L + ((4 - ((L - 1) % 4)) % 4));
            max_seg_chunks = std::max(max_seg_chunks, (L_pad - 1) / 4);
        }

        hip_check(hipDeviceSynchronize(), "sync after load");
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::printf("[LOAD] %.2fs | vram_used=%.2f GiB | video=%dx%d->%dx%d (cas=%.2f) (%d frames -> %d chunks) | vae_dim=(%d,%d)\n",
                    load_s, query_dxgi_vram_used_gib(),
                    width, height, out_width, out_height, cas_strength,
                    orig_count, total_chunks, vae.enc_base_dim(), vae.dec_base_dim());
        std::fflush(stdout);

        const size_t one_lat_elems = static_cast<size_t>(16) * lat_h * lat_w;
        uint8_t *d_ref_pix = nullptr, *d_enc_pix = nullptr, *d_dec_pix = nullptr;
        uint8_t *d_post_tmp = nullptr, *d_post_out = nullptr;
        bf16_t *d_ref_lat = nullptr;
        bf16_t *d_cond_lat = nullptr, *d_clean_lat = nullptr;
        bf16_t *d_cond_tmp0 = nullptr, *d_cond_tmp1 = nullptr;

        hip_check(hipMalloc(&d_ref_pix, frame_bytes), "d_ref_pix");
        hip_check(hipMalloc(&d_enc_pix, 4 * frame_bytes), "d_enc_pix");
        hip_check(hipMalloc(&d_dec_pix, 5 * frame_bytes), "d_dec_pix");
        if (need_post) {
            hip_check(hipMalloc(&d_post_tmp, 5 * out_frame_bytes), "d_post_tmp");
            hip_check(hipMalloc(&d_post_out, 5 * out_frame_bytes), "d_post_out");
        }
        hip_check(hipMalloc(&d_ref_lat, one_lat_elems * sizeof(bf16_t)), "d_ref_lat");
        hip_check(hipMalloc(&d_cond_tmp0, one_lat_elems * sizeof(bf16_t)), "d_cond_tmp0");
        hip_check(hipMalloc(&d_cond_tmp1, one_lat_elems * sizeof(bf16_t)), "d_cond_tmp1");
        hip_check(hipMalloc(&d_cond_lat, 2 * one_lat_elems * sizeof(bf16_t)), "d_cond_lat");
        hip_check(hipMalloc(&d_clean_lat, 2 * one_lat_elems * sizeof(bf16_t)), "d_clean_lat");
        hip_check(hipMemcpy(d_ref_pix, ref_rgb.data(), frame_bytes, hipMemcpyHostToDevice), "H2D ref");

        std::mt19937 rng(seed);
        const size_t noise_total_elems = (static_cast<size_t>(2) + std::max(0, max_seg_chunks - 1)) * 5 * one_lat_elems;
        std::vector<bf16_t> h_noise_all(noise_total_elems);
        fill_normal_bf16(rng, h_noise_all);
        bf16_t* d_noise_all = nullptr;
        hip_check(hipMalloc(&d_noise_all, noise_total_elems * sizeof(bf16_t)), "d_noise_all");
        hip_check(hipMemcpy(d_noise_all, h_noise_all.data(), noise_total_elems * sizeof(bf16_t), hipMemcpyHostToDevice), "H2D noise");
        std::vector<bf16_t*> d_noise_chunk(max_seg_chunks);
        {
            size_t off = 0;
            for (int cid = 0; cid < max_seg_chunks; ++cid) {
                d_noise_chunk[cid] = d_noise_all + off;
                off += ((cid == 0) ? 2 : 1) * 5 * one_lat_elems;
            }
        }

        uint8_t* h_pinned_out = nullptr;
        hip_check(hipHostMalloc(&h_pinned_out, 5 * out_frame_bytes), "h_pinned_out");
        std::vector<uint8_t> out_rgb;
        if (use_segments) {
            if (out_width == width && out_height == height) {
                out_rgb.assign(vid_rgb.begin(), vid_rgb.begin() + static_cast<size_t>(out_pix_total) * out_frame_bytes);
            } else {
                int out_cnt = 0;
                out_rgb = decode_video_via_ffmpeg(input_video, out_width, out_height, orig_count, out_cnt);
                out_rgb.resize(static_cast<size_t>(out_pix_total) * out_frame_bytes);
            }
        } else {
            out_rgb.resize(static_cast<size_t>(out_pix_total) * out_frame_bytes);
        }

        auto encode_chunk_cond = [&](const uint8_t* src_base, int cid, bf16_t* dst_cond_cfhw, hipStream_t st) {
            const size_t hw = static_cast<size_t>(lat_h) * lat_w;
            if (cid == 0) {
                (void)hipMemcpyAsync(d_enc_pix, src_base, frame_bytes, hipMemcpyHostToDevice, st);
                vae.encode_u8_to_latent(d_enc_pix, 1, height, width, d_cond_tmp0, st);
                (void)hipMemcpyAsync(d_enc_pix, src_base + frame_bytes, 4 * frame_bytes, hipMemcpyHostToDevice, st);
                vae.encode_u8_to_latent(d_enc_pix, 4, height, width, d_cond_tmp1, st);
                (void)hipMemcpy2DAsync(dst_cond_cfhw, 2 * hw * sizeof(bf16_t),
                                       d_cond_tmp0, hw * sizeof(bf16_t), hw * sizeof(bf16_t), 16,
                                       hipMemcpyDeviceToDevice, st);
                (void)hipMemcpy2DAsync(dst_cond_cfhw + hw, 2 * hw * sizeof(bf16_t),
                                       d_cond_tmp1, hw * sizeof(bf16_t), hw * sizeof(bf16_t), 16,
                                       hipMemcpyDeviceToDevice, st);
            } else {
                const int pix_start = 1 + 4 * cid;
                (void)hipMemcpyAsync(d_enc_pix, src_base + static_cast<size_t>(pix_start) * frame_bytes,
                                     4 * frame_bytes, hipMemcpyHostToDevice, st);
                vae.encode_u8_to_latent(d_enc_pix, 4, height, width, dst_cond_cfhw, st);
            }
        };

        auto run_dit_chunk = [&](int cid, const bf16_t* cond_lat, bf16_t* clean_out) {
            const size_t elems = ((cid == 0) ? 2 : 1) * one_lat_elems;
            const bf16_t* base = d_noise_chunk[cid];
            const bf16_t* eps_ptrs[4] = {base + 1 * elems, base + 2 * elems, base + 3 * elems, base + 4 * elems};
            dit.run_chunk(cid, d_ref_lat, cond_lat, base, eps_ptrs, clean_out, dit_stream);
        };

        struct ChunkStat { int cid, frames; double enc_ms, dit_ms, dec_ms, wall_ms; };

        auto run_stream = [&](const uint8_t* src_base, uint8_t* dst_base, int keep_frames, int n_chunks,
                              std::vector<ChunkStat>& stats, double& total_s) {
            stats.clear();
            vae.clear_all_caches();
            dit.reset_kv_cache(dit_stream);
            vae.encode_u8_to_latent(d_ref_pix, 1, height, width, d_ref_lat, dit_stream);
            vae.clear_all_caches();
            hip_check(hipDeviceSynchronize(), "sync ref");

            auto copy_clamped = [&](int cur_pos, int got_f) {
                const int avail = std::max(0, keep_frames - cur_pos);
                const int ncopy = std::min(got_f, avail);
                if (ncopy > 0) {
                    std::memcpy(dst_base + static_cast<size_t>(cur_pos) * out_frame_bytes,
                                h_pinned_out, static_cast<size_t>(ncopy) * out_frame_bytes);
                }
            };

            auto t0_all = std::chrono::steady_clock::now();
            int cursor = 0;
            for (int cid = 0; cid < n_chunks; ++cid) {
                const int f = (cid == 0) ? 2 : 1;
                (void)hipDeviceSynchronize();
                auto t0 = std::chrono::steady_clock::now();
                encode_chunk_cond(src_base, cid, d_cond_lat, vae_stream);
                (void)hipStreamSynchronize(vae_stream);
                auto t1 = std::chrono::steady_clock::now();

                run_dit_chunk(cid, d_cond_lat, d_clean_lat);
                (void)hipStreamSynchronize(dit_stream);
                auto t2 = std::chrono::steady_clock::now();

                int got_f = vae.decode_latent_to_u8(d_clean_lat, f, lat_h, lat_w, d_dec_pix, vae_stream);
                const uint8_t* d_final_pix = d_dec_pix;
                if (need_post) {
                    vae21_bicubic_cas_u8(d_dec_pix, d_post_tmp, d_post_out, got_f, height, width, out_height, out_width, cas_strength, vae_stream);
                    d_final_pix = d_post_out;
                }
                (void)hipMemcpyAsync(h_pinned_out, d_final_pix, static_cast<size_t>(got_f) * out_frame_bytes, hipMemcpyDeviceToHost, vae_stream);
                (void)hipStreamSynchronize(vae_stream);
                copy_clamped(cursor, got_f);
                auto t3 = std::chrono::steady_clock::now();

                stats.push_back({cid, got_f,
                                 std::chrono::duration<double, std::milli>(t1 - t0).count(),
                                 std::chrono::duration<double, std::milli>(t2 - t1).count(),
                                 std::chrono::duration<double, std::milli>(t3 - t2).count(),
                                 std::chrono::duration<double, std::milli>(t3 - t0).count()});
                cursor += got_f;
            }
            (void)hipDeviceSynchronize();
            total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count();
        };

        std::vector<ChunkStat> stats;
        double dummy_s = 0.0;
        if (warmup_runs > 0 && !active_segs.empty()) {
            auto tw0 = std::chrono::steady_clock::now();
            for (int w = 0; w < warmup_runs; ++w) {
                std::vector<uint8_t> warm_dst(static_cast<size_t>(out_pix_total) * out_frame_bytes);
                run_stream(vid_rgb.data(), warm_dst.data(), out_pix_total, std::min(total_chunks, 2), stats, dummy_s);
            }
            std::printf("[WARMUP] %.2fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count());
        }

        double total_s = 0.0;
        stats.clear();
        if (!use_segments) {
            run_stream(vid_rgb.data(), out_rgb.data(), out_pix_total, total_chunks, stats, total_s);
        } else {
            for (const auto& seg : active_segs) {
                const int s = seg.first, e = seg.second;
                const int L = e - s + 1;
                const int L_pad = std::max(5, L + ((4 - ((L - 1) % 4)) % 4));
                const int seg_chunks = (L_pad - 1) / 4;
                std::vector<uint8_t> seg_in(static_cast<size_t>(L_pad) * frame_bytes);
                std::memcpy(seg_in.data(), vid_rgb.data() + static_cast<size_t>(s) * frame_bytes, static_cast<size_t>(L) * frame_bytes);
                for (int pf = L; pf < L_pad; ++pf) {
                    std::memcpy(seg_in.data() + static_cast<size_t>(pf) * frame_bytes,
                                vid_rgb.data() + static_cast<size_t>(e) * frame_bytes, frame_bytes);
                }
                std::vector<ChunkStat> seg_stats;
                double seg_s = 0.0;
                run_stream(seg_in.data(), out_rgb.data() + static_cast<size_t>(s) * out_frame_bytes, L, seg_chunks, seg_stats, seg_s);
                total_s += seg_s;
                stats.insert(stats.end(), seg_stats.begin(), seg_stats.end());
                std::printf("[GATE] active segment [%d..%d] (%d frames -> %d chunks) in %.3fs\n",
                            s, e, L, seg_chunks, seg_s);
            }
        }

        const double vram_gib = query_dxgi_vram_used_gib();
        double steady_ms = 0.0;
        int steady_frames = 0;
        for (size_t i = 0; i < stats.size(); ++i) {
            const auto& s = stats[i];
            if (i < 6 || i + 2 >= stats.size()) {
                std::printf("  chunk %02d (%df): enc=%.1fms dit=%.1fms dec=%.1fms wall=%.1fms (%.2f fps)\n",
                            s.cid, s.frames, s.enc_ms, s.dit_ms, s.dec_ms, s.wall_ms,
                            s.frames * 1000.0 / std::max(s.wall_ms, 1e-6));
            }
            if (s.cid >= 1) {
                steady_ms += s.wall_ms;
                steady_frames += s.frames;
            }
        }

        const double steady_fps = (steady_ms > 0.0) ? (steady_frames * 1000.0 / steady_ms) : 0.0;
        const double mean_steady_ms = (stats.size() > 1) ? (steady_ms / (stats.size() - 1)) : 0.0;
        const double e2e_fps = out_pix_total / std::max(total_s, 1e-6);

        if (!out_mp4.empty()) {
            write_mp4_via_ffmpeg(out_mp4, out_rgb.data(), out_pix_total, out_width, out_height, fps);
        }

        std::printf("\n=== LOXI-EDIT NATIVE C++/HIP SUMMARY ===\n");
        std::printf("{\n");
        std::printf("  \"gpu\": \"%s\",\n", prop.name);
        std::printf("  \"engine\": \"pure_cpp_hip_fp8_wmma\",\n");
        std::printf("  \"vae_dim\": [%d, %d],\n", vae.enc_base_dim(), vae.dec_base_dim());
        std::printf("  \"width\": %d,\n", out_width);
        std::printf("  \"height\": %d,\n", out_height);
        std::printf("  \"infer_width\": %d,\n", width);
        std::printf("  \"infer_height\": %d,\n", height);
        std::printf("  \"cas\": %.2f,\n", cas_strength);
        std::printf("  \"frames\": %d,\n", out_pix_total);
        std::printf("  \"total_s\": %.3f,\n", total_s);
        std::printf("  \"e2e_fps\": %.2f,\n", e2e_fps);
        std::printf("  \"steady_fps\": %.2f,\n", steady_fps);
        std::printf("  \"mean_steady_ms\": %.1f,\n", mean_steady_ms);
        if (use_segments) {
            std::printf("  \"active_segments\": \"%s\",\n", active_segments_arg.c_str());
        }
        std::printf("  \"vram_used_gib\": %.2f\n", vram_gib);
        std::printf("}\n");

        (void)hipFree(d_noise_all);
        (void)hipHostFree(h_pinned_out);
        if (d_post_tmp) (void)hipFree(d_post_tmp);
        if (d_post_out) (void)hipFree(d_post_out);
        (void)hipFree(d_ref_pix); (void)hipFree(d_enc_pix); (void)hipFree(d_dec_pix);
        (void)hipFree(d_ref_lat); (void)hipFree(d_cond_tmp0); (void)hipFree(d_cond_tmp1);
        (void)hipFree(d_cond_lat); (void)hipFree(d_clean_lat);
        (void)hipStreamDestroy(dit_stream);
        (void)hipStreamDestroy(vae_stream);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ERROR] %s\n", e.what());
        return 1;
    }
}
