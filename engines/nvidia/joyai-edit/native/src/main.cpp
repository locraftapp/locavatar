#include "cuda_ops.h"
#include "joyai_dit.h"
#include "joyai_vae.h"
#include "mimo_vl.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace joyai;

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

int snap_multiple(int v, int m = 24) {
    return std::max(m, int(std::lround(double(v) / m)) * m);
}

double current_vram_gib() {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    return double(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
}

std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out += "'";
    return out;
}

std::pair<int, int> probe_media_size(const std::string& path) {
    std::string cmd = "ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=s=x:p=0 " + shell_quote(path);
    FILE* fp = popen(cmd.c_str(), "r");
    if (!fp) throw std::runtime_error("popen ffprobe failed");
    char buf[128]{};
    if (!fgets(buf, sizeof(buf), fp)) {
        pclose(fp);
        throw std::runtime_error("ffprobe failed for " + path);
    }
    pclose(fp);
    int w = 0, h = 0;
    if (sscanf(buf, "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0) {
        throw std::runtime_error("Invalid media size from ffprobe: " + std::string(buf));
    }
    return {w, h};
}

// Decode video to raw RGB24 frames [T, H, W, 3] via ffmpeg pipe
std::vector<uint8_t> decode_video_rgb(const std::string& path, int target_w, int target_h, int fps, int max_frames, int& out_frames) {
    std::ostringstream oss;
    oss << "ffmpeg -v error -i " << shell_quote(path)
        << " -an -vf fps=" << fps << ":round=up,scale=" << target_w << ":" << target_h << ":flags=bicubic";
    if (max_frames > 0) oss << " -frames:v " << max_frames;
    oss << " -f rawvideo -pix_fmt rgb24 pipe:1";
    FILE* fp = popen(oss.str().c_str(), "r");
    if (!fp) throw std::runtime_error("popen ffmpeg decode failed");
    std::vector<uint8_t> raw;
    uint8_t buf[65536];
    size_t nread = 0;
    while ((nread = fread(buf, 1, sizeof(buf), fp)) > 0) {
        raw.insert(raw.end(), buf, buf + nread);
    }
    int rc = pclose(fp);
    if (rc != 0) throw std::runtime_error("ffmpeg decode exited with code " + std::to_string(rc));
    const size_t frame_bytes = size_t(target_w) * target_h * 3;
    out_frames = int(raw.size() / frame_bytes);
    if (out_frames <= 0) throw std::runtime_error("No frames decoded from " + path);
    raw.resize(size_t(out_frames) * frame_bytes);
    return raw;
}

// Decode single reference image resized to (nw, nh) matching resize_ref_image_for_vae(base_size=768)
std::vector<uint8_t> decode_ref_image_rgb(const std::string& path, int& out_w, int& out_h, int base_size = 768) {
    auto [sw, sh] = probe_media_size(path);
    double scale = std::sqrt(double(base_size) * base_size / std::max(1, sw * sh));
    out_w = snap_multiple(int(std::lround(sw * scale)), 24);
    out_h = snap_multiple(int(std::lround(sh * scale)), 24);
    std::ostringstream oss;
    oss << "ffmpeg -v error -i " << shell_quote(path)
        << " -vf scale=" << out_w << ":" << out_h << ":flags=bicubic -frames:v 1 -f rawvideo -pix_fmt rgb24 pipe:1";
    FILE* fp = popen(oss.str().c_str(), "r");
    if (!fp) throw std::runtime_error("popen ffmpeg ref decode failed");
    const size_t need = size_t(out_w) * out_h * 3;
    std::vector<uint8_t> raw(need);
    size_t got = 0;
    while (got < need) {
        size_t r = fread(raw.data() + got, 1, need - got, fp);
        if (r == 0) break;
        got += r;
    }
    pclose(fp);
    if (got != need) throw std::runtime_error("Short read decoding ref image " + path);
    return raw;
}

void encode_rgb_to_mp4(const uint8_t* rgb_frames, int num_frames, int w, int h, int fps, const std::string& out_path) {
    fs::path op(out_path);
    if (op.has_parent_path()) fs::create_directories(op.parent_path());
    std::ostringstream oss;
    oss << "ffmpeg -v error -y -f rawvideo -pixel_format rgb24 -video_size " << w << "x" << h
        << " -framerate " << fps << " -i pipe:0"
        << " -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart " << shell_quote(out_path);
    FILE* fp = popen(oss.str().c_str(), "w");
    if (!fp) throw std::runtime_error("popen ffmpeg encode failed");
    const size_t total = size_t(num_frames) * w * h * 3;
    size_t written = fwrite(rgb_frames, 1, total, fp);
    int rc = pclose(fp);
    if (written != total || rc != 0) {
        throw std::runtime_error("ffmpeg encode failed rc=" + std::to_string(rc));
    }
}

std::vector<int> get_chunk_window(int chunk_idx, int local_window = 3, bool global_sink = true) {
    std::vector<int> out;
    if (global_sink && chunk_idx > 0) {
        out.push_back(0);
        int tail_start = std::max(1, chunk_idx - std::max(local_window - 1, 1) + 1);
        for (int i = tail_start; i <= chunk_idx; ++i) out.push_back(i);
    } else {
        int st = std::max(0, chunk_idx - local_window + 1);
        for (int i = st; i <= chunk_idx; ++i) out.push_back(i);
    }
    return out;
}

std::vector<int> gather_temporal_ids(const std::vector<int>& selected, int max_tid = 8) {
    int mx = 0;
    for (int id : selected) mx = std::max(mx, id);
    int shift = std::max(0, mx - max_tid);
    std::vector<int> out(selected.size());
    for (size_t i = 0; i < selected.size(); ++i) out[i] = std::max(0, selected[i] - shift);
    return out;
}

struct FlowMatchScheduler {
    int num_train_timesteps = 1000;
    float shift = 5.159f;
    std::vector<float> sigmas;
    std::vector<float> timesteps;

    void set_timesteps(int steps) {
        sigmas.resize(steps + 1);
        timesteps.resize(steps);
        for (int i = 0; i <= steps; ++i) {
            float t = 1.0f - float(i) / float(steps);
            sigmas[i] = (shift * t) / (1.0f + (shift - 1.0f) * t);
        }
        for (int i = 0; i < steps; ++i) {
            timesteps[i] = sigmas[i] * float(num_train_timesteps);
        }
    }
};

struct JobRequest {
    std::string video_path;
    std::string prompt;
    std::string ref_image_path;
    std::string output_path;
    int width = 0;
    int height = 0;
    int short_side = 480;
    int frames = 0;
    double duration = 0.0;
    int steps = 2;
    int seed = 42;
    bool enhance_prompt = true;
};

nlohmann::json run_single_job(
    const JobRequest& req,
    const std::string& mimo_dir,
    const std::string& mimo_ckpt,
    const std::string& vae_dir,
    const std::string& dit_ckpt,
    BlasContext& blas,
    JoyAIVae* hot_vae,
    JoyAIDiT* hot_dit,
    cudaStream_t stream) {
    auto wall_t0 = std::chrono::steady_clock::now();
    double peak_vram = current_vram_gib();

    auto [src_w, src_h] = probe_media_size(req.video_path);
    int width = 0, height = 0;
    if (req.width > 0 && req.height > 0) {
        width = snap_multiple(req.width, 24);
        height = snap_multiple(req.height, 24);
    } else {
        double scale = double(req.short_side) / double(std::min(src_w, src_h));
        width = snap_multiple(int(std::lround(src_w * scale)), 24);
        height = snap_multiple(int(std::lround(src_h * scale)), 24);
    }
    int max_frames = req.frames;
    if (req.duration > 0.0) max_frames = std::max(1, int(std::lround(req.duration * 24.0)));

    int expected_frames = 0;
    std::vector<uint8_t> src_rgb = decode_video_rgb(req.video_path, width, height, 24, max_frames, expected_frames);
    const size_t frame_bytes = size_t(width) * height * 3;

    // Reclaim transient KV cache, DiT/VAE/BLAS scratch before loading MiMo-VL in daemon mode
    if (hot_dit) {
        hot_dit->reset_kv_cache();
        hot_dit->release_scratch();
    }
    if (hot_vae) hot_vae->release_scratch();
    blas.release_scratch();

    // Phase A: MiMo-VL-7B encode (and optional PE), then completely unload before DiT+VAE!
    // Auto-pick INT4 in daemon mode if free VRAM < 9.5 GiB so 24 GB RTX 4090 never OOMs.
    std::string active_mimo_ckpt = mimo_ckpt;
    {
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        double free_gib = double(fb) / (1024.0 * 1024.0 * 1024.0);
        if (free_gib < 9.5) {
            fs::path i4_cand = fs::path(dit_ckpt).parent_path() / "mimo_vl_7b_int4.safetensors";
            if (fs::is_regular_file(i4_cand)) active_mimo_ckpt = i4_cand.string();
        }
    }
    const bool used_mimo_fp8 = (active_mimo_ckpt.find("fp8") != std::string::npos);
    double mimo_load_s = 0.0;
    MimoVLEncoder local_mimo;
    {
        auto tm0 = std::chrono::steady_clock::now();
        local_mimo.load(mimo_dir, active_mimo_ckpt, &blas);
        cudaDeviceSynchronize();
        mimo_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
        peak_vram = std::max(peak_vram, current_vram_gib());
    }

    const bool has_ref_file = !req.ref_image_path.empty() && fs::is_regular_file(req.ref_image_path);
    const bool use_pe = req.enhance_prompt && !has_ref_file;
    std::vector<RgbImageView> pe_views;
    std::set<int> pe_idxs = {0, expected_frames / 2, std::max(0, expected_frames - 1)};
    for (int idx : pe_idxs) {
        pe_views.push_back({src_rgb.data() + size_t(idx) * frame_bytes, width, height});
    }
    RgbImageView anchor_view{src_rgb.data(), width, height};
    auto mimo_res = local_mimo.encode_for_joyai(req.prompt, anchor_view, use_pe, pe_views, 1024, stream);
    peak_vram = std::max(peak_vram, current_vram_gib());
    local_mimo.unload();

    // Phase B: Load VAE + DiT (or reuse hot resident instances in daemon mode)
    double vae_load_s = 0.0, dit_load_s = 0.0;
    JoyAIVae local_vae;
    JoyAIDiT local_dit;
    if (!hot_vae) {
        auto tv0 = std::chrono::steady_clock::now();
        local_vae.load(vae_dir, &blas);
        cudaDeviceSynchronize();
        vae_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
        peak_vram = std::max(peak_vram, current_vram_gib());
    }
    if (!hot_dit) {
        auto td0 = std::chrono::steady_clock::now();
        local_dit.load(dit_ckpt, &blas);
        cudaDeviceSynchronize();
        dit_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        peak_vram = std::max(peak_vram, current_vram_gib());
    }
    JoyAIVae& vae = hot_vae ? *hot_vae : local_vae;
    JoyAIDiT& dit = hot_dit ? *hot_dit : local_dit;

    // Upload prompt_embeds to GPU
    __nv_bfloat16* d_prompt = nullptr;
    cuda_check(cudaMalloc(&d_prompt, mimo_res.prompt_embeds_cpu.size() * 2), "malloc d_prompt");
    cuda_check(cudaMemcpyAsync(d_prompt, mimo_res.prompt_embeds_cpu.data(),
                               mimo_res.prompt_embeds_cpu.size() * 2, cudaMemcpyHostToDevice, stream), "H2D prompt");

    dit.reset_kv_cache();
    const int ffactor_t = vae.ffactor_temporal();
    const int latent_h = (height * vae.stem_group() / vae.stem_stride()) / vae.ffactor_spatial();
    const int latent_w = (width * vae.stem_group() / vae.stem_stride()) / vae.ffactor_spatial();
    const int latent_c = vae.latent_channels();
    const size_t lat_elems = size_t(latent_c) * latent_h * latent_w;

    // Optional reference image prefill (RV2V)
    bool ref_prefilled = false;
    double ref_prefill_s = 0.0;
    if (has_ref_file) {
        auto tr0 = std::chrono::steady_clock::now();
        int rw = 0, rh = 0;
        auto ref_rgb = decode_ref_image_rgb(req.ref_image_path, rw, rh, 768);
        int r_lh = (rh * vae.stem_group() / vae.stem_stride()) / vae.ffactor_spatial();
        int r_lw = (rw * vae.stem_group() / vae.stem_stride()) / vae.ffactor_spatial();
        uint8_t* d_ref_u8 = nullptr;
        __nv_bfloat16* d_ref_lat = nullptr;
        __nv_bfloat16* d_ref_out = nullptr;
        cuda_check(cudaMalloc(&d_ref_u8, ref_rgb.size()), "malloc ref u8");
        cuda_check(cudaMalloc(&d_ref_lat, size_t(latent_c) * r_lh * r_lw * 2), "malloc ref lat");
        cuda_check(cudaMalloc(&d_ref_out, size_t(latent_c) * r_lh * r_lw * 2), "malloc ref out");
        cuda_check(cudaMemcpyAsync(d_ref_u8, ref_rgb.data(), ref_rgb.size(), cudaMemcpyHostToDevice, stream), "H2D ref");
        vae.encode_u8_to_latent(d_ref_u8, 1, rh, rw, true, true, 0, d_ref_lat, stream);
        DitForwardArgs rf;
        rf.hidden_cthw = d_ref_lat;
        rf.T = 1; rf.H = r_lh; rf.W = r_lw;
        rf.timestep = 0.0f;
        rf.prompt_embeds = d_prompt;
        rf.S_txt = mimo_res.seq_len;
        rf.current_temporal_ids = {0};
        rf.kv_mode = KvCacheMode::Store;
        rf.kv_chunk_id = -1;
        rf.kv_cache_pre_rope = false;
        rf.is_extra_ref_image = true;
        rf.skip_text_stream = true;
        rf.out_cthw = d_ref_out;
        dit.forward(rf, stream);
        cudaStreamSynchronize(stream);
        cudaFree(d_ref_out); cudaFree(d_ref_lat); cudaFree(d_ref_u8);
        ref_prefilled = true;
        ref_prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
        peak_vram = std::max(peak_vram, current_vram_gib());
    }

    // Warmup VAE cuDNN plans
    auto tw0 = std::chrono::steady_clock::now();
    vae.warmup(height, width, stream);
    cudaStreamSynchronize(stream);
    double warmup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
    peak_vram = std::max(peak_vram, current_vram_gib());

    // Build chunks: chunk 0 = [frame 0], chunks 1..N = 8 frames each
    struct InChunk {
        std::vector<uint8_t> rgb;  // 1 or 8 frames
        int valid_count = 0;
    };
    std::vector<InChunk> chunks;
    {
        InChunk c0;
        c0.rgb.assign(src_rgb.begin(), src_rgb.begin() + frame_bytes);
        c0.valid_count = 1;
        chunks.push_back(std::move(c0));
        int pos = 1;
        while (pos < expected_frames) {
            int valid = std::min(ffactor_t, expected_frames - pos);
            InChunk ck;
            ck.valid_count = valid;
            ck.rgb.resize(size_t(ffactor_t) * frame_bytes);
            std::memcpy(ck.rgb.data(), src_rgb.data() + size_t(pos) * frame_bytes, size_t(valid) * frame_bytes);
            for (int pad = valid; pad < ffactor_t; ++pad) {
                std::memcpy(ck.rgb.data() + size_t(pad) * frame_bytes,
                            src_rgb.data() + size_t(pos + valid - 1) * frame_bytes, frame_bytes);
            }
            chunks.push_back(std::move(ck));
            pos += ffactor_t;
        }
    }

    // Pre-allocate streaming device buffers
    uint8_t* d_src_win = nullptr;
    __nv_bfloat16* d_src_lat2 = nullptr;   // holds up to 2 latent frames [64, 2, H_lat, W_lat]
    __nv_bfloat16* d_ref_chunk_lat = nullptr;
    float* d_lat_f32 = nullptr;
    __nv_bfloat16* d_lat_bf16 = nullptr;
    __nv_bfloat16* d_noise_pred = nullptr;
    __nv_bfloat16* d_denorm_lat = nullptr;
    __nv_bfloat16* d_pseudo_lat = nullptr;
    __nv_bfloat16* d_dec_in2 = nullptr;
    __nv_bfloat16* d_dec_px = nullptr;
    uint8_t* d_dec_u8 = nullptr;

    cuda_check(cudaMalloc(&d_src_win, size_t(1 + ffactor_t) * frame_bytes), "d_src_win");
    cuda_check(cudaMalloc(&d_src_lat2, 2 * lat_elems * 2), "d_src_lat2");
    cuda_check(cudaMalloc(&d_ref_chunk_lat, lat_elems * 2), "d_ref_chunk_lat");
    cuda_check(cudaMalloc(&d_lat_f32, lat_elems * 4), "d_lat_f32");
    cuda_check(cudaMalloc(&d_lat_bf16, lat_elems * 2), "d_lat_bf16");
    cuda_check(cudaMalloc(&d_noise_pred, lat_elems * 2), "d_noise_pred");
    cuda_check(cudaMalloc(&d_denorm_lat, lat_elems * 2), "d_denorm_lat");
    cuda_check(cudaMalloc(&d_pseudo_lat, lat_elems * 2), "d_pseudo_lat");
    cuda_check(cudaMalloc(&d_dec_in2, 2 * lat_elems * 2), "d_dec_in2");
    cuda_check(cudaMalloc(&d_dec_px, size_t(1 + ffactor_t) * frame_bytes * 2), "d_dec_px");
    cuda_check(cudaMalloc(&d_dec_u8, size_t(1 + ffactor_t) * frame_bytes), "d_dec_u8");

    std::vector<uint8_t> out_rgb;
    out_rgb.reserve(size_t(expected_frames) * frame_bytes);
    std::vector<uint8_t> prev_src_frame(frame_bytes);
    std::vector<uint8_t> h_dec_chunk(size_t(1 + ffactor_t) * frame_bytes);
    std::vector<float> h_noise(lat_elems);
    std::mt19937 rng(static_cast<uint32_t>(req.seed));
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);

    FlowMatchScheduler sched;
    double vae_enc_s = 0.0, dit_denoise_s = 0.0, kv_store_s = 0.0, vae_dec_s = 0.0, pseudo_enc_s = 0.0;
    double ttff_s = 0.0, steady_s = 0.0;
    int steady_frames = 0;

    auto stream_t0 = std::chrono::steady_clock::now();
    for (int ci = 0; ci < int(chunks.size()); ++ci) {
        auto c_t0 = std::chrono::steady_clock::now();

        // 1. Causal overlapping VAE encode of source chunk
        auto t0 = std::chrono::steady_clock::now();
        int enc_T = 0;
        if (ci == 0) {
            enc_T = 1;
            cudaMemcpyAsync(d_src_win, chunks[ci].rgb.data(), frame_bytes, cudaMemcpyHostToDevice, stream);
            std::memcpy(prev_src_frame.data(), chunks[ci].rgb.data(), frame_bytes);
        } else {
            enc_T = 1 + ffactor_t;
            cudaMemcpyAsync(d_src_win, prev_src_frame.data(), frame_bytes, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_src_win + frame_bytes, chunks[ci].rgb.data(), size_t(ffactor_t) * frame_bytes, cudaMemcpyHostToDevice, stream);
            std::memcpy(prev_src_frame.data(), chunks[ci].rgb.data() + size_t(ffactor_t - 1) * frame_bytes, frame_bytes);
        }
        int got_tlat = vae.encode_u8_to_latent(d_src_win, enc_T, height, width, true, false,
                                               uint64_t(req.seed) * 10007ULL + uint64_t(ci) * 131ULL + 1ULL,
                                               d_src_lat2, stream);
        // Extract last latent frame [64, 1, H_lat, W_lat] from [64, got_tlat, H_lat, W_lat]
        if (got_tlat == 1) {
            cudaMemcpyAsync(d_ref_chunk_lat, d_src_lat2, lat_elems * 2, cudaMemcpyDeviceToDevice, stream);
        } else {
            const size_t hw = size_t(latent_h) * latent_w;
            for (int c = 0; c < latent_c; ++c) {
                cudaMemcpyAsync(d_ref_chunk_lat + size_t(c) * hw,
                                d_src_lat2 + (size_t(c) * got_tlat + (got_tlat - 1)) * hw,
                                hw * 2, cudaMemcpyDeviceToDevice, stream);
            }
        }
        cudaStreamSynchronize(stream);
        vae_enc_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        // 2. Causal DiT denoise
        auto t1 = std::chrono::steady_clock::now();
        auto sel_ids = get_chunk_window(ci, 3, true);
        std::vector<int> hist_ids(sel_ids.begin(), sel_ids.end() - 1);
        int active_id = sel_ids.back();
        auto win_t = gather_temporal_ids(sel_ids, 8);
        std::vector<int> cur_t = {win_t.back()};
        std::vector<int> cached_t(win_t.begin(), win_t.end() - 1);

        std::vector<int> read_ids = hist_ids;
        if (ref_prefilled) read_ids.push_back(-1);

        for (size_t i = 0; i < lat_elems; ++i) h_noise[i] = norm_dist(rng);
        cudaMemcpyAsync(d_lat_f32, h_noise.data(), lat_elems * 4, cudaMemcpyHostToDevice, stream);
        launch_f32_to_bf16(d_lat_f32, d_lat_bf16, int64_t(lat_elems), stream);

        sched.set_timesteps(req.steps);
        for (int s = 0; s < req.steps; ++s) {
            DitForwardArgs da;
            da.hidden_cthw = d_lat_bf16;
            da.ref_video_cthw = d_ref_chunk_lat;
            da.T = 1; da.H = latent_h; da.W = latent_w;
            da.timestep = sched.timesteps[s];
            da.prompt_embeds = d_prompt;
            da.S_txt = mimo_res.seq_len;
            da.current_temporal_ids = cur_t;
            da.cached_temporal_ids = cached_t;
            da.kv_mode = KvCacheMode::Reuse;
            da.kv_chunk_id = active_id;
            da.kv_selected_chunk_ids = read_ids;
            da.kv_cache_pre_rope = true;
            da.skip_text_stream = false;
            da.out_cthw = d_noise_pred;
            dit.forward(da, stream);

            float dt = sched.sigmas[s + 1] - sched.sigmas[s];
            launch_euler_step_f32(d_lat_f32, d_noise_pred, d_lat_bf16, dt, int64_t(lat_elems), stream);
        }
        cudaStreamSynchronize(stream);
        dit_denoise_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

        // 3. Clean KV cache store
        auto t2 = std::chrono::steady_clock::now();
        std::set<int> keep_ids(hist_ids.begin(), hist_ids.end());
        if (ref_prefilled) keep_ids.insert(-1);
        dit.evict_kv_cache(keep_ids);
        {
            DitForwardArgs sa;
            sa.hidden_cthw = d_lat_bf16;
            sa.T = 1; sa.H = latent_h; sa.W = latent_w;
            sa.timestep = 0.0f;
            sa.prompt_embeds = d_prompt;
            sa.S_txt = mimo_res.seq_len;
            sa.current_temporal_ids = cur_t;
            sa.kv_mode = KvCacheMode::Store;
            sa.kv_chunk_id = active_id;
            sa.kv_cache_pre_rope = true;
            sa.skip_text_stream = true;
            sa.out_cthw = d_noise_pred;
            dit.forward(sa, stream);
        }
        auto next_win = get_chunk_window(ci + 1, 3, true);
        std::set<int> next_keep(next_win.begin(), next_win.end());
        if (ref_prefilled) next_keep.insert(-1);
        dit.evict_kv_cache(next_keep);
        cudaStreamSynchronize(stream);
        kv_store_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();

        // 4. Seamless overlapping VAE decode
        auto t3 = std::chrono::steady_clock::now();
        vae.denormalize_latent(d_lat_bf16, d_denorm_lat, 1, latent_h, latent_w, stream);
        int dec_tlat = 1;
        const __nv_bfloat16* dec_in_ptr = d_denorm_lat;
        if (ci > 0) {
            dec_tlat = 2;
            const size_t hw = size_t(latent_h) * latent_w;
            for (int c = 0; c < latent_c; ++c) {
                cudaMemcpyAsync(d_dec_in2 + (size_t(c) * 2 + 0) * hw, d_pseudo_lat + size_t(c) * hw, hw * 2, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(d_dec_in2 + (size_t(c) * 2 + 1) * hw, d_denorm_lat + size_t(c) * hw, hw * 2, cudaMemcpyDeviceToDevice, stream);
            }
            dec_in_ptr = d_dec_in2;
        }
        int dec_tpx = vae.decode_latent(dec_in_ptr, dec_tlat, latent_h, latent_w, false, d_dec_px, d_dec_u8, stream);
        cudaStreamSynchronize(stream);
        vae_dec_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t3).count();

        if (ci == 0) ttff_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - stream_t0).count();

        // 5. Encode last decoded pixel frame into unnormalized pseudo-latent for next chunk's seam
        if (ci + 1 < int(chunks.size())) {
            auto t4 = std::chrono::steady_clock::now();
            const __nv_bfloat16* last_px = d_dec_px + size_t(dec_tpx - 1) * frame_bytes;
            vae.encode_px_ndhwc_to_latent(last_px, 1, height, width, false, false,
                                          uint64_t(req.seed) * 20011ULL + uint64_t(ci) * 197ULL + 7ULL,
                                          d_pseudo_lat, stream);
            cudaStreamSynchronize(stream);
            pseudo_enc_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t4).count();
        }

        // Copy valid RGB frames out
        int start_f = (ci > 0) ? (dec_tpx - ffactor_t) : 0;
        int copy_f = chunks[ci].valid_count;
        cudaMemcpy(h_dec_chunk.data(), d_dec_u8 + size_t(start_f) * frame_bytes, size_t(copy_f) * frame_bytes, cudaMemcpyDeviceToHost);
        out_rgb.insert(out_rgb.end(), h_dec_chunk.begin(), h_dec_chunk.begin() + size_t(copy_f) * frame_bytes);

        double c_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - c_t0).count();
        if (ci > 0 && copy_f == ffactor_t) {
            steady_s += c_dt;
            steady_frames += copy_f;
        }
        peak_vram = std::max(peak_vram, current_vram_gib());
    }

    cudaFree(d_dec_u8); cudaFree(d_dec_px); cudaFree(d_dec_in2); cudaFree(d_pseudo_lat);
    cudaFree(d_denorm_lat); cudaFree(d_noise_pred); cudaFree(d_lat_bf16); cudaFree(d_lat_f32);
    cudaFree(d_ref_chunk_lat); cudaFree(d_src_lat2); cudaFree(d_src_win); cudaFree(d_prompt);

    encode_rgb_to_mp4(out_rgb.data(), expected_frames, width, height, 24, req.output_path);

    double infer_total_s = ref_prefill_s + vae_enc_s + dit_denoise_s + kv_store_s + vae_dec_s + pseudo_enc_s;
    double wall_total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_t0).count();
    double e2e_fps = double(expected_frames) / std::max(1e-6, infer_total_s);
    double steady_fps = (steady_frames > 0) ? (double(steady_frames) / std::max(1e-6, steady_s)) : e2e_fps;

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);

    nlohmann::json report = {
        {"engine", "joyai-video-edit-1.1-native-cpp"},
        {"gpu", std::string(prop.name)},
        {"quantization", std::string("dit_img=FP8_E4M3(cuBLASLt), dit_txt=INT4_g128(CUDA), vae=BF16(cuDNN9), mimo_vl=") +
                         (used_mimo_fp8 ? "FP8_E4M3+ViT_BF16(CUDA)" : "INT4_g128+ViT_BF16(CUDA)")},
        {"output_size", {width, height}},
        {"latent_size", {latent_w, latent_h}},
        {"frames", expected_frames},
        {"chunks", int(chunks.size())},
        {"steps", req.steps},
        {"fps", 24},
        {"has_ref_image", ref_prefilled},
        {"enhanced_prompt", mimo_res.effective_prompt},
        {"steady_fps", steady_fps},
        {"e2e_infer_fps", e2e_fps},
        {"ttff_s", ttff_s},
        {"infer_total_s", infer_total_s},
        {"wall_total_s", wall_total_s},
        {"peak_vram_gib", peak_vram},
        {"timings", {
            {"mimo_load_s", mimo_load_s},
            {"mimo_encode_s", mimo_res.encode_s},
            {"vae_load_s", vae_load_s},
            {"dit_load_s", dit_load_s},
            {"warmup_s", warmup_s},
            {"ref_prefill_s", ref_prefill_s},
            {"vae_encode_s", vae_enc_s},
            {"dit_denoise_s", dit_denoise_s},
            {"kv_store_s", kv_store_s},
            {"vae_decode_s", vae_dec_s},
            {"pseudo_encode_s", pseudo_enc_s},
        }},
        {"output", req.output_path},
    };
    fs::path jp(req.output_path);
    jp.replace_extension(".json");
    std::ofstream(jp) << report.dump(2) << "\n";
    return report;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string dit_ckpt, vae_dir, mimo_dir, mimo_ckpt;
        std::string prompt_file;
        bool daemon_mode = false;
        JobRequest req;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[++i];
            };
            if (a == "--dit-ckpt") dit_ckpt = next();
            else if (a == "--vae-dir") vae_dir = next();
            else if (a == "--mimo-dir") mimo_dir = next();
            else if (a == "--mimo-ckpt") mimo_ckpt = next();
            else if (a == "--video") req.video_path = next();
            else if (a == "--prompt") req.prompt = next();
            else if (a == "--prompt-file") prompt_file = next();
            else if (a == "--reference-image" || a == "--ref") req.ref_image_path = next();
            else if (a == "--width") req.width = std::stoi(next());
            else if (a == "--height") req.height = std::stoi(next());
            else if (a == "--short-side") req.short_side = std::stoi(next());
            else if (a == "--frames") req.frames = std::stoi(next());
            else if (a == "--duration") req.duration = std::stod(next());
            else if (a == "--steps") req.steps = std::stoi(next());
            else if (a == "--seed") req.seed = std::stoi(next());
            else if (a == "--enhance-prompt") req.enhance_prompt = true;
            else if (a == "--no-enhance-prompt") req.enhance_prompt = false;
            else if (a == "--output") req.output_path = next();
            else if (a == "--daemon") daemon_mode = true;
            else throw std::runtime_error("Unknown argument: " + a);
        }

        if (dit_ckpt.empty() || vae_dir.empty() || mimo_dir.empty()) {
            fprintf(stderr, "Usage: %s --dit-ckpt <safetensors> --vae-dir <dir> --mimo-dir <dir> [--mimo-ckpt <int4.safetensors>] "
                            "[--daemon | --video <mp4> --prompt <text> --output <mp4> ...]\n", argv[0]);
            return 1;
        }
        if (mimo_ckpt.empty()) {
            fs::path fp8_cand = fs::path(dit_ckpt).parent_path() / "mimo_vl_7b_fp8.safetensors";
            fs::path i4_cand = fs::path(dit_ckpt).parent_path() / "mimo_vl_7b_int4.safetensors";
            mimo_ckpt = fs::is_regular_file(fp8_cand) ? fp8_cand.string() : i4_cand.string();
        }
        if (!prompt_file.empty()) {
            std::ifstream pf(prompt_file);
            std::ostringstream ss;
            ss << pf.rdbuf();
            req.prompt = ss.str();
            while (!req.prompt.empty() && (req.prompt.back() == '\n' || req.prompt.back() == '\r' || req.prompt.back() == ' ')) {
                req.prompt.pop_back();
            }
        }

        BlasContext blas;
        cudaStream_t stream = nullptr;

        if (!daemon_mode) {
            if (req.video_path.empty() || req.prompt.empty() || req.output_path.empty()) {
                throw std::runtime_error("Single-run mode requires --video, --prompt/--prompt-file, and --output");
            }
            auto report = run_single_job(req, mimo_dir, mimo_ckpt, vae_dir, dit_ckpt, blas, nullptr, nullptr, stream);
            std::cout << report.dump(2) << std::endl;
            return 0;
        }

        // Persistent JSON-lines daemon mode: keep VAE + DiT permanently hot on GPU (~13.0 GiB)!
        auto tv0 = std::chrono::steady_clock::now();
        JoyAIVae vae;
        vae.load(vae_dir, &blas);
        cudaDeviceSynchronize();
        double vae_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();

        auto td0 = std::chrono::steady_clock::now();
        JoyAIDiT dit;
        dit.load(dit_ckpt, &blas);
        cudaDeviceSynchronize();
        double dit_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();

        nlohmann::json ready = {
            {"status", "ready"},
            {"vae_load_s", vae_load_s},
            {"dit_load_s", dit_load_s},
            {"resident_vram_gib", current_vram_gib()},
        };
        std::cout << ready.dump() << std::endl;

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            try {
                auto j = nlohmann::json::parse(line);
                if (j.value("cmd", "") == "quit") break;
                JobRequest jr;
                jr.video_path = j.at("video").get<std::string>();
                jr.prompt = j.at("prompt").get<std::string>();
                jr.ref_image_path = j.value("reference_image", "");
                jr.output_path = j.at("output").get<std::string>();
                jr.width = j.value("width", 0);
                jr.height = j.value("height", 0);
                jr.short_side = j.value("short_side", 480);
                jr.frames = j.value("frames", 0);
                jr.duration = j.value("duration", 0.0);
                jr.steps = j.value("steps", 2);
                jr.seed = j.value("seed", 42);
                jr.enhance_prompt = j.value("enhance_prompt", true);
                auto rep = run_single_job(jr, mimo_dir, mimo_ckpt, vae_dir, dit_ckpt, blas, &vae, &dit, stream);
                rep["ok"] = true;
                std::cout << rep.dump() << std::endl;
            } catch (const std::exception& e) {
                nlohmann::json err = {{"ok", false}, {"error", e.what()}};
                std::cout << err.dump() << std::endl;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[joyai_edit_native] ERROR: %s\n", e.what());
        return 1;
    }
}
