#include "loxi_dit.h"
#include "safetensors.h"
#include "wan21_vae.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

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

double compute_snr_bf16(const __nv_bfloat16* d_a, const __nv_bfloat16* d_b, size_t n) {
    std::vector<uint16_t> ha(n), hb(n);
    cudaMemcpy(ha.data(), d_a, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(hb.data(), d_b, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    auto to_f = [](uint16_t b) {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        return static_cast<double>(f);
    };
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = to_f(ha[i]), b = to_f(hb[i]);
        sig += b * b;
        err += (a - b) * (a - b);
    }
    return 10.0 * std::log10(std::max(sig, 1e-12) / std::max(err, 1e-12));
}

double compute_psnr_u8(const uint8_t* a, const uint8_t* b, size_t n) {
    double mse = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        mse += d * d;
    }
    mse /= std::max<size_t>(n, 1);
    return 10.0 * std::log10((255.0 * 255.0) / std::max(mse, 1e-12));
}

void fill_normal_bf16(std::mt19937& rng, std::vector<__nv_bfloat16>& dst) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto& v : dst) v = __float2bfloat16(dist(rng));
}

std::string resolve_ffmpeg_exe() {
    if (const char* env = std::getenv("FFMPEG_PATH")) {
        if (*env && std::filesystem::exists(env)) return std::string(env);
    }
    return "ffmpeg";
}

std::string quote_arg(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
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

int close_pipe(FILE* fp) {
#ifdef _WIN32
    return _pclose(fp);
#else
    return pclose(fp);
#endif
}

std::vector<uint8_t> decode_video_via_ffmpeg(const std::string& path, int W, int H, int max_frames, int& out_count) {
    // Center crop keeping aspect ratio matching Loxi-Edit's center_rescale_crop_keep_ratio(mode='crop')
    std::string vf = "scale=" + std::to_string(W) + ":" + std::to_string(H) +
                     ":force_original_aspect_ratio=increase:flags=bicubic,crop=" +
                     std::to_string(W) + ":" + std::to_string(H);
    std::string cmd = quote_arg(resolve_ffmpeg_exe()) + " -v error -i " + quote_arg(path) + " -vf " + quote_arg(vf) + " -f rawvideo -pix_fmt rgb24";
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
            size_t r = fread(tmp.data() + got, 1, frame_bytes - got, fp);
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
    // Aspect-preserving resize + white pad matching Loxi-Edit's center_rescale_crop_keep_ratio(mode='pad', white)
    std::string vf = "scale=" + std::to_string(W) + ":" + std::to_string(H) +
                     ":force_original_aspect_ratio=decrease:flags=bicubic,pad=" +
                     std::to_string(W) + ":" + std::to_string(H) + ":(ow-iw)/2:(oh-ih)/2:color=white";
    std::string cmd = quote_arg(resolve_ffmpeg_exe()) + " -v error -i " + quote_arg(path) + " -vf " + quote_arg(vf) + " -frames:v 1 -f rawvideo -pix_fmt rgb24 -";
    FILE* fp = open_pipe_read(cmd);
    if (!fp) throw std::runtime_error("popen ffmpeg ref failed for " + path);
    const size_t frame_bytes = static_cast<size_t>(W) * H * 3;
    std::vector<uint8_t> buf(frame_bytes);
    size_t got = 0;
    while (got < frame_bytes) {
        size_t r = fread(buf.data() + got, 1, frame_bytes - got, fp);
        if (r == 0) break;
        got += r;
    }
    close_pipe(fp);
    if (got < frame_bytes) throw std::runtime_error("ffmpeg failed reading ref image " + path);
    return buf;
}

void write_mp4_via_ffmpeg(const std::string& path, const uint8_t* rgb, int num_frames, int W, int H, double fps) {
    std::string cmd = quote_arg(resolve_ffmpeg_exe()) + " -y -v error -f rawvideo -pix_fmt rgb24 -s " + std::to_string(W) + "x" + std::to_string(H) +
                      " -r " + std::to_string(fps) + " -i - -c:v libx264 -crf 18 -preset fast -pix_fmt yuv420p -movflags +faststart " +
                      quote_arg(path);
    FILE* fp = open_pipe_write(cmd);
    if (!fp) throw std::runtime_error("popen ffmpeg writer failed for " + path);
    const size_t total = static_cast<size_t>(num_frames) * W * H * 3;
    fwrite(rgb, 1, total, fp);
    close_pipe(fp);
}

int run_parity_mode(const std::string& high_path, const std::string& low_path,
                    const std::string& vae_enc_path, const std::string& vae_dec_path,
                    const std::string& parity_path, bool use_sage) {
    std::printf("=== LOXI-EDIT PURE C++/CUDA PARITY VERIFICATION (sage=%d) ===\n", use_sage ? 1 : 0);
    SafetensorsFile sf(parity_path);
    const auto& rm = sf.meta("ref_lat");  // [16, 1, H_lat, W_lat]
    const int H_lat = static_cast<int>(rm.shape[2]);
    const int W_lat = static_cast<int>(rm.shape[3]);
    const int H = H_lat * 8, W = W_lat * 8;
    std::printf("Parity resolution: %dx%d (latent %dx%d)\n", W, H, W_lat, H_lat);

    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    LoxiDiT dit;
    dit.load(high_path, low_path, stream);
    dit.prepare(H_lat, W_lat, stream);

    Wan21Vae vae;
    vae.load(vae_enc_path, vae_dec_path);
    std::printf("VAE dims: enc=%d dec=%d\n", vae.enc_base_dim(), vae.dec_base_dim());

    __nv_bfloat16* d_ref = sf.upload_cuda_bf16("ref_lat");
    const size_t one_lat_elems = static_cast<size_t>(16) * H_lat * W_lat;
    __nv_bfloat16* d_clean = nullptr;
    uint8_t* d_dec = nullptr;
    cudaMalloc(&d_clean, 2 * one_lat_elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_dec, static_cast<size_t>(5) * H * W * 3);

    for (int pass = 0; pass < 2; ++pass) {
        dit.reset_kv_cache(stream);
        vae.clear_all_caches();
        for (int cid = 0; cid < 8; ++cid) {
            const std::string p = "c" + std::to_string(cid) + "_";
            if (!sf.has(p + "cond")) break;
            const int f = (cid == 0) ? 2 : 1;
            __nv_bfloat16* d_cond = sf.upload_cuda_bf16(p + "cond");
            __nv_bfloat16* d_n0 = sf.upload_cuda_bf16(p + "noise0");
            __nv_bfloat16* d_eps[4];
            for (int si = 0; si < 4; ++si) d_eps[si] = sf.upload_cuda_bf16(p + "eps" + std::to_string(si));
            __nv_bfloat16* d_exp_clean = sf.upload_cuda_bf16(p + "clean");

            cudaStreamSynchronize(stream);
            auto t0 = std::chrono::steady_clock::now();
            dit.run_chunk(cid, d_ref, d_cond, d_n0, d_eps, d_clean, use_sage, stream);
            cudaStreamSynchronize(stream);
            auto t1 = std::chrono::steady_clock::now();
            int got_f = vae.decode_latent_to_u8(d_clean, f, H_lat, W_lat, d_dec, stream);
            cudaStreamSynchronize(stream);
            auto t2 = std::chrono::steady_clock::now();

            if (pass == 1) {
                double snr = compute_snr_bf16(d_clean, d_exp_clean, static_cast<size_t>(f) * one_lat_elems);
                std::vector<uint8_t> h_dec(static_cast<size_t>(got_f) * H * W * 3);
                cudaMemcpy(h_dec.data(), d_dec, h_dec.size(), cudaMemcpyDeviceToHost);
                const uint8_t* exp_u8 = sf.raw_ptr(p + "dec");
                double psnr = compute_psnr_u8(h_dec.data(), exp_u8, h_dec.size());
                double dit_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                double dec_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
                std::printf("  chunk %02d (%df): dit=%6.2f ms | dec=%5.2f ms | DiT SNR=%5.2f dB | Dec PSNR=%5.2f dB\n",
                            cid, got_f, dit_ms, dec_ms, snr, psnr);
            }
            cudaFree(d_cond); cudaFree(d_n0); cudaFree(d_exp_clean);
            for (int si = 0; si < 4; ++si) cudaFree(d_eps[si]);
        }
    }

    cudaFree(d_ref); cudaFree(d_clean); cudaFree(d_dec);
    cudaStreamDestroy(stream);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string high_ckpt, low_ckpt, vae_enc_ckpt, vae_dec_ckpt, input_video, ref_image, out_mp4, parity_path, active_segments_arg;
    int width = 480, height = 832, out_width = 0, out_height = 0, max_frames = 125, seed = 43, warmup_runs = 1;
    float cas_strength = -1.0f;
    double fps = 24.0;
    bool async_overlap = true;
    bool use_sage = true;
    bool use_cuda_graph = true;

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
        else if (a == "--verify-parity") parity_path = need("--verify-parity");
        else if (a == "--width") width = std::stoi(need("--width"));
        else if (a == "--height") height = std::stoi(need("--height"));
        else if (a == "--out-width") out_width = std::stoi(need("--out-width"));
        else if (a == "--out-height") out_height = std::stoi(need("--out-height"));
        else if (a == "--cas") cas_strength = std::stof(need("--cas"));
        else if (a == "--max-frames") max_frames = std::stoi(need("--max-frames"));
        else if (a == "--fps") fps = std::stod(need("--fps"));
        else if (a == "--seed") seed = std::stoi(need("--seed"));
        else if (a == "--warmup") warmup_runs = std::stoi(need("--warmup"));
        else if (a == "--no-overlap") async_overlap = false;
        else if (a == "--no-sage") use_sage = false;
        else if (a == "--no-graph") use_cuda_graph = false;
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

    if (!parity_path.empty()) {
        return run_parity_mode(high_ckpt, low_ckpt, vae_enc_ckpt, vae_dec_ckpt, parity_path, use_sage);
    }

    if (high_ckpt.empty() || low_ckpt.empty() || vae_enc_ckpt.empty() || vae_dec_ckpt.empty() ||
        input_video.empty() || ref_image.empty()) {
        std::fprintf(stderr, "Usage: loxi_native --high <fp8> --low <fp8> --vae <wan21_vae> --input-video <mp4> --ref-image <img.png> [--out-mp4 out.mp4]\n");
        return 2;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    const int lat_h = height / 8, lat_w = width / 8;

    auto t_load0 = std::chrono::steady_clock::now();
    int low_p = 0, high_p = 0;
    cudaDeviceGetStreamPriorityRange(&low_p, &high_p);
    cudaStream_t dit_stream = nullptr, vae_stream = nullptr;
    cudaStreamCreateWithPriority(&dit_stream, cudaStreamNonBlocking, high_p);
    cudaStreamCreateWithFlags(&vae_stream, cudaStreamNonBlocking);

    LoxiDiT dit;
    dit.set_use_cuda_graph(use_cuda_graph);
    dit.load(high_ckpt, low_ckpt, dit_stream);
    dit.prepare(lat_h, lat_w, dit_stream);

    Wan21Vae vae;
    vae.load(vae_enc_ckpt, vae_dec_ckpt);

    int orig_count = 0;
    std::vector<uint8_t> vid_rgb = decode_video_via_ffmpeg(input_video, width, height, max_frames, orig_count);
    std::vector<uint8_t> ref_rgb = decode_ref_image_pad_via_ffmpeg(ref_image, width, height);

    // Total latent frames = 1 + (T - 1) / 4; chunks = total_lat - 1 (chunk 0 emits 2 lat = 5 pix, rest emit 1 lat = 4 pix)
    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
    const size_t out_frame_bytes = static_cast<size_t>(out_width) * out_height * 3;
    const int total_lat = 1 + (orig_count - 1) / 4;
    const int total_chunks = std::max(1, total_lat - 1);
    const bool use_segments = !active_segments_arg.empty();
    const int out_pix_total = use_segments ? orig_count : (5 + (total_chunks - 1) * 4);

    // Parse optional --active-segments "s0:e0,s1:e1,..." (or "none") for Person Presence Gate pass-through!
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

    cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("[LOAD] %.2fs | vram_used=%.2f GiB | video=%dx%d->%dx%d (cas=%.2f) (%d frames -> %d chunks) | vae_dim=(%d,%d) | sage=%d | graph=%d\n",
                load_s, (total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                width, height, out_width, out_height, cas_strength,
                orig_count, total_chunks, vae.enc_base_dim(), vae.dec_base_dim(), use_sage ? 1 : 0, use_cuda_graph ? 1 : 0);

    // Pre-allocate reusable device buffers
    const size_t one_lat_elems = static_cast<size_t>(16) * lat_h * lat_w;
    uint8_t *d_ref_pix = nullptr, *d_enc_pix = nullptr, *d_dec_pix = nullptr;
    uint8_t *d_post_tmp = nullptr, *d_post_out = nullptr;
    __nv_bfloat16 *d_ref_lat = nullptr;
    __nv_bfloat16 *d_cond_lat[2] = {nullptr, nullptr};
    __nv_bfloat16 *d_clean_lat[2] = {nullptr, nullptr};
    __nv_bfloat16 *d_cond_tmp0 = nullptr, *d_cond_tmp1 = nullptr;
    __nv_bfloat16 *d_noise0 = nullptr;
    __nv_bfloat16 *d_eps[4] = {nullptr, nullptr, nullptr, nullptr};

    cudaMalloc(&d_ref_pix, frame_bytes);
    cudaMalloc(&d_enc_pix, 4 * frame_bytes);
    cudaMalloc(&d_dec_pix, 5 * frame_bytes);
    if (need_post) {
        cudaMalloc(&d_post_tmp, 5 * out_frame_bytes);
        cudaMalloc(&d_post_out, 5 * out_frame_bytes);
    }
    cudaMalloc(&d_ref_lat, one_lat_elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_cond_tmp0, one_lat_elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_cond_tmp1, one_lat_elems * sizeof(__nv_bfloat16));
    for (int s = 0; s < 2; ++s) {
        cudaMalloc(&d_cond_lat[s], 2 * one_lat_elems * sizeof(__nv_bfloat16));
        cudaMalloc(&d_clean_lat[s], 2 * one_lat_elems * sizeof(__nv_bfloat16));
    }
    cudaMalloc(&d_noise0, 2 * one_lat_elems * sizeof(__nv_bfloat16));
    for (int i = 0; i < 4; ++i) cudaMalloc(&d_eps[i], 2 * one_lat_elems * sizeof(__nv_bfloat16));
    cudaMemcpy(d_ref_pix, ref_rgb.data(), frame_bytes, cudaMemcpyHostToDevice);

    // Deterministic noise pool pre-uploaded on GPU (~30 MB) + pinned vid_rgb so ALL async H2D/D2D
    // copies are 100% non-blocking (zero implicit host-stream synchronization between vae_stream & dit_stream!).
    std::mt19937 rng(seed);
    const size_t noise_total_elems = (static_cast<size_t>(2) + std::max(0, max_seg_chunks - 1)) * 5 * one_lat_elems;
    std::vector<__nv_bfloat16> h_noise_all(noise_total_elems);
    fill_normal_bf16(rng, h_noise_all);
    __nv_bfloat16* d_noise_all = nullptr;
    cudaMalloc(&d_noise_all, noise_total_elems * sizeof(__nv_bfloat16));
    cudaMemcpy(d_noise_all, h_noise_all.data(), noise_total_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    std::vector<__nv_bfloat16*> d_noise_chunk(max_seg_chunks);
    {
        size_t off = 0;
        for (int cid = 0; cid < max_seg_chunks; ++cid) {
            d_noise_chunk[cid] = d_noise_all + off;
            off += ((cid == 0) ? 2 : 1) * 5 * one_lat_elems;
        }
    }
    const bool vid_registered = (cudaHostRegister(vid_rgb.data(), vid_rgb.size(), cudaHostRegisterReadOnly) == cudaSuccess);

    uint8_t* h_pinned_out = nullptr;
    cudaMallocHost(&h_pinned_out, 5 * out_frame_bytes);
    std::vector<uint8_t> out_rgb;
    if (use_segments) {
        // Pre-fill all frames with native-resolution original driving video so inactive/empty frames pass through cleanly!
        if (out_width == width && out_height == height) {
            out_rgb = vid_rgb;
        } else {
            int out_cnt = 0;
            out_rgb = decode_video_via_ffmpeg(input_video, out_width, out_height, orig_count, out_cnt);
            out_rgb.resize(static_cast<size_t>(out_pix_total) * out_frame_bytes);
        }
    } else {
        out_rgb.resize(static_cast<size_t>(out_pix_total) * out_frame_bytes);
    }

    auto encode_chunk_cond = [&](const uint8_t* src_base, int cid, __nv_bfloat16* dst_cond_cfhw, cudaStream_t st) {
        const size_t hw = static_cast<size_t>(lat_h) * lat_w;
        if (cid == 0) {
            // Encode latent 0 (1 frame) + latent 1 (4 frames) and concat into [16, 2, H_lat, W_lat]
            cudaMemcpyAsync(d_enc_pix, src_base, frame_bytes, cudaMemcpyHostToDevice, st);
            vae.encode_u8_to_latent(d_enc_pix, 1, height, width, d_cond_tmp0, st);
            cudaMemcpyAsync(d_enc_pix, src_base + frame_bytes, 4 * frame_bytes, cudaMemcpyHostToDevice, st);
            vae.encode_u8_to_latent(d_enc_pix, 4, height, width, d_cond_tmp1, st);
            // Pack [16, 1, hw] + [16, 1, hw] -> [16, 2, hw]
            cudaMemcpy2DAsync(dst_cond_cfhw, 2 * hw * sizeof(__nv_bfloat16),
                              d_cond_tmp0, hw * sizeof(__nv_bfloat16), hw * sizeof(__nv_bfloat16), 16,
                              cudaMemcpyDeviceToDevice, st);
            cudaMemcpy2DAsync(dst_cond_cfhw + hw, 2 * hw * sizeof(__nv_bfloat16),
                              d_cond_tmp1, hw * sizeof(__nv_bfloat16), hw * sizeof(__nv_bfloat16), 16,
                              cudaMemcpyDeviceToDevice, st);
        } else {
            // Latent index = cid + 1 -> pixel frames [1 + 4*cid .. 1 + 4*(cid+1))
            const int pix_start = 1 + 4 * cid;
            cudaMemcpyAsync(d_enc_pix, src_base + static_cast<size_t>(pix_start) * frame_bytes,
                            4 * frame_bytes, cudaMemcpyHostToDevice, st);
            vae.encode_u8_to_latent(d_enc_pix, 4, height, width, dst_cond_cfhw, st);
        }
    };

    auto run_dit_chunk = [&](int cid, const __nv_bfloat16* cond_lat, __nv_bfloat16* clean_out) {
        const size_t elems = ((cid == 0) ? 2 : 1) * one_lat_elems;
        const __nv_bfloat16* base = d_noise_chunk[cid];
        const __nv_bfloat16* eps_ptrs[4] = {base + 1 * elems, base + 2 * elems, base + 3 * elems, base + 4 * elems};
        dit.run_chunk(cid, d_ref_lat, cond_lat, base, eps_ptrs, clean_out, use_sage, dit_stream);
    };

    struct ChunkStat { int cid, frames; double enc_ms, dit_ms, dec_ms, wall_ms; };

    auto run_stream = [&](const uint8_t* src_base, uint8_t* dst_base, int keep_frames, int n_chunks,
                          std::vector<ChunkStat>& stats, double& total_s) {
        stats.clear();
        vae.clear_all_caches();
        dit.reset_kv_cache(dit_stream);
        vae.encode_u8_to_latent(d_ref_pix, 1, height, width, d_ref_lat, dit_stream);
        vae.clear_all_caches();
        cudaDeviceSynchronize();

        auto copy_clamped = [&](int cur_pos, int got_f) {
            const int avail = std::max(0, keep_frames - cur_pos);
            const int ncopy = std::min(got_f, avail);
            if (ncopy > 0) {
                std::memcpy(dst_base + static_cast<size_t>(cur_pos) * out_frame_bytes,
                            h_pinned_out, static_cast<size_t>(ncopy) * out_frame_bytes);
            }
        };

        auto t0_all = std::chrono::steady_clock::now();
        if (!async_overlap) {
            int cursor = 0;
            for (int cid = 0; cid < n_chunks; ++cid) {
                const int f = (cid == 0) ? 2 : 1;
                cudaDeviceSynchronize();
                auto t0 = std::chrono::steady_clock::now();
                encode_chunk_cond(src_base, cid, d_cond_lat[0], vae_stream);
                cudaStreamSynchronize(vae_stream);
                auto t1 = std::chrono::steady_clock::now();

                run_dit_chunk(cid, d_cond_lat[0], d_clean_lat[0]);
                cudaStreamSynchronize(dit_stream);
                auto t2 = std::chrono::steady_clock::now();

                int got_f = vae.decode_latent_to_u8(d_clean_lat[0], f, lat_h, lat_w, d_dec_pix, vae_stream);
                const uint8_t* d_final_pix = d_dec_pix;
                if (need_post) {
                    vae21_bicubic_cas_u8(d_dec_pix, d_post_tmp, d_post_out, got_f, height, width, out_height, out_width, cas_strength, vae_stream);
                    d_final_pix = d_post_out;
                }
                cudaMemcpyAsync(h_pinned_out, d_final_pix, static_cast<size_t>(got_f) * out_frame_bytes, cudaMemcpyDeviceToHost, vae_stream);
                cudaStreamSynchronize(vae_stream);
                copy_clamped(cursor, got_f);
                auto t3 = std::chrono::steady_clock::now();

                stats.push_back({cid, got_f,
                                 std::chrono::duration<double, std::milli>(t1 - t0).count(),
                                 std::chrono::duration<double, std::milli>(t2 - t1).count(),
                                 std::chrono::duration<double, std::milli>(t3 - t2).count(),
                                 std::chrono::duration<double, std::milli>(t3 - t0).count()});
                cursor += got_f;
            }
        } else {
            cudaEvent_t ev_enc[2], ev_dit[2], ev_dec[2];
            for (int s = 0; s < 2; ++s) {
                cudaEventCreateWithFlags(&ev_enc[s], cudaEventDisableTiming);
                cudaEventCreateWithFlags(&ev_dit[s], cudaEventDisableTiming);
                cudaEventCreateWithFlags(&ev_dec[s], cudaEventDisableTiming);
            }

            encode_chunk_cond(src_base, 0, d_cond_lat[0], vae_stream);
            cudaEventRecord(ev_enc[0], vae_stream);

            int prev_cid = -1, prev_cursor = 0, prev_got = 0, cursor = 0;
            auto t_prev = std::chrono::steady_clock::now();

            for (int cid = 0; cid < n_chunks; ++cid) {
                const int cur = cid & 1;
                const int nxt = (cid + 1) & 1;
                const int f = (cid == 0) ? 2 : 1;

                // 1. Queue next chunk's VAE encode on vae_stream before DiT
                if (cid + 1 < n_chunks) {
                    encode_chunk_cond(src_base, cid + 1, d_cond_lat[nxt], vae_stream);
                    cudaEventRecord(ev_enc[nxt], vae_stream);
                }

                // 2. Run current chunk's 4-step DiT on high-priority dit_stream concurrently!
                cudaStreamWaitEvent(dit_stream, ev_enc[cur], 0);
                run_dit_chunk(cid, d_cond_lat[cur], d_clean_lat[cur]);
                cudaEventRecord(ev_dit[cur], dit_stream);

                // 3. Drain previous chunk's decoded frames
                if (prev_cid >= 0) {
                    cudaEventSynchronize(ev_dec[prev_cid & 1]);
                    copy_clamped(prev_cursor, prev_got);
                    auto now = std::chrono::steady_clock::now();
                    double dt = std::chrono::duration<double, std::milli>(now - t_prev).count();
                    t_prev = now;
                    stats.push_back({prev_cid, prev_got, 0, 0, 0, dt});
                }

                // 4. Queue current chunk's VAE decode (+ optional GPU Bicubic+CAS upscale) on vae_stream
                cudaStreamWaitEvent(vae_stream, ev_dit[cur], 0);
                int got_f = vae.decode_latent_to_u8(d_clean_lat[cur], f, lat_h, lat_w, d_dec_pix, vae_stream);
                const uint8_t* d_final_pix = d_dec_pix;
                if (need_post) {
                    vae21_bicubic_cas_u8(d_dec_pix, d_post_tmp, d_post_out, got_f, height, width, out_height, out_width, cas_strength, vae_stream);
                    d_final_pix = d_post_out;
                }
                cudaMemcpyAsync(h_pinned_out, d_final_pix, static_cast<size_t>(got_f) * out_frame_bytes, cudaMemcpyDeviceToHost, vae_stream);
                cudaEventRecord(ev_dec[cur], vae_stream);

                prev_cid = cid;
                prev_cursor = cursor;
                prev_got = got_f;
                cursor += got_f;
            }
            if (prev_cid >= 0) {
                cudaEventSynchronize(ev_dec[prev_cid & 1]);
                copy_clamped(prev_cursor, prev_got);
                auto now = std::chrono::steady_clock::now();
                stats.push_back({prev_cid, prev_got, 0, 0, 0, std::chrono::duration<double, std::milli>(now - t_prev).count()});
            }
            for (int s = 0; s < 2; ++s) {
                cudaEventDestroy(ev_enc[s]);
                cudaEventDestroy(ev_dit[s]);
                cudaEventDestroy(ev_dec[s]);
            }
        }
        cudaDeviceSynchronize();
        total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count();
    };

    std::vector<ChunkStat> stats;
    double dummy_s = 0.0;
    auto tw0 = std::chrono::steady_clock::now();
    if (!active_segs.empty()) {
        for (int w = 0; w < warmup_runs; ++w) {
            std::vector<uint8_t> warm_dst(static_cast<size_t>(out_pix_total) * out_frame_bytes);
            run_stream(vid_rgb.data(), warm_dst.data(), out_pix_total, std::min(total_chunks, 7), stats, dummy_s);
        }
    }
    const double warmup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
    std::printf("[WARMUP] %.2fs\n", warmup_s);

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
            const bool seg_reg = (cudaHostRegister(seg_in.data(), seg_in.size(), cudaHostRegisterReadOnly) == cudaSuccess);
            std::vector<ChunkStat> seg_stats;
            double seg_s = 0.0;
            run_stream(seg_in.data(), out_rgb.data() + static_cast<size_t>(s) * out_frame_bytes, L, seg_chunks, seg_stats, seg_s);
            if (seg_reg) cudaHostUnregister(seg_in.data());
            total_s += seg_s;
            stats.insert(stats.end(), seg_stats.begin(), seg_stats.end());
            std::printf("[GATE] active segment [%d..%d] (%d frames -> %d chunks) in %.3fs (empty frames passed through)\n",
                        s, e, L, seg_chunks, seg_s);
        }
    }

    cudaMemGetInfo(&free_b, &total_b);
    const double vram_gib = (total_b - free_b) / (1024.0 * 1024.0 * 1024.0);

    double steady_ms = 0.0;
    int steady_frames = 0;
    for (size_t i = 0; i < stats.size(); ++i) {
        const auto& s = stats[i];
        if (i < 6 || i + 2 >= stats.size()) {
            if (!async_overlap) {
                std::printf("  chunk %02d (%df): enc=%.1fms dit=%.1fms dec=%.1fms wall=%.1fms (%.2f fps)\n",
                            s.cid, s.frames, s.enc_ms, s.dit_ms, s.dec_ms, s.wall_ms, s.frames * 1000.0 / s.wall_ms);
            } else {
                std::printf("  chunk %02d (%df): wall=%.1fms (%.2f fps)\n",
                            s.cid, s.frames, s.wall_ms, s.frames * 1000.0 / s.wall_ms);
            }
        }
        if (s.cid >= 2) {
            steady_ms += s.wall_ms;
            steady_frames += s.frames;
        }
    }

    const double steady_fps = (steady_ms > 0.0) ? (steady_frames * 1000.0 / steady_ms) : 0.0;
    const double mean_steady_ms = (stats.size() > 2) ? (steady_ms / (stats.size() - 2)) : 0.0;
    const double e2e_fps = out_pix_total / std::max(total_s, 1e-6);

    if (!out_mp4.empty()) {
        write_mp4_via_ffmpeg(out_mp4, out_rgb.data(), out_pix_total, out_width, out_height, fps);
    }

    std::printf("\n=== LOXI-EDIT NATIVE C++/CUDA SUMMARY ===\n");
    std::printf("{\n");
    std::printf("  \"gpu\": \"%s\",\n", prop.name);
    std::printf("  \"engine\": \"pure_cpp_cuda_fp8_%s\",\n", use_sage ? "sage_int8" : "fa2_bf16");
    std::printf("  \"vae_dim\": [%d, %d],\n", vae.enc_base_dim(), vae.dec_base_dim());
    std::printf("  \"width\": %d,\n", out_width);
    std::printf("  \"height\": %d,\n", out_height);
    std::printf("  \"infer_width\": %d,\n", width);
    std::printf("  \"infer_height\": %d,\n", height);
    std::printf("  \"cas\": %.2f,\n", cas_strength);
    std::printf("  \"cuda_graph\": %s,\n", use_cuda_graph ? "true" : "false");
    std::printf("  \"async_overlap\": %s,\n", async_overlap ? "true" : "false");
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

    if (vid_registered) cudaHostUnregister(vid_rgb.data());
    cudaFree(d_noise_all);
    cudaFreeHost(h_pinned_out);
    if (d_post_tmp) cudaFree(d_post_tmp);
    if (d_post_out) cudaFree(d_post_out);
    cudaFree(d_ref_pix); cudaFree(d_enc_pix); cudaFree(d_dec_pix);
    cudaFree(d_ref_lat); cudaFree(d_cond_tmp0); cudaFree(d_cond_tmp1);
    cudaFree(d_cond_lat[0]); cudaFree(d_cond_lat[1]);
    cudaFree(d_clean_lat[0]); cudaFree(d_clean_lat[1]);
    cudaFree(d_noise0);
    for (int i = 0; i < 4; ++i) cudaFree(d_eps[i]);
    cudaStreamDestroy(dit_stream);
    cudaStreamDestroy(vae_stream);
    return 0;
}
