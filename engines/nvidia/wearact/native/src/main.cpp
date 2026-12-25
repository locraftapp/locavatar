#include "wan22_vae.h"
#include "wearact_dit.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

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
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using namespace wearact;

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

double compute_snr_bf16(const __nv_bfloat16* d_a, const __nv_bfloat16* d_b, size_t n, double& max_abs) {
    std::vector<__nv_bfloat16> ha(n), hb(n);
    cudaMemcpy(ha.data(), d_a, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    cudaMemcpy(hb.data(), d_b, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    double mse = 0.0, ref_pow = 0.0;
    max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = __bfloat162float(ha[i]);
        const double vb = __bfloat162float(hb[i]);
        const double d = std::abs(va - vb);
        if (d > max_abs) max_abs = d;
        mse += d * d;
        ref_pow += vb * vb;
    }
    return 10.0 * std::log10(std::max(ref_pow, 1e-12) / std::max(mse, 1e-12));
}

double compute_psnr_u8(const uint8_t* a, const uint8_t* b, size_t n) {
    double mse = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (static_cast<double>(a[i]) - static_cast<double>(b[i])) / 255.0;
        mse += d * d;
    }
    mse /= static_cast<double>(n);
    return -10.0 * std::log10(std::max(mse, 1e-12));
}

std::string resolve_ffmpeg_exe() {
    if (const char* env = std::getenv("FFMPEG_PATH")) {
        if (*env && std::filesystem::exists(env)) return std::string(env);
    }
    return "ffmpeg";
}

// Shell-escape quotes safely for ffmpeg popen on Linux and Windows.
std::string sh_quote(const std::string& s) {
#ifdef _WIN32
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
#else
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
#endif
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

// Read RGB24 frames [N, H, W, 3] via ffmpeg (cover-crop for video, aspect-fit pad=0 for reference image).
std::vector<uint8_t> read_rgb_via_ffmpeg(
    const std::string& path, int W, int H, int max_frames, bool pad_mode, int& out_frames) {
    std::string vf = pad_mode
        ? ("scale=" + std::to_string(W) + ":" + std::to_string(H) +
           ":force_original_aspect_ratio=decrease,pad=" + std::to_string(W) + ":" + std::to_string(H) +
           ":(ow-iw)/2:(oh-ih)/2:black")
        : ("scale=" + std::to_string(W) + ":" + std::to_string(H) +
           ":force_original_aspect_ratio=increase,crop=" + std::to_string(W) + ":" + std::to_string(H));
    std::string cmd = sh_quote(resolve_ffmpeg_exe()) + " -v error -i " + sh_quote(path) + " -vf " + sh_quote(vf);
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
    std::string cmd = sh_quote(resolve_ffmpeg_exe()) + " -y -v error -f rawvideo -pix_fmt rgb24 -s " +
                      std::to_string(W) + "x" + std::to_string(H) +
                      " -r " + std::to_string(fps) +
                      " -i - -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart " + sh_quote(path);
    FILE* pipe = open_pipe_write(cmd);
    if (!pipe) throw std::runtime_error("Failed to run ffmpeg for output: " + path);
    const size_t total = static_cast<size_t>(num_frames) * W * H * 3;
    size_t written = std::fwrite(rgb, 1, total, pipe);
    int rc = close_pipe(pipe);
    if (written != total || rc != 0) {
        throw std::runtime_error("ffmpeg write failed for: " + path);
    }
}

void fill_normal_bf16(std::mt19937& rng, std::vector<__nv_bfloat16>& host_buf) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto& v : host_buf) v = __float2bfloat16(dist(rng));
}

int run_parity_mode(
    const std::string& dit_ckpt,
    const std::string& vae_enc_path,
    const std::string& vae_dec_path,
    const std::string& dump_path) {
    WearActDiT dit;
    dit.load_fp8_safetensors(dit_ckpt);
    Wan22Vae vae;
    vae.load(vae_enc_path, vae_dec_path);

    SafetensorsFile dump;
    if (!dump.open(dump_path)) throw std::runtime_error("Cannot open parity dump: " + dump_path);

    const auto& ref_meta = dump.meta("ref_latent");
    const int num_ref = static_cast<int>(ref_meta.shape[1]);
    const int lat_h = static_cast<int>(ref_meta.shape[3]);
    const int lat_w = static_cast<int>(ref_meta.shape[4]);
    const int H = lat_h * 16;
    const int W = lat_w * 16;

    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    // 1. Verify VAE Encoder parity on ref + chunks 0..5
    std::printf("\n=== PARITY 1: Native cuDNN 9 Wan2.2 Causal VAE Encoder (%dx%d) ===\n", H, W);
    uint8_t* d_pix = nullptr;
    __nv_bfloat16* d_lat = nullptr;
    cudaMalloc(&d_pix, static_cast<size_t>(8) * H * W * 3);
    cudaMalloc(&d_lat, static_cast<size_t>(2) * 48 * lat_h * lat_w * sizeof(__nv_bfloat16));

    // Reference image encode
    {
        const void* ref_pix_h = dump.data_ptr("ref_pix");
        __nv_bfloat16* d_ref_expected = static_cast<__nv_bfloat16*>(dump.upload_cuda("ref_latent", DType::BF16));
        cudaMemcpyAsync(d_pix, ref_pix_h, static_cast<size_t>(H) * W * 3, cudaMemcpyHostToDevice, stream);
        vae.encode_u8_to_latent(d_pix, 1, H, W, true, false, d_lat, stream);
        cudaStreamSynchronize(stream);
        double max_abs = 0.0;
        double snr = compute_snr_bf16(d_lat, d_ref_expected, static_cast<size_t>(48) * lat_h * lat_w, max_abs);
        std::printf("  ref_img  : SNR vs PyTorch = %5.2f dB | max_abs=%.4f\n", snr, max_abs);
        cudaFree(d_ref_expected);
    }

    // Warmup + benchmark streaming encoder chunks 0..5
    for (int pass = 0; pass < 2; ++pass) {
        vae.clear_encoder_cache();
        if (pass == 1) std::printf("  --- Streaming Encoder Steady Timing ---\n");
        for (int ci = 0; ci < 6; ++ci) {
            const bool is_first = (ci == 0);
            const int n_pix = is_first ? 5 : 8;
            const void* pix_h = dump.data_ptr("pix_" + std::to_string(ci));
            __nv_bfloat16* d_src_exp = static_cast<__nv_bfloat16*>(dump.upload_cuda("src_" + std::to_string(ci), DType::BF16));

            cudaStreamSynchronize(stream);
            auto t0 = std::chrono::steady_clock::now();
            cudaMemcpyAsync(d_pix, pix_h, static_cast<size_t>(n_pix) * H * W * 3, cudaMemcpyHostToDevice, stream);
            vae.encode_u8_to_latent(d_pix, n_pix, H, W, is_first, true, d_lat, stream);
            cudaStreamSynchronize(stream);
            auto t1 = std::chrono::steady_clock::now();

            if (pass == 1) {
                double max_abs = 0.0;
                double snr = compute_snr_bf16(d_lat, d_src_exp, static_cast<size_t>(2) * 48 * lat_h * lat_w, max_abs);
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::printf("  chunk %02d (%df): enc_ms=%6.2f ms | SNR vs PyTorch = %5.2f dB | max_abs=%.4f\n",
                            ci, n_pix, ms, snr, max_abs);
            }
            cudaFree(d_src_exp);
        }
    }

    // 2. Verify LightVAE 64-ch Decoder parity on chunks 0..5
    std::printf("\n=== PARITY 2: Native cuDNN 9 LightVAE 64-ch Decoder (%dx%d) ===\n", H, W);
    uint8_t* d_dec = nullptr;
    cudaMalloc(&d_dec, static_cast<size_t>(8) * H * W * 3);
    std::vector<uint8_t> h_dec(static_cast<size_t>(8) * H * W * 3);

    for (int pass = 0; pass < 2; ++pass) {
        vae.clear_decoder_cache();
        if (pass == 1) std::printf("  --- Streaming LightVAE Decoder Steady Timing ---\n");
        for (int ci = 0; ci < 6; ++ci) {
            const bool is_first = (ci == 0);
            const int n_pix = is_first ? 5 : 8;
            __nv_bfloat16* d_clean_in = static_cast<__nv_bfloat16*>(dump.upload_cuda("clean_" + std::to_string(ci), DType::BF16));
            const uint8_t* dec_exp = static_cast<const uint8_t*>(dump.data_ptr("dec_" + std::to_string(ci)));

            cudaStreamSynchronize(stream);
            auto t0 = std::chrono::steady_clock::now();
            int got_f = vae.decode_latent_to_u8(d_clean_in, 2, lat_h, lat_w, is_first, d_dec, H, W, stream);
            cudaMemcpyAsync(h_dec.data(), d_dec, static_cast<size_t>(got_f) * H * W * 3, cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            auto t1 = std::chrono::steady_clock::now();

            if (pass == 1) {
                double psnr = compute_psnr_u8(h_dec.data(), dec_exp, static_cast<size_t>(n_pix) * H * W * 3);
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::printf("  chunk %02d (%df): dec_ms=%6.2f ms | PSNR vs PyTorch LightVAE = %5.2f dB\n",
                            ci, got_f, ms, psnr);
            }
            cudaFree(d_clean_in);
        }
    }

    cudaFree(d_dec);
    cudaFree(d_lat);
    cudaFree(d_pix);
    cudaStreamDestroy(stream);
    return 0;
}

constexpr uint32_t kLiveMagic = 0x57414354u;  // "WACT"
constexpr uint32_t kCmdChunk = 1u;
constexpr uint32_t kCmdReset = 2u;
constexpr uint32_t kCmdQuit = 3u;
constexpr uint32_t kRespError = 0xFFu;

bool read_exact(FILE* fp, void* dst, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        size_t r = std::fread(p + got, 1, n - got, fp);
        if (r == 0) return false;
        got += r;
    }
    return true;
}

bool write_exact(FILE* fp, const void* src, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t sent = 0;
    while (sent < n) {
        size_t w = std::fwrite(p + sent, 1, n - sent, fp);
        if (w == 0) return false;
        sent += w;
    }
    std::fflush(fp);
    return true;
}

std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c >= 0x20) out.push_back(static_cast<char>(c));
    }
    return out;
}

int run_live_worker_mode(
    const std::string& dit_ckpt,
    const std::string& vae_enc_path,
    const std::string& vae_dec_path,
    const std::string& cond_path,
    const std::string& ref_image,
    int width,
    int height,
    int seed) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (dit_ckpt.empty() || vae_enc_path.empty() || vae_dec_path.empty() || cond_path.empty() || ref_image.empty()) {
        std::fprintf(stderr, "[live-worker] Missing required model/ref arguments.\n");
        return 2;
    }
    if ((width % 16) != 0 || (height % 16) != 0 || width < 64 || height < 64) {
        std::fprintf(stderr, "[live-worker] Width/height must be multiples of 16 (%dx%d).\n", width, height);
        return 2;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    WearActDiT dit;
    dit.load_fp8_safetensors(dit_ckpt);
    Wan22Vae vae;
    vae.load(vae_enc_path, vae_dec_path);

    SafetensorsFile cond_sf;
    if (!cond_sf.open(cond_path)) throw std::runtime_error("Cannot open cond safetensors: " + cond_path);
    __nv_bfloat16* d_prompt = static_cast<__nv_bfloat16*>(cond_sf.upload_cuda("prompt_embeds", DType::BF16));

    int n_ref_f = 0;
    auto ref_rgb = read_rgb_via_ffmpeg(ref_image, width, height, 1, true, n_ref_f);

    const int lat_h = height / 16;
    const int lat_w = width / 16;
    const int block = 2;
    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
    const size_t lat_elems = static_cast<size_t>(block) * 48 * lat_h * lat_w;

    int low_p = 0, high_p = 0;
    cudaDeviceGetStreamPriorityRange(&low_p, &high_p);
    cudaStream_t dit_stream = nullptr, vae_stream = nullptr;
    cudaStreamCreateWithPriority(&dit_stream, cudaStreamNonBlocking, high_p);
    cudaStreamCreateWithFlags(&vae_stream, cudaStreamNonBlocking);

    dit.prepare(lat_h, lat_w, 1, dit_stream);
    dit.set_prompt_embeds(d_prompt, dit_stream);
    cudaDeviceSynchronize();

    uint8_t* d_ref_pix = nullptr;
    uint8_t* d_enc_pix = nullptr;
    uint8_t* d_dec_pix = nullptr;
    __nv_bfloat16* d_ref_lat = nullptr;
    __nv_bfloat16* d_src_lat = nullptr;
    __nv_bfloat16* d_clean_lat = nullptr;
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_noise = nullptr;

    cuda_check(cudaMalloc(&d_ref_pix, frame_bytes), "live d_ref_pix");
    cuda_check(cudaMalloc(&d_enc_pix, 8 * frame_bytes), "live d_enc_pix");
    cuda_check(cudaMalloc(&d_dec_pix, 8 * frame_bytes), "live d_dec_pix");
    cuda_check(cudaMalloc(&d_ref_lat, static_cast<size_t>(48) * lat_h * lat_w * sizeof(__nv_bfloat16)), "live d_ref_lat");
    cuda_check(cudaMalloc(&d_src_lat, lat_elems * sizeof(__nv_bfloat16)), "live d_src_lat");
    cuda_check(cudaMalloc(&d_clean_lat, lat_elems * sizeof(__nv_bfloat16)), "live d_clean_lat");
    cuda_check(cudaMalloc(&d_x, lat_elems * sizeof(__nv_bfloat16)), "live d_x");
    cuda_check(cudaMalloc(&d_noise, lat_elems * sizeof(__nv_bfloat16)), "live d_noise");

    uint8_t* h_pinned_in = nullptr;
    uint8_t* h_pinned_out = nullptr;
    cuda_check(cudaMallocHost(&h_pinned_in, 8 * frame_bytes), "live h_pinned_in");
    cuda_check(cudaMallocHost(&h_pinned_out, 8 * frame_bytes), "live h_pinned_out");

    std::vector<__nv_bfloat16> h_noise_buf(lat_elems);
    std::mt19937 rng(seed);

    auto commit_ref_rgb = [&](const uint8_t* rgb) {
        vae.clear_all_caches();
        dit.reset_kv_cache();
        cuda_check(cudaMemcpy(d_ref_pix, rgb, frame_bytes, cudaMemcpyHostToDevice), "H2D live ref");
        vae.encode_u8_to_latent(d_ref_pix, 1, height, width, true, false, d_ref_lat, dit_stream);
        dit.commit_reference(d_ref_lat, dit_stream);
        vae.clear_all_caches();
        cuda_check(cudaDeviceSynchronize(), "sync live commit_ref");
    };

    commit_ref_rgb(ref_rgb.data());

    const auto steps_first = dit.schedule(true);
    const auto steps_steady = dit.schedule(false);

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const double vram_gib = (total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);

    std::fprintf(
        stdout,
        "{\"type\":\"ready\",\"width\":%d,\"height\":%d,\"first_chunk_frames\":5,\"steady_chunk_frames\":8,"
        "\"gpu\":\"%s\",\"vram_used_gib\":%.2f,\"load_s\":%.2f}\n",
        width,
        height,
        json_escape_str(prop.name).c_str(),
        vram_gib,
        load_s);
    std::fflush(stdout);

    uint32_t chunk_idx = 0;
    uint32_t req_hdr[3] = {0, 0, 0};
    while (read_exact(stdin, req_hdr, sizeof(req_hdr))) {
        const uint32_t magic = req_hdr[0];
        const uint32_t cmd = req_hdr[1];
        const uint32_t param = req_hdr[2];
        if (magic != kLiveMagic) {
            std::fprintf(stderr, "[live-worker] Invalid header magic: 0x%08x\n", magic);
            break;
        }
        if (cmd == kCmdQuit) {
            break;
        }
        if (cmd == kCmdReset) {
            if (param > 0) {
                if (param != frame_bytes) {
                    std::fprintf(stderr, "[live-worker] Reset ref size mismatch: %u != %zu\n", param, frame_bytes);
                    break;
                }
                if (!read_exact(stdin, ref_rgb.data(), frame_bytes)) break;
            }
            rng.seed(seed);
            commit_ref_rgb(ref_rgb.data());
            chunk_idx = 0;
            cudaMemGetInfo(&free_b, &total_b);
            uint32_t ack[6] = {
                kLiveMagic, kCmdReset, 0u, 0u, 0u,
                static_cast<uint32_t>((total_b - free_b) / (1024 * 1024))
            };
            if (!write_exact(stdout, ack, sizeof(ack))) break;
            continue;
        }
        if (cmd != kCmdChunk) {
            std::fprintf(stderr, "[live-worker] Unknown command: %u\n", cmd);
            break;
        }

        const bool is_first = (chunk_idx == 0);
        const uint32_t expected_pix = is_first ? 5u : 8u;
        const uint32_t in_frames = param;
        if (in_frames == 0 || in_frames > expected_pix) {
            std::fprintf(stderr, "[live-worker] Invalid frame count %u (expected 1..%u)\n", in_frames, expected_pix);
            uint32_t err_hdr[6] = {kLiveMagic, kRespError, chunk_idx, 0u, 0u, 0u};
            write_exact(stdout, err_hdr, sizeof(err_hdr));
            break;
        }
        const size_t in_bytes = static_cast<size_t>(in_frames) * frame_bytes;
        if (!read_exact(stdin, h_pinned_in, in_bytes)) break;
        // Pad short tail chunk with its last frame so VAE/DiT sees exact 5 or 8 frames.
        for (uint32_t pf = in_frames; pf < expected_pix; ++pf) {
            std::memcpy(
                h_pinned_in + static_cast<size_t>(pf) * frame_bytes,
                h_pinned_in + static_cast<size_t>(in_frames - 1) * frame_bytes,
                frame_bytes);
        }

        auto t0 = std::chrono::steady_clock::now();
        cuda_check(cudaMemcpyAsync(d_enc_pix, h_pinned_in, static_cast<size_t>(expected_pix) * frame_bytes,
                                   cudaMemcpyHostToDevice, vae_stream), "live H2D in");
        vae.encode_u8_to_latent(d_enc_pix, static_cast<int>(expected_pix), height, width, is_first, true, d_src_lat, vae_stream);
        cuda_check(cudaStreamSynchronize(vae_stream), "live sync enc");

        const auto& steps = is_first ? steps_first : steps_steady;
        const int sf = 1 + static_cast<int>(chunk_idx) * block;
        fill_normal_bf16(rng, h_noise_buf);
        cuda_check(cudaMemcpyAsync(d_x, h_noise_buf.data(), lat_elems * sizeof(__nv_bfloat16),
                                   cudaMemcpyHostToDevice, dit_stream), "live H2D x0");
        for (size_t si = 0; si < steps.size(); ++si) {
            dit.denoise_step(d_x, d_src_lat, steps[si], sf, static_cast<int>(si), d_clean_lat, false, dit_stream);
            if (si + 1 < steps.size()) {
                fill_normal_bf16(rng, h_noise_buf);
                cuda_check(cudaMemcpyAsync(d_noise, h_noise_buf.data(), lat_elems * sizeof(__nv_bfloat16),
                                           cudaMemcpyHostToDevice, dit_stream), "live H2D noise");
                launch_add_noise(d_clean_lat, d_noise, d_x, dit.sigma_for_timestep(steps[si + 1]),
                                 static_cast<int64_t>(lat_elems), dit_stream);
            }
        }
        dit.commit_chunk(d_clean_lat, sf, false, dit_stream);
        cuda_check(cudaStreamSynchronize(dit_stream), "live sync dit");

        vae.decode_latent_to_u8(d_clean_lat, block, lat_h, lat_w, is_first, d_dec_pix, height, width, vae_stream);
        cuda_check(cudaMemcpyAsync(h_pinned_out, d_dec_pix, in_bytes, cudaMemcpyDeviceToHost, vae_stream), "live D2H out");
        cuda_check(cudaStreamSynchronize(vae_stream), "live sync dec");
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        cudaMemGetInfo(&free_b, &total_b);
        const uint32_t vram_mib = static_cast<uint32_t>((total_b - free_b) / (1024 * 1024));
        const uint32_t wall_x10 = static_cast<uint32_t>(std::max(1.0, std::round(wall_ms * 10.0)));
        uint32_t resp_hdr[6] = {kLiveMagic, kCmdChunk, chunk_idx, in_frames, wall_x10, vram_mib};
        if (!write_exact(stdout, resp_hdr, sizeof(resp_hdr))) break;
        if (!write_exact(stdout, h_pinned_out, in_bytes)) break;
        chunk_idx++;
    }

    cudaFreeHost(h_pinned_in);
    cudaFreeHost(h_pinned_out);
    cudaFree(d_ref_pix);
    cudaFree(d_enc_pix);
    cudaFree(d_dec_pix);
    cudaFree(d_ref_lat);
    cudaFree(d_src_lat);
    cudaFree(d_clean_lat);
    cudaFree(d_x);
    cudaFree(d_noise);
    cudaFree(d_prompt);
    cudaStreamDestroy(dit_stream);
    cudaStreamDestroy(vae_stream);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string dit_ckpt, vae_enc, vae_dec, cond_path, input_video, ref_image, out_mp4, parity_dump;
    int width = 480, height = 832, max_frames = 125, seed = 42, warmup_runs = 1;
    double fps = 22.0;
    bool async_overlap = true;
    bool live_worker = false;
    // In pure C++20, DiT kernel launch overhead is already ~1.2 ms/chunk (0.5%), whereas
    // concurrent cudaGraphLaunch on dit_stream + cuDNN 9 on vae_stream can corrupt chunk 3
    // (the first full-window graph replay). Keep eager C++ launches as the safe default
    // (35.4 FPS steady / 33.74 FPS e2e, 10.69 GiB VRAM) and allow opt-in --cuda-graph in serial mode.
    bool use_cuda_graph = false;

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
        else if (a == "--verify-parity") parity_dump = need("--verify-parity");
        else if (a == "--width") width = std::stoi(need("--width"));
        else if (a == "--height") height = std::stoi(need("--height"));
        else if (a == "--max-frames") max_frames = std::stoi(need("--max-frames"));
        else if (a == "--fps") fps = std::stod(need("--fps"));
        else if (a == "--seed") seed = std::stoi(need("--seed"));
        else if (a == "--warmup") warmup_runs = std::stoi(need("--warmup"));
        else if (a == "--no-overlap") async_overlap = false;
        else if (a == "--no-cuda-graph") use_cuda_graph = false;
        else if (a == "--cuda-graph") use_cuda_graph = true;
        else if (a == "--live-worker") live_worker = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }
    if (async_overlap && use_cuda_graph) {
        std::fprintf(stderr, "[WARN] Disabling --cuda-graph under 2-stream async overlap to prevent concurrent stream artifacts.\n");
        use_cuda_graph = false;
    }

    if (!parity_dump.empty()) {
        return run_parity_mode(dit_ckpt, vae_enc, vae_dec, parity_dump);
    }

    if (live_worker) {
        return run_live_worker_mode(dit_ckpt, vae_enc, vae_dec, cond_path, ref_image, width, height, seed);
    }

    if (dit_ckpt.empty() || vae_enc.empty() || vae_dec.empty() || cond_path.empty() ||
        input_video.empty() || ref_image.empty()) {
        std::fprintf(stderr,
            "Usage: %s --dit <fp8.safetensors> --vae-enc <enc.safetensors> --vae-dec <lightvae.safetensors>\n"
            "          --cond <prompt_embeds.safetensors> --input-video <in.mp4> --ref-image <ref.png>\n"
            "          [--out-mp4 <out.mp4>] [--width 480] [--height 832] [--max-frames 125]\n"
            "          [--no-overlap] [--no-cuda-graph] [--verify-parity <dump.safetensors>]\n",
            argv[0]);
        return 2;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    WearActDiT dit;
    dit.load_fp8_safetensors(dit_ckpt);
    Wan22Vae vae;
    vae.load(vae_enc, vae_dec);

    SafetensorsFile cond_sf;
    if (!cond_sf.open(cond_path)) throw std::runtime_error("Cannot open cond safetensors: " + cond_path);
    __nv_bfloat16* d_prompt = static_cast<__nv_bfloat16*>(cond_sf.upload_cuda("prompt_embeds", DType::BF16));

    int n_vid = 0, n_ref_f = 0;
    auto vid_rgb = read_rgb_via_ffmpeg(input_video, width, height, max_frames, false, n_vid);
    auto ref_rgb = read_rgb_via_ffmpeg(ref_image, width, height, 1, true, n_ref_f);

    const int lat_h = height / 16;
    const int lat_w = width / 16;
    const int block = 2;
    const int orig_count = n_vid;

    // Pad video frames to match WearAct chunk boundary (1 + 4*(block-1) + k*(4*block)) = 5 + 8*k
    const int pad_needed = (orig_count <= 5) ? (5 - orig_count) : ((8 - ((orig_count - 5) % 8)) % 8);
    const size_t frame_bytes = static_cast<size_t>(width) * height * 3;
    for (int p = 0; p < pad_needed; ++p) {
        vid_rgb.insert(vid_rgb.end(), vid_rgb.end() - frame_bytes, vid_rgb.end());
    }
    const int total_pix = orig_count + pad_needed;
    const int total_chunks = 1 + (total_pix - 5) / 8;

    int low_p = 0, high_p = 0;
    cudaDeviceGetStreamPriorityRange(&low_p, &high_p);
    cudaStream_t dit_stream = nullptr, vae_stream = nullptr;
    cudaStreamCreateWithPriority(&dit_stream, cudaStreamNonBlocking, high_p);
    cudaStreamCreateWithFlags(&vae_stream, cudaStreamNonBlocking);

    dit.prepare(lat_h, lat_w, 1, dit_stream);
    dit.set_prompt_embeds(d_prompt, dit_stream);
    cudaDeviceSynchronize();
    auto t_load1 = std::chrono::steady_clock::now();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();
    std::printf("[LOAD] %.2fs | vram_used=%.2f GiB | video=%dx%d (%d frames -> %d chunks)\n",
                load_s, (total_b - free_b) / (1024.0 * 1024.0 * 1024.0), width, height, orig_count, total_chunks);

    // Pre-allocate reusable device buffers
    const size_t lat_elems = static_cast<size_t>(block) * 48 * lat_h * lat_w;
    uint8_t* d_ref_pix = nullptr;
    uint8_t* d_enc_pix = nullptr;
    uint8_t* d_dec_pix = nullptr;
    __nv_bfloat16* d_ref_lat = nullptr;
    __nv_bfloat16* d_src_lat[2] = {nullptr, nullptr};
    __nv_bfloat16* d_clean_lat[2] = {nullptr, nullptr};
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_noise = nullptr;

    cudaMalloc(&d_ref_pix, frame_bytes);
    cudaMalloc(&d_enc_pix, 8 * frame_bytes);
    cudaMalloc(&d_dec_pix, 8 * frame_bytes);
    cudaMalloc(&d_ref_lat, static_cast<size_t>(48) * lat_h * lat_w * sizeof(__nv_bfloat16));
    for (int s = 0; s < 2; ++s) {
        cudaMalloc(&d_src_lat[s], lat_elems * sizeof(__nv_bfloat16));
        cudaMalloc(&d_clean_lat[s], lat_elems * sizeof(__nv_bfloat16));
    }
    cudaMalloc(&d_x, lat_elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_noise, lat_elems * sizeof(__nv_bfloat16));
    cudaMemcpy(d_ref_pix, ref_rgb.data(), frame_bytes, cudaMemcpyHostToDevice);

    // Pre-generate deterministic Gaussian noise buffers on host for reproducible runs
    std::mt19937 rng(seed);
    std::vector<std::vector<__nv_bfloat16>> noise_pool(total_chunks * 4, std::vector<__nv_bfloat16>(lat_elems));
    for (auto& nv : noise_pool) fill_normal_bf16(rng, nv);

    uint8_t* h_pinned_in = nullptr;
    uint8_t* h_pinned_out = nullptr;
    cudaMallocHost(&h_pinned_in, 8 * frame_bytes);
    cudaMallocHost(&h_pinned_out, 8 * frame_bytes);

    std::vector<uint8_t> out_rgb(static_cast<size_t>(orig_count) * frame_bytes);

    struct ChunkStat { int ci, frames; double enc_ms, dit_ms, dec_ms, wall_ms; };

    auto run_stream = [&](int n_chunks, std::vector<ChunkStat>& stats, double& total_s) {
        stats.clear();
        vae.clear_all_caches();
        dit.reset_kv_cache();

        vae.encode_u8_to_latent(d_ref_pix, 1, height, width, true, false, d_ref_lat, dit_stream);
        dit.commit_reference(d_ref_lat, dit_stream);
        vae.clear_all_caches();
        cudaDeviceSynchronize();

        const auto steps_first = dit.schedule(true);
        const auto steps_steady = dit.schedule(false);

        auto run_dit_chunk = [&](int ci, const __nv_bfloat16* src_lat, __nv_bfloat16* clean_out) {
            const auto& steps = (ci == 0) ? steps_first : steps_steady;
            const int sf = 1 + ci * block;
            cudaMemcpyAsync(d_x, noise_pool[ci * 4].data(), lat_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, dit_stream);
            for (size_t si = 0; si < steps.size(); ++si) {
                dit.denoise_step(d_x, src_lat, steps[si], sf, static_cast<int>(si), clean_out, use_cuda_graph, dit_stream);
                if (si + 1 < steps.size()) {
                    cudaMemcpyAsync(d_noise, noise_pool[ci * 4 + 1 + si].data(), lat_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, dit_stream);
                    launch_add_noise(clean_out, d_noise, d_x, dit.sigma_for_timestep(steps[si + 1]), static_cast<int64_t>(lat_elems), dit_stream);
                }
            }
            dit.commit_chunk(clean_out, sf, use_cuda_graph, dit_stream);
        };

        auto t0_all = std::chrono::steady_clock::now();

        if (!async_overlap) {
            int cursor = 0;
            for (int ci = 0; ci < n_chunks; ++ci) {
                const bool is_first = (ci == 0);
                const int n_pix = is_first ? 5 : 8;
                const int valid_n = std::min(n_pix, std::max(0, orig_count - cursor));

                cudaDeviceSynchronize();
                auto t0 = std::chrono::steady_clock::now();
                std::memcpy(h_pinned_in, vid_rgb.data() + static_cast<size_t>(cursor) * frame_bytes, n_pix * frame_bytes);
                cudaMemcpyAsync(d_enc_pix, h_pinned_in, n_pix * frame_bytes, cudaMemcpyHostToDevice, vae_stream);
                vae.encode_u8_to_latent(d_enc_pix, n_pix, height, width, is_first, true, d_src_lat[0], vae_stream);
                cudaStreamSynchronize(vae_stream);
                auto t1 = std::chrono::steady_clock::now();

                run_dit_chunk(ci, d_src_lat[0], d_clean_lat[0]);
                cudaStreamSynchronize(dit_stream);
                auto t2 = std::chrono::steady_clock::now();

                vae.decode_latent_to_u8(d_clean_lat[0], block, lat_h, lat_w, is_first, d_dec_pix, height, width, vae_stream);
                cudaMemcpyAsync(h_pinned_out, d_dec_pix, valid_n * frame_bytes, cudaMemcpyDeviceToHost, vae_stream);
                cudaStreamSynchronize(vae_stream);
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
        } else {
            cudaEvent_t ev_enc[2], ev_dit[2], ev_dec[2];
            for (int s = 0; s < 2; ++s) {
                cudaEventCreateWithFlags(&ev_enc[s], cudaEventDisableTiming);
                cudaEventCreateWithFlags(&ev_dit[s], cudaEventDisableTiming);
                cudaEventCreateWithFlags(&ev_dec[s], cudaEventDisableTiming);
            }

            // Enqueue chunk 0 encode on vae_stream
            std::memcpy(h_pinned_in, vid_rgb.data(), 5 * frame_bytes);
            cudaMemcpyAsync(d_enc_pix, h_pinned_in, 5 * frame_bytes, cudaMemcpyHostToDevice, vae_stream);
            vae.encode_u8_to_latent(d_enc_pix, 5, height, width, true, true, d_src_lat[0], vae_stream);
            cudaEventRecord(ev_enc[0], vae_stream);

            int prev_ci = -1, prev_cursor = 0, prev_valid = 0;
            auto t_prev = std::chrono::steady_clock::now();
            int cursor = 0;

            for (int ci = 0; ci < n_chunks; ++ci) {
                const int cur_slot = ci & 1;
                const int nxt_slot = (ci + 1) & 1;
                const bool is_first = (ci == 0);
                const int n_pix = is_first ? 5 : 8;
                const int valid_n = std::min(n_pix, std::max(0, orig_count - cursor));

                // 1. Queue next chunk's VAE encode on vae_stream BEFORE DiT!
                if (ci + 1 < n_chunks) {
                    const int nxt_cursor = cursor + n_pix;
                    cudaMemcpyAsync(d_enc_pix, vid_rgb.data() + static_cast<size_t>(nxt_cursor) * frame_bytes,
                                    8 * frame_bytes, cudaMemcpyHostToDevice, vae_stream);
                    vae.encode_u8_to_latent(d_enc_pix, 8, height, width, false, true, d_src_lat[nxt_slot], vae_stream);
                    cudaEventRecord(ev_enc[nxt_slot], vae_stream);
                }

                // 2. Run current chunk's DiT on high-priority dit_stream concurrently!
                cudaStreamWaitEvent(dit_stream, ev_enc[cur_slot], 0);
                run_dit_chunk(ci, d_src_lat[cur_slot], d_clean_lat[cur_slot]);
                cudaEventRecord(ev_dit[cur_slot], dit_stream);

                // 3. Drain previous chunk's decoded frames
                if (prev_ci >= 0) {
                    cudaEventSynchronize(ev_dec[prev_ci & 1]);
                    std::memcpy(out_rgb.data() + static_cast<size_t>(prev_cursor) * frame_bytes,
                                h_pinned_out, prev_valid * frame_bytes);
                    auto now = std::chrono::steady_clock::now();
                    double dt = std::chrono::duration<double, std::milli>(now - t_prev).count();
                    t_prev = now;
                    stats.push_back({prev_ci, prev_valid, 0, 0, 0, dt});
                }

                // 4. Queue current chunk's LightVAE decode on vae_stream
                cudaStreamWaitEvent(vae_stream, ev_dit[cur_slot], 0);
                vae.decode_latent_to_u8(d_clean_lat[cur_slot], block, lat_h, lat_w, is_first, d_dec_pix, height, width, vae_stream);
                cudaMemcpyAsync(h_pinned_out, d_dec_pix, valid_n * frame_bytes, cudaMemcpyDeviceToHost, vae_stream);
                cudaEventRecord(ev_dec[cur_slot], vae_stream);

                prev_ci = ci;
                prev_cursor = cursor;
                prev_valid = valid_n;
                cursor += n_pix;
            }

            if (prev_ci >= 0) {
                cudaEventSynchronize(ev_dec[prev_ci & 1]);
                std::memcpy(out_rgb.data() + static_cast<size_t>(prev_cursor) * frame_bytes,
                            h_pinned_out, prev_valid * frame_bytes);
                auto now = std::chrono::steady_clock::now();
                double dt = std::chrono::duration<double, std::milli>(now - t_prev).count();
                stats.push_back({prev_ci, prev_valid, 0, 0, 0, dt});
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
    for (int w = 0; w < warmup_runs; ++w) {
        run_stream(std::min(total_chunks, 6), stats, dummy_s);
    }
    auto tw1 = std::chrono::steady_clock::now();
    std::printf("[WARMUP] %.2fs\n", std::chrono::duration<double>(tw1 - tw0).count());

    double total_s = 0.0;
    run_stream(total_chunks, stats, total_s);

    cudaMemGetInfo(&free_b, &total_b);
    const double peak_vram_gib = (total_b - free_b) / (1024.0 * 1024.0 * 1024.0);

    for (size_t i = 0; i < stats.size(); ++i) {
        if (i < 4 || i + 2 >= stats.size()) {
            const auto& c = stats[i];
            if (!async_overlap) {
                std::printf("  chunk %02d (%df): enc=%.1fms dit=%.1fms dec=%.1fms wall=%.1fms (%.2f fps)\n",
                            c.ci, c.frames, c.enc_ms, c.dit_ms, c.dec_ms, c.wall_ms, c.frames * 1000.0 / std::max(c.wall_ms, 1e-6));
            } else {
                std::printf("  chunk %02d (%df): wall=%.1fms (%.2f fps)\n",
                            c.ci, c.frames, c.wall_ms, c.frames * 1000.0 / std::max(c.wall_ms, 1e-6));
            }
        }
    }

    const size_t s_begin = (stats.size() > 3) ? 2 : 1;
    const size_t s_end = (async_overlap && stats.size() > 4) ? (stats.size() - 1) : stats.size();
    int steady_frames = 0;
    double steady_ms = 0.0;
    for (size_t i = s_begin; i < s_end; ++i) {
        steady_frames += stats[i].frames;
        steady_ms += stats[i].wall_ms;
    }
    const double steady_fps = steady_frames * 1000.0 / std::max(steady_ms, 1e-6);
    const double e2e_fps = orig_count / std::max(total_s, 1e-6);

    if (!out_mp4.empty()) {
        write_mp4_via_ffmpeg(out_mp4, out_rgb.data(), orig_count, width, height, fps);
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("\n=== NATIVE C++/CUDA SUMMARY ===\n{\n"
                "  \"gpu\": \"%s\",\n"
                "  \"engine\": \"pure_cpp_cuda_fp8_cudnn9\",\n"
                "  \"async_overlap\": %s,\n"
                "  \"cuda_graph\": %s,\n"
                "  \"frames\": %d,\n"
                "  \"total_s\": %.3f,\n"
                "  \"e2e_fps\": %.2f,\n"
                "  \"steady_fps\": %.2f,\n"
                "  \"mean_steady_ms\": %.1f,\n"
                "  \"vram_used_gib\": %.2f\n"
                "}\n",
                prop.name,
                async_overlap ? "true" : "false",
                use_cuda_graph ? "true" : "false",
                orig_count, total_s, e2e_fps, steady_fps,
                steady_ms / std::max<size_t>(1, s_end - s_begin),
                peak_vram_gib);

    cudaFreeHost(h_pinned_in);
    cudaFreeHost(h_pinned_out);
    cudaFree(d_ref_pix);
    cudaFree(d_enc_pix);
    cudaFree(d_dec_pix);
    cudaFree(d_ref_lat);
    cudaFree(d_src_lat[0]);
    cudaFree(d_src_lat[1]);
    cudaFree(d_clean_lat[0]);
    cudaFree(d_clean_lat[1]);
    cudaFree(d_x);
    cudaFree(d_noise);
    cudaFree(d_prompt);
    cudaStreamDestroy(dit_stream);
    cudaStreamDestroy(vae_stream);
    return 0;
}
