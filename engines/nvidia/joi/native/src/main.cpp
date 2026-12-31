#include "cuda_ops.h"
#include "flash_decoder.h"
#include "recavsr_dit.h"
#include "recavsr_kernels.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

inline void ck_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

struct VideoInfo {
    int width = 0;
    int height = 0;
    double fps = 24.0;
};

VideoInfo probe_video(const std::string& path) {
    std::string cmd =
        "ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of csv=p=0 \"" + path + "\"";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) throw std::runtime_error("ffprobe failed to launch");
    char buf[256] = {};
    if (!fgets(buf, sizeof(buf), pipe)) {
        pclose(pipe);
        throw std::runtime_error("ffprobe returned no output for " + path);
    }
    pclose(pipe);
    VideoInfo info;
    int num = 24, den = 1;
    if (std::sscanf(buf, "%d,%d,%d/%d", &info.width, &info.height, &num, &den) < 2) {
        throw std::runtime_error(std::string("Cannot parse ffprobe output: ") + buf);
    }
    if (den > 0) info.fps = static_cast<double>(num) / static_cast<double>(den);
    return info;
}

std::vector<uint8_t> decode_video_rgb24(const std::string& path, int w, int h, int& num_frames) {
    std::string cmd =
        "ffmpeg -v error -i \"" + path + "\" -f rawvideo -pix_fmt rgb24 -";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) throw std::runtime_error("ffmpeg decode failed to launch");
    size_t frame_bytes = static_cast<size_t>(w) * h * 3;
    std::vector<uint8_t> data;
    std::vector<uint8_t> tmp(frame_bytes);
    num_frames = 0;
    while (true) {
        size_t got = fread(tmp.data(), 1, frame_bytes, pipe);
        if (got < frame_bytes) break;
        data.insert(data.end(), tmp.begin(), tmp.end());
        ++num_frames;
    }
    pclose(pipe);
    if (num_frames == 0) throw std::runtime_error("No frames decoded from " + path);
    return data;
}

void encode_video_with_audio(
    const std::vector<uint8_t>& rgb24, int num_frames, int w, int h, double fps,
    const std::string& src_audio_path, const std::string& out_mp4) {
    std::string tmp_v = out_mp4 + ".video_only.mp4";
    std::ostringstream enc_cmd;
    enc_cmd << "ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s " << w << "x" << h
            << " -r " << fps << " -i - -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p \""
            << tmp_v << "\"";
    FILE* pipe = popen(enc_cmd.str().c_str(), "w");
    if (!pipe) throw std::runtime_error("ffmpeg encode failed to launch");
    size_t expected = static_cast<size_t>(num_frames) * w * h * 3;
    if (fwrite(rgb24.data(), 1, expected, pipe) != expected) {
        pclose(pipe);
        throw std::runtime_error("ffmpeg encode short write");
    }
    int rc = pclose(pipe);
    if (rc != 0) throw std::runtime_error("ffmpeg encode exited non-zero");

    std::ostringstream mux_cmd;
    mux_cmd << "ffmpeg -y -v error -i \"" << tmp_v << "\" -i \"" << src_audio_path
            << "\" -map 0:v:0 -map 1:a:0? -c:v copy -c:a aac -b:a 192k -shortest \"" << out_mp4 << "\"";
    if (std::system(mux_cmd.str().c_str()) != 0) {
        throw std::runtime_error("ffmpeg mux failed");
    }
    std::remove(tmp_v.c_str());
}

void usage() {
    std::fprintf(stderr,
        "Usage: recavsr720_native --dit <recavsr720_fp8.safetensors> --decoder <flashdecoder.safetensors>\n"
        "                         --input <in_352p.mp4> --output <out_720p.mp4>\n"
        "                         [--metrics <out.json>] [--stage1-metrics <s1.json>]\n"
        "                         [--seed 1] [--alpha 0.25] [--no-warmup]\n");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string dit_path, dec_path, in_path, out_path, metrics_path, s1_metrics_path;
        uint64_t seed = 1;
        float ema_alpha = 0.25f;
        bool do_warmup = true;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[++i];
            };
            if (a == "--dit") dit_path = next();
            else if (a == "--decoder") dec_path = next();
            else if (a == "--input") in_path = next();
            else if (a == "--output") out_path = next();
            else if (a == "--metrics") metrics_path = next();
            else if (a == "--stage1-metrics") s1_metrics_path = next();
            else if (a == "--seed") seed = std::stoull(next());
            else if (a == "--alpha") ema_alpha = std::stof(next());
            else if (a == "--no-warmup") do_warmup = false;
            else {
                usage();
                return 2;
            }
        }
        if (dit_path.empty() || dec_path.empty() || in_path.empty() || out_path.empty()) {
            usage();
            return 2;
        }

        cudaDeviceProp prop{};
        ck_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        std::printf("[recavsr720_native] GPU: %s (SM%d%d, %.2f GiB)\n",
                    prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1073741824.0);

        VideoInfo vi = probe_video(in_path);
        int n_frames = 0;
        std::vector<uint8_t> in_rgb = decode_video_rgb24(in_path, vi.width, vi.height, n_frames);
        int H_out, W_out;
        if (vi.height > vi.width) { H_out = 1280; W_out = 720; }
        else if (vi.width > vi.height) { H_out = 720; W_out = 1280; }
        else { H_out = 720; W_out = 720; }

        int H_pad = H_out + ((-H_out % 32) + 32) % 32;
        int W_pad = W_out + ((-W_out % 32) + 32) % 32;
        int H_lat = H_pad / 16;
        int W_lat = W_pad / 16;
        std::printf("[recavsr720_native] Input %dx%d (%d frames @ %.2f fps) -> Output %dx%d (pad %dx%d)\n",
                    vi.width, vi.height, n_frames, vi.fps, W_out, H_out, W_pad, H_pad);

        cudaStream_t stream = nullptr;
        ck_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
        wearact::BlasContext blas;

        auto t_load0 = std::chrono::steady_clock::now();
        joi::ReCaVSRDiT dit;
        dit.load_fp8_safetensors(dit_path);
        dit.prepare(H_pad, W_pad, seed, stream);

        joi::FlashDecoderS decoder;
        decoder.load_safetensors(dec_path);
        decoder.prepare(H_lat, W_lat, H_out, W_out);
        ck_cuda(cudaStreamSynchronize(stream), "sync load");
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

        // Allocate pipeline GPU buffers
        constexpr int PREFIX_RGB = 21;
        constexpr int BODY_RGB = 8;
        uint8_t* d_in_u8 = nullptr;
        __nv_bfloat16* d_lq_cthw = nullptr;
        __nv_bfloat16* d_dec_latents = nullptr;
        float* d_dec_rgb = nullptr;
        float* d_ref_rgb = nullptr;
        float* d_wav_a = nullptr;
        float* d_wav_b = nullptr;
        float* d_wav_c = nullptr;
        float* d_wav_hi = nullptr;
        float* d_ema_state = nullptr;
        uint8_t* d_out_u8 = nullptr;

        ck_cuda(cudaMalloc(&d_in_u8, static_cast<size_t>(PREFIX_RGB) * vi.height * vi.width * 3), "d_in_u8");
        ck_cuda(cudaMalloc(&d_lq_cthw, static_cast<size_t>(3) * PREFIX_RGB * H_pad * W_pad * sizeof(__nv_bfloat16)), "d_lq_cthw");
        ck_cuda(cudaMalloc(&d_dec_latents, static_cast<size_t>(6) * H_lat * W_lat * 48 * sizeof(__nv_bfloat16)), "d_dec_latents");
        size_t four_f_elems = static_cast<size_t>(4) * 3 * H_out * W_out;
        ck_cuda(cudaMalloc(&d_dec_rgb, four_f_elems * sizeof(float)), "d_dec_rgb");
        ck_cuda(cudaMalloc(&d_ref_rgb, four_f_elems * sizeof(float)), "d_ref_rgb");
        ck_cuda(cudaMalloc(&d_wav_a, four_f_elems * sizeof(float)), "d_wav_a");
        ck_cuda(cudaMalloc(&d_wav_b, four_f_elems * sizeof(float)), "d_wav_b");
        ck_cuda(cudaMalloc(&d_wav_c, four_f_elems * sizeof(float)), "d_wav_c");
        ck_cuda(cudaMalloc(&d_wav_hi, four_f_elems * sizeof(float)), "d_wav_hi");
        ck_cuda(cudaMalloc(&d_ema_state, static_cast<size_t>(3) * H_out * W_out * sizeof(float)), "d_ema_state");
        ck_cuda(cudaMalloc(&d_out_u8, static_cast<size_t>(4) * H_out * W_out * 3), "d_out_u8");

        size_t free_b = 0, total_b = 0;
        ck_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        double vram_used_gib = static_cast<double>(total_b - free_b) / 1073741824.0;

        auto run_pass = [&](std::vector<uint8_t>* out_rgb_dest, double& dit_ms_tot, double& dec_ms_tot, double& wav_ms_tot,
                            double& first_block_s, int& num_blocks) {
            dit.reset(seed);
            decoder.reset();
            bool has_ema = false;
            dit_ms_tot = dec_ms_tot = wav_ms_tot = 0.0;
            first_block_s = 0.0;
            num_blocks = 0;

            int pos = 0;
            bool started = false;
            size_t in_frame_bytes = static_cast<size_t>(vi.height) * vi.width * 3;
            size_t out_frame_bytes = static_cast<size_t>(H_out) * W_out * 3;
            size_t lat_frame_elems = static_cast<size_t>(H_lat) * W_lat * 48;

            while (pos < n_frames) {
                int blk_need = started ? BODY_RGB : PREFIX_RGB;
                int F_lat = started ? 2 : 6;
                int valid = std::min(blk_need, n_frames - pos);
                started = true;

                auto tb0 = std::chrono::steady_clock::now();
                ck_cuda(cudaMemcpyAsync(
                    d_in_u8, in_rgb.data() + static_cast<size_t>(pos) * in_frame_bytes,
                    static_cast<size_t>(valid) * in_frame_bytes, cudaMemcpyHostToDevice, stream), "h2d in");
                joi::launch_prep_lq_block_bf16(
                    d_in_u8, d_lq_cthw, valid, blk_need, vi.height, vi.width, H_out, W_out, H_pad, W_pad, stream);

                auto td0 = std::chrono::steady_clock::now();
                dit.step(blas, d_lq_cthw, blk_need, d_dec_latents, stream);
                ck_cuda(cudaStreamSynchronize(stream), "sync dit");
                dit_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

                int remaining = valid;
                int t_off = 0;
                for (int lf = 0; lf < F_lat; ++lf) {
                    auto tdec0 = std::chrono::steady_clock::now();
                    int emitted = decoder.decode_step(
                        blas, d_dec_latents + static_cast<size_t>(lf) * lat_frame_elems,
                        d_lq_cthw, t_off, blk_need, d_dec_rgb, stream);
                    ck_cuda(cudaStreamSynchronize(stream), "sync dec");
                    dec_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tdec0).count();

                    int take = std::min(remaining, emitted);
                    if (take > 0) {
                        auto tw0 = std::chrono::steady_clock::now();
                        joi::launch_bicubic_u8_to_f32_nchw(
                            d_in_u8 + static_cast<size_t>(t_off) * in_frame_bytes,
                            d_ref_rgb, take, vi.height, vi.width, H_out, W_out, stream);
                        joi::launch_wavelet_ema_to_u8(
                            d_dec_rgb, d_ref_rgb, d_wav_a, d_wav_b, d_wav_c, d_wav_hi,
                            d_ema_state, &has_ema, d_out_u8, take, H_out, W_out, ema_alpha, stream);
                        if (out_rgb_dest) {
                            size_t old_sz = out_rgb_dest->size();
                            out_rgb_dest->resize(old_sz + static_cast<size_t>(take) * out_frame_bytes);
                            ck_cuda(cudaMemcpyAsync(
                                out_rgb_dest->data() + old_sz, d_out_u8,
                                static_cast<size_t>(take) * out_frame_bytes, cudaMemcpyDeviceToHost, stream), "d2h out");
                        }
                        ck_cuda(cudaStreamSynchronize(stream), "sync wav");
                        wav_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
                    }
                    t_off += emitted;
                    remaining -= take;
                }
                double blk_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
                if (num_blocks == 0) first_block_s = blk_s;
                ++num_blocks;
                pos += valid;
            }
        };

        if (do_warmup) {
            double wd, wdec, wwav, wfb;
            int wb;
            // Warm up 1 prefix + 1 body pass (or whole clip if short) on cuBLASLt heuristics
            int orig_n = n_frames;
            n_frames = std::min(orig_n, PREFIX_RGB + BODY_RGB);
            run_pass(nullptr, wd, wdec, wwav, wfb, wb);
            n_frames = orig_n;
        }

        std::vector<uint8_t> out_rgb;
        out_rgb.reserve(static_cast<size_t>(n_frames) * H_out * W_out * 3);
        double dit_ms = 0, dec_ms = 0, wav_ms = 0, first_blk_s = 0;
        int n_blks = 0;
        auto t_infer0 = std::chrono::steady_clock::now();
        run_pass(&out_rgb, dit_ms, dec_ms, wav_ms, first_blk_s, n_blks);
        double infer_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_infer0).count();

        ck_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo post");
        vram_used_gib = std::max(vram_used_gib, static_cast<double>(total_b - free_b) / 1073741824.0);

        encode_video_with_audio(out_rgb, n_frames, W_out, H_out, vi.fps, in_path, out_path);

        double sr_fps = static_cast<double>(n_frames) / std::max(infer_s, 1e-6);
        double dit_ms_per_blk = dit_ms / std::max(1, n_blks);
        double dec_ms_per_blk = dec_ms / std::max(1, n_blks);
        double wav_ms_per_blk = wav_ms / std::max(1, n_blks);

        std::printf(
            "[recavsr720_native] DONE %dx%d -> %dx%d (%d frames) | SR=%.2f fps (infer=%.2fs, load=%.2fs) | "
            "per-block: DiT=%.1fms Dec=%.1fms Wav=%.1fms | VRAM=%.2f GiB -> %s\n",
            vi.width, vi.height, W_out, H_out, n_frames, sr_fps, infer_s, load_s,
            dit_ms_per_blk, dec_ms_per_blk, wav_ms_per_blk, vram_used_gib, out_path.c_str());

        if (!metrics_path.empty()) {
            nlohmann::json s1 = nlohmann::json::object();
            if (!s1_metrics_path.empty()) {
                std::ifstream ifs(s1_metrics_path);
                if (ifs) ifs >> s1;
            }
            double s1_fps = s1.value("steady_fps", 0.0);
            double combined_fps = (s1_fps > 0.0) ? (1.0 / (1.0 / s1_fps + 1.0 / sr_fps)) : sr_fps;
            double s1_vram = s1.value("peak_vram_gib", 0.0);

            nlohmann::json m;
            m["engine"] = "LocAvatar Pure C++20/CUDA ReCaVSR-5B EMA-150 (FP8 + FlashDecoder-S + Wavelet-EMA)";
            m["gpu"] = std::string(prop.name);
            m["profile"] = "recavsr720";
            m["quantization"] = "FP8 E4M3 cuBLASLt + BF16 FlashDecoder-S (Pure C++/CUDA)";
            m["sr"] = "ReCaVSR-5B EMA-150 C++/CUDA (FP8 + Wavelet-EMA)";
            m["native_size"] = {vi.width, vi.height};
            m["output_size"] = {W_out, H_out};
            m["frames"] = n_frames;
            m["sr_fps"] = std::round(sr_fps * 100.0) / 100.0;
            m["sr_infer_s"] = std::round(infer_s * 100.0) / 100.0;
            m["sr_dit_ms_per_blk"] = std::round(dit_ms_per_blk * 10.0) / 10.0;
            m["sr_dec_ms_per_blk"] = std::round(dec_ms_per_blk * 10.0) / 10.0;
            m["sr_wav_ms_per_blk"] = std::round(wav_ms_per_blk * 10.0) / 10.0;
            m["sr_peak_vram_gib"] = std::round(vram_used_gib * 100.0) / 100.0;
            m["stage1_fps"] = s1_fps > 0 ? nlohmann::json(s1_fps) : nlohmann::json(nullptr);
            m["steady_fps"] = std::round(combined_fps * 100.0) / 100.0;
            m["e2e_fps"] = std::round(combined_fps * 100.0) / 100.0;
            m["ttff_s"] = std::round((s1.value("ttff_s", 0.0) + first_blk_s) * 1000.0) / 1000.0;
            m["peak_vram_gib"] = std::round(std::max(vram_used_gib, s1_vram) * 100.0) / 100.0;
            m["load_s"] = std::round(load_s * 100.0) / 100.0;
            m["video"] = out_path;
            std::ofstream ofs(metrics_path);
            ofs << m.dump(2) << "\n";
        }

        cudaFree(d_in_u8);
        cudaFree(d_lq_cthw);
        cudaFree(d_dec_latents);
        cudaFree(d_dec_rgb);
        cudaFree(d_ref_rgb);
        cudaFree(d_wav_a);
        cudaFree(d_wav_b);
        cudaFree(d_wav_c);
        cudaFree(d_wav_hi);
        cudaFree(d_ema_state);
        cudaFree(d_out_u8);
        cudaStreamDestroy(stream);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
