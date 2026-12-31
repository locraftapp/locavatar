#include "cuda_ops.h"
#include "flash_decoder.h"
#include "joi_h3_dit.h"
#include "joi_h3_kernels.h"
#include "nanovsr_native.h"
#include "recavsr_dit.h"
#include "recavsr_kernels.h"
#include "taeh3_decoder.h"

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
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

using Clock = std::chrono::steady_clock;
double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

void write_wav_f32_32k(const std::string& path, const std::vector<float>& pcm, int channels, int samples) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open WAV for writing: " + path);
    int sr = 32000;
    int bits = 16;
    int byte_rate = sr * channels * (bits / 8);
    int block_align = channels * (bits / 8);
    int data_bytes = samples * channels * 2;
    int riff_size = 36 + data_bytes;

    auto w4 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    auto w2 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };

    f.write("RIFF", 4); w4(riff_size); f.write("WAVE", 4);
    f.write("fmt ", 4); w4(16); w2(1); w2(static_cast<uint16_t>(channels));
    w4(sr); w4(byte_rate); w2(static_cast<uint16_t>(block_align)); w2(bits);
    f.write("data", 4); w4(data_bytes);

    std::vector<int16_t> s16(static_cast<size_t>(samples) * channels);
    for (int i = 0; i < samples; ++i) {
        for (int c = 0; c < channels; ++c) {
            float v = pcm[static_cast<size_t>(c) * samples + i];
            v = std::max(-1.0f, std::min(1.0f, v));
            s16[static_cast<size_t>(i) * channels + c] = static_cast<int16_t>(std::lrintf(v * 32767.0f));
        }
    }
    f.write(reinterpret_cast<const char*>(s16.data()), s16.size() * 2);
}

FILE* open_ffmpeg_writer(const std::string& out_mp4, const std::string& wav_path, int W, int H, double fps) {
    std::ostringstream oss;
    oss << "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s " << W << "x" << H
        << " -r " << fps << " -i pipe:0 -i \"" << wav_path << "\""
        << " -map 0:v:0 -map 1:a:0 -c:v libx264 -preset fast -crf 16 -pix_fmt yuv420p"
        << " -c:a aac -b:a 128k -movflags +faststart -shortest \"" << out_mp4 << "\"";
    FILE* fp = popen(oss.str().c_str(), "w");
    if (!fp) throw std::runtime_error("Cannot start ffmpeg encoder");
    return fp;
}

double current_vram_gib() {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
}

double free_vram_gib() {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    return static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0);
}

void print_usage() {
    std::fprintf(stderr,
        "Usage: joi_native --h3-weights <joi_44l_w4a8.safetensors> --sample <sample.safetensors> --output <out.mp4>\n"
        "                  [--taeh3 <taeh3.safetensors>] [--vae taeh3|fast8|sol24|full36] [--h3-vae <vae.safetensors>]\n"
        "                  [--h3-api-lib <libh3_api.so>] [--mode h3only352|recavsr720|nanovsr2x]\n"
        "                  [--recavsr-dit <recavsr720_fp8.safetensors>] [--recavsr-dec <flashdecoder.safetensors>]\n"
        "                  [--nanovsr <nanovsr_644k_x4.safetensors>] [--cas 0.00] [--metrics <out.json>]\n"
        "                  [--history 2] [--sink 1] [--clean-interval 3] [--reuse 32]\n"
        "                  [--seed 42] [--alpha 0.25] [--no-warmup] [--force-sequential] [--save-latents <lat.f32>]\n");
}

struct H3VaeBridge {
    void* dl = nullptr;
    void* handle = nullptr;
    using CreateFn = void* (*)(const char*, int, int, int);
    using DecodeFn = int (*)(void*, const float*, int, int, int, int, uint8_t*);
    using DestroyFn = void (*)(void*);
    CreateFn create_fn = nullptr;
    DecodeFn decode_fn = nullptr;
    DestroyFn destroy_fn = nullptr;

    void open(const std::string& lib_path, const std::string& vae_path, int tile_size, int h_lat, int w_lat) {
        std::vector<std::string> cands;
        if (!lib_path.empty()) cands.push_back(lib_path);
        cands.push_back("/root/locraft/locavatar/build-sm89-h3/engines/nvidia/h3/libh3_api.so");
        cands.push_back("./build-sm89-h3/engines/nvidia/h3/libh3_api.so");
        for (const auto& p : cands) {
            dl = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (dl) break;
        }
        if (!dl) throw std::runtime_error(std::string("Cannot dlopen libh3_api.so: ") + (dlerror() ? dlerror() : "unknown"));
        create_fn = reinterpret_cast<CreateFn>(dlsym(dl, "h3_vae_bridge_create"));
        decode_fn = reinterpret_cast<DecodeFn>(dlsym(dl, "h3_vae_bridge_decode_all_rgb24"));
        destroy_fn = reinterpret_cast<DestroyFn>(dlsym(dl, "h3_vae_bridge_destroy"));
        if (!create_fn || !decode_fn || !destroy_fn) {
            throw std::runtime_error("libh3_api.so missing h3_vae_bridge_* symbols");
        }
        handle = create_fn(vae_path.c_str(), tile_size, h_lat, w_lat);
        if (!handle) throw std::runtime_error("h3_vae_bridge_create failed for " + vae_path);
    }

    int decode_all(const float* lat_thwc, int T, int H, int W, int max_frames, uint8_t* out_rgb) {
        return decode_fn(handle, lat_thwc, T, H, W, max_frames, out_rgb);
    }

    void close() {
        if (handle && destroy_fn) {
            destroy_fn(handle);
            handle = nullptr;
        }
        if (dl) {
            dlclose(dl);
            dl = nullptr;
        }
    }
    ~H3VaeBridge() { close(); }
};

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string h3_path, taeh3_path, h3_vae_path, h3_api_lib, sample_path, out_mp4, metrics_path, save_latents_path;
        std::string recavsr_dit_path, recavsr_dec_path, nanovsr_path;
        std::string mode = "recavsr720";
        std::string vae_kind = "taeh3";
        joi::JoiScheduleConfig cfg;
        float alpha = 0.25f;
        float cas_strength = -1.0f;  // auto: 0.30 for nanovsr2x, 0.0 otherwise
        bool do_warmup = true;
        bool force_seq = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[++i];
            };
            if (a == "--h3-weights") h3_path = next();
            else if (a == "--taeh3") taeh3_path = next();
            else if (a == "--vae") vae_kind = next();
            else if (a == "--h3-vae") h3_vae_path = next();
            else if (a == "--h3-api-lib") h3_api_lib = next();
            else if (a == "--sample") sample_path = next();
            else if (a == "--output") out_mp4 = next();
            else if (a == "--metrics") metrics_path = next();
            else if (a == "--save-latents") save_latents_path = next();
            else if (a == "--mode") mode = next();
            else if (a == "--recavsr-dit") recavsr_dit_path = next();
            else if (a == "--recavsr-dec") recavsr_dec_path = next();
            else if (a == "--nanovsr") nanovsr_path = next();
            else if (a == "--cas") cas_strength = std::stof(next());
            else if (a == "--history") cfg.history = std::stoi(next());
            else if (a == "--sink") cfg.sink = std::stoi(next());
            else if (a == "--clean-interval") cfg.clean_interval = std::stoi(next());
            else if (a == "--reuse") cfg.reuse_count = std::stoi(next());
            else if (a == "--seed") cfg.seed = std::stoull(next());
            else if (a == "--alpha") alpha = std::stof(next());
            else if (a == "--no-warmup") do_warmup = false;
            else if (a == "--force-sequential") force_seq = true;
            else if (a == "-h" || a == "--help") { print_usage(); return 0; }
            else throw std::runtime_error("Unknown arg: " + a);
        }

        if (h3_path.empty() || sample_path.empty() || out_mp4.empty()) {
            print_usage();
            return 2;
        }
        bool use_taeh3 = (vae_kind == "taeh3");
        bool use_fast8 = (vae_kind == "fast8");
        bool use_sol24 = (vae_kind == "sol24");
        bool use_full36 = (vae_kind == "full36");
        if (!use_taeh3 && !use_fast8 && !use_sol24 && !use_full36) {
            throw std::runtime_error("--vae must be taeh3, fast8, sol24, or full36");
        }
        if (use_taeh3 && taeh3_path.empty()) {
            throw std::runtime_error("--taeh3 is required when --vae taeh3");
        }
        if ((use_fast8 || use_sol24 || use_full36) && h3_vae_path.empty()) {
            throw std::runtime_error("--h3-vae is required when --vae fast8|sol24|full36");
        }

        bool use_recavsr = (mode == "recavsr720");
        bool use_nanovsr = (mode == "nanovsr2x");
        bool use_s2 = use_recavsr || use_nanovsr;
        if (use_recavsr && (recavsr_dit_path.empty() || recavsr_dec_path.empty())) {
            throw std::runtime_error("--recavsr-dit and --recavsr-dec are required for --mode recavsr720");
        }
        if (use_nanovsr && nanovsr_path.empty()) {
            throw std::runtime_error("--nanovsr is required for --mode nanovsr2x");
        }
        if (cas_strength < 0.0f) {
            cas_strength = 0.0f;
        }

        cudaDeviceProp prop{};
        ck_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        std::printf("[joi_native] GPU: %s (SM%d%d, %.2f GiB) | mode=%s | vae=%s | cas=%.2f\n",
                    prop.name, prop.major, prop.minor,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                    mode.c_str(), vae_kind.c_str(), cas_strength);

        cudaStream_t stream = nullptr;
        ck_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
        wearact::BlasContext bf16_blas;
        joi::Int8BlasContext i8_blas;

        auto t_load0 = Clock::now();
        joi::JoiConditioningSample sample = joi::JoiH3DiT::load_sample(sample_path);
        int H_352 = sample.latent_h * 16;
        int W_352 = sample.latent_w * 16;
        int H_out = use_recavsr ? ((H_352 == W_352) ? 720 : ((H_352 > W_352) ? 1280 : 720))
                  : (use_nanovsr ? (H_352 * 2) : H_352);
        int W_out = use_recavsr ? ((H_352 == W_352) ? 720 : ((H_352 > W_352) ? 720 : 1280))
                  : (use_nanovsr ? (W_352 * 2) : W_352);
        int H_pad = ((H_out + 31) / 32) * 32;
        int W_pad = ((W_out + 31) / 32) * 32;

        std::printf("[joi_native] Sample: latent=%dx%dx%d (352p=%dx%d -> out=%dx%d), audio_t=%d, text=%d\n",
                    sample.video_t, sample.latent_h, sample.latent_w, W_352, H_352, W_out, H_out,
                    sample.audio_t, sample.text_len);

        // Write driving audio WAV next to out_mp4 (Joi-C1-Avatar AUDIO_SAMPLE_RATE = 32000 Hz)
        std::string wav_path = out_mp4 + ".audio.wav";
        write_wav_f32_32k(wav_path, sample.input_audio, sample.input_audio_channels, sample.input_audio_samples);

        // Load Stage 1: 44L H3 W4A8 + optional TAEH3
        joi::JoiH3DiT h3_dit;
        h3_dit.load_safetensors(h3_path);
        h3_dit.prepare_clip(bf16_blas, i8_blas, sample, cfg, stream);

        std::unique_ptr<joi::TAEH3DecoderNative> taeh3;
        if (use_taeh3) {
            taeh3 = std::make_unique<joi::TAEH3DecoderNative>();
            taeh3->load_safetensors(taeh3_path);
            taeh3->prepare(sample.latent_h, sample.latent_w, 5);
        }

        double s1_load_s = elapsed_s(t_load0);
        double s1_vram_gib = current_vram_gib();
        double free_after_s1 = free_vram_gib();
        std::printf("[joi_native] Stage-1 ready in %.2fs | VRAM=%.2f GiB (free=%.2f GiB)\n",
                    s1_load_s, s1_vram_gib, free_after_s1);

        // Decide co-resident vs sequential for Stage 2 / H3 VAE
        double needed_s2_gib = use_recavsr ? ((H_out > W_out || W_out > H_out) ? 9.0 : 7.8)
                             : (use_nanovsr ? 0.6 : 0.0);
        double needed_vae_gib = use_full36 ? 4.4 : (use_sol24 ? 3.2 : (use_fast8 ? 1.8 : 0.0));
        bool co_resident = !force_seq && (free_after_s1 >= needed_s2_gib + needed_vae_gib);
        std::printf("[joi_native] Pipeline mode: %s\n",
                    !use_s2 ? (co_resident ? "STAGE-1 ONLY (CO-RESIDENT)" : "STAGE-1 ONLY (SEQUENTIAL VAE)")
                            : (co_resident ? "CO-RESIDENT GPU-to-GPU" : "IN-PROCESS SEQUENTIAL RAW-RGB"));

        // Allocate Stage-1 chunk latent + 17-frame GPU RGB buffer
        float* d_chunk_lat = nullptr;
        uint8_t* d_chunk_rgb = nullptr;
        ck_cuda(cudaMalloc(&d_chunk_lat, static_cast<size_t>(24) * 5 * sample.latent_h * sample.latent_w * sizeof(float)), "d_chunk_lat");
        if (use_taeh3) {
            ck_cuda(cudaMalloc(&d_chunk_rgb, static_cast<size_t>(17) * H_352 * W_352 * 3), "d_chunk_rgb");
        }

        // Optional Stage-2 & H3 VAE objects
        std::unique_ptr<joi::ReCaVSRDiT> sr_dit;
        std::unique_ptr<joi::FlashDecoderS> sr_dec;
        std::unique_ptr<joi::NanoVSRNative> nanovsr;
        H3VaeBridge h3_vae_bridge;
        double s2_load_s = 0.0;

        auto init_h3_vae = [&]() {
            if (!use_fast8 && !use_sol24 && !use_full36) return;
            // Disable H3VideoVAE's internal CAS when NanoVSR upscales to 2x!
            if (use_nanovsr) setenv("H3_DETAIL_SHARPEN", "0.0", 1);
            int tile = (use_fast8 || use_full36) ? 16 : 48;
            h3_vae_bridge.open(h3_api_lib, h3_vae_path, tile, sample.latent_h, sample.latent_w);
        };

        auto init_stage2 = [&]() {
            auto t0 = Clock::now();
            if (use_recavsr) {
                sr_dit = std::make_unique<joi::ReCaVSRDiT>();
                sr_dit->load_fp8_safetensors(recavsr_dit_path);
                sr_dit->prepare(H_pad, W_pad, 1, stream);
                sr_dec = std::make_unique<joi::FlashDecoderS>();
                sr_dec->load_safetensors(recavsr_dec_path);
                sr_dec->prepare(H_pad / 16, W_pad / 16, H_out, W_out);
            } else if (use_nanovsr) {
                nanovsr = std::make_unique<joi::NanoVSRNative>();
                nanovsr->load_safetensors(nanovsr_path);
                nanovsr->prepare(H_352, W_352, 16);
            }
            ck_cuda(cudaStreamSynchronize(stream), "stage2 init sync");
            s2_load_s = elapsed_s(t0);
        };

        if (co_resident) {
            init_h3_vae();
            if (use_s2) init_stage2();
        }

        // Warmup Stage-1 (autotunes all cuBLASLt INT8 GEMM shapes!)
        int n_chunks = h3_dit.num_chunks();
        if (do_warmup) {
            std::printf("[joi_native] Warming up Stage-1 (%d chunks) ...\n", std::min(2, n_chunks));
            int w_chunks = std::min(2, n_chunks);
            for (int c = 0; c < w_chunks; ++c) {
                int tc = h3_dit.run_chunk(bf16_blas, i8_blas, c, d_chunk_lat, stream);
                if (use_taeh3) {
                    taeh3->decode_chunk(bf16_blas, d_chunk_lat, tc, (c == w_chunks - 1), d_chunk_rgb, stream);
                }
            }
            ck_cuda(cudaStreamSynchronize(stream), "warmup sync");
            h3_dit.reset_to_prefix(stream);
            if (use_taeh3) taeh3->reset();
        }

        // Run Stage-1 measured pass
        int expected_frames = 0;
        std::vector<uint8_t> raw_352p_frames;
        size_t frame352_bytes = static_cast<size_t>(H_352) * W_352 * 3;
        raw_352p_frames.reserve(static_cast<size_t>(200) * frame352_bytes);
        bool collect_latents = (!save_latents_path.empty() || !use_taeh3);
        std::vector<float> saved_latents_thwc;
        if (collect_latents) {
            saved_latents_thwc.reserve(static_cast<size_t>(sample.video_t) * sample.latent_h * sample.latent_w * 24);
        }

        double s1_dit_ms = 0.0, s1_vae_ms = 0.0, ttff_s = 0.0;
        double peak_vram_gib = current_vram_gib();

        cudaEvent_t ev0, ev1, ev2;
        ck_cuda(cudaEventCreate(&ev0), "ev0");
        ck_cuda(cudaEventCreate(&ev1), "ev1");
        ck_cuda(cudaEventCreate(&ev2), "ev2");

        auto t_s1_start = Clock::now();
        for (int c = 0; c < n_chunks; ++c) {
            bool is_last = (c + 1 == n_chunks);
            ck_cuda(cudaEventRecord(ev0, stream), "ev0 rec");
            int tc = h3_dit.run_chunk(bf16_blas, i8_blas, c, d_chunk_lat, stream);
            ck_cuda(cudaEventRecord(ev1, stream), "ev1 rec");
            int nf = 0;
            if (use_taeh3) {
                nf = taeh3->decode_chunk(bf16_blas, d_chunk_lat, tc, is_last, d_chunk_rgb, stream);
            }
            ck_cuda(cudaEventRecord(ev2, stream), "ev2 rec");
            ck_cuda(cudaEventSynchronize(ev2), "ev2 sync");

            float d_ms = 0.0f, v_ms = 0.0f;
            cudaEventElapsedTime(&d_ms, ev0, ev1);
            cudaEventElapsedTime(&v_ms, ev1, ev2);
            s1_dit_ms += d_ms;
            s1_vae_ms += v_ms;
            if (c == 0) ttff_s = elapsed_s(t_s1_start);
            peak_vram_gib = std::max(peak_vram_gib, current_vram_gib());

            if (use_taeh3) {
                size_t old_sz = raw_352p_frames.size();
                raw_352p_frames.resize(old_sz + static_cast<size_t>(nf) * frame352_bytes);
                ck_cuda(cudaMemcpy(raw_352p_frames.data() + old_sz, d_chunk_rgb,
                                   static_cast<size_t>(nf) * frame352_bytes, cudaMemcpyDeviceToHost), "d2h rgb352");
                expected_frames += nf;
            }
            if (collect_latents) {
                int H_l = sample.latent_h, W_l = sample.latent_w;
                std::vector<float> cthw(static_cast<size_t>(24) * tc * H_l * W_l);
                ck_cuda(cudaMemcpy(cthw.data(), d_chunk_lat, cthw.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h lat");
                size_t base = saved_latents_thwc.size();
                saved_latents_thwc.resize(base + cthw.size());
                for (int t = 0; t < tc; ++t) {
                    for (int y = 0; y < H_l; ++y) {
                        for (int x = 0; x < W_l; ++x) {
                            size_t dst = base + ((static_cast<size_t>(t) * H_l + y) * W_l + x) * 24;
                            for (int ch = 0; ch < 24; ++ch) {
                                saved_latents_thwc[dst + ch] = cthw[((static_cast<size_t>(ch) * tc + t) * H_l + y) * W_l + x];
                            }
                        }
                    }
                }
            }
        }
        if (!save_latents_path.empty()) {
            std::ofstream lf(save_latents_path, std::ios::binary);
            lf.write(reinterpret_cast<const char*>(saved_latents_thwc.data()), saved_latents_thwc.size() * sizeof(float));
            std::printf("[joi_native] Saved latents [T=%d, H=%d, W=%d, C=24] -> %s\n",
                        sample.video_t, sample.latent_h, sample.latent_w, save_latents_path.c_str());
        }

        // If using FAST8 / Sol-24L H3 Video VAE, decode all latents on GPU via libh3_api bridge!
        if (!use_taeh3) {
            if (!co_resident) {
                cudaFree(d_chunk_lat); d_chunk_lat = nullptr;
                h3_dit.release_all();
                init_h3_vae();
            }
            int vae_total_f = ((sample.video_t - 2) / 5) * 17 + 5;
            raw_352p_frames.resize(static_cast<size_t>(vae_total_f) * frame352_bytes);
            auto t_vae0 = Clock::now();
            expected_frames = h3_vae_bridge.decode_all(
                saved_latents_thwc.data(), sample.video_t, sample.latent_h, sample.latent_w,
                vae_total_f, raw_352p_frames.data());
            if (expected_frames <= 0) throw std::runtime_error("H3VideoVAE bridge decode failed");
            s1_vae_ms = elapsed_s(t_vae0) * 1000.0;
            peak_vram_gib = std::max(peak_vram_gib, current_vram_gib());
            if (!co_resident) {
                h3_vae_bridge.close();
            }
        }

        double s1_infer_s = (s1_dit_ms + s1_vae_ms) / 1000.0;
        double s1_fps = static_cast<double>(expected_frames) / std::max(s1_infer_s, 1e-6);
        std::printf("[joi_native] Stage-1 DONE %dx%d (%d frames) | %.2f fps (DiT=%.2fs, VAE[%s]=%.2fs, TTFF=%.3fs, VRAM=%.2f GiB)\n",
                    W_352, H_352, expected_frames, s1_fps,
                    s1_dit_ms / 1000.0, vae_kind.c_str(), s1_vae_ms / 1000.0, ttff_s, peak_vram_gib);

        // Trim to exact frame count matching audio duration (32000 Hz -> 24 fps)
        int target_frames = std::min(expected_frames, static_cast<int>(std::llround(static_cast<double>(sample.input_audio_samples) / 32000.0 * 24.0)));
        if (target_frames <= 0) target_frames = expected_frames;

        double s2_infer_s = 0.0, s2_fps = 0.0, s2_dit_ms = 0.0, s2_dec_ms = 0.0;
        double s2_vram_gib = 0.0;

        if (!use_s2) {
            FILE* enc = open_ffmpeg_writer(out_mp4, wav_path, W_352, H_352, 24.0);
            fwrite(raw_352p_frames.data(), frame352_bytes, target_frames, enc);
            pclose(enc);
        } else if (use_nanovsr) {
            if (!co_resident) {
                if (d_chunk_lat) { cudaFree(d_chunk_lat); d_chunk_lat = nullptr; }
                if (d_chunk_rgb) { cudaFree(d_chunk_rgb); d_chunk_rgb = nullptr; }
                h3_dit.release_all();
                h3_vae_bridge.close();
                init_stage2();
            }
            // Overlapped sliding window (step=12, pad=2 on both sides -> win<=16) so every emitted frame has
            // bidirectional temporal context in NanoVSR (eliminates the 1.48x sharpness pulse at window tails!).
            constexpr int kStep = 12;
            constexpr int kPad = 2;
            constexpr int kWin = kStep + 2 * kPad;
            size_t out_frame_bytes = static_cast<size_t>(H_out) * W_out * 3;
            uint8_t* d_in_u8 = nullptr;
            uint8_t* d_out_u8 = nullptr;
            ck_cuda(cudaMalloc(&d_in_u8, static_cast<size_t>(kWin) * frame352_bytes), "nv d_in_u8");
            ck_cuda(cudaMalloc(&d_out_u8, static_cast<size_t>(kWin) * out_frame_bytes), "nv d_out_u8");

            // Warmup 1 small window
            if (do_warmup) {
                int wf = std::min(4, target_frames);
                ck_cuda(cudaMemcpyAsync(d_in_u8, raw_352p_frames.data(), static_cast<size_t>(wf) * frame352_bytes, cudaMemcpyHostToDevice, stream), "nv warm");
                nanovsr->upscale_2x_u8(bf16_blas, d_in_u8, d_out_u8, wf, cas_strength, stream);
                ck_cuda(cudaStreamSynchronize(stream), "nv warm sync");
            }

            FILE* enc = open_ffmpeg_writer(out_mp4, wav_path, W_out, H_out, 24.0);
            std::vector<uint8_t> h_in_win(static_cast<size_t>(kWin) * frame352_bytes);
            std::vector<uint8_t> h_out_win(static_cast<size_t>(kStep) * out_frame_bytes);
            auto t_s2_start = Clock::now();
            for (int f0 = 0; f0 < target_frames; f0 += kStep) {
                int nf = std::min(kStep, target_frames - f0);
                int win_len = nf + 2 * kPad;
                for (int j = 0; j < win_len; ++j) {
                    int src_idx = std::clamp(f0 - kPad + j, 0, target_frames - 1);
                    std::memcpy(h_in_win.data() + static_cast<size_t>(j) * frame352_bytes,
                                raw_352p_frames.data() + static_cast<size_t>(src_idx) * frame352_bytes,
                                frame352_bytes);
                }
                ck_cuda(cudaMemcpyAsync(d_in_u8, h_in_win.data(),
                                        static_cast<size_t>(win_len) * frame352_bytes, cudaMemcpyHostToDevice, stream), "nv h2d");
                nanovsr->upscale_2x_u8(bf16_blas, d_in_u8, d_out_u8, win_len, cas_strength, stream);
                ck_cuda(cudaMemcpyAsync(h_out_win.data(), d_out_u8 + static_cast<size_t>(kPad) * out_frame_bytes,
                                        static_cast<size_t>(nf) * out_frame_bytes, cudaMemcpyDeviceToHost, stream), "nv d2h");
                ck_cuda(cudaStreamSynchronize(stream), "nv sync");
                s2_vram_gib = std::max(s2_vram_gib, current_vram_gib());
                peak_vram_gib = std::max(peak_vram_gib, s2_vram_gib);
                fwrite(h_out_win.data(), out_frame_bytes, nf, enc);
            }
            s2_infer_s = elapsed_s(t_s2_start);
            pclose(enc);
            s2_fps = static_cast<double>(target_frames) / std::max(s2_infer_s, 1e-6);
            std::printf("[joi_native] Stage-2 NanoVSR 2x DONE %dx%d -> %dx%d (%d frames, CAS=%.2f) | SR=%.2f fps (infer=%.2fs, VRAM=%.2f GiB)\n",
                        W_352, H_352, W_out, H_out, target_frames, cas_strength, s2_fps, s2_infer_s, s2_vram_gib);
            cudaFree(d_in_u8);
            cudaFree(d_out_u8);
        } else {
            // Release Stage-1 VRAM if sequential
            if (!co_resident) {
                if (d_chunk_lat) { cudaFree(d_chunk_lat); d_chunk_lat = nullptr; }
                if (d_chunk_rgb) { cudaFree(d_chunk_rgb); d_chunk_rgb = nullptr; }
                h3_dit.release_all();
                h3_vae_bridge.close();
                init_stage2();
            }

            // Allocate Stage-2 streaming buffers (exact same loop as recavsr720_native!)
            int H_lat = H_pad / 16, W_lat = W_pad / 16;
            uint8_t* d_in_u8 = nullptr;
            __nv_bfloat16* d_lq_bf16 = nullptr;
            __nv_bfloat16* d_dec_lat = nullptr;
            float* d_dec_rgb = nullptr;
            float* d_ref_rgb = nullptr;
            float *d_wav_a = nullptr, *d_wav_b = nullptr, *d_wav_c = nullptr, *d_wav_high = nullptr, *d_ema = nullptr;
            uint8_t* d_out_u8 = nullptr;

            size_t max_blk_f = 21;
            ck_cuda(cudaMalloc(&d_in_u8, max_blk_f * frame352_bytes), "s2 d_in_u8");
            ck_cuda(cudaMalloc(&d_lq_bf16, 3ULL * max_blk_f * H_pad * W_pad * sizeof(__nv_bfloat16)), "s2 d_lq_bf16");
            ck_cuda(cudaMalloc(&d_dec_lat, 6ULL * H_lat * W_lat * 48 * sizeof(__nv_bfloat16)), "s2 d_dec_lat");
            size_t rgb8 = 8ULL * 3 * H_out * W_out;
            ck_cuda(cudaMalloc(&d_dec_rgb, rgb8 * sizeof(float)), "s2 d_dec_rgb");
            ck_cuda(cudaMalloc(&d_ref_rgb, rgb8 * sizeof(float)), "s2 d_ref_rgb");
            ck_cuda(cudaMalloc(&d_wav_a, rgb8 * sizeof(float)), "s2 wav_a");
            ck_cuda(cudaMalloc(&d_wav_b, rgb8 * sizeof(float)), "s2 wav_b");
            ck_cuda(cudaMalloc(&d_wav_c, rgb8 * sizeof(float)), "s2 wav_c");
            ck_cuda(cudaMalloc(&d_wav_high, rgb8 * sizeof(float)), "s2 wav_high");
            ck_cuda(cudaMalloc(&d_ema, 3ULL * H_out * W_out * sizeof(float)), "s2 ema");
            ck_cuda(cudaMalloc(&d_out_u8, 21ULL * H_out * W_out * 3), "s2 out_u8");

            // Warmup Stage-2 1 prefix block
            if (do_warmup) {
                int w_t = std::min(21, target_frames);
                ck_cuda(cudaMemcpyAsync(d_in_u8, raw_352p_frames.data(), w_t * frame352_bytes, cudaMemcpyHostToDevice, stream), "s2 warm");
                joi::launch_prep_lq_block_bf16(d_in_u8, d_lq_bf16, w_t, 21, H_352, W_352, H_out, W_out, H_pad, W_pad, stream);
                sr_dit->step(bf16_blas, d_lq_bf16, 21, d_dec_lat, stream);
                sr_dec->decode_step(bf16_blas, d_dec_lat, d_lq_bf16, 0, 21, d_dec_rgb, stream);
                ck_cuda(cudaStreamSynchronize(stream), "s2 warm sync");
                sr_dit->reset(1);
                sr_dec->reset();
            }

            FILE* enc = open_ffmpeg_writer(out_mp4, wav_path, W_out, H_out, 24.0);
            std::vector<uint8_t> h_out_blk(21ULL * H_out * W_out * 3);
            bool has_ema = false;
            int n_blocks = 0;
            int cursor = 0;
            auto t_s2_start = Clock::now();
            cudaEvent_t se0, se1, se2, se3;
            cudaEventCreate(&se0); cudaEventCreate(&se1); cudaEventCreate(&se2); cudaEventCreate(&se3);

            while (cursor < target_frames) {
                bool is_prefix = (cursor == 0);
                int blk_t = is_prefix ? 21 : 8;
                int valid_t = std::min(blk_t, target_frames - cursor);
                int F_lat = is_prefix ? 6 : 2;

                ck_cuda(cudaMemcpyAsync(d_in_u8, raw_352p_frames.data() + static_cast<size_t>(cursor) * frame352_bytes,
                                        static_cast<size_t>(valid_t) * frame352_bytes, cudaMemcpyHostToDevice, stream), "s2 h2d");
                cudaEventRecord(se0, stream);
                joi::launch_prep_lq_block_bf16(d_in_u8, d_lq_bf16, valid_t, blk_t, H_352, W_352, H_out, W_out, H_pad, W_pad, stream);
                sr_dit->step(bf16_blas, d_lq_bf16, blk_t, d_dec_lat, stream);
                cudaEventRecord(se1, stream);

                int out_cursor = 0;
                int lq_off = 0;
                for (int lf = 0; lf < F_lat; ++lf) {
                    const __nv_bfloat16* lat_f = d_dec_lat + static_cast<size_t>(lf) * H_lat * W_lat * 48;
                    int nf = sr_dec->decode_step(bf16_blas, lat_f, d_lq_bf16, lq_off, blk_t,
                                                 d_dec_rgb + static_cast<size_t>(out_cursor) * 3 * H_out * W_out, stream);
                    // Wait: prefix has 6 latents = 1 + 4*5 = 21 frames -> process wavelet per 4-frame chunk so d_dec_rgb(8 frames) never overflows!
                    int take = std::min(nf, std::max(0, valid_t - (lq_off)));
                    if (take > 0) {
                        joi::launch_bicubic_u8_to_f32_nchw(
                            d_in_u8 + static_cast<size_t>(lq_off) * frame352_bytes,
                            d_ref_rgb, take, H_352, W_352, H_out, W_out, stream);
                        joi::launch_wavelet_ema_to_u8(
                            d_dec_rgb + static_cast<size_t>(out_cursor) * 3 * H_out * W_out,
                            d_ref_rgb, d_wav_a, d_wav_b, d_wav_c, d_wav_high, d_ema, &has_ema,
                            d_out_u8 + static_cast<size_t>(lq_off) * H_out * W_out * 3,
                            take, H_out, W_out, alpha, stream);
                    }
                    lq_off += nf;
                    // Reuse d_dec_rgb from offset 0 on each latent frame!
                    out_cursor = 0;
                }
                cudaEventRecord(se2, stream);
                ck_cuda(cudaEventSynchronize(se2), "s2 blk sync");
                float d_ms = 0.0f, dw_ms = 0.0f;
                cudaEventElapsedTime(&d_ms, se0, se1);
                cudaEventElapsedTime(&dw_ms, se1, se2);
                s2_dit_ms += d_ms;
                s2_dec_ms += dw_ms;
                ++n_blocks;
                s2_vram_gib = std::max(s2_vram_gib, current_vram_gib());
                peak_vram_gib = std::max(peak_vram_gib, s2_vram_gib);

                size_t out_bytes = static_cast<size_t>(valid_t) * H_out * W_out * 3;
                ck_cuda(cudaMemcpy(h_out_blk.data(), d_out_u8, out_bytes, cudaMemcpyDeviceToHost), "s2 d2h");
                fwrite(h_out_blk.data(), 1, out_bytes, enc);
                cursor += valid_t;
            }
            pclose(enc);
            s2_infer_s = elapsed_s(t_s2_start);
            s2_fps = static_cast<double>(target_frames) / std::max(s2_infer_s, 1e-6);
            std::printf("[joi_native] Stage-2 DONE %dx%d -> %dx%d (%d frames) | SR=%.2f fps (infer=%.2fs, DiT=%.1fms/blk, Dec+Wav=%.1fms/blk, VRAM=%.2f GiB)\n",
                        W_352, H_352, W_out, H_out, target_frames, s2_fps, s2_infer_s,
                        s2_dit_ms / n_blocks, s2_dec_ms / n_blocks, s2_vram_gib);

            cudaEventDestroy(se0); cudaEventDestroy(se1); cudaEventDestroy(se2); cudaEventDestroy(se3);
            cudaFree(d_in_u8); cudaFree(d_lq_bf16); cudaFree(d_dec_lat);
            cudaFree(d_dec_rgb); cudaFree(d_ref_rgb);
            cudaFree(d_wav_a); cudaFree(d_wav_b); cudaFree(d_wav_c); cudaFree(d_wav_high);
            cudaFree(d_ema); cudaFree(d_out_u8);
        }

        std::remove(wav_path.c_str());
        if (d_chunk_lat) cudaFree(d_chunk_lat);
        if (d_chunk_rgb) cudaFree(d_chunk_rgb);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
        cudaStreamDestroy(stream);

        double combined_infer_s = s1_infer_s + s2_infer_s;
        double steady_fps = static_cast<double>(target_frames) / std::max(combined_infer_s, 1e-6);

        nlohmann::json j;
        j["engine"] = use_nanovsr
            ? ("LocAvatar Pure C++20/CUDA End-to-End (44L H3 W4A8 + " + vae_kind + " + NanoVSR 2x" + (cas_strength > 0.0f ? " + CAS)" : ")"))
            : (use_recavsr
                ? ("LocAvatar Pure C++20/CUDA End-to-End (44L H3 W4A8 + " + vae_kind + " + ReCaVSR-5B 720p)")
                : ("LocAvatar Pure C++20/CUDA Stage-1 (44L H3 W4A8 + " + vae_kind + ")"));
        j["gpu"] = prop.name;
        j["profile"] = mode;
        j["vae"] = vae_kind;
        j["cas"] = std::round(cas_strength * 100.0) / 100.0;
        j["co_resident"] = co_resident;
        j["native_size"] = {W_352, H_352};
        j["output_size"] = {W_out, H_out};
        j["frames"] = target_frames;
        j["stage1_fps"] = std::round(s1_fps * 100.0) / 100.0;
        j["stage1_infer_s"] = std::round(s1_infer_s * 100.0) / 100.0;
        j["stage1_dit_s"] = std::round((s1_dit_ms / 1000.0) * 100.0) / 100.0;
        j["stage1_vae_s"] = std::round((s1_vae_ms / 1000.0) * 100.0) / 100.0;
        j["stage1_dit_ms"] = std::round((s1_dit_ms / n_chunks) * 10.0) / 10.0;
        j["stage1_vram_gib"] = std::round(s1_vram_gib * 100.0) / 100.0;
        j["ttff_s"] = std::round(ttff_s * 1000.0) / 1000.0;
        if (use_s2) {
            j["sr_fps"] = std::round(s2_fps * 100.0) / 100.0;
            j["sr_infer_s"] = std::round(s2_infer_s * 100.0) / 100.0;
            j["sr_peak_vram_gib"] = std::round(s2_vram_gib * 100.0) / 100.0;
        }
        j["steady_fps"] = std::round(steady_fps * 100.0) / 100.0;
        j["e2e_fps"] = std::round(steady_fps * 100.0) / 100.0;
        j["peak_vram_gib"] = std::round(peak_vram_gib * 100.0) / 100.0;
        j["video"] = out_mp4;

        std::printf("[joi_native] END-TO-END: %dx%d (%d frames) | steady=%.2f fps (S1=%.2f fps%s) | peak_VRAM=%.2f GiB -> %s\n",
                    W_out, H_out, target_frames, steady_fps, s1_fps,
                    use_s2 ? (", S2=" + std::to_string(static_cast<int>(std::round(s2_fps))) + " fps").c_str() : "",
                    peak_vram_gib, out_mp4.c_str());

        if (!metrics_path.empty()) {
            std::ofstream mf(metrics_path);
            mf << j.dump(2) << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[joi_native] FATAL: %s\n", e.what());
        return 1;
    }
}
