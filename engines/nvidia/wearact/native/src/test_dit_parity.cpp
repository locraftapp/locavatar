#include "wearact_dit.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using namespace wearact;

static double compute_psnr_and_maxdiff(const __nv_bfloat16* d_a, const __nv_bfloat16* d_b, size_t n, double& max_abs) {
    std::vector<__nv_bfloat16> ha(n), hb(n);
    cudaMemcpy(ha.data(), d_a, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    cudaMemcpy(hb.data(), d_b, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    double mse = 0.0;
    double ref_pow = 0.0;
    max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = __bfloat162float(ha[i]);
        const double vb = __bfloat162float(hb[i]);
        const double d = std::abs(va - vb);
        if (d > max_abs) max_abs = d;
        mse += d * d;
        ref_pow += vb * vb;
    }
    mse /= static_cast<double>(n);
    ref_pow /= static_cast<double>(n);
    return 10.0 * std::log10(std::max(ref_pow, 1e-12) / std::max(mse, 1e-12));  // SNR dB
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <wearact-480p-fp8-e4m3.safetensors> <parity_dump.safetensors>\n", argv[0]);
        return 2;
    }
    const std::string ckpt_path = argv[1];
    const std::string dump_path = argv[2];

    auto t0 = std::chrono::steady_clock::now();
    WearActDiT dit;
    dit.load_fp8_safetensors(ckpt_path);
    auto t1 = std::chrono::steady_clock::now();
    std::printf("[NATIVE-DIT] Loaded FP8 weights in %.2f s\n",
                std::chrono::duration<double>(t1 - t0).count());

    SafetensorsFile dump;
    if (!dump.open(dump_path)) {
        std::fprintf(stderr, "Cannot open dump: %s\n", dump_path.c_str());
        return 1;
    }

    const auto& ref_meta = dump.meta("ref_latent");
    const int num_ref = static_cast<int>(ref_meta.shape[1]);
    const int lat_h = static_cast<int>(ref_meta.shape[3]);
    const int lat_w = static_cast<int>(ref_meta.shape[4]);
    std::printf("[NATIVE-DIT] Latent grid: %dx%d, num_ref=%d\n", lat_h, lat_w, num_ref);

    cudaStream_t stream = nullptr;
    int low_prio = 0, high_prio = 0;
    cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio);
    cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, high_prio);

    dit.prepare(lat_h, lat_w, num_ref, stream);

    __nv_bfloat16* d_prompt = static_cast<__nv_bfloat16*>(dump.upload_cuda("prompt_embeds", DType::BF16));
    __nv_bfloat16* d_ref = static_cast<__nv_bfloat16*>(dump.upload_cuda("ref_latent", DType::BF16));
    dit.set_prompt_embeds(d_prompt, stream);

    const int num_chunks = 6;
    const size_t lat_elems = static_cast<size_t>(2) * 48 * lat_h * lat_w;
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_clean = nullptr;
    cudaMalloc(&d_x, lat_elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_clean, lat_elems * sizeof(__nv_bfloat16));

    std::vector<__nv_bfloat16*> d_src(num_chunks), d_noise0(num_chunks), d_ref_clean(num_chunks);
    std::vector<std::vector<__nv_bfloat16*>> d_step_noise(num_chunks);
    for (int ci = 0; ci < num_chunks; ++ci) {
        d_src[ci] = static_cast<__nv_bfloat16*>(dump.upload_cuda("src_" + std::to_string(ci), DType::BF16));
        d_noise0[ci] = static_cast<__nv_bfloat16*>(dump.upload_cuda("noise0_" + std::to_string(ci), DType::BF16));
        d_ref_clean[ci] = static_cast<__nv_bfloat16*>(dump.upload_cuda("clean_" + std::to_string(ci), DType::BF16));
        const int n_steps = (ci == 0) ? 4 : 2;
        for (int si = 0; si < n_steps - 1; ++si) {
            d_step_noise[ci].push_back(static_cast<__nv_bfloat16*>(
                dump.upload_cuda("step_noise_" + std::to_string(ci) + "_" + std::to_string(si), DType::BF16)));
        }
    }

    auto run_pass = [&](const char* label, bool use_cg) {
        std::printf("\n=== %s (cuda_graph=%d) ===\n", label, int(use_cg));
        dit.reset_kv_cache();
        dit.commit_reference(d_ref, stream);
        cudaStreamSynchronize(stream);

        const auto steps_first = dit.schedule(true);
        const auto steps_steady = dit.schedule(false);

        for (int ci = 0; ci < num_chunks; ++ci) {
            const auto& steps = (ci == 0) ? steps_first : steps_steady;
            const int start_frame = num_ref + ci * 2;
            cudaStreamSynchronize(stream);
            auto c0 = std::chrono::steady_clock::now();

            cudaMemcpyAsync(d_x, d_noise0[ci], lat_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
            for (size_t si = 0; si < steps.size(); ++si) {
                dit.denoise_step(d_x, d_src[ci], steps[si], start_frame, static_cast<int>(si), d_clean, use_cg, stream);
                if (si + 1 < steps.size()) {
                    const float next_sigma = dit.sigma_for_timestep(steps[si + 1]);
                    launch_add_noise(d_clean, d_step_noise[ci][si], d_x, next_sigma, static_cast<int64_t>(lat_elems), stream);
                }
            }
            dit.commit_chunk(d_clean, start_frame, use_cg, stream);
            cudaStreamSynchronize(stream);
            auto c1 = std::chrono::steady_clock::now();

            double max_abs = 0.0;
            const double snr = compute_psnr_and_maxdiff(d_clean, d_ref_clean[ci], lat_elems, max_abs);
            const double ms = std::chrono::duration<double, std::milli>(c1 - c0).count();
            std::printf("  chunk %02d: dit_ms=%6.2f ms | SNR vs PyTorch FP8 = %5.2f dB | max_abs=%.4f\n",
                        ci, ms, snr, max_abs);
        }
    };

    // Pass 1: warmup + capture steady graphs on chunk 4
    run_pass("WARMUP + CAPTURE", true);
    // Pass 2: pure steady timing with pre-captured graphs!
    run_pass("BENCHMARK (CACHED GRAPHS)", true);

    cudaFree(d_x);
    cudaFree(d_clean);
    cudaFree(d_prompt);
    cudaFree(d_ref);
    for (int ci = 0; ci < num_chunks; ++ci) {
        cudaFree(d_src[ci]);
        cudaFree(d_noise0[ci]);
        cudaFree(d_ref_clean[ci]);
        for (auto* p : d_step_noise[ci]) cudaFree(p);
    }
    cudaStreamDestroy(stream);
    return 0;
}
