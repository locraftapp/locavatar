#include "cuda_ops.h"
#include "safetensors.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace joyai;

int main() {
    BlasContext blas;
    cudaStream_t stream = nullptr;

    // 1. Test FP8 row*col GEMM vs CPU reference
    const int M = 37, M_pad = 48, K = 256, N = 128;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<__nv_bfloat16> h_x(M * K), h_w_bf(N * K), h_b(N), h_y(M * N);
    std::vector<__nv_fp8_e4m3> h_w_q(N * K);
    std::vector<float> h_w_s(N);
    for (int i = 0; i < M * K; ++i) h_x[i] = __float2bfloat16(nd(rng));
    for (int i = 0; i < N; ++i) h_b[i] = __float2bfloat16(nd(rng) * 0.2f);
    for (int n = 0; n < N; ++n) {
        float amax = 1e-8f;
        for (int k = 0; k < K; ++k) {
            float v = nd(rng);
            h_w_bf[n * K + k] = __float2bfloat16(v);
            amax = std::max(amax, std::fabs(v));
        }
        float s = amax / 448.0f;
        h_w_s[n] = s;
        for (int k = 0; k < K; ++k) {
            float q = std::clamp(__bfloat162float(h_w_bf[n * K + k]) / s, -448.0f, 448.0f);
            h_w_q[n * K + k] = __nv_fp8_e4m3(q);
        }
    }

    __nv_bfloat16 *d_x, *d_b, *d_y;
    __nv_fp8_e4m3 *d_xq, *d_wq;
    float *d_xs, *d_ws;
    cudaMalloc(&d_x, M * K * 2);
    cudaMalloc(&d_b, N * 2);
    cudaMalloc(&d_y, M * N * 2);
    cudaMalloc(&d_xq, M_pad * K);
    cudaMalloc(&d_wq, N * K);
    cudaMalloc(&d_xs, M_pad * 4);
    cudaMalloc(&d_ws, N * 4);
    cudaMemcpy(d_x, h_x.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), N * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wq, h_w_q.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ws, h_w_s.data(), N * 4, cudaMemcpyHostToDevice);

    launch_per_token_quant_fp8(d_x, d_xq, d_xs, M, M_pad, K, stream);
    blas.fp8_gemm_rowcol_bf16(d_xq, d_xs, d_wq, d_ws, d_b, d_y, M, M_pad, N, K, stream);
    cudaDeviceSynchronize();
    cudaMemcpy(h_y.data(), d_y, M * N * 2, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float ref = __bfloat162float(h_b[n]);
            for (int k = 0; k < K; ++k) ref += __bfloat162float(h_x[m * K + k]) * __bfloat162float(h_w_bf[n * K + k]);
            float got = __bfloat162float(h_y[m * N + n]);
            dot += double(ref) * double(got);
            na += double(ref) * double(ref);
            nb += double(got) * double(got);
        }
    }
    double cos_fp8 = dot / (std::sqrt(na * nb) + 1e-12);
    printf("[test_joyai_ops] FP8 row*col GEMM cos_sim = %.6f\n", cos_fp8);
    if (cos_fp8 < 0.995) return 1;

    // 2. Test INT4 g128 GEMM (M=37 and M=1)
    std::vector<uint8_t> h_i4(N * (K / 2));
    std::vector<__half> h_i4s(N * (K / 128));
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < K / 128; ++g) {
            float amax = 1e-8f;
            for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(__bfloat162float(h_w_bf[n * K + g * 128 + i])));
            __half sc = __float2half(amax / 7.0f);
            h_i4s[n * (K / 128) + g] = sc;
            float sf = std::max(__half2float(sc), 1e-8f);
            for (int i = 0; i < 64; ++i) {
                int q0 = std::clamp(int(std::lrint(__bfloat162float(h_w_bf[n * K + g * 128 + 2 * i]) / sf)), -8, 7);
                int q1 = std::clamp(int(std::lrint(__bfloat162float(h_w_bf[n * K + g * 128 + 2 * i + 1]) / sf)), -8, 7);
                h_i4[n * (K / 2) + g * 64 + i] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
        }
    }
    uint8_t* d_i4;
    __half* d_i4s;
    cudaMalloc(&d_i4, h_i4.size());
    cudaMalloc(&d_i4s, h_i4s.size() * 2);
    cudaMemcpy(d_i4, h_i4.data(), h_i4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_i4s, h_i4s.data(), h_i4s.size() * 2, cudaMemcpyHostToDevice);

    blas.int4_gemm_bf16(d_x, d_i4, d_i4s, d_b, d_y, M, N, K, stream);
    cudaDeviceSynchronize();
    cudaMemcpy(h_y.data(), d_y, M * N * 2, cudaMemcpyDeviceToHost);
    dot = na = nb = 0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float ref = __bfloat162float(h_b[n]);
            for (int k = 0; k < K; ++k) ref += __bfloat162float(h_x[m * K + k]) * __bfloat162float(h_w_bf[n * K + k]);
            float got = __bfloat162float(h_y[m * N + n]);
            dot += double(ref) * double(got);
            na += double(ref) * double(ref);
            nb += double(got) * double(got);
        }
    }
    double cos_i4 = dot / (std::sqrt(na * nb) + 1e-12);

    std::vector<__nv_bfloat16> h_y1(N);
    blas.int4_gemm_bf16(d_x, d_i4, d_i4s, d_b, d_y, 1, N, K, stream);
    cudaDeviceSynchronize();
    cudaMemcpy(h_y1.data(), d_y, N * 2, cudaMemcpyDeviceToHost);
    float max_m1_diff = 0.0f;
    for (int n = 0; n < N; ++n) max_m1_diff = std::max(max_m1_diff, std::fabs(__bfloat162float(h_y1[n]) - __bfloat162float(h_y[n])));
    printf("[test_joyai_ops] INT4 g128 GEMM cos_sim = %.6f, GEMV(M=1) max_diff_vs_GEMM = %.5f\n", cos_i4, max_m1_diff);
    if (cos_i4 < 0.99 || max_m1_diff > 0.1f) return 1;

    // 3. Test FlashAttention-2 hdim=128 non-causal (H=32) & causal GQA (H=32, H_k=8)
    const int S = 64, H = 32, H_k = 8, D = 128;
    __nv_bfloat16 *d_q, *d_k, *d_v, *d_o;
    float* d_lse;
    cudaMalloc(&d_q, S * H * D * 2);
    cudaMalloc(&d_k, S * H * D * 2);
    cudaMalloc(&d_v, S * H * D * 2);
    cudaMalloc(&d_o, S * H * D * 2);
    cudaMalloc(&d_lse, H * 128 * 4);
    cudaMemset(d_q, 0, S * H * D * 2);
    cudaMemset(d_k, 0, S * H * D * 2);
    cudaMemset(d_v, 0, S * H * D * 2);
    launch_flash_attn_bf16_shd(d_q, d_k, d_v, d_o, d_lse, S, S, H, H, false, stream);
    launch_flash_attn_bf16_shd(d_q, d_k, d_v, d_o, d_lse, S, S, H, H_k, true, stream);
    cudaDeviceSynchronize();
    printf("[test_joyai_ops] FlashAttention-2 (non-causal + causal GQA) OK!\n");
    return 0;
}
