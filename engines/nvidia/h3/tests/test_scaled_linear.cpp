#include "core/ops.h"
#include "models/model_loader.h"
#include "cuda/h3_kernels.h"
#include "cuda/flash_attention.h"
#include "cuda/kernels.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace h3;

void require_close(float actual, double expected, double tolerance) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
        throw std::runtime_error("linear mismatch: actual=" + std::to_string(actual) + " expected=" + std::to_string(expected));
}

void synthetic() {
    Tensor x({1, 2, 3}, DataType::FP32, Backend::CPU);
    const float inputs[] = {1, 2, 3, -2, 0.5f, 4};
    std::memcpy(x.data(), inputs, sizeof(inputs));
    Tensor w({2, 3}, DataType::FP8_E4M3, Backend::CPU);
    const uint8_t weights[] = {0x38, 0x40, 0xc0, 0xb8, 0x30, 0x48}; // [1,2,-2],[-1,.5,4]
    std::memcpy(w.data(), weights, sizeof(weights));
    Tensor bias({2}, DataType::FP32, Backend::CPU);
    const float biases[] = {10, -3};
    std::memcpy(bias.data(), biases, sizeof(biases));
    const float expected[] = {9.75f, 0, 7.75f, 1.5625f};
    for (Backend backend : {Backend::CPU, Backend::CUDA}) {
        auto y = ops::scaled_linear(x.to(backend), w.to(backend), 0.25f, bias.to(backend)).to_cpu();
        if (y.shape() != std::vector<int64_t>{1, 2, 2}) throw std::runtime_error("leading dimensions lost");
        for (int i = 0; i < 4; ++i) require_close(static_cast<const float*>(y.data())[i], expected[i], 1e-6);
        auto no_bias = ops::scaled_linear(x.to(backend), w.to(backend), 0.25f).to_cpu();
        for (int i = 0; i < 4; ++i) require_close(static_cast<const float*>(no_bias.data())[i], expected[i] - biases[i % 2], 1e-6);
    }
    for (auto dtype : {DataType::FP16, DataType::BF16, DataType::FP32}) {
        Tensor one({1, 3}, dtype, Backend::CPU);
        if (dtype == DataType::FP32) {
            for (int i = 0; i < 3; ++i) static_cast<float*>(one.data())[i] = 1;
        } else {
            for (int i = 0; i < 3; ++i) static_cast<uint16_t*>(one.data())[i] = dtype == DataType::FP16 ? 0x3c00 : 0x3f80;
        }
        auto y = ops::linear(x.to_cuda(), one.to_cuda(), Tensor()).to_cpu();
        require_close(static_cast<const float*>(y.data())[0], 6, 1e-6);
        require_close(static_cast<const float*>(y.data())[1], 2.5, 1e-6);
    }
    bool rejected = false;
    try { ops::linear(x, w, bias); } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("FP8 without weight_scale accepted");
    rejected = false;
    try { ops::matmul(w, w); } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("non-FP32 matmul accepted");
    std::cout << "CPU/CUDA scaled FP8, FP16/BF16/FP32 linear, broadcast bias and dtype guards passed\n";
}

// Exercise the explicit FP16 Tensor Core path against independent double dot
// products. Power-of-two inputs are exactly representable in binary16; odd m
// also checks conversion-kernel tails, bias and non-unit output scaling.
void fp16_tensor_core() {
    for (int m : {16, 17, 31}) {
        constexpr int k = 40, n = 24;
        Tensor x({m, k}, DataType::FP32, Backend::CPU);
        Tensor w({n, k}, DataType::FP16, Backend::CPU);
        Tensor bias({n}, DataType::FP32, Backend::CPU);
        for (int i = 0; i < m * k; ++i) static_cast<float*>(x.data())[i] = ((i * 7) % 29 - 14) / 16.f;
        const uint16_t values[] = {0x0000, 0x3400, 0xb800, 0x3c00, 0xb000};
        for (int i = 0; i < n * k; ++i) static_cast<uint16_t*>(w.data())[i] = values[(i * 3) % 5];
        for (int i = 0; i < n; ++i) static_cast<float*>(bias.data())[i] = (i - 12) / 32.f;
        cuda::set_linear_math_mode("fp16");
        for (bool with_bias : {false, true}) {
            auto y = ops::scaled_linear(x.to_cuda(), w.to_cuda(), 0.75f, with_bias ? bias.to_cuda() : Tensor()).to_cpu();
            for (int row = 0; row < m; ++row) for (int col = 0; col < n; ++col) {
                double ref = 0;
                for (int j = 0; j < k; ++j)
                    ref += double(static_cast<float*>(x.data())[row * k + j]) *
                        fp16_to_float(static_cast<uint16_t*>(w.data())[col * k + j]);
                ref = ref * 0.75 + (with_bias ? static_cast<float*>(bias.data())[col] : 0);
                require_close(static_cast<float*>(y.data())[row * n + col], ref, 1e-5);
            }
        }
    }
    cuda::set_linear_math_mode("fp32");
    std::cout << "FP16 Tensor Core FP32 accumulation independent dots and tails passed\n";
}

void real_qkv(const char* path) {
    SafetensorsLoader loader;
    if (!loader.load(path)) throw std::runtime_error("model validation failed");
    Tensor w = loader.get_tensor("blocks.0.attn.qkv_proj.weight");
    Tensor scale_tensor = loader.get_tensor("blocks.0.attn.qkv_proj.weight_scale");
    if (w.dtype() != DataType::FP8_E4M3 || w.shape() != std::vector<int64_t>{21504, 5376} ||
        scale_tensor.dtype() != DataType::FP32 || scale_tensor.numel() != 1)
        throw std::runtime_error("unexpected QKV metadata");
    const float scale = static_cast<const float*>(scale_tensor.data())[0];
    const int m = 3, k = w.size(1), n = w.size(0);
    Tensor x({m, k}, DataType::FP32, Backend::CPU);
    auto* xv = static_cast<float*>(x.data());
    for (int i = 0; i < m * k; ++i) xv[i] = std::sin(i * 0.017f) * 0.5f;
    auto x_gpu = x.to_cuda();
    auto w_gpu = w.to_cuda();
    const auto start = std::chrono::steady_clock::now();
    auto y = ops::scaled_linear(x_gpu, w_gpu, scale).to_cpu();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const auto* raw = static_cast<const uint8_t*>(w.data());
    double max_error = 0;
    // Independent double-precision dot products over sampled output columns.
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; col += 127) {
            double ref = 0;
            for (int j = 0; j < k; ++j) ref += double(xv[row * k + j]) * fp8_e4m3_to_float(raw[col * k + j]);
            ref *= scale;
            const float actual = static_cast<const float*>(y.data())[row * n + col];
            require_close(actual, ref, 2e-4 + std::abs(ref) * 2e-5);
            max_error = std::max(max_error, std::abs(actual - ref));
        }
    }
    const auto* output = static_cast<const float*>(y.data());
    for (int i = 0; i < m * n; ++i) if (!std::isfinite(output[i])) throw std::runtime_error("non-finite QKV output");
    std::cout << "Real H3 FP8 QKV [3,5376] x [21504,5376], scale=" << scale
              << ", sampled max absolute error=" << max_error << ", decode+GEMM=" << ms << " ms\n";
}

void int8_convrot_tensor_core() {
    for (int m : {16, 17, 31, 64}) {
        constexpr int k = 512, n = 64;
        Tensor x({m, k}, DataType::FP32, Backend::CPU);
        Tensor w({n, k}, DataType::INT8, Backend::CPU);
        Tensor scales({n}, DataType::FP32, Backend::CPU);
        Tensor bias({n}, DataType::FP32, Backend::CPU);
        for (int i = 0; i < m * k; ++i)
            static_cast<float*>(x.data())[i] = std::sin(i * 0.031f) * 1.5f + std::cos(i * 0.017f) * 0.5f;
        for (int i = 0; i < n * k; ++i)
            static_cast<int8_t*>(w.data())[i] = static_cast<int8_t>((i * 29 + 13) % 241 - 120);
        for (int i = 0; i < n; ++i) {
            static_cast<float*>(scales.data())[i] = 0.01f * (1.0f + (i % 7) * 0.25f);
            static_cast<float*>(bias.data())[i] = (i - 32) * 0.05f;
        }
        auto xg = x.to_cuda(), wg = w.to_cuda(), sg = scales.to_cuda(), bg = bias.to_cuda();
        for (bool with_bias : {false, true}) {
            cuda::set_linear_math_mode("fp32");
            auto ref = cuda::convrot_linear(xg, wg, sg, with_bias ? bg : Tensor()).to_cpu();
            cuda::set_linear_math_mode("int8");
            auto actual = cuda::convrot_linear(xg, wg, sg, with_bias ? bg : Tensor()).to_cpu();
            double sum_sq_err = 0, sum_sq_ref = 0;
            for (int i = 0; i < m * n; ++i) {
                const double r = static_cast<const float*>(ref.data())[i];
                const double a = static_cast<const float*>(actual.data())[i];
                if (!std::isfinite(a)) throw std::runtime_error("non-finite INT8 ConvRot output");
                sum_sq_err += (a - r) * (a - r);
                sum_sq_ref += r * r;
            }
            const double rel_rmse = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
            if (rel_rmse > 0.02)
                throw std::runtime_error("INT8 ConvRot relative RMSE too high: " + std::to_string(rel_rmse));
        }
    }
    cuda::set_linear_math_mode("fp32");
    std::cout << "INT8 ConvRot-256 Tensor Core GEMM (padded m, with/without bias) passed\n";
}

void nvfp4_convrot_tensor_core() {
    const int k = 512, n = 64;
    for (int m : {16, 23}) {
        Tensor x({m, k}, DataType::FP32, Backend::CPU);
        Tensor w({n, k / 2}, DataType::UINT8, Backend::CPU);
        Tensor bscales({n, k / 16}, DataType::FP8_E4M3, Backend::CPU);
        Tensor bias({n}, DataType::FP32, Backend::CPU);
        for (int i = 0; i < m * k; ++i)
            static_cast<float*>(x.data())[i] = std::sin(i * 0.137f) + 0.5f * std::cos(i * 0.413f);
        for (int i = 0; i < n * (k / 2); ++i) {
            const uint32_t h1 = static_cast<uint32_t>(i * 2654435761u) >> 24;
            const uint32_t h2 = static_cast<uint32_t>((i + 1337) * 2246822519u) >> 24;
            const uint8_t lo = static_cast<uint8_t>(h1 & 0xFu);
            const uint8_t hi = static_cast<uint8_t>(h2 & 0xFu);
            static_cast<uint8_t*>(w.data())[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
        // Valid positive FP8 E4M3 encodings in [0.5 .. 2.0]: 0x30 (0.5), 0x38 (1.0), 0x3c (1.5), 0x40 (2.0)
        static constexpr uint8_t kFp8Scales[4] = {0x30, 0x38, 0x3c, 0x40};
        for (int i = 0; i < n * (k / 16); ++i)
            static_cast<uint8_t*>(bscales.data())[i] = kFp8Scales[(i * 7 + 3) & 3];
        for (int i = 0; i < n; ++i)
            static_cast<float*>(bias.data())[i] = (i - 32) * 0.04f;
        const float global_scale = 0.025f;
        auto xg = x.to_cuda(), wg = w.to_cuda(), sg = bscales.to_cuda(), bg = bias.to_cuda();
        for (bool with_bias : {false, true}) {
            cuda::set_linear_math_mode("fp32");
            auto ref = cuda::convrot_linear_nvfp4(xg, wg, sg, global_scale, with_bias ? bg : Tensor()).to_cpu();
            cuda::set_linear_math_mode("nvfp4");
            auto actual = cuda::convrot_linear_nvfp4(xg, wg, sg, global_scale, with_bias ? bg : Tensor()).to_cpu();
            double sum_sq_err = 0, sum_sq_ref = 0;
            for (int i = 0; i < m * n; ++i) {
                const double r = static_cast<const float*>(ref.data())[i];
                const double a = static_cast<const float*>(actual.data())[i];
                if (!std::isfinite(a)) throw std::runtime_error("non-finite NVFP4 ConvRot output");
                sum_sq_err += (a - r) * (a - r);
                sum_sq_ref += r * r;
            }
            const double rel_rmse = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
            if (rel_rmse > 0.03) {
                std::cerr << "m=" << m << " bias=" << with_bias
                          << " ref[0..3]=" << static_cast<const float*>(ref.data())[0] << "," << static_cast<const float*>(ref.data())[1]
                          << "," << static_cast<const float*>(ref.data())[2] << "," << static_cast<const float*>(ref.data())[3]
                          << " act[0..3]=" << static_cast<const float*>(actual.data())[0] << "," << static_cast<const float*>(actual.data())[1]
                          << "," << static_cast<const float*>(actual.data())[2] << "," << static_cast<const float*>(actual.data())[3] << "\n";
                throw std::runtime_error("NVFP4 ConvRot relative RMSE too high: " + std::to_string(rel_rmse));
            }
            if (with_bias)
                std::cout << "  NVFP4 ConvRot rel_rmse (m=" << m << ",k=" << k << ",bias=1): " << rel_rmse << "\n";
        }
    }
    cuda::set_linear_math_mode("fp32");
    std::cout << "NVFP4 ConvRot-256 Tensor Core GEMM (" << cuda::nvfp4_execution_backend() << ") passed\n";
}

void kv_cache_attention_equivalence() {
    // Verify that split pre-RoPE K/V caching + rectangular FlashAttention matches
    // full-sequence FlashAttention on the trailing query slice!
    const int l_pre = 48, l_cur = 32, l_tot = l_pre + l_cur;
    Tensor qkv({l_tot, 21504}, DataType::FP32, Backend::CPU);
    Tensor qn({128}, DataType::FP32, Backend::CPU), kn({128}, DataType::FP32, Backend::CPU);
    Tensor inv({16}, DataType::FP32, Backend::CPU);
    Tensor pos({l_tot, 3}, DataType::FP32, Backend::CPU);
    for (int64_t i = 0; i < qkv.numel(); ++i)
        static_cast<float*>(qkv.data())[i] = std::sin(i * 0.013f) * 0.7f;
    for (int i = 0; i < 128; ++i) {
        static_cast<float*>(qn.data())[i] = 1.0f + 0.01f * i;
        static_cast<float*>(kn.data())[i] = 0.9f + 0.005f * i;
    }
    for (int i = 0; i < 16; ++i)
        static_cast<float*>(inv.data())[i] = std::pow(10000.0f, -float(i) / 16.0f);
    for (int r = 0; r < l_tot; ++r) {
        static_cast<float*>(pos.data())[r * 3 + 0] = float(r) * 1.5f;
        static_cast<float*>(pos.data())[r * 3 + 1] = float(r % 7) * 2.0f;
        static_cast<float*>(pos.data())[r * 3 + 2] = float(r % 5) * 3.0f;
    }
    cuda::set_linear_math_mode("bf16");
    cuda::set_attention_backend("flash-bf16");
    auto qkv_g = qkv.to_cuda(), qn_g = qn.to_cuda(), kn_g = kn.to_cuda(), inv_g = inv.to_cuda(), pos_g = pos.to_cuda();
    auto full_out = cuda::h3_attention(qkv_g, qn_g, kn_g, inv_g, &pos_g).to_cpu();

    // Split into prefix [0..l_pre) and current [l_pre..l_tot)
    Tensor qkv_pre = qkv_g.slice_first_dim(0, l_pre), qkv_cur = qkv_g.slice_first_dim(l_pre, l_cur);
    Tensor pos_pre = pos_g.slice_first_dim(0, l_pre), pos_cur = pos_g.slice_first_dim(l_pre, l_cur);
    Tensor q_pre, k_pre, v_pre, q_cur, k_cur, v_cur;
    cuda::h3_prepare_qkv_kvcache(qkv_pre, qn_g, kn_g, inv_g, pos_pre, q_pre, k_pre, v_pre);
    cuda::h3_prepare_qkv_kvcache(qkv_cur, qn_g, kn_g, inv_g, pos_cur, q_cur, k_cur, v_cur);
    auto kv_out = cuda::h3_attend_with_kvcache(q_cur, {&k_pre, &k_cur}, {&v_pre, &v_cur}, pos_g, inv_g).to_cpu();

    double err2 = 0, ref2 = 0;
    const auto* ref_ptr = static_cast<const float*>(full_out.data()) + int64_t(l_pre) * 7168;
    const auto* act_ptr = static_cast<const float*>(kv_out.data());
    for (int64_t i = 0; i < int64_t(l_cur) * 7168; ++i) {
        if (!std::isfinite(act_ptr[i])) throw std::runtime_error("non-finite KV attention output");
        const double d = double(act_ptr[i]) - double(ref_ptr[i]);
        err2 += d * d;
        ref2 += double(ref_ptr[i]) * double(ref_ptr[i]);
    }
    const double rel = std::sqrt(err2 / std::max(ref2, 1e-12));
    if (rel > 2.5e-2)
        throw std::runtime_error("KV-cache attention mismatch vs full FlashAttention: " + std::to_string(rel));
    cuda::clear_h3_kv_workspace();
    cuda::set_linear_math_mode("fp32");
    std::cout << "Causal FP8 KV-cache rectangular FlashAttention equivalence passed (rel_rmse=" << rel << ")\n";
}

int main(int argc, char** argv) {
    try {
        synthetic();
        fp16_tensor_core();
        int8_convrot_tensor_core();
        nvfp4_convrot_tensor_core();
        kv_cache_attention_equivalence();
        if (argc == 2) real_qkv(argv[1]);
        else if (argc != 1) throw std::invalid_argument("usage: test_scaled_linear [H3_FP8_MODEL]");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
