// Compare the fused BF16 GEMM consumer with the original materialized path.
#include "core/tensor.h"
#include "cuda/h3_lora_merge.h"
#include "cuda/h3_kernels.h"
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace h3;

static void require_exact(const Tensor& actual, const Tensor& expected) {
    const auto a = actual.to_cpu(), b = expected.to_cpu();
    if (a.shape() != b.shape() || std::memcmp(a.data(), b.data(), a.size_bytes()))
        throw std::runtime_error("SwiGLU output differs from materialized reference");
}

int main() {
    try {
        configure_cuda_memory_pool(size_t(512) << 20);
        int checks = 0;
        for (int rows : {1, 3, 257}) {
            // FP8 GEMM requires aligned columns; half-widths 8/136 and these
            // row counts still exercise incomplete SwiGLU launch blocks.
            for (int columns : {16, 32, 272, 1024}) {
                constexpr int inner = 16;
                Tensor host_input({rows, inner}, DataType::FP32, Backend::CPU);
                Tensor host_weight({columns, inner}, DataType::FP8_E4M3, Backend::CPU);
                Tensor host_scale({1}, DataType::FP32, Backend::CPU);
                const float values[] = {0.f, -0.f, 1.f, -1.f, 80.f, -80.f,
                    1e-20f, -1e-20f, 448.f, -448.f, .5f, -.5f, 8.f, -8.f, 256.f, -256.f};
                for (int64_t i = 0; i < host_input.numel(); ++i)
                    static_cast<float*>(host_input.data())[i] = values[(i + i / inner) % 16];
                for (int64_t i = 0; i < host_weight.numel(); ++i)
                    static_cast<__nv_fp8_e4m3*>(host_weight.data())[i] =
                        __nv_fp8_e4m3((i % 19 - 9) * .125f);
                *static_cast<float*>(host_scale.data()) = .03125f;
                const auto input = host_input.to_cuda();
                const cuda::MergedFp8Weight weight{host_weight.to_cuda(), host_scale.to_cuda()};
                const auto reference = cuda::h3_swiglu(cuda::merged_fp8_linear(input, weight, .25f));
                const auto result = cuda::merged_fp8_linear_swiglu(input, weight, .25f);
                require_exact(result, reference);
                const auto saved_result = result.to_cpu();
                const auto next = cuda::merged_fp8_linear_swiglu(input, weight, .5f);
                require_exact(next, cuda::h3_swiglu(cuda::merged_fp8_linear(input, weight, .5f)));
                require_exact(result, saved_result);  // A later call must not overwrite it.
                checks += 3;
            }
        }
        Tensor input({1, 16}, DataType::FP32, Backend::CUDA);
        Tensor weight({3, 16}, DataType::FP8_E4M3, Backend::CUDA);
        Tensor scale({1}, DataType::FP32, Backend::CUDA);
        bool rejected = false;
        try {
            cuda::merged_fp8_linear_swiglu(input, {weight, scale}, 1.f);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) throw std::runtime_error("Odd projection width was accepted");
        ++checks;
        if (cudaDeviceSynchronize() != cudaSuccess)
            throw std::runtime_error("CUDA execution failed");
        std::cout << checks << " SwiGLU checks passed: exact output, tails, scale refresh, ownership\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
