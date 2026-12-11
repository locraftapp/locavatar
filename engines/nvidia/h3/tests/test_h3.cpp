// Simple test program for H3 engine
#include <iostream>
#include "core/tensor.h"
#include "core/context.h"
#include "core/ops.h"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <cstring>

using namespace h3;

int main() {
    std::cout << "H3 Engine Test Program" << std::endl;
    std::cout << "=======================" << std::endl << std::endl;

    try {
        // Test 1: Create execution context
        std::cout << "Test 1: Creating execution context..." << std::endl;
        ExecutionContext ctx(0);
        std::cout << "✓ Context created successfully" << std::endl << std::endl;

        // Test 2: Create tensors
        std::cout << "Test 2: Creating tensors..." << std::endl;
        auto cpu_tensor = zeros({2, 3}, DataType::FP32, Backend::CPU);
        std::cout << "✓ CPU tensor created: shape [2, 3]" << std::endl;

        auto cuda_tensor = zeros({2, 3}, DataType::FP32, Backend::CUDA);
        std::cout << "✓ CUDA tensor created: shape [2, 3]" << std::endl << std::endl;
        for(auto backend:{Backend::CPU,Backend::CUDA}){
            auto filled=ones({3,7},DataType::FP32,backend).to_cpu();
            for(int i=0;i<21;++i)if(static_cast<const float*>(filled.data())[i]!=1.f)
                throw std::runtime_error("ones factory must initialize every element");
        }

        // Test 3: Numeric CUDA matrix multiplication
        std::cout << "Test 3: Testing CUDA matrix multiplication..." << std::endl;
        auto a = zeros({2, 3}, DataType::FP32, Backend::CPU);
        auto b = zeros({3, 2}, DataType::FP32, Backend::CPU);
        const float av[] = {1, 2, 3, 4, 5, 6};
        const float bv[] = {7, 8, 9, 10, 11, 12};
        std::memcpy(a.data(), av, sizeof(av));
        std::memcpy(b.data(), bv, sizeof(bv));
        auto product = ops::matmul(a.to_cuda(), b.to_cuda()).to_cpu();
        const float expected[] = {58, 64, 139, 154};
        for (int i = 0; i < 4; ++i) {
            if (std::fabs(static_cast<const float*>(product.data())[i] - expected[i]) > 1e-4f)
                throw std::runtime_error("CUDA matmul numerical mismatch");
        }
        std::cout << "✓ CUDA matmul values verified" << std::endl << std::endl;

        // Test 4: CPU to CUDA transfer
        std::cout << "Test 4: Testing CPU->CUDA transfer..." << std::endl;
        auto transferred = cpu_tensor.to_cuda();
        std::cout << "✓ Data transferred to CUDA successfully" << std::endl << std::endl;

        std::cout << "=======================" << std::endl;
        std::cout << "All tests passed! ✓" << std::endl;

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "✗ Error: " << e.what() << std::endl;
        return 1;
    }
}
