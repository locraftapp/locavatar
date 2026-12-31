cmake_minimum_required(VERSION 3.25)
project(JoiNative VERSION 0.1.0 LANGUAGES CXX CUDA)

if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA SM architecture (native, 89=4090, 90=H100, 120=5090)")
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(LOCAVATAR_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")
set(THIRD_PARTY_DIR "${LOCAVATAR_ROOT}/third_party")
set(WEARACT_SRC_DIR "${LOCAVATAR_ROOT}/engines/nvidia/wearact/native/src")

if(NOT EXISTS "${THIRD_PARTY_DIR}/flash-attn/flash.h")
    message(FATAL_ERROR "Missing shared third_party at ${THIRD_PARTY_DIR}")
endif()

set(RECAVSR_SOURCES
    "${WEARACT_SRC_DIR}/safetensors.cpp"
    "${WEARACT_SRC_DIR}/cuda_ops.cu"
    "${THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu"
    src/recavsr_kernels.cu
    src/recavsr_dit.cpp
    src/flash_decoder.cpp
    src/joi_h3_kernels.cu
    src/taeh3_decoder.cpp
    src/joi_h3_dit.cpp
    src/nanovsr_native.cpp
)

add_library(recavsr720_native_lib STATIC ${RECAVSR_SOURCES})

set_source_files_properties(
    "${WEARACT_SRC_DIR}/cuda_ops.cu"
    "${THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu"
    src/recavsr_kernels.cu
    src/joi_h3_kernels.cu
    PROPERTIES
        COMPILE_OPTIONS "--expt-relaxed-constexpr;--expt-extended-lambda;--use_fast_math"
        COMPILE_DEFINITIONS "FLASHATTENTION_DISABLE_DROPOUT;FLASHATTENTION_DISABLE_ALIBI;FLASHATTENTION_DISABLE_SOFTCAP"
)

target_include_directories(recavsr720_native_lib
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${WEARACT_SRC_DIR}"
        "${THIRD_PARTY_DIR}/nlohmann/include"
    PRIVATE
        "${THIRD_PARTY_DIR}/flash-attn"
        "${THIRD_PARTY_DIR}/cutlass/include"
)

target_link_libraries(recavsr720_native_lib
    PUBLIC
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
        Threads::Threads
)

add_executable(recavsr720_native src/main.cpp)
target_link_libraries(recavsr720_native PRIVATE recavsr720_native_lib)

add_executable(joi_native src/joi_native_main.cpp)
target_link_libraries(joi_native PRIVATE recavsr720_native_lib ${CMAKE_DL_LIBS})
