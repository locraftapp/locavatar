cmake_minimum_required(VERSION 3.25)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(LOXI_NLOHMANN_INCLUDE "${CMAKE_SOURCE_DIR}/engines/nvidia/vidu-s3/third_party/nlohmann/include")

add_library(loxi_amd_lib STATIC
    src/safetensors.cpp
    src/hip_ops.hip
    src/loxi_dit.cpp
    src/wan21_vae.cpp
    src/wan21_vae_kernels.hip
)
set_target_properties(loxi_amd_lib PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED YES
    CXX_SCAN_FOR_MODULES OFF
)
target_include_directories(loxi_amd_lib
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src"
    PRIVATE "${LOXI_NLOHMANN_INCLUDE}"
)
target_compile_definitions(loxi_amd_lib PUBLIC
    HIPBLAS_V2
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
    _USE_MATH_DEFINES
    __HIP_PLATFORM_AMD__
)
target_link_libraries(loxi_amd_lib PUBLIC hip::host dxgi psapi)

add_executable(loxi_native src/main.cpp)
set_target_properties(loxi_native PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(loxi_native PRIVATE loxi_amd_lib)
