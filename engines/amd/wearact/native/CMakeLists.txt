cmake_minimum_required(VERSION 3.25)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(WEARACT_NLOHMANN_INCLUDE "${CMAKE_SOURCE_DIR}/engines/nvidia/vidu-s3/third_party/nlohmann/include")

add_library(wearact_amd_lib STATIC
    src/safetensors.cpp
    src/hip_ops.hip
    src/wearact_dit.cpp
    src/wan22_vae.cpp
    src/wan22_vae_kernels.hip
)
set_target_properties(wearact_amd_lib PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED YES
    CXX_SCAN_FOR_MODULES OFF
)
target_include_directories(wearact_amd_lib
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src"
    PRIVATE "${WEARACT_NLOHMANN_INCLUDE}"
)
target_compile_definitions(wearact_amd_lib PUBLIC
    HIPBLAS_V2
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
    _USE_MATH_DEFINES
    __HIP_PLATFORM_AMD__
)
target_link_libraries(wearact_amd_lib PUBLIC hip::host roc::hipblas dxgi psapi)

add_executable(wearact_native src/main.cpp)
set_target_properties(wearact_native PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(wearact_native PRIVATE wearact_amd_lib)
