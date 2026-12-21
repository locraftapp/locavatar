cmake_minimum_required(VERSION 3.25)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(H3_NLOHMANN_INCLUDE "${CMAKE_SOURCE_DIR}/engines/nvidia/vidu-s3/third_party/nlohmann/include")

add_library(h3_amd_core STATIC
    src/core/tensor.cpp
    src/core/tensor.hip
    src/core/memory.cpp
    src/core/context.cpp
    src/core/ops.cpp
)
set_target_properties(h3_amd_core PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED YES
    CXX_SCAN_FOR_MODULES OFF
)
target_include_directories(h3_amd_core PUBLIC src SYSTEM PUBLIC "${H3_NLOHMANN_INCLUDE}")
target_compile_definitions(h3_amd_core PUBLIC
    HIPBLAS_V2
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
    _USE_MATH_DEFINES
    __HIP_PLATFORM_AMD__
)
target_link_libraries(h3_amd_core PUBLIC hip::host roc::hipblas dxgi psapi)

add_library(h3_amd_hip STATIC
    src/hip/matmul.hip
    src/hip/linear.hip
    src/hip/attention.hip
    src/hip/flash_attention.hip
    src/hip/conv3d.hip
    src/hip/normalization.hip
    src/hip/h3_conv.hip
    src/hip/h3_kernels.hip
    src/hip/h3_nvfp4_gemm.hip
    src/hip/h3_dwd.hip
    src/hip/h3_latent_upscaler.hip
    src/hip/h3_lora_merge.hip
)
set_target_properties(h3_amd_hip PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED YES
    CXX_SCAN_FOR_MODULES OFF
)
target_include_directories(h3_amd_hip PUBLIC src SYSTEM PUBLIC "${H3_NLOHMANN_INCLUDE}")
target_link_libraries(h3_amd_hip PUBLIC h3_amd_core hip::host roc::hipblas)

add_library(h3_amd_models STATIC
    src/models/dit_block.cpp
    src/models/attention.cpp
    src/models/conv3d.cpp
    src/models/vae.cpp
    src/models/h3_transformer.cpp
    src/models/h3_audio_vae.cpp
    src/models/h3_video_vae.cpp
    src/models/h3_text_encoder.cpp
    src/models/h3_vision_encoder.cpp
    src/models/model_loader.cpp
)
set_target_properties(h3_amd_models PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(h3_amd_models PUBLIC h3_amd_core h3_amd_hip)

add_executable(h3_stream_daemon src/api/h3_stream_daemon.cpp)
set_target_properties(h3_stream_daemon PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(h3_stream_daemon PRIVATE h3_amd_models)

add_executable(h3_generate src/api/native_generate.cpp)
set_target_properties(h3_generate PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(h3_generate PRIVATE h3_amd_models)

add_executable(h3_decode src/api/native_decode.cpp)
set_target_properties(h3_decode PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(h3_decode PRIVATE h3_amd_models)

add_executable(h3_media src/api/native_media.cpp)
set_target_properties(h3_media PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(h3_media PRIVATE h3_amd_models)

add_executable(h3_upscale src/api/native_upscale.cpp)
set_target_properties(h3_upscale PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(h3_upscale PRIVATE h3_amd_models)
