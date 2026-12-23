cmake_minimum_required(VERSION 3.25)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(VIDU_NLOHMANN_INCLUDE "${CMAKE_SOURCE_DIR}/engines/nvidia/vidu-s3/third_party/nlohmann/include")
set(VIDU_TOKENIZER_ROOT "${CMAKE_SOURCE_DIR}/engines/nvidia/vidu-s3/tokenizer")

add_library(vidu_amd_hip STATIC
    src/core/hip_runtime_ctx.cpp
    src/core/tensor.cpp
    src/hip/gfx1151_wmma.hip
    src/hip/hip_blas.hip
    src/hip/hip_conv.hip
    src/hip/vidu_avatar.hip
    src/hip/vidu_backbone.hip
    src/hip/vidu_refiner.hip
    src/hip/vidu_dac.hip
)
set_target_properties(vidu_amd_hip PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED YES
    CXX_SCAN_FOR_MODULES OFF
)
set_source_files_properties(
    src/hip/vidu_backbone.hip
    src/hip/vidu_refiner.hip
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
)
target_include_directories(vidu_amd_hip PUBLIC src SYSTEM PUBLIC "${VIDU_NLOHMANN_INCLUDE}")
target_compile_definitions(vidu_amd_hip PUBLIC
    HIPBLAS_V2
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
    _USE_MATH_DEFINES
    __HIP_PLATFORM_AMD__
)
target_link_libraries(vidu_amd_hip PUBLIC hip::host roc::hipblas)

add_library(vidu_amd_models STATIC
    src/models/model_loader.cpp
    src/models/vidu_avatar.cpp
    src/models/vidu_backbone.cpp
    src/models/vidu_refiner.cpp
    src/models/vidu_dac.cpp
    src/models/vidu_condition_encoders.cpp
    src/models/vidu_video_vae.cpp
    src/models/nanovsr.cpp
)
set_target_properties(vidu_amd_models PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(vidu_amd_models PUBLIC vidu_amd_hip)

option(LOCAVATAR_BUILD_TOKENIZER "Build Rust vidu-tokenizer.exe" ON)
set(tokenizer_output "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/vidu-tokenizer.exe")
set(tokenizer_build "${CMAKE_CURRENT_BINARY_DIR}/tokenizer-target")
if(LOCAVATAR_BUILD_TOKENIZER)
    find_program(LOCAVATAR_CARGO cargo REQUIRED)
    add_custom_command(
        OUTPUT "${tokenizer_output}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
        COMMAND ${CMAKE_COMMAND} -E env "CARGO_TARGET_DIR=${tokenizer_build}"
            "${LOCAVATAR_CARGO}" build --release --locked --manifest-path "${VIDU_TOKENIZER_ROOT}/Cargo.toml"
        COMMAND ${CMAKE_COMMAND} -E copy "${tokenizer_build}/release/vidu-tokenizer.exe" "${tokenizer_output}"
        DEPENDS "${VIDU_TOKENIZER_ROOT}/Cargo.toml" "${VIDU_TOKENIZER_ROOT}/Cargo.lock" "${VIDU_TOKENIZER_ROOT}/src/main.rs"
        VERBATIM
    )
    add_custom_target(vidu_tokenizer_cli DEPENDS "${tokenizer_output}")
endif()

add_executable(vidu_generate
    src/api/vidu_generate.cpp
    src/api/vidu_native_media.cpp
)
set_target_properties(vidu_generate PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(vidu_generate PRIVATE vidu_amd_models)
if(LOCAVATAR_BUILD_TOKENIZER)
    add_dependencies(vidu_generate vidu_tokenizer_cli)
endif()

add_executable(nanovsr_upscale
    src/api/nanovsr_upscale.cpp
)
set_target_properties(nanovsr_upscale PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_link_libraries(nanovsr_upscale PRIVATE vidu_amd_models)

add_executable(amd_gpu_probe
    src/api/amd_gpu_probe.cpp
)
set_target_properties(amd_gpu_probe PROPERTIES CXX_SCAN_FOR_MODULES OFF)
target_compile_definitions(amd_gpu_probe PRIVATE __HIP_PLATFORM_AMD__)
target_link_libraries(amd_gpu_probe PRIVATE hip::host)
