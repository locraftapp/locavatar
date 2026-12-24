find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Reuse cuDNN discovered by vidu-s3 if already populated; otherwise find it here.
if(NOT LOCAVATAR_CUDNN_INCLUDE OR NOT LOCAVATAR_CUDNN_LIBRARIES)
    set(LOCAVATAR_CUDNN_ROOT "" CACHE PATH "cuDNN installation root")
    if(LOCAVATAR_CUDNN_ROOT)
        find_path(LOCAVATAR_CUDNN_INCLUDE cudnn.h PATHS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES include NO_DEFAULT_PATH)
        if(WIN32)
            find_library(LOCAVATAR_CUDNN_LIBRARY NAMES cudnn64_9 cudnn cudnn64 PATHS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES lib lib/x64 NO_DEFAULT_PATH)
        else()
            find_library(LOCAVATAR_CUDNN_LIBRARY NAMES libcudnn.so.9 cudnn PATHS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH)
        endif()
    endif()
    find_path(LOCAVATAR_CUDNN_INCLUDE cudnn.h HINTS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES include)
    if(WIN32)
        find_library(LOCAVATAR_CUDNN_LIBRARY NAMES cudnn64_9 cudnn cudnn64 HINTS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES lib lib/x64)
    else()
        find_library(LOCAVATAR_CUDNN_LIBRARY NAMES libcudnn.so.9 cudnn HINTS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES lib lib64)
    endif()
    if(NOT LOCAVATAR_CUDNN_INCLUDE OR NOT LOCAVATAR_CUDNN_LIBRARY)
        message(FATAL_ERROR "cuDNN headers and library are required for H3. Set LOCAVATAR_CUDNN_ROOT if installed outside system paths.")
    endif()
    set(LOCAVATAR_CUDNN_LIBRARIES "${LOCAVATAR_CUDNN_LIBRARY}")
    get_filename_component(_h3_cudnn_lib_dir "${LOCAVATAR_CUDNN_LIBRARY}" DIRECTORY)
    if(WIN32)
        foreach(_cudnn_sub cudnn_ops64_9 cudnn_cnn64_9 cudnn_heuristic64_9 cudnn_graph64_9 cudnn_engines_precompiled64_9 cudnn_engines_runtime_compiled64_9)
            if(EXISTS "${_h3_cudnn_lib_dir}/${_cudnn_sub}.lib")
                list(APPEND LOCAVATAR_CUDNN_LIBRARIES "${_h3_cudnn_lib_dir}/${_cudnn_sub}.lib")
            endif()
        endforeach()
    else()
        foreach(_cudnn_sub libcudnn_ops.so.9 libcudnn_cnn.so.9)
            if(EXISTS "${_h3_cudnn_lib_dir}/${_cudnn_sub}")
                list(APPEND LOCAVATAR_CUDNN_LIBRARIES "${_h3_cudnn_lib_dir}/${_cudnn_sub}")
            endif()
        endforeach()
    endif()
endif()

# Validate CUDA toolkit / library major match to prevent subtle FP8/NVFP4 runtime errors.
foreach(h3_cuda_library cudart cublas cublasLt)
    get_target_property(h3_cuda_location CUDA::${h3_cuda_library} IMPORTED_LOCATION)
    if(h3_cuda_location AND EXISTS "${h3_cuda_location}")
        get_filename_component(h3_cuda_realpath "${h3_cuda_location}" REALPATH)
        if(h3_cuda_realpath MATCHES "[.]so[.]([0-9]+)")
            if(NOT CMAKE_MATCH_1 STREQUAL "${CUDAToolkit_VERSION_MAJOR}")
                message(FATAL_ERROR
                    "CUDA toolkit/library major mismatch: ${CUDAToolkit_VERSION} vs "
                    "${h3_cuda_realpath}. Use a fresh build directory and set "
                    "CMAKE_CUDA_COMPILER and CUDAToolkit_ROOT to the same toolkit.")
            endif()
        endif()
    endif()
endforeach()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

option(H3_BUILD_CLI "Build H3 / SenseNova-Realita CLI executables" ON)
option(H3_BUILD_TESTS "Build H3 native unit tests" ON)

# Share vendored third_party headers/kernels with vidu-s3 (identical CUTLASS/FlashAttn/SageAttn/nlohmann).
set(H3_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../vidu-s3/third_party")
if(NOT EXISTS "${H3_THIRD_PARTY_DIR}/nlohmann/include/nlohmann/json.hpp")
    message(FATAL_ERROR "Missing shared third_party directory at ${H3_THIRD_PARTY_DIR}")
endif()

add_library(h3_nlohmann_json INTERFACE)
target_include_directories(h3_nlohmann_json SYSTEM INTERFACE "${H3_THIRD_PARTY_DIR}/nlohmann/include")

# Use matching CUDA 12 wheel runtime if LOCAVATAR_LIBTORCH_ROOT provides it, else system CUDAToolkit.
set(h3_cuda_runtime CUDA::cudart CUDA::cublas CUDA::cublasLt)
if(DEFINED LOCAVATAR_LIBTORCH_ROOT AND LOCAVATAR_LIBTORCH_ROOT)
    set(_h3_wheel_nvidia "${LOCAVATAR_LIBTORCH_ROOT}/../nvidia")
    if(EXISTS "${_h3_wheel_nvidia}/cuda_runtime/lib/libcudart.so.12" AND
       EXISTS "${_h3_wheel_nvidia}/cublas/lib/libcublas.so.12" AND
       EXISTS "${_h3_wheel_nvidia}/cublas/lib/libcublasLt.so.12")
        set(h3_cuda_runtime
            "${_h3_wheel_nvidia}/cuda_runtime/lib/libcudart.so.12"
            "${_h3_wheel_nvidia}/cublas/lib/libcublas.so.12"
            "${_h3_wheel_nvidia}/cublas/lib/libcublasLt.so.12")
    endif()
endif()

add_library(h3_core STATIC
    src/core/tensor.cpp
    src/core/tensor.cu
    src/core/memory.cpp
    src/core/context.cpp
    src/core/ops.cpp
    src/cuda/matmul.cu
    src/cuda/normalization.cu
    src/cuda/linear.cu
    src/cuda/h3_kernels.cu
    src/cuda/h3_nvfp4_gemm.cu
    src/cuda/h3_lora_merge.cu
    src/cuda/flash_attention.cu
    src/cuda/h3_conv.cu
    "${H3_THIRD_PARTY_DIR}/sage-attention/quant_qk_int8.cu"
    "${H3_THIRD_PARTY_DIR}/sage-attention/quant_v_int8.cu"
    "${H3_THIRD_PARTY_DIR}/sage-attention/sage_attn_launcher.cu"
    "${H3_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim64_bf16_sm80.cu"
    "${H3_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu"
)
set_source_files_properties(
    src/cuda/h3_lora_merge.cu
    src/cuda/h3_kernels.cu
    PROPERTIES COMPILE_OPTIONS "--fmad=false"
)
set_source_files_properties(
    src/cuda/h3_nvfp4_gemm.cu
    PROPERTIES COMPILE_OPTIONS "--ptxas-options=-v"
)
set_source_files_properties(
    src/cuda/flash_attention.cu
    "${H3_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim64_bf16_sm80.cu"
    "${H3_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu"
    PROPERTIES
        COMPILE_OPTIONS "--expt-relaxed-constexpr;--expt-extended-lambda;--use_fast_math"
        COMPILE_DEFINITIONS "FLASHATTENTION_DISABLE_DROPOUT;FLASHATTENTION_DISABLE_ALIBI;FLASHATTENTION_DISABLE_SOFTCAP"
)

target_include_directories(h3_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    PRIVATE
        "${LOCAVATAR_CUDNN_INCLUDE}"
        "${H3_THIRD_PARTY_DIR}/flash-attn"
        "${H3_THIRD_PARTY_DIR}/cutlass/include"
        "${H3_THIRD_PARTY_DIR}/sage-attention"
)
target_include_directories(h3_core SYSTEM PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(h3_core
    PUBLIC
        ${h3_cuda_runtime}
        ${LOCAVATAR_CUDNN_LIBRARIES}
        Threads::Threads
)

add_library(h3_cuda STATIC
    src/cuda/attention.cu
    src/cuda/conv3d.cu
)
target_include_directories(h3_cuda PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(h3_cuda PUBLIC h3_core)

add_library(h3_models STATIC
    src/models/model_loader.cpp
    src/models/h3_transformer.cpp
    src/cuda/h3_latent_upscaler.cu
    src/cuda/h3_dwd.cu
    src/models/h3_video_vae.cpp
    src/models/h3_audio_vae.cpp
    src/models/h3_text_encoder.cpp
    src/models/h3_vision_encoder.cpp
    src/models/attention.cpp
    src/models/dit_block.cpp
    src/models/vae.cpp
)
target_include_directories(h3_models PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src" PRIVATE "${LOCAVATAR_CUDNN_INCLUDE}")
target_link_libraries(h3_models PUBLIC h3_core h3_cuda h3_nlohmann_json)

if(WIN32)
    add_library(h3_api STATIC src/api/h3_api.cpp)
else()
    add_library(h3_api SHARED src/api/h3_api.cpp)
endif()
target_link_libraries(h3_api PRIVATE h3_core h3_models h3_cuda)

if(H3_BUILD_CLI)
    add_executable(h3_generate src/api/native_generate.cpp)
    target_link_libraries(h3_generate PRIVATE h3_models)

    add_executable(h3_stream_daemon src/api/h3_stream_daemon.cpp)
    target_link_libraries(h3_stream_daemon PRIVATE h3_models)

    add_executable(h3_decode src/api/native_decode.cpp)
    target_link_libraries(h3_decode PRIVATE h3_models)

    add_executable(h3_media src/api/native_media.cpp)
    target_link_libraries(h3_media PRIVATE h3_models)

    add_executable(h3_upscale src/api/native_upscale.cpp)
    target_link_libraries(h3_upscale PRIVATE h3_models)
endif()

if(H3_BUILD_TESTS)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)

    add_executable(test_h3_temporal tests/test_h3_temporal.cpp)
    target_link_libraries(test_h3_temporal PRIVATE h3_core h3_nlohmann_json)
    add_test(NAME h3_temporal_numpy_reference
        COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/compare_h3_temporal.py" $<TARGET_FILE:test_h3_temporal>)

    add_executable(test_h3_schedule tests/test_h3_schedule.cpp)
    target_include_directories(test_h3_schedule PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME h3_acceleration_schedules COMMAND test_h3_schedule)

    add_executable(test_h3_edit tests/test_h3_edit.cpp)
    target_include_directories(test_h3_edit PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    add_test(NAME h3_masked_edit_invariants COMMAND test_h3_edit)

    add_executable(test_h3 tests/test_h3.cpp)
    target_link_libraries(test_h3 PRIVATE h3_core h3_cuda)
    add_test(NAME h3_cuda_smoke COMMAND test_h3)

    add_executable(test_model_loader tests/test_model_loader.cpp)
    target_link_libraries(test_model_loader PRIVATE h3_models)
    add_test(NAME h3_float_format_conversions COMMAND test_model_loader --self-test)

    add_executable(test_scaled_linear tests/test_scaled_linear.cpp)
    target_link_libraries(test_scaled_linear PRIVATE h3_models)
    add_test(NAME h3_scaled_linear COMMAND test_scaled_linear)

    add_executable(test_h3_lora_swiglu tests/test_h3_lora_swiglu.cpp)
    target_link_libraries(test_h3_lora_swiglu PRIVATE h3_models)
    add_test(NAME h3_merged_fp8_swiglu COMMAND test_h3_lora_swiglu)
endif()
