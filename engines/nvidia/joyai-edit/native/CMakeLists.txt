cmake_minimum_required(VERSION 3.25)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(JoyAIEditNative VERSION 0.1.0 LANGUAGES CXX CUDA)
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "CUDA SM architecture (native, 89=4090, 90=H100, 120=5090)")
    endif()
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

if(NOT LOCAVATAR_CUDNN_INCLUDE OR NOT LOCAVATAR_CUDNN_LIBRARIES)
    set(LOCAVATAR_CUDNN_ROOT "" CACHE PATH "cuDNN 9 installation root")
    if(LOCAVATAR_CUDNN_ROOT)
        find_path(LOCAVATAR_CUDNN_INCLUDE cudnn.h PATHS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES include NO_DEFAULT_PATH)
        find_library(LOCAVATAR_CUDNN_LIBRARY NAMES libcudnn.so.9 cudnn PATHS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH)
    endif()
    find_path(LOCAVATAR_CUDNN_INCLUDE cudnn.h HINTS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES include)
    find_library(LOCAVATAR_CUDNN_LIBRARY NAMES libcudnn.so.9 cudnn HINTS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES lib lib64)
    if(NOT LOCAVATAR_CUDNN_INCLUDE OR NOT LOCAVATAR_CUDNN_LIBRARY)
        message(FATAL_ERROR "cuDNN 9 headers and library are required. Pass -DLOCAVATAR_CUDNN_ROOT=/path/to/cudnn.")
    endif()
    set(LOCAVATAR_CUDNN_LIBRARIES "${LOCAVATAR_CUDNN_LIBRARY}")
    get_filename_component(_ja_cudnn_dir "${LOCAVATAR_CUDNN_LIBRARY}" DIRECTORY)
    foreach(_sub libcudnn_ops.so.9 libcudnn_cnn.so.9 libcudnn_graph.so.9 libcudnn_engines_precompiled.so.9)
        if(EXISTS "${_ja_cudnn_dir}/${_sub}")
            list(APPEND LOCAVATAR_CUDNN_LIBRARIES "${_ja_cudnn_dir}/${_sub}")
        endif()
    endforeach()
endif()

set(JOYAI_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../vidu-s3/third_party")
if(NOT EXISTS "${JOYAI_THIRD_PARTY_DIR}/flash-attn/flash.h")
    message(FATAL_ERROR "Missing shared third_party at ${JOYAI_THIRD_PARTY_DIR}")
endif()

set(JOYAI_NATIVE_SOURCES
    src/safetensors.cpp
    src/cuda_ops.cu
    src/flash_fwd_hdim128_bf16_causal.cu
    "${JOYAI_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu"
)

foreach(_src
    src/joyai_vae.cpp
    src/joyai_vae_kernels.cu
    src/joyai_dit.cpp
    src/qwen2_tokenizer.cpp
    src/mimo_vl.cpp
)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_src}")
        list(APPEND JOYAI_NATIVE_SOURCES "${_src}")
    endif()
endforeach()

add_library(joyai_native_lib STATIC ${JOYAI_NATIVE_SOURCES})

set_source_files_properties(
    src/cuda_ops.cu
    src/flash_fwd_hdim128_bf16_causal.cu
    "${JOYAI_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu"
    PROPERTIES
        COMPILE_OPTIONS "--expt-relaxed-constexpr;--expt-extended-lambda;--use_fast_math"
        COMPILE_DEFINITIONS "FLASHATTENTION_DISABLE_DROPOUT;FLASHATTENTION_DISABLE_ALIBI;FLASHATTENTION_DISABLE_SOFTCAP"
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/joyai_vae_kernels.cu")
    set_source_files_properties(
        src/joyai_vae_kernels.cu
        PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr;--use_fast_math"
    )
endif()

target_include_directories(joyai_native_lib
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${LOCAVATAR_CUDNN_INCLUDE}"
    PRIVATE
        "${JOYAI_THIRD_PARTY_DIR}/nlohmann/include"
        "${JOYAI_THIRD_PARTY_DIR}/flash-attn"
        "${JOYAI_THIRD_PARTY_DIR}/cutlass/include"
)

target_link_libraries(joyai_native_lib
    PUBLIC
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
        ${LOCAVATAR_CUDNN_LIBRARIES}
        Threads::Threads
)

foreach(_test test_joyai_ops test_joyai_vae test_joyai_dit test_mimo_vl)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/${_test}.cpp")
        add_executable(${_test} "src/${_test}.cpp")
        target_link_libraries(${_test} PRIVATE joyai_native_lib)
        target_include_directories(${_test} PRIVATE "${JOYAI_THIRD_PARTY_DIR}/nlohmann/include")
    endif()
endforeach()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")
    add_executable(joyai_edit_native src/main.cpp)
    target_link_libraries(joyai_edit_native PRIVATE joyai_native_lib)
    target_include_directories(joyai_edit_native PRIVATE "${JOYAI_THIRD_PARTY_DIR}/nlohmann/include")
endif()
