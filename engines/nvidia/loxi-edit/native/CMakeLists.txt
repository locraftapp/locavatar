cmake_minimum_required(VERSION 3.25)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(LoxiEditNative VERSION 0.1.0 LANGUAGES CXX CUDA)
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
        message(FATAL_ERROR "cuDNN 9 headers and library are required. Pass -DLOCAVATAR_CUDNN_ROOT=/path/to/cudnn.")
    endif()
    set(LOCAVATAR_CUDNN_LIBRARIES "${LOCAVATAR_CUDNN_LIBRARY}")
    get_filename_component(_lx_cudnn_dir "${LOCAVATAR_CUDNN_LIBRARY}" DIRECTORY)
    if(WIN32)
        foreach(_sub cudnn_ops64_9 cudnn_cnn64_9 cudnn_heuristic64_9 cudnn_graph64_9 cudnn_engines_precompiled64_9 cudnn_engines_runtime_compiled64_9)
            if(EXISTS "${_lx_cudnn_dir}/${_sub}.lib")
                list(APPEND LOCAVATAR_CUDNN_LIBRARIES "${_lx_cudnn_dir}/${_sub}.lib")
            endif()
        endforeach()
    else()
        foreach(_sub libcudnn_ops.so.9 libcudnn_cnn.so.9 libcudnn_graph.so.9 libcudnn_engines_precompiled.so.9)
            if(EXISTS "${_lx_cudnn_dir}/${_sub}")
                list(APPEND LOCAVATAR_CUDNN_LIBRARIES "${_lx_cudnn_dir}/${_sub}")
            endif()
        endforeach()
    endif()
endif()

set(LOXI_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../vidu-s3/third_party")
if(NOT EXISTS "${LOXI_THIRD_PARTY_DIR}/flash-attn/flash.h")
    message(FATAL_ERROR "Missing shared third_party at ${LOXI_THIRD_PARTY_DIR}")
endif()

set(LOXI_NATIVE_SOURCES
    src/safetensors.cpp
    src/cuda_ops.cu
    src/loxi_dit.cpp
    src/wan21_vae.cpp
    src/wan21_vae_kernels.cu
    "${LOXI_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu"
    "${LOXI_THIRD_PARTY_DIR}/sage-attention/quant_qk_int8.cu"
    "${LOXI_THIRD_PARTY_DIR}/sage-attention/quant_v_int8.cu"
    "${LOXI_THIRD_PARTY_DIR}/sage-attention/sage_attn_launcher.cu"
)

add_library(loxi_native_lib STATIC ${LOXI_NATIVE_SOURCES})

set_source_files_properties(
    src/cuda_ops.cu
    "${LOXI_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu"
    "${LOXI_THIRD_PARTY_DIR}/sage-attention/quant_qk_int8.cu"
    "${LOXI_THIRD_PARTY_DIR}/sage-attention/quant_v_int8.cu"
    "${LOXI_THIRD_PARTY_DIR}/sage-attention/sage_attn_launcher.cu"
    PROPERTIES
        COMPILE_OPTIONS "--expt-relaxed-constexpr;--expt-extended-lambda;--use_fast_math"
        COMPILE_DEFINITIONS "FLASHATTENTION_DISABLE_DROPOUT;FLASHATTENTION_DISABLE_ALIBI;FLASHATTENTION_DISABLE_SOFTCAP"
)

target_include_directories(loxi_native_lib
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
    PRIVATE
        "${LOCAVATAR_CUDNN_INCLUDE}"
        "${LOXI_THIRD_PARTY_DIR}/nlohmann/include"
        "${LOXI_THIRD_PARTY_DIR}/flash-attn"
        "${LOXI_THIRD_PARTY_DIR}/sage-attention"
        "${LOXI_THIRD_PARTY_DIR}/cutlass/include"
)

target_link_libraries(loxi_native_lib
    PUBLIC
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
        ${LOCAVATAR_CUDNN_LIBRARIES}
        Threads::Threads
)

add_executable(loxi_native src/main.cpp)
target_link_libraries(loxi_native PRIVATE loxi_native_lib)
