cmake_minimum_required(VERSION 3.25)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(WearActNative VERSION 0.1.0 LANGUAGES CXX CUDA)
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

# Reuse cuDNN discovered by parent or search via LOCAVATAR_CUDNN_ROOT.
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
        message(FATAL_ERROR "cuDNN headers and library are required. Pass -DLOCAVATAR_CUDNN_ROOT=/path/to/cudnn.")
    endif()
    set(LOCAVATAR_CUDNN_LIBRARIES "${LOCAVATAR_CUDNN_LIBRARY}")
    get_filename_component(_wa_cudnn_dir "${LOCAVATAR_CUDNN_LIBRARY}" DIRECTORY)
    if(WIN32)
        foreach(_sub cudnn_ops64_9 cudnn_cnn64_9 cudnn_heuristic64_9 cudnn_graph64_9 cudnn_engines_precompiled64_9 cudnn_engines_runtime_compiled64_9)
            if(EXISTS "${_wa_cudnn_dir}/${_sub}.lib")
                list(APPEND LOCAVATAR_CUDNN_LIBRARIES "${_wa_cudnn_dir}/${_sub}.lib")
            endif()
        endforeach()
    else()
        foreach(_sub libcudnn_ops.so.9 libcudnn_cnn.so.9 libcudnn_graph.so.9 libcudnn_engines_precompiled.so.9)
            if(EXISTS "${_wa_cudnn_dir}/${_sub}")
                list(APPEND LOCAVATAR_CUDNN_LIBRARIES "${_wa_cudnn_dir}/${_sub}")
            endif()
        endforeach()
    endif()
endif()

set(WEARACT_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../vidu-s3/third_party")
if(NOT EXISTS "${WEARACT_THIRD_PARTY_DIR}/flash-attn/flash.h")
    message(FATAL_ERROR "Missing shared third_party at ${WEARACT_THIRD_PARTY_DIR}")
endif()

set(WEARACT_NATIVE_SOURCES
    src/safetensors.cpp
    src/cuda_ops.cu
    src/wearact_dit.cpp
    "${WEARACT_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu"
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/wan22_vae.cpp")
    list(APPEND WEARACT_NATIVE_SOURCES src/wan22_vae.cpp src/wan22_vae_kernels.cu)
endif()

add_library(wearact_native_lib STATIC ${WEARACT_NATIVE_SOURCES})

set_source_files_properties(
    src/cuda_ops.cu
    "${WEARACT_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu"
    PROPERTIES
        COMPILE_OPTIONS "--expt-relaxed-constexpr;--expt-extended-lambda;--use_fast_math"
        COMPILE_DEFINITIONS "FLASHATTENTION_DISABLE_DROPOUT;FLASHATTENTION_DISABLE_ALIBI;FLASHATTENTION_DISABLE_SOFTCAP"
)

target_include_directories(wearact_native_lib
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${LOCAVATAR_CUDNN_INCLUDE}"
    PRIVATE
        "${WEARACT_THIRD_PARTY_DIR}/nlohmann/include"
        "${WEARACT_THIRD_PARTY_DIR}/flash-attn"
        "${WEARACT_THIRD_PARTY_DIR}/cutlass/include"
)

target_link_libraries(wearact_native_lib
    PUBLIC
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
        ${LOCAVATAR_CUDNN_LIBRARIES}
        Threads::Threads
)

add_executable(test_wearact_dit src/test_dit_parity.cpp)
target_link_libraries(test_wearact_dit PRIVATE wearact_native_lib)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")
    add_executable(wearact_native src/main.cpp)
    target_link_libraries(wearact_native PRIVATE wearact_native_lib)
endif()
