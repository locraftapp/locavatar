find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(LOCAVATAR_LIBTORCH_ROOT "" CACHE PATH "CUDA-enabled Linux LibTorch root or torch package directory")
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
    find_library(LOCAVATAR_CUDNN_LIBRARY NAMES cudnn64_9 cudnn cudnn64
        HINTS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES lib lib/x64)
else()
    find_library(LOCAVATAR_CUDNN_LIBRARY NAMES libcudnn.so.9 cudnn
        HINTS "${LOCAVATAR_CUDNN_ROOT}" PATH_SUFFIXES lib lib64)
endif()
if(NOT LOCAVATAR_CUDNN_INCLUDE OR NOT LOCAVATAR_CUDNN_LIBRARY)
    message(FATAL_ERROR "cuDNN headers and library are required. Set LOCAVATAR_CUDNN_ROOT if installed outside system paths.")
endif()
set(LOCAVATAR_CUDNN_LIBRARIES "${LOCAVATAR_CUDNN_LIBRARY}")
get_filename_component(_cudnn_lib_dir "${LOCAVATAR_CUDNN_LIBRARY}" DIRECTORY)
if(WIN32)
    foreach(_cudnn_sub cudnn_ops64_9 cudnn_cnn64_9 cudnn_heuristic64_9 cudnn_graph64_9 cudnn_engines_precompiled64_9 cudnn_engines_runtime_compiled64_9)
        if(EXISTS "${_cudnn_lib_dir}/${_cudnn_sub}.lib")
            list(APPEND LOCAVATAR_CUDNN_LIBRARIES "${_cudnn_lib_dir}/${_cudnn_sub}.lib")
        endif()
    endforeach()
else()
    foreach(_cudnn_sub libcudnn_ops.so.9 libcudnn_cnn.so.9)
        if(EXISTS "${_cudnn_lib_dir}/${_cudnn_sub}")
            list(APPEND LOCAVATAR_CUDNN_LIBRARIES "${_cudnn_lib_dir}/${_cudnn_sub}")
        endif()
    endforeach()
endif()
if(NOT EXISTS "${LOCAVATAR_LIBTORCH_ROOT}/include/ATen/ATen.h")
    message(FATAL_ERROR "Set LOCAVATAR_LIBTORCH_ROOT to the CUDA-enabled LibTorch root.")
endif()

add_library(vidu_torch INTERFACE)
if(MSVC)
    # ATen CUDA kernels register dynamically; force the same import as LibTorch's own CMake targets.
    target_link_options(vidu_torch INTERFACE "LINKER:/INCLUDE:?warp_size@cuda@at@@YAHXZ")
endif()
target_include_directories(vidu_torch SYSTEM INTERFACE "${LOCAVATAR_LIBTORCH_ROOT}/include"
    "${LOCAVATAR_LIBTORCH_ROOT}/include/torch/csrc/api/include")
foreach(component torch_cpu torch_cuda c10 c10_cuda)
    if(WIN32)
        set(library "${LOCAVATAR_LIBTORCH_ROOT}/lib/${component}.lib")
    else()
        set(library "${LOCAVATAR_LIBTORCH_ROOT}/lib/lib${component}.so")
    endif()
    if(NOT EXISTS "${library}")
        message(FATAL_ERROR "Missing LibTorch component ${library}")
    endif()
    target_link_libraries(vidu_torch INTERFACE "${library}")
endforeach()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

set(wheel_nvidia "${LOCAVATAR_LIBTORCH_ROOT}/../nvidia")
set(vidu_cuda_runtime CUDA::cudart CUDA::cublas CUDA::cublasLt)
if(NOT WIN32 AND EXISTS "${wheel_nvidia}/cuda_runtime/lib/libcudart.so.12" AND
   EXISTS "${wheel_nvidia}/cublas/lib/libcublas.so.12" AND
   EXISTS "${wheel_nvidia}/cublas/lib/libcublasLt.so.12")
    set(vidu_cuda_runtime "${wheel_nvidia}/cuda_runtime/lib/libcudart.so.12"
        "${wheel_nvidia}/cublas/lib/libcublas.so.12"
        "${wheel_nvidia}/cublas/lib/libcublasLt.so.12")
endif()

set(VIDU_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party")
if(NOT EXISTS "${VIDU_THIRD_PARTY_DIR}/nlohmann/include/nlohmann/json.hpp")
    message(FATAL_ERROR "Missing shared third_party directory at ${VIDU_THIRD_PARTY_DIR}")
endif()

set(vidu_sm75_only OFF)
if(CMAKE_CUDA_ARCHITECTURES MATCHES "^75$")
    set(vidu_sm75_only ON)
endif()

set(vidu_cuda_sources
    src/core/tensor.cpp src/core/tensor.cu src/core/ops.cpp
    src/cuda/matmul.cu src/cuda/normalization.cu src/cuda/linear.cu
    src/cuda/attention.cu src/cuda/conv3d.cu src/cuda/flash_attention.cu src/cuda/h3_conv.cu)
if(NOT vidu_sm75_only)
    list(APPEND vidu_cuda_sources
        "${VIDU_THIRD_PARTY_DIR}/sage-attention/quant_qk_int8.cu" "${VIDU_THIRD_PARTY_DIR}/sage-attention/quant_v_int8.cu"
        "${VIDU_THIRD_PARTY_DIR}/sage-attention/sage_attn_launcher.cu"
        "${VIDU_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim64_bf16_sm80.cu"
        "${VIDU_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu")
endif()

list(APPEND vidu_cuda_sources src/platform/sha256.cpp)
if(WIN32)
    list(APPEND vidu_cuda_sources src/platform/platform_win32.cpp)
    add_library(vidu_cuda STATIC ${vidu_cuda_sources})
else()
    list(APPEND vidu_cuda_sources src/platform/platform_posix.cpp)
    add_library(vidu_cuda SHARED ${vidu_cuda_sources})
endif()
target_include_directories(vidu_cuda PUBLIC src PRIVATE "${LOCAVATAR_CUDNN_INCLUDE}"
    "${VIDU_THIRD_PARTY_DIR}/flash-attn" "${VIDU_THIRD_PARTY_DIR}/cutlass/include" "${VIDU_THIRD_PARTY_DIR}/sage-attention")
target_include_directories(vidu_cuda SYSTEM PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(vidu_cuda PUBLIC ${vidu_cuda_runtime}
    ${LOCAVATAR_CUDNN_LIBRARIES} Threads::Threads)
if(vidu_sm75_only)
    target_compile_definitions(vidu_cuda PRIVATE LOCAVATAR_NO_SM80_FLASH)
else()
    set_source_files_properties(src/cuda/flash_attention.cu
        "${VIDU_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim64_bf16_sm80.cu" "${VIDU_THIRD_PARTY_DIR}/flash-attn/flash_fwd_hdim128_bf16_sm80.cu"
        PROPERTIES COMPILE_OPTIONS "--expt-relaxed-constexpr;--expt-extended-lambda;--use_fast_math"
        COMPILE_DEFINITIONS "FLASHATTENTION_DISABLE_DROPOUT;FLASHATTENTION_DISABLE_ALIBI;FLASHATTENTION_DISABLE_SOFTCAP")
endif()
set_source_files_properties(src/cuda/vidu_refiner.cu src/cuda/vidu_backbone.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")

add_library(vidu_avatar STATIC
    src/models/model_loader.cpp src/models/vidu_avatar.cpp src/cuda/vidu_avatar.cu
    src/models/vidu_refiner.cpp src/cuda/vidu_refiner.cu src/models/vidu_backbone.cpp src/cuda/vidu_backbone.cu
    src/models/vidu_dac.cpp src/cuda/vidu_dac.cu src/models/vidu_backbone_aten.cpp)
target_compile_definitions(vidu_avatar PRIVATE LOCRAFT_VIDU_USE_ATEN)
target_include_directories(vidu_avatar SYSTEM PUBLIC "${VIDU_THIRD_PARTY_DIR}/nlohmann/include")
target_link_libraries(vidu_avatar PUBLIC vidu_cuda PRIVATE vidu_torch)

if(WIN32)
    # Loading a DLL that registers CUDA fat binaries runs under the loader lock
    # and deadlocks on Windows, so keep these as static archives there.
    add_library(vidu_refiner STATIC src/api/vidu_refiner_api.cpp)
else()
    add_library(vidu_refiner SHARED src/api/vidu_refiner_api.cpp)
endif()
target_link_libraries(vidu_refiner PRIVATE vidu_avatar)
if(NOT WIN32)
    target_link_options(vidu_refiner PRIVATE "LINKER:--no-as-needed")
endif()

if(WIN32)
    add_library(vidu_conditioning STATIC src/models/vidu_video_vae.cpp src/models/vidu_condition_encoders.cpp)
else()
    add_library(vidu_conditioning SHARED src/models/vidu_video_vae.cpp src/models/vidu_condition_encoders.cpp)
endif()
target_link_libraries(vidu_conditioning PRIVATE vidu_avatar vidu_torch)
if(NOT WIN32)
    target_link_options(vidu_conditioning PRIVATE "LINKER:--no-as-needed")
endif()

set(LOCAVATAR_PYTHON_TOKENIZER "" CACHE FILEPATH "Optional Python interpreter with tokenizers==0.22.2 for vidu-tokenizer")
set(tokenizer_root "${CMAKE_CURRENT_SOURCE_DIR}/tokenizer")
if(WIN32)
    set(tokenizer_bin "vidu-tokenizer.exe")
else()
    set(tokenizer_bin "vidu-tokenizer")
endif()
set(tokenizer_output "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${tokenizer_bin}")
set(tokenizer_build "${CMAKE_CURRENT_BINARY_DIR}/tokenizer-target")
if(LOCAVATAR_PYTHON_TOKENIZER)
    set(tokenizer_script "${CMAKE_CURRENT_BINARY_DIR}/vidu-tokenizer.py")
    file(WRITE "${tokenizer_script}"
        "#!${LOCAVATAR_PYTHON_TOKENIZER}\n"
        "import json, sys\n"
        "from tokenizers import Tokenizer\n"
        "tok = Tokenizer.from_file(sys.argv[1])\n"
        "tok.enable_truncation(max_length=4096)\n"
        "captions = json.loads(sys.stdin.read())\n"
        "encoded = tok.encode_batch(captions, add_special_tokens=True)\n"
        "json.dump([seq.ids for seq in encoded], sys.stdout)\n")
    if(WIN32)
        add_custom_command(OUTPUT "${tokenizer_output}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
            COMMAND ${CMAKE_COMMAND} -E copy "${tokenizer_script}" "${tokenizer_output}"
            DEPENDS "${tokenizer_script}"
            VERBATIM)
    else()
        add_custom_command(OUTPUT "${tokenizer_output}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
            COMMAND ${CMAKE_COMMAND} -E copy "${tokenizer_script}" "${tokenizer_output}"
            COMMAND chmod +x "${tokenizer_output}"
            DEPENDS "${tokenizer_script}"
            VERBATIM)
    endif()
else()
    find_program(LOCAVATAR_CARGO cargo REQUIRED)
    add_custom_command(OUTPUT "${tokenizer_output}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}"
        COMMAND ${CMAKE_COMMAND} -E env "CARGO_TARGET_DIR=${tokenizer_build}"
            "${LOCAVATAR_CARGO}" build --release --locked --manifest-path "${tokenizer_root}/Cargo.toml"
        COMMAND ${CMAKE_COMMAND} -E copy "${tokenizer_build}/release/${tokenizer_bin}" "${tokenizer_output}"
        DEPENDS "${tokenizer_root}/Cargo.toml" "${tokenizer_root}/Cargo.lock" "${tokenizer_root}/src/main.rs"
        VERBATIM)
endif()
add_custom_target(vidu_tokenizer_cli DEPENDS "${tokenizer_output}")

set(vidu_generate_sources src/api/vidu_generate.cpp src/api/vidu_native_media.cpp src/models/nanovsr.cpp)
if(WIN32)
    # Loading CUDA-aware LibTorch imports during EXE startup can deadlock the
    # Windows loader before main. Initialize the driver from main, then load
    # ATen CUDA registrations and the worker in the same process.
    add_library(vidu_worker MODULE ${vidu_generate_sources} src/api/nanovsr_upscale.cpp)
    target_link_libraries(vidu_worker PRIVATE vidu_avatar vidu_refiner vidu_conditioning vidu_torch)
    set_target_properties(vidu_worker PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS OFF
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
    add_executable(vidu_generate src/platform/worker_main_win32.cpp)
    target_link_libraries(vidu_generate PRIVATE CUDA::cudart)
    add_dependencies(vidu_generate vidu_worker)
    add_executable(nanovsr_upscale src/platform/nanovsr_main_win32.cpp)
    target_link_libraries(nanovsr_upscale PRIVATE CUDA::cudart)
    add_dependencies(nanovsr_upscale vidu_worker)
else()
    add_executable(vidu_generate ${vidu_generate_sources})
    target_link_libraries(vidu_generate PRIVATE vidu_avatar vidu_refiner vidu_conditioning vidu_torch)
    add_executable(vidu_vtuber_generate src/api/vidu_vtuber_generate.cpp src/api/vidu_native_media.cpp src/models/nanovsr.cpp)
    target_link_libraries(vidu_vtuber_generate PRIVATE vidu_avatar vidu_refiner vidu_conditioning vidu_torch)
    add_dependencies(vidu_vtuber_generate vidu_tokenizer_cli)
    add_executable(nanovsr_upscale src/api/nanovsr_upscale.cpp src/models/nanovsr.cpp)
    target_link_libraries(nanovsr_upscale PRIVATE vidu_avatar vidu_torch)
endif()
add_executable(nv_gpu_probe src/api/nv_gpu_probe.cpp)
target_link_libraries(nv_gpu_probe PRIVATE CUDA::cudart)
add_dependencies(vidu_generate vidu_tokenizer_cli)
add_executable(vidu_validate src/api/vidu_validate.cpp)
target_link_libraries(vidu_validate PRIVATE vidu_avatar)

if(EXISTS "${wheel_nvidia}/nccl/lib/libnccl.so.2")
    target_link_libraries(vidu_generate PRIVATE "${wheel_nvidia}/nccl/lib/libnccl.so.2")
    target_link_libraries(vidu_vtuber_generate PRIVATE "${wheel_nvidia}/nccl/lib/libnccl.so.2")
endif()
