# Windows AMD ROCm / HIP platform configuration for LocAvatar
if(NOT DEFINED CMAKE_HIP_COMPILER OR CMAKE_HIP_COMPILER STREQUAL "")
    if(DEFINED ENV{HIP_PATH} AND NOT "$ENV{HIP_PATH}" STREQUAL "")
        file(TO_CMAKE_PATH "$ENV{HIP_PATH}" _hip_root)
        set(CMAKE_HIP_COMPILER "${_hip_root}/bin/clang++.exe" CACHE FILEPATH "AMD HIP compiler")
        set(CMAKE_HIP_COMPILER_ROCM_ROOT "${_hip_root}" CACHE PATH "AMD ROCm root")
        list(PREPEND CMAKE_PREFIX_PATH "${_hip_root}")
    endif()
endif()

set(HIP_PLATFORM "amd" CACHE STRING "HIP platform")
set(CMAKE_HIP_ARCHITECTURES "gfx1100;gfx1101;gfx1102;gfx1151" CACHE STRING "AMD GPU offload architectures (RDNA 3 / 3.5: RX 7600-7900 XTX & Radeon 8060S)")
set(CMAKE_CXX_SCAN_FOR_MODULES OFF CACHE BOOL "Disable C++20 module scanning for Clang/MSVC HIP builds")

enable_language(HIP)
find_package(hip CONFIG REQUIRED)
find_package(hipblas CONFIG REQUIRED)
