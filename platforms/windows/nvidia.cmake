# Windows + NVIDIA (CUDA) platform configuration for LocAvatar.
#
# Mirrors platforms/linux/nvidia.cmake: the engine is the same code base, only
# the toolchain and library naming differ.

set(CMAKE_CUDA_ARCHITECTURES "80-real;86-real;89-real;90-real;120a-real;120-virtual" CACHE STRING "CUDA architectures (80/86 Ampere, 89 Ada, 90 Hopper, 120a Blackwell + compute_120 PTX on CUDA 12.8+)")
enable_language(CUDA)

if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)120" AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
    message(FATAL_ERROR "The RTX 5090 build requires CUDA Toolkit 12.8 or newer.")
endif()

# MSVC hides the M_* math constants unless this is defined before <cmath>;
# flash-attention's softmax.h relies on M_LOG2E.
add_compile_definitions(_USE_MATH_DEFINES)

# MSVC host compiler settings. /bigobj is required by the flash-attention and
# cutlass translation units; /utf-8 keeps source literals intact.
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
    $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
    $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc>
    # MSVC reports __cplusplus as 199711L without /Zc:__cplusplus, which makes
    # cutlass take its pre-C++17 branch and drop is_unsigned_v.
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>
    # Sources carry UTF-8 (Chinese) comments; without this the MSVC host pass
    # decodes them as the ANSI code page and chokes on the bytes.
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/std:c++17>
    $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
)

# Windows DLLs export nothing by default (Linux exports everything). The engine
# splits into vidu_refiner / vidu_conditioning shared libraries whose C API is
# consumed by vidu_generate, so let CMake generate the .def files.
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

# OpenSSL is not part of the Windows SDK; point this at a prebuilt package.
set(OPENSSL_ROOT_DIR "" CACHE PATH "OpenSSL installation root (OpenSSL::Crypto is required)")
