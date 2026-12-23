#define NOMINMAX
#include <windows.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <filesystem>

int main(int argc, char** argv) {
    wchar_t exe[32768];
    const auto length = GetModuleFileNameW(nullptr, exe, 32768);
    if (!length || length >= 32768) {
        std::fprintf(stderr, "Cannot locate the nanovsr_upscale directory\n");
        return 1;
    }
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess || !devices) {
        std::fprintf(stderr, "A CUDA-capable device is required: %s\n", cudaGetErrorString(status));
        return 1;
    }
    const auto init = cudaSetDevice(0);
    if (init != cudaSuccess) {
        std::fprintf(stderr, "Cannot initialize the CUDA context: %s\n", cudaGetErrorString(init));
        return 1;
    }
    SetDllDirectoryW(L"");
    const auto module = std::filesystem::path(exe).parent_path() / "vidu_worker.dll";
    const HMODULE worker = LoadLibraryW(module.c_str());
    if (!worker) {
        std::fprintf(stderr, "Cannot load vidu_worker.dll or its dependencies (%lu)\n", GetLastError());
        return 1;
    }
    using Entry = int (*)(int, char**);
    const auto entry = reinterpret_cast<Entry>(GetProcAddress(worker, "nanovsr_upscale_main"));
    if (!entry) {
        std::fprintf(stderr, "Missing nanovsr_upscale_main entry point\n");
        return 1;
    }
    return entry(argc, argv);
}
