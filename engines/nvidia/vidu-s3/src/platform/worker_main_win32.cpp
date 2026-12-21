// Do not import c10_cuda or torch_cuda until the Windows loader has released
// its process startup lock. Keep both libraries loaded for the worker lifetime.
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <filesystem>

int main(int argc, char** argv) {
    wchar_t exe[32768];
    const auto length = GetModuleFileNameW(nullptr, exe, 32768);
    if (!length || length >= 32768) {
        std::fprintf(stderr, "Cannot locate the LocAvatar worker directory\n");
        return 1;
    }
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess || !devices) {
        std::fprintf(stderr, "A CUDA-capable device is required: %s\n", cudaGetErrorString(status));
        return 1;
    }
    // Device enumeration alone does not create a primary context. CUDA fatbin
    // registration inside the worker DLL must not lazily create one with the
    // Windows loader lock held.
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
    const auto entry = reinterpret_cast<Entry>(GetProcAddress(worker, "vidu_worker_main"));
    if (!entry) {
        std::fprintf(stderr, "Missing vidu_worker_main entry point\n");
        return 1;
    }
    return entry(argc, argv);
}
