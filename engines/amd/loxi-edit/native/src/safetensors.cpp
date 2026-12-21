#include "safetensors.h"

#include <nlohmann/json.hpp>

#ifdef _WIN32
#include <windows.h>
#include <dxgi1_4.h>
#endif

#include <cstring>
#include <stdexcept>

namespace loxi {

double query_dxgi_vram_used_gib() {
#ifdef _WIN32
    IDXGIFactory4* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || !factory) {
        return 0.0;
    }
    double best_gib = 0.0;
    for (UINT idx = 0; ; ++idx) {
        IDXGIAdapter1* adapter1 = nullptr;
        if (factory->EnumAdapters1(idx, &adapter1) == DXGI_ERROR_NOT_FOUND) break;
        if (!adapter1) continue;
        DXGI_ADAPTER_DESC1 desc{};
        adapter1->GetDesc1(&desc);
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
            IDXGIAdapter3* adapter3 = nullptr;
            if (SUCCEEDED(adapter1->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter3))) && adapter3) {
                DXGI_QUERY_VIDEO_MEMORY_INFO local_info{};
                DXGI_QUERY_VIDEO_MEMORY_INFO non_local_info{};
                adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local_info);
                adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &non_local_info);
                double used = static_cast<double>(local_info.CurrentUsage + non_local_info.CurrentUsage) /
                              (1024.0 * 1024.0 * 1024.0);
                if (used > best_gib) best_gib = used;
                adapter3->Release();
            }
        }
        adapter1->Release();
    }
    factory->Release();
    return best_gib;
#else
    return 0.0;
#endif
}

SafetensorsFile::SafetensorsFile(const std::string& path) {
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);

    HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Cannot open safetensors: " + path);
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(fh, &li) || li.QuadPart < 8) {
        CloseHandle(fh);
        throw std::runtime_error("Invalid safetensors file size: " + path);
    }
    file_size_ = static_cast<size_t>(li.QuadPart);
    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        throw std::runtime_error("CreateFileMappingW failed: " + path);
    }
    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mh);
        CloseHandle(fh);
        throw std::runtime_error("MapViewOfFile failed: " + path);
    }
    file_handle_ = fh;
    map_handle_ = mh;
    mapped_ = static_cast<const uint8_t*>(view);
#else
    throw std::runtime_error("Windows mmap required");
#endif

    uint64_t header_len = 0;
    std::memcpy(&header_len, mapped_, 8);
    if (8 + header_len > file_size_) {
        close();
        throw std::runtime_error("Corrupt safetensors header: " + path);
    }
    data_base_ = static_cast<size_t>(8 + header_len);
    std::string header_str(reinterpret_cast<const char*>(mapped_ + 8), static_cast<size_t>(header_len));
    auto j = nlohmann::json::parse(header_str);
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto& v = it.value();
        TensorMeta m;
        m.dtype = v.at("dtype").get<std::string>();
        m.shape = v.at("shape").get<std::vector<int64_t>>();
        auto offs = v.at("data_offsets").get<std::vector<size_t>>();
        m.data_offset = offs[0];
        m.nbytes = offs[1] - offs[0];
        tensors_.emplace(it.key(), std::move(m));
    }
}

SafetensorsFile::~SafetensorsFile() { close(); }

void SafetensorsFile::close() {
#ifdef _WIN32
    if (mapped_) { UnmapViewOfFile(mapped_); mapped_ = nullptr; }
    if (map_handle_) { CloseHandle(static_cast<HANDLE>(map_handle_)); map_handle_ = nullptr; }
    if (file_handle_) { CloseHandle(static_cast<HANDLE>(file_handle_)); file_handle_ = nullptr; }
#endif
    tensors_.clear();
}

bool SafetensorsFile::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorMeta& SafetensorsFile::meta(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing safetensors key: " + name);
    return it->second;
}

const uint8_t* SafetensorsFile::raw_ptr(const std::string& name) const {
    const auto& m = meta(name);
    return mapped_ + data_base_ + m.data_offset;
}

bf16_t* SafetensorsFile::upload_hip_bf16(const std::string& name) const {
    const auto& m = meta(name);
    const size_t n = static_cast<size_t>(m.numel());
    bf16_t* dev = nullptr;
    hip_check(hipMalloc(&dev, n * sizeof(bf16_t)), "hipMalloc bf16");
    if (m.dtype == "BF16") {
        hip_check(hipMemcpy(dev, raw_ptr(name), m.nbytes, hipMemcpyHostToDevice), "H2D bf16");
    } else if (m.dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(raw_ptr(name));
        std::vector<bf16_t> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = f32_to_bf16(src[i]);
        hip_check(hipMemcpy(dev, tmp.data(), n * sizeof(bf16_t), hipMemcpyHostToDevice), "H2D f32->bf16");
    } else {
        hipFree(dev);
        throw std::runtime_error("Unsupported dtype " + m.dtype + " for bf16 key " + name);
    }
    return dev;
}

fp8_e4m3_t* SafetensorsFile::upload_hip_fp8(const std::string& name) const {
    const auto& m = meta(name);
    fp8_e4m3_t* dev = nullptr;
    hip_check(hipMalloc(&dev, m.nbytes), "hipMalloc fp8");
    hip_check(hipMemcpy(dev, raw_ptr(name), m.nbytes, hipMemcpyHostToDevice), "H2D fp8");
    return dev;
}

float* SafetensorsFile::upload_hip_f32(const std::string& name) const {
    const auto& m = meta(name);
    const size_t n = static_cast<size_t>(m.numel());
    float* dev = nullptr;
    hip_check(hipMalloc(&dev, n * sizeof(float)), "hipMalloc f32");
    if (m.dtype == "F32") {
        hip_check(hipMemcpy(dev, raw_ptr(name), m.nbytes, hipMemcpyHostToDevice), "H2D f32");
    } else if (m.dtype == "BF16") {
        const bf16_t* src = reinterpret_cast<const bf16_t*>(raw_ptr(name));
        std::vector<float> tmp(n);
        for (size_t i = 0; i < n; ++i) tmp[i] = bf16_to_f32(src[i]);
        hip_check(hipMemcpy(dev, tmp.data(), n * sizeof(float), hipMemcpyHostToDevice), "H2D bf16->f32");
    } else {
        hipFree(dev);
        throw std::runtime_error("Unsupported dtype " + m.dtype + " for f32 key " + name);
    }
    return dev;
}

}  // namespace loxi
