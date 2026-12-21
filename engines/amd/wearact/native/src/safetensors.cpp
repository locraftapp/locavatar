#include "safetensors.h"
#include "hip_compat.h"

#ifdef _WIN32
#include <windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cstring>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace wearact {

double query_dxgi_vram_used_gib() {
#ifdef _WIN32
    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 0.0;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> cand;
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
    for (UINT i = 0; factory->EnumAdapters1(i, &cand) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(cand->GetDesc1(&desc)) && desc.VendorId == 0x1002u) {
            cand.As(&adapter);
            break;
        }
        cand.Reset();
    }
    if (!adapter) {
        Microsoft::WRL::ComPtr<IDXGIAdapter1> first;
        if (SUCCEEDED(factory->EnumAdapters1(0, &first))) first.As(&adapter);
    }
    if (!adapter) return 0.0;
    DXGI_QUERY_VIDEO_MEMORY_INFO loc{}, nonloc{};
    size_t used = 0;
    if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &loc)))
        used += static_cast<size_t>(loc.CurrentUsage);
    if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonloc)))
        used += static_cast<size_t>(nonloc.CurrentUsage);
    return static_cast<double>(used) / (1024.0 * 1024.0 * 1024.0);
#else
    return 0.0;
#endif
}

namespace {

DType parse_dtype(const std::string& s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::FP16;
    if (s == "F32") return DType::FP32;
    if (s == "F8_E4M3") return DType::FP8_E4M3;
    if (s == "I64") return DType::I64;
    if (s == "U8") return DType::U8;
    throw std::runtime_error("Unsupported safetensors dtype: " + s);
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    if (len <= 0) return {};
    std::wstring w(static_cast<size_t>(len), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), w.data(), len);
    return w;
}
#endif

}  // namespace

SafetensorsFile::~SafetensorsFile() { close(); }

void SafetensorsFile::close() {
#ifdef _WIN32
    if (mapped_) {
        UnmapViewOfFile(mapped_);
        mapped_ = nullptr;
    }
    if (mapping_handle_) {
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_ && file_handle_ != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (mapped_ && mapped_ != MAP_FAILED) {
        munmap(const_cast<uint8_t*>(mapped_), file_size_);
    }
    mapped_ = nullptr;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    file_size_ = 0;
    tensors_.clear();
    metadata_.clear();
}

bool SafetensorsFile::open(const std::string& path) {
    close();
#ifdef _WIN32
    std::wstring wpath = utf8_to_wide(path);
    HANDLE hFile = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return false;
    file_handle_ = hFile;
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(hFile, &sz) || sz.QuadPart < 8) {
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(sz.QuadPart);
    HANDLE hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        close();
        return false;
    }
    mapping_handle_ = hMap;
    void* ptr = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!ptr) {
        close();
        return false;
    }
    mapped_ = static_cast<const uint8_t*>(ptr);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 8) {
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    void* ptr = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        close();
        return false;
    }
    mapped_ = static_cast<const uint8_t*>(ptr);
#endif

    uint64_t header_len = 0;
    std::memcpy(&header_len, mapped_, sizeof(uint64_t));
    if (8 + header_len > file_size_) {
        close();
        return false;
    }
    const size_t data_base = 8 + static_cast<size_t>(header_len);
    auto j = nlohmann::json::parse(mapped_ + 8, mapped_ + 8 + header_len);

    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__") {
            if (it.value().is_object()) {
                for (auto mit = it.value().begin(); mit != it.value().end(); ++mit) {
                    metadata_[mit.key()] = mit.value().is_string() ? mit.value().get<std::string>() : mit.value().dump();
                }
            }
            continue;
        }
        const auto& entry = it.value();
        TensorMeta tm;
        tm.dtype = parse_dtype(entry.at("dtype").get<std::string>());
        tm.shape = entry.at("shape").get<std::vector<int64_t>>();
        const auto& offs = entry.at("data_offsets");
        const size_t begin = offs.at(0).get<size_t>();
        const size_t end = offs.at(1).get<size_t>();
        tm.data_offset = data_base + begin;
        tm.nbytes = end - begin;
        if (tm.data_offset + tm.nbytes > file_size_) {
            throw std::runtime_error("Safetensors out-of-bounds tensor: " + it.key());
        }
        tensors_.emplace(it.key(), std::move(tm));
    }
    return true;
}

bool SafetensorsFile::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorMeta& SafetensorsFile::meta(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Missing safetensors key: " + name);
    }
    return it->second;
}

const void* SafetensorsFile::data_ptr(const std::string& name) const {
    const auto& m = meta(name);
    return mapped_ + m.data_offset;
}

std::vector<std::string> SafetensorsFile::keys() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& kv : tensors_) out.push_back(kv.first);
    return out;
}

std::string SafetensorsFile::metadata_value(const std::string& key, const std::string& fallback) const {
    auto it = metadata_.find(key);
    return it == metadata_.end() ? fallback : it->second;
}

void* SafetensorsFile::upload_hip_raw(const std::string& name) const {
    const auto& m = meta(name);
    void* dev = nullptr;
    hip_check(hipMalloc(&dev, m.nbytes), "hipMalloc upload_hip_raw");
    hip_check(hipMemcpy(dev, mapped_ + m.data_offset, m.nbytes, hipMemcpyHostToDevice), "hipMemcpy H2D");
    return dev;
}

void* SafetensorsFile::upload_hip(const std::string& name, DType target_dtype) const {
    const auto& m = meta(name);
    if (m.dtype == target_dtype) return upload_hip_raw(name);

    const int64_t n = m.numel();
    const uint8_t* src = mapped_ + m.data_offset;
    if (target_dtype == DType::BF16 && m.dtype == DType::FP32) {
        std::vector<bf16_t> tmp(static_cast<size_t>(n));
        const float* sf = reinterpret_cast<const float*>(src);
        for (int64_t i = 0; i < n; ++i) tmp[i] = f32_to_bf16(sf[i]);
        void* dev = nullptr;
        hip_check(hipMalloc(&dev, tmp.size() * sizeof(bf16_t)), "hipMalloc bf16");
        hip_check(hipMemcpy(dev, tmp.data(), tmp.size() * sizeof(bf16_t), hipMemcpyHostToDevice), "H2D bf16");
        return dev;
    }
    if (target_dtype == DType::FP32 && m.dtype == DType::BF16) {
        std::vector<float> tmp(static_cast<size_t>(n));
        const bf16_t* sb = reinterpret_cast<const bf16_t*>(src);
        for (int64_t i = 0; i < n; ++i) tmp[i] = bf16_to_f32(sb[i]);
        void* dev = nullptr;
        hip_check(hipMalloc(&dev, tmp.size() * sizeof(float)), "hipMalloc fp32");
        hip_check(hipMemcpy(dev, tmp.data(), tmp.size() * sizeof(float), hipMemcpyHostToDevice), "H2D fp32");
        return dev;
    }
    throw std::runtime_error("Unsupported dtype conversion in upload_hip for: " + name);
}

}  // namespace wearact
