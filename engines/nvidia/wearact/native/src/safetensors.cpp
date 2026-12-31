#include "safetensors.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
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

namespace {

DType parse_dtype(const std::string& s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::FP16;
    if (s == "F32") return DType::FP32;
    if (s == "F8_E4M3") return DType::FP8_E4M3;
    if (s == "I64") return DType::I64;
    if (s == "U8") return DType::U8;
    if (s == "I8") return DType::I8;
    if (s == "I32") return DType::I32;
    throw std::runtime_error("Unsupported safetensors dtype: " + s);
}

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace

SafetensorsFile::~SafetensorsFile() { close(); }

void SafetensorsFile::close() {
#ifdef _WIN32
    if (mapped_) {
        UnmapViewOfFile(mapped_);
        mapped_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_) {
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
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) return false;
    std::wstring wpath(static_cast<size_t>(wlen - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
    HANDLE hf = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < 8) {
        CloseHandle(hf);
        return false;
    }
    file_size_ = static_cast<size_t>(fsz.QuadPart);
    HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) {
        CloseHandle(hf);
        return false;
    }
    void* ptr = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, file_size_);
    if (!ptr) {
        CloseHandle(hm);
        CloseHandle(hf);
        return false;
    }
    file_handle_ = hf;
    map_handle_ = hm;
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
    madvise(const_cast<uint8_t*>(mapped_), file_size_, MADV_SEQUENTIAL);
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

void* SafetensorsFile::upload_cuda_raw(const std::string& name) const {
    const auto& m = meta(name);
    void* dev = nullptr;
    cuda_check(cudaMalloc(&dev, m.nbytes), "cudaMalloc upload_cuda_raw");
    cuda_check(cudaMemcpy(dev, mapped_ + m.data_offset, m.nbytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return dev;
}

void* SafetensorsFile::upload_cuda(const std::string& name, DType target_dtype) const {
    const auto& m = meta(name);
    if (m.dtype == target_dtype) return upload_cuda_raw(name);

    const int64_t n = m.numel();
    const uint8_t* src = mapped_ + m.data_offset;
    if (target_dtype == DType::BF16 && m.dtype == DType::FP32) {
        std::vector<__nv_bfloat16> tmp(static_cast<size_t>(n));
        const float* sf = reinterpret_cast<const float*>(src);
        for (int64_t i = 0; i < n; ++i) tmp[i] = __float2bfloat16(sf[i]);
        void* dev = nullptr;
        cuda_check(cudaMalloc(&dev, tmp.size() * sizeof(__nv_bfloat16)), "cudaMalloc bf16");
        cuda_check(cudaMemcpy(dev, tmp.data(), tmp.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D bf16");
        return dev;
    }
    if (target_dtype == DType::BF16 && m.dtype == DType::FP16) {
        std::vector<__nv_bfloat16> tmp(static_cast<size_t>(n));
        const __half* sh = reinterpret_cast<const __half*>(src);
        for (int64_t i = 0; i < n; ++i) tmp[i] = __float2bfloat16(__half2float(sh[i]));
        void* dev = nullptr;
        cuda_check(cudaMalloc(&dev, tmp.size() * sizeof(__nv_bfloat16)), "cudaMalloc bf16 from fp16");
        cuda_check(cudaMemcpy(dev, tmp.data(), tmp.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "H2D bf16");
        return dev;
    }
    if (target_dtype == DType::FP32 && m.dtype == DType::BF16) {
        std::vector<float> tmp(static_cast<size_t>(n));
        const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(src);
        for (int64_t i = 0; i < n; ++i) tmp[i] = __bfloat162float(sb[i]);
        void* dev = nullptr;
        cuda_check(cudaMalloc(&dev, tmp.size() * sizeof(float)), "cudaMalloc fp32");
        cuda_check(cudaMemcpy(dev, tmp.data(), tmp.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D fp32");
        return dev;
    }
    throw std::runtime_error("Unsupported dtype conversion in upload_cuda for: " + name);
}

}  // namespace wearact
