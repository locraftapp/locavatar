#include "safetensors.h"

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
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace loxi {

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    uint32_t rounding_bias = 0x7fffU + ((u >> 16) & 1U);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

}  // namespace

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) throw std::runtime_error("Cannot convert safetensors path to UTF-16: " + path);
    std::wstring wpath(static_cast<size_t>(wlen - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
    HANDLE hf = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) throw std::runtime_error("Failed to open safetensors file: " + path);
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < 16) {
        CloseHandle(hf);
        throw std::runtime_error("Safetensors file too small or unreadable: " + path);
    }
    file_size_ = static_cast<size_t>(fsz.QuadPart);
    HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) {
        CloseHandle(hf);
        throw std::runtime_error("CreateFileMappingW failed: " + path);
    }
    void* ptr = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, file_size_);
    if (!ptr) {
        CloseHandle(hm);
        CloseHandle(hf);
        throw std::runtime_error("MapViewOfFile failed: " + path);
    }
    file_handle_ = hf;
    map_handle_ = hm;
    mapped_ = static_cast<const uint8_t*>(ptr);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("Failed to open safetensors file: " + path);
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("fstat failed: " + path);
    }
    file_size_ = static_cast<size_t>(st.st_size);
    if (file_size_ < 16) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("Safetensors file too small: " + path);
    }
    void* ptr = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("mmap failed: " + path);
    }
    mapped_ = static_cast<const uint8_t*>(ptr);
#endif

    uint64_t header_len = 0;
    std::memcpy(&header_len, mapped_, sizeof(uint64_t));
    if (8 + header_len > file_size_) {
        close();
        throw std::runtime_error("Corrupt safetensors header length in " + path);
    }
    data_base_ = 8 + static_cast<size_t>(header_len);

    auto j = nlohmann::json::parse(mapped_ + 8, mapped_ + 8 + header_len);
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        TensorMeta m;
        m.dtype = it.value().at("dtype").get<std::string>();
        m.shape = it.value().at("shape").get<std::vector<int64_t>>();
        auto offs = it.value().at("data_offsets").get<std::vector<size_t>>();
        m.data_offset = data_base_ + offs[0];
        m.nbytes = offs[1] - offs[0];
        metas_.emplace(it.key(), std::move(m));
    }
}

SafetensorsFile::~SafetensorsFile() { close(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : path_(std::move(other.path_)),
#ifdef _WIN32
      file_handle_(other.file_handle_),
      map_handle_(other.map_handle_),
#else
      fd_(other.fd_),
#endif
      mapped_(other.mapped_),
      file_size_(other.file_size_),
      data_base_(other.data_base_),
      metas_(std::move(other.metas_)) {
#ifdef _WIN32
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
#else
    other.fd_ = -1;
#endif
    other.mapped_ = nullptr;
    other.file_size_ = 0;
}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
#ifdef _WIN32
        file_handle_ = other.file_handle_;
        map_handle_ = other.map_handle_;
#else
        fd_ = other.fd_;
#endif
        mapped_ = other.mapped_;
        file_size_ = other.file_size_;
        data_base_ = other.data_base_;
        metas_ = std::move(other.metas_);
#ifdef _WIN32
        other.file_handle_ = nullptr;
        other.map_handle_ = nullptr;
#else
        other.fd_ = -1;
#endif
        other.mapped_ = nullptr;
        other.file_size_ = 0;
    }
    return *this;
}

void SafetensorsFile::close() {
#ifdef _WIN32
    if (mapped_ != nullptr) {
        UnmapViewOfFile(mapped_);
        mapped_ = nullptr;
    }
    if (map_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (mapped_ != nullptr) {
        ::munmap(const_cast<uint8_t*>(mapped_), file_size_);
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
}

bool SafetensorsFile::has(const std::string& name) const {
    return metas_.find(name) != metas_.end();
}

const TensorMeta& SafetensorsFile::meta(const std::string& name) const {
    auto it = metas_.find(name);
    if (it == metas_.end()) throw std::runtime_error("Missing tensor '" + name + "' in " + path_);
    return it->second;
}

const uint8_t* SafetensorsFile::raw_ptr(const std::string& name) const {
    return mapped_ + meta(name).data_offset;
}

void* SafetensorsFile::upload_cuda_raw(const std::string& name) const {
    const auto& m = meta(name);
    void* dev = nullptr;
    cuda_check(cudaMalloc(&dev, m.nbytes), "cudaMalloc upload_cuda_raw");
    cuda_check(cudaMemcpy(dev, mapped_ + m.data_offset, m.nbytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return dev;
}

__nv_bfloat16* SafetensorsFile::upload_cuda_bf16(const std::string& name) const {
    const auto& m = meta(name);
    if (m.dtype == "BF16") {
        return static_cast<__nv_bfloat16*>(upload_cuda_raw(name));
    }
    if (m.dtype == "F32") {
        const int64_t n = m.numel();
        std::vector<uint16_t> tmp(static_cast<size_t>(n));
        const float* src = reinterpret_cast<const float*>(mapped_ + m.data_offset);
        for (int64_t i = 0; i < n; ++i) tmp[static_cast<size_t>(i)] = f32_to_bf16_bits(src[i]);
        __nv_bfloat16* dev = nullptr;
        cuda_check(cudaMalloc(&dev, tmp.size() * sizeof(uint16_t)), "cudaMalloc bf16 conv");
        cuda_check(cudaMemcpy(dev, tmp.data(), tmp.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D bf16 conv");
        return dev;
    }
    throw std::runtime_error("Unsupported dtype '" + m.dtype + "' for upload_cuda_bf16 on " + name);
}

__nv_fp8_e4m3* SafetensorsFile::upload_cuda_fp8(const std::string& name) const {
    const auto& m = meta(name);
    if (m.dtype != "F8_E4M3") throw std::runtime_error("Expected F8_E4M3 for " + name + ", got " + m.dtype);
    return static_cast<__nv_fp8_e4m3*>(upload_cuda_raw(name));
}

float* SafetensorsFile::upload_cuda_f32(const std::string& name) const {
    const auto& m = meta(name);
    if (m.dtype == "F32") {
        return static_cast<float*>(upload_cuda_raw(name));
    }
    if (m.dtype == "BF16") {
        auto host = read_host_f32(name);
        float* dev = nullptr;
        cuda_check(cudaMalloc(&dev, host.size() * sizeof(float)), "cudaMalloc f32 conv");
        cuda_check(cudaMemcpy(dev, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D f32 conv");
        return dev;
    }
    throw std::runtime_error("Unsupported dtype '" + m.dtype + "' for upload_cuda_f32 on " + name);
}

std::vector<float> SafetensorsFile::read_host_f32(const std::string& name) const {
    const auto& m = meta(name);
    const int64_t n = m.numel();
    std::vector<float> out(static_cast<size_t>(n));
    if (m.dtype == "F32") {
        std::memcpy(out.data(), mapped_ + m.data_offset, m.nbytes);
        return out;
    }
    if (m.dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(mapped_ + m.data_offset);
        for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = bf16_bits_to_f32(src[i]);
        return out;
    }
    throw std::runtime_error("Unsupported dtype '" + m.dtype + "' for read_host_f32 on " + name);
}

}  // namespace loxi
