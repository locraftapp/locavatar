#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace wearact {

enum class DType : uint8_t {
    BF16 = 0,
    FP16 = 1,
    FP32 = 2,
    FP8_E4M3 = 3,
    I64 = 4,
    U8 = 5,
    I8 = 6,
    I32 = 7,
};

inline size_t dtype_bytes(DType dt) {
    switch (dt) {
        case DType::BF16:
        case DType::FP16: return 2;
        case DType::FP32:
        case DType::I32: return 4;
        case DType::FP8_E4M3:
        case DType::U8:
        case DType::I8: return 1;
        case DType::I64: return 8;
    }
    return 0;
}

struct TensorMeta {
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;
    size_t data_offset = 0;  // relative to start of file
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

// Zero-copy POSIX mmap safetensors loader (pure C++, zero PyTorch dependency).
class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile();
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    bool open(const std::string& path);
    void close();

    bool has(const std::string& name) const;
    const TensorMeta& meta(const std::string& name) const;
    const void* data_ptr(const std::string& name) const;
    std::vector<std::string> keys() const;
    std::string metadata_value(const std::string& key, const std::string& fallback = "") const;

    // Upload tensor directly to a newly allocated CUDA buffer (converts FP32/FP16 -> target_dtype if requested).
    void* upload_cuda(const std::string& name, DType target_dtype) const;
    void* upload_cuda_raw(const std::string& name) const;

private:
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    const uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    std::unordered_map<std::string, TensorMeta> tensors_;
    std::unordered_map<std::string, std::string> metadata_;
};

}  // namespace wearact
