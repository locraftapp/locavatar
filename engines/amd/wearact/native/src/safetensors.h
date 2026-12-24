#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace wearact {

enum class DType {
    BF16,
    FP16,
    FP32,
    FP8_E4M3,
    I64,
    U8,
};

struct TensorMeta {
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;
    size_t data_offset = 0;
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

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

    void* upload_hip(const std::string& name, DType target_dtype) const;
    void* upload_hip_raw(const std::string& name) const;

private:
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    const uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    std::unordered_map<std::string, TensorMeta> tensors_;
    std::unordered_map<std::string, std::string> metadata_;
};

}  // namespace wearact
