#pragma once

#include "hip_compat.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace loxi {

struct TensorMeta {
    std::string dtype;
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
    explicit SafetensorsFile(const std::string& path);
    ~SafetensorsFile();
    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    bool has(const std::string& name) const;
    const TensorMeta& meta(const std::string& name) const;
    const uint8_t* raw_ptr(const std::string& name) const;
    const std::unordered_map<std::string, TensorMeta>& tensors() const { return tensors_; }

    bf16_t* upload_hip_bf16(const std::string& name) const;
    fp8_e4m3_t* upload_hip_fp8(const std::string& name) const;
    float* upload_hip_f32(const std::string& name) const;

private:
    void close();

    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
    const uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    size_t data_base_ = 0;
    std::unordered_map<std::string, TensorMeta> tensors_;
};

}  // namespace loxi
