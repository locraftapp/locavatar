#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace loxi {

struct TensorMeta {
    std::string dtype;  // "BF16", "F32", "F8_E4M3", "U8", "I64"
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
    explicit SafetensorsFile(const std::string& path);
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;
    SafetensorsFile(SafetensorsFile&& other) noexcept;
    SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

    bool has(const std::string& name) const;
    const TensorMeta& meta(const std::string& name) const;
    const std::unordered_map<std::string, TensorMeta>& tensors() const { return metas_; }
    const uint8_t* raw_ptr(const std::string& name) const;

    void* upload_cuda_raw(const std::string& name) const;
    __nv_bfloat16* upload_cuda_bf16(const std::string& name) const;
    __nv_fp8_e4m3* upload_cuda_fp8(const std::string& name) const;
    float* upload_cuda_f32(const std::string& name) const;
    std::vector<float> read_host_f32(const std::string& name) const;

private:
    void close();
    std::string path_;
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    const uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    size_t data_base_ = 0;
    std::unordered_map<std::string, TensorMeta> metas_;
};

}  // namespace loxi
