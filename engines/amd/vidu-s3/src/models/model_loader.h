#pragma once

#include "core/tensor.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3 {

struct TensorDescriptor {
    DataType dtype = DataType::FP32;
    std::vector<int64_t> shape;
    uint64_t offset = 0; // relative to data_start
    uint64_t length = 0; // byte length
};

// Fast Windows Safetensors loader using direct Win32 ReadFile + pinned host staging
// to avoid MapViewOfFile page-fault throttling on Radeon 8060S Windows.
class SafetensorsLoader {
public:
    SafetensorsLoader();
    ~SafetensorsLoader();
    SafetensorsLoader(const SafetensorsLoader&) = delete;
    SafetensorsLoader& operator=(const SafetensorsLoader&) = delete;

    bool load(const std::filesystem::path& path);
    bool load(const std::string& path) { return load(std::filesystem::path(path)); }
    void enable_mmap_cuda() {} // No-op on Windows AMD (direct ReadFile + pinned staging is faster)

    bool has_tensor(const std::string& name) const;
    DataType tensor_dtype(const std::string& name) const;
    const std::vector<int64_t>& tensor_shape(const std::string& name) const;
    std::vector<std::string> list_tensors() const;

    Tensor get_tensor(const std::string& name) const;
    Tensor get_tensor_hip(const std::string& name, bool transient = false) const;
    Tensor get_tensor_cuda(const std::string& name, bool transient = false) const { return get_tensor_hip(name, transient); }

private:
    struct FileImpl;
    std::unique_ptr<FileImpl> impl_;
    uint64_t data_start_ = 0;
    std::unordered_map<std::string, TensorDescriptor> tensors_;
};

} // namespace h3
