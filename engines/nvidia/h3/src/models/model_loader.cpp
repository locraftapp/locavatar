#include "model_loader.h"
#include <fstream>
#include <cstring>
#include <stdexcept>
#include <iostream>
#include <vector>
#include <limits>
#include <algorithm>
#include <nlohmann/json.hpp>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <cuda_runtime.h>

namespace h3 {

// Safetensors 文件格式实现
struct SafetensorsLoader::Impl {
    struct TensorInfo {
        std::vector<int64_t> shape;
        DataType dtype;
        uint64_t begin;
        uint64_t end;
    };
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, std::string> metadata;
    std::string file_path;
    size_t total_size = 0;
    uint64_t data_start = 0;
    void* mapping = nullptr;
    size_t mapping_bytes = 0;
    std::shared_ptr<const void> mapping_owner;

    bool load_from_file(const std::string& path, bool validate_payload) {
        mapping_owner.reset();
        mapping = nullptr; mapping_bytes = 0;
        tensors.clear();
        metadata.clear();
        file_path.clear();
        total_size = 0;
        data_start = 0;
        if (std::ifstream(path + ".aria2").good()) {
            std::cerr << "Refusing incomplete aria2 download: " << path << std::endl;
            return false;
        }
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            std::cerr << "Failed to open file: " << path << std::endl;
            return false;
        }

        const auto end_pos = file.tellg();
        if (end_pos < 8) return false;
        total_size = static_cast<size_t>(end_pos);
        file.seekg(0, std::ios::beg);

        // 读取头部长度（8 字节，little-endian）
        uint64_t header_size = 0;
        unsigned char header_bytes[8]{};
        file.read(reinterpret_cast<char*>(header_bytes), 8);
        for (int i = 0; i < 8; ++i) header_size |= uint64_t(header_bytes[i]) << (8 * i);

        if (!file || header_size > 10000000 || header_size > total_size - 8) {
            std::cerr << "Header size too large: " << header_size << std::endl;
            return false;
        }

        // 读取 JSON 头部
        std::vector<char> header_json(header_size + 1);
        file.read(header_json.data(), header_size);
        if (!file) return false;
        header_json[header_size] = '\0';

        try {
            const auto header = nlohmann::json::parse(header_json.data(), header_json.data() + header_size);
            if (!header.is_object()) throw std::runtime_error("Safetensors header must be an object");
            const uint64_t payload_size = total_size - 8 - header_size;
            for (auto it = header.begin(); it != header.end(); ++it) {
                if (it.key() == "__metadata__") {
                    for (auto meta = it.value().begin(); meta != it.value().end(); ++meta) {
                        if (meta.value().is_string()) metadata[meta.key()] = meta.value().get<std::string>();
                    }
                    continue;
                }
                const auto& entry = it.value();
                TensorInfo info;
                const std::string dtype = entry.at("dtype").get<std::string>();
                if (dtype == "F32") info.dtype = DataType::FP32;
                else if (dtype == "F16") info.dtype = DataType::FP16;
                else if (dtype == "BF16") info.dtype = DataType::BF16;
                else if (dtype == "I8") info.dtype = DataType::INT8;
                else if (dtype == "U8") info.dtype = DataType::UINT8;
                else if (dtype == "F8_E4M3") info.dtype = DataType::FP8_E4M3;
                else if (dtype == "F8_E5M2") info.dtype = DataType::FP8_E5M2;
                else throw std::runtime_error("Unsupported safetensors dtype: " + dtype);
                for (const auto& dim : entry.at("shape")) {
                    const int64_t size = dim.get<int64_t>();
                    if (size < 0) throw std::runtime_error("Negative tensor dimension");
                    info.shape.push_back(size);
                }
                const auto offsets = entry.at("data_offsets");
                info.begin = offsets.at(0).get<uint64_t>();
                info.end = offsets.at(1).get<uint64_t>();
                if (info.begin > info.end || info.end > payload_size) throw std::runtime_error("Tensor data offset out of bounds: " + it.key());
                uint64_t count = 1;
                for (int64_t dim : info.shape) {
                    if (dim && count > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(dim)) throw std::runtime_error("Tensor shape overflow");
                    count *= dim;
                }
                size_t element_size = info.dtype == DataType::FP32 ? 4 : info.dtype == DataType::FP16 || info.dtype == DataType::BF16 ? 2 : 1;
                if (count > std::numeric_limits<uint64_t>::max() / element_size || info.end - info.begin != count * element_size) throw std::runtime_error("Tensor byte size mismatch: " + it.key());
                tensors.emplace(it.key(), std::move(info));
            }
            if (validate_payload) {
                std::vector<std::pair<uint64_t, uint64_t>> ranges;
                ranges.reserve(tensors.size());
                for (const auto& [name, info] : tensors) {
                    (void)name;
                    if (info.begin != info.end) ranges.emplace_back(info.begin, info.end);
                }
                std::sort(ranges.begin(), ranges.end());
                uint64_t cursor = 0;
                for (const auto& [begin, end] : ranges) {
                    if (begin != cursor) throw std::runtime_error("Tensor data offsets have a gap or overlap");
                    cursor = end;
                }
                if (cursor != payload_size) throw std::runtime_error("Tensor data offsets do not cover payload");
            }
        } catch (const std::exception& e) {
            std::cerr << "Invalid safetensors header: " << e.what() << std::endl;
            tensors.clear();
            metadata.clear();
            return false;
        }
        data_start = 8 + header_size;
        file_path = path;
        return true;
    }
};

SafetensorsLoader::SafetensorsLoader() : impl_(std::make_unique<Impl>()) {}
SafetensorsLoader::~SafetensorsLoader() = default;

bool SafetensorsLoader::load(const std::string& file_path, bool validate_payload) {
    return impl_->load_from_file(file_path, validate_payload);
}

void SafetensorsLoader::enable_mmap_cuda() {
    if (impl_->mapping != nullptr) return;
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, impl_->file_path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) throw std::runtime_error("Cannot convert safetensors path to UTF-16");
    std::wstring wpath(static_cast<size_t>(wlen - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, impl_->file_path.c_str(), -1, wpath.data(), wlen);
    HANDLE file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open safetensors mapping");
    LARGE_INTEGER fsize{};
    if (!GetFileSizeEx(file, &fsize) || static_cast<uint64_t>(fsize.QuadPart) != impl_->total_size) {
        CloseHandle(file);
        throw std::runtime_error("Safetensors mapping size changed");
    }
    HANDLE hmap = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hmap) {
        CloseHandle(file);
        throw std::runtime_error("Safetensors mapping failed");
    }
    void* mapping = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, impl_->total_size);
    if (!mapping) {
        CloseHandle(hmap);
        CloseHandle(file);
        throw std::runtime_error("Safetensors mapping view failed");
    }
    impl_->mapping_owner = std::shared_ptr<const void>(mapping, [hmap, file](const void* address) {
        UnmapViewOfFile(address);
        CloseHandle(hmap);
        CloseHandle(file);
    });
    impl_->mapping = mapping; impl_->mapping_bytes = impl_->total_size;
#else
    const int fd = open(impl_->file_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("Cannot open safetensors mapping");
    struct stat info{};
    if (fstat(fd, &info) != 0 || uint64_t(info.st_size) != impl_->total_size) {
        close(fd); throw std::runtime_error("Safetensors mapping size changed");
    }
    void* mapping = mmap(nullptr, impl_->total_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED) throw std::runtime_error("Safetensors mapping failed");
    impl_->mapping_owner = std::shared_ptr<const void>(mapping, [bytes = impl_->total_size](const void* address) {
        munmap(const_cast<void*>(address), bytes);
    });
    impl_->mapping = mapping; impl_->mapping_bytes = impl_->total_size;
#endif
}

SafetensorsLoader::MappedPages SafetensorsLoader::mapped_tensor_pages(const std::string& name, size_t budget_bytes) {
    const auto it = impl_->tensors.find(name);
    if (it == impl_->tensors.end()) throw std::runtime_error("Tensor not found: " + name);
    const auto& info = it->second;
    MappedPages view;
    if (!budget_bytes || info.begin == info.end) return view;
#ifdef _WIN32
    SYSTEM_INFO sys_info{};
    GetSystemInfo(&sys_info);
    const size_t page = static_cast<size_t>(sys_info.dwPageSize);
    if (page == 0) return view;
#else
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0) return view;
    const size_t page = static_cast<size_t>(page_size);
#endif
    const size_t start = impl_->data_start + info.begin;
    const size_t end = impl_->data_start + info.end;
    const size_t span = end - (start / page * page);
    if (span > budget_bytes || (span % page && page - span % page > budget_bytes - span)) return view;
    enable_mmap_cuda();
    view.owner_ = impl_->mapping_owner;
    view.data_ = static_cast<const unsigned char*>(impl_->mapping) + start;
    view.bytes_ = end - start;
    view.page_bytes_ = span + (span % page ? page - span % page : 0);
    view.page_size_ = page;
    return view;
}

uint64_t SafetensorsLoader::MappedPages::prefault() const {
    if (!bytes_) return 0;
    const volatile unsigned char* data = data_;
    uint64_t checksum = data[0];
    // The first read covers an unaligned first page. Each subsequent read is
    // on the next page boundary, including the final partial page of a tensor.
    const size_t next = page_size_ - reinterpret_cast<uintptr_t>(data_) % page_size_;
    for (size_t offset = next; offset < bytes_; offset += page_size_)
        checksum = checksum * 131 + data[offset];
    return checksum;
}

Tensor SafetensorsLoader::get_tensor_cuda(const std::string& name) {
    if (impl_->mapping == nullptr) return get_tensor(name).to_cuda();
    const auto it = impl_->tensors.find(name);
    if (it == impl_->tensors.end()) throw std::runtime_error("Tensor not found: " + name);
    const auto& info = it->second;
    Tensor result(info.shape, info.dtype, Backend::CUDA);
    const auto* source = static_cast<const char*>(impl_->mapping) + impl_->data_start + info.begin;
    const auto status = cudaMemcpy(result.data(), source, result.size_bytes(), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return result;
}

Tensor SafetensorsLoader::get_tensor(const std::string& name) {
    auto it = impl_->tensors.find(name);
    if (it != impl_->tensors.end()) {
        const auto& info = it->second;
        Tensor result(info.shape, info.dtype, Backend::CPU);
        std::ifstream file(impl_->file_path, std::ios::binary);
        if (!file) throw std::runtime_error("Failed to reopen safetensors file: " + impl_->file_path);
        file.seekg(static_cast<std::streamoff>(impl_->data_start + info.begin));
        file.read(static_cast<char*>(result.data()), static_cast<std::streamsize>(info.end - info.begin));
        if (!file) throw std::runtime_error("Failed to read safetensors tensor: " + name);
        return result;
    }
    throw std::runtime_error("Tensor not found: " + name);
}

Tensor SafetensorsLoader::get_tensor_as_float(const std::string& name) {
    Tensor source = get_tensor(name);
    if (source.dtype() == DataType::FP32) return source;
    Tensor result(source.shape(), DataType::FP32, Backend::CPU);
    auto* dst = static_cast<float*>(result.data());
    if (source.dtype() == DataType::FP8_E4M3 || source.dtype() == DataType::FP8_E5M2) {
        const auto* src = static_cast<const uint8_t*>(source.data());
        for (int64_t i = 0; i < source.numel(); ++i) dst[i] = source.dtype() == DataType::FP8_E4M3 ? fp8_e4m3_to_float(src[i]) : fp8_e5m2_to_float(src[i]);
    } else if (source.dtype() == DataType::FP16 || source.dtype() == DataType::BF16) {
        const auto* src = static_cast<const uint16_t*>(source.data());
        for (int64_t i = 0; i < source.numel(); ++i) dst[i] = source.dtype() == DataType::FP16 ? fp16_to_float(src[i]) : bf16_to_float(src[i]);
    } else if (source.dtype() == DataType::INT8) {
        const auto* src = static_cast<const int8_t*>(source.data());
        for (int64_t i = 0; i < source.numel(); ++i) dst[i] = static_cast<float>(src[i]);
    } else if (source.dtype() == DataType::UINT8) {
        const auto* src = static_cast<const uint8_t*>(source.data());
        for (int64_t i = 0; i < source.numel(); ++i) dst[i] = static_cast<float>(src[i]);
    } else {
        throw std::runtime_error("Cannot convert tensor to float: " + name);
    }
    return result;
}

Tensor SafetensorsLoader::get_rows(const std::string& name, const std::vector<int>& rows) {
    const auto it = impl_->tensors.find(name);
    if (it == impl_->tensors.end() || it->second.shape.size() != 2 || rows.empty()) throw std::invalid_argument("Embedding tensor must be 2D with nonempty row indices");
    const auto& info = it->second;
    for (int row : rows) if (row < 0 || row >= info.shape[0]) throw std::invalid_argument("Embedding index outside vocabulary");
    Tensor out({static_cast<int64_t>(rows.size()), info.shape[1]}, info.dtype, Backend::CPU);
    const size_t row_bytes = out.size_bytes() / rows.size();
    std::ifstream file(impl_->file_path, std::ios::binary);
    for (size_t i = 0; i < rows.size(); ++i) {
        file.seekg(impl_->data_start + info.begin + size_t(rows[i]) * row_bytes);
        file.read(static_cast<char*>(out.data()) + i * row_bytes, row_bytes);
        if (!file) throw std::runtime_error("Failed to read embedding row");
    }
    return out;
}

std::vector<std::string> SafetensorsLoader::list_tensors() const {
    std::vector<std::string> names;
    for (const auto& pair : impl_->tensors) {
        names.push_back(pair.first);
    }
    return names;
}

size_t SafetensorsLoader::file_size() const { return impl_->total_size; }
size_t SafetensorsLoader::tensor_count() const { return impl_->tensors.size(); }
bool SafetensorsLoader::has_tensor(const std::string& name) const { return impl_->tensors.find(name) != impl_->tensors.end(); }
DataType SafetensorsLoader::tensor_dtype(const std::string& name) const {
    auto it = impl_->tensors.find(name);
    if (it == impl_->tensors.end()) throw std::runtime_error("Tensor not found: " + name);
    return it->second.dtype;
}
std::vector<int64_t> SafetensorsLoader::tensor_shape(const std::string& name) const {
    auto it = impl_->tensors.find(name);
    if (it == impl_->tensors.end()) throw std::runtime_error("Tensor not found: " + name);
    return it->second.shape;
}

std::string SafetensorsLoader::get_metadata(const std::string& key) const {
    auto it = impl_->metadata.find(key);
    if (it != impl_->metadata.end()) {
        return it->second;
    }
    return "";
}

// GGUF 文件格式实现
struct GGUFLoader::Impl {
    std::unordered_map<std::string, Tensor> tensors;
    std::string quantization_type;
    std::string file_path;
    size_t total_size = 0;
    uint32_t version = 0;

    bool load_from_file(const std::string& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            std::cerr << "Failed to open file: " << path << std::endl;
            return false;
        }

        total_size = file.tellg();
        file.seekg(0, std::ios::beg);

        // 读取 GGUF 魔数（4 字节）
        char magic[4];
        file.read(magic, 4);

        if (std::memcmp(magic, "GGUF", 4) != 0) {
            std::cerr << "Invalid GGUF file format" << std::endl;
            return false;
        }

        // 读取版本号（4 字节）
        file.read(reinterpret_cast<char*>(&version), 4);

        std::cout << "Loaded GGUF file: " << path << std::endl;
        std::cout << "Total size: " << total_size << " bytes" << std::endl;
        std::cout << "GGUF version: " << version << std::endl;

        // TODO: 完整解析 GGUF 格式
        // - 读取张量数量
        // - 读取元数据
        // - 解析张量信息

        file_path = path;
        return true;
    }
};

GGUFLoader::GGUFLoader() : impl_(std::make_unique<Impl>()) {}
GGUFLoader::~GGUFLoader() = default;

bool GGUFLoader::load(const std::string& file_path) {
    return impl_->load_from_file(file_path);
}

Tensor GGUFLoader::get_tensor(const std::string& name) {
    auto it = impl_->tensors.find(name);
    if (it != impl_->tensors.end()) {
        return it->second;
    }
    throw std::runtime_error("Tensor not found: " + name);
}

std::vector<std::string> GGUFLoader::list_tensors() const {
    std::vector<std::string> names;
    for (const auto& pair : impl_->tensors) {
        names.push_back(pair.first);
    }
    return names;
}

std::string GGUFLoader::get_quantization_type() const {
    return impl_->quantization_type;
}

// H3 模型加载器实现（ComfyUI 风格 - 独立模型文件）
struct H3ModelLoader::Impl {
    // 独立的模型加载器
    std::unordered_map<std::string, std::unique_ptr<SafetensorsLoader>> safetensors_loaders;
    std::unordered_map<std::string, std::unique_ptr<GGUFLoader>> gguf_loaders;

    // 模型信息
    std::unordered_map<std::string, H3ModelLoader::ModelInfo> model_infos;

    bool load_model(const std::string& model_name, const std::string& file_path) {
        // 判断文件格式
        bool is_safetensors = file_path.find(".safetensors") != std::string::npos;
        bool is_gguf = file_path.find(".gguf") != std::string::npos;

        if (is_safetensors) {
            auto loader = std::make_unique<SafetensorsLoader>();
            if (!loader->load(file_path)) {
                return false;
            }

            // 记录模型信息
            H3ModelLoader::ModelInfo info;
            info.name = model_name;
            info.file_path = file_path;
            info.format = "safetensors";
            info.size_bytes = loader->file_size();
            info.num_tensors = static_cast<int>(loader->tensor_count());

            safetensors_loaders[model_name] = std::move(loader);
            model_infos[model_name] = info;

        } else if (is_gguf) {
            auto loader = std::make_unique<GGUFLoader>();
            if (!loader->load(file_path)) {
                return false;
            }

            // 记录模型信息
            H3ModelLoader::ModelInfo info;
            info.name = model_name;
            info.file_path = file_path;
            info.format = "gguf";
            info.size_bytes = 0;
            info.num_tensors = 0;

            gguf_loaders[model_name] = std::move(loader);
            model_infos[model_name] = info;

        } else {
            std::cerr << "Unsupported model format: " << file_path << std::endl;
            return false;
        }

        std::cout << "✓ Model loaded: " << model_name << " from " << file_path << std::endl;
        return true;
    }
};

H3ModelLoader::H3ModelLoader() : impl_(std::make_unique<Impl>()) {}
H3ModelLoader::~H3ModelLoader() = default;

bool H3ModelLoader::load_dit_model(const std::string& file_path) {
    std::cout << "Loading DiT model..." << std::endl;
    return impl_->load_model("dit", file_path);
}

bool H3ModelLoader::load_vae_model(const std::string& file_path, const std::string& vae_type) {
    std::cout << "Loading VAE model (" << vae_type << ")..." << std::endl;
    std::string model_name = "vae_" + vae_type;
    return impl_->load_model(model_name, file_path);
}

bool H3ModelLoader::load_text_encoder(const std::string& file_path) {
    std::cout << "Loading Text Encoder..." << std::endl;
    return impl_->load_model("text_encoder", file_path);
}

bool H3ModelLoader::load_lora(const std::string& file_path, float strength) {
    std::cout << "Loading LoRA (strength=" << strength << ")..." << std::endl;
    // LoRA 作为独立模型加载
    size_t lora_count = 0;
    for (const auto& pair : impl_->model_infos) {
        if (pair.first.find("lora_") == 0) {
            lora_count++;
        }
    }
    std::string model_name = "lora_" + std::to_string(lora_count);
    return impl_->load_model(model_name, file_path);
}

Tensor H3ModelLoader::get_weight(const std::string& model_name, const std::string& tensor_name) {
    // 尝试从 safetensors 加载器获取
    auto st_it = impl_->safetensors_loaders.find(model_name);
    if (st_it != impl_->safetensors_loaders.end()) {
        return st_it->second->get_tensor(tensor_name);
    }

    // 尝试从 GGUF 加载器获取
    auto gguf_it = impl_->gguf_loaders.find(model_name);
    if (gguf_it != impl_->gguf_loaders.end()) {
        return gguf_it->second->get_tensor(tensor_name);
    }

    throw std::runtime_error("Model not found: " + model_name);
}

bool H3ModelLoader::is_model_loaded(const std::string& model_name) const {
    return impl_->model_infos.find(model_name) != impl_->model_infos.end();
}

std::vector<std::string> H3ModelLoader::list_loaded_models() const {
    std::vector<std::string> models;
    for (const auto& pair : impl_->model_infos) {
        models.push_back(pair.first);
    }
    return models;
}

H3ModelLoader::ModelInfo H3ModelLoader::get_model_info(const std::string& model_name) const {
    auto it = impl_->model_infos.find(model_name);
    if (it != impl_->model_infos.end()) {
        return it->second;
    }
    throw std::runtime_error("Model not found: " + model_name);
}

} // namespace h3
