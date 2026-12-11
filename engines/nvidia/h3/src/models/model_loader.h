#ifndef H3_VIDEO_GEN_MODEL_LOADER_H
#define H3_VIDEO_GEN_MODEL_LOADER_H

#include <string>
#include <memory>
#include <unordered_map>
#include <vector>
#include "core/tensor.h"

namespace h3 {

// Safetensors 格式加载器
class SafetensorsLoader {
public:
    SafetensorsLoader();
    ~SafetensorsLoader();

    // 加载 safetensors 文件
    bool load(const std::string& file_path, bool validate_payload = true);

    // 获取张量
    Tensor get_tensor(const std::string& name);
    // Optional read-only file mapping for direct synchronous H2D transfer.
    // Ordinary CPU tensor reads retain their owning-copy behavior.
    void enable_mmap_cuda();
    Tensor get_tensor_cuda(const std::string& name);
    class MappedPages {
    public:
        size_t page_bytes() const { return page_bytes_; }
        uint64_t prefault() const;
    private:
        friend class SafetensorsLoader;
        std::shared_ptr<const void> owner_;
        const unsigned char* data_ = nullptr;
        size_t bytes_ = 0, page_bytes_ = 0, page_size_ = 0;
    };
    // Immutable view owns its mapping independently of loader reload/destruction.
    // Only the calling thread accesses loader metadata or creates the mapping.
    MappedPages mapped_tensor_pages(const std::string& name, size_t budget_bytes);
    Tensor get_rows(const std::string& name, const std::vector<int>& rows);
    Tensor get_tensor_as_float(const std::string& name);

    // 列出所有张量名称
    std::vector<std::string> list_tensors() const;

    // 获取元数据
    std::string get_metadata(const std::string& key) const;
    size_t file_size() const;
    size_t tensor_count() const;
    bool has_tensor(const std::string& name) const;
    DataType tensor_dtype(const std::string& name) const;
    std::vector<int64_t> tensor_shape(const std::string& name) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// GGUF 格式加载器
class GGUFLoader {
public:
    GGUFLoader();
    ~GGUFLoader();

    // 加载 GGUF 文件
    bool load(const std::string& file_path);

    // 获取张量
    Tensor get_tensor(const std::string& name);

    // 列出所有张量名称
    std::vector<std::string> list_tensors() const;

    // 获取量化类型
    std::string get_quantization_type() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// H3 模型加载器（ComfyUI 模式 - 独立模型文件）
class H3ModelLoader {
public:
    H3ModelLoader();
    ~H3ModelLoader();

    // 加载 DiT 模型（diffusion transformer）
    bool load_dit_model(const std::string& file_path);

    // 加载 VAE 模型
    bool load_vae_model(const std::string& file_path, const std::string& vae_type);

    // 加载 Text Encoder
    bool load_text_encoder(const std::string& file_path);

    // 加载 LoRA 权重
    bool load_lora(const std::string& file_path, float strength = 1.0f);

    // 获取模型张量
    Tensor get_weight(const std::string& model_name, const std::string& tensor_name);

    // 检查模型是否加载
    bool is_model_loaded(const std::string& model_name) const;

    // 列出已加载的模型
    std::vector<std::string> list_loaded_models() const;

    // 获取模型信息
    struct ModelInfo {
        std::string name;
        std::string file_path;
        std::string format; // "safetensors" or "gguf"
        size_t size_bytes;
        int num_tensors;
    };

    ModelInfo get_model_info(const std::string& model_name) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace h3

#endif // H3_VIDEO_GEN_MODEL_LOADER_H
