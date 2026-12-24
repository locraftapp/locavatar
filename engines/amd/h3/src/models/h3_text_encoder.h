#pragma once
#include "model_loader.h"
#include <functional>
#include <future>

namespace h3 {
class H3TextEncoder {
public:
    explicit H3TextEncoder(const std::string& path);
    void set_weight_loading(const std::string& mode);
    size_t prefault_jobs() const { return prefault_jobs_; }
    size_t prefault_bytes() const { return prefault_bytes_; }
    uint64_t prefault_checksum() const { return prefault_checksum_; }
    struct QwenReadyStats {
        bool enabled = false, pending = false;
        size_t not_ready = 0, retired = 0, forced = 0;
    };
    QwenReadyStats qwen_ready_stats() const { return qwen_ready_stats_; }
    using Progress = std::function<void(int, const Tensor&)>;
    struct VisualInput {int start=0;Tensor embeddings;std::vector<Tensor> deepstack;};
    // H3 consumes unnormalized hidden states after layer 50 (no final RMSNorm).
    Tensor encode(const std::vector<int>& token_ids, const Progress& progress = {},
                  const std::vector<VisualInput>& images={},const Tensor* positions=nullptr);
private:
    SafetensorsLoader weights_;
    bool mmap_weight_loading_ = false;
    size_t prefault_jobs_ = 0, prefault_bytes_ = 0;
    uint64_t prefault_checksum_ = 0;
    QwenReadyStats qwen_ready_stats_;
    void finish_prefault(std::future<uint64_t>& pending, bool ready_only);
    Tensor project(const Tensor& x, const std::string& prefix);
    Tensor norm(const Tensor& x, const std::string& prefix);
};
}
