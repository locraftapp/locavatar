#include "h3_transformer.h"
#include "core/ops.h"
#include "cuda/h3_kernels.h"
#include "cuda/h3_nvfp4_gemm.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <set>
#include <iostream>
#include <cstdlib>
#include <cuda_runtime.h>
#include <chrono>
#include "cuda/kernels.h"
#include <nlohmann/json.hpp>

namespace h3 {
namespace {
void validate_hidden(const Tensor& hidden) {
    if (hidden.backend() != Backend::CUDA || hidden.dtype() != DataType::FP32 ||
        hidden.ndim() != 2 || hidden.size(0) < 1 || hidden.size(1) != 5376 || !hidden.is_contiguous())
        throw std::invalid_argument("H3 hidden must be contiguous CUDA FP32 [tokens,5376]");
}
void check_copy(void* dst, const void* src, size_t count) {
    const auto status = cudaMemcpy(dst, src, count, cudaMemcpyDeviceToDevice);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
Tensor copy_rows(const Tensor& x, int64_t start, int64_t count) {
    if (x.ndim() != 2 || start < 0 || count <= 0 || start + count > x.size(0)) throw std::invalid_argument("Invalid row slice");
    Tensor out({count, x.size(1)}, x.dtype(), Backend::CUDA);
    check_copy(out.data(), static_cast<const float*>(x.data()) + start * x.size(1), out.size_bytes());
    return out;
}
Tensor index_tensor(const std::vector<int>& values) {
    Tensor out({static_cast<int64_t>(values.size() * sizeof(int))}, DataType::UINT8, Backend::CPU);
    std::memcpy(out.data(), values.data(), out.size_bytes());
    return out.to_cuda();
}

// LoRA down projections are consumed before the next adapter projection is
// issued. Keep a small shape-keyed set of FP32 buffers so repeated denoise
// steps reuse the same allocations without changing the GEMM contract. The
// cap prevents unusual prompt/condition shapes from retaining unbounded
// scratch memory; evicted tensors return through the normal CUDA pool.
struct LoraScratch {
    int64_t rows = 0;
    int64_t rank = 0;
    Tensor value;
};
thread_local std::vector<LoraScratch> lora_scratch;

class ScopedBandWeights {
    using Weights = std::unordered_map<std::string, Tensor>;
    Weights weights_;
    Weights*& active_;
public:
    explicit ScopedBandWeights(Weights*& active, bool enabled = true) : active_(active) {
        if (enabled) active_ = &weights_;
    }
    ~ScopedBandWeights() { active_ = nullptr; }
};

Tensor& lora_workspace(int64_t rows, int64_t rank) {
    for (auto& slot : lora_scratch) {
        if (slot.rows == rows && slot.rank == rank && slot.value.data()) return slot.value;
    }
    if (lora_scratch.size() >= 8) lora_scratch.erase(lora_scratch.begin());
    lora_scratch.push_back({rows, rank, Tensor({rows, rank}, DataType::FP32, Backend::CUDA)});
    return lora_scratch.back().value;
}
}

H3Transformer::H3Transformer(const std::string& path) {
    if (!weights_.load(path) ||
        weights_.tensor_shape("adaln_t_table") != std::vector<int64_t>{1025, 8})
        throw std::runtime_error("Expected Comfy-Org pruned H3 checkpoint with AdaLN curves");
    const auto qkv_shape = weights_.tensor_shape("blocks.0.attn.qkv_proj.weight");
    const auto qkv_dtype = weights_.tensor_dtype("blocks.0.attn.qkv_proj.weight");
    const bool qkv_ok = qkv_shape == std::vector<int64_t>{21504, 5376} ||
        (qkv_dtype == DataType::UINT8 && qkv_shape == std::vector<int64_t>{21504, 2688});
    const auto fc2_shape = weights_.tensor_shape("blocks.49.mlp.fc2.weight");
    const auto fc2_dtype = weights_.tensor_dtype("blocks.49.mlp.fc2.weight");
    const bool fc2_ok = fc2_shape == std::vector<int64_t>{5376, 14336} ||
        (fc2_dtype == DataType::UINT8 && fc2_shape == std::vector<int64_t>{5376, 7168});
    if (!qkv_ok || !fc2_ok)
        throw std::runtime_error("Expected Comfy-Org pruned H3 checkpoint with AdaLN curves");
    if (weights_.has_tensor("dwd_norm_out.linear.weight") &&
        weights_.has_tensor("dwd_pixel_refiner.blocks.7.ff.w2.weight")) {
        dwd_adapter_path_ = path;
        std::cerr << "Detected embedded Pi-H3 DWD pixel head inside DiT checkpoint: " << path << '\n' << std::flush;
    }
    if (weights_.has_tensor("blocks.0.attn.qkv_proj.lora_down") &&
        weights_.has_tensor("blocks.0.attn.qkv_proj.lora_up") &&
        weights_.has_tensor("blocks.0.attn.qkv_proj.smooth_scale")) {
        is_svdquant_nvfp4_ = true;
        if (weights_.has_tensor("blocks.0.attn.qkv_proj.comfy_quant")) {
            auto meta = weights_.get_tensor("blocks.0.attn.qkv_proj.comfy_quant");
            const auto* first = static_cast<const char*>(meta.data());
            const auto policy = nlohmann::json::parse(first, first + meta.numel());
            svdquant_hadamard_ = policy.value("hadamard", 0);
        }
        std::cerr << "Detected SVDQuant-r32 SmoothQuant NVFP4 DiT checkpoint (hadamard="
                  << svdquant_hadamard_ << "): " << path << '\n' << std::flush;
    }
    if (const char* dump = std::getenv("H3_DUMP_ACT_SCALES"); dump && dump[0]) {
        act_dump_path_ = dump;
        std::cerr << "H3 activation scale calibration enabled -> " << act_dump_path_ << '\n' << std::flush;
    }
    if (const char* pin_mib = std::getenv("H3_DIT_PINNED_CACHE_MIB"); pin_mib && pin_mib[0]) {
        try { pinned_host_budget_ = size_t(std::stoull(pin_mib)) << 20; } catch (...) {}
    }
}

std::string H3Transformer::active_nvfp4_backend() const {
    if (is_svdquant_nvfp4_) {
        if (cuda::nvfp4_sm120_hw_supported())
            return (svdquant_hadamard_ == 16) ? "sm120_svdquant_r32_h16_nvfp4" : "sm120_svdquant_r32_nvfp4";
        if (cuda::nvfp4_int8_tc_available())
            return (svdquant_hadamard_ == 16) ? "sm89_svdquant_r32_h16_int8_tc" : "sm89_svdquant_r32_int8_tc";
    }
    return cuda::nvfp4_execution_backend();
}

void H3Transformer::dump_act_stats() const {
    if (act_dump_path_.empty() || act_stats_.empty()) return;
    std::ofstream f(act_dump_path_, std::ios::binary);
    if (!f) return;
    const uint32_t n_entries = static_cast<uint32_t>(act_stats_.size());
    f.write("H3AS0001", 8);
    f.write(reinterpret_cast<const char*>(&n_entries), sizeof(n_entries));
    for (const auto& [name, st] : act_stats_) {
        const uint32_t name_len = static_cast<uint32_t>(name.size());
        const uint32_t k = static_cast<uint32_t>(st.sum_sq.size());
        f.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
        f.write(name.data(), name_len);
        f.write(reinterpret_cast<const char*>(&k), sizeof(k));
        std::vector<float> rms(k);
        const double denom = std::max<double>(1.0, double(st.count));
        for (uint32_t i = 0; i < k; ++i) rms[i] = static_cast<float>(std::sqrt(st.sum_sq[i] / denom));
        f.write(reinterpret_cast<const char*>(rms.data()), size_t(k) * sizeof(float));
        f.write(reinterpret_cast<const char*>(st.amax.data()), size_t(k) * sizeof(float));
    }
    std::cerr << "Wrote H3 activation scales (" << n_entries << " projections) -> " << act_dump_path_ << '\n' << std::flush;
}

const Tensor& H3Transformer::get_inv_smooth_scale(const std::string& prefix) {
    auto it = inv_smooth_scales_.find(prefix);
    if (it != inv_smooth_scales_.end()) return it->second;
    auto sm = device_weight(weights_, prefix + ".smooth_scale", "base:" + prefix + ".smooth_scale", false);
    auto inv = cuda::h3_invert_smooth_scale_bf16(sm);
    return inv_smooth_scales_.emplace(prefix, std::move(inv)).first->second;
}

void H3Transformer::set_weight_cache_budget(size_t bytes) {
    clear_weight_cache();
    clear_adaln_cache();
    cache_budget_ = bytes;
    lora_cache_budget_ = 0;
    cache_hits_ = cache_uploads_ = cache_uploaded_bytes_ = 0;
}

H3Transformer::~H3Transformer() {
    dump_act_stats();
    // A future wait is retirement, not cancellation. Normal consumers/clear
    // collect errors via get(); unwinding must still wait without throwing.
    if (prefault_future_.valid()) prefault_future_.wait();
    clear_linear_slots();
    for (auto& slot : linear_slots_) {
        if (slot.ready_event) {
            cudaEventDestroy(static_cast<cudaEvent_t>(slot.ready_event));
            slot.ready_event = nullptr;
        }
    }
    if (h2d_stream_) {
        cudaStreamSynchronize(static_cast<cudaStream_t>(h2d_stream_));
        cudaStreamDestroy(static_cast<cudaStream_t>(h2d_stream_));
        h2d_stream_ = nullptr;
    }
}

void H3Transformer::ensure_h2d_stream() {
    if (!h2d_stream_) {
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess)
            throw std::runtime_error("Failed to create H3 async H2D weight stream");
        h2d_stream_ = s;
    }
}

void H3Transformer::clear_linear_slots() {
    if (h2d_stream_) cudaStreamSynchronize(static_cast<cudaStream_t>(h2d_stream_));
    for (auto& slot : linear_slots_) {
        slot.valid = false;
        slot.key.clear();
        slot.device = Tensor();
    }
}

void H3Transformer::prefetch_linear_weight(const std::string& key) {
    if (device_weights_.contains(key)) return;
    for (const auto& s : linear_slots_) {
        if (s.valid && s.key == key) return;
    }
    auto pit = pinned_host_weights_.find(key);
    if (pit == pinned_host_weights_.end()) return;
    ensure_h2d_stream();
    auto& slot = linear_slots_[next_linear_slot_];
    next_linear_slot_ ^= 1;
    if (!slot.ready_event) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return;
        slot.ready_event = ev;
    }
    auto stream = static_cast<cudaStream_t>(h2d_stream_);
    slot.device = pit->second.to_cuda_async(stream);
    cudaEventRecord(static_cast<cudaEvent_t>(slot.ready_event), stream);
    slot.key = key;
    slot.valid = true;
}

void H3Transformer::set_weight_cache_reserve(size_t bytes) {
    if (bytes > (size_t(64) << 30)) throw std::invalid_argument("DiT cache reserve is too large");
    cache_reserve_bytes_ = bytes;
}

void H3Transformer::set_host_weight_cache_budget(size_t bytes) {
    clear_weight_cache();
    host_weights_.clear();
    host_cache_budget_ = bytes;
    host_cache_bytes_ = 0;
    host_cache_hits_ = host_cache_reads_ = 0;
}

void H3Transformer::set_lora_weight_cache_budget(size_t bytes) {
    if (bytes > cache_budget_) throw std::invalid_argument("LoRA cache budget exceeds DiT cache budget");
    if (bytes > (size_t(64) << 30)) throw std::invalid_argument("LoRA cache budget is too large");
    if (lora_cache_bytes_ != 0) throw std::invalid_argument("LoRA cache budget must be set before loading weights");
    lora_cache_budget_ = bytes;
}

void H3Transformer::set_async_weight_prefetch(bool enabled) {
    if (enabled && prefault_ready_only_)
        throw std::invalid_argument("Ready-only page prefault does not support async weight prefetch");
    finish_prefetch();
    prefetched_weights_.clear();
    async_weight_prefetch_ = enabled;
}

void H3Transformer::set_async_weight_h2d(bool enabled) {
    if (enabled && prefault_ready_only_)
        throw std::invalid_argument("Ready-only page prefault does not support async weight H2D");
    finish_prefetch();
    prefetched_weights_.clear();
    async_weight_h2d_ = enabled;
    if (enabled) async_weight_prefetch_ = true;
}

void H3Transformer::set_fp8_scope(const std::string& scope) {
    if (scope != "all" && scope != "mlp" && scope != "mlp-fc1" && scope != "attention")
        throw std::invalid_argument("FP8 scope must be all, mlp, mlp-fc1 or attention");
    fp8_scope_ = scope;
}

void H3Transformer::clear_weight_cache() {
    finish_prefetch();
    clear_linear_slots();
    prefetched_weights_.clear();
    device_weights_.clear();
    cache_bytes_ = 0;
    lora_cache_bytes_ = 0;
    host_weights_.clear();
    host_cache_bytes_ = 0;
    pinned_host_weights_.clear();
    pinned_host_bytes_ = 0;
    scalar_metadata_.clear();
    nvfp4_row_scales_.clear();
    nvfp4_swizzled_scales_.clear();
    inv_smooth_scales_.clear();
    int8_weight_cache_.clear();
    merged_qkv_host_.clear();
    merged_qkv_host_bytes_ = 0;
}

bool H3Transformer::cache_device_weight(const std::string& key, const Tensor& device) {
    if (cache_budget_ == 0 || device.backend() != Backend::CUDA) return false;
    const bool is_lora = key.rfind("lora:", 0) == 0;
    const size_t base_bytes = cache_bytes_ >= lora_cache_bytes_ ? cache_bytes_ - lora_cache_bytes_ : 0;
    // Zero reservation preserves the original shared base/LoRA cache. Only
    // an explicit reservation partitions admission into separate budgets.
    const size_t budget = lora_cache_budget_ == 0 ? cache_budget_
                         : is_lora ? lora_cache_budget_
                                   : cache_budget_ - lora_cache_budget_;
    const size_t used = lora_cache_budget_ == 0 ? cache_bytes_
                       : is_lora ? lora_cache_bytes_ : base_bytes;
    if (used > budget || device.size_bytes() > budget - used) return false;
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || free_bytes < cache_reserve_bytes_)
        return false;
    device_weights_.emplace(key, device);
    cache_bytes_ += device.size_bytes();
    if (is_lora) lora_cache_bytes_ += device.size_bytes();
    return true;
}

void H3Transformer::set_prefault_ready_only(bool enabled) {
    if (enabled && (async_weight_prefetch_ || async_weight_h2d_))
        throw std::invalid_argument("Ready-only page prefault requires synchronous demand uploads");
    // Policy changes retire the old task before changing its consumer contract.
    finish_prefetch();
    prefault_ready_only_ = enabled;
}

void H3Transformer::finish_prefetch(bool ready_only) {
    if (prefault_future_.valid()) {
        if (ready_only && prefault_future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            ++prefault_not_ready_;
        } else {
            prefault_checksum_ ^= prefault_future_.get();
            if (prefault_ready_only_) {
                if (ready_only) ++prefault_ready_retired_;
                else ++prefault_forced_retired_;
            }
        }
    }
    if (!prefetch_future_.valid()) return;
    auto loaded = prefetch_future_.get();
    for (auto& [key, tensor] : loaded) prefetched_weights_.emplace(std::move(key), std::move(tensor));
}

void H3Transformer::launch_block_prefetch(int index) {
    const char* prefault = std::getenv("H3_DIT_PREFAULT_MIB");
    if (!async_weight_prefetch_ && index >= 0 && index < 49 && !prefault_future_.valid() &&
        prefault && std::string(prefault) == "512") {
        std::vector<SafetensorsLoader::MappedPages> views;
        size_t remaining = size_t(512) << 20;
        const auto next = "blocks." + std::to_string(index + 1) + ".";
        auto prepare = [&](SafetensorsLoader& source, const std::string& name, const std::string& key) {
            if (!remaining || device_weights_.contains(key) || !source.has_tensor(name)) return;
            auto view = source.mapped_tensor_pages(name, remaining);
            if (!view.page_bytes()) return;
            remaining -= view.page_bytes();
            views.push_back(std::move(view));
        };
        for (const char* projection : {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"}) {
            const auto name = next + projection + ".weight";
            prepare(weights_, name, "base:" + name);
            for (size_t i = 0; i < loras_.size(); ++i) {
                const auto found = loras_[i].projections.find(next + projection);
                if (found == loras_[i].projections.end()) continue;
                for (const auto& part : found->second) {
                    prepare(*loras_[i].weights, part.down, "lora:" + std::to_string(i) + ":" + part.down);
                    prepare(*loras_[i].weights, part.up, "lora:" + std::to_string(i) + ":" + part.up);
                }
            }
        }
        if (!views.empty()) {
            prefault_bytes_ += (size_t(512) << 20) - remaining;
            ++prefault_jobs_;
            prefault_future_ = std::async(std::launch::async, [views = std::move(views)]() {
                uint64_t checksum = 0;
                for (const auto& view : views) checksum ^= view.prefault();
                return checksum;
            });
        }
    }
    if (!async_weight_prefetch_ || index < 0 || index >= 49 || prefetch_future_.valid()) return;
    std::vector<PrefetchSpec> specs;
    std::set<std::string> seen;
    const std::string prefix = "blocks." + std::to_string(index + 1);
    auto add_base = [&](const std::string& name, bool as_float) {
        if (!weights_.has_tensor(name)) return;
        const std::string key = "base:" + name;
        if (device_weights_.contains(key) || host_weights_.contains(key) || prefetched_weights_.contains(key) || !seen.insert(key).second) return;
        specs.push_back(PrefetchSpec{&weights_, name, key, as_float});
    };
    auto add_projection = [&](const std::string& name) {
        add_base(name + ".weight", false);
        add_base(name + ".bias", true);
    };
    add_projection(prefix + ".adaln_proj.linear");
    add_base(prefix + ".norm1.weight", true);
    add_projection(prefix + ".attn.qkv_proj");
    add_base(prefix + ".attn.q_norm.weight", true);
    add_base(prefix + ".attn.k_norm.weight", true);
    add_projection(prefix + ".attn.out_proj");
    add_base(prefix + ".norm2.weight", true);
    add_projection(prefix + ".mlp.fc1");
    add_projection(prefix + ".mlp.fc2");
    for (size_t adapter_index = 0; adapter_index < loras_.size(); ++adapter_index) {
        const auto& adapter = loras_[adapter_index];
        for (const auto& [projection, parts] : adapter.projections) {
            if (projection.rfind(prefix + ".", 0) != 0) continue;
            for (const auto& part : parts) {
                const std::string down_key = "lora:" + std::to_string(adapter_index) + ":" + part.down;
                const std::string up_key = "lora:" + std::to_string(adapter_index) + ":" + part.up;
                if (!device_weights_.contains(down_key) && !host_weights_.contains(down_key) &&
                    !prefetched_weights_.contains(down_key) && seen.insert(down_key).second)
                    specs.push_back(PrefetchSpec{adapter.weights.get(), part.down, down_key, false});
                if (!device_weights_.contains(up_key) && !host_weights_.contains(up_key) &&
                    !prefetched_weights_.contains(up_key) && seen.insert(up_key).second)
                    specs.push_back(PrefetchSpec{adapter.weights.get(), part.up, up_key, false});
            }
        }
    }
    if (specs.empty()) return;
    const bool async_h2d = async_weight_h2d_;
    prefetch_future_ = std::async(std::launch::async, [specs = std::move(specs), async_h2d]() mutable {
        std::unordered_map<std::string, Tensor> loaded;
        std::vector<Tensor> pinned_hosts;
        cudaStream_t stream = nullptr;
        if (async_h2d) {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
                throw std::runtime_error("Unable to create async weight prefetch stream");
        }
        try {
            for (const auto& spec : specs) {
                Tensor host = spec.as_float ? spec.source->get_tensor_as_float(spec.name) : spec.source->get_tensor(spec.name);
                if (async_h2d) {
                    pinned_hosts.push_back(host.pinned_host_copy());
                    loaded.emplace(spec.key, pinned_hosts.back().to_cuda_async(stream));
                } else {
                    loaded.emplace(spec.key, std::move(host));
                }
            }
            if (async_h2d && cudaStreamSynchronize(stream) != cudaSuccess)
                throw std::runtime_error("Async weight prefetch stream synchronization failed");
        } catch (...) {
            if (stream) cudaStreamDestroy(stream);
            throw;
        }
        if (stream) cudaStreamDestroy(stream);
        return loaded;
    });
}

void H3Transformer::clear_adaln_cache() {
    adaln_cache_.clear();
    kv_adaln_cache_.clear();
}

Tensor H3Transformer::device_weight(SafetensorsLoader& source, const std::string& name,
                                     const std::string& key, bool as_float) {
    if (&source == &weights_) {
        for (size_t i = loras_.size(); i-- > 0;) {
            const auto found = loras_[i].replacements.find(name);
            if (found != loras_[i].replacements.end())
                return device_weight(*loras_[i].weights, found->second,
                    "replacement:" + std::to_string(i) + ":" + found->second, as_float);
        }
    }
    const auto found = device_weights_.find(key);
    if (found != device_weights_.end()) { ++cache_hits_; return found->second; }
    // Tier-2 linear_2slot async DMA hit (zero CPU stall: compute stream waits on DMA event)
    for (auto& slot : linear_slots_) {
        if (slot.valid && slot.key == key) {
            cudaStreamWaitEvent(nullptr, static_cast<cudaEvent_t>(slot.ready_event), 0);
            auto device = std::move(slot.device);
            slot.valid = false;
            slot.key.clear();
            ++pinned_host_hits_;
            ++cache_uploads_;
            cache_uploaded_bytes_ += device.size_bytes();
            cache_device_weight(key, device);
            return device;
        }
    }
    if (band_weights_) {
        const auto band = band_weights_->find(key);
        if (band != band_weights_->end()) return band->second;
    }
    // Tier-2 pinned host RAM warm hit (full PCIe DMA bandwidth without pageable bounce)
    if (!as_float) {
        auto pit = pinned_host_weights_.find(key);
        if (pit != pinned_host_weights_.end()) {
            ensure_h2d_stream();
            auto stream = static_cast<cudaStream_t>(h2d_stream_);
            auto device = pit->second.to_cuda_async(stream);
            cudaStreamSynchronize(stream);
            ++pinned_host_hits_;
            ++cache_uploads_;
            cache_uploaded_bytes_ += device.size_bytes();
            if (!cache_device_weight(key, device) && band_weights_)
                band_weights_->emplace(key, device);
            return device;
        }
    }
    auto retain = [&](const Tensor& device) -> bool {
        if (cache_device_weight(key, device)) return true;
        if (band_weights_) band_weights_->emplace(key, device);
        return false;
    };
    auto maybe_promote_pinned = [&](const Tensor& cpu_host) {
        if (as_float || pinned_host_budget_ == 0 || cpu_host.backend() != Backend::CPU) return;
        const size_t nbytes = cpu_host.size_bytes();
        if (nbytes < (size_t(1) << 20)) return; // only promote projection weights (>= 1 MiB)
        if (pinned_host_bytes_ + nbytes > pinned_host_budget_) return;
        if (pinned_host_weights_.contains(key)) return;
        try {
            pinned_host_weights_.emplace(key, cpu_host.pinned_host_copy());
            pinned_host_bytes_ += nbytes;
        } catch (...) {
            // Best-effort pinned promotion; ignore host pin limit errors gracefully.
        }
    };
    // Research-only synchronous raw upload. The loader owns the read-only
    // mapping until destruction/reload; CUDA receives an owning device tensor.
    // Converted FP32 metadata and the async prefetch paths keep their existing
    // owning CPU storage and lifetime contracts. No extra GPU residency.
    const char* mapped_upload = std::getenv("H3_DIT_MMAP_WEIGHTS");
    if (!as_float && !async_weight_prefetch_ && mapped_upload &&
        std::string(mapped_upload) == "1") {
        source.enable_mmap_cuda();
        auto device = source.get_tensor_cuda(name);
        ++host_cache_reads_;
        ++cache_uploads_;
        cache_uploaded_bytes_ += device.size_bytes();
        if (!retain(device) && pinned_host_budget_ > 0) {
            maybe_promote_pinned(source.get_tensor(name));
        }
        return device;
    }
    Tensor host;
    const auto prefetched = prefetched_weights_.find(key);
    if (prefetched != prefetched_weights_.end() && prefetched->second.backend() == Backend::CUDA) {
        auto device = std::move(prefetched->second);
        prefetched_weights_.erase(prefetched);
        ++host_cache_reads_;
        ++cache_uploads_;
        cache_uploaded_bytes_ += device.size_bytes();
        retain(device);
        return device;
    } else if (prefetched != prefetched_weights_.end()) {
        host = std::move(prefetched->second);
        prefetched_weights_.erase(prefetched);
        ++host_cache_reads_;
    } else {
    const auto host_found = host_weights_.find(key);
    if (host_found != host_weights_.end()) {
        host = host_found->second;
        ++host_cache_hits_;
    } else {
        host = as_float ? source.get_tensor_as_float(name) : source.get_tensor(name);
        ++host_cache_reads_;
        if (host_cache_budget_ >= host_cache_bytes_ &&
            host.size_bytes() <= host_cache_budget_ - host_cache_bytes_) {
            host_weights_.emplace(key, host);
            host_cache_bytes_ += host.size_bytes();
        }
    }
    }
    auto device = host.to_cuda();
    ++cache_uploads_; cache_uploaded_bytes_ += device.size_bytes();
    // Admission-only bounded residency: no cyclic LRU thrashing across 50 blocks.
    // Weights that overflow GPU cache promote to Tier-2 Pinned Host RAM for fast async DMA.
    if (!retain(device)) {
        maybe_promote_pinned(host);
    }
    return device;
}

void H3Transformer::prepare_merged_qkv_weights() {
    const char* merge = std::getenv("H3_QKV_MERGED");
    const std::string math = cuda::linear_math_mode();
    if (!merge || std::string(merge) != "1" || (math != "fp8" && math != "fp8-comfy")) return;
    if (fp8_scope_ != "all" && fp8_scope_ != "attention")
        throw std::invalid_argument("Experimental merged QKV requires attention FP8 scope");
    if (async_weight_prefetch_ || async_weight_h2d_)
        throw std::invalid_argument("Experimental merged QKV does not support asynchronous prefetch");
    if (cache_bytes_ != 0)
        throw std::invalid_argument("Prepare merged QKV before device weight residency");
    // FP32 delta and FP16 merge scratch must not overlap a nearly-full DiT.
    // Retain only budgeted host FP8 entries until normal denoise admission.
    for (int layer = 0; layer < 50; ++layer) {
        const std::string prefix = "blocks." + std::to_string(layer) + ".attn.qkv_proj";
        if (!merged_qkv_host_.contains(prefix)) merged_qkv_project(Tensor(), prefix, true);
    }
}

Tensor H3Transformer::merged_qkv_project(const Tensor& input, const std::string& prefix, bool prepare_only) {
    if (loras_.size() != 1) throw std::invalid_argument("Experimental merged QKV requires exactly one adapter");
    const auto& adapter = loras_.front();
    const auto parts = adapter.projections.find(prefix);
    if (parts == adapter.projections.end() || parts->second.size() != 1)
        throw std::invalid_argument("Experimental merged QKV requires one full projection: " + prefix);
    const auto& part = parts->second.front();
    if (part.output_offset || part.swap_swiglu ||
        adapter.weights->tensor_dtype(part.down) != DataType::BF16 ||
        adapter.weights->tensor_dtype(part.up) != DataType::BF16 ||
        weights_.tensor_dtype(prefix + ".weight") != DataType::FP8_E4M3 ||
        weights_.has_tensor(prefix + ".bias"))
        throw std::invalid_argument("Unsupported experimental merged QKV layout: " + prefix);
    if (std::string(cuda::linear_math_mode()) == "fp8-comfy") {
        auto metadata = weights_.get_tensor(prefix + ".comfy_quant");
        if (metadata.dtype() != DataType::UINT8) throw std::invalid_argument("Invalid QKV comfy_quant");
        const auto* first = static_cast<const char*>(metadata.data());
        if (nlohmann::json::parse(first, first + metadata.numel()).value("full_precision_matrix_mult", false))
            throw std::invalid_argument("Experimental merged QKV refuses full-precision metadata: " + prefix);
    }
    const std::string key = "merged-qkv:" + prefix;
    cuda::MergedFp8Weight merged;
    const auto resident = device_weights_.find(key);
    if (resident != device_weights_.end()) {
        merged = {resident->second, device_weights_.at(key + ":scale")};
        ++merged_qkv_hits_;
    } else {
        auto host = merged_qkv_host_.find(prefix);
        if (host == merged_qkv_host_.end() && !prepare_only)
            throw std::runtime_error("Merged QKV missing or invalidated; prepare before denoising");
        if (host == merged_qkv_host_.end()) {
            const auto shape = weights_.tensor_shape(prefix + ".weight");
            const size_t needed = size_t(shape[0]) * size_t(shape[1]) + sizeof(float);
            if (host_cache_bytes_ > host_cache_budget_ || needed > host_cache_budget_ - host_cache_bytes_)
                throw std::runtime_error("Experimental merged QKV host cache budget exhausted");
            weights_.enable_mmap_cuda();
            adapter.weights->enable_mmap_cuda();
            auto base = weights_.get_tensor_cuda(prefix + ".weight");
            auto down = adapter.weights->get_tensor_cuda(part.down);
            auto up = adapter.weights->get_tensor_cuda(part.up);
            auto scale = weights_.get_tensor_as_float(prefix + ".weight_scale");
            float factor = adapter.strength;
            if (!part.alpha.empty()) factor *=
                *static_cast<const float*>(adapter.weights->get_tensor_as_float(part.alpha).data()) / down.size(0);
            merged = cuda::merge_lora_fp8(base, *static_cast<const float*>(scale.data()), down, up,
                                         factor, "diffusion_model." + prefix + ".weight");
            MergedQkvHost entry{merged.weight.to_cpu(), merged.scale.to_cpu()};
            host = merged_qkv_host_.emplace(prefix, std::move(entry)).first;
            host_cache_bytes_ += needed;
            merged_qkv_host_bytes_ += needed;
            ++merged_qkv_builds_;
            cache_uploads_ += 3;
            cache_uploaded_bytes_ += base.size_bytes() + down.size_bytes() + up.size_bytes();
        } else {
            merged = {host->second.weight.to_cuda(), host->second.scale.to_cuda()};
            cache_uploads_ += 2;
            cache_uploaded_bytes_ += merged.weight.size_bytes() + merged.scale.size_bytes();
            ++merged_qkv_hits_;
        }
        if (prepare_only) return Tensor();
        // Merged QKV is intentionally host-resident only. Fifty merged FP8
        // matrices would consume several GiB on top of the existing DiT
        // residency and can trigger an allocation failure late in denoising.
        // The temporary device tensors die with this call; upload cost is
        // measured rather than hidden behind a larger cache budget.
    }
    auto input_scale = weights_.get_tensor_as_float(prefix + ".input_scale");
    return cuda::merged_fp8_linear(input, merged, *static_cast<const float*>(input_scale.data()));
}

Tensor H3Transformer::project(const Tensor& input, const std::string& prefix, float activation_scale) {
    // Quantized full matrices in the DWD adapter replace the base projection.
    for (size_t i = loras_.size(); i-- > 0;) {
        auto& adapter = loras_[i];
        auto replacement = adapter.replacements.find(prefix + ".weight");
        if (replacement == adapter.replacements.end()) continue;
        if (adapter.weights->tensor_dtype(replacement->second) == DataType::INT8) {
            const auto key = "replacement:" + std::to_string(i) + ":";
            Tensor bias;
            if (weights_.has_tensor(prefix + ".bias"))
                bias = device_weight(weights_, prefix + ".bias", "base:" + prefix + ".bias", true);
            return cuda::convrot_linear(input,
                device_weight(*adapter.weights, replacement->second, key + replacement->second),
                device_weight(*adapter.weights, prefix + ".weight_scale", key + prefix + ".weight_scale", true),
                bias);
        }
        break;
    }
    const char* merge = std::getenv("H3_QKV_MERGED");
    const std::string math = cuda::linear_math_mode();
    if (merge && std::string(merge) == "1" && (math == "fp8" || math == "fp8-comfy") &&
        prefix.starts_with("blocks.") && prefix.ends_with(".attn.qkv_proj"))
        return merged_qkv_project(input, prefix);
    auto weight = device_weight(weights_, prefix + ".weight", "base:" + prefix + ".weight");
    if (!act_dump_path_.empty() && prefix.starts_with("blocks.")) {
        Tensor cpu_in = input.to_cpu();
        const int64_t rows = cpu_in.size(0);
        const int64_t cols = cpu_in.size(1);
        auto& st = act_stats_[prefix];
        if (st.sum_sq.empty()) {
            st.sum_sq.assign(cols, 0.0);
            st.amax.assign(cols, 0.0f);
        }
        if (cpu_in.dtype() == DataType::FP32) {
            const float* p = static_cast<const float*>(cpu_in.data());
            for (int64_t r = 0; r < rows; ++r) {
                const float* row = p + r * cols;
                for (int64_t c = 0; c < cols; ++c) {
                    const float v = row[c];
                    const float av = std::fabs(v);
                    st.sum_sq[c] += double(v) * double(v);
                    if (av > st.amax[c]) st.amax[c] = av;
                }
            }
        } else if (cpu_in.dtype() == DataType::BF16) {
            const uint16_t* p = static_cast<const uint16_t*>(cpu_in.data());
            for (int64_t r = 0; r < rows; ++r) {
                const uint16_t* row = p + r * cols;
                for (int64_t c = 0; c < cols; ++c) {
                    const float v = bf16_to_float(row[c]);
                    const float av = std::fabs(v);
                    st.sum_sq[c] += double(v) * double(v);
                    if (av > st.amax[c]) st.amax[c] = av;
                }
            }
        }
        st.count += rows;
    }
    Tensor bias;
    if (weights_.has_tensor(prefix + ".bias")) bias = device_weight(weights_, prefix + ".bias", "base:" + prefix + ".bias", true);
    Tensor output;
    if (weight.dtype() == DataType::UINT8) {
        if (!validated_convrot_.contains(prefix)) {
            if (!weights_.has_tensor(prefix + ".weight_scale") || !weights_.has_tensor(prefix + ".weight_scale_2") ||
                !weights_.has_tensor(prefix + ".comfy_quant") ||
                weights_.tensor_dtype(prefix + ".weight_scale") != DataType::FP8_E4M3 ||
                weights_.tensor_shape(prefix + ".weight_scale") != std::vector<int64_t>{weight.size(0), weight.size(1) / 8})
                throw std::runtime_error("Invalid NVFP4 base checkpoint metadata: " + prefix);
            auto metadata = weights_.get_tensor(prefix + ".comfy_quant");
            if (metadata.dtype() != DataType::UINT8)
                throw std::runtime_error("Expected U8 comfy_quant for NVFP4: " + prefix);
            const auto* first = static_cast<const char*>(metadata.data());
            const auto policy = nlohmann::json::parse(first, first + metadata.numel());
            if (policy.value("format", std::string()) != "nvfp4")
                throw std::runtime_error("Unsupported NVFP4 checkpoint policy: " + prefix);
            if (!is_svdquant_nvfp4_ &&
                (!policy.value("convrot", false) || policy.value("convrot_groupsize", 0) != 256))
                throw std::runtime_error("Unsupported NVFP4 ConvRot checkpoint policy: " + prefix);
            validated_convrot_.insert(prefix);
        }
        const auto s2_key = "base:" + prefix + ".weight_scale_2";
        float scale2 = 1.0f;
        const auto found = scalar_metadata_.find(s2_key);
        if (found != scalar_metadata_.end()) {
            scale2 = found->second;
        } else {
            auto s2 = weights_.get_tensor(prefix + ".weight_scale_2");
            if (s2.dtype() != DataType::FP32 || s2.numel() != 1)
                throw std::runtime_error("Expected scalar FP32 weight_scale_2: " + prefix);
            scale2 = static_cast<const float*>(s2.data())[0];
            scalar_metadata_.emplace(s2_key, scale2);
        }
        if (is_svdquant_nvfp4_) {
            const auto& inv_sm = get_inv_smooth_scale(prefix);
            auto l_down = device_weight(weights_, prefix + ".lora_down", "base:" + prefix + ".lora_down", false);
            auto l_up = device_weight(weights_, prefix + ".lora_up", "base:" + prefix + ".lora_up", false);
            if (cuda::nvfp4_sm120_hw_supported()) {
                auto sw_it = nvfp4_swizzled_scales_.find(prefix);
                const Tensor* sw_ptr = nullptr;
                if (sw_it != nvfp4_swizzled_scales_.end()) {
                    sw_ptr = &sw_it->second;
                } else {
                    auto block_scales = device_weight(weights_, prefix + ".weight_scale", "base:" + prefix + ".weight_scale", false);
                    sw_ptr = &get_nvfp4_swizzled_scales(prefix, block_scales);
                }
                output = cuda::h3_svdquant_linear_nvfp4_sm120_tc(
                    input, inv_sm, l_down, l_up, weight, *sw_ptr, scale2, bias, svdquant_hadamard_ == 16);
            } else if (cuda::nvfp4_int8_tc_available()) {
                auto block_scales = device_weight(weights_, prefix + ".weight_scale", "base:" + prefix + ".weight_scale", false);
                const auto& rs = get_nvfp4_row_scales(prefix, block_scales, scale2);
                output = cuda::h3_svdquant_linear_nvfp4_int8_tc(
                    input, inv_sm, l_down, l_up, weight, block_scales, scale2, bias,
                    svdquant_hadamard_ == 16, &rs.inv_row_max, &rs.w_row_scale);
            } else {
                throw std::runtime_error("SVDQuant NVFP4 checkpoints require SM 8.0+ GPU.");
            }
        } else {
        const std::string backend = cuda::nvfp4_execution_backend();
        if (backend == "sm120_hw_nvfp4_tc" &&
            std::string(cuda::linear_math_mode()) == "nvfp4" &&
            input.size(0) >= 16 && (input.size(1) % 256 == 0) && (weight.size(0) % 16 == 0)) {
            auto sw_it = nvfp4_swizzled_scales_.find(prefix);
            const Tensor* sw_ptr = nullptr;
            if (sw_it != nvfp4_swizzled_scales_.end()) {
                sw_ptr = &sw_it->second;
            } else {
                auto block_scales = device_weight(weights_, prefix + ".weight_scale", "base:" + prefix + ".weight_scale", false);
                sw_ptr = &get_nvfp4_swizzled_scales(prefix, block_scales);
            }
            output = cuda::h3_convrot_linear_nvfp4_sm120_tc(input, weight, *sw_ptr, scale2, bias);
        } else if (backend == "sm89_nvfp4_int8_tc" &&
            std::string(cuda::linear_math_mode()) == "nvfp4" &&
            input.size(0) >= 16 && input.size(1) <= 16384 && (input.size(1) % 256 == 0) && (weight.size(0) % 16 == 0)) {
            auto block_scales = device_weight(weights_, prefix + ".weight_scale", "base:" + prefix + ".weight_scale", false);
            const auto& rs = get_nvfp4_row_scales(prefix, block_scales, scale2);
            output = cuda::h3_convrot_linear_nvfp4_int8_tc(input, weight, block_scales, scale2, bias,
                                                           &rs.inv_row_max, &rs.w_row_scale);
        } else {
            auto block_scales = device_weight(weights_, prefix + ".weight_scale", "base:" + prefix + ".weight_scale", false);
            output = cuda::convrot_linear_nvfp4(input, weight, block_scales, scale2, bias);
        }
        }
    } else if (weight.dtype() == DataType::INT8) {
        if (!validated_convrot_.contains(prefix)) {
            if (!weights_.has_tensor(prefix + ".weight_scale") || !weights_.has_tensor(prefix + ".comfy_quant") ||
                weights_.tensor_shape(prefix + ".weight_scale") != std::vector<int64_t>{weight.size(0), 1})
                throw std::runtime_error("Invalid INT8 ConvRot base checkpoint metadata: " + prefix);
            auto metadata = weights_.get_tensor(prefix + ".comfy_quant");
            if (metadata.dtype() != DataType::UINT8)
                throw std::runtime_error("Expected U8 comfy_quant for INT8 ConvRot: " + prefix);
            const auto* first = static_cast<const char*>(metadata.data());
            const auto policy = nlohmann::json::parse(first, first + metadata.numel());
            if (policy.value("format", std::string()) != "int8_tensorwise" ||
                !policy.value("convrot", false) || policy.value("convrot_groupsize", 0) != 256)
                throw std::runtime_error("Unsupported INT8 ConvRot checkpoint policy: " + prefix);
            validated_convrot_.insert(prefix);
        }
        auto row_scales = device_weight(weights_, prefix + ".weight_scale", "base:" + prefix + ".weight_scale", true);
        output = cuda::convrot_linear(input, weight, row_scales, bias);
    } else {
    float scale = 1;
    if (weights_.has_tensor(prefix + ".weight_scale")) {
        const auto key = "base:" + prefix + ".weight_scale";
        const auto found = scalar_metadata_.find(key);
        if (found != scalar_metadata_.end()) {
            scale = found->second;
        } else {
            auto s = weights_.get_tensor(prefix + ".weight_scale");
            if (s.dtype() != DataType::FP32 || s.numel() != 1) throw std::runtime_error("Expected scalar FP32 weight_scale");
            scale = static_cast<const float*>(s.data())[0];
            scalar_metadata_.emplace(key, scale);
        }
    } else if (weight.dtype() == DataType::FP8_E4M3) {
        throw std::runtime_error("FP8 projection missing weight_scale");
    }
    ops::LinearQuantization quantization;
    quantization.activation_scale = activation_scale;
    if (std::string(cuda::linear_math_mode()) == "fp8-comfy" && weight.dtype() == DataType::FP8_E4M3) {
        if (!weights_.has_tensor(prefix + ".comfy_quant"))
            throw std::runtime_error("FP8 checkpoint policy missing comfy_quant: " + prefix);
        auto metadata = weights_.get_tensor(prefix + ".comfy_quant");
        if (metadata.dtype() != DataType::UINT8) throw std::runtime_error("Expected U8 comfy_quant");
        const auto* first = static_cast<const char*>(metadata.data());
        const auto policy = nlohmann::json::parse(first, first + metadata.numel());
        if (policy.value("format", std::string()) != "float8_e4m3fn")
            throw std::runtime_error("Unsupported checkpoint quantization format: " + prefix);
        quantization.full_precision = policy.value("full_precision_matrix_mult", false);
        // Comfy FP8 defaults to scale=1 when no activation scale is supplied.
        quantization.activation_scale = 1.f;
        if (weights_.has_tensor(prefix + ".input_scale")) {
            auto input_scale = weights_.get_tensor(prefix + ".input_scale");
            if (input_scale.dtype() != DataType::FP32 || input_scale.numel() != 1)
                throw std::runtime_error("Expected scalar FP32 input_scale");
            quantization.activation_scale = static_cast<const float*>(input_scale.data())[0];
            if (!std::isfinite(quantization.activation_scale) || quantization.activation_scale <= 0)
                throw std::runtime_error("Invalid checkpoint input_scale");
        }
        const bool allow_fp8 = fp8_scope_ == "all" ||
            (fp8_scope_ == "mlp" && prefix.find(".mlp.") != std::string::npos) ||
            (fp8_scope_ == "mlp-fc1" && prefix.find(".mlp.fc1.") != std::string::npos) ||
            (fp8_scope_ == "attention" && prefix.find(".attn.") != std::string::npos);
        if (!allow_fp8) quantization.full_precision = true;
    }
    output = ops::scaled_linear(input, weight, scale, bias, quantization);
    }
    weight = Tensor();
    for (size_t adapter_index = 0; adapter_index < loras_.size(); ++adapter_index) {
        const auto& adapter = loras_[adapter_index];
        const auto found=adapter.projections.find(prefix);
        if(found==adapter.projections.end())continue;
        for(const auto& part:found->second){
            auto down=device_weight(*adapter.weights, part.down, "lora:" + std::to_string(adapter_index) + ":" + part.down);
            auto up=device_weight(*adapter.weights, part.up, "lora:" + std::to_string(adapter_index) + ":" + part.up);
            float factor=adapter.strength;
            if(!part.alpha.empty()){
                const auto key = "lora:" + std::to_string(adapter_index) + ":" + part.alpha;
                const auto found = scalar_metadata_.find(key);
                float alpha_value = 0;
                if (found != scalar_metadata_.end()) {
                    alpha_value = found->second;
                } else {
                    auto alpha=adapter.weights->get_tensor_as_float(part.alpha);
                    alpha_value = static_cast<const float*>(alpha.data())[0];
                    scalar_metadata_.emplace(key, alpha_value);
                }
                factor*=alpha_value/down.size(0);
            }
            const int64_t rows = input.numel() / input.size(-1);
            if (!part.swap_swiglu) {
                auto& low = lora_workspace(rows, down.size(0));
                ops::scaled_linear_into(input, down, 1.f, static_cast<float*>(low.data()),
                    low.size(-1), 0, false);
                ops::scaled_linear_into(low, up, factor, static_cast<float*>(output.data()),
                    output.size(-1), part.output_offset);
            } else {
                auto low=ops::scaled_linear(input,down,1.f);
                // Original PEFT SwiGLU has value/gate order. Bound its
                // temporary delta: a 768p source+target can exceed 48k rows,
                // making a second full 28672-column FP32 output >5 GiB.
                // Base projection and its global FP8 scale stay unchanged.
                const int64_t chunk_rows = mlp_chunk_rows_ > 0 ? mlp_chunk_rows_ : rows;
                for (int64_t first = 0; first < rows;) {
                    // Fold a tiny tail into the preceding chunk so m<16
                    // does not select a different GEMM arithmetic policy.
                    const int64_t remaining = rows - first;
                    const int64_t count = remaining < chunk_rows + 16 ? remaining : chunk_rows;
                    auto slice = rows <= chunk_rows ? low : copy_rows(low, first, count);
                    auto value=ops::scaled_linear(slice,up,factor);
                    cuda::add_columns_cuda(static_cast<float*>(output.data()) + first * output.size(-1),
                        static_cast<const float*>(value.data()), count, output.size(-1),
                        part.output_offset, value.size(-1), true);
                    first += count;
                }
            }
        }
    }
    return output;
}

void H3Transformer::load_lora(const std::string& path,float strength) {
    if(!std::isfinite(strength)||strength<=0)throw std::invalid_argument("LoRA strength must be positive");
    for (const auto& adapter : loras_) if (!adapter.replacements.empty())
        throw std::invalid_argument("Full Pi-H3 adapters must be used alone; stacking is not supported");
    auto loader=std::make_unique<SafetensorsLoader>();
    if(!loader->load(path))throw std::runtime_error("LoRA file validation failed");
    Adapter adapter;adapter.strength=strength;
    std::set<std::string> consumed;
    auto replace=[](std::string& s,const std::string& a,const std::string& b){
        auto pos=s.find(a);if(pos!=std::string::npos)s.replace(pos,a.size(),b);
    };
    for(const auto& name:loader->list_tensors()){
        const bool peft=name.ends_with(".lora_A.weight"),tao=name.ends_with(".lora_a");
        if(!peft&&!tao)continue;
        const std::string suffix=peft?".lora_A.weight":".lora_a";
        const auto module=name.substr(0,name.size()-suffix.size());
        std::string base=module;
        if(base.starts_with("diffusion_model."))base.erase(0,16);
        if(base.starts_with("transformer."))base.erase(0,12);
        if (peft && base == "proj_in") base = "video_patch_proj";
        if (peft && base == "proj_out") base = "final_layer.video_out";
        const bool split=base.starts_with("transformer_blocks.")||base.starts_with("token_refiner.refiner_blocks.");
        AdapterPart part;part.down=name;part.up=module+(peft?".lora_B.weight":".lora_b");
        if(split){
            replace(base,"transformer_blocks.","blocks.");
            replace(base,"token_refiner.refiner_blocks.","token_refiner.blocks.");
            if(base.ends_with(".attn.to_q"))replace(base,".attn.to_q",".attn.qkv_proj");
            else if(base.ends_with(".attn.to_k")){replace(base,".attn.to_k",".attn.qkv_proj");part.output_offset=7168;}
            else if(base.ends_with(".attn.to_v")){replace(base,".attn.to_v",".attn.qkv_proj");part.output_offset=14336;}
            else if(base.ends_with(".attn.to_out.0"))replace(base,".attn.to_out.0",".attn.out_proj");
            else if(base.ends_with(".ff.net.0.proj")){replace(base,".ff.net.0.proj",".mlp.fc1");part.swap_swiglu=true;}
            else if(base.ends_with(".ff.net.2"))replace(base,".ff.net.2",".mlp.fc2");
            else throw std::runtime_error("Unsupported Diffusers LoRA module: "+module);
        }
        if(!loader->has_tensor(part.up)||!weights_.has_tensor(base+".weight"))throw std::runtime_error("Unknown/unpaired LoRA module: "+module);
        const auto down=loader->tensor_shape(name),up=loader->tensor_shape(part.up),weight=weights_.tensor_shape(base+".weight");
        const bool qkv_split=split&&base.ends_with(".attn.qkv_proj");
        if(weight.size()!=2||down.size()!=2||up.size()!=2||down[0]<1||down[0]!=up[1]||
            down[1]!=weight[1]||up[0]!=(qkv_split?7168:weight[0]))
            throw std::runtime_error("LoRA shape mismatch: "+module);
        for(const auto& key:{name,part.up}){
            auto dtype=loader->tensor_dtype(key);
            if(dtype!=DataType::FP32&&dtype!=DataType::FP16&&dtype!=DataType::BF16)throw std::runtime_error("Unsupported LoRA dtype");
            consumed.insert(key);
        }
        if(loader->has_tensor(module+".alpha")){
            part.alpha=module+".alpha";auto a=loader->get_tensor_as_float(part.alpha);
            if(a.numel()!=1||!std::isfinite(static_cast<float*>(a.data())[0])||static_cast<float*>(a.data())[0]<=0)
                throw std::runtime_error("Invalid LoRA alpha: "+module);
            consumed.insert(part.alpha);
        }
        // Reject overlapping routes, including mixed fused and split QKV.
        for(const auto& prev:adapter.projections[base]){
            auto prev_up=loader->tensor_shape(prev.up);
            if(part.output_offset<prev.output_offset+prev_up[0]&&prev.output_offset<part.output_offset+up[0])
                throw std::runtime_error("Overlapping LoRA projection: "+base);
        }
        adapter.projections[base].push_back(part);
    }
    // LakonLab adapters contain both low-rank deltas and complete output/AdaLN
    // matrices. Unlike deltas, these matrices replace the base without scaling.
    for (const auto& name : loader->list_tensors()) {
        if (consumed.contains(name)) continue;
        if (name.starts_with("dwd_")) {
            if (!loader->has_tensor("dwd_norm_out.linear.weight") ||
                !loader->has_tensor("dwd_pixel_refiner.blocks.7.ff.w2.weight"))
                throw std::invalid_argument("Incomplete Pi-H3 DWD head");
            consumed.insert(name); continue;
        }
        if (name.ends_with(".weight_scale") || name.ends_with(".comfy_quant")) {
            const auto suffix = name.ends_with(".weight_scale") ? std::string(".weight_scale") : std::string(".comfy_quant");
            const auto root = name.substr(0,name.size()-suffix.size());
            if (!loader->has_tensor(root+".weight") || loader->tensor_dtype(root+".weight") != DataType::INT8)
                throw std::runtime_error("Unpaired quantized adapter metadata: "+name);
            consumed.insert(name); continue;
        }
        std::string base = name;
        replace(base, "transformer_blocks.", "blocks.");
        if (base.starts_with("norm_out.linear.")) replace(base, "norm_out.linear.", "final_layer.adaln_proj.linear.");
        else if (base.starts_with("norm_out.norm.")) replace(base, "norm_out.norm.", "final_layer.norm.");
        else if (base.starts_with("audio_proj_out.")) replace(base, "audio_proj_out.", "final_layer.audio_out.");
        else if (base.starts_with("proj_out.")) replace(base, "proj_out.", "final_layer.video_out.");
        const auto dtype = loader->tensor_dtype(name);
        if (!weights_.has_tensor(base) || loader->tensor_shape(name) != weights_.tensor_shape(base) ||
            (dtype != DataType::FP16 && dtype != DataType::BF16 && dtype != DataType::FP32 && dtype != DataType::INT8))
            throw std::runtime_error("Unsupported adapter replacement (DWD requires its own pixel head): " + name);
        // Only accept known full-matrix routes; do not silently treat unknown LoRA keys as weights.
        if (!(base.starts_with("final_layer.") || (base.starts_with("blocks.") &&
              (base.find(".adaln_proj.linear.") != std::string::npos ||
               (dtype == DataType::INT8 && (base.ends_with(".attn.out_proj.weight") ||
                   base.ends_with(".mlp.fc1.weight") || base.ends_with(".mlp.fc2.weight")))))))
            throw std::runtime_error("Unknown full adapter route: " + name);
        if (dtype == DataType::INT8) {
            const auto root=name.substr(0,name.size()-7);
            if (!loader->has_tensor(root+".weight_scale") || !loader->has_tensor(root+".comfy_quant") ||
                loader->tensor_shape(root+".weight_scale") != std::vector<int64_t>{loader->tensor_shape(name)[0],1})
                throw std::runtime_error("Invalid ConvRot replacement scales: "+name);
            auto m=loader->get_tensor(root+".comfy_quant");
            const auto* p=static_cast<const char*>(m.data());
            auto policy=nlohmann::json::parse(p,p+m.numel());
            if(policy.value("format","")!="int8_tensorwise" || !policy.value("convrot",false) ||
                policy.value("convrot_groupsize",0)!=256) throw std::runtime_error("Unsupported adapter quantization");
        }
        if (!adapter.replacements.emplace(base, name).second)
            throw std::runtime_error("Duplicate adapter replacement: " + base);
        consumed.insert(name);
    }
    if(adapter.projections.empty() && adapter.replacements.empty())throw std::runtime_error("No supported adapter modules found");
    if (!adapter.replacements.empty() && !loras_.empty())
        throw std::invalid_argument("Full Pi-H3 adapters must be used alone");
    for(const auto& [base,parts]:adapter.projections)if(base.ends_with(".attn.qkv_proj")){
        int64_t covered=0;
        for(const auto& part:parts)covered+=loader->tensor_shape(part.up)[0];
        if(covered!=weights_.tensor_shape(base+".weight")[0])
            throw std::runtime_error("Incomplete split QKV LoRA: "+base);
    }
    std::cerr<<"Adapter mapped "<<adapter.projections.size()<<" LoRA projections and "<<adapter.replacements.size()<<" replacements from "<<consumed.size()<<" tensors: "<<path<<'\n'<<std::flush;
    if (loader->has_tensor("dwd_norm_out.linear.weight")) {
        if (!dwd_adapter_path_.empty()) throw std::invalid_argument("Only one DWD head may be installed");
        dwd_adapter_path_=path;
    }
    adapter.weights=std::move(loader);loras_.push_back(std::move(adapter));
    clear_weight_cache();
    clear_adaln_cache();
}

Tensor H3Transformer::normalized(const Tensor& input, const std::string& name) {
    return cuda::h3_rms_norm(input, device_weight(weights_, name + ".weight", "base:" + name + ".weight", true));
}

void H3Transformer::project_bands(const Tensor& input, const std::string& prefix, Tensor& destination,
                                 const Tensor* mods, const Tensor* indices) {
    constexpr int64_t band_rows = 8192;
    const float scale = std::string(cuda::linear_math_mode()) == "fp8"
        ? cuda::linear_fp8_activation_scale(input) : 0.f;
    ScopedBandWeights weights(band_weights_);
    for (int64_t first = 0; first < input.size(0);) {
        const int64_t remaining = input.size(0) - first;
        const int64_t count = remaining < band_rows + 16 ? remaining : band_rows;
        auto value = project(input.slice_first_dim(first, count), prefix, scale);
        auto rows = destination.slice_first_dim(first, count);
        if (mods) {
            auto indices_band = indices->slice_first_dim(first * sizeof(int), count * sizeof(int));
            cuda::h3_gated_residual_inplace(rows, value, *mods, indices_band, 2);
        } else {
            check_copy(rows.data(), value.data(), value.size_bytes());
        }
        first += count;
    }
}

Tensor H3Transformer::grouped_attention(const Tensor& input, const std::string& prefix, const Tensor* positions) {
        ScopedBandWeights weights(band_weights_);
        const int group=attention_group_heads_, dim=group*128;
        auto qn=device_weight(weights_,prefix+".q_norm.weight","base:"+prefix+".q_norm.weight",true);
        auto kn=device_weight(weights_,prefix+".k_norm.weight","base:"+prefix+".k_norm.weight",true);
        auto inv=device_weight(weights_,"rope.inv_freq","base:rope.inv_freq",true);
        Tensor attended({input.size(0),7168},DataType::FP32,Backend::CUDA);
        const float scale=std::string(cuda::linear_math_mode())=="fp8"?cuda::linear_fp8_activation_scale(input):0.f;
        for(int head=0;head<56;head+=group){
            Tensor qkv({input.size(0),dim*3},DataType::FP32,Backend::CUDA);
            for(int part=0;part<3;++part){
                auto slice=project_columns(input,prefix+".qkv_proj",part*7168+head*128,dim,scale);
                auto status=cudaMemcpy2D(static_cast<float*>(qkv.data())+part*dim,dim*3*sizeof(float),
                    slice.data(),dim*sizeof(float),dim*sizeof(float),input.size(0),cudaMemcpyDeviceToDevice);
                if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
            }
            auto out=cuda::transformer_attention(qkv,group,128,qn,kn,inv,positions,false);
            auto status=cudaMemcpy2D(static_cast<float*>(attended.data())+head*128,7168*sizeof(float),
                out.data(),dim*sizeof(float),dim*sizeof(float),input.size(0),cudaMemcpyDeviceToDevice);
            if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
        }
        return attended;
}

Tensor H3Transformer::attention(const Tensor& input, const std::string& prefix, const Tensor* positions) {
    auto qkv = project(input, prefix + ".qkv_proj");
    auto qn = device_weight(weights_, prefix + ".q_norm.weight", "base:" + std::string(prefix + ".q_norm.weight"), true);
    auto kn = device_weight(weights_, prefix + ".k_norm.weight", "base:" + std::string(prefix + ".k_norm.weight"), true);
    auto inv = device_weight(weights_, "rope.inv_freq", "base:" + std::string("rope.inv_freq"), true);
    auto attended = cuda::h3_attention(qkv, qn, kn, inv, positions);
    return project(attended, prefix + ".out_proj");
}

void H3Transformer::set_attention_group_heads(int heads) {
    if(heads<0 || heads>56 || (heads && 56%heads))
        throw std::invalid_argument("Attention head group must be zero or divide 56");
    attention_group_heads_=heads;
}

Tensor H3Transformer::project_columns(const Tensor& input,const std::string& prefix,
                                      int first,int count,float activation_scale) {
    auto weight = device_weight(weights_, prefix + ".weight", "base:" + prefix + ".weight")
        .slice_first_dim(first, count);
    float scale=1.f;
    if(weights_.has_tensor(prefix+".weight_scale")){
        auto s=weights_.get_tensor_as_float(prefix+".weight_scale");scale=static_cast<const float*>(s.data())[0];
    }
    Tensor bias;
    if(weights_.has_tensor(prefix+".bias")){
        bias = device_weight(weights_, prefix + ".bias", "base:" + prefix + ".bias", true)
            .slice_first_dim(first, count);
    }
    ops::LinearQuantization quant;quant.activation_scale=activation_scale;
    if(std::string(cuda::linear_math_mode())=="fp8-comfy")
        throw std::invalid_argument("Grouped attention currently requires fp32/tf32/bf16/fp8 math");
    auto output=ops::scaled_linear(input,weight,scale,bias,quant);
    weight=Tensor();
    for(size_t ai=0;ai<loras_.size();++ai){
        const auto& adapter=loras_[ai];const auto found=adapter.projections.find(prefix);
        if(found==adapter.projections.end())continue;
        for(const auto& part:found->second){
            const int lo=std::max(first,part.output_offset);
            const int hi=std::min(first+count,int(part.output_offset+adapter.weights->tensor_shape(part.up)[0]));
            if(lo>=hi)continue;
            auto up = device_weight(*adapter.weights, part.up, "lora:" + std::to_string(ai) + ":" + part.up)
                .slice_first_dim(lo - part.output_offset, hi - lo);
            auto down=device_weight(*adapter.weights,part.down,"lora:"+std::to_string(ai)+":"+part.down);
            float factor=adapter.strength;
            if(!part.alpha.empty()){
                auto a=adapter.weights->get_tensor_as_float(part.alpha);factor*=static_cast<const float*>(a.data())[0]/down.size(0);
            }
            const auto activation_key = "activation:" + std::to_string(ai) + ":" + part.down;
            Tensor low;
            const auto cached = band_weights_->find(activation_key);
            if (cached != band_weights_->end()) low = cached->second;
            else {
                low = ops::scaled_linear(input,down,1.f);
                band_weights_->emplace(activation_key, low);
            }
            ops::scaled_linear_into(low,up,factor,static_cast<float*>(output.data()),count,lo-first);
        }
    }
    return output;
}

Tensor H3Transformer::mlp(const Tensor& input, const std::string& prefix, Tensor* residual,
                          const Tensor* mods, const Tensor* indices) {
    if (mlp_chunk_rows_ > 0 && input.size(0) > mlp_chunk_rows_) {
        const int64_t rows = input.size(0);
        const auto shape = weights_.tensor_shape(prefix + ".fc1.weight");
        // 2K keeps the full activated tensor on host; each FC2 band still
        // uses the logical full activation maximum, not its local maximum.
        Tensor activated({rows, shape[0] / 2}, DataType::FP32,
                         attention_group_heads_?Backend::CPU:Backend::CUDA);
        float output_scale=0.f;
        // Use the full projection's dynamic scale, not separate chunk maxima.
        const float scale = std::string(cuda::linear_math_mode()) == "fp8"
            ? cuda::linear_fp8_activation_scale(input) : 0.f;
        {
        ScopedBandWeights weights(band_weights_, attention_group_heads_ != 0);
        for (int64_t first = 0; first < rows;) {
            const int64_t remaining = rows - first;
            const int64_t count = remaining < mlp_chunk_rows_ + 16 ? remaining : mlp_chunk_rows_;
            auto part = copy_rows(input, first, count);
            auto projected = project(part, prefix + ".fc1", scale);
            auto value = cuda::h3_swiglu(projected);
            if(attention_group_heads_){
                if(std::string(cuda::linear_math_mode())=="fp8")
                    output_scale=std::max(output_scale,cuda::linear_fp8_activation_scale(value));
                auto cpu=value.to_cpu();
                std::memcpy(static_cast<float*>(activated.data())+first*activated.size(1),cpu.data(),cpu.size_bytes());
            }else check_copy(static_cast<float*>(activated.data()) + first * activated.size(1), value.data(), value.size_bytes());
            first += count;
        }
        }
        if(!attention_group_heads_)return project(activated, prefix + ".fc2");
        Tensor output;
        if (!residual) output = Tensor({rows,input.size(1)},DataType::FP32,Backend::CUDA);
        ScopedBandWeights weights(band_weights_);
        for(int64_t first=0;first<rows;){
            const int64_t remaining=rows-first,count=remaining<mlp_chunk_rows_+16?remaining:mlp_chunk_rows_;
            Tensor part({count,activated.size(1)},DataType::FP32,Backend::CPU);
            std::memcpy(part.data(),static_cast<const float*>(activated.data())+first*activated.size(1),part.size_bytes());
            auto value=project(part.to_cuda(),prefix+".fc2",output_scale);
            if (residual) {
                auto rows = residual->slice_first_dim(first, count);
                auto indices_band = indices->slice_first_dim(first * sizeof(int), count * sizeof(int));
                cuda::h3_gated_residual_inplace(rows, value, *mods, indices_band, 5);
            } else {
                check_copy(static_cast<float*>(output.data())+first*output.size(1),value.data(),value.size_bytes());
            }
            first+=count;
        }
        return output;
    }
    auto projected = project(input, prefix + ".fc1");
    auto activated = cuda::h3_swiglu(projected);
    projected = Tensor();
    return project(activated, prefix + ".fc2");
}

void H3Transformer::set_mlp_chunk_rows(int rows) {
    if (rows < 0 || rows > 65536 || (rows && rows % 16))
        throw std::invalid_argument("MLP chunk rows must be zero or a multiple of 16 up to 65536");
    mlp_chunk_rows_ = rows;
}

Tensor H3Transformer::time_features(const std::vector<float>& timesteps) {
    if (!cached_adaln_table_.data())
        cached_adaln_table_ = weights_.get_tensor_as_float("adaln_t_table");
    const Tensor& table = cached_adaln_table_;
    Tensor features({static_cast<int64_t>(timesteps.size()), 8}, DataType::FP32, Backend::CPU);
    const auto* src = static_cast<const float*>(table.data());
    auto* dst = static_cast<float*>(features.data());
    for (size_t i = 0; i < timesteps.size(); ++i) {
        if (!std::isfinite(timesteps[i])) throw std::invalid_argument("Non-finite timestep");
        const float p = std::clamp(timesteps[i], 0.0f, 1.0f) * 1024;
        const int lo = std::min(static_cast<int>(p), 1023);
        const float fraction = p - lo;
        for (int j = 0; j < 8; ++j) dst[i * 8 + j] = src[lo * 8 + j] + (src[(lo + 1) * 8 + j] - src[lo * 8 + j]) * fraction;
    }
    return features.to_cuda();
}

const H3Transformer::AdalnCacheEntry*
H3Transformer::find_adaln_cache(const std::vector<float>& timesteps,
                                size_t* schedule_index) const {
    for (const auto& entry : adaln_cache_) {
        for (size_t i = 0; i < entry.timestep_rows.size(); ++i) {
            if (entry.timestep_rows[i] == timesteps) {
                if (schedule_index != nullptr) { *schedule_index = i; }
                return &entry;
            }
        }
    }
    return nullptr;
}

void H3Transformer::prepare_adaln_schedule(
    const std::vector<float>& video_timesteps,
    const std::vector<float>& audio_timesteps,
    const std::vector<VisualCondition>& conditions,
    bool has_edit_mask, int video_prefix_frames, int audio_prefix_frames) {
    const char* enable_cache = std::getenv("LOCRAFT_H3_ENABLE_ADALN_CACHE");
    if (enable_cache == nullptr || std::string(enable_cache) == "0" ||
        std::getenv("LOCRAFT_H3_DISABLE_ADALN_CACHE") != nullptr ||
        video_timesteps.empty() || video_timesteps.size() != audio_timesteps.size()) {
        return;
    }
    std::vector<std::vector<float>> rows;
    rows.reserve(video_timesteps.size());
    for (size_t step = 0; step < video_timesteps.size(); ++step) {
        std::vector<float> values{video_timesteps[step], audio_timesteps[step]};
        auto add = [&](float value) {
            if (std::find(values.begin() + 2, values.end(), value) == values.end()) {
                values.push_back(value);
            }
        };
        for (const auto& c : conditions) {
            if (c.audio_latents.data()) add(std::max(audio_timesteps[step], c.audio_timestep));
            if (c.latents.data()) add(std::max(video_timesteps[step], c.timestep));
        }
        if (audio_prefix_frames > 0) add(1.0f);
        if (has_edit_mask) add(std::max(video_timesteps[step], 0.999f));
        if (video_prefix_frames > 0) add(1.0f);
        rows.push_back(std::move(values));
    }
    if (rows.empty() || find_adaln_cache(rows.front()) != nullptr) return;

    // One large GEMM per block is the important part of the bake.  A normal
    // forward has only a few timestep rows, so issuing one projection per
    // denoise step pays the cuBLASLt setup and FP8 activation conversion
    // repeatedly.  Concatenating equal-layout schedules preserves every
    // output bit while giving the Tensor Cores a useful M dimension.
    const size_t nt = rows.front().size();
    for (const auto& r : rows) if (r.size() != nt) return;
    Tensor features({static_cast<int64_t>(rows.size() * nt), 8}, DataType::FP32, Backend::CUDA);
    for (size_t step = 0; step < rows.size(); ++step) {
        auto f = time_features(rows[step]);
        check_copy(static_cast<float*>(features.data()) + step * nt * 8,
                   f.data(), f.size_bytes());
    }
    AdalnCacheEntry entry;
    entry.timestep_rows = rows;
    entry.block_mods.resize(50);
    for (int index = 0; index < 50; ++index) {
        entry.block_mods[index] = project(features,
            "blocks." + std::to_string(index) + ".adaln_proj.linear");
    }
    entry.final_mods = project(features, "final_layer.adaln_proj.linear");
    adaln_cache_.push_back(std::move(entry));
}

Tensor H3Transformer::block(const Tensor& hidden, int index, const std::vector<float>& timesteps,
                             const std::vector<int>& modulation_rows, const Tensor& positions) {
    validate_hidden(hidden);
    if (index < 0 || index >= 50 || timesteps.empty() || modulation_rows.size() != size_t(hidden.size(0)) ||
        positions.backend() != Backend::CUDA || positions.dtype() != DataType::FP32 ||
        positions.shape() != std::vector<int64_t>{hidden.size(0), 3} || !positions.is_contiguous())
        throw std::invalid_argument("Invalid H3 block index, modulation rows or positions");
    for (int i : modulation_rows) if (i < 0 || size_t(i) >= timesteps.size() * 3) throw std::invalid_argument("Invalid modulation row");
    return block_with_features(hidden, index, time_features(timesteps), index_tensor(modulation_rows), positions);
}

Tensor H3Transformer::block_with_features(const Tensor& hidden, int index, const Tensor& features,
                                          const Tensor& indices, const Tensor& positions,
                                          const Tensor* prepared_mods) {
    // A pending task owns read-only mapped views and does not supply tensors.
    // Retaining its future bounds concurrency to one: launch below skips while
    // valid. Original synchronous demand loading can consume the same bytes.
    finish_prefetch(prefault_ready_only_);
    launch_block_prefetch(index);
    const std::string prefix = "blocks." + std::to_string(index);
    auto mods = prepared_mods != nullptr ? *prepared_mods
                                         : project(features, prefix + ".adaln_proj.linear");
    auto norm1_weight = device_weight(weights_, prefix + ".norm1.weight",
                                      "base:" + prefix + ".norm1.weight", true);
    auto mod1 = cuda::h3_rms_modulate(hidden, norm1_weight, mods, indices, 0);
    auto residual = hidden;
    if (attention_group_heads_) {
        auto attended = grouped_attention(mod1, prefix + ".attn", &positions);
        mod1 = Tensor();
        project_bands(attended, prefix + ".attn.out_proj", residual, &mods, &indices);
    } else {
        auto attn = attention(mod1, prefix + ".attn", &positions);
        mod1 = Tensor();
        cuda::h3_gated_residual_inplace(residual, attn, mods, indices, 2);
    }
    auto norm2_weight = device_weight(weights_, prefix + ".norm2.weight",
                                      "base:" + prefix + ".norm2.weight", true);
    auto mod2 = cuda::h3_rms_modulate(residual, norm2_weight, mods, indices, 3);
    if (attention_group_heads_ && mlp_chunk_rows_ > 0 && mod2.size(0) > mlp_chunk_rows_) {
        mlp(mod2, prefix + ".mlp", &residual, &mods, &indices);
    } else {
        auto ff = mlp(mod2, prefix + ".mlp");
        cuda::h3_gated_residual_inplace(residual, ff, mods, indices, 5);
    }
    return residual;
}

Tensor H3Transformer::refiner_block(const Tensor& hidden, int index) {
    validate_hidden(hidden);
    if (index < 0 || index >= 2) throw std::invalid_argument("Invalid token refiner block index");
    const std::string prefix = "token_refiner.blocks." + std::to_string(index);
    auto residual = ops::add(hidden, attention(normalized(hidden, prefix + ".norm1"), prefix + ".attn", nullptr));
    return ops::add(residual, mlp(normalized(residual, prefix + ".norm2"), prefix + ".mlp"));
}

Tensor H3Transformer::refine_text(const Tensor& embeddings) {
    if (embeddings.backend() != Backend::CUDA || embeddings.dtype() != DataType::FP32 ||
        embeddings.ndim() != 2 || embeddings.size(0) <= 0 || embeddings.size(1) != 5120 || !embeddings.is_contiguous())
        throw std::invalid_argument("Text embeddings must be CUDA FP32 [N,5120]");
    auto hidden = project(embeddings, "condition_proj");
    for (int index = 0; index < 2; ++index) hidden = refiner_block(hidden, index);
    return normalized(hidden, "token_refiner.final_norm");
}

H3Transformer::Prediction H3Transformer::forward(const Tensor& video, const Tensor& audio, const Tensor& text,
                                                float video_t, float audio_t, const Progress& progress,
                                                const std::vector<VisualCondition>& conditions,const std::vector<int>& text_tags,
                                                const std::vector<float>& video_edit_mask, int video_prefix_frames, int audio_prefix_frames) {
    auto validate_input = [](const Tensor& x) {
        if (x.backend() != Backend::CUDA || x.dtype() != DataType::FP32 || !x.is_contiguous())
            throw std::invalid_argument("H3 forward inputs must be contiguous CUDA FP32 tensors");
    };
    validate_input(video); validate_input(audio); validate_input(text);
    if (video.ndim() != 4 || video.size(3) != 24 || video.size(0) < 1 || video.size(1) < 2 || video.size(2) < 2 ||
        video.size(1) % 2 || video.size(2) % 2 || audio.ndim() != 3 || audio.size(0) != 2 || audio.size(1) < 1 || audio.size(2) != 32 ||
        text.ndim() != 2 || text.size(0) < 1 || (text.size(1) != 5120 && text.size(1) != 5376) ||
        !std::isfinite(video_t) || !std::isfinite(audio_t) || video_t < 0 || video_t > 1 || audio_t < 0 || audio_t > 1)
        throw std::invalid_argument("Invalid H3 T2VA geometry or timesteps");
    const int frames = video.size(0), height = video.size(1), width = video.size(2);
    const int nt = text.size(0), na = audio.size(1) * 2, nv = frames * (height / 2) * (width / 2);
    if(!video_edit_mask.empty()&&(video_edit_mask.size()!=size_t(nv)||
       std::any_of(video_edit_mask.begin(),video_edit_mask.end(),[](float v){return v!=0.f&&v!=1.f;})))
        throw std::invalid_argument("Edit mask must have one binary value per video token");
    if(video_prefix_frames<0||video_prefix_frames>=frames||audio_prefix_frames<0||audio_prefix_frames>=audio.size(1))
        throw std::invalid_argument("Invalid clean temporal prefix length");
    int nc=0;
    auto video_span=[](int n){double sum=0;for(int i=0;i<n;++i)sum+=(5./3)*(i%5==0?1:4);return sum;};
    auto condition_span=[&](const VisualCondition& c){
        if(c.aligned||c.anchor!=VisualCondition::Anchor::Reference)return 0.;
        if(c.latents.data()&&!c.is_video)return 1.;
        return std::max(c.is_video?video_span(c.latents.size(0)):0.,c.audio_latents.data()?double(c.audio_latents.size(1)):0.);
    };
    double media_origin=nt;
    for(const auto& c:conditions) {
        if(!c.latents.data()&&!c.audio_latents.data())throw std::invalid_argument("Empty reference block");
        if(c.latents.data()){
            validate_input(c.latents);
            if(c.latents.ndim()!=4||c.latents.size(0)<1||c.latents.size(3)!=24||c.latents.size(1)%2||c.latents.size(2)%2)
                throw std::invalid_argument("Visual condition requires [T,even_H,even_W,24]");
            if(!std::isfinite(c.timestep)||c.timestep<0||c.timestep>1)throw std::invalid_argument("Invalid visual condition timestep");
            if(c.anchor==VisualCondition::Anchor::Guide&&(!c.is_video||c.latents.shape()!=video.shape()))
                throw std::invalid_argument("Guide must match the target video latent geometry");
            if(c.anchor!=VisualCondition::Anchor::Reference&&c.anchor!=VisualCondition::Anchor::Guide&&(c.latents.size(0)!=1||c.latents.size(1)!=height||c.latents.size(2)!=width))
                throw std::invalid_argument("First/last condition must be a single target-canvas image");
            if(c.aligned && (c.anchor!=VisualCondition::Anchor::Reference || c.aligned_downscale_factor<1 ||
                c.latents.size(1)*c.aligned_downscale_factor!=height || c.latents.size(2)*c.aligned_downscale_factor!=width ||
                (c.latents.size(0)!=1 && c.latents.size(0)!=frames) || c.audio_latents.data()))
                throw std::invalid_argument("Aligned reference must match the target clock and strided grid");
            const int count=c.latents.size(0)*(c.latents.size(1)/2)*(c.latents.size(2)/2);
            if(!c.token_indices.empty()){
                if(c.anchor!=VisualCondition::Anchor::Guide)throw std::invalid_argument("Sparse tokens require a guide");
                int previous=-1;
                for(int i:c.token_indices){
                    if(i<=previous||i>=count)throw std::invalid_argument("Guide indices must be sorted, unique and in range");
                    previous=i;
                }
            }
            nc+=c.token_indices.empty()?count:int(c.token_indices.size());
        }
        if(c.audio_latents.data()){
            validate_input(c.audio_latents);
            if(c.anchor!=VisualCondition::Anchor::Reference||c.audio_latents.ndim()!=3||c.audio_latents.size(0)!=2||c.audio_latents.size(1)<1||c.audio_latents.size(2)!=32||!std::isfinite(c.audio_timestep)||c.audio_timestep<0||c.audio_timestep>1)
                throw std::invalid_argument("Audio reference requires [2,T,32] and valid timestep");
            nc+=c.audio_latents.size(1)*2;
        }
        media_origin+=condition_span(c);
    }
    if(!text_tags.empty()&&text_tags.size()!=size_t(nt))throw std::invalid_argument("Text tag count mismatch");
    for(int tag:text_tags)if(tag!=0&&tag!=1)throw std::invalid_argument("Text tags must be VIDEO(0) or TEXT(1)");
    const int tokens=nt+nc+na+nv,audio_start=nt+nc,video_start=audio_start+na;
    Tensor video_embeds;
    if (!attention_group_heads_) video_embeds = project(cuda::h3_patchify(video), "video_patch_proj");
    auto audio_embeds = project(audio.reshape({na, 32}), "audio_patch_proj");
    auto text_embeds = text.size(1) == 5120 ? refine_text(text) : text;
    Tensor hidden({tokens, 5376}, DataType::FP32, Backend::CUDA);
    auto* dst = static_cast<float*>(hidden.data());
    check_copy(dst, text_embeds.data(), text_embeds.size_bytes());
    const bool cache_static_conditions = std::getenv("LOCRAFT_H3_DISABLE_CONDITION_CACHE") == nullptr;
    int condition_cursor=nt;
    for(const auto& c:conditions){
        if(c.audio_latents.data()){
            Tensor embeds;
            if(cache_static_conditions&&c.projected_audio.data()) embeds=c.projected_audio;
            else {
                embeds=project(c.audio_latents.reshape({c.audio_latents.size(1)*2,32}),"audio_patch_proj");
                if(cache_static_conditions)c.projected_audio=embeds;
            }
            check_copy(dst+condition_cursor*5376,embeds.data(),embeds.size_bytes());condition_cursor+=embeds.size(0);}
        if(c.latents.data()){
            if (attention_group_heads_ && c.is_video && c.token_indices.empty()) {
                auto patches = cuda::h3_patchify(c.latents);
                auto destination = hidden.slice_first_dim(condition_cursor, patches.size(0));
                project_bands(patches, "video_patch_proj", destination);
                condition_cursor += patches.size(0);
                continue;
            }
            Tensor embeds;
            if(cache_static_conditions&&!c.is_video&&c.projected_video.data()) embeds=c.projected_video;
            else {
                embeds=project(cuda::h3_patchify(c.latents),"video_patch_proj");
                if(cache_static_conditions&&!c.is_video)c.projected_video=embeds;
            }
            if(c.token_indices.empty()){
                check_copy(dst+condition_cursor*5376,embeds.data(),embeds.size_bytes());condition_cursor+=embeds.size(0);
            }else{
                // Copy contiguous retained runs; do not materialize missing
                // patches or replace them with zero-valued guide tokens.
                for(size_t begin=0;begin<c.token_indices.size();){
                    size_t end=begin+1;
                    while(end<c.token_indices.size()&&c.token_indices[end]==c.token_indices[end-1]+1)++end;
                    check_copy(dst+condition_cursor*5376,static_cast<const float*>(embeds.data())+size_t(c.token_indices[begin])*5376,
                               (end-begin)*5376*sizeof(float));
                    condition_cursor+=int(end-begin);begin=end;
                }
            }}
    }
    check_copy(dst + audio_start * 5376, audio_embeds.data(), audio_embeds.size_bytes());
    if (attention_group_heads_) {
        auto destination = hidden.slice_first_dim(video_start, nv);
        project_bands(cuda::h3_patchify(video), "video_patch_proj", destination);
    } else {
        check_copy(dst + video_start * 5376, video_embeds.data(), video_embeds.size_bytes());
    }
    video_embeds = Tensor(); audio_embeds = Tensor(); text_embeds = Tensor();

    Tensor positions({tokens, 3}, DataType::FP32, Backend::CPU);
    auto* pos = static_cast<float*>(positions.data());
    std::fill(pos, pos + positions.numel(), 0.0f);
    const double area = std::sqrt(double(height) * width);
    const auto axis = [area](int dim, int i) { return float(((1 - dim / area) * 0.5 + i * 2 / area) * 32); };
    std::vector<int> mod_rows(tokens, 0);
    for (int i = 0; i < nt; ++i) { pos[i * 3] = i; mod_rows[i] = text_tags.empty()?1:text_tags[i]; }
    const double last_anchor=media_origin+video_span(frames)-5./3;
    condition_cursor=nt;
    double cursor=nt;
    std::vector<float> timesteps={video_t,audio_t};
    auto condition_mod=[&](float t,int tag){
        for(size_t i=2;i<timesteps.size();++i)if(timesteps[i]==t)return int(i)*3+tag;
        int row=int(timesteps.size())*3+tag;timesteps.push_back(t);return row;
    };
    for(const auto& c:conditions){
        const double origin=(c.aligned||c.anchor==VisualCondition::Anchor::First||c.anchor==VisualCondition::Anchor::Guide)?media_origin:c.anchor==VisualCondition::Anchor::Last?last_anchor:cursor;
        if(c.audio_latents.data()){
            const int mod=condition_mod(std::max(audio_t,c.audio_timestep),2);
            double low=axis(width,0),high=axis(width,width/2-1);
            if(c.is_video){const int h=c.latents.size(1),w=c.latents.size(2);double a=std::sqrt(double(h)*w);low=(1-w/a)*.5*32;high=((1-w/a)*.5+(w/2-1)*2/a)*32;}
            for(int channel=0;channel<2;++channel)for(int t=0;t<c.audio_latents.size(1);++t){int row=condition_cursor++;
                pos[row*3]=float(origin+t);pos[row*3+2]=float(channel?high:low);mod_rows[row]=mod;}
        }
        if(c.latents.data()){
            const int mod=condition_mod(std::max(video_t,c.timestep),0);
            const int ch=c.latents.size(1),cw=c.latents.size(2);const double ca=std::sqrt(double(ch)*cw);
            double time=origin;
            size_t retained=0;
            for(int t=0;t<c.latents.size(0);++t){
                for(int y=0;y<ch/2;++y)for(int x=0;x<cw/2;++x){
                    const int original=(t*(ch/2)+y)*(cw/2)+x;
                    if(!c.token_indices.empty()){
                        if(retained>=c.token_indices.size()||c.token_indices[retained]!=original)continue;
                        ++retained;
                    }
                    int row=condition_cursor++;
                    pos[row*3]=float(time);
                    pos[row*3+1]=c.aligned?axis(height,y*c.aligned_downscale_factor):float(((1-ch/ca)*.5+y*2/ca)*32);
                    pos[row*3+2]=c.aligned?axis(width,x*c.aligned_downscale_factor):float(((1-cw/ca)*.5+x*2/ca)*32);mod_rows[row]=mod;}
                time+=(5./3)*(t%5==0?1:4);
            }
        }
        cursor+=condition_span(c);
    }
    const int prefix_audio_mod=audio_prefix_frames?condition_mod(1.f,2):5;
    std::vector<int> audio_final_rows(na,1);
    for (int channel = 0; channel < 2; ++channel) {
        for (int t = 0; t < audio.size(1); ++t) {
            const int row = audio_start + channel * audio.size(1) + t;
            pos[row * 3] = media_origin + t;
            pos[row * 3 + 2] = axis(width, channel == 0 ? 0 : width / 2 - 1);
            mod_rows[row] = t<audio_prefix_frames?prefix_audio_mod:5;
            if(t<audio_prefix_frames)audio_final_rows[channel*audio.size(1)+t]=prefix_audio_mod/3;
        }
    }
    double time = media_origin;
    const int pinned_mod=video_edit_mask.empty()?0:condition_mod(std::max(video_t,0.999f),0);
    const int prefix_video_mod=video_prefix_frames?condition_mod(1.f,0):0;
    std::vector<int> video_final_rows(nv,0);
    for (int t = 0; t < frames; ++t) {
        for (int h = 0; h < height / 2; ++h) {
            for (int w = 0; w < width / 2; ++w) {
                const int row = video_start + (t * (height / 2) + h) * (width / 2) + w;
                pos[row * 3] = float(time);
                pos[row * 3 + 1] = axis(height, h);
                pos[row * 3 + 2] = axis(width, w);
                if(!video_edit_mask.empty()&&video_edit_mask[row-video_start]==0.f){
                    mod_rows[row]=pinned_mod;video_final_rows[row-video_start]=pinned_mod/3;
                }
                if(t<video_prefix_frames){mod_rows[row]=prefix_video_mod;video_final_rows[row-video_start]=prefix_video_mod/3;}
            }
        }
        time += (5.0 / 3.0) * (t % 5 == 0 ? 1 : 4);
    }
    size_t schedule_index = 0;
    const auto* adaln = find_adaln_cache(timesteps, &schedule_index);
    const int adaln_step_offset = adaln ? static_cast<int>(schedule_index * timesteps.size()) : 0;
    std::vector<int> block_rows = mod_rows;
    if (adaln) {
        const int offset = adaln_step_offset * 3;
        for (int& row : block_rows) row += offset;
    }
    positions = positions.to_cuda();
    auto indices = index_tensor(block_rows);
    Tensor features;
    if (!adaln) features = time_features(timesteps);
    for (int index = 0; index < 50; ++index) {
        hidden = block_with_features(hidden, index, features, indices, positions,
                                     adaln ? &adaln->block_mods[index] : nullptr);
        if (progress) progress(index, hidden);
    }
    if (capture_dwd_) {
        if (!has_dwd_head()) throw std::logic_error("DWD capture requires its adapter");
        dwd_hidden_=hidden.slice_first_dim(video_start,nv).to_cpu();
        dwd_time_=time_features({video_t}).to_cpu();
    }
    auto final_mods = adaln ? adaln->final_mods
                            : project(features, "final_layer.adaln_proj.linear");
    if (adaln_step_offset != 0) {
        for (int& row : video_final_rows) row += adaln_step_offset;
        for (int& row : audio_final_rows) row += adaln_step_offset;
    }
    if (attention_group_heads_) {
        Tensor video_features({nv, 5376}, DataType::FP32, Backend::CUDA);
        // Rows are independent through RMSNorm and AdaLN. Release the packed
        // hidden before projecting the result with the full activation scale.
        constexpr int64_t band_rows = 8192;
        auto indices = index_tensor(video_final_rows);
        for (int64_t first = 0; first < nv; first += band_rows) {
            const int64_t count = std::min<int64_t>(band_rows, nv - first);
            auto norm = normalized(hidden.slice_first_dim(video_start + first, count), "final_layer.norm");
            auto index_band = indices.slice_first_dim(first * sizeof(int), count * sizeof(int));
            auto modulated = cuda::h3_modulate(norm, final_mods, index_band, 0, 2);
            check_copy(video_features.slice_first_dim(first, count).data(), modulated.data(), modulated.size_bytes());
        }
        auto audio_hidden = normalized(hidden.slice_first_dim(audio_start, na), "final_layer.norm");
        hidden = Tensor();
        audio_hidden = cuda::h3_modulate(audio_hidden, final_mods, index_tensor(audio_final_rows), 0, 2);
        Tensor patches({nv, 96}, DataType::FP32, Backend::CUDA);
        project_bands(video_features, "final_layer.video_out", patches);
        Prediction out;
        out.video = cuda::h3_unpatchify(patches, frames, height, width);
        out.audio = project(audio_hidden, "final_layer.audio_out").reshape({2, audio.size(1), 32});
        return out;
    }
    auto video_hidden = normalized(copy_rows(hidden, video_start, nv), "final_layer.norm");
    auto audio_hidden = normalized(copy_rows(hidden, audio_start, na), "final_layer.norm");
    hidden = Tensor();
    video_hidden = cuda::h3_modulate(video_hidden, final_mods, index_tensor(video_final_rows), 0, 2);
    audio_hidden = cuda::h3_modulate(audio_hidden, final_mods, index_tensor(audio_final_rows), 0, 2);
    Prediction out;
    out.video = cuda::h3_unpatchify(project(video_hidden, "final_layer.video_out"), frames, height, width);
    out.audio = project(audio_hidden, "final_layer.audio_out").reshape({2, audio.size(1), 32});
    return out;
}

void H3Transformer::KVCache::keep_audio_slice(const std::string& src_key, const std::string& dst_key,
                                              int video_rows, int audio_rows) {
    if (audio_rows <= 0) {
        erase_entry(src_key);
        return;
    }
    for (int b = 0; b < 50; ++b) {
        auto it = blocks[b].find(src_key);
        if (it == blocks[b].end()) continue;
        const auto& src = it->second;
        const int64_t total_len = src.key.size(1);
        if (video_rows < 0 || video_rows + audio_rows > total_len)
            throw std::invalid_argument("Invalid audio slice bounds in KV cache");
        Entry dst;
        dst.roped = src.roped;
        const size_t elem_bytes = (src.key.dtype() == DataType::FP8_E4M3) ? 1 : 2;
        dst.key = Tensor({56, audio_rows, 128}, src.key.dtype(), Backend::CUDA);
        dst.value = Tensor({56, audio_rows, 128}, src.value.dtype(), Backend::CUDA);
        const size_t row_bytes = size_t(audio_rows) * 128 * elem_bytes;
        const size_t src_pitch = size_t(total_len) * 128 * elem_bytes;
        const size_t src_off = size_t(video_rows) * 128 * elem_bytes;
        const auto st1 = cudaMemcpy2DAsync(dst.key.data(), row_bytes,
            static_cast<const uint8_t*>(src.key.data()) + src_off, src_pitch,
            row_bytes, 56, cudaMemcpyDeviceToDevice, nullptr);
        const auto st2 = cudaMemcpy2DAsync(dst.value.data(), row_bytes,
            static_cast<const uint8_t*>(src.value.data()) + src_off, src_pitch,
            row_bytes, 56, cudaMemcpyDeviceToDevice, nullptr);
        if (st1 != cudaSuccess || st2 != cudaSuccess)
            throw std::runtime_error("KV cache audio slice copy failed");
        blocks[b].erase(it);
        blocks[b][dst_key] = std::move(dst);
    }
}

Tensor H3Transformer::embed_video_patches(const Tensor& latents) {
    return project(cuda::h3_patchify(latents), "video_patch_proj");
}

Tensor H3Transformer::embed_audio_patches(const Tensor& latents) {
    if (latents.ndim() != 3 || latents.size(0) != 2 || latents.size(2) != 32)
        throw std::invalid_argument("Audio latents must be [2,T,32]");
    return project(latents.reshape({latents.size(1) * 2, 32}), "audio_patch_proj");
}

const H3Transformer::Nvfp4RowScales& H3Transformer::get_nvfp4_row_scales(
    const std::string& prefix, const Tensor& block_scales, float scale2) {
    auto it = nvfp4_row_scales_.find(prefix);
    if (it != nvfp4_row_scales_.end()) return it->second;
    Nvfp4RowScales rs;
    cuda::h3_nvfp4_prepare_row_scales(block_scales, scale2, rs.inv_row_max, rs.w_row_scale);
    return nvfp4_row_scales_.emplace(prefix, std::move(rs)).first->second;
}

const Tensor& H3Transformer::get_nvfp4_swizzled_scales(
    const std::string& prefix, const Tensor& block_scales) {
    auto it = nvfp4_swizzled_scales_.find(prefix);
    if (it != nvfp4_swizzled_scales_.end()) return it->second;
    Tensor sw = cuda::h3_nvfp4_swizzle_weight_scales(block_scales);
    // Replace linear scale tensor in device_weights_ so net VRAM delta is ~0.
    const std::string s_key = "base:" + prefix + ".weight_scale";
    auto dit = device_weights_.find(s_key);
    if (dit != device_weights_.end()) {
        const size_t sz = dit->second.size_bytes();
        cache_bytes_ = cache_bytes_ >= sz ? cache_bytes_ - sz : 0;
        device_weights_.erase(dit);
    }
    return nvfp4_swizzled_scales_.emplace(prefix, std::move(sw)).first->second;
}

const Tensor* H3Transformer::maybe_get_cached_int8_weight(
    const std::string& prefix, const Tensor& packed_w,
    const Tensor& block_scales, const Tensor& inv_row_max) {
    static const bool disabled = []() {
        const char* e = std::getenv("H3_INT8_WEIGHT_CACHE");
        return e && e[0] == '0';
    }();
    if (disabled) return nullptr;
    auto it = int8_weight_cache_.find(prefix);
    if (it != int8_weight_cache_.end()) return &it->second;
    if (!allow_int8_promotion_) return nullptr;
    // Skip out_proj (38 MB fits in L2 cache and unpacks in 1.1ms total);
    // prioritize large fc1 / qkv_proj / fc2 matrices that spill out of L2.
    const int64_t n = packed_w.size(0);
    const int64_t k = packed_w.size(1) * 2;
    const size_t bytes = size_t(n) * size_t(k);
    if (bytes < (64ULL << 20)) return nullptr;
    // Respect the caller's reserve (at least 2.25 GiB for 8-chunk KV + FAST8 VAE tile=32,
    // or larger e.g. 5.5 GiB in Web Demo so MOSS-TTS ONNXRuntime loads cleanly after idle warmup).
    size_t free_bytes = 0, total_bytes = 0;
    const size_t min_free = std::max(cache_reserve_bytes_, size_t(2304) << 20);
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || free_bytes < bytes + min_free)
        return nullptr;
    Tensor w_i8({n, k}, DataType::INT8, Backend::CUDA);
    cuda::h3_nvfp4_unpack_to_int8(packed_w, block_scales, inv_row_max, w_i8);
    auto& stored = int8_weight_cache_.emplace(prefix, std::move(w_i8)).first->second;
    // In-place replacement: release the superseded NVFP4 weight + scales from device_weights_
    // so net VRAM growth is only ~0.44 B/param instead of 1.0 B/param!
    const std::string w_key = "base:" + prefix + ".weight";
    const std::string s_key = "base:" + prefix + ".weight_scale";
    for (const auto& k_evict : {w_key, s_key}) {
        auto dit = device_weights_.find(k_evict);
        if (dit != device_weights_.end()) {
            const size_t sz = dit->second.size_bytes();
            cache_bytes_ = (cache_bytes_ >= sz) ? (cache_bytes_ - sz) : 0;
            device_weights_.erase(dit);
        }
    }
    return &stored;
}

const H3Transformer::KvAdalnEntry& H3Transformer::get_or_build_kv_adaln(const std::vector<float>& timesteps) {
    for (const auto& entry : kv_adaln_cache_) {
        if (entry.timesteps == timesteps) return entry;
    }
    auto features = time_features(timesteps);
    KvAdalnEntry entry;
    entry.timesteps = timesteps;
    for (int i = 0; i < 50; ++i) {
        entry.block_mods[i] = project(features, "blocks." + std::to_string(i) + ".adaln_proj.linear");
    }
    entry.final_mods = project(features, "final_layer.adaln_proj.linear");
    kv_adaln_cache_.push_back(std::move(entry));
    return kv_adaln_cache_.back();
}

Tensor H3Transformer::block_kv_with_features(const Tensor& hidden, int index, const Tensor& features,
                                             const Tensor& indices, const Tensor& query_positions,
                                             const Tensor& key_positions, KVCache& cache,
                                             const std::string& entry_key,
                                             const std::vector<std::string>& prefix_keys, bool persist,
                                             bool persist_roped, bool skip_post_kv,
                                             const Tensor* prepared_mods,
                                             uint64_t prefix_pos_hash) {
    finish_prefetch(prefault_ready_only_);
    launch_block_prefetch(index);
    const std::string prefix = "blocks." + std::to_string(index);
    auto mods = prepared_mods ? *prepared_mods : project(features, prefix + ".adaln_proj.linear");
    auto norm1_weight = device_weight(weights_, prefix + ".norm1.weight",
                                      "base:" + prefix + ".norm1.weight", true);
    auto qn = device_weight(weights_, prefix + ".attn.q_norm.weight",
                            "base:" + prefix + ".attn.q_norm.weight", true);
    auto kn = device_weight(weights_, prefix + ".attn.k_norm.weight",
                            "base:" + prefix + ".attn.k_norm.weight", true);
    auto inv = device_weight(weights_, "rope.inv_freq", "base:rope.inv_freq", true);

    const int lq = static_cast<int>(hidden.size(0));
    const std::string nvfp4_backend = cuda::nvfp4_execution_backend();
    const bool is_nvfp4_block =
        act_dump_path_.empty() && loras_.empty() && lq >= 16 &&
        std::string(cuda::linear_math_mode()) == "nvfp4" &&
        weights_.tensor_dtype(prefix + ".attn.qkv_proj.weight") == DataType::UINT8;
    const bool use_fused_svdquant_sm120 = is_nvfp4_block && is_svdquant_nvfp4_ && cuda::nvfp4_sm120_hw_supported();
    const bool use_fused_svdquant_i8 = is_nvfp4_block && is_svdquant_nvfp4_ &&
                                       !cuda::nvfp4_sm120_hw_supported() && cuda::nvfp4_int8_tc_available();
    const bool use_fused_nvfp4_sm120 = is_nvfp4_block && !is_svdquant_nvfp4_ && nvfp4_backend == "sm120_hw_nvfp4_tc";
    const bool use_fused_nvfp4_i8 = is_nvfp4_block && !is_svdquant_nvfp4_ && nvfp4_backend == "sm89_nvfp4_int8_tc";

    auto& block_cache = cache.blocks[index];

    if (use_fused_svdquant_sm120) {
        const int m_pad = (lq + 15) & ~15;
        const int m_scale = (m_pad + 127) & ~127;
        const int64_t need_fp4 = int64_t(m_pad) * (14336 / 2);
        const int64_t need_sc = int64_t(m_scale) * (14336 / 16);
        const int64_t need_bf16 = int64_t(lq) * 14336;
        if (kv_x_fp4_bytes_ < need_fp4) {
            kv_x_fp4_buf_ = Tensor({need_fp4}, DataType::UINT8, Backend::CUDA);
            kv_x_fp4_bytes_ = need_fp4;
        }
        if (kv_x_fp4_scales_bytes_ < need_sc) {
            kv_x_fp4_scales_buf_ = Tensor({need_sc}, DataType::FP8_E4M3, Backend::CUDA);
            kv_x_fp4_scales_bytes_ = need_sc;
        }
        if (kv_x_bf16_elems_ < need_bf16) {
            kv_x_bf16_buf_ = Tensor({need_bf16}, DataType::BF16, Backend::CUDA);
            kv_x_bf16_elems_ = need_bf16;
        }
        if (kv_qkv_tokens_ < lq) {
            kv_q_rot_buf_ = Tensor({56, lq, 128}, DataType::BF16, Backend::CUDA);
            kv_k_tmp_buf_ = Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA);
            kv_v_tmp_buf_ = Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA);
            kv_qkv_tokens_ = lq;
        }
        const bool use_h16 = (svdquant_hadamard_ == 16);
        auto get_svdq_proj = [&](const std::string& pfx, Tensor& w_out, const Tensor*& sw_out,
                                 Tensor& bias_out, float& s2_out,
                                 const Tensor*& inv_sm_out, Tensor& ld_out, Tensor& lu_out) {
            if (weights_.has_tensor(pfx + ".bias"))
                bias_out = device_weight(weights_, pfx + ".bias", "base:" + pfx + ".bias", true);
            else
                bias_out = Tensor();
            w_out = device_weight(weights_, pfx + ".weight", "base:" + pfx + ".weight");
            ld_out = device_weight(weights_, pfx + ".lora_down", "base:" + pfx + ".lora_down", false);
            lu_out = device_weight(weights_, pfx + ".lora_up", "base:" + pfx + ".lora_up", false);
            inv_sm_out = &get_inv_smooth_scale(pfx);
            const std::string s2_key = "base:" + pfx + ".weight_scale_2";
            auto sit = scalar_metadata_.find(s2_key);
            if (sit != scalar_metadata_.end()) {
                s2_out = sit->second;
            } else {
                auto t = weights_.get_tensor(pfx + ".weight_scale_2");
                s2_out = static_cast<const float*>(t.data())[0];
                scalar_metadata_.emplace(s2_key, s2_out);
            }
            auto sw_it = nvfp4_swizzled_scales_.find(pfx);
            if (sw_it != nvfp4_swizzled_scales_.end()) {
                sw_out = &sw_it->second;
            } else {
                auto bs = device_weight(weights_, pfx + ".weight_scale", "base:" + pfx + ".weight_scale", false);
                sw_out = &get_nvfp4_swizzled_scales(pfx, bs);
            }
        };

        constexpr float kActScaleNorm = 1.0f / 16.0f;
        constexpr float kActScaleSwiGLU = 1.0f / 4.0f;

        Tensor x_fp4_5376 = kv_x_fp4_buf_.slice_first_dim(0, int64_t(m_pad) * (5376 / 2));
        Tensor x_sc_5376 = kv_x_fp4_scales_buf_.slice_first_dim(0, int64_t(m_scale) * (5376 / 16));
        Tensor x_bf16_5376 = kv_x_bf16_buf_.slice_first_dim(0, int64_t(lq) * 5376);

        // 1. QKV: Fused RMSNorm1 + AdaLN + SmoothQuant (+H16) + NVFP4 TC + Rank-32 BF16 Branch
        Tensor w_qkv, b_qkv, ld_qkv, lu_qkv;
        const Tensor *sw_qkv = nullptr, *sm_qkv = nullptr;
        float s2_qkv = 1.0f;
        get_svdq_proj(prefix + ".attn.qkv_proj", w_qkv, sw_qkv, b_qkv, s2_qkv, sm_qkv, ld_qkv, lu_qkv);
        cuda::h3_rms_modulate_smooth_nvfp4_swizzled(
            hidden, norm1_weight, mods, indices, 0, *sm_qkv, x_fp4_5376, x_sc_5376, kActScaleNorm, use_h16, x_bf16_5376);
        void* qkv_bf16 = const_cast<void*>(cuda::h3_nvfp4_gemm_sm120_raw(
            x_fp4_5376, x_sc_5376, lq, w_qkv, *sw_qkv, s2_qkv * kActScaleNorm));
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(x_bf16_5376.data(), lq, ld_qkv, lu_qkv, qkv_bf16);

        const int64_t qkv_elems = int64_t(56) * lq * 128;
        Tensor q_rot = kv_q_rot_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                           .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        Tensor k_cur = persist ? Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA)
                               : kv_k_tmp_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                                     .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        Tensor v_cur = persist ? Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA)
                               : kv_v_tmp_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                                     .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        const bool k_cur_roped = !persist || persist_roped;
        cuda::h3_bf16_prepare_qkv_kvcache(
            qkv_bf16, b_qkv, qn, kn, inv, query_positions, q_rot, k_cur, v_cur, lq, k_cur_roped);

        if (persist && skip_post_kv) {
            block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), k_cur_roped};
            return hidden;
        }

        // 2. Rectangular SageAttention INT8 (or FlashAttn BF16)
        std::vector<const Tensor*> k_segs, v_segs;
        std::vector<uint8_t> k_roped;
        k_segs.reserve(prefix_keys.size() + 1);
        v_segs.reserve(prefix_keys.size() + 1);
        k_roped.reserve(prefix_keys.size() + 1);
        for (const auto& pk : prefix_keys) {
            auto it = block_cache.find(pk);
            if (it == block_cache.end())
                throw std::runtime_error("Missing KV cache prefix entry: " + pk);
            k_segs.push_back(&it->second.key);
            v_segs.push_back(&it->second.value);
            k_roped.push_back(it->second.roped ? 1 : 0);
        }
        k_segs.push_back(&k_cur);
        v_segs.push_back(&v_cur);
        k_roped.push_back(k_cur_roped ? 1 : 0);

        Tensor attended_bf16 = cuda::h3_attend_with_kvcache_bf16(
            q_rot, k_segs, v_segs, key_positions, inv, &k_roped, index, prefix_pos_hash);
        if (persist) {
            block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), k_cur_roped};
        }

        // 3. OutProj: SmoothQuant (+H16) + NVFP4 TC + Rank-32 BF16 Branch -> Gated Residual 1
        Tensor x_fp4_7168 = kv_x_fp4_buf_.slice_first_dim(0, int64_t(m_pad) * (7168 / 2));
        Tensor x_sc_7168 = kv_x_fp4_scales_buf_.slice_first_dim(0, int64_t(m_scale) * (7168 / 16));
        Tensor w_out, b_out, ld_out, lu_out;
        const Tensor *sw_out = nullptr, *sm_out = nullptr;
        float s2_out = 1.0f;
        get_svdq_proj(prefix + ".attn.out_proj", w_out, sw_out, b_out, s2_out, sm_out, ld_out, lu_out);
        cuda::h3_smooth_quantize_nvfp4_swizzled(
            attended_bf16, *sm_out, x_fp4_7168, x_sc_7168, kActScaleNorm, use_h16, nullptr);
        void* out_bf16 = const_cast<void*>(cuda::h3_nvfp4_gemm_sm120_raw(
            x_fp4_7168, x_sc_7168, lq, w_out, *sw_out, s2_out * kActScaleNorm));
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(attended_bf16.data(), lq, ld_out, lu_out, out_bf16);
        auto residual = hidden;
        cuda::h3_bf16_gated_residual_inplace(out_bf16, b_out, residual, mods, indices, 2);

        // 4. FC1 + SwiGLU + FC2: SmoothQuant (+H16) + NVFP4 TC + Rank-32 BF16 Branch -> Gated Residual 2
        auto norm2_weight = device_weight(weights_, prefix + ".norm2.weight",
                                          "base:" + prefix + ".norm2.weight", true);
        Tensor w_fc1, b_fc1, ld_fc1, lu_fc1;
        const Tensor *sw_fc1 = nullptr, *sm_fc1 = nullptr;
        float s2_fc1 = 1.0f;
        get_svdq_proj(prefix + ".mlp.fc1", w_fc1, sw_fc1, b_fc1, s2_fc1, sm_fc1, ld_fc1, lu_fc1);
        cuda::h3_rms_modulate_smooth_nvfp4_swizzled(
            residual, norm2_weight, mods, indices, 3, *sm_fc1, x_fp4_5376, x_sc_5376, kActScaleNorm, use_h16, x_bf16_5376);
        void* fc1_bf16 = const_cast<void*>(cuda::h3_nvfp4_gemm_sm120_raw(
            x_fp4_5376, x_sc_5376, lq, w_fc1, *sw_fc1, s2_fc1 * kActScaleNorm));
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(x_bf16_5376.data(), lq, ld_fc1, lu_fc1, fc1_bf16);

        Tensor x_fp4_14336 = kv_x_fp4_buf_.slice_first_dim(0, int64_t(m_pad) * (14336 / 2));
        Tensor x_sc_14336 = kv_x_fp4_scales_buf_.slice_first_dim(0, int64_t(m_scale) * (14336 / 16));
        Tensor x_bf16_14336 = kv_x_bf16_buf_.slice_first_dim(0, int64_t(lq) * 14336);
        Tensor w_fc2, b_fc2, ld_fc2, lu_fc2;
        const Tensor *sw_fc2 = nullptr, *sm_fc2 = nullptr;
        float s2_fc2 = 1.0f;
        get_svdq_proj(prefix + ".mlp.fc2", w_fc2, sw_fc2, b_fc2, s2_fc2, sm_fc2, ld_fc2, lu_fc2);
        cuda::h3_bf16_swiglu_smooth_nvfp4_swizzled(
            fc1_bf16, b_fc1, lq, 14336, *sm_fc2, x_fp4_14336, x_sc_14336, kActScaleSwiGLU, use_h16, x_bf16_14336);
        void* fc2_bf16 = const_cast<void*>(cuda::h3_nvfp4_gemm_sm120_raw(
            x_fp4_14336, x_sc_14336, lq, w_fc2, *sw_fc2, s2_fc2 * kActScaleSwiGLU));
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(x_bf16_14336.data(), lq, ld_fc2, lu_fc2, fc2_bf16);
        cuda::h3_bf16_gated_residual_inplace(fc2_bf16, b_fc2, residual, mods, indices, 5);
        if (index < 49) {
            prefetch_linear_weight("base:blocks." + std::to_string(index + 1) + ".attn.qkv_proj.weight");
        }
        return residual;
    }

    if (use_fused_svdquant_i8) {
        // SM80 / SM89 (RTX 4090) SVDQuant-r32 W4A8 INT8 Tensor Core + Rank-32 BF16 Branch
        const int m_pad = (lq + 15) & ~15;
        const int64_t need_x = int64_t(m_pad) * 14336;
        const int64_t need_bf16 = int64_t(lq) * 14336;
        if (kv_x_i8_elems_ < need_x) {
            kv_x_i8_buf_ = Tensor({need_x}, DataType::INT8, Backend::CUDA);
            kv_x_i8_elems_ = need_x;
        }
        if (kv_x_scale_elems_ < lq) {
            kv_x_scale_buf_ = Tensor({lq}, DataType::FP32, Backend::CUDA);
            kv_x_scale_elems_ = lq;
        }
        if (kv_x_bf16_elems_ < need_bf16) {
            kv_x_bf16_buf_ = Tensor({need_bf16}, DataType::BF16, Backend::CUDA);
            kv_x_bf16_elems_ = need_bf16;
        }
        if (kv_qkv_tokens_ < lq) {
            kv_q_rot_buf_ = Tensor({56, lq, 128}, DataType::BF16, Backend::CUDA);
            kv_k_tmp_buf_ = Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA);
            kv_v_tmp_buf_ = Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA);
            kv_qkv_tokens_ = lq;
        }
        const bool use_h16 = (svdquant_hadamard_ == 16);
        auto get_svdq_i8_proj = [&](const std::string& pfx, Tensor& w_out, Tensor& bs_out, Tensor& bias_out,
                                    const Nvfp4RowScales*& rs_out, const Tensor*& inv_sm_out,
                                    Tensor& ld_out, Tensor& lu_out) {
            if (weights_.has_tensor(pfx + ".bias"))
                bias_out = device_weight(weights_, pfx + ".bias", "base:" + pfx + ".bias", true);
            else
                bias_out = Tensor();
            w_out = device_weight(weights_, pfx + ".weight", "base:" + pfx + ".weight");
            bs_out = device_weight(weights_, pfx + ".weight_scale", "base:" + pfx + ".weight_scale", false);
            const std::string s2_key = "base:" + pfx + ".weight_scale_2";
            float s2 = 1.0f;
            auto sit = scalar_metadata_.find(s2_key);
            if (sit != scalar_metadata_.end()) {
                s2 = sit->second;
            } else {
                auto t = weights_.get_tensor(pfx + ".weight_scale_2");
                s2 = static_cast<const float*>(t.data())[0];
                scalar_metadata_.emplace(s2_key, s2);
            }
            rs_out = &get_nvfp4_row_scales(pfx, bs_out, s2);
            inv_sm_out = &get_inv_smooth_scale(pfx);
            ld_out = device_weight(weights_, pfx + ".lora_down", "base:" + pfx + ".lora_down", false);
            lu_out = device_weight(weights_, pfx + ".lora_up", "base:" + pfx + ".lora_up", false);
        };

        Tensor xs_view = kv_x_scale_buf_.slice_first_dim(0, lq);
        Tensor x5376 = kv_x_i8_buf_.slice_first_dim(0, int64_t(m_pad) * 5376).reshape({m_pad, 5376});
        Tensor x_bf16_5376 = kv_x_bf16_buf_.slice_first_dim(0, int64_t(lq) * 5376);

        // 1. QKV
        Tensor w_qkv, bs_qkv, b_qkv, ld_qkv, lu_qkv;
        const Nvfp4RowScales* rs_qkv = nullptr;
        const Tensor* sm_qkv = nullptr;
        get_svdq_i8_proj(prefix + ".attn.qkv_proj", w_qkv, bs_qkv, b_qkv, rs_qkv, sm_qkv, ld_qkv, lu_qkv);
        prefetch_linear_weight("base:" + prefix + ".attn.out_proj.weight");
        cuda::h3_rms_modulate_smooth_s8_rowwise(
            hidden, norm1_weight, mods, indices, 0, *sm_qkv, x5376, xs_view, use_h16, x_bf16_5376);
        const int32_t* qkv_i32 = cuda::h3_nvfp4_gemm_int8_raw(x5376, lq, w_qkv, bs_qkv, rs_qkv->inv_row_max);
        void* qkv_bf16 = cuda::h3_dequant_i32_to_bf16_raw(qkv_i32, xs_view, rs_qkv->w_row_scale, lq, 21504);
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(x_bf16_5376.data(), lq, ld_qkv, lu_qkv, qkv_bf16);

        const int64_t qkv_elems = int64_t(56) * lq * 128;
        Tensor q_rot = kv_q_rot_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                           .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        Tensor k_cur = persist ? Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA)
                               : kv_k_tmp_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                                     .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        Tensor v_cur = persist ? Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA)
                               : kv_v_tmp_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                                     .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        const bool k_cur_roped = !persist || persist_roped;
        cuda::h3_bf16_prepare_qkv_kvcache(
            qkv_bf16, b_qkv, qn, kn, inv, query_positions, q_rot, k_cur, v_cur, lq, k_cur_roped);

        if (persist && skip_post_kv) {
            block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), k_cur_roped};
            return hidden;
        }

        // 2. Attention
        std::vector<const Tensor*> k_segs, v_segs;
        std::vector<uint8_t> k_roped;
        k_segs.reserve(prefix_keys.size() + 1);
        v_segs.reserve(prefix_keys.size() + 1);
        k_roped.reserve(prefix_keys.size() + 1);
        for (const auto& pk : prefix_keys) {
            auto it = block_cache.find(pk);
            if (it == block_cache.end())
                throw std::runtime_error("Missing KV cache prefix entry: " + pk);
            k_segs.push_back(&it->second.key);
            v_segs.push_back(&it->second.value);
            k_roped.push_back(it->second.roped ? 1 : 0);
        }
        k_segs.push_back(&k_cur);
        v_segs.push_back(&v_cur);
        k_roped.push_back(k_cur_roped ? 1 : 0);
        Tensor attended_bf16 = cuda::h3_attend_with_kvcache_bf16(
            q_rot, k_segs, v_segs, key_positions, inv, &k_roped, index, prefix_pos_hash);
        if (persist) {
            block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), k_cur_roped};
        }

        // 3. OutProj
        Tensor x7168 = kv_x_i8_buf_.slice_first_dim(0, int64_t(m_pad) * 7168).reshape({m_pad, 7168});
        Tensor w_out, bs_out, b_out, ld_out, lu_out;
        const Nvfp4RowScales* rs_out = nullptr;
        const Tensor* sm_out = nullptr;
        get_svdq_i8_proj(prefix + ".attn.out_proj", w_out, bs_out, b_out, rs_out, sm_out, ld_out, lu_out);
        prefetch_linear_weight("base:" + prefix + ".mlp.fc1.weight");
        cuda::h3_smooth_quantize_s8_rowwise(attended_bf16, *sm_out, x7168, xs_view, use_h16, nullptr);
        const int32_t* out_i32 = cuda::h3_nvfp4_gemm_int8_raw(x7168, lq, w_out, bs_out, rs_out->inv_row_max);
        void* out_bf16 = cuda::h3_dequant_i32_to_bf16_raw(out_i32, xs_view, rs_out->w_row_scale, lq, 5376);
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(attended_bf16.data(), lq, ld_out, lu_out, out_bf16);
        auto residual = hidden;
        cuda::h3_bf16_gated_residual_inplace(out_bf16, b_out, residual, mods, indices, 2);

        // 4. FC1 + SwiGLU + FC2
        auto norm2_weight = device_weight(weights_, prefix + ".norm2.weight",
                                          "base:" + prefix + ".norm2.weight", true);
        Tensor w_fc1, bs_fc1, b_fc1, ld_fc1, lu_fc1;
        const Nvfp4RowScales* rs_fc1 = nullptr;
        const Tensor* sm_fc1 = nullptr;
        get_svdq_i8_proj(prefix + ".mlp.fc1", w_fc1, bs_fc1, b_fc1, rs_fc1, sm_fc1, ld_fc1, lu_fc1);
        prefetch_linear_weight("base:" + prefix + ".mlp.fc2.weight");
        cuda::h3_rms_modulate_smooth_s8_rowwise(
            residual, norm2_weight, mods, indices, 3, *sm_fc1, x5376, xs_view, use_h16, x_bf16_5376);
        const int32_t* fc1_i32 = cuda::h3_nvfp4_gemm_int8_raw(x5376, lq, w_fc1, bs_fc1, rs_fc1->inv_row_max);
        void* fc1_bf16 = cuda::h3_dequant_i32_to_bf16_raw(fc1_i32, xs_view, rs_fc1->w_row_scale, lq, 28672);
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(x_bf16_5376.data(), lq, ld_fc1, lu_fc1, fc1_bf16);

        Tensor x14336 = kv_x_i8_buf_.slice_first_dim(0, int64_t(m_pad) * 14336).reshape({m_pad, 14336});
        Tensor x_bf16_14336 = kv_x_bf16_buf_.slice_first_dim(0, int64_t(lq) * 14336);
        Tensor w_fc2, bs_fc2, b_fc2, ld_fc2, lu_fc2;
        const Nvfp4RowScales* rs_fc2 = nullptr;
        const Tensor* sm_fc2 = nullptr;
        get_svdq_i8_proj(prefix + ".mlp.fc2", w_fc2, bs_fc2, b_fc2, rs_fc2, sm_fc2, ld_fc2, lu_fc2);
        if (index < 49) {
            prefetch_linear_weight("base:blocks." + std::to_string(index + 1) + ".attn.qkv_proj.weight");
        }
        cuda::h3_bf16_swiglu_smooth_s8_rowwise(
            fc1_bf16, b_fc1, lq, 14336, *sm_fc2, x14336, xs_view, use_h16, x_bf16_14336);
        const int32_t* fc2_i32 = cuda::h3_nvfp4_gemm_int8_raw(x14336, lq, w_fc2, bs_fc2, rs_fc2->inv_row_max);
        void* fc2_bf16 = cuda::h3_dequant_i32_to_bf16_raw(fc2_i32, xs_view, rs_fc2->w_row_scale, lq, 5376);
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(x_bf16_14336.data(), lq, ld_fc2, lu_fc2, fc2_bf16);
        cuda::h3_bf16_gated_residual_inplace(fc2_bf16, b_fc2, residual, mods, indices, 5);
        return residual;
    }

    if (use_fused_nvfp4_sm120) {
        const int m_pad = (lq + 15) & ~15;
        const int m_scale = (m_pad + 127) & ~127;
        const int64_t need_fp4 = int64_t(m_pad) * (14336 / 2);
        const int64_t need_sc = int64_t(m_scale) * (14336 / 16);
        if (kv_x_fp4_bytes_ < need_fp4) {
            kv_x_fp4_buf_ = Tensor({need_fp4}, DataType::UINT8, Backend::CUDA);
            kv_x_fp4_bytes_ = need_fp4;
        }
        if (kv_x_fp4_scales_bytes_ < need_sc) {
            kv_x_fp4_scales_buf_ = Tensor({need_sc}, DataType::FP8_E4M3, Backend::CUDA);
            kv_x_fp4_scales_bytes_ = need_sc;
        }
        if (kv_qkv_tokens_ < lq) {
            kv_q_rot_buf_ = Tensor({56, lq, 128}, DataType::BF16, Backend::CUDA);
            kv_k_tmp_buf_ = Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA);
            kv_v_tmp_buf_ = Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA);
            kv_qkv_tokens_ = lq;
        }
        auto get_sm120_proj = [&](const std::string& pfx, Tensor& w_out, const Tensor*& sw_out,
                                  Tensor& bias_out, float& s2_out) {
            if (weights_.has_tensor(pfx + ".bias"))
                bias_out = device_weight(weights_, pfx + ".bias", "base:" + pfx + ".bias", true);
            else
                bias_out = Tensor();
            w_out = device_weight(weights_, pfx + ".weight", "base:" + pfx + ".weight");
            const std::string s2_key = "base:" + pfx + ".weight_scale_2";
            auto sit = scalar_metadata_.find(s2_key);
            if (sit != scalar_metadata_.end()) {
                s2_out = sit->second;
            } else {
                auto t = weights_.get_tensor(pfx + ".weight_scale_2");
                s2_out = static_cast<const float*>(t.data())[0];
                scalar_metadata_.emplace(s2_key, s2_out);
            }
            auto sw_it = nvfp4_swizzled_scales_.find(pfx);
            if (sw_it != nvfp4_swizzled_scales_.end()) {
                sw_out = &sw_it->second;
            } else {
                auto bs = device_weight(weights_, pfx + ".weight_scale", "base:" + pfx + ".weight_scale", false);
                sw_out = &get_nvfp4_swizzled_scales(pfx, bs);
            }
        };

        constexpr float kActScaleNorm = 1.0f / 16.0f;
        constexpr float kActScaleSwiGLU = 1.0f / 4.0f;

        Tensor x_fp4_5376 = kv_x_fp4_buf_.slice_first_dim(0, int64_t(m_pad) * (5376 / 2));
        Tensor x_sc_5376 = kv_x_fp4_scales_buf_.slice_first_dim(0, int64_t(m_scale) * (5376 / 16));

        // 1. Fused RMSNorm1 + AdaLN + ConvRot-256 + Block-16 NVFP4 -> Blackwell QKV NVFP4 TC -> Fused QKV Prepare
        cuda::h3_rms_modulate_convrot_nvfp4_swizzled(
            hidden, norm1_weight, mods, indices, 0, x_fp4_5376, x_sc_5376, kActScaleNorm);
        Tensor w_qkv, b_qkv;
        const Tensor* sw_qkv = nullptr;
        float s2_qkv = 1.0f;
        get_sm120_proj(prefix + ".attn.qkv_proj", w_qkv, sw_qkv, b_qkv, s2_qkv);
        const void* qkv_bf16 = cuda::h3_nvfp4_gemm_sm120_raw(
            x_fp4_5376, x_sc_5376, lq, w_qkv, *sw_qkv, s2_qkv * kActScaleNorm);

        const int64_t qkv_elems = int64_t(56) * lq * 128;
        Tensor q_rot = kv_q_rot_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                           .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        Tensor k_cur = persist ? Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA)
                               : kv_k_tmp_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                                     .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        Tensor v_cur = persist ? Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA)
                               : kv_v_tmp_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                                     .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        const bool k_cur_roped = !persist || persist_roped;
        cuda::h3_bf16_prepare_qkv_kvcache(
            qkv_bf16, b_qkv, qn, kn, inv, query_positions, q_rot, k_cur, v_cur, lq, k_cur_roped);

        if (persist && skip_post_kv) {
            block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), k_cur_roped};
            return hidden;
        }

        // 2. Rectangular SageAttention INT8 (or FlashAttn BF16) with zero-RoPE static prefix reuse
        std::vector<const Tensor*> k_segs, v_segs;
        std::vector<uint8_t> k_roped;
        k_segs.reserve(prefix_keys.size() + 1);
        v_segs.reserve(prefix_keys.size() + 1);
        k_roped.reserve(prefix_keys.size() + 1);
        for (const auto& pk : prefix_keys) {
            auto it = block_cache.find(pk);
            if (it == block_cache.end())
                throw std::runtime_error("Missing KV cache prefix entry: " + pk);
            k_segs.push_back(&it->second.key);
            v_segs.push_back(&it->second.value);
            k_roped.push_back(it->second.roped ? 1 : 0);
        }
        k_segs.push_back(&k_cur);
        v_segs.push_back(&v_cur);
        k_roped.push_back(k_cur_roped ? 1 : 0);

        Tensor attended_bf16 = cuda::h3_attend_with_kvcache_bf16(
            q_rot, k_segs, v_segs, key_positions, inv, &k_roped, index, prefix_pos_hash);
        if (persist) {
            block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), k_cur_roped};
        }

        // 3. Fused ConvRot+NVFP4 -> Blackwell OutProj NVFP4 TC -> Fused BF16 Gated Residual 1
        Tensor x_fp4_7168 = kv_x_fp4_buf_.slice_first_dim(0, int64_t(m_pad) * (7168 / 2));
        Tensor x_sc_7168 = kv_x_fp4_scales_buf_.slice_first_dim(0, int64_t(m_scale) * (7168 / 16));
        cuda::h3_convrot_quantize_nvfp4_swizzled(attended_bf16, x_fp4_7168, x_sc_7168, kActScaleNorm);
        Tensor w_out, b_out;
        const Tensor* sw_out = nullptr;
        float s2_out = 1.0f;
        get_sm120_proj(prefix + ".attn.out_proj", w_out, sw_out, b_out, s2_out);
        const void* out_bf16 = cuda::h3_nvfp4_gemm_sm120_raw(
            x_fp4_7168, x_sc_7168, lq, w_out, *sw_out, s2_out * kActScaleNorm);
        auto residual = hidden;
        cuda::h3_bf16_gated_residual_inplace(out_bf16, b_out, residual, mods, indices, 2);

        // 4. Fused RMSNorm2 + AdaLN + ConvRot+NVFP4 -> Blackwell FC1 NVFP4 TC
        //    -> Fused BF16 SwiGLU + ConvRot+NVFP4 -> Blackwell FC2 NVFP4 TC -> Fused BF16 Gated Residual 2
        auto norm2_weight = device_weight(weights_, prefix + ".norm2.weight",
                                          "base:" + prefix + ".norm2.weight", true);
        cuda::h3_rms_modulate_convrot_nvfp4_swizzled(
            residual, norm2_weight, mods, indices, 3, x_fp4_5376, x_sc_5376, kActScaleNorm);
        Tensor w_fc1, b_fc1;
        const Tensor* sw_fc1 = nullptr;
        float s2_fc1 = 1.0f;
        get_sm120_proj(prefix + ".mlp.fc1", w_fc1, sw_fc1, b_fc1, s2_fc1);
        const void* fc1_bf16 = cuda::h3_nvfp4_gemm_sm120_raw(
            x_fp4_5376, x_sc_5376, lq, w_fc1, *sw_fc1, s2_fc1 * kActScaleNorm);

        Tensor x_fp4_14336 = kv_x_fp4_buf_.slice_first_dim(0, int64_t(m_pad) * (14336 / 2));
        Tensor x_sc_14336 = kv_x_fp4_scales_buf_.slice_first_dim(0, int64_t(m_scale) * (14336 / 16));
        cuda::h3_bf16_swiglu_convrot_nvfp4_swizzled(
            fc1_bf16, b_fc1, lq, 14336, x_fp4_14336, x_sc_14336, kActScaleSwiGLU);

        Tensor w_fc2, b_fc2;
        const Tensor* sw_fc2 = nullptr;
        float s2_fc2 = 1.0f;
        get_sm120_proj(prefix + ".mlp.fc2", w_fc2, sw_fc2, b_fc2, s2_fc2);
        const void* fc2_bf16 = cuda::h3_nvfp4_gemm_sm120_raw(
            x_fp4_14336, x_sc_14336, lq, w_fc2, *sw_fc2, s2_fc2 * kActScaleSwiGLU);
        cuda::h3_bf16_gated_residual_inplace(fc2_bf16, b_fc2, residual, mods, indices, 5);
        if (index < 49) {
            prefetch_linear_weight("base:blocks." + std::to_string(index + 1) + ".attn.qkv_proj.weight");
        }
        return residual;
    }

    if (use_fused_svdquant_i8) {
        // SM80 / SM89 (RTX 4090) SVDQuant-r32 W4A8 INT8 Tensor Core + Rank-32 BF16 Branch
        const int m_pad = (lq + 15) & ~15;
        const int64_t need_x = int64_t(m_pad) * 14336;
        const int64_t need_bf16 = int64_t(lq) * 14336;
        if (kv_x_i8_elems_ < need_x) {
            kv_x_i8_buf_ = Tensor({need_x}, DataType::INT8, Backend::CUDA);
            kv_x_i8_elems_ = need_x;
        }
        if (kv_x_scale_elems_ < lq) {
            kv_x_scale_buf_ = Tensor({lq}, DataType::FP32, Backend::CUDA);
            kv_x_scale_elems_ = lq;
        }
        if (kv_x_bf16_elems_ < need_bf16) {
            kv_x_bf16_buf_ = Tensor({need_bf16}, DataType::BF16, Backend::CUDA);
            kv_x_bf16_elems_ = need_bf16;
        }
        if (kv_qkv_tokens_ < lq) {
            kv_q_rot_buf_ = Tensor({56, lq, 128}, DataType::BF16, Backend::CUDA);
            kv_k_tmp_buf_ = Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA);
            kv_v_tmp_buf_ = Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA);
            kv_qkv_tokens_ = lq;
        }
        const bool use_h16 = (svdquant_hadamard_ == 16);
        auto get_svdq_i8_proj = [&](const std::string& pfx, Tensor& w_out, Tensor& bs_out, Tensor& bias_out,
                                    const Nvfp4RowScales*& rs_out, const Tensor*& inv_sm_out,
                                    Tensor& ld_out, Tensor& lu_out) {
            if (weights_.has_tensor(pfx + ".bias"))
                bias_out = device_weight(weights_, pfx + ".bias", "base:" + pfx + ".bias", true);
            else
                bias_out = Tensor();
            w_out = device_weight(weights_, pfx + ".weight", "base:" + pfx + ".weight");
            bs_out = device_weight(weights_, pfx + ".weight_scale", "base:" + pfx + ".weight_scale", false);
            const std::string s2_key = "base:" + pfx + ".weight_scale_2";
            float s2 = 1.0f;
            auto sit = scalar_metadata_.find(s2_key);
            if (sit != scalar_metadata_.end()) {
                s2 = sit->second;
            } else {
                auto t = weights_.get_tensor(pfx + ".weight_scale_2");
                s2 = static_cast<const float*>(t.data())[0];
                scalar_metadata_.emplace(s2_key, s2);
            }
            rs_out = &get_nvfp4_row_scales(pfx, bs_out, s2);
            inv_sm_out = &get_inv_smooth_scale(pfx);
            ld_out = device_weight(weights_, pfx + ".lora_down", "base:" + pfx + ".lora_down", false);
            lu_out = device_weight(weights_, pfx + ".lora_up", "base:" + pfx + ".lora_up", false);
        };

        Tensor xs_view = kv_x_scale_buf_.slice_first_dim(0, lq);
        Tensor x5376 = kv_x_i8_buf_.slice_first_dim(0, int64_t(m_pad) * 5376).reshape({m_pad, 5376});
        Tensor x_bf16_5376 = kv_x_bf16_buf_.slice_first_dim(0, int64_t(lq) * 5376);

        // 1. QKV
        Tensor w_qkv, bs_qkv, b_qkv, ld_qkv, lu_qkv;
        const Nvfp4RowScales* rs_qkv = nullptr;
        const Tensor* sm_qkv = nullptr;
        get_svdq_i8_proj(prefix + ".attn.qkv_proj", w_qkv, bs_qkv, b_qkv, rs_qkv, sm_qkv, ld_qkv, lu_qkv);
        prefetch_linear_weight("base:" + prefix + ".attn.out_proj.weight");
        cuda::h3_rms_modulate_smooth_s8_rowwise(
            hidden, norm1_weight, mods, indices, 0, *sm_qkv, x5376, xs_view, use_h16, x_bf16_5376);
        const int32_t* qkv_i32 = cuda::h3_nvfp4_gemm_int8_raw(x5376, lq, w_qkv, bs_qkv, rs_qkv->inv_row_max);
        void* qkv_bf16 = cuda::h3_dequant_i32_to_bf16_raw(qkv_i32, xs_view, rs_qkv->w_row_scale, lq, 21504);
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(x_bf16_5376.data(), lq, ld_qkv, lu_qkv, qkv_bf16);

        const int64_t qkv_elems = int64_t(56) * lq * 128;
        Tensor q_rot = kv_q_rot_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                           .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        Tensor k_cur = persist ? Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA)
                               : kv_k_tmp_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                                     .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        Tensor v_cur = persist ? Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA)
                               : kv_v_tmp_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                                     .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        const bool k_cur_roped = !persist || persist_roped;
        cuda::h3_bf16_prepare_qkv_kvcache(
            qkv_bf16, b_qkv, qn, kn, inv, query_positions, q_rot, k_cur, v_cur, lq, k_cur_roped);

        if (persist && skip_post_kv) {
            block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), k_cur_roped};
            return hidden;
        }

        // 2. Attention
        std::vector<const Tensor*> k_segs, v_segs;
        std::vector<uint8_t> k_roped;
        k_segs.reserve(prefix_keys.size() + 1);
        v_segs.reserve(prefix_keys.size() + 1);
        k_roped.reserve(prefix_keys.size() + 1);
        for (const auto& pk : prefix_keys) {
            auto it = block_cache.find(pk);
            if (it == block_cache.end())
                throw std::runtime_error("Missing KV cache prefix entry: " + pk);
            k_segs.push_back(&it->second.key);
            v_segs.push_back(&it->second.value);
            k_roped.push_back(it->second.roped ? 1 : 0);
        }
        k_segs.push_back(&k_cur);
        v_segs.push_back(&v_cur);
        k_roped.push_back(k_cur_roped ? 1 : 0);
        Tensor attended_bf16 = cuda::h3_attend_with_kvcache_bf16(
            q_rot, k_segs, v_segs, key_positions, inv, &k_roped, index, prefix_pos_hash);
        if (persist) {
            block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), k_cur_roped};
        }

        // 3. OutProj
        Tensor x7168 = kv_x_i8_buf_.slice_first_dim(0, int64_t(m_pad) * 7168).reshape({m_pad, 7168});
        Tensor w_out, bs_out, b_out, ld_out, lu_out;
        const Nvfp4RowScales* rs_out = nullptr;
        const Tensor* sm_out = nullptr;
        get_svdq_i8_proj(prefix + ".attn.out_proj", w_out, bs_out, b_out, rs_out, sm_out, ld_out, lu_out);
        prefetch_linear_weight("base:" + prefix + ".mlp.fc1.weight");
        cuda::h3_smooth_quantize_s8_rowwise(attended_bf16, *sm_out, x7168, xs_view, use_h16, nullptr);
        const int32_t* out_i32 = cuda::h3_nvfp4_gemm_int8_raw(x7168, lq, w_out, bs_out, rs_out->inv_row_max);
        void* out_bf16 = cuda::h3_dequant_i32_to_bf16_raw(out_i32, xs_view, rs_out->w_row_scale, lq, 5376);
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(attended_bf16.data(), lq, ld_out, lu_out, out_bf16);
        auto residual = hidden;
        cuda::h3_bf16_gated_residual_inplace(out_bf16, b_out, residual, mods, indices, 2);

        // 4. FC1 + SwiGLU + FC2
        auto norm2_weight = device_weight(weights_, prefix + ".norm2.weight",
                                          "base:" + prefix + ".norm2.weight", true);
        Tensor w_fc1, bs_fc1, b_fc1, ld_fc1, lu_fc1;
        const Nvfp4RowScales* rs_fc1 = nullptr;
        const Tensor* sm_fc1 = nullptr;
        get_svdq_i8_proj(prefix + ".mlp.fc1", w_fc1, bs_fc1, b_fc1, rs_fc1, sm_fc1, ld_fc1, lu_fc1);
        prefetch_linear_weight("base:" + prefix + ".mlp.fc2.weight");
        cuda::h3_rms_modulate_smooth_s8_rowwise(
            residual, norm2_weight, mods, indices, 3, *sm_fc1, x5376, xs_view, use_h16, x_bf16_5376);
        const int32_t* fc1_i32 = cuda::h3_nvfp4_gemm_int8_raw(x5376, lq, w_fc1, bs_fc1, rs_fc1->inv_row_max);
        void* fc1_bf16 = cuda::h3_dequant_i32_to_bf16_raw(fc1_i32, xs_view, rs_fc1->w_row_scale, lq, 28672);
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(x_bf16_5376.data(), lq, ld_fc1, lu_fc1, fc1_bf16);

        Tensor x14336 = kv_x_i8_buf_.slice_first_dim(0, int64_t(m_pad) * 14336).reshape({m_pad, 14336});
        Tensor x_bf16_14336 = kv_x_bf16_buf_.slice_first_dim(0, int64_t(lq) * 14336);
        Tensor w_fc2, bs_fc2, b_fc2, ld_fc2, lu_fc2;
        const Nvfp4RowScales* rs_fc2 = nullptr;
        const Tensor* sm_fc2 = nullptr;
        get_svdq_i8_proj(prefix + ".mlp.fc2", w_fc2, bs_fc2, b_fc2, rs_fc2, sm_fc2, ld_fc2, lu_fc2);
        if (index < 49) {
            prefetch_linear_weight("base:blocks." + std::to_string(index + 1) + ".attn.qkv_proj.weight");
        }
        cuda::h3_bf16_swiglu_smooth_s8_rowwise(
            fc1_bf16, b_fc1, lq, 14336, *sm_fc2, x14336, xs_view, use_h16, x_bf16_14336);
        const int32_t* fc2_i32 = cuda::h3_nvfp4_gemm_int8_raw(x14336, lq, w_fc2, bs_fc2, rs_fc2->inv_row_max);
        void* fc2_bf16 = cuda::h3_dequant_i32_to_bf16_raw(fc2_i32, xs_view, rs_fc2->w_row_scale, lq, 5376);
        cuda::h3_nvfp4_add_lora_r32_bf16_inplace(x_bf16_14336.data(), lq, ld_fc2, lu_fc2, fc2_bf16);
        cuda::h3_bf16_gated_residual_inplace(fc2_bf16, b_fc2, residual, mods, indices, 5);
        return residual;
    }

    if (use_fused_nvfp4_i8) {
        const int m_pad = (lq + 15) & ~15;
        const int64_t need_x = int64_t(m_pad) * 14336;
        if (kv_x_i8_elems_ < need_x) {
            kv_x_i8_buf_ = Tensor({need_x}, DataType::INT8, Backend::CUDA);
            kv_x_i8_elems_ = need_x;
        }
        if (kv_x_scale_elems_ < lq) {
            kv_x_scale_buf_ = Tensor({lq}, DataType::FP32, Backend::CUDA);
            kv_x_scale_elems_ = lq;
        }
        if (kv_qkv_tokens_ < lq) {
            kv_q_rot_buf_ = Tensor({56, lq, 128}, DataType::BF16, Backend::CUDA);
            kv_k_tmp_buf_ = Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA);
            kv_v_tmp_buf_ = Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA);
            kv_qkv_tokens_ = lq;
        }
        auto get_nvfp4_proj = [&](const std::string& pfx, Tensor& w_out, Tensor& bs_out, Tensor& bias_out,
                                  const Nvfp4RowScales*& rs_out, const Tensor*& cached_i8_out) {
            if (weights_.has_tensor(pfx + ".bias"))
                bias_out = device_weight(weights_, pfx + ".bias", "base:" + pfx + ".bias", true);
            else
                bias_out = Tensor();
            auto i8_it = int8_weight_cache_.find(pfx);
            if (i8_it != int8_weight_cache_.end()) {
                cached_i8_out = &i8_it->second;
                rs_out = &nvfp4_row_scales_.at(pfx);
                w_out = Tensor();
                bs_out = Tensor();
                return;
            }
            w_out = device_weight(weights_, pfx + ".weight", "base:" + pfx + ".weight");
            bs_out = device_weight(weights_, pfx + ".weight_scale", "base:" + pfx + ".weight_scale", false);
            const std::string s2_key = "base:" + pfx + ".weight_scale_2";
            float s2 = 1.0f;
            auto sit = scalar_metadata_.find(s2_key);
            if (sit != scalar_metadata_.end()) {
                s2 = sit->second;
            } else {
                auto t = weights_.get_tensor(pfx + ".weight_scale_2");
                s2 = static_cast<const float*>(t.data())[0];
                scalar_metadata_.emplace(s2_key, s2);
            }
            rs_out = &get_nvfp4_row_scales(pfx, bs_out, s2);
            cached_i8_out = maybe_get_cached_int8_weight(pfx, w_out, bs_out, rs_out->inv_row_max);
            if (cached_i8_out) {
                w_out = Tensor();
                bs_out = Tensor();
            }
        };

        Tensor xs_view = kv_x_scale_buf_.slice_first_dim(0, lq);
        Tensor x5376 = kv_x_i8_buf_.slice_first_dim(0, int64_t(m_pad) * 5376).reshape({m_pad, 5376});

        // 1. Fused RMSNorm1 + AdaLN + ConvRot-256 + Per-Row INT8 -> QKV INT8 TC -> Fused QKV Prepare
        cuda::h3_rms_modulate_convrot_s8_rowwise(hidden, norm1_weight, mods, indices, 0, x5376, xs_view);
        Tensor w_qkv, bs_qkv, b_qkv;
        const Nvfp4RowScales* rs_qkv = nullptr;
        const Tensor* cw_qkv = nullptr;
        get_nvfp4_proj(prefix + ".attn.qkv_proj", w_qkv, bs_qkv, b_qkv, rs_qkv, cw_qkv);
        prefetch_linear_weight("base:" + prefix + ".attn.out_proj.weight");
        const int32_t* qkv_i32 = cuda::h3_nvfp4_gemm_int8_raw(x5376, lq, w_qkv, bs_qkv, rs_qkv->inv_row_max, cw_qkv);

        const int64_t qkv_elems = int64_t(56) * lq * 128;
        Tensor q_rot = kv_q_rot_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                           .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        Tensor k_cur = persist ? Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA)
                               : kv_k_tmp_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                                     .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        Tensor v_cur = persist ? Tensor({56, lq, 128}, DataType::FP8_E4M3, Backend::CUDA)
                               : kv_v_tmp_buf_.reshape({int64_t(56) * kv_qkv_tokens_ * 128})
                                     .slice_first_dim(0, qkv_elems).reshape({56, lq, 128});
        const bool k_cur_roped = !persist || persist_roped;
        cuda::h3_dequant_i32_prepare_qkv_kvcache(
            qkv_i32, xs_view, rs_qkv->w_row_scale, b_qkv, qn, kn, inv, query_positions,
            q_rot, k_cur, v_cur, lq, k_cur_roped);

        if (persist && skip_post_kv) {
            block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), k_cur_roped};
            return hidden;
        }

        // 2. Rectangular SageAttention INT8 (or FlashAttn BF16) with zero-RoPE static prefix reuse
        std::vector<const Tensor*> k_segs, v_segs;
        std::vector<uint8_t> k_roped;
        k_segs.reserve(prefix_keys.size() + 1);
        v_segs.reserve(prefix_keys.size() + 1);
        k_roped.reserve(prefix_keys.size() + 1);
        for (const auto& pk : prefix_keys) {
            auto it = block_cache.find(pk);
            if (it == block_cache.end())
                throw std::runtime_error("Missing KV cache prefix entry: " + pk);
            k_segs.push_back(&it->second.key);
            v_segs.push_back(&it->second.value);
            k_roped.push_back(it->second.roped ? 1 : 0);
        }
        k_segs.push_back(&k_cur);
        v_segs.push_back(&v_cur);
        k_roped.push_back(k_cur_roped ? 1 : 0);

        Tensor attended_bf16 = cuda::h3_attend_with_kvcache_bf16(
            q_rot, k_segs, v_segs, key_positions, inv, &k_roped, index, prefix_pos_hash);
        if (persist) {
            block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), k_cur_roped};
        }

        // 3. Fused ConvRot+INT8 (from BF16 attended) -> OutProj INT8 TC -> Fused Gated Residual 1
        Tensor x7168 = kv_x_i8_buf_.slice_first_dim(0, int64_t(m_pad) * 7168).reshape({m_pad, 7168});
        cuda::h3_convrot_quantize_s8_rowwise(attended_bf16, x7168, xs_view);
        Tensor w_out, bs_out, b_out;
        const Nvfp4RowScales* rs_out = nullptr;
        const Tensor* cw_out = nullptr;
        get_nvfp4_proj(prefix + ".attn.out_proj", w_out, bs_out, b_out, rs_out, cw_out);
        prefetch_linear_weight("base:" + prefix + ".mlp.fc1.weight");
        const int32_t* out_i32 = cuda::h3_nvfp4_gemm_int8_raw(x7168, lq, w_out, bs_out, rs_out->inv_row_max, cw_out);
        auto residual = hidden;
        cuda::h3_dequant_i32_gated_residual_inplace(
            out_i32, xs_view, rs_out->w_row_scale, b_out, residual, mods, indices, 2);

        // 4. Fused RMSNorm2 + AdaLN + ConvRot+INT8 -> FC1 INT8 TC -> Fused SwiGLU+ConvRot+INT8
        //    -> FC2 INT8 TC -> Fused Gated Residual 2
        auto norm2_weight = device_weight(weights_, prefix + ".norm2.weight",
                                          "base:" + prefix + ".norm2.weight", true);
        cuda::h3_rms_modulate_convrot_s8_rowwise(residual, norm2_weight, mods, indices, 3, x5376, xs_view);
        Tensor w_fc1, bs_fc1, b_fc1;
        const Nvfp4RowScales* rs_fc1 = nullptr;
        const Tensor* cw_fc1 = nullptr;
        get_nvfp4_proj(prefix + ".mlp.fc1", w_fc1, bs_fc1, b_fc1, rs_fc1, cw_fc1);
        prefetch_linear_weight("base:" + prefix + ".mlp.fc2.weight");
        const int32_t* fc1_i32 = cuda::h3_nvfp4_gemm_int8_raw(x5376, lq, w_fc1, bs_fc1, rs_fc1->inv_row_max, cw_fc1);

        Tensor x14336 = kv_x_i8_buf_.slice_first_dim(0, int64_t(m_pad) * 14336).reshape({m_pad, 14336});
        cuda::h3_dequant_i32_swiglu_convrot_s8_rowwise(
            fc1_i32, xs_view, rs_fc1->w_row_scale, b_fc1, lq, 14336, x14336, xs_view);

        Tensor w_fc2, bs_fc2, b_fc2;
        const Nvfp4RowScales* rs_fc2 = nullptr;
        const Tensor* cw_fc2 = nullptr;
        get_nvfp4_proj(prefix + ".mlp.fc2", w_fc2, bs_fc2, b_fc2, rs_fc2, cw_fc2);
        if (index < 49) {
            prefetch_linear_weight("base:blocks." + std::to_string(index + 1) + ".attn.qkv_proj.weight");
        }
        const int32_t* fc2_i32 = cuda::h3_nvfp4_gemm_int8_raw(x14336, lq, w_fc2, bs_fc2, rs_fc2->inv_row_max, cw_fc2);
        cuda::h3_dequant_i32_gated_residual_inplace(
            fc2_i32, xs_view, rs_fc2->w_row_scale, b_fc2, residual, mods, indices, 5);
        return residual;
    }

    // Generic path (LoRA / non-NVFP4 / Blackwell sm_120 native NVFP4 / tiny m < 16)
    auto mod1 = cuda::h3_rms_modulate(hidden, norm1_weight, mods, indices, 0);
    auto qkv = project(mod1, prefix + ".attn.qkv_proj");
    mod1 = Tensor();

    Tensor q_rot, k_cur, v_cur;
    cuda::h3_prepare_qkv_kvcache(qkv, qn, kn, inv, query_positions, q_rot, k_cur, v_cur);
    qkv = Tensor();
    if (persist && skip_post_kv) {
        block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), false};
        return hidden;
    }

    std::vector<const Tensor*> k_segs, v_segs;
    std::vector<uint8_t> k_roped;
    k_segs.reserve(prefix_keys.size() + 1);
    v_segs.reserve(prefix_keys.size() + 1);
    k_roped.reserve(prefix_keys.size() + 1);
    for (const auto& pk : prefix_keys) {
        auto it = block_cache.find(pk);
        if (it == block_cache.end())
            throw std::runtime_error("Missing KV cache prefix entry: " + pk);
        k_segs.push_back(&it->second.key);
        v_segs.push_back(&it->second.value);
        k_roped.push_back(it->second.roped ? 1 : 0);
    }
    k_segs.push_back(&k_cur);
    v_segs.push_back(&v_cur);
    k_roped.push_back(0);

    auto attended = cuda::h3_attend_with_kvcache(q_rot, k_segs, v_segs, key_positions, inv);
    q_rot = Tensor();
    if (persist) {
        block_cache[entry_key] = KVCache::Entry{std::move(k_cur), std::move(v_cur), false};
    } else {
        k_cur = Tensor();
        v_cur = Tensor();
    }
    auto attn_out = project(attended, prefix + ".attn.out_proj");
    attended = Tensor();

    auto residual = hidden;
    cuda::h3_gated_residual_inplace(residual, attn_out, mods, indices, 2);
    attn_out = Tensor();
    auto norm2_weight = device_weight(weights_, prefix + ".norm2.weight",
                                      "base:" + prefix + ".norm2.weight", true);
    auto mod2 = cuda::h3_rms_modulate(residual, norm2_weight, mods, indices, 3);
    auto ff = mlp(mod2, prefix + ".mlp");
    mod2 = Tensor();
    cuda::h3_gated_residual_inplace(residual, ff, mods, indices, 5);
    return residual;
}

void H3Transformer::prefill_kv(const Tensor& hidden_in, const std::vector<float>& timesteps,
                               const std::vector<int>& mod_rows, const Tensor& positions,
                               const Tensor& prefix_positions, KVCache& cache,
                               const std::string& entry_key,
                               const std::vector<std::string>& prefix_keys, bool persist) {
    validate_hidden(hidden_in);
    const int64_t lq = hidden_in.size(0);
    const int64_t lp = prefix_positions.data() ? prefix_positions.size(0) : 0;
    Tensor q_pos = positions.backend() == Backend::CUDA ? positions : positions.to_cuda();
    Tensor k_pos({lp + lq, 3}, DataType::FP32, Backend::CUDA);
    if (lp > 0) {
        Tensor p_gpu = prefix_positions.backend() == Backend::CUDA ? prefix_positions : prefix_positions.to_cuda();
        check_copy(k_pos.data(), p_gpu.data(), p_gpu.size_bytes());
    }
    check_copy(static_cast<float*>(k_pos.data()) + lp * 3, q_pos.data(), q_pos.size_bytes());

    const auto& adaln = get_or_build_kv_adaln(timesteps);
    Tensor empty_features;
    auto indices = index_tensor(mod_rows);
    Tensor hidden({lq, 5376}, DataType::FP32, Backend::CUDA);
    check_copy(hidden.data(), hidden_in.data(), hidden_in.size_bytes());
    for (int index = 0; index < 50; ++index) {
        hidden = block_kv_with_features(hidden, index, empty_features, indices, q_pos, k_pos,
                                        cache, entry_key, prefix_keys, persist,
                                        /*persist_roped=*/true, /*skip_post_kv=*/(persist && index == 49),
                                        &adaln.block_mods[index]);
    }
}

H3Transformer::Prediction H3Transformer::forward_chunk_kv(
    const Tensor& chunk_video, const Tensor& chunk_audio,
    float video_t, float audio_t,
    const Tensor& chunk_positions, const Tensor& prefix_positions,
    KVCache& cache, const std::string& entry_key,
    const std::vector<std::string>& prefix_keys,
    bool persist, bool clean_only, bool persist_roped) {
    const int frames = chunk_video.size(0), height = chunk_video.size(1), width = chunk_video.size(2);
    const int nv = frames * (height / 2) * (width / 2);
    const int na = chunk_audio.size(1) * 2;
    const int lq = nv + na;
    const int64_t lp = prefix_positions.data() ? prefix_positions.size(0) : 0;

    auto video_embeds = embed_video_patches(chunk_video);
    auto audio_embeds = embed_audio_patches(chunk_audio);
    Tensor hidden({lq, 5376}, DataType::FP32, Backend::CUDA);
    check_copy(hidden.data(), video_embeds.data(), video_embeds.size_bytes());
    check_copy(static_cast<float*>(hidden.data()) + int64_t(nv) * 5376,
               audio_embeds.data(), audio_embeds.size_bytes());
    video_embeds = Tensor();
    audio_embeds = Tensor();

    std::vector<float> timesteps = {video_t, audio_t};
    std::vector<int> mod_rows(lq, 0);
    for (int i = 0; i < nv; ++i) mod_rows[i] = 0;      // timestep[0], VIDEO_TAG=0
    for (int i = 0; i < na; ++i) mod_rows[nv + i] = 5; // timestep[1], AUDIO_TAG=2

    Tensor q_pos = chunk_positions.backend() == Backend::CUDA ? chunk_positions : chunk_positions.to_cuda();
    Tensor k_pos({lp + lq, 3}, DataType::FP32, Backend::CUDA);
    if (lp > 0) {
        Tensor p_gpu = prefix_positions.backend() == Backend::CUDA ? prefix_positions : prefix_positions.to_cuda();
        check_copy(k_pos.data(), p_gpu.data(), p_gpu.size_bytes());
    }
    check_copy(static_cast<float*>(k_pos.data()) + lp * 3, q_pos.data(), q_pos.size_bytes());

    const auto& adaln = get_or_build_kv_adaln(timesteps);
    Tensor empty_features;
    auto indices = index_tensor(mod_rows);
    uint64_t prefix_pos_hash = 14695981039346656037ULL;
    if (lp > 0 && prefix_positions.backend() == Backend::CPU) {
        const auto* bytes = static_cast<const uint8_t*>(prefix_positions.data());
        const size_t nbytes = prefix_positions.size_bytes();
        const size_t n64 = nbytes / 8;
        const auto* p64 = reinterpret_cast<const uint64_t*>(bytes);
        for (size_t i = 0; i < n64; ++i) {
            prefix_pos_hash ^= p64[i];
            prefix_pos_hash *= 1099511628211ULL;
        }
        for (size_t i = n64 * 8; i < nbytes; ++i) {
            prefix_pos_hash ^= bytes[i];
            prefix_pos_hash *= 1099511628211ULL;
        }
    }
    const bool use_persist_roped = persist_roped || (entry_key == "chunk_0");
    for (int index = 0; index < 50; ++index) {
        hidden = block_kv_with_features(hidden, index, empty_features, indices, q_pos, k_pos,
                                        cache, entry_key, prefix_keys, persist,
                                        use_persist_roped, /*skip_post_kv=*/(clean_only && persist && index == 49),
                                        &adaln.block_mods[index], prefix_pos_hash);
    }

    Prediction out;
    if (clean_only) return out;

    if (capture_dwd_) {
        if (!has_dwd_head()) throw std::logic_error("DWD capture requires its adapter");
        dwd_hidden_ = hidden.slice_first_dim(0, nv).to_cpu();
        dwd_time_ = time_features({video_t}).to_cpu();
    }

    const Tensor& final_mods = adaln.final_mods;
    std::vector<int> video_final_rows(nv, 0), audio_final_rows(na, 1);
    auto video_hidden = normalized(copy_rows(hidden, 0, nv), "final_layer.norm");
    auto audio_hidden = normalized(copy_rows(hidden, nv, na), "final_layer.norm");
    hidden = Tensor();
    video_hidden = cuda::h3_modulate(video_hidden, final_mods, index_tensor(video_final_rows), 0, 2);
    audio_hidden = cuda::h3_modulate(audio_hidden, final_mods, index_tensor(audio_final_rows), 0, 2);
    out.video = cuda::h3_unpatchify(project(video_hidden, "final_layer.video_out"), frames, height, width);
    out.audio = project(audio_hidden, "final_layer.audio_out").reshape({2, chunk_audio.size(1), 32});
    return out;
}
}
