#include "h3_text_encoder.h"
#include "core/ops.h"
#include "cuda/h3_kernels.h"
#include "cuda/h3_nvfp4_gemm.h"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <cuda_runtime.h>
#include <cstdlib>
#include <future>
#include <chrono>

namespace h3 {
H3TextEncoder::H3TextEncoder(const std::string& path) {
    if (!weights_.load(path) || weights_.tensor_shape("model.embed_tokens.weight") != std::vector<int64_t>{151936, 5120})
        throw std::runtime_error("Expected H3 pruned Qwen3-VL-32B convrot text encoder");
    const auto q_shape = weights_.tensor_shape("model.layers.49.self_attn.q_proj.weight");
    const bool ok_i8 = (q_shape == std::vector<int64_t>{8192, 5120});
    const bool ok_fp4 = (q_shape == std::vector<int64_t>{8192, 2560});
    if (!ok_i8 && !ok_fp4)
        throw std::runtime_error("Expected H3 pruned Qwen3-VL-32B INT8 or NVFP4 convrot text encoder");
}
void H3TextEncoder::set_weight_loading(const std::string& mode) {
    if (mode == "mmap") weights_.enable_mmap_cuda();
    else if (mode != "read") throw std::invalid_argument("Qwen loading requires read or mmap");
    mmap_weight_loading_ = mode == "mmap";
}
void H3TextEncoder::finish_prefault(std::future<uint64_t>& pending, bool ready_only) {
    if (!pending.valid()) return;
    if (ready_only && pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        ++qwen_ready_stats_.not_ready;
        qwen_ready_stats_.pending = true;
        return;
    }
    qwen_ready_stats_.pending = false;
    prefault_checksum_ ^= pending.get(); // ready worker errors propagate
    if (ready_only) ++qwen_ready_stats_.retired;
    else ++qwen_ready_stats_.forced;
}
Tensor H3TextEncoder::project(const Tensor& x, const std::string& prefix) {
    auto config = weights_.get_tensor(prefix + ".comfy_quant");
    const auto quant = nlohmann::json::parse(static_cast<const char*>(config.data()), static_cast<const char*>(config.data()) + config.size_bytes());
    const std::string fmt = quant.value("format", "");
    if (!quant.value("convrot", false) || quant.value("convrot_groupsize", 0) != 256)
        throw std::runtime_error("Unsupported Qwen projection quantization (requires convrot_groupsize=256)");
    if (fmt == "nvfp4") {
        auto s2_t = weights_.get_tensor(prefix + ".weight_scale_2");
        const float s2 = static_cast<const float*>(s2_t.data())[0];
        return cuda::h3_convrot_linear_nvfp4_int8_tc(
            x,
            weights_.get_tensor_cuda(prefix + ".weight"),
            weights_.get_tensor_cuda(prefix + ".weight_scale"),
            s2,
            Tensor());
    }
    if (fmt != "int8_tensorwise")
        throw std::runtime_error("Unsupported Qwen projection quantization format: " + fmt);
    return cuda::convrot_linear(x, weights_.get_tensor_cuda(prefix + ".weight"), weights_.get_tensor_as_float(prefix + ".weight_scale").to_cuda());
}
Tensor H3TextEncoder::norm(const Tensor& x, const std::string& prefix) {
    return cuda::h3_rms_norm(x, weights_.get_tensor_as_float(prefix + ".weight").to_cuda(), 1e-6f);
}
Tensor H3TextEncoder::encode(const std::vector<int>& ids, const Progress& progress,const std::vector<VisualInput>& images,const Tensor* positions) {
    if (ids.empty() || ids.size() > 4096) throw std::invalid_argument("Text must contain 1..4096 tokens");
    const char* flag = std::getenv("H3_QWEN_PREFAULT_MIB");
    const bool prefault = mmap_weight_loading_ && flag && std::string(flag) == "512";
    const char* ready_flag = std::getenv("H3_QWEN_PREFAULT_READY");
    if (ready_flag && std::string(ready_flag) != "0" && std::string(ready_flag) != "1")
        throw std::invalid_argument("H3_QWEN_PREFAULT_READY requires 0 or 1");
    const bool ready_only = ready_flag && std::string(ready_flag) == "1";
    if (ready_only && !prefault)
        throw std::invalid_argument("Qwen ready-only requires mmap and H3_QWEN_PREFAULT_MIB=512");
    qwen_ready_stats_.enabled = ready_only;
    // A local async future retires its worker even when a projection/progress
    // callback throws. Views own immutable mappings; the worker never touches
    // loader metadata or CUDA. Normal consumers collect errors through get().
    std::future<uint64_t> pending_pages;
    auto collect_pages = [&](bool consumer = false) { finish_prefault(pending_pages, consumer && ready_only); };
    auto prepare_next_layer = [&](int layer) {
        if (!prefault || layer >= 49 || pending_pages.valid()) return;
        std::vector<SafetensorsLoader::MappedPages> views;
        size_t remaining = size_t(512) << 20;
        const std::string next = "model.layers." + std::to_string(layer + 1) + ".";
        for (const char* name : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                 "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
            auto view = weights_.mapped_tensor_pages(next + name + ".weight", remaining);
            if (!view.page_bytes()) continue;
            remaining -= view.page_bytes();
            views.push_back(std::move(view));
        }
        if (views.empty()) return;
        prefault_bytes_ += (size_t(512) << 20) - remaining;
        ++prefault_jobs_;
        qwen_ready_stats_.pending = true;
        pending_pages = std::async(std::launch::async, [views = std::move(views)]() {
            uint64_t checksum = 0;
            for (const auto& view : views) checksum ^= view.prefault();
            return checksum;
        });
    };
    try {
    auto embedding = weights_.get_rows("model.embed_tokens.weight", ids);
    if (embedding.dtype() != DataType::BF16) throw std::runtime_error("Expected BF16 token embedding table");
    Tensor hidden(embedding.shape(), DataType::FP32, Backend::CPU);
    for (int64_t i = 0; i < hidden.numel(); ++i) static_cast<float*>(hidden.data())[i] = bf16_to_float(static_cast<const uint16_t*>(embedding.data())[i]);
    embedding = Tensor();
    hidden = hidden.to_cuda();
    for(const auto& image:images) {
        if(image.start<0||image.embeddings.ndim()!=2||image.embeddings.size(1)!=5120||image.start+image.embeddings.size(0)>int64_t(ids.size())||image.deepstack.size()!=3)
            throw std::invalid_argument("Invalid visual embedding span");
        auto status=cudaMemcpy(static_cast<float*>(hidden.data())+image.start*5120,image.embeddings.data(),image.embeddings.size_bytes(),cudaMemcpyDeviceToDevice);
        if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
    }
    for (int i = 0; i < 50; ++i) {
        collect_pages(true);
        prepare_next_layer(i);
        const std::string prefix = "model.layers." + std::to_string(i);
        auto normalized = norm(hidden, prefix + ".input_layernorm");
        auto q = project(normalized, prefix + ".self_attn.q_proj");
        auto k = project(normalized, prefix + ".self_attn.k_proj");
        auto v = project(normalized, prefix + ".self_attn.v_proj");
        normalized = Tensor();
        auto attended = cuda::qwen_attention(q, k, v,
            weights_.get_tensor_as_float(prefix + ".self_attn.q_norm.weight").to_cuda(),
            weights_.get_tensor_as_float(prefix + ".self_attn.k_norm.weight").to_cuda(),positions);
        q = Tensor(); k = Tensor(); v = Tensor();
        hidden = ops::add(hidden, project(attended, prefix + ".self_attn.o_proj"));
        attended = Tensor();
        normalized = norm(hidden, prefix + ".post_attention_layernorm");
        auto gate = project(normalized, prefix + ".mlp.gate_proj");
        auto up = project(normalized, prefix + ".mlp.up_proj");
        // Pack gate-first SwiGLU without a host activation round trip.
        Tensor fused({gate.size(0), gate.size(1) * 2}, DataType::FP32, Backend::CUDA);
        const size_t row_bytes = gate.size(1) * sizeof(float);
        for (int row = 0; row < gate.size(0); ++row) {
            if (cudaMemcpy(static_cast<float*>(fused.data()) + row * gate.size(1) * 2, static_cast<const float*>(gate.data()) + row * gate.size(1), row_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess ||
                cudaMemcpy(static_cast<float*>(fused.data()) + (row * 2 + 1) * gate.size(1), static_cast<const float*>(up.data()) + row * gate.size(1), row_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess)
                throw std::runtime_error("Qwen SwiGLU packing failed");
        }
        gate = Tensor(); up = Tensor(); normalized = Tensor();
        auto activated = cuda::h3_swiglu(fused);
        fused = Tensor();
        hidden = ops::add(hidden, project(activated, prefix + ".mlp.down_proj"));
        if(i<3)for(const auto& image:images) {
            const auto& feature=image.deepstack[i];
            if(feature.shape()!=image.embeddings.shape())throw std::invalid_argument("DeepStack shape mismatch");
            Tensor part(feature.shape(),DataType::FP32,Backend::CUDA);
            auto* dst=static_cast<float*>(hidden.data())+image.start*5120;
            if(cudaMemcpy(part.data(),dst,part.size_bytes(),cudaMemcpyDeviceToDevice)!=cudaSuccess)throw std::runtime_error("DeepStack read failed");
            part=ops::add(part,feature);
            if(cudaMemcpy(dst,part.data(),part.size_bytes(),cudaMemcpyDeviceToDevice)!=cudaSuccess)throw std::runtime_error("DeepStack write failed");
        }
        if (progress) progress(i, hidden);
    }
    collect_pages();
    return hidden;
    } catch (...) {
        // Keep immutable mapping owners alive until the sole worker finishes.
        // Preserve the original projection/callback error while unwinding.
        if (pending_pages.valid()) pending_pages.wait();
        qwen_ready_stats_.pending = false;
        throw;
    }
}
}
