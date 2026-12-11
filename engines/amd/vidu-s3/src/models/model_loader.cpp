#include "models/model_loader.h"
#include "core/hip_runtime_ctx.h"

#include <windows.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace h3 {
namespace {

DataType parse_dtype(const std::string& s) {
    if (s == "F32") return DataType::FP32;
    if (s == "F16") return DataType::FP16;
    if (s == "BF16") return DataType::BF16;
    if (s == "I8") return DataType::INT8;
    if (s == "U8") return DataType::UINT8;
    if (s == "I16") return DataType::INT16;
    if (s == "I32") return DataType::INT32;
    if (s == "I64") return DataType::INT64;
    if (s == "BOOL") return DataType::BOOL;
    throw std::runtime_error("Unsupported Safetensors dtype: " + s);
}

constexpr size_t kStagingSlotBytes  = size_t{32} << 20; // 2 x 32 MiB double-buffered pinned staging
constexpr size_t kWeightSlabBytes   = size_t{512} << 20; // 512 MiB reusable weight arena slab

size_t align_256(size_t n) {
    return (n + 255u) & ~size_t{255u};
}

} // namespace

struct SafetensorsLoader::FileImpl {
    HANDLE handle = INVALID_HANDLE_VALUE;
    uint64_t file_size = 0;
    uint64_t total_tensor_bytes = 0;
    std::shared_ptr<void> cur_slab;
    size_t slab_cap = 0;
    size_t slab_off = 0;
    hipEvent_t slot_ev[2] = {nullptr, nullptr};
    bool slot_busy[2] = {false, false};
    int cur_slot = 0;

    ~FileImpl() {
        for (int i = 0; i < 2; ++i) {
            if (slot_ev[i]) {
                if (slot_busy[i]) (void)hipEventSynchronize(slot_ev[i]);
                (void)hipEventDestroy(slot_ev[i]);
            }
        }
        if (handle != INVALID_HANDLE_VALUE && handle != nullptr) {
            CloseHandle(handle);
        }
    }

    bool open(const std::filesystem::path& path) {
        handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (handle == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(handle, &sz) || sz.QuadPart < 8) {
            CloseHandle(handle);
            handle = INVALID_HANDLE_VALUE;
            return false;
        }
        file_size = static_cast<uint64_t>(sz.QuadPart);
        return true;
    }

    void read_at(uint64_t offset, void* dst, size_t len) const {
        if (offset > file_size || len > file_size - offset) {
            throw std::runtime_error("Safetensors read out of bounds");
        }
        auto* out = static_cast<char*>(dst);
        while (len > 0) {
            const DWORD req = static_cast<DWORD>(std::min<size_t>(len, size_t{1} << 30));
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(offset & 0xffffffffu);
            ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
            DWORD got = 0;
            if (!ReadFile(handle, out, req, &got, &ov) || got == 0) {
                throw std::runtime_error("Safetensors ReadFile failed (err=" + std::to_string(GetLastError()) + ")");
            }
            out += got;
            offset += got;
            len -= got;
        }
    }
};

SafetensorsLoader::SafetensorsLoader() = default;
SafetensorsLoader::~SafetensorsLoader() = default;

bool SafetensorsLoader::load(const std::filesystem::path& path) {
    tensors_.clear();
    data_start_ = 0;
    impl_ = std::make_unique<FileImpl>();
    if (!impl_->open(path)) {
        impl_.reset();
        return false;
    }
    uint8_t len_bytes[8]{};
    impl_->read_at(0, len_bytes, 8);
    uint64_t header_len = 0;
    for (int i = 0; i < 8; ++i) header_len |= uint64_t(len_bytes[i]) << (8 * i);
    if (header_len == 0 || header_len > 100000000ULL || header_len > impl_->file_size - 8) {
        impl_.reset();
        return false;
    }
    data_start_ = 8 + header_len;
    std::string raw(static_cast<size_t>(header_len), '\0');
    impl_->read_at(8, raw.data(), raw.size());
    const auto header = nlohmann::json::parse(raw);
    if (!header.is_object()) {
        impl_.reset();
        return false;
    }
    for (const auto& [name, desc] : header.items()) {
        if (name == "__metadata__") continue;
        TensorDescriptor td;
        td.dtype = parse_dtype(desc.at("dtype").get<std::string>());
        const auto& shape_arr = desc.at("shape");
        td.shape.reserve(shape_arr.size());
        for (const auto& d : shape_arr) td.shape.push_back(d.get<int64_t>());
        const auto& offsets = desc.at("data_offsets");
        uint64_t begin = offsets.at(0).get<uint64_t>();
        uint64_t end = offsets.at(1).get<uint64_t>();
        if (end < begin || data_start_ + end > impl_->file_size) {
            throw std::runtime_error("Invalid safetensors offsets for " + name);
        }
        td.offset = begin;
        td.length = end - begin;
        impl_->total_tensor_bytes += align_256(static_cast<size_t>(td.length));
        tensors_.emplace(name, std::move(td));
    }
    return true;
}

bool SafetensorsLoader::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

DataType SafetensorsLoader::tensor_dtype(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing tensor: " + name);
    return it->second.dtype;
}

const std::vector<int64_t>& SafetensorsLoader::tensor_shape(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing tensor: " + name);
    return it->second.shape;
}

std::vector<std::string> SafetensorsLoader::list_tensors() const {
    std::vector<std::string> keys;
    keys.reserve(tensors_.size());
    for (const auto& [k, _] : tensors_) keys.push_back(k);
    return keys;
}

Tensor SafetensorsLoader::get_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing tensor: " + name);
    const auto& td = it->second;
    Tensor t(td.shape, td.dtype, Backend::CPU);
    if (td.length > 0) {
        if (t.size_bytes() != td.length) throw std::runtime_error("Tensor byte length mismatch: " + name);
        impl_->read_at(data_start_ + td.offset, t.data(), td.length);
    }
    return t;
}

Tensor SafetensorsLoader::get_tensor_hip(const std::string& name, bool transient) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("Missing tensor: " + name);
    const auto& td = it->second;
    if (td.length == 0) return Tensor(td.shape, td.dtype, Backend::HIP);
    Tensor t;
    if (transient) {
        t = Tensor(td.shape, td.dtype, Backend::HIP);
    } else {
        const size_t aligned = align_256(static_cast<size_t>(td.length));
        if (!impl_->cur_slab || impl_->slab_off + aligned > impl_->slab_cap) {
            size_t req = kWeightSlabBytes;
            if (impl_->total_tensor_bytes < (size_t{256} << 20)) {
                // Small checkpoint (e.g., VAE / DAC / NanoVSR): pack into one single exact-fit slab.
                req = std::max(aligned, static_cast<size_t>(impl_->total_tensor_bytes) + 4096u);
            } else if (aligned > req) {
                req = aligned;
            }
            impl_->cur_slab = gpu_acquire_slab(req);
            impl_->slab_cap = req;
            impl_->slab_off = 0;
        }
        void* sub_ptr = static_cast<char*>(impl_->cur_slab.get()) + impl_->slab_off;
        impl_->slab_off += aligned;
        t = Tensor::from_storage(impl_->cur_slab, sub_ptr, td.shape, td.dtype, Backend::HIP);
    }
    if (t.size_bytes() != td.length) throw std::runtime_error("Tensor byte length mismatch: " + name);

    // Double-buffered pinned staging + async H2D so ReadFile overlaps with GPU DMA.
    char* staging_base = static_cast<char*>(host_pinned_staging(kStagingSlotBytes * 2));
    for (int i = 0; i < 2; ++i) {
        if (!impl_->slot_ev[i]) {
            hip_check(hipEventCreateWithFlags(&impl_->slot_ev[i], hipEventDisableTiming), "hipEventCreate");
        }
    }
    uint64_t file_off = data_start_ + td.offset;
    auto* dst = static_cast<char*>(t.data());
    uint64_t remaining = td.length;
    while (remaining > 0) {
        const int slot = impl_->cur_slot;
        impl_->cur_slot ^= 1;
        if (impl_->slot_busy[slot]) {
            hip_check(hipEventSynchronize(impl_->slot_ev[slot]), "SafetensorsLoader wait slot");
            impl_->slot_busy[slot] = false;
        }
        const size_t step = static_cast<size_t>(std::min<uint64_t>(remaining, kStagingSlotBytes));
        char* buf = staging_base + size_t(slot) * kStagingSlotBytes;
        impl_->read_at(file_off, buf, step);
        hip_check(hipMemcpyAsync(dst, buf, step, hipMemcpyHostToDevice, nullptr), "SafetensorsLoader H2D");
        hip_check(hipEventRecord(impl_->slot_ev[slot], nullptr), "SafetensorsLoader record slot");
        impl_->slot_busy[slot] = true;
        file_off += step;
        dst += step;
        remaining -= step;
    }
    return t;
}

} // namespace h3
