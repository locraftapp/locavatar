#include "tensor.h"
#include "hip/hip_compat.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3 {

namespace {

constexpr size_t kAlignBytes = 256;
constexpr size_t kDefaultMaxCacheBytes = size_t{2} << 30; // 2 GiB bounded transient cache

size_t size_class(size_t n) {
    if (n == 0) return kAlignBytes;
    if (n <= 4096) return 4096;
    if (n <= 65536) {
        size_t p = 4096;
        while (p < n) p <<= 1;
        return p;
    }
    size_t p = 65536;
    while ((p << 1) < n) p <<= 1;
    const size_t step = p >> 2;
    return ((n + step - 1) / step) * step;
}

size_t compute_wddm_limit() {
    if (const char* env = std::getenv("LOCAVATAR_GPU_MEM_LIMIT_GB"); env && *env) {
        double gb = std::atof(env);
        if (gb > 4.0) return static_cast<size_t>(gb * double(size_t{1} << 30));
    }
    constexpr size_t kWddmSafeCap = size_t{29} << 30; // 29 GiB safe WDDM ceiling on Radeon 8060S
#ifdef _WIN32
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem) && mem.ullTotalPhys > (size_t{4} << 30)) {
        size_t half_ram = static_cast<size_t>(mem.ullTotalPhys / 2) - (size_t{1} << 30);
        return std::min(kWddmSafeCap, half_ram);
    }
#endif
    return kWddmSafeCap;
}

#ifdef _WIN32
struct DxgiMonitor {
    std::mutex mu;
    bool inited = false;
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
    size_t peak_bytes = 0;

    void ensure_locked() {
        if (inited) return;
        inited = true;
        Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return;
        Microsoft::WRL::ComPtr<IDXGIAdapter1> cand;
        for (UINT i = 0; factory->EnumAdapters1(i, &cand) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(cand->GetDesc1(&desc))) {
                if (desc.VendorId == 0x1002u) { // AMD
                    cand.As(&adapter);
                    break;
                }
            }
            cand.Reset();
        }
        if (!adapter) {
            Microsoft::WRL::ComPtr<IDXGIAdapter1> first;
            if (SUCCEEDED(factory->EnumAdapters1(0, &first))) first.As(&adapter);
        }
    }

    size_t query() {
        std::lock_guard<std::mutex> lock(mu);
        ensure_locked();
        if (!adapter) return 0;
        DXGI_QUERY_VIDEO_MEMORY_INFO local_info{}, nonlocal_info{};
        size_t total = 0;
        if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local_info)))
            total += static_cast<size_t>(local_info.CurrentUsage);
        if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal_info)))
            total += static_cast<size_t>(nonlocal_info.CurrentUsage);
        if (total > peak_bytes) peak_bytes = total;
        return total;
    }

    size_t peak() {
        query();
        std::lock_guard<std::mutex> lock(mu);
        return peak_bytes;
    }

    void reset_peak() {
        size_t cur = query();
        std::lock_guard<std::mutex> lock(mu);
        peak_bytes = cur;
    }
};

DxgiMonitor& dxgi_monitor() {
    static DxgiMonitor* m = new DxgiMonitor();
    return *m;
}
#endif

struct HipPoolState {
    std::mutex mu;
    std::multimap<size_t, void*> free_blocks;
    size_t live_bytes = 0;
    size_t cached_bytes = 0;
    size_t peak_bytes = 0;
    size_t max_cache_bytes = kDefaultMaxCacheBytes;
    size_t limit_bytes = compute_wddm_limit();

    void flush_cache_locked() {
        for (auto& [sz, ptr] : free_blocks) {
            if (ptr) (void)hipFree(ptr);
        }
        free_blocks.clear();
        cached_bytes = 0;
    }

    void* acquire(size_t requested_bytes) {
        const size_t bucket = size_class(requested_bytes);
        std::lock_guard<std::mutex> lock(mu);
        // Exact bucket hit first
        auto it = free_blocks.find(bucket);
        if (it != free_blocks.end()) {
            void* ptr = it->second;
            free_blocks.erase(it);
            cached_bytes -= bucket;
            live_bytes += bucket;
            if (live_bytes > peak_bytes) peak_bytes = live_bytes;
            return ptr;
        }
        // Reclaim cached blocks if approaching limit
        if (live_bytes + cached_bytes + bucket > limit_bytes && !free_blocks.empty()) {
            flush_cache_locked();
        }
        if (live_bytes + bucket > limit_bytes) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "GPU memory budget exceeded (requested %.1f MiB, live %.2f GiB, limit %.2f GiB WDDM cap)",
                double(bucket) / (1024.0 * 1024.0),
                double(live_bytes) / double(size_t{1} << 30),
                double(limit_bytes) / double(size_t{1} << 30));
            throw std::runtime_error(buf);
        }
        void* ptr = nullptr;
        hipError_t err = hipMalloc(&ptr, bucket);
        if (err != hipSuccess && !free_blocks.empty()) {
            flush_cache_locked();
            err = hipMalloc(&ptr, bucket);
        }
        if (err != hipSuccess) {
            throw std::runtime_error("HIP memory allocation failed (" + std::to_string(bucket) +
                                     " B): " + hipGetErrorString(err));
        }
        live_bytes += bucket;
        if (live_bytes > peak_bytes) peak_bytes = live_bytes;
        return ptr;
    }

    void release(void* ptr, size_t requested_bytes) {
        if (!ptr) return;
        const size_t bucket = size_class(requested_bytes);
        std::lock_guard<std::mutex> lock(mu);
        if (live_bytes >= bucket) live_bytes -= bucket;
        else live_bytes = 0;
        // Cache blocks up to 512 MiB within max_cache_bytes; huge allocations return immediately
        constexpr size_t kMaxCachedBlock = size_t{512} << 20;
        if (max_cache_bytes > 0 && bucket <= kMaxCachedBlock &&
            cached_bytes + bucket <= max_cache_bytes &&
            live_bytes + cached_bytes + bucket <= limit_bytes) {
            free_blocks.emplace(bucket, ptr);
            cached_bytes += bucket;
            return;
        }
        (void)hipFree(ptr);
    }
};

HipPoolState& hip_pool() {
    static HipPoolState* pool = new HipPoolState();
    return *pool;
}

thread_local CudaWeightSet* weight_set = nullptr;

struct ThreadHipBlas {
    hipblasHandle_t handle = nullptr;
    ThreadHipBlas() {
        if (hipblasCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("hipBLAS create failed");
        }
    }
    ~ThreadHipBlas() {
        // Avoid tearing down during static process exit after HIP DLL unload.
    }
};

} // namespace

hipblasHandle_t h3_get_hipblas_handle() {
    static thread_local ThreadHipBlas blas;
    return blas.handle;
}

void h3_gpu_mem_get_info(size_t* free_bytes, size_t* total_bytes) {
    auto& pool = hip_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    const size_t limit = pool.limit_bytes;
    const size_t used = pool.live_bytes;
    if (total_bytes) *total_bytes = limit;
    if (free_bytes) *free_bytes = (limit > used) ? (limit - used) : 0;
}

size_t h3_gpu_live_bytes() {
    auto& pool = hip_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    return pool.live_bytes;
}

size_t h3_gpu_peak_bytes() {
    auto& pool = hip_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    return pool.peak_bytes;
}

void h3_gpu_reset_peak_bytes() {
    auto& pool = hip_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    pool.peak_bytes = pool.live_bytes;
}

size_t h3_dxgi_gpu_usage_bytes() {
#ifdef _WIN32
    return dxgi_monitor().query();
#else
    return h3_gpu_live_bytes();
#endif
}

size_t h3_dxgi_gpu_peak_bytes() {
#ifdef _WIN32
    return dxgi_monitor().peak();
#else
    return h3_gpu_peak_bytes();
#endif
}

void h3_dxgi_reset_peak_bytes() {
#ifdef _WIN32
    dxgi_monitor().reset_peak();
#endif
}

void h3_gpu_trim_cache() {
    auto& pool = hip_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    pool.flush_cache_locked();
}

CudaWeightSet::CudaWeightSet() {
    if (weight_set) throw std::logic_error("Nested GPU weight allocation");
    weight_set = this;
}

CudaWeightSet::~CudaWeightSet() {
    if (weight_set == this) weight_set = nullptr;
}

void CudaWeightSet::track(const std::shared_ptr<void>& pointer, size_t bytes) {
    weights_.emplace_back(pointer, bytes);
}

void CudaWeightSet::finish_allocation() {
    if (weight_set != this) throw std::logic_error("GPU weight allocation already finished");
    weight_set = nullptr;
    weights_.erase(std::remove_if(weights_.begin(), weights_.end(), [](const auto& item) {
        return item.first.expired();
    }), weights_.end());
}

void CudaWeightSet::prefetch(int /*device*/) const {
    // On unified APU / HIP device allocations, weights are already resident on GPU.
    (void)hipStreamSynchronize(nullptr);
}

void configure_cuda_memory_pool(size_t release_threshold_bytes) {
    auto& pool = hip_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    if (release_threshold_bytes > 0) {
        pool.max_cache_bytes = std::max(release_threshold_bytes, size_t{512} << 20);
    }
}

void configure_cuda_tensor_cache(size_t cache_bytes) {
    auto& pool = hip_pool();
    std::lock_guard<std::mutex> lock(pool.mu);
    pool.flush_cache_locked();
    pool.max_cache_bytes = cache_bytes > 0 ? cache_bytes : kDefaultMaxCacheBytes;
}

void release_cuda_tensor_cache() {
    h3_gpu_trim_cache();
}

float fp8_e4m3_to_float(uint8_t value) {
    const int sign = value >> 7;
    const int exponent = (value >> 3) & 0x0f;
    const int mantissa = value & 0x07;
    if (exponent == 0) {
        const float subnormal = std::ldexp(static_cast<float>(mantissa) / 8.0f, -6);
        return sign ? -subnormal : subnormal;
    }
    if (exponent == 0x0f && mantissa == 0x07) return std::numeric_limits<float>::quiet_NaN();
    const float decoded = std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
    return sign ? -decoded : decoded;
}

float fp8_e5m2_to_float(uint8_t value) {
    const int sign = value >> 7;
    const int exponent = (value >> 2) & 0x1f;
    const int mantissa = value & 0x03;
    if (exponent == 0) {
        const float subnormal = std::ldexp(static_cast<float>(mantissa) / 4.0f, -14);
        return sign ? -subnormal : subnormal;
    }
    if (exponent == 0x1f) return mantissa ? std::numeric_limits<float>::quiet_NaN() : (sign ? -INFINITY : INFINITY);
    const float decoded = std::ldexp(1.0f + static_cast<float>(mantissa) / 4.0f, exponent - 15);
    return sign ? -decoded : decoded;
}

float bf16_to_float(uint16_t value) {
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float fp16_to_float(uint16_t value) {
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000) << 16;
    uint32_t exponent = (value >> 10) & 0x1f;
    uint32_t mantissa = value & 0x03ff;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x0400) == 0) { mantissa <<= 1; ++shift; }
            mantissa &= 0x03ff;
            bits = sign | (static_cast<uint32_t>(127 - 14 - shift) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1f) {
        bits = sign | 0x7f800000 | (mantissa << 13);
    } else {
        bits = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

std::vector<int64_t> Tensor::calculate_strides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size());
    int64_t stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

Tensor::Tensor(const std::vector<int64_t>& shape, DataType dtype, Backend backend)
    : shape_(shape),
      strides_(calculate_strides(shape)),
      dtype_(dtype),
      backend_(backend),
      contiguous_(true) {
    allocate_memory();
}

Tensor::~Tensor() = default;

int64_t Tensor::size(int dim) const {
    if (dim < 0) dim += static_cast<int>(shape_.size());
    if (dim < 0 || dim >= static_cast<int>(shape_.size())) {
        throw std::out_of_range("Dimension out of range");
    }
    return shape_[dim];
}

int64_t Tensor::numel() const {
    return std::accumulate(shape_.begin(), shape_.end(),
                          int64_t(1), std::multiplies<int64_t>());
}

int64_t Tensor::stride(int dim) const {
    if (dim < 0) dim += static_cast<int>(strides_.size());
    if (dim < 0 || dim >= static_cast<int>(strides_.size())) {
        throw std::out_of_range("Dimension out of range");
    }
    return strides_[dim];
}

size_t Tensor::size_bytes() const {
    size_t element_size = 0;
    switch (dtype_) {
        case DataType::FP32: element_size = 4; break;
        case DataType::FP16: element_size = 2; break;
        case DataType::BF16: element_size = 2; break;
        case DataType::INT8: element_size = 1; break;
        case DataType::INT4: element_size = 1; break;
        case DataType::UINT8: element_size = 1; break;
        case DataType::FP8_E4M3: element_size = 1; break;
        case DataType::FP8_E5M2: element_size = 1; break;
    }
    return static_cast<size_t>(numel()) * element_size;
}

void Tensor::allocate_memory() {
    size_t bytes = size_bytes();

    if (backend_ == Backend::CUDA) {
        void* ptr = hip_pool().acquire(bytes);
        data_ = std::shared_ptr<void>(ptr, [bytes](void* p) {
            hip_pool().release(p, bytes);
        });
        if (weight_set && bytes >= 64 * 1024) {
            weight_set->track(data_, bytes);
        }
    } else if (pinned_host_) {
        void* ptr = nullptr;
        hipError_t err = hipHostMalloc(&ptr, bytes > 0 ? bytes : 16, hipHostMallocPortable);
        if (err != hipSuccess) {
            ptr = std::malloc(bytes > 0 ? bytes : 16);
            if (!ptr) throw std::bad_alloc();
            data_ = std::shared_ptr<void>(ptr, std::free);
        } else {
            data_ = std::shared_ptr<void>(ptr, [](void* p) { (void)hipHostFree(p); });
        }
    } else {
        void* ptr = std::malloc(bytes > 0 ? bytes : 16);
        if (!ptr) throw std::bad_alloc();
        data_ = std::shared_ptr<void>(ptr, std::free);
    }
}

bool Tensor::is_contiguous() const {
    return contiguous_;
}

Tensor Tensor::pinned_host_copy() const {
    if (backend_ != Backend::CPU) throw std::invalid_argument("pinned_host_copy requires a CPU tensor");
    Tensor result;
    result.shape_ = shape_;
    result.strides_ = strides_;
    result.dtype_ = dtype_;
    result.backend_ = Backend::CPU;
    result.pinned_host_ = true;
    result.contiguous_ = contiguous_;
    result.allocate_memory();
    std::memcpy(result.data(), data(), size_bytes());
    return result;
}

Tensor Tensor::reshape(const std::vector<int64_t>& shape) const {
    if (!data_ || !contiguous_) throw std::invalid_argument("reshape requires allocated contiguous tensor");
    int64_t count = 1;
    for (int64_t dim : shape) {
        if (dim < 0 || (dim && count > std::numeric_limits<int64_t>::max() / dim))
            throw std::invalid_argument("Invalid reshape dimension");
        count *= dim;
    }
    if (count != numel()) throw std::invalid_argument("reshape changes tensor element count");
    Tensor result = *this;
    result.shape_ = shape;
    result.strides_ = calculate_strides(shape);
    return result;
}

Tensor Tensor::view(const std::vector<int64_t>& shape) const { return reshape(shape); }

Tensor Tensor::slice_first_dim(int64_t start, int64_t count) const {
    if (!data_ || !contiguous_ || shape_.empty() || start < 0 || count <= 0 ||
        start > shape_[0] || count > shape_[0] - start)
        throw std::invalid_argument("Invalid contiguous first-dimension slice");
    Tensor result = *this;
    result.shape_[0] = count;
    const size_t offset = static_cast<size_t>(start) * (size_bytes() / static_cast<size_t>(shape_[0]));
    result.data_ = std::shared_ptr<void>(data_, static_cast<std::byte*>(data_.get()) + offset);
    return result;
}

Tensor Tensor::to_cuda() const {
    if (backend_ == Backend::CUDA) return *this;
    Tensor result(shape_, dtype_, Backend::CUDA);
    if (size_bytes() > 0) {
        hipError_t err = hipMemcpy(result.data(), data(), size_bytes(), hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("HIP H2D copy failed: ") + hipGetErrorString(err));
        }
    }
    return result;
}

Tensor Tensor::to_cuda_async(void* stream_handle) const {
    if (backend_ == Backend::CUDA) return *this;
    Tensor result(shape_, dtype_, Backend::CUDA);
    if (size_bytes() > 0) {
        auto stream = static_cast<hipStream_t>(stream_handle);
        hipError_t err = hipMemcpyAsync(result.data(), data(), size_bytes(), hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("HIP async H2D copy failed: ") + hipGetErrorString(err));
        }
    }
    return result;
}

Tensor Tensor::to_cpu() const {
    if (backend_ == Backend::CPU) return *this;
    Tensor result(shape_, dtype_, Backend::CPU);
    if (size_bytes() > 0) {
        hipError_t err = hipMemcpy(result.data(), data(), size_bytes(), hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            throw std::runtime_error(std::string("HIP D2H copy failed: ") + hipGetErrorString(err));
        }
    }
    return result;
}

Tensor Tensor::to(Backend backend) const {
    return backend == Backend::CUDA ? to_cuda() : to_cpu();
}

Tensor zeros(const std::vector<int64_t>& shape, DataType dtype, Backend backend) {
    Tensor t(shape, dtype, backend);
    size_t bytes = t.size_bytes();
    if (bytes > 0) {
        if (backend == Backend::CUDA) {
            (void)hipMemset(t.data(), 0, bytes);
        } else {
            std::memset(t.data(), 0, bytes);
        }
    }
    return t;
}

Tensor ones(const std::vector<int64_t>& shape, DataType dtype, Backend backend) {
    if (dtype != DataType::FP32) throw std::invalid_argument("ones currently supports FP32 only");
    Tensor t(shape, dtype, Backend::CPU);
    std::fill_n(static_cast<float*>(t.data()), t.numel(), 1.f);
    return backend == Backend::CUDA ? t.to_cuda() : t;
}

} // namespace h3
