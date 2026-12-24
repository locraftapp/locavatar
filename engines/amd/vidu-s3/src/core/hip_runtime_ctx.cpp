#include "core/hip_runtime_ctx.h"

#include <windows.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <vector>

namespace h3 {
namespace {

constexpr size_t kAlignBytes = 256;
constexpr size_t kMaxCacheBytes = size_t{3} << 30; // 3 GiB bounded size-class activation cache

size_t align_up(size_t n) {
    if (n == 0) return kAlignBytes;
    return (n + kAlignBytes - 1) & ~(kAlignBytes - 1);
}

// Round transient activation allocations into ~40 deterministic size classes (1/4-power-of-two
// buckets above 64 KiB) so varying chunk/window sizes reuse cached GPU blocks with ZERO
// Windows WDDM hipMalloc/hipFree stalls.
size_t size_class(size_t n) {
    if (n == 0) return 0;
    if (n <= 4096) return 4096;
    if (n <= 65536) {
        size_t p = 4096;
        while (p < n) p <<= 1;
        return p;
    }
    size_t p = 65536;
    while ((p << 1) < n) p <<= 1;
    const size_t step = p >> 2; // 4 buckets per doubling -> <= 25% internal overhead
    return ((n + step - 1) / step) * step;
}

size_t compute_wddm_limit() {
    if (const char* env = std::getenv("LOCAVATAR_GPU_MEM_LIMIT_GB"); env && *env) {
        double gb = std::atof(env);
        if (gb > 4.0) return static_cast<size_t>(gb * double(size_t{1} << 30));
    }
    // Windows WDDM on AMD Radeon 8060S (gfx1151) silently drops kernels past ~31 GiB
    // per process even though hipMemGetInfo reports higher shared memory.
    constexpr size_t kWddmSafeCap = size_t{29} << 30; // 29 GiB safe hard ceiling
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem) && mem.ullTotalPhys > (size_t{4} << 30)) {
        size_t half_ram = static_cast<size_t>(mem.ullTotalPhys / 2) - (size_t{1} << 30);
        return std::min(kWddmSafeCap, half_ram);
    }
    return kWddmSafeCap;
}

struct AllocatorState {
    std::mutex mu;
    std::multimap<size_t, void*> free_blocks;
    std::multimap<size_t, void*> free_slabs;
    size_t live_bytes = 0;
    size_t cached_bytes = 0;
    size_t slab_cached_bytes = 0;
    size_t peak_bytes = 0;
    size_t limit_bytes = compute_wddm_limit();

    void* unpack_ptr = nullptr;
    size_t unpack_cap = 0;
    void* im2col_ptr = nullptr;
    size_t im2col_cap = 0;

    void* pinned_ptr = nullptr;
    size_t pinned_cap = 0;

    hipblasHandle_t blas = nullptr;

    ~AllocatorState() {
        // Avoid calling HIP runtime teardown during static destruction after DLL unload.
    }

    void flush_cache_locked() {
        for (auto& [sz, ptr] : free_blocks) {
            if (ptr) (void)hipFree(ptr);
        }
        free_blocks.clear();
        cached_bytes = 0;
    }

    void flush_slabs_locked() {
        for (auto& [sz, ptr] : free_slabs) {
            if (ptr) (void)hipFree(ptr);
        }
        free_slabs.clear();
        slab_cached_bytes = 0;
    }

    void* alloc_raw_locked(size_t aligned) {
        // First try to reclaim from free_blocks if total committed would exceed limit.
        if (live_bytes + cached_bytes + slab_cached_bytes + aligned > limit_bytes && !free_blocks.empty()) {
            flush_cache_locked();
        }
        if (live_bytes + cached_bytes + slab_cached_bytes + aligned > limit_bytes && !free_slabs.empty()) {
            flush_slabs_locked();
        }
        if (live_bytes + aligned > limit_bytes) {
            // Also try releasing scratch buffers if that helps.
            if (unpack_ptr) { (void)hipFree(unpack_ptr); unpack_ptr = nullptr; live_bytes -= unpack_cap; unpack_cap = 0; }
            if (im2col_ptr) { (void)hipFree(im2col_ptr); im2col_ptr = nullptr; live_bytes -= im2col_cap; im2col_cap = 0; }
        }
        if (live_bytes + aligned > limit_bytes) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "GPU memory budget exceeded (requested %.1f MiB, live %.2f GiB, limit %.2f GiB WDDM cap)",
                double(aligned) / (1024.0 * 1024.0),
                double(live_bytes) / double(size_t{1} << 30),
                double(limit_bytes) / double(size_t{1} << 30));
            throw std::runtime_error(buf);
        }
        void* ptr = nullptr;
        hipError_t err = hipMalloc(&ptr, aligned);
        if (err != hipSuccess) {
            flush_cache_locked();
            flush_slabs_locked();
            err = hipMalloc(&ptr, aligned);
        }
        hip_check(err, "hipMalloc");
        live_bytes += aligned;
        if (live_bytes > peak_bytes) peak_bytes = live_bytes;
        return ptr;
    }
};

AllocatorState& state() {
    static AllocatorState* s = new AllocatorState();
    return *s;
}

} // namespace

hipblasHandle_t hipblas_handle() {
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.blas) {
        hipblas_check(hipblasCreate(&s.blas), "hipblasCreate");
        hipblas_check(hipblasSetStream(s.blas, nullptr), "hipblasSetStream");
    }
    return s.blas;
}

void* gpu_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    const size_t bucket = size_class(bytes);
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    auto it = s.free_blocks.find(bucket);
    if (it != s.free_blocks.end()) {
        void* ptr = it->second;
        s.free_blocks.erase(it);
        s.cached_bytes -= bucket;
        s.live_bytes += bucket;
        if (s.live_bytes > s.peak_bytes) s.peak_bytes = s.live_bytes;
        return ptr;
    }
    return s.alloc_raw_locked(bucket);
}

void gpu_free(void* ptr, size_t bytes) {
    if (!ptr) return;
    const size_t bucket = size_class(bytes);
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.live_bytes >= bucket) s.live_bytes -= bucket;
    else s.live_bytes = 0;

    // Cache transient activation buffers (<= 256 MiB) up to kMaxCacheBytes to avoid WDDM hipFree syncs.
    if (bucket <= (size_t{256} << 20) && s.cached_bytes + bucket <= kMaxCacheBytes &&
        s.live_bytes + s.cached_bytes + s.slab_cached_bytes + bucket <= s.limit_bytes) {
        s.free_blocks.emplace(bucket, ptr);
        s.cached_bytes += bucket;
    } else {
        (void)hipFree(ptr);
    }
}

std::shared_ptr<void> gpu_acquire_slab(size_t bytes) {
    const size_t aligned = align_up(bytes);
    auto& s = state();
    void* ptr = nullptr;
    {
        std::lock_guard<std::mutex> lock(s.mu);
        auto it = s.free_slabs.find(aligned);
        if (it != s.free_slabs.end()) {
            ptr = it->second;
            s.free_slabs.erase(it);
            s.slab_cached_bytes -= aligned;
            s.live_bytes += aligned;
            if (s.live_bytes > s.peak_bytes) s.peak_bytes = s.live_bytes;
        } else {
            ptr = s.alloc_raw_locked(aligned);
        }
    }
    return std::shared_ptr<void>(ptr, [aligned](void* p) {
        if (!p) return;
        auto& st = state();
        std::lock_guard<std::mutex> lock(st.mu);
        if (st.live_bytes >= aligned) st.live_bytes -= aligned;
        else st.live_bytes = 0;
        // Retain standard large weight slabs (>= 256 MiB, up to 12 GiB pooled) across sequential model
        // stages so WDDM never suffers fragmentation / slow-segment demotion from hipMalloc/hipFree churn.
        constexpr size_t kMaxSlabPoolBytes = size_t{12} << 30;
        if (aligned >= (size_t{256} << 20) &&
            st.slab_cached_bytes + aligned <= kMaxSlabPoolBytes &&
            st.live_bytes + st.cached_bytes + st.slab_cached_bytes + aligned <= st.limit_bytes) {
            st.free_slabs.emplace(aligned, p);
            st.slab_cached_bytes += aligned;
        } else {
            (void)hipFree(p);
        }
    });
}

void release_gpu_cache(bool release_scratch) {
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    (void)hipDeviceSynchronize();
    s.flush_cache_locked();
    if (release_scratch) {
        if (s.unpack_ptr) {
            (void)hipFree(s.unpack_ptr);
            s.unpack_ptr = nullptr;
            if (s.live_bytes >= s.unpack_cap) s.live_bytes -= s.unpack_cap;
            s.unpack_cap = 0;
        }
        if (s.im2col_ptr) {
            (void)hipFree(s.im2col_ptr);
            s.im2col_ptr = nullptr;
            if (s.live_bytes >= s.im2col_cap) s.live_bytes -= s.im2col_cap;
            s.im2col_cap = 0;
        }
    }
}

size_t gpu_live_bytes() {
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.live_bytes;
}

size_t gpu_cached_bytes() {
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.cached_bytes;
}

size_t gpu_peak_bytes() {
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.peak_bytes;
}

size_t gpu_memory_limit() {
    return state().limit_bytes;
}

void* gpu_unpack_scratch(size_t bytes) {
    const size_t aligned = align_up(bytes);
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (aligned > s.unpack_cap) {
        if (s.unpack_ptr) {
            (void)hipDeviceSynchronize();
            (void)hipFree(s.unpack_ptr);
            s.unpack_ptr = nullptr;
            if (s.live_bytes >= s.unpack_cap) s.live_bytes -= s.unpack_cap;
            s.unpack_cap = 0;
        }
        s.unpack_ptr = s.alloc_raw_locked(aligned);
        s.unpack_cap = aligned;
    }
    return s.unpack_ptr;
}

void* gpu_im2col_scratch(size_t bytes) {
    const size_t aligned = align_up(bytes);
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (aligned > s.im2col_cap) {
        if (s.im2col_ptr) {
            (void)hipDeviceSynchronize();
            (void)hipFree(s.im2col_ptr);
            s.im2col_ptr = nullptr;
            if (s.live_bytes >= s.im2col_cap) s.live_bytes -= s.im2col_cap;
            s.im2col_cap = 0;
        }
        s.im2col_ptr = s.alloc_raw_locked(aligned);
        s.im2col_cap = aligned;
    }
    return s.im2col_ptr;
}

void* host_pinned_staging(size_t bytes) {
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (bytes > s.pinned_cap) {
        if (s.pinned_ptr) {
            (void)hipHostFree(s.pinned_ptr);
            s.pinned_ptr = nullptr;
            s.pinned_cap = 0;
        }
        hip_check(hipHostMalloc(&s.pinned_ptr, bytes, hipHostMallocDefault), "hipHostMalloc");
        s.pinned_cap = bytes;
    }
    return s.pinned_ptr;
}

void release_host_pinned_staging() {
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    if (s.pinned_ptr) {
        (void)hipHostFree(s.pinned_ptr);
        s.pinned_ptr = nullptr;
        s.pinned_cap = 0;
    }
}

void gpu_sync() {
    hip_check(hipStreamSynchronize(nullptr), "hipStreamSynchronize");
}

} // namespace h3
