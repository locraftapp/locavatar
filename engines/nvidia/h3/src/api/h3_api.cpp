#include "h3_api.h"
#include "core/context.h"
#include "core/tensor.h"
#include "cuda/flash_attention.h"
#include "cuda/kernels.h"
#include "models/h3_video_vae.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <cuda_runtime.h>

using namespace h3;

// Internal H3Engine structure
struct H3Engine {
    std::unique_ptr<ExecutionContext> context;
    std::string last_error;

    H3Engine(int device_id = 0)
        : context(std::make_unique<ExecutionContext>(device_id)) {
    }
};

// Create H3 engine
H3Engine* h3_engine_create(const H3ModelPaths* model_paths) {
    if (!model_paths) {
        return nullptr;
    }

    try {
        (void)model_paths;
        return nullptr;
    } catch (const std::exception& e) {
        return nullptr;
    }
}

// Destroy engine
void h3_engine_destroy(H3Engine* engine) {
    delete engine;
}

// Generate video with audio
H3ErrorCode h3_engine_generate(
    H3Engine* engine,
    const H3GenerationParams* params,
    H3ProgressCallback callback,
    void* user_data
) {
    if (!engine || !params) {
        return H3_ERROR_INVALID_PARAMS;
    }

    (void)callback;
    (void)user_data;
    engine->last_error = "Native H3 inference is not implemented";
    return H3_ERROR_GENERATION_FAILED;
}

// Get last error
const char* h3_get_last_error(H3Engine* engine) {
    if (!engine) {
        return "Invalid engine";
    }
    return engine->last_error.c_str();
}

// Get device info
bool h3_get_device_info(
    int32_t device_id,
    char* device_name,
    int32_t* vram_total_mb,
    int32_t* vram_free_mb
) {
    if (device_id < 0 || !device_name || !vram_total_mb || !vram_free_mb) return false;
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device_id) != cudaSuccess) return false;
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaSetDevice(device_id) != cudaSuccess || cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return false;
    std::strncpy(device_name, properties.name, 255);
    device_name[255] = '\0';
    *vram_total_mb = static_cast<int32_t>(total_bytes / (1024 * 1024));
    *vram_free_mb = static_cast<int32_t>(free_bytes / (1024 * 1024));
    return true;
}

// ---------------- C Bridge for H3VideoVAE (FAST8 8L / Sol-24L / Full-36L) ----------------
extern "C" {

void* h3_vae_bridge_create(const char* weights_path, int tile_size, int warmup_h, int warmup_w) {
    if (!weights_path || !*weights_path) return nullptr;
    try {
        h3::cuda::set_linear_math_mode("bf16");
        h3::cuda::set_attention_backend("sage-int8");
        auto* vae = new h3::H3VideoVAE(weights_path);
        if (tile_size >= 16) vae->set_decode_tile_size(tile_size);
        vae->warmup_decoder_weights(7, warmup_h, warmup_w);
        return vae;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[h3_vae_bridge] create failed: %s\n", e.what());
        return nullptr;
    }
}

// Decode [T_lat, H_lat, W_lat, 24] FP32 latents -> [out_frames, 16*H_lat, 16*W_lat, 3] UINT8 RGB24 on GPU.
// Returns total emitted frames, or -1 on error.
int h3_vae_bridge_decode_all_rgb24(
    void* handle,
    const float* latents_thwc,
    int T_lat, int H_lat, int W_lat,
    int max_frames,
    uint8_t* out_rgb24) {
    if (!handle || !latents_thwc || !out_rgb24 || T_lat < 2 || H_lat <= 0 || W_lat <= 0) return -1;
    try {
        auto* vae = static_cast<h3::H3VideoVAE*>(handle);
        const int total_frames = ((T_lat - 2) / 5) * 17 + 5;
        const int num_frames = (max_frames > 0) ? std::min(max_frames, total_frames) : total_frames;
        const int chunks = std::max(1, (total_frames - 5) / 17);
        const size_t lat_frame_elems = static_cast<size_t>(H_lat) * W_lat * 24;
        const size_t pix_frame_bytes = static_cast<size_t>(H_lat * 16) * (W_lat * 16) * 3;
        h3::Tensor overlap;
        int written = 0;
        for (int c = 0; c < chunks && written < num_frames; ++c) {
            h3::Tensor win({7, H_lat, W_lat, 24}, h3::DataType::FP32, h3::Backend::CPU);
            auto* wp = static_cast<float*>(win.data());
            for (int j = 0; j < 7; ++j) {
                int idx = std::min(c * 5 + j, T_lat - 1);
                std::memcpy(wp + static_cast<size_t>(j) * lat_frame_elems,
                            latents_thwc + static_cast<size_t>(idx) * lat_frame_elems,
                            lat_frame_elems * sizeof(float));
            }
            const bool is_last = (c == chunks - 1);
            const int rem = num_frames - written;
            h3::Tensor rgb = vae->decode_streaming_window_rgb24(win, overlap, is_last, rem);
            const int emitted = static_cast<int>(rgb.size(0));
            const int take = std::min(emitted, rem);
            std::memcpy(out_rgb24 + static_cast<size_t>(written) * pix_frame_bytes,
                        rgb.data(), static_cast<size_t>(take) * pix_frame_bytes);
            written += take;
        }
        return written;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[h3_vae_bridge] decode failed: %s\n", e.what());
        return -1;
    }
}

void h3_vae_bridge_destroy(void* handle) {
    delete static_cast<h3::H3VideoVAE*>(handle);
}

}  // extern "C"
