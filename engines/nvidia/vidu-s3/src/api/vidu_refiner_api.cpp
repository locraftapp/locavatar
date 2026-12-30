#include "models/vidu_avatar.h"
#include "models/vidu_dac.h"

#include <cuda_runtime.h>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string last_error;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

vidu::Tensor from_device(const void* source, const std::vector<int64_t>& shape,
                         h3::DataType dtype = h3::DataType::FP32) {
    vidu::Tensor tensor(shape, dtype, h3::Backend::CUDA);
    check(cudaMemcpyAsync(tensor.data(), source, tensor.size_bytes(), cudaMemcpyDeviceToDevice));
    return tensor;
}
}

extern "C" {
const char* vidu_refiner_error() {
    return last_error.c_str();
}

size_t default_pool_threshold() {
    size_t free_mem = 0, total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && total_mem < (size_t{20} << 30))
        return size_t{256} << 20;
    return size_t{1024} << 20;
}

void* vidu_dac_open_with_math(const char* checkpoint, int aligned_math) {
    try {
        if (!checkpoint || !*checkpoint) throw std::invalid_argument("Missing Avatar Mini DAC checkpoint");
        h3::configure_cuda_memory_pool(default_pool_threshold());
        auto model = std::make_unique<vidu::AvatarDacEncoder>(checkpoint, aligned_math != 0);
        check(cudaStreamSynchronize(nullptr));
        return model.release();
    } catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    }
}

void* vidu_dac_open(const char* checkpoint) { return vidu_dac_open_with_math(checkpoint, 0); }

int vidu_dac_encode(void* model, const void* waveform, void* output, int batch, int samples, int tokens) {
    try {
        using Encoder = vidu::AvatarDacEncoder;
        if (!model || !waveform || !output || batch < 1 || samples < Encoder::stride ||
            int64_t(batch) * samples > INT32_MAX / 128 || tokens != Encoder::output_tokens(samples))
            throw std::invalid_argument("Invalid Avatar Mini DAC request");
        const auto input = from_device(waveform, {batch, Encoder::channels, samples});
        const auto latents = static_cast<Encoder*>(model)->encode(input);
        check(cudaMemcpyAsync(output, latents.data(), latents.size_bytes(), cudaMemcpyDeviceToDevice));
        check(cudaStreamSynchronize(nullptr));
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

void vidu_dac_close(void* model) {
    delete static_cast<vidu::AvatarDacEncoder*>(model);
}

void trim_pool() {
    int device = 0;
    cudaMemPool_t pool = nullptr;
    if (cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess) {
        cudaMemPoolTrimTo(pool, 0);
    }
}

void* vidu_refiner_open_with_cache(const char* model_root, int cache) {
    try {
        if (!model_root || !*model_root) throw std::invalid_argument("Missing Vidu model root");
        h3::configure_cuda_memory_pool(default_pool_threshold());
        h3::configure_cuda_tensor_cache(default_pool_threshold() / 2);
        const vidu::AvatarMiniBundle bundle(model_root);
        if (cache < 0 || cache > 3) throw std::invalid_argument("Invalid Vidu Refiner projection cache");
        auto model = std::make_unique<vidu::AvatarRefiner>(bundle.component("refiner"),
                                                          static_cast<vidu::ProjectionCache>(cache));
        check(cudaStreamSynchronize(nullptr));
        h3::release_cuda_tensor_cache();
        trim_pool();
        return model.release();
    } catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    }
}

void* vidu_refiner_open(const char* model_root) {
    return vidu_refiner_open_with_cache(model_root, 0);
}

int vidu_refiner_velocity(void* model, const void* state, const void* audio, void* output,
                          int frames, int height, int width, int samples) {
    try {
        if (!model || !state || !audio || !output || frames < 2 || frames > 4 || height < 1 || width < 1 ||
            int64_t(height) * width > 4096 || samples < 1 || samples > 27)
            throw std::invalid_argument("Invalid Vidu Refiner request");
        vidu::Tensor video({1, 48, frames, height, width}, h3::DataType::FP32, h3::Backend::CUDA);
        vidu::Tensor sound({samples, 64}, h3::DataType::FP32, h3::Backend::CUDA);
        check(cudaMemcpyAsync(video.data(), state, video.size_bytes(), cudaMemcpyDeviceToDevice));
        check(cudaMemcpyAsync(sound.data(), audio, sound.size_bytes(), cudaMemcpyDeviceToDevice));
        const auto velocity = static_cast<vidu::AvatarRefiner*>(model)->velocity(video, sound);
        check(cudaMemcpyAsync(output, velocity.data(), velocity.size_bytes(), cudaMemcpyDeviceToDevice));
        check(cudaStreamSynchronize(nullptr));
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

int vidu_refiner_upscale(void* model, const void* state, void* output, int frames, int height, int width) {
    try {
        if (!model || !state || !output || frames < 2 || frames > 4 || height < 1 || width < 1 ||
            int64_t(height) * width > 4096)
            throw std::invalid_argument("Invalid Vidu latent upscaler request");
        vidu::Tensor video({1, 48, frames, height, width}, h3::DataType::FP32, h3::Backend::CUDA);
        check(cudaMemcpyAsync(video.data(), state, video.size_bytes(), cudaMemcpyDeviceToDevice));
        const auto upscale = static_cast<vidu::AvatarRefiner*>(model)->upscale(video);
        check(cudaMemcpyAsync(output, upscale.data(), upscale.size_bytes(), cudaMemcpyDeviceToDevice));
        check(cudaStreamSynchronize(nullptr));
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

int vidu_refiner_infer_with_prefetch(
    void* model, const void* video, const void* audio, const void* reference, void* output,
    int frames, int height, int width, int samples, int64_t start, int64_t seed,
    int (*prefetch_fn)(void*, int (*)(void*), void*, int, int, int, void*), void* prefetch_ctx) {
    try {
        if (!model || !video || !audio || !reference || !output || frames < 1 || frames > 4 || height < 1 ||
            width < 1 || int64_t(height) * width > INT32_MAX / (48 * 4 * 4) || samples < 8 || samples > 25)
            throw std::invalid_argument("Invalid Vidu Refiner chunk request");
        const auto low = from_device(video, {1, 48, frames, height, width});
        const auto sound = from_device(audio, {samples, 64});
        const auto head = from_device(reference, {1, 48, 1, 2 * height, 2 * width});
        vidu::AvatarRefiner::PrefetchCallback cb;
        if (prefetch_fn) {
            cb = [prefetch_fn, prefetch_ctx](const vidu::AvatarRefiner::BusyQuery& is_busy,
                                             int next_frames, int h, int w, void* dst) -> bool {
                auto trampoline = [](void* bctx) -> int {
                    return (*static_cast<const vidu::AvatarRefiner::BusyQuery*>(bctx))() ? 1 : 0;
                };
                return prefetch_fn(prefetch_ctx, trampoline,
                                   const_cast<vidu::AvatarRefiner::BusyQuery*>(&is_busy),
                                   next_frames, h, w, dst) != 0;
            };
        }
        const auto refined = static_cast<vidu::AvatarRefiner*>(model)->infer(low, sound, head, start, seed, cb);
        check(cudaMemcpyAsync(output, refined.data(), refined.size_bytes(), cudaMemcpyDeviceToDevice));
        check(cudaStreamSynchronize(nullptr));
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

int vidu_refiner_infer(void* model, const void* video, const void* audio, const void* reference, void* output,
                       int frames, int height, int width, int samples, int64_t start, int64_t seed) {
    return vidu_refiner_infer_with_prefetch(model, video, audio, reference, output,
                                            frames, height, width, samples, start, seed, nullptr, nullptr);
}

void vidu_refiner_reset(void* model) {
    if (model) static_cast<vidu::AvatarRefiner*>(model)->reset();
}

void vidu_refiner_close(void* model) {
    delete static_cast<vidu::AvatarRefiner*>(model);
    h3::release_cuda_tensor_cache();
}

void* vidu_backbone_open_with_attention(const char* model_root, int backend) {
    try {
        if (!model_root || !*model_root) throw std::invalid_argument("Missing Vidu model root");
        h3::configure_cuda_memory_pool(default_pool_threshold());
        h3::configure_cuda_tensor_cache(default_pool_threshold() / 2);
        const vidu::AvatarMiniBundle bundle(model_root);
        if (backend < 0 || backend > 5) throw std::invalid_argument("Invalid Vidu backbone backend");
        auto model = std::make_unique<vidu::AvatarBackbone>(bundle.component("backbone"),
                                                            backend == 1 || backend == 4 || backend == 5,
                                                            backend == 2 || backend == 3,
                                                            backend >= 3 ? static_cast<vidu::ProjectionCache>(backend - 2)
                                                                         : vidu::ProjectionCache::packed);
        check(cudaStreamSynchronize(nullptr));
        h3::release_cuda_tensor_cache();
        trim_pool();
        return model.release();
    } catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    }
}

void* vidu_backbone_open(const char* model_root) {
    return vidu_backbone_open_with_attention(model_root, 0);
}

int vidu_backbone_infer_with_context(void* model, const void* video, const void* caption, const void* audio,
                                     const void* context, void* output, int height, int width, int caption_tokens,
                                     int prefill, const void* const* references, const int* reference_grids,
                                     int reference_count) {
    try {
        if (!model || !video || !audio || !output || height < 1 || width < 1 || int64_t(height) * width > 4096 ||
            caption_tokens < 0 || caption_tokens > 4096 || (caption_tokens && !caption) || prefill < 0 || prefill > 1 ||
            reference_count < 0 || reference_count > 3 || (reference_count && (!references || !reference_grids)))
            throw std::invalid_argument("Invalid Vidu backbone request");
        const int frames = prefill ? 1 : 3, samples = prefill ? 8 : 25;
        auto input = from_device(video, {int64_t(frames) * height * width, 48});
        auto text = caption_tokens ? from_device(caption, {caption_tokens, 3584}, h3::DataType::BF16) : vidu::Tensor{};
        auto sound = from_device(audio, {samples, 832}, h3::DataType::BF16);
        auto ctx = (context && !prefill) ? from_device(context, {1, 48, frames, height, width}) : vidu::Tensor{};
        std::vector<vidu::Tensor> refs;
        for (int index = 0; index < reference_count; ++index) {
            const int ref_height = reference_grids[index * 2], ref_width = reference_grids[index * 2 + 1];
            if (!references[index] || ref_height < 1 || ref_width < 1 || int64_t(ref_height) * ref_width > 4096)
                throw std::invalid_argument("Invalid Vidu backbone reference geometry");
            refs.push_back(from_device(references[index], {1, 48, 1, ref_height, ref_width}));
        }
        const auto result = static_cast<vidu::AvatarBackbone*>(model)->infer(input, text, sound, refs, height, width, prefill, ctx);
        check(cudaMemcpyAsync(output, result.data(), result.size_bytes(), cudaMemcpyDeviceToDevice));
        check(cudaStreamSynchronize(nullptr));
        return 0;
    } catch (const std::exception& error) {
        last_error = error.what();
        return 1;
    }
}

int vidu_backbone_infer(void* model, const void* video, const void* caption, const void* audio, void* output,
                        int height, int width, int caption_tokens, int prefill,
                        const void* const* references, const int* reference_grids, int reference_count) {
    return vidu_backbone_infer_with_context(model, video, caption, audio, nullptr, output, height, width,
                                            caption_tokens, prefill, references, reference_grids, reference_count);
}

void vidu_backbone_reset(void* model) {
    if (model) static_cast<vidu::AvatarBackbone*>(model)->reset();
}

void vidu_backbone_close(void* model) {
    delete static_cast<vidu::AvatarBackbone*>(model);
    h3::release_cuda_tensor_cache();
}
}
