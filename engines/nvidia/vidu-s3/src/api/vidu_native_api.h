#pragma once

#include <cstdint>

extern "C" {
const char* vidu_conditioning_error();
const char* vidu_refiner_error();
void* vidu_t5_open(const char* path);
void* vidu_t5_open_cached(const char* path);
void vidu_t5_close(void* model);
int vidu_t5_encode(void* model, void* ids, void* mask, void* output, int batch, int tokens);
void* vidu_wav2vec_open(const char* path);
void vidu_wav2vec_close(void* model);
int vidu_wav2vec_encode(void* model, void* audio, void* output, int batch, int samples, int tokens);
void* vidu_dac_open_with_math(const char* path, int aligned);
void vidu_dac_close(void* model);
int vidu_dac_encode(void* model, const void* pcm, void* output, int batch, int samples, int tokens);
void* vidu_video_vae_open(const char* path, bool decoder);
void vidu_video_vae_close(void* model);
void vidu_video_vae_reset(void* model);
int vidu_video_vae_encode(void* model, void* input, void* output, int height, int width);
int vidu_video_vae_encode_video(void* model, void* input, void* output, int frames, int height, int width);
int vidu_video_vae_decode(void* model, void* input, void* output, int frames, int height, int width, bool bf16);
void* vidu_noise_open(uint64_t seed);
void vidu_noise_close(void* generator);
int vidu_noise_fill(void* generator, void* output, int64_t tokens);
void* vidu_backbone_open_with_attention(const char* root, int backend);
void vidu_backbone_close(void* model);
void vidu_backbone_reset(void* model);
int vidu_backbone_infer(void* model, const void* video, const void* caption, const void* audio, void* output,
                       int height, int width, int caption_tokens, int prefill, const void* const* references,
                       const int* reference_grids, int reference_count);
int vidu_backbone_infer_with_context(void* model, const void* video, const void* caption, const void* audio,
                                     const void* context, void* output, int height, int width, int caption_tokens,
                                     int prefill, const void* const* references, const int* reference_grids,
                                     int reference_count);
typedef int (*vidu_refiner_busy_fn)(void* busy_ctx);
typedef int (*vidu_refiner_prefetch_fn)(void* ctx, vidu_refiner_busy_fn is_busy, void* busy_ctx,
                                        int next_frames, int height, int width, void* dst_fp32_device);

void* vidu_refiner_open(const char* root);
void* vidu_refiner_open_with_cache(const char* root, int cache);
void vidu_refiner_close(void* model);
void vidu_refiner_reset(void* model);
int vidu_refiner_infer(void* model, const void* video, const void* audio, const void* reference, void* output,
                      int frames, int height, int width, int samples, int64_t start, int64_t seed);
int vidu_refiner_infer_with_prefetch(void* model, const void* video, const void* audio, const void* reference,
                                     void* output, int frames, int height, int width, int samples,
                                     int64_t start, int64_t seed,
                                     vidu_refiner_prefetch_fn prefetch_fn, void* prefetch_ctx);
}
