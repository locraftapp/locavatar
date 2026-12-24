#ifndef H3_VIDEO_GEN_API_H
#define H3_VIDEO_GEN_API_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle for H3 engine
typedef struct H3Engine H3Engine;

// Generation mode
typedef enum {
    H3_MODE_T2VA,      // Text to Video+Audio
    H3_MODE_I2VA,      // Image to Video+Audio
    H3_MODE_FL2VA,     // First+Last frame to Video+Audio
    H3_MODE_REF2VA,    // Reference to Video+Audio
} H3GenerationMode;

// Data type for model weights
typedef enum {
    H3_DTYPE_FP32,
    H3_DTYPE_FP16,
    H3_DTYPE_BF16,
    H3_DTYPE_INT8,
    H3_DTYPE_INT4,
} H3DataType;

// Generation parameters
typedef struct {
    H3GenerationMode mode;

    // Prompt
    const char* prompt;

    // Output dimensions
    int32_t width;
    int32_t height;
    int32_t frames;
    int32_t fps;

    // Generation settings
    float cfg_scale;
    int32_t seed;
    int32_t steps;

    // Input images (for I2VA, FL2VA modes)
    const char* init_image;
    const char* end_image;

    // Reference inputs (for REF2VA mode)
    const char** ref_images;
    int32_t num_ref_images;

    // Output path
    const char* output_path;
} H3GenerationParams;

// Model paths
typedef struct {
    const char* dit_model_path;
    const char* text_encoder_path;
    const char* video_vae_path;
    const char* audio_vae_path;
    H3DataType dtype;
} H3ModelPaths;

// Progress callback
typedef void (*H3ProgressCallback)(
    const char* stage,
    int32_t current_step,
    int32_t total_steps,
    float progress,
    void* user_data
);

// Error codes
typedef enum {
    H3_SUCCESS = 0,
    H3_ERROR_INVALID_PARAMS = -1,
    H3_ERROR_MODEL_LOAD_FAILED = -2,
    H3_ERROR_CUDA_ERROR = -3,
    H3_ERROR_OUT_OF_MEMORY = -4,
    H3_ERROR_GENERATION_FAILED = -5,
} H3ErrorCode;

// API Functions

/**
 * Create H3 engine instance
 */
H3Engine* h3_engine_create(const H3ModelPaths* model_paths);

/**
 * Destroy H3 engine instance
 */
void h3_engine_destroy(H3Engine* engine);

/**
 * Generate video with audio
 */
H3ErrorCode h3_engine_generate(
    H3Engine* engine,
    const H3GenerationParams* params,
    H3ProgressCallback callback,
    void* user_data
);

/**
 * Get last error message
 */
const char* h3_get_last_error(H3Engine* engine);

/**
 * Get CUDA device info
 */
bool h3_get_device_info(
    int32_t device_id,
    char* device_name,
    int32_t* vram_total_mb,
    int32_t* vram_free_mb
);

#ifdef __cplusplus
}
#endif

#endif // H3_VIDEO_GEN_API_H
