#pragma once
#include "model_loader.h"
#include <functional>
namespace h3 {
// Learned 3D latent resizer. FP16 activations, FP32 convolution accumulation,
// clip-wide GroupNorm statistics, no temporal windows or approximate tiling.
Tensor upscale_video_latent(const std::string& weights,const std::string& vae,
                           const Tensor& latent,int height,int width,
                           const std::function<void(const std::string&,const Tensor&)>& progress={});
}
