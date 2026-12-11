#pragma once
#include "core/tensor.h"
#include <string>
#include <functional>
namespace h3 {
// Pi-H3 DWD: final denoiser features -> Sol local-attention RGB pixel head.
// Returns CPU [F,H,W,3], [0,1]; never substitutes a Video VAE decoder.
Tensor decode_h3_dwd(const std::string& adapter, const Tensor& hidden, const Tensor& time,
                     int latent_t, int latent_h, int latent_w, int frames,
                     const std::function<void(int)>& progress = {});
// Release persistent resident DWD weights when switching adapters or shutting down.
void clear_h3_dwd_cache();
}
