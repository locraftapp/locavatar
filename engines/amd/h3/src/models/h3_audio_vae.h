#pragma once
#include "model_loader.h"
#include <functional>
#include <unordered_map>
namespace h3 {
class H3AudioVAE {
public:
    explicit H3AudioVAE(const std::string& path);
    using Progress=std::function<void(int,const Tensor&)>;
    // Normalized joint diffusion latents CPU [2,T,32] -> PCM CPU [2,T*800].
    Tensor decode(const Tensor& latents,const Progress& progress={});
    // Stereo PCM CPU [2,L] at 32kHz -> normalized CPU [2,ceil(L/800),32].
    Tensor encode(const Tensor& pcm,const Progress& progress={});
private:
    SafetensorsLoader weights_;
    std::unordered_map<std::string, Tensor> cuda_cache_;
    Tensor get(const std::string& name);
    Tensor conv(const Tensor& x,const std::string& name,int stride=1,int padding=0,int dilation=1,bool transpose=false);
    Tensor activation(const Tensor& x,const std::string& name);
};
}
