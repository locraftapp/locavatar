#pragma once
#include "model_loader.h"
#include <functional>
namespace h3 {
class H3VisionEncoder {
public:
    explicit H3VisionEncoder(const std::string& path);
    struct Result {Tensor embeddings;std::vector<Tensor> deepstack;int grid_h=0,grid_w=0;};
    using Progress=std::function<void(int,const Tensor&)>;
    // CPU RGB [H,W,3] or temporal pair [2,H,W,3], in [0,1]. H/W divisible by 32.
    Result encode(const Tensor& rgb,const Progress& progress={});
private:
    SafetensorsLoader weights_;
    Tensor project(const Tensor& x,const std::string& name);
    Tensor norm(const Tensor& x,const std::string& name);
    Tensor merge(const Tensor& x,const std::string& name,bool deepstack);
};
}
