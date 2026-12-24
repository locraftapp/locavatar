#pragma once

#include "core/tensor.h"

#include <filesystem>
#include <memory>

namespace vidu {

class NanoVsr {
public:
    explicit NanoVsr(const std::filesystem::path& checkpoint);
    ~NanoVsr();

    // frames: HIP FP32 [F, 3, H, W] in [-1, 1], scale: 2 or 4
    h3::Tensor upscale(const h3::Tensor& frames, int scale) const;
    h3::Tensor upscale_windows(const h3::Tensor& frames, int scale, int window_size) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vidu
