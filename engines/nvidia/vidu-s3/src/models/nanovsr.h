#pragma once

#include <ATen/ATen.h>
#include <filesystem>
#include <memory>

namespace vidu {
class NanoVsr {
public:
    explicit NanoVsr(const std::filesystem::path& checkpoint);
    ~NanoVsr();
    at::Tensor upscale(const at::Tensor& frames, int scale) const;
    at::Tensor upscale_windows(const at::Tensor& frames, int scale, int window_size = 15) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
