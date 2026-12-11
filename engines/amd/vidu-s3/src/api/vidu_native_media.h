#pragma once

#include "core/tensor.h"

#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

namespace vidu::media {

class Scratch {
public:
    explicit Scratch(const std::filesystem::path& parent);
    ~Scratch();
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    std::filesystem::path path;
};

std::filesystem::path exe_dir();
std::string read(const std::filesystem::path& path);
void write(const std::filesystem::path& path, const std::string& contents);
void run(const std::vector<std::string>& args,
         const std::filesystem::path& input = {},
         const std::filesystem::path& output = {});

std::pair<int, int> image_size(const std::filesystem::path& path, const Scratch& scratch);
// Returns CPU FP32 [1, 3, 1, height, width] in [-1, 1]
h3::Tensor image(const std::filesystem::path& path, int width, int height,
                 const Scratch& scratch, bool bilinear = false);
// Returns CPU FP32 [1, 2, samples] at 48 kHz
h3::Tensor audio(const std::filesystem::path& path, int samples, const Scratch& scratch);
// frames: HIP FP32 [F, 3, H, W] in [-1, 1]; audio: CPU FP32 [1, 2, S]
nlohmann::json mux(const std::filesystem::path& path, const h3::Tensor& frames,
                   const h3::Tensor& audio, const Scratch& scratch);

} // namespace vidu::media
