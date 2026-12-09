#pragma once

#include <ATen/ATen.h>
#include <filesystem>
#include <nlohmann/json.hpp>

namespace vidu::media {
class Scratch {
public:
    explicit Scratch(const std::filesystem::path& parent);
    ~Scratch();
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    std::filesystem::path path;
};

std::string read(const std::filesystem::path& path);
void write(const std::filesystem::path& path, const std::string& contents);
void run(std::vector<std::string> args, const std::filesystem::path& input = {}, const std::filesystem::path& output = {});
std::pair<int, int> image_size(const std::filesystem::path& path, const Scratch& scratch);
at::Tensor image(const std::filesystem::path& path, int width, int height, const Scratch& scratch, bool bilinear = false);
at::Tensor audio(const std::filesystem::path& path, int samples, const Scratch& scratch);
nlohmann::json mux(const std::filesystem::path& path, const at::Tensor& frames, const at::Tensor& audio, const Scratch& scratch);
}
