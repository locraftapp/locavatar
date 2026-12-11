#pragma once

#include "core/tensor.h"

#include <cstdint>
#include <filesystem>
#include <memory>

namespace vidu {

class T5GemmaEncoder {
public:
    static constexpr int hidden_size = 3584;
    static constexpr int maximum_tokens = 4096;

    explicit T5GemmaEncoder(const std::filesystem::path& root);
    ~T5GemmaEncoder();

    // ids: HIP INT64 [B, T], mask: HIP UINT8/BOOL [B, T] (1 = valid, 0 = pad)
    // Returns HIP BF16 [B, T, 3584]
    h3::Tensor encode(const h3::Tensor& ids, const h3::Tensor& mask) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Wav2Vec2Encoder {
public:
    static constexpr int depth = 768;

    explicit Wav2Vec2Encoder(const std::filesystem::path& root);
    ~Wav2Vec2Encoder();

    // audio: HIP BF16 [B, 1, samples] -> Returns HIP BF16 [B, tokens, 768]
    h3::Tensor encode(const h3::Tensor& audio, int64_t tokens) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class VideoVae {
public:
    static constexpr int channels = 48;
    static constexpr int scale = 16;

    VideoVae(const std::filesystem::path& checkpoint, bool decoder);
    ~VideoVae();

    // pixels: HIP FP32 [1, 3, 1, H, W] -> returns HIP FP32 [1, 48, 1, H/16, W/16]
    h3::Tensor encode(const h3::Tensor& pixels);

    // latent: HIP FP32 or BF16 [1, 48, T, H, W] -> returns HIP FP32 [out_F, 3, H*16, W*16]
    h3::Tensor decode(const h3::Tensor& latent);

    bool is_first() const;
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vidu
