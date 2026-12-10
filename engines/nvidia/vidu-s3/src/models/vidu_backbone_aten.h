#pragma once

#include "models/vidu_avatar.h"

namespace vidu::backbone_aten {
h3::Tensor time_features(h3::SafetensorsLoader& checkpoint, const std::vector<float>& schedule);
h3::Tensor modifiers(h3::SafetensorsLoader& checkpoint, const std::string& name, const h3::Tensor& time, bool gated);
h3::Tensor attend(const h3::Tensor& query, const std::vector<const h3::Tensor*>& keys, const std::vector<const h3::Tensor*>& values);
h3::Tensor cudnn_attend(const h3::Tensor& query, const h3::Tensor& key, const h3::Tensor& value);
h3::Tensor linear(const h3::Tensor& input, const h3::Tensor& weight, const h3::Tensor& bias, const h3::Tensor& scales = {});
h3::Tensor unpacked_weight(const h3::Tensor& packed, const h3::Tensor& scales);
h3::Tensor rms(const h3::Tensor& input, const h3::Tensor& scale);
h3::Tensor scaled_rms(const h3::Tensor& input, const h3::Tensor& scale, const h3::Tensor& residual = {});
h3::Tensor swiglu(const h3::Tensor& input);
backbone::QKV unpack_qkv(const h3::Tensor& input, const h3::Tensor& qnorm, const h3::Tensor& knorm);
}
