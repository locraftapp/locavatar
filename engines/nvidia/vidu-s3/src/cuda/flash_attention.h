#pragma once
#include "core/tensor.h"
#include <cstdint>
namespace h3::cuda {
void set_attention_backend(const char* backend);
const char* attention_backend();
uint64_t flash_attention_calls();
// Prepared noncausal Q/K/V: FP32 [heads,tokens,64|128]. Output FP32 [tokens,heads*dim].
Tensor flash_attention_heads(const Tensor& q, const Tensor& k, const Tensor& v);
// Prepared noncausal Q/K/V: BF16 [heads,tokens,64|128]. Output FP32 [tokens,heads*dim].
Tensor flash_attention_heads_bf16(const Tensor& q, const Tensor& k, const Tensor& v);
// Independent output and scratch for rectangular DWD local/global attention.
Tensor flash_attention_rect_bf16(const Tensor& q, const Tensor& k, const Tensor& v);
Tensor flash_attention_rect_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v, bool split_kv = false);
// Comfy-Kitchen/SageAttention INT8 QK/V path. Inputs and output contract are
// BF16 head-major tensors; quantization is internal and therefore opt-in.
Tensor sage_attention_heads_bf16(const Tensor& q, const Tensor& k, const Tensor& v);
Tensor sage_attention_rect_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v);
// Turing (SM75) pure-INT8 FlashAttention (s8x8 QK^T + u8x8 PV) for D=128.
// Accepts FP16 or BF16 [heads, seq, 128] inputs and returns BF16 [sq, heads*128].
Tensor sage_attention_sm75_d128(const Tensor& q, const Tensor& k, const Tensor& v);
}
