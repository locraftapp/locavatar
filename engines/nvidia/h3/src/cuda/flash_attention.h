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
// Prepared noncausal Q/K/V: BF16 [heads,tokens,64|128]. Output reusable BF16 [tokens,heads*dim].
Tensor flash_attention_heads_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v);
// Independent output and scratch for rectangular DWD local/global attention.
Tensor flash_attention_rect_bf16(const Tensor& q, const Tensor& k, const Tensor& v);
Tensor flash_attention_rect_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v, bool split_kv = false);
// Comfy-Kitchen/SageAttention INT8 QK/V path. Inputs and output contract are
// BF16 head-major tensors; quantization is internal and therefore opt-in.
Tensor sage_attention_heads_bf16(const Tensor& q, const Tensor& k, const Tensor& v);
// Same as sage_attention_heads_bf16, returning reusable BF16 [tokens,heads*dim].
Tensor sage_attention_heads_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v);
// Rectangular SageAttention INT8 for causal KV-cache streaming (returns reusable BF16 [nq, heads*dim]).
Tensor sage_attention_rect_bf16_output(const Tensor& q, const Tensor& k, const Tensor& v);
// Step-invariant per-block prefix KV cache for rectangular SageAttention INT8 (50 DiT blocks):
bool sage_prefix_cache_is_hit(int block_index, uint64_t key_hash, int prefix_len, int total_len,
                              const Tensor*& k_prefix_tail_out, const Tensor*& v_prefix_tail_out);
Tensor sage_attention_rect_cached_populate_bf16(int block_index, uint64_t key_hash, int prefix_len,
                                                const Tensor& q, const Tensor& k_full, const Tensor& v_full);
Tensor sage_attention_rect_cached_hit_bf16(int block_index, const Tensor& q,
                                           const Tensor& k_tail, const Tensor& v_tail);
void clear_sage_prefix_cache();
}
