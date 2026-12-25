#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace joyai {

// Pure C++20 Byte-Level BPE tokenizer matching HuggingFace Qwen2Tokenizer (vocab.json + merges.txt + added_tokens.json).
class Qwen2Tokenizer {
public:
    bool load(const std::string& model_dir);

    // Encode UTF-8 text (including special tokens like <|im_start|>, <|image_pad|>) into token IDs.
    std::vector<int32_t> encode(const std::string& text) const;

    // Decode token IDs back to UTF-8 text (skipping special tokens when skip_special=true).
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;

    int32_t token_to_id(const std::string& tok) const;

private:
    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> special_tokens_;
    std::vector<std::pair<std::string, int32_t>> special_sorted_;  // longest-first for greedy matching
    std::unordered_map<std::string, int32_t> bpe_ranks_;           // "tokA tokB" -> rank

    std::string byte_to_unicode_[256];
    std::unordered_map<std::string, uint8_t> unicode_to_byte_;

    void init_byte_tables();
    std::vector<int32_t> encode_ordinary(const std::string& text) const;
    std::vector<std::string> bpe(const std::string& piece_unicode) const;
};

}  // namespace joyai
