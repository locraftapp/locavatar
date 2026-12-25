#include "qwen2_tokenizer.h"

#include <algorithm>
#include <climits>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

namespace joyai {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(char(cp));
    } else if (cp < 0x800) {
        s.push_back(char(0xC0 | (cp >> 6)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(char(0xE0 | (cp >> 12)));
        s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(char(0xF0 | (cp >> 18)));
        s.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    }
    return s;
}

// Decode one UTF-8 codepoint at s[pos], advancing pos.
uint32_t next_utf8(const std::string& s, size_t& pos) {
    uint8_t c = static_cast<uint8_t>(s[pos]);
    if (c < 0x80) {
        ++pos;
        return c;
    }
    if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((c & 0x1F) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
        pos += 2;
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((c & 0x0F) << 12) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6) |
                      (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
        pos += 3;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((c & 0x07) << 18) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12) |
                      ((static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6) |
                      (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
        pos += 4;
        return cp;
    }
    ++pos;
    return c;
}

inline bool is_ascii_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' || cp == 0x00A0;
}

inline bool is_newline(uint32_t cp) { return cp == '\r' || cp == '\n'; }

inline bool is_unicode_number(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19);
}

inline bool is_unicode_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7) return true;  // Latin Extended
    if (cp >= 0x0370 && cp <= 0x052F) return true;  // Greek / Cyrillic
    if (cp >= 0x3040 && cp <= 0x30FF) return true;  // Hiragana / Katakana
    if (cp >= 0x3400 && cp <= 0x9FFF) return true;  // CJK Unified Ideographs
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;  // Hangul
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;
    if (cp >= 0x20000 && cp <= 0x2FA1F) return true;
    return false;
}

inline char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
}

// Match Qwen2 regex branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
size_t match_contraction(const std::string& s, size_t pos) {
    if (pos + 1 >= s.size() || s[pos] != '\'') return 0;
    char c1 = ascii_lower(s[pos + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < s.size()) {
        char c2 = ascii_lower(s[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

// Pre-tokenize ordinary text matching Qwen2 regex:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> qwen2_pretokenize(const std::string& s) {
    struct CpInfo {
        uint32_t cp;
        size_t start;
        size_t end;
    };
    std::vector<CpInfo> cps;
    cps.reserve(s.size());
    size_t pos = 0;
    while (pos < s.size()) {
        size_t st = pos;
        uint32_t cp = next_utf8(s, pos);
        cps.push_back({cp, st, pos});
    }

    std::vector<std::string> out;
    size_t i = 0, n = cps.size();
    while (i < n) {
        // Branch 1: contraction
        size_t clen = match_contraction(s, cps[i].start);
        if (clen > 0) {
            out.push_back(s.substr(cps[i].start, clen));
            i += clen;
            continue;
        }
        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        if (is_unicode_letter(cps[i].cp)) {
            size_t j = i + 1;
            while (j < n && is_unicode_letter(cps[j].cp)) ++j;
            out.push_back(s.substr(cps[i].start, cps[j - 1].end - cps[i].start));
            i = j;
            continue;
        }
        if (!is_newline(cps[i].cp) && !is_unicode_number(cps[i].cp) &&
            i + 1 < n && is_unicode_letter(cps[i + 1].cp)) {
            size_t j = i + 2;
            while (j < n && is_unicode_letter(cps[j].cp)) ++j;
            out.push_back(s.substr(cps[i].start, cps[j - 1].end - cps[i].start));
            i = j;
            continue;
        }
        // Branch 3: \p{N} (single digit!)
        if (is_unicode_number(cps[i].cp)) {
            out.push_back(s.substr(cps[i].start, cps[i].end - cps[i].start));
            ++i;
            continue;
        }
        // Branch 4: " ?[^\s\p{L}\p{N}]+[\r\n]*"
        {
            size_t k = i;
            if (cps[k].cp == ' ' && k + 1 < n && !is_ascii_space(cps[k + 1].cp) &&
                !is_unicode_letter(cps[k + 1].cp) && !is_unicode_number(cps[k + 1].cp)) {
                ++k;
            }
            if (!is_ascii_space(cps[k].cp) && !is_unicode_letter(cps[k].cp) && !is_unicode_number(cps[k].cp)) {
                size_t j = k + 1;
                while (j < n && !is_ascii_space(cps[j].cp) && !is_unicode_letter(cps[j].cp) && !is_unicode_number(cps[j].cp)) {
                    ++j;
                }
                while (j < n && is_newline(cps[j].cp)) ++j;
                out.push_back(s.substr(cps[i].start, cps[j - 1].end - cps[i].start));
                i = j;
                continue;
            }
        }
        // Branch 5/6/7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if (is_ascii_space(cps[i].cp)) {
            size_t j = i;
            size_t last_nl = size_t(-1);
            while (j < n && is_ascii_space(cps[j].cp)) {
                if (is_newline(cps[j].cp)) last_nl = j;
                ++j;
            }
            if (last_nl != size_t(-1)) {
                // \s*[\r\n]+ up to and including last newline in this whitespace run
                out.push_back(s.substr(cps[i].start, cps[last_nl].end - cps[i].start));
                i = last_nl + 1;
            } else if (j < n && j - i > 1) {
                // \s+(?!\S): leave the last space for the next token!
                out.push_back(s.substr(cps[i].start, cps[j - 2].end - cps[i].start));
                i = j - 1;
            } else {
                out.push_back(s.substr(cps[i].start, cps[j - 1].end - cps[i].start));
                i = j;
            }
            continue;
        }
        // Fallback single codepoint
        out.push_back(s.substr(cps[i].start, cps[i].end - cps[i].start));
        ++i;
    }
    return out;
}

}  // namespace

void Qwen2Tokenizer::init_byte_tables() {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    bool in_bs[256]{};
    for (int b : bs) in_bs[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (!in_bs[b]) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    unicode_to_byte_.clear();
    for (size_t i = 0; i < bs.size(); ++i) {
        std::string u = cp_to_utf8(static_cast<uint32_t>(cs[i]));
        byte_to_unicode_[bs[i]] = u;
        unicode_to_byte_[u] = static_cast<uint8_t>(bs[i]);
    }
}

bool Qwen2Tokenizer::load(const std::string& model_dir) {
    init_byte_tables();
    vocab_.clear();
    id_to_token_.clear();
    special_tokens_.clear();
    special_sorted_.clear();
    bpe_ranks_.clear();

    // 1. vocab.json
    {
        std::ifstream vf(model_dir + "/vocab.json");
        if (!vf) return false;
        auto j = nlohmann::json::parse(vf);
        int32_t max_id = 0;
        for (auto it = j.begin(); it != j.end(); ++it) {
            int32_t id = it.value().get<int32_t>();
            vocab_[it.key()] = id;
            if (id > max_id) max_id = id;
        }
        id_to_token_.resize(size_t(max_id) + 1);
        for (const auto& kv : vocab_) {
            if (kv.second >= 0 && size_t(kv.second) < id_to_token_.size()) {
                id_to_token_[kv.second] = kv.first;
            }
        }
    }

    // 2. added_tokens.json
    {
        std::ifstream af(model_dir + "/added_tokens.json");
        if (af) {
            auto j = nlohmann::json::parse(af);
            for (auto it = j.begin(); it != j.end(); ++it) {
                int32_t id = it.value().get<int32_t>();
                special_tokens_[it.key()] = id;
                vocab_[it.key()] = id;
                if (size_t(id) >= id_to_token_.size()) id_to_token_.resize(size_t(id) + 1);
                id_to_token_[id] = it.key();
            }
            for (const auto& kv : special_tokens_) special_sorted_.push_back(kv);
            std::sort(special_sorted_.begin(), special_sorted_.end(),
                      [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        }
    }

    // 3. merges.txt
    {
        std::ifstream mf(model_dir + "/merges.txt");
        if (!mf) return false;
        std::string line;
        int32_t rank = 0;
        while (std::getline(mf, line)) {
            if (line.empty() || line[0] == '#') continue;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            bpe_ranks_[line] = rank++;
        }
    }
    return true;
}

int32_t Qwen2Tokenizer::token_to_id(const std::string& tok) const {
    auto it = vocab_.find(tok);
    return it == vocab_.end() ? -1 : it->second;
}

std::vector<std::string> Qwen2Tokenizer::bpe(const std::string& piece_unicode) const {
    // Split piece_unicode into individual UTF-8 symbols
    std::vector<std::string> word;
    size_t pos = 0;
    while (pos < piece_unicode.size()) {
        size_t st = pos;
        next_utf8(piece_unicode, pos);
        word.push_back(piece_unicode.substr(st, pos - st));
    }
    if (word.size() <= 1) return word;

    while (word.size() > 1) {
        int32_t best_rank = INT_MAX;
        std::string best_a, best_b;
        for (size_t i = 0; i + 1 < word.size(); ++i) {
            auto it = bpe_ranks_.find(word[i] + " " + word[i + 1]);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_a = word[i];
                best_b = word[i + 1];
            }
        }
        if (best_rank == INT_MAX) break;

        std::vector<std::string> next_word;
        next_word.reserve(word.size());
        size_t i = 0;
        while (i < word.size()) {
            if (i + 1 < word.size() && word[i] == best_a && word[i + 1] == best_b) {
                next_word.push_back(best_a + best_b);
                i += 2;
            } else {
                next_word.push_back(word[i]);
                ++i;
            }
        }
        word.swap(next_word);
    }
    return word;
}

std::vector<int32_t> Qwen2Tokenizer::encode_ordinary(const std::string& text) const {
    std::vector<int32_t> ids;
    auto pieces = qwen2_pretokenize(text);
    for (const auto& piece : pieces) {
        std::string mapped;
        mapped.reserve(piece.size() * 2);
        for (unsigned char c : piece) mapped += byte_to_unicode_[c];
        auto toks = bpe(mapped);
        for (const auto& t : toks) {
            auto it = vocab_.find(t);
            if (it != vocab_.end()) ids.push_back(it->second);
        }
    }
    return ids;
}

std::vector<int32_t> Qwen2Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    size_t pos = 0;
    size_t chunk_start = 0;
    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        if (text[pos] == '<') {
            for (const auto& sp : special_sorted_) {
                if (pos + sp.first.size() <= text.size() &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    matched_id = sp.second;
                    matched_len = sp.first.size();
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > chunk_start) {
                auto sub = encode_ordinary(text.substr(chunk_start, pos - chunk_start));
                ids.insert(ids.end(), sub.begin(), sub.end());
            }
            ids.push_back(matched_id);
            pos += matched_len;
            chunk_start = pos;
        } else {
            ++pos;
        }
    }
    if (chunk_start < text.size()) {
        auto sub = encode_ordinary(text.substr(chunk_start));
        ids.insert(ids.end(), sub.begin(), sub.end());
    }
    return ids;
}

std::string Qwen2Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string raw_bytes;
    for (int32_t id : ids) {
        if (id < 0 || size_t(id) >= id_to_token_.size()) continue;
        const std::string& tok = id_to_token_[id];
        if (special_tokens_.find(tok) != special_tokens_.end()) {
            if (!skip_special) raw_bytes += tok;
            continue;
        }
        size_t pos = 0;
        while (pos < tok.size()) {
            size_t st = pos;
            next_utf8(tok, pos);
            std::string sym = tok.substr(st, pos - st);
            auto it = unicode_to_byte_.find(sym);
            if (it != unicode_to_byte_.end()) {
                raw_bytes.push_back(static_cast<char>(it->second));
            } else {
                raw_bytes += sym;
            }
        }
    }
    return raw_bytes;
}

}  // namespace joyai
