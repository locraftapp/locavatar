#pragma once

// Minimal SHA-256 used by the engine for cache keys. The engine only needed a
// digest, so vendoring it keeps OpenSSL out of the build and the shipped
// runtime (no libcrypto DLL to distribute).

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace vidu {

using Sha256Digest = std::array<unsigned char, 32>;

Sha256Digest sha256(const void* data, size_t size);
Sha256Digest sha256(const std::string& text);

/// Lowercase hex, useful for logging cache keys.
std::string sha256_hex(const Sha256Digest& digest);

}  // namespace vidu
