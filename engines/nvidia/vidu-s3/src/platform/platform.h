#pragma once

// Thin platform layer for the two places the engine used POSIX directly:
//   * mapping a safetensors file into memory (mmap vs. file mapping)
//   * spawning ffmpeg/ffprobe with redirected stdio (posix_spawn vs. CreateProcess)
//
// Keep the surface minimal: anything else stays in the call sites.

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace vidu::platform {

/// Maps `path` read-only for `expected_size` bytes.
/// Returns an owner whose deleter unmaps the region; the pointer is stable for
/// the lifetime of the returned shared_ptr. Throws std::runtime_error on any
/// failure, including a size mismatch.
std::shared_ptr<const void> map_file(const std::string& path, size_t expected_size);

/// Size of a virtual-memory page (used to align mapped tensor spans).
size_t page_size();

#ifdef _WIN32
/// Directory of the current executable (not the working directory).
std::filesystem::path executable_dir();

/// A system font for the AI watermark when FFmpeg has no fontconfig setup.
std::filesystem::path watermark_font();
#endif

/// Sets an environment variable for this process (POSIX setenv vs _putenv_s).
void set_env(const std::string& name, const std::string& value);

/// Runs a child process, resolving `args[0]` through PATH.
/// `stdin_path` is opened read-only; an empty path means a null device.
/// `stdout_path` receives stdout (created/truncated); empty leaves it inherited.
/// Throws std::runtime_error when the process cannot start or exits non-zero.
void run_process(const std::vector<std::string>& args,
                 const std::filesystem::path& stdin_path,
                 const std::filesystem::path& stdout_path);

}  // namespace vidu::platform
