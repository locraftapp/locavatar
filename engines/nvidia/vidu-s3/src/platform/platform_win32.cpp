// Windows implementation of the engine platform layer.
// Replaces mmap with file mapping and posix_spawn with CreateProcess, keeping
// the same observable behaviour: read-only mapping, PATH lookup, redirected
// stdio, and a non-zero exit turned into an exception.

#include "platform/platform.h"

#include <windows.h>

#include <cstdio>
#include <stdexcept>

namespace vidu::platform {
namespace {

std::wstring to_wide(const std::string& value) {
    if (value.empty()) return {};
    const int size = MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, nullptr, 0);
    if (size <= 0) throw std::runtime_error("Cannot convert path to UTF-16");
    std::wstring out(static_cast<size_t>(size - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, value.c_str(), -1, out.data(), size);
    return out;
}

[[noreturn]] void fail(const char* what, DWORD code) {
    throw std::runtime_error(std::string(what) + " (win32 error " + std::to_string(code) + ")");
}

/// Quotes one argument following the CRT parsing rules used by CreateProcess.
void append_quoted(std::string& out, const std::string& arg) {
    if (!arg.empty() && arg.find_first_of(" \t\"") == std::string::npos) {
        out += arg;
        return;
    }
    out.push_back('"');
    size_t i = 0;
    while (i < arg.size()) {
        size_t backslashes = 0;
        while (i < arg.size() && arg[i] == '\\') {
            ++backslashes;
            ++i;
        }
        if (i == arg.size()) {
            out.append(backslashes * 2, '\\');
            break;
        }
        if (arg[i] == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
        } else {
            out.append(backslashes, '\\');
            out.push_back(arg[i]);
        }
        ++i;
    }
    out.push_back('"');
}

HANDLE open_read(const std::filesystem::path& path) {
    const std::wstring wide = path.empty() ? std::wstring(L"NUL") : to_wide(path.string());
    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE handle = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, &inherit,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) fail("Cannot open process input", GetLastError());
    return handle;
}

HANDLE open_write(const std::filesystem::path& path) {
    const std::wstring wide = to_wide(path.string());
    SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE handle = CreateFileW(wide.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &inherit,
                                CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) fail("Cannot open process output", GetLastError());
    return handle;
}

}  // namespace

std::shared_ptr<const void> map_file(const std::string& path, size_t expected_size) {
    const std::wstring wide = to_wide(path);
    HANDLE file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) fail("Cannot open safetensors mapping", GetLastError());

    LARGE_INTEGER size {};
    if (!GetFileSizeEx(file, &size) || static_cast<uint64_t>(size.QuadPart) != expected_size) {
        CloseHandle(file);
        throw std::runtime_error("Safetensors mapping size changed");
    }

    HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping == nullptr) {
        CloseHandle(file);
        fail("Safetensors mapping failed", GetLastError());
    }

    void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, expected_size);
    if (view == nullptr) {
        CloseHandle(mapping);
        CloseHandle(file);
        fail("Safetensors mapping view failed", GetLastError());
    }

    return std::shared_ptr<const void>(view, [mapping, file](const void* address) {
        UnmapViewOfFile(address);
        CloseHandle(mapping);
        CloseHandle(file);
    });
}

std::filesystem::path watermark_font() {
    wchar_t root[MAX_PATH + 1]{};
    const UINT length = GetWindowsDirectoryW(root, MAX_PATH + 1);
    if (!length || length > MAX_PATH) throw std::runtime_error("Cannot locate Windows fonts");
    const auto fonts = std::filesystem::path(root) / L"Fonts";
    for (const auto name : {L"arial.ttf", L"segoeui.ttf"}) {
        const auto path = fonts / name;
        if (std::filesystem::is_regular_file(path)) return path;
    }
    throw std::runtime_error("Arial or Segoe UI required for the AI-generated video watermark");
}

size_t page_size() {
    SYSTEM_INFO info {};
    GetSystemInfo(&info);
    return static_cast<size_t>(info.dwPageSize);
}

std::filesystem::path executable_dir() {
    std::wstring path(32768, L'\0');
    const auto count = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!count || count >= path.size()) fail("Cannot locate the running executable", GetLastError());
    path.resize(count);
    return std::filesystem::path(path).parent_path();
}

void set_env(const std::string& name, const std::string& value) {
    _putenv_s(name.c_str(), value.c_str());
}

void run_process(const std::vector<std::string>& args,
                 const std::filesystem::path& stdin_path,
                 const std::filesystem::path& stdout_path) {
    if (args.empty()) throw std::runtime_error("run_process: empty command");

    std::string command_line;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i) command_line.push_back(' ');
        append_quoted(command_line, args[i]);
    }
    std::wstring wide_command = to_wide(command_line);

    HANDLE input = open_read(stdin_path);
    HANDLE output = INVALID_HANDLE_VALUE;
    try {
        if (!stdout_path.empty()) output = open_write(stdout_path);
    } catch (...) {
        CloseHandle(input);
        throw;
    }

    STARTUPINFOW startup {};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = input;
    startup.hStdOutput = output == INVALID_HANDLE_VALUE ? GetStdHandle(STD_OUTPUT_HANDLE) : output;
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);

    PROCESS_INFORMATION process {};
    const BOOL started = CreateProcessW(nullptr, wide_command.data(), nullptr, nullptr, TRUE,
                                        CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process);
    if (!started) {
        const DWORD code = GetLastError();
        CloseHandle(input);
        if (output != INVALID_HANDLE_VALUE) CloseHandle(output);
        fail(args.front().c_str(), code);
    }

    CloseHandle(input);
    if (output != INVALID_HANDLE_VALUE) CloseHandle(output);

    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD exit_code = 0;
    GetExitCodeProcess(process.hProcess, &exit_code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);

    if (exit_code != 0) throw std::runtime_error(args.front() + " failed");
}

}  // namespace vidu::platform
