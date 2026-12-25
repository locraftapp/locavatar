// POSIX implementation of the engine platform layer.
// This is the behaviour the engine had before the layer existed: the code was
// moved here verbatim so Linux output stays byte-for-byte equivalent.

#include "platform/platform.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace vidu::platform {
namespace {

[[noreturn]] void fail(const char* what, int code) {
    throw std::system_error(code, std::generic_category(), what);
}

}  // namespace

std::shared_ptr<const void> map_file(const std::string& path, size_t expected_size) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("Cannot open safetensors mapping", errno);

    struct stat info {};
    if (fstat(fd, &info) != 0 || uint64_t(info.st_size) != expected_size) {
        close(fd);
        throw std::runtime_error("Safetensors mapping size changed");
    }

    void* mapping = mmap(nullptr, expected_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED) throw std::runtime_error("Safetensors mapping failed");

    return std::shared_ptr<const void>(mapping, [bytes = expected_size](const void* address) {
        munmap(const_cast<void*>(address), bytes);
    });
}

size_t page_size() {
    const long value = sysconf(_SC_PAGESIZE);
    return value > 0 ? static_cast<size_t>(value) : 0;
}

void set_env(const std::string& name, const std::string& value) {
    setenv(name.c_str(), value.c_str(), 1);
}

void run_process(const std::vector<std::string>& args,
                 const std::filesystem::path& stdin_path,
                 const std::filesystem::path& stdout_path) {
    if (args.empty()) throw std::runtime_error("run_process: empty command");

    posix_spawn_file_actions_t actions;
    const int init_code = posix_spawn_file_actions_init(&actions);
    if (init_code) fail(args.front().c_str(), init_code);

    struct Cleanup {
        posix_spawn_file_actions_t* value;
        ~Cleanup() { posix_spawn_file_actions_destroy(value); }
    } cleanup{&actions};

    const std::string input = stdin_path.empty() ? "/dev/null" : stdin_path.string();
    const int in_code =
        posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, input.c_str(), O_RDONLY, 0);
    if (in_code) fail(args.front().c_str(), in_code);

    if (!stdout_path.empty()) {
        const int out_code = posix_spawn_file_actions_addopen(
            &actions, STDOUT_FILENO, stdout_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (out_code) fail(args.front().c_str(), out_code);
    }

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);

    pid_t child = 0;
    const int spawn_code = posix_spawnp(&child, argv[0], &actions, nullptr, argv.data(), environ);
    if (spawn_code) fail(args.front().c_str(), spawn_code);

    int status = 0;
    while (waitpid(child, &status, 0) < 0) {
        if (errno != EINTR) fail(args.front().c_str(), errno);
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status)) {
        throw std::runtime_error(args.front() + " failed");
    }
}

}  // namespace vidu::platform
