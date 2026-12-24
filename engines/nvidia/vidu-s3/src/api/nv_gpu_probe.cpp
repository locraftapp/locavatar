#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstring>

static void print_json_escaped(const char* s) {
    std::putchar('"');
    if (s) {
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
            switch (*p) {
                case '"':  std::fputs("\\\"", stdout); break;
                case '\\': std::fputs("\\\\", stdout); break;
                case '\b': std::fputs("\\b", stdout); break;
                case '\f': std::fputs("\\f", stdout); break;
                case '\n': std::fputs("\\n", stdout); break;
                case '\r': std::fputs("\\r", stdout); break;
                case '\t': std::fputs("\\t", stdout); break;
                default:
                    if (*p < 0x20) {
                        std::printf("\\u%04x", static_cast<unsigned>(*p));
                    } else {
                        std::putchar(static_cast<int>(*p));
                    }
                    break;
            }
        }
    }
    std::putchar('"');
}

int main() {
    int driver_ver = 0;
    int runtime_ver = 0;
    (void)cudaDriverGetVersion(&driver_ver);
    (void)cudaRuntimeGetVersion(&runtime_ver);

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        const char* msg = (err != cudaSuccess) ? cudaGetErrorString(err) : "no NVIDIA CUDA device detected";
        std::printf(
            "{\"ok\":false,\"driver_version\":%d,\"runtime_version\":%d,\"device_count\":%d,\"error_code\":%d,\"error\":",
            driver_ver,
            runtime_ver,
            count,
            static_cast<int>(err));
        print_json_escaped(msg);
        std::fputs(",\"devices\":[]}\n", stdout);
        return 0;
    }

    std::printf(
        "{\"ok\":true,\"driver_version\":%d,\"runtime_version\":%d,\"device_count\":%d,\"devices\":[",
        driver_ver,
        runtime_ver,
        count);

    int emitted = 0;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
            continue;
        }
        if (emitted > 0) {
            std::putchar(',');
        }
        std::printf("{\"index\":%d,\"name\":", i);
        print_json_escaped(prop.name);
        std::printf(
            ",\"sm\":\"sm_%d%d\",\"major\":%d,\"minor\":%d,\"total_global_mem\":%llu,\"multi_processor_count\":%d}",
            prop.major,
            prop.minor,
            prop.major,
            prop.minor,
            static_cast<unsigned long long>(prop.totalGlobalMem),
            prop.multiProcessorCount);
        ++emitted;
    }
    std::fputs("]}\n", stdout);
    return 0;
}
