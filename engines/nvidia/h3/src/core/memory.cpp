#include <cstdlib>
#include <memory>

namespace h3 {

// Simple memory management placeholder
class MemoryPool {
public:
    void* allocate(size_t bytes) {
        return malloc(bytes);
    }

    void deallocate(void* ptr) {
        free(ptr);
    }
};

} // namespace h3
