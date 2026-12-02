#include <cstddef>
#include <dlfcn.h>
#include <new>

namespace {
using Kernel = void (*)(float*);
struct Library {
    void* image;
    Kernel kernel;
};
}

extern "C" {
void* tc_open(const char* path) {
    auto image = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!image) return nullptr;
    auto kernel = reinterpret_cast<Kernel>(dlsym(image, "kernel"));
    if (kernel) {
        auto library = new (std::nothrow) Library{image, kernel};
        if (library) return library;
    }
    dlclose(image);
    return nullptr;
}
const char* tc_error() { return dlerror(); }
void tc_close(void* handle) {
    auto library = static_cast<Library*>(handle);
    dlclose(library->image);
    delete library;
}
int tc_run(void* handle, float* arena) {
    static_cast<Library*>(handle)->kernel(arena);
    return 1;
}
void tc_run_many(void* const* handles, std::size_t count, float* arena) {
    for (std::size_t i = 0; i < count; ++i)
        static_cast<Library*>(handles[i])->kernel(arena);
}
}
