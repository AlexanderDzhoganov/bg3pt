// Exercise a portable build with just glibc and libdl. Driver calls are
// tested separately in tests/vulkan.cpp.
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    const char *names[] = {"vkNegotiateLoaderLayerInterfaceVersion", "NVSDK_NGX_VULKAN_Init",
                           "NVSDK_NGX_VULKAN_CreateFeature",
                           "NVSDK_NGX_VULKAN_EvaluateFeature_C", "NVSDK_NGX_VULKAN_ReleaseFeature"};
    for (int i = 0; i < 10; ++i) {
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            fprintf(stderr, "%s\n", dlerror());
            return 1;
        }
        for (size_t j = 0; j < sizeof(names) / sizeof(*names); ++j) {
            if (!dlsym(lib, names[j])) {
                fprintf(stderr, "%s\n", dlerror());
                return 1;
            }
        }
        if (dlclose(lib))
            return 1;
    }
    puts("Verified Linux layer exports and repeated load/unload");
    return 0;
}
