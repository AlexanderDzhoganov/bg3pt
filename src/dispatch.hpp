#pragma once
#include <vulkan/vk_layer.h>

#ifdef _WIN32
#define PUBLIC __declspec(dllexport)
#else
#define PUBLIC __attribute__((visibility("default")))
#endif

namespace pt {

struct Dispatch {
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    PFN_vkSetDeviceLoaderData setLoaderData = nullptr;
#define HOOK(name) PFN_vk##name name = nullptr;
#include "extra.inc"
#include "intercepts.inc"
#undef HOOK
    void load(VkDevice device) {
#define HOOK(name) name = reinterpret_cast<PFN_vk##name>(gdpa(device, "vk" #name));
#include "extra.inc"
#include "intercepts.inc"
#undef HOOK
    }
};
} // namespace pt
