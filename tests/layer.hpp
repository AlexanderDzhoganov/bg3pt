#pragma once
#include "state.hpp"
#include <bit>
#include <cstdlib>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace test {
// Exercise the installed binary and loader ABI without system registration or
// relying on VK_LAYER_PATH in elevated or automated test sessions. Dispatch
// below this layer still goes through the real loader, validation and driver.
struct Layer {
    bool active = pt::envInt("BG3PT_TEST_LAYER");
    VkNegotiateLayerInterface api{LAYER_NEGOTIATE_INTERFACE_STRUCT, nullptr, 2};
#ifdef _WIN32
    HMODULE library{};
#else
    void* library{};
#endif
    Layer() {
        if (!active) {
            api.pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
            api.pfnGetDeviceProcAddr = vkGetDeviceProcAddr;
            return;
        }
#ifdef _WIN32
        auto dir = _wgetenv(L"BG3PT_BIN");
#else
        auto dir = std::getenv("BG3PT_BIN");
#endif
        if (!dir || !*dir || !pt::envInt("BG3PT_SELFTEST") || !pt::envInt("BG3PT_RT"))
            throw std::runtime_error("direct layer test requires BG3PT_BIN, BG3PT_SELFTEST=1, BG3PT_RT=1");
        auto root = pt::fs::absolute(pt::fs::path(dir));
        constexpr char symbol[] = "vkNegotiateLoaderLayerInterfaceVersion";
#ifdef _WIN32
        library = LoadLibraryW((root / "bg3pt.dll").c_str());
        auto proc = library ? GetProcAddress(library, symbol) : nullptr;
#else
        library = dlopen((root / "bg3pt.so").c_str(), RTLD_NOW | RTLD_LOCAL);
        auto proc = library ? dlsym(library, symbol) : nullptr;
#endif
        auto negotiate = std::bit_cast<PFN_vkNegotiateLoaderLayerInterfaceVersion>(proc);
        if (!negotiate || negotiate(&api) != VK_SUCCESS || api.loaderLayerInterfaceVersion != 2 ||
            !api.pfnGetInstanceProcAddr || !api.pfnGetDeviceProcAddr || !api.pfnGetPhysicalDeviceProcAddr)
            throw std::runtime_error("bg3pt layer negotiation failed");
    }
    Layer(const Layer&) = delete;
    ~Layer() {
        if (library) {
#ifdef _WIN32
            FreeLibrary(library);
#else
            dlclose(library);
#endif
        }
    }
    static VkResult VKAPI_CALL nextInstance(const VkInstanceCreateInfo* info,
                                            const VkAllocationCallbacks* alloc, VkInstance* out) {
        auto ci = *info;
        auto link = static_cast<const VkLayerInstanceCreateInfo*>(ci.pNext);
        if (!link || link->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO || link->u.pLayerInfo ||
            ci.pApplicationInfo->apiVersion < VK_API_VERSION_1_2)
            return VK_ERROR_INITIALIZATION_FAILED;
        ci.pNext = link->pNext;
        return vkCreateInstance(&ci, alloc, out);
    }
    static VkResult VKAPI_CALL nextDevice(VkPhysicalDevice gpu, const VkDeviceCreateInfo* info,
                                          const VkAllocationCallbacks* alloc, VkDevice* out) {
        for (auto node = static_cast<const VkBaseInStructure*>(info->pNext); node; node = node->pNext) {
            if (node->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
                continue;
            auto f = const_cast<VkPhysicalDeviceFeatures2*>(
                reinterpret_cast<const VkPhysicalDeviceFeatures2*>(node));
            auto link = static_cast<VkLayerDeviceCreateInfo*>(f->pNext);
            if (!link || link->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO || link->u.pLayerInfo)
                break;
            f->pNext = nullptr;
            auto result = vkCreateDevice(gpu, info, alloc, out);
            f->pNext = link;
            return result;
        }
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    static PFN_vkVoidFunction VKAPI_CALL next(VkInstance h, const char* name) {
        if (!std::strcmp(name, "vkCreateInstance"))
            return reinterpret_cast<PFN_vkVoidFunction>(&nextInstance);
        if (!std::strcmp(name, "vkCreateDevice"))
            return reinterpret_cast<PFN_vkVoidFunction>(&nextDevice);
        return vkGetInstanceProcAddr(h, name);
    }
    VkResult instance(VkInstanceCreateInfo ci, VkInstance* out) {
        if (!active)
            return vkCreateInstance(&ci, nullptr, out);
        VkLayerInstanceLink link{nullptr, next};
        VkLayerInstanceCreateInfo layer{VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO, ci.pNext,
                                        VK_LAYER_LINK_INFO};
        layer.u.pLayerInfo = &link;
        ci.pNext = &layer;
        auto create =
            reinterpret_cast<PFN_vkCreateInstance>(api.pfnGetInstanceProcAddr(nullptr, "vkCreateInstance"));
        return create(&ci, nullptr, out);
    }
    VkResult device(pt::Device& d, VkDeviceCreateInfo ci, VkPhysicalDeviceFeatures2 features,
                    bool appExtensions = false, bool indexedImages = false) {
        if (!active)
            return vkCreateDevice(d.physical, &ci, nullptr, &d.handle);
        VkLayerDeviceLink link{nullptr, next, vkGetDeviceProcAddr};
        VkLayerDeviceCreateInfo layer{VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO, nullptr,
                                      VK_LAYER_LINK_INFO};
        layer.u.pLayerInfo = &link;
        // The game does not request acceleration structures. All additional
        // features and extensions must be negotiated by the actual binary.
        const char* push = VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME;
        if (!appExtensions) {
            ci.ppEnabledExtensionNames = &push;
            ci.enabledExtensionCount = 1;
        }
        features.pNext = &layer;
        ci.pNext = &features;
        VkPhysicalDeviceBufferDeviceAddressFeatures addr{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &features, VK_TRUE};
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                             &features};
        if (auto requested = std::getenv("BG3PT_TEST_ADDRESSES"); requested && !appExtensions) {
            if (*requested == '1')
                ci.pNext = &addr;
            if (*requested == '2') {
                v12.bufferDeviceAddress = VK_TRUE;
                ci.pNext = &v12;
            }
        }
        VkPhysicalDeviceDescriptorIndexingFeatures indexing{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
        if (indexedImages) {
            // The game requests nonuniform images. Keep the two Vulkan
            // feature encodings separate when testing its device chain.
            if (ci.pNext == &v12) {
                v12.descriptorIndexing = VK_TRUE;
                v12.runtimeDescriptorArray = v12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
            } else {
                indexing.pNext = const_cast<void*>(ci.pNext);
                indexing.runtimeDescriptorArray = indexing.shaderSampledImageArrayNonUniformIndexing =
                    VK_TRUE;
                ci.pNext = &indexing;
            }
        }
        auto create =
            reinterpret_cast<PFN_vkCreateDevice>(api.pfnGetInstanceProcAddr(d.instance, "vkCreateDevice"));
        return create(d.physical, &ci, nullptr, &d.handle);
    }
};
} // namespace test
