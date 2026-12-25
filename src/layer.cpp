#include "hooks.hpp"
#include "render.hpp"
#ifdef _WIN32
#include "ngx.hpp"
#endif
#include <cstdarg>
#include <cstdlib>

namespace pt {
namespace {
struct Instance {
    VkInstance handle{};
    PFN_vkGetInstanceProcAddr next{};
    PFN_GetPhysicalDeviceProcAddr physical{};
    bool active = false;
    u32 apiVersion{};
    u32 gameBuild{};
};

struct Registry {
    std::shared_mutex mutex;
    Map<void*, Instance> instances;
    Map<void*, std::unique_ptr<Device>> devices;
    std::atomic<u64> epoch{1};
};
Registry& registry() {
    static Registry reg;
    return reg;
}

Instance instanceFor(void* key) {
    auto& r = registry();
    std::shared_lock lock(r.mutex);
    if (auto p = lookup(r.instances, key))
        return *p;
    return {};
}

template <class T> T* findLink(const void* chain, VkStructureType type, VkLayerFunction fn) {
    for (auto node = (const VkBaseInStructure*)chain; node; node = node->pNext) {
        if (node->sType == type && reinterpret_cast<const T*>(node)->function == fn)
            return (T*)node;
    }
    return nullptr;
}

VkResult VKAPI_CALL createInstance(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* alloc,
                                   VkInstance* out) {
    auto link = findLink<VkLayerInstanceCreateInfo>(
        info->pNext, VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO, VK_LAYER_LINK_INFO);
    if (!link || !link->u.pLayerInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    Instance i;
    i.next = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    i.physical = link->u.pLayerInfo->pfnNextGetPhysicalDeviceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    auto create = reinterpret_cast<PFN_vkCreateInstance>(i.next(nullptr, "vkCreateInstance"));
    if (!create)
        return VK_ERROR_INITIALIZATION_FAILED;
    auto app = info->pApplicationInfo;
    const char* name = app && app->pApplicationName ? app->pApplicationName : "";
    i.apiVersion = app ? app->apiVersion : VK_API_VERSION_1_0;
    i.active = std::strcmp(name, "Baldur's Gate 3") == 0 || envInt("BG3PT_SELFTEST");
    if (i.active)
        log("instance %s engine=%u api=%u.%u", name, app ? app->engineVersion : 0,
            VK_API_VERSION_MAJOR(i.apiVersion), VK_API_VERSION_MINOR(i.apiVersion));
    auto ci = *info;
    VkApplicationInfo application{};
    if (app) {
        application = *app;
        i.gameBuild = app->engineVersion;
        if (i.active && envInt("BG3PT_RT")) {
            application.apiVersion = std::max(app->apiVersion, VK_API_VERSION_1_2);
            i.apiVersion = application.apiVersion;
            ci.pApplicationInfo = &application;
        }
    }
    VkResult result = create(&ci, alloc, out);
    if (result == VK_SUCCESS) {
        i.handle = *out;
        auto& r = registry();
        std::unique_lock lock(r.mutex);
        r.instances[dispatchKey(*out)] = i;
    }
    return result;
}
void VKAPI_CALL destroyInstance(VkInstance h, const VkAllocationCallbacks* a) {
    if (!h)
        return;
    auto& r = registry();
    const auto key = dispatchKey(h);
    auto i = instanceFor(key);
    auto destroy = reinterpret_cast<PFN_vkDestroyInstance>(i.next(h, "vkDestroyInstance"));
    {
        std::unique_lock lock(r.mutex);
        r.instances.erase(key);
    }
    destroy(h, a);
}

VkResult VKAPI_CALL createDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo* info,
                                 const VkAllocationCallbacks* alloc, VkDevice* out) {
    auto link = findLink<VkLayerDeviceCreateInfo>(info->pNext, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO,
                                                  VK_LAYER_LINK_INFO);
    if (!link || !link->u.pLayerInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    auto i = instanceFor(dispatchKey(physical));
    if (!i.handle)
        return VK_ERROR_INITIALIZATION_FAILED;
    auto d = std::make_unique<Device>();
    d->instance = i.handle;
    d->physical = physical;
    d->active = i.active;
    d->vk.gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    d->vk.gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    auto cb = findLink<VkLayerDeviceCreateInfo>(info->pNext, VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO,
                                                VK_LOADER_DATA_CALLBACK);
    if (cb)
        d->vk.setLoaderData = cb->u.pfnSetDeviceLoaderData;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    auto create = reinterpret_cast<PFN_vkCreateDevice>(d->vk.gipa(i.handle, "vkCreateDevice"));
    if (!create)
        return VK_ERROR_INITIALIZATION_FAILED;
    reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(i.next(i.handle, "vkGetPhysicalDeviceProperties"))(
        physical, &d->props);
    reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        i.next(i.handle, "vkGetPhysicalDeviceMemoryProperties"))(physical, &d->memProps);
    if (d->active) {
        log("device %s timestampPeriod=%.3f", d->props.deviceName, d->props.limits.timestampPeriod);
        for (u32 j = 0; j < info->enabledExtensionCount; ++j)
            log("device extension %s", info->ppEnabledExtensionNames[j]);
        for (auto p = (const VkBaseInStructure*)info->pNext; p; p = p->pNext)
            log("device structure %d", (int)p->sType);
        for (u32 j = 0; j < info->queueCreateInfoCount; j++)
            log("queue family=%u count=%u", info->pQueueCreateInfos[j].queueFamilyIndex,
                info->pQueueCreateInfos[j].queueCount);
    }
    d->gameBuild = i.gameBuild;
    auto ci = *info;
    std::vector<const char*> names;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceBufferDeviceAddressFeatures addr{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};
    if (d->active && envInt("BG3PT_RT") && d->props.apiVersion >= VK_API_VERSION_1_2 &&
        i.apiVersion >= VK_API_VERSION_1_2) {
        auto list = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
            i.next(i.handle, "vkEnumerateDeviceExtensionProperties"));
        auto query = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            i.next(i.handle, "vkGetPhysicalDeviceFeatures2"));
        u32 count = 0;
        list(physical, nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> exts(count);
        list(physical, nullptr, &count, exts.data());
        auto supported = [&](const char* n) {
            return std::any_of(exts.begin(), exts.end(),
                               [&](auto& e) { return std::strcmp(e.extensionName, n) == 0; });
        };
        const char* needed[] = {"VK_KHR_acceleration_structure", "VK_KHR_ray_query",
                                "VK_KHR_deferred_host_operations", "VK_EXT_transform_feedback"};
        // The game can request core addresses on one driver and EXT on
        // another. Never duplicate a structure in the application's chain
        // or mutate a feature it explicitly disabled.
        bool clean = true, hasAddr = false, hasAs = false, hasRq = false, hasXfb = false;
        for (auto node = static_cast<const VkBaseInStructure*>(ci.pNext); node; node = node->pNext) {
            const auto t = node->sType;
            if (t == addr.sType) {
                hasAddr = true;
                clean &= reinterpret_cast<const VkPhysicalDeviceBufferDeviceAddressFeatures*>(node)
                             ->bufferDeviceAddress != 0;
            } else if (t == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
                hasAddr = true;
                clean &=
                    reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(node)->bufferDeviceAddress != 0;
            } else if (t == as.sType) {
                hasAs = true;
                clean &= reinterpret_cast<const VkPhysicalDeviceAccelerationStructureFeaturesKHR*>(node)
                             ->accelerationStructure != 0;
            } else if (t == rq.sType) {
                hasRq = true;
                clean &= reinterpret_cast<const VkPhysicalDeviceRayQueryFeaturesKHR*>(node)->rayQuery != 0;
            } else if (t == xfb.sType) {
                hasXfb = true;
                clean &= reinterpret_cast<const VkPhysicalDeviceTransformFeedbackFeaturesEXT*>(node)
                             ->transformFeedback != 0;
            }
        }
        if (clean && query && std::all_of(std::begin(needed), std::end(needed), supported)) {
            VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            f.pNext = &as;
            as.pNext = &rq;
            rq.pNext = &addr;
            addr.pNext = &xfb;
            query(physical, &f);
            if (as.accelerationStructure && rq.rayQuery && addr.bufferDeviceAddress &&
                xfb.transformFeedback) {
                if (ci.enabledExtensionCount)
                    names.assign(ci.ppEnabledExtensionNames,
                                 ci.ppEnabledExtensionNames + ci.enabledExtensionCount);
                for (const char* n : needed) {
                    if (std::none_of(names.begin(), names.end(),
                                     [&](const char* other) { return !std::strcmp(n, other); }))
                        names.push_back(n);
                }
                // Use core 1.2 BDA without adding the KHR extension name,
                // which conflicts with the EXT name used on NVIDIA.
                auto prepend = [&](auto& node, bool provided) {
                    if (provided)
                        return;
                    node = {node.sType, const_cast<void*>(ci.pNext), VK_TRUE};
                    ci.pNext = &node;
                };
                prepend(xfb, hasXfb);
                prepend(addr, hasAddr);
                prepend(rq, hasRq);
                prepend(as, hasAs);
                ci.enabledExtensionCount = (u32)names.size();
                ci.ppEnabledExtensionNames = names.data();
                d->rt = d->xfb = true;
            }
        }
        log("API %u.%u, ray query=%d transform feedback=%d", VK_API_VERSION_MAJOR(i.apiVersion),
            VK_API_VERSION_MINOR(i.apiVersion), d->rt, d->xfb);
    }
    auto rc = create(physical, &ci, alloc, out);
    if (rc != VK_SUCCESS) {
        log("createDevice failed %d", rc);
        return rc;
    }
    d->handle = *out;
    d->vk.load(*out);
    if (d->rt && d->xfb && (i.gameBuild == 7854485 || envInt("BG3PT_SELFTEST"))) {
        VkPhysicalDeviceAccelerationStructurePropertiesKHR accel{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &accel};
        auto read = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            i.next(i.handle, "vkGetPhysicalDeviceProperties2"));
        read(physical, &props);
        d->scratchAlignment = accel.minAccelerationStructureScratchOffsetAlignment;
        d->renderer = std::make_shared<Renderer>(*d);
#ifdef _WIN32
        ngx::connectWindows();
#endif
        log("BG3PT initialized mode=%d", d->renderer->mode.load());
    }
    auto& r = registry();
    std::unique_lock lock(r.mutex);
    r.devices[dispatchKey(*out)] = std::move(d);
    ++r.epoch;
    return rc;
}

PFN_vkVoidFunction findDeviceHook(const char* sym) {
#define HOOK(name)                                                                                           \
    if (!std::strcmp(sym, "vk" #name))                                                                       \
        return reinterpret_cast<PFN_vkVoidFunction>(&on##name);
#include "intercepts.inc"
#undef HOOK
    return nullptr;
}
PFN_vkVoidFunction VKAPI_CALL getDeviceProcAddr(VkDevice h, const char* name) {
    if (!h || !name)
        return nullptr;
    auto& d = dev(h);
    auto p = d.vk.gdpa(h, name);
    if (!p)
        return nullptr;
    if (!std::strcmp(name, "vkGetDeviceProcAddr"))
        return reinterpret_cast<PFN_vkVoidFunction>(&getDeviceProcAddr);
    if (d.active || !std::strcmp(name, "vkDestroyDevice"))
        if (auto hook = findDeviceHook(name))
            return hook;
    return p;
}
PFN_vkVoidFunction VKAPI_CALL getInstanceProcAddr(VkInstance h, const char* name) {
    if (!name)
        return nullptr;
    if (!std::strcmp(name, "vkCreateInstance"))
        return reinterpret_cast<PFN_vkVoidFunction>(&createInstance);
    if (!std::strcmp(name, "vkGetInstanceProcAddr"))
        return reinterpret_cast<PFN_vkVoidFunction>(&getInstanceProcAddr);
    if (!std::strcmp(name, "vkGetDeviceProcAddr"))
        return reinterpret_cast<PFN_vkVoidFunction>(&getDeviceProcAddr);
    if (!h)
        return nullptr;
    if (!std::strcmp(name, "vkCreateDevice"))
        return reinterpret_cast<PFN_vkVoidFunction>(&createDevice);
    if (!std::strcmp(name, "vkDestroyInstance"))
        return reinterpret_cast<PFN_vkVoidFunction>(&destroyInstance);
    auto i = instanceFor(dispatchKey(h));
    if (!i.next)
        return nullptr;
    auto p = i.next(h, name);
    if (p && (i.active || !std::strcmp(name, "vkDestroyDevice")))
        if (auto hook = findDeviceHook(name))
            return hook;
    return p;
}
PFN_vkVoidFunction VKAPI_CALL getPhysicalProcAddr(VkInstance h, const char* name) {
    if (!h)
        return nullptr;
    auto i = instanceFor(dispatchKey(h));
    return i.physical ? i.physical(h, name) : nullptr;
}
} // namespace

Device& deviceFor(void* key) {
    auto& reg = registry();
    struct Cached {
        u64 epoch;
        void* key;
        Device* device;
    };
    static thread_local Cached current{};
    if (current.key == key && current.epoch == reg.epoch.load(std::memory_order_acquire))
        return *current.device;
    std::shared_lock lock(reg.mutex);
    auto p = lookup(reg.devices, key);
    if (!p) {
        log("unrecognized device dispatch");
        std::abort();
    }
    current = {reg.epoch.load(), key, p->get()};
    return *current.device;
}

void VKAPI_CALL onDestroyDevice(VkDevice h, const VkAllocationCallbacks* a) {
    if (!h)
        return;
    auto& reg = registry();
    const auto key = dispatchKey(h);
    auto& d = dev(h);
    if (d.active) {
        log("closing after %llu presents", id(d.frame.load()));
        d.commands.clear();
        d.pipelines.clear();
        d.extended.clear();
        d.renderer.reset();
        d.trace.probe.reset();
        if (d.trace.frameQueries)
            d.vk.DestroyQueryPool(h, d.trace.frameQueries, nullptr);
        if (d.trace.queries)
            d.vk.DestroyQueryPool(h, d.trace.queries, nullptr);
    }
    auto destroy = d.vk.DestroyDevice;
    {
        std::unique_lock lock(reg.mutex);
        reg.devices.erase(key);
        ++reg.epoch;
    }
    destroy(h, a);
}

int envInt(const char* name, int fallback) {
    const char* s = std::getenv(name);
    return s ? std::atoi(s) : fallback;
}
const fs::path& binaryDir() {
    static const fs::path dir = [] {
#ifdef _WIN32
        auto bin = _wgetenv(L"BG3PT_BIN");
#else
        auto bin = std::getenv("BG3PT_BIN");
#endif
        return bin && *bin ? fs::path(bin) : fs::path(".");
    }();
    return dir;
}
const fs::path& dataDir() {
    static const fs::path dir = [] {
#ifdef _WIN32
        auto path = _wgetenv(L"BG3PT_DATA");
#else
        auto path = std::getenv("BG3PT_DATA");
#endif
        std::error_code ec;
        auto out = path && *path ? fs::path(path) : fs::temp_directory_path(ec) / "bg3pt";
        fs::create_directories(out, ec);
        return out;
    }();
    return dir;
}
void log(const char* fmt, ...) {
    static std::mutex mutex;
    static const auto epoch = Clock::now();
    std::lock_guard lock(mutex);
    static auto file = [] {
        auto path = dataDir() / "bg3pt.log";
#ifdef _WIN32
        return _wfopen(path.c_str(), envInt("BG3PT_TEST_LAYER") ? L"a" : L"w");
#else
        return std::fopen(path.c_str(), envInt("BG3PT_TEST_LAYER") ? "a" : "w");
#endif
    }();
    if (!file)
        return;
    std::fprintf(file, "%10.3f ", std::chrono::duration<double>(Clock::now() - epoch).count());
    va_list list;
    va_start(list, fmt);
    std::vfprintf(file, fmt, list);
    va_end(list);
    std::fputc('\n', file);
    std::fflush(file);
}
} // namespace pt

extern "C" PUBLIC VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* p) {
    if (!p || p->loaderLayerInterfaceVersion < 2)
        return VK_ERROR_INITIALIZATION_FAILED;
    p->loaderLayerInterfaceVersion = 2;
    p->pfnGetInstanceProcAddr = pt::getInstanceProcAddr;
    p->pfnGetDeviceProcAddr = pt::getDeviceProcAddr;
    p->pfnGetPhysicalDeviceProcAddr = pt::getPhysicalProcAddr;
    return VK_SUCCESS;
}
