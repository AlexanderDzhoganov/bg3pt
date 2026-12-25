#include "ngx.hpp"
#include "state.hpp"
#include <MinHook.h>
#include <bit>
#include <windows.h>

namespace pt::ngx {
namespace {
Api functions;
decltype(&NVSDK_NGX_VULKAN_CreateFeature) create0{};
decltype(&NVSDK_NGX_VULKAN_CreateFeature1) create1{};
thread_local bool internal{};
thread_local VkDevice explicitDevice{};
struct Call {
    Call() { internal = true; }
    ~Call() {
        internal = false;
        explicitDevice = nullptr;
    }
};

Result NVSDK_CONV invoke(VkCommandBuffer cb, NVSDK_NGX_Feature f, Params* p, Handle** h) {
    if (explicitDevice && create1)
        return create1(explicitDevice, cb, f, p, h);
    return create0(cb, f, p, h);
}
Result NVSDK_CONV createHook(VkCommandBuffer cb, NVSDK_NGX_Feature f, Params* p, Handle** h) {
    if (internal)
        return create0(cb, f, p, h);
    Call scope;
    return create(cb, f, p, h);
}
Result NVSDK_CONV createDeviceHook(VkDevice device, VkCommandBuffer cb, NVSDK_NGX_Feature f, Params* p,
                                   Handle** h) {
    if (internal)
        return create1(device, cb, f, p, h);
    Call scope;
    explicitDevice = device;
    return create(cb, f, p, h);
}
Result NVSDK_CONV evaluateHook(VkCommandBuffer cb, const Handle* h, const Params* p,
                               PFN_NVSDK_NGX_ProgressCallback_C callback) {
    if (internal)
        return functions.evaluate(cb, h, p, callback);
    Call scope;
    return evaluate(cb, h, p, callback);
}
Result NVSDK_CONV releaseHook(Handle* h) {
    if (internal)
        return functions.release(h);
    Call scope;
    return release(h);
}
} // namespace

Api& api() {
    return functions;
}
void connectWindows() {
    // Operate only in an opted-in Vulkan game process. The driver's NGX
    // entry points can be loaded later than the initial VkDevice creation.
    static std::mutex guard;
    static std::atomic<bool> finished{};
    if (finished.load(std::memory_order_acquire))
        return;
    HMODULE loader = GetModuleHandleW(L"_nvngx.dll");
    if (!loader)
        return;
    std::lock_guard lock(guard);
    if (finished.load(std::memory_order_relaxed))
        return;
    struct Completion {
        std::atomic<bool>& flag;
        ~Completion() { flag.store(true, std::memory_order_release); }
    } completion{finished};
    auto get = [loader](const char* name) { return GetProcAddress(loader, name); };
    functions.allocate =
        std::bit_cast<decltype(functions.allocate)>(get("NVSDK_NGX_VULKAN_AllocateParameters"));
    functions.destroy = std::bit_cast<decltype(functions.destroy)>(get("NVSDK_NGX_VULKAN_DestroyParameters"));
    functions.capabilities =
        std::bit_cast<decltype(functions.capabilities)>(get("NVSDK_NGX_VULKAN_GetCapabilityParameters"));
    auto targets =
        std::array{get("NVSDK_NGX_VULKAN_CreateFeature"), get("NVSDK_NGX_VULKAN_CreateFeature1"),
                   get("NVSDK_NGX_VULKAN_EvaluateFeature"), get("NVSDK_NGX_VULKAN_ReleaseFeature")};
    for (auto addr : targets)
        if (!addr) {
            log("NGX Vulkan interface incomplete");
            return;
        }
    HMODULE layer{};
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                            reinterpret_cast<LPCWSTR>(&connectWindows), &layer))
        return;
    if (MH_Initialize() != MH_OK) {
        log("Windows NGX adapter init failed");
        return;
    }
    LPVOID hooks[] = {reinterpret_cast<void*>(&createHook), reinterpret_cast<void*>(&createDeviceHook),
                      reinterpret_cast<void*>(&evaluateHook), reinterpret_cast<void*>(&releaseHook)};
    LPVOID originals[4]{};
    auto rollback = [&] {
        for (size_t j = 0; j < 4; ++j)
            if (originals[j])
                MH_RemoveHook(reinterpret_cast<void*>(targets[j]));
        MH_Uninitialize();
    };
    for (size_t j = 0; j < 4; ++j) {
        auto target = reinterpret_cast<void*>(targets[j]);
        if (MH_CreateHook(target, hooks[j], &originals[j]) != MH_OK || MH_QueueEnableHook(target) != MH_OK) {
            log("NGX adapter rejected entry %u", u32(j));
            rollback();
            return;
        }
    }
    create0 = reinterpret_cast<decltype(create0)>(originals[0]);
    create1 = reinterpret_cast<decltype(create1)>(originals[1]);
    functions.create = invoke;
    functions.evaluate = reinterpret_cast<decltype(functions.evaluate)>(originals[2]);
    functions.release = reinterpret_cast<decltype(functions.release)>(originals[3]);
    if (MH_ApplyQueued() != MH_OK) {
        log("NGX adapter failed to start");
        rollback();
        return;
    }
    log("Windows NGX adapter active");
}
} // namespace pt::ngx
