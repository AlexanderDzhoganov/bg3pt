#pragma once
#include "dispatch.hpp"
#include <nvsdk_ngx_vk.h>

namespace pt::ngx {
using Params = NVSDK_NGX_Parameter;
using Handle = NVSDK_NGX_Handle;
using Result = NVSDK_NGX_Result;
struct Api {
    decltype(&NVSDK_NGX_VULKAN_CreateFeature) create{};
    decltype(&NVSDK_NGX_VULKAN_CreateFeature1) create1{};
    decltype(&NVSDK_NGX_VULKAN_EvaluateFeature_C) evaluate{};
    decltype(&NVSDK_NGX_VULKAN_AllocateParameters) allocate{};
    decltype(&NVSDK_NGX_VULKAN_DestroyParameters) destroy{};
    decltype(&NVSDK_NGX_VULKAN_GetCapabilityParameters) capabilities{};
    decltype(&NVSDK_NGX_VULKAN_ReleaseFeature) release{};
};
Api& api();
#ifdef _WIN32
void connectWindows();
#endif
Result create(VkCommandBuffer, NVSDK_NGX_Feature, Params*, Handle**, VkDevice = nullptr);
Result evaluate(VkCommandBuffer, const Handle*, const Params*, PFN_NVSDK_NGX_ProgressCallback_C);
Result release(Handle*);
} // namespace pt::ngx
