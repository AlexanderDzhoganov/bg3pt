#pragma once
#include "dispatch.hpp"
#include <nvsdk_ngx_defs_dlssd.h>
#include <nvsdk_ngx_vk.h>
#include <string_view>

namespace pt::ngx {
using Params = NVSDK_NGX_Parameter;
using Handle = NVSDK_NGX_Handle;
using Result = NVSDK_NGX_Result;
// Super Resolution and Ray Reconstruction have separate preset enums.
// F is NVIDIA's RR2 transformer. K is an SR preset and has no RR equivalent.
using RRPreset = NVSDK_NGX_RayReconstruction_Hint_Render_Preset;
struct RRRequest {
    RRPreset value;
    const char* name;
    bool valid = true;
};
constexpr RRRequest rrRequest(const char* overrideValue) {
    std::string_view value = overrideValue ? overrideValue : "";
    if (value == "0")
        return {NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default, "auto"};
    if (value == "4" || value == "D" || value == "d")
        return {NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D, "D"};
    if (value == "5" || value == "E" || value == "e")
        return {NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E, "E"};
    return {NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F, "F",
            value.empty() || value == "6" || value == "F" || value == "f"};
}
constexpr const char* rrHint(int quality) {
    switch (quality) {
    case NVSDK_NGX_PerfQuality_Value_DLAA:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA;
    case NVSDK_NGX_PerfQuality_Value_MaxQuality:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality;
    case NVSDK_NGX_PerfQuality_Value_Balanced:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced;
    case NVSDK_NGX_PerfQuality_Value_MaxPerf:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance;
    case NVSDK_NGX_PerfQuality_Value_UltraPerformance:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance;
    case NVSDK_NGX_PerfQuality_Value_UltraQuality:
        return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraQuality;
    default:
        return nullptr;
    }
}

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
