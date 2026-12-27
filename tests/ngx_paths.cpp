// Stand-in for the game's NGX client. The launcher test loads this after
// the layer, so Init reaches it through the real RTLD_NEXT dispatch.
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

// NGX requires the Vulkan types above.
#include <nvsdk_ngx_vk.h>

namespace {
std::wstring wide(const std::filesystem::path& path) {
    auto chars = path.u32string();
    return {chars.begin(), chars.end()};
}
constexpr wchar_t existing[] = L"/original path";
void NVSDK_CONV sink(const char*, NVSDK_NGX_Logging_Level, NVSDK_NGX_Feature) {
}
} // namespace

extern "C" NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init(
    unsigned long long app, const wchar_t*, VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr,
    PFN_vkGetDeviceProcAddr, const NVSDK_NGX_FeatureCommonInfo* info, NVSDK_NGX_Version version) {
    if (!info || version != NVSDK_NGX_Version_API || app > 2)
        return NVSDK_NGX_Result_Fail;
    auto binary = wide(std::filesystem::read_symlink("/proc/self/exe").parent_path());
    std::vector<std::wstring> expected;
    if (app) {
        if (info->LoggingInfo.LoggingCallback != sink)
            return NVSDK_NGX_Result_Fail;
        expected.emplace_back(existing);
    }
    expected.push_back(binary);
    if (auto directory = std::getenv("BG3PT_NGX_DIR")) {
        auto prefer = std::getenv("BG3PT_NGX_FIRST");
        auto path = wide(directory);
        if (prefer && std::atoi(prefer) == 1)
            expected.insert(expected.begin(), path);
        else
            expected.push_back(path);
    }
    auto [list, count] = info->PathListInfo;
    if (!list || count != expected.size())
        return NVSDK_NGX_Result_Fail;
    for (unsigned i = 0; i < count; ++i)
        if (!list[i] || list[i] != expected[i])
            return NVSDK_NGX_Result_Fail;
    return NVSDK_NGX_Result_Success;
}

extern "C" int checkPaths(decltype(&NVSDK_NGX_VULKAN_Init) init) {
    auto binary = wide(std::filesystem::read_symlink("/proc/self/exe").parent_path());
    const wchar_t* original[] = {existing, binary.c_str()};
    for (unsigned count = 0; count <= 2; ++count) {
        NVSDK_NGX_FeatureCommonInfo info{};
        info.PathListInfo = {original, count};
        info.LoggingInfo.LoggingCallback = sink;
        auto result = init(count, L".", nullptr, nullptr, nullptr, nullptr, nullptr, count ? &info : nullptr,
                           NVSDK_NGX_Version_API);
        if (result != NVSDK_NGX_Result_Success || info.PathListInfo.Length != count ||
            info.PathListInfo.Path != original)
            return int(count + 1);
    }
    return 0;
}
