// Exercise the layer with the official NVIDIA NGX client. On Windows
// this is a standalone MSVC host. Linux can use the installed game's
// client library. No game process, assets or Steam profile are needed.
#include "layer.hpp"
#include "ngx.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_vk.h>
#include <string>
#include <vector>

namespace pt {
int envInt(const char* name, int fallback) {
    auto x = std::getenv(name);
    return x ? std::atoi(x) : fallback;
}
} // namespace pt

namespace {
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
void check(NVSDK_NGX_Result rc, const char* message) {
    std::printf("%s = 0x%x\n", message, unsigned(rc));
    require(NVSDK_NGX_SUCCEED(rc), message);
}

// Match both BG3 paths, including its legacy Quality enum for native AA.
const bool dlaa = pt::envInt("BG3PT_TEST_DLAA") != 0;
const bool quality4k = pt::envInt("BG3PT_TEST_4K_QUALITY") != 0;
const VkExtent3D inputSize = dlaa        ? VkExtent3D{3840, 2160, 1}
                             : quality4k ? VkExtent3D{2560, 1440, 1}
                                         : VkExtent3D{1280, 720, 1};
const VkExtent3D outputSize = dlaa || quality4k ? VkExtent3D{3840, 2160, 1} : VkExtent3D{1920, 1080, 1};

struct Surface {
    VkDevice owner{};
    VkImage image{};
    VkImageView view{};
    VkDeviceMemory memory{};
    NVSDK_NGX_Resource_VK resource{};
    ~Surface() {
        if (view)
            vkDestroyImageView(owner, view, nullptr);
        if (image)
            vkDestroyImage(owner, image, nullptr);
        if (memory)
            vkFreeMemory(owner, memory, nullptr);
    }
    void create(pt::Device& d, VkCommandBuffer cmd, VkFormat format, float value, bool target = false) {
        owner = d.handle;
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = target ? outputSize : inputSize;
        ci.arrayLayers = ci.mipLevels = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        require(vkCreateImage(owner, &ci, nullptr, &image) == VK_SUCCESS, "image");
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(owner, image, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(d.physical, &props);
        for (; ai.memoryTypeIndex < props.memoryTypeCount; ++ai.memoryTypeIndex) {
            if ((req.memoryTypeBits & (1u << ai.memoryTypeIndex)) &&
                (props.memoryTypes[ai.memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                break;
        }
        require(ai.memoryTypeIndex < props.memoryTypeCount &&
                    vkAllocateMemory(owner, &ai, nullptr, &memory) == VK_SUCCESS &&
                    vkBindImageMemory(owner, image, memory, 0) == VK_SUCCESS,
                "image memory");
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = image;
        vi.format = format;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        require(vkCreateImageView(owner, &vi, nullptr, &view) == VK_SUCCESS, "view");
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.image = image;
        b.subresourceRange = vi.subresourceRange;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &b);
        VkClearColorValue clear{{value, value, value, 1}};
        vkCmdClearColorImage(cmd, image, b.newLayout, &clear, 1, &vi.subresourceRange);
        b.oldLayout = b.newLayout;
        b.newLayout = target ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcAccessMask = b.dstAccessMask;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | (target ? VK_ACCESS_SHADER_WRITE_BIT : 0);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &b);
        resource = NVSDK_NGX_Create_ImageView_Resource_VK(view, image, vi.subresourceRange, format,
                                                          ci.extent.width, ci.extent.height, target);
    }
};

struct Pixel {
    static constexpr unsigned samples = 9;
    VkDevice owner{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    ~Pixel() {
        if (buffer)
            vkDestroyBuffer(owner, buffer, nullptr);
        if (memory)
            vkFreeMemory(owner, memory, nullptr);
    }
    void create(pt::Device& d) {
        owner = d.handle;
        VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        b.size = 8 * samples;
        b.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        require(vkCreateBuffer(owner, &b, nullptr, &buffer) == VK_SUCCESS, "readback buffer");
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(owner, buffer, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(d.physical, &props);
        constexpr auto bits = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (; ai.memoryTypeIndex < props.memoryTypeCount; ++ai.memoryTypeIndex) {
            if ((req.memoryTypeBits & (1u << ai.memoryTypeIndex)) &&
                (props.memoryTypes[ai.memoryTypeIndex].propertyFlags & bits) == bits)
                break;
        }
        require(ai.memoryTypeIndex < props.memoryTypeCount &&
                    vkAllocateMemory(owner, &ai, nullptr, &memory) == VK_SUCCESS &&
                    vkBindBufferMemory(owner, buffer, memory, 0) == VK_SUCCESS,
                "readback memory");
    }
    void record(VkCommandBuffer cmd, VkImage image) {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                             &b, 0, nullptr, 0, nullptr);
        // Sample nine actual output coordinates, including its centre.
        // BG3 can use 1080p or 4K output independent of the input grid.
        std::array<VkBufferImageCopy, samples> copies{};
        for (unsigned j = 0; j < samples; ++j) {
            auto& copy = copies[j];
            copy.bufferOffset = j * 8;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageOffset = {int(outputSize.width * (1 + j % 3) / 4),
                                int(outputSize.height * (1 + j / 3) / 4), 0};
            copy.imageExtent = {1, 1, 1};
        }
        vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, buffer, samples, copies.data());
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0,
                             nullptr, 0, nullptr);
    }
    float checkOutput(bool verbose) {
        void* ptr = nullptr;
        require(vkMapMemory(owner, memory, 0, samples * 8, 0, &ptr) == VK_SUCCESS, "map output");
        unsigned short rgba[samples][4];
        std::memcpy(rgba, ptr, sizeof(rgba));
        vkUnmapMemory(owner, memory);
        if (verbose)
            std::printf("RR centre RGB");
        float maxError = 0;
        for (unsigned j = 0; j < samples; ++j) {
            for (unsigned k = 0; k < 3; ++k) {
                unsigned c = rgba[j][k], e = (c >> 10) & 31;
                require(!(c & 0x8000) && e != 31, "negative or nonfinite reconstruction");
                float v = std::ldexp(float(c & 1023) / 1024.f + float(e != 0), e ? int(e) - 15 : -14);
                if (verbose && j == samples / 2)
                    std::printf(" %.5f", v);
                maxError = std::max(maxError, std::abs(v - .2f));
            }
        }
        if (verbose)
            std::printf(" max error across %u pixels %.6f\n", samples, maxError);
        require(maxError <= 0.01f, "invalid reconstructed scene colour");
        return maxError;
    }
};

struct Host {
    test::Layer layer;
    pt::Device d;
    VkQueue queue{};
    VkCommandPool pool{};
    VkQueryPool timestamps{};
    double period{};
    unsigned validBits{};
    VkCommandBuffer cmd{};
    NVSDK_NGX_Parameter* params{};
    NVSDK_NGX_Handle* sr{};
    bool initialized{};
    static std::wstring wide(const pt::fs::path& path) {
#ifdef _WIN32
        return path.wstring();
#else
        auto value = path.u32string();
        return {value.begin(), value.end()};
#endif
    }
    const std::wstring scratch = wide(pt::fs::current_path());
#ifndef _WIN32
    std::wstring featureDirs[2];
    const wchar_t* featurePaths[2]{};
#endif
    NVSDK_NGX_FeatureCommonInfo common{};
    static void NVSDK_CONV record(const char* line, NVSDK_NGX_Logging_Level, NVSDK_NGX_Feature) {
        static std::atomic<int> count{};
        if (count.fetch_add(1) < 2000)
            std::fprintf(stderr, "%s\n", line);
    }
    ~Host() {
        if (d.handle)
            vkDeviceWaitIdle(d.handle);
        if (timestamps)
            vkDestroyQueryPool(d.handle, timestamps, nullptr);
        if (pool)
            d.vk.DestroyCommandPool(d.handle, pool, nullptr);
        if (sr)
            NVSDK_NGX_VULKAN_ReleaseFeature(sr);
        if (params)
            NVSDK_NGX_VULKAN_DestroyParameters(params);
        if (initialized) {
            std::puts("NGX shutdown");
            auto rc = NVSDK_NGX_VULKAN_Shutdown1(d.handle);
            std::printf("NGX shutdown = 0x%x\n", unsigned(rc));
        }
        if (d.handle)
            d.vk.DestroyDevice(d.handle, nullptr);
        if (d.instance)
            reinterpret_cast<PFN_vkDestroyInstance>(
                layer.api.pfnGetInstanceProcAddr(d.instance, "vkDestroyInstance"))(d.instance, nullptr);
        std::puts("renderer shutdown complete");
    }

    void open() {
        unsigned nInst = 0, nDev = 0;
        const char **instNames = nullptr, **devNames = nullptr;
        check(NVSDK_NGX_VULKAN_RequiredExtensions(&nInst, &instNames, &nDev, &devNames), "extensions");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "BG3PT NGX host";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        ci.enabledExtensionCount = nInst;
        ci.ppEnabledExtensionNames = instNames;
        require(layer.instance(ci, &d.instance) == VK_SUCCESS, "vkCreateInstance");
        unsigned count = 0;
        vkEnumeratePhysicalDevices(d.instance, &count, nullptr);
        std::vector<VkPhysicalDevice> devices(count);
        vkEnumeratePhysicalDevices(d.instance, &count, devices.data());
        for (auto device : devices) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(device, &props);
            auto select = std::getenv("BG3PT_TEST_GPU");
            if (props.vendorID != 0x10de || (select && !std::strstr(props.deviceName, select)))
                continue;
            std::cout << props.deviceName << '\n';
            d.physical = device;
            period = props.limits.timestampPeriod;
            break;
        }
        require(d.physical != nullptr, "no NVIDIA GPU");
        vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &count, families.data());
        unsigned family = 0;
        while (family < count && !(families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT))
            ++family;
        require(family < count, "no graphics queue");
        validBits = families[family].timestampValidBits;
        float priority = 0.25f;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = family;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        std::vector<const char*> names;
        for (unsigned j = 0; j < nDev; ++j)
            names.push_back(devNames[j]);
        if (std::none_of(names.begin(), names.end(), [](const char* n) {
                return std::strcmp(n, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0;
            }))
            names.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
        VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        info.queueCreateInfoCount = 1;
        info.pQueueCreateInfos = &q;
        info.enabledExtensionCount = unsigned(names.size());
        info.ppEnabledExtensionNames = names.data();
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        features.features.shaderStorageImageExtendedFormats = VK_TRUE;
        features.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        info.pNext = &features;
        require(layer.device(d, info, features, true) == VK_SUCCESS, "vkCreateDevice");
        d.vk.gipa = layer.api.pfnGetInstanceProcAddr;
        d.vk.gdpa = layer.api.pfnGetDeviceProcAddr;
        d.vk.load(d.handle);
        d.vk.GetDeviceQueue(d.handle, family, 0, &queue);
        common.LoggingInfo = {record, NVSDK_NGX_LOGGING_LEVEL_VERBOSE, true};
#ifndef _WIN32
        // Match the search order used by the game adapter and keep
        // both paths alive through shutdown.
        unsigned pathCount = 0;
        for (auto key : {"BG3PT_NGX_TEST_LIBS", "BG3PT_NGX_DIR"}) {
            auto path = std::getenv(key);
            if (!path || !*path)
                continue;
            featureDirs[pathCount] = wide(pt::fs::absolute(path));
            if (pathCount && featureDirs[pathCount] == featureDirs[0])
                continue;
            featurePaths[pathCount] = featureDirs[pathCount].c_str();
            ++pathCount;
        }
        if (pathCount == 2 && pt::envInt("BG3PT_NGX_FIRST") == 1)
            std::swap(featurePaths[0], featurePaths[1]);
        if (pathCount)
            common.PathListInfo = {featurePaths, pathCount};
#endif
        // This ID identifies the test itself. It is independent of the game.
        check(NVSDK_NGX_VULKAN_Init_with_ProjectID("6a808b66-9532-4fc0-bdfc-759c28bcba55",
                                                   NVSDK_NGX_ENGINE_TYPE_CUSTOM, "0.1.0", scratch.c_str(),
                                                   d.instance, d.physical, d.handle, vkGetInstanceProcAddr,
                                                   vkGetDeviceProcAddr, &common),
              "NGX init");
        initialized = true;
        NVSDK_NGX_Parameter* cap = nullptr;
        check(NVSDK_NGX_VULKAN_GetCapabilityParameters(&cap), "caps");
        int a = -1, b = -1;
        cap->Get(NVSDK_NGX_Parameter_SuperSampling_Available, &a);
        cap->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &b);
        std::printf("available SR=%d RR=%d\n", a, b);
        NVSDK_NGX_VULKAN_DestroyParameters(cap);
        require(a == 1 && b == 1, "NGX features unavailable");
        VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pc.queueFamilyIndex = family;
        require(d.vk.CreateCommandPool(d.handle, &pc, nullptr, &pool) == VK_SUCCESS, "pool");
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.commandBufferCount = 1;
        require(d.vk.AllocateCommandBuffers(d.handle, &ai, &cmd) == VK_SUCCESS, "cmd");
    }
    void test() {
        check(NVSDK_NGX_VULKAN_AllocateParameters(&params), "params");
        params->Set(NVSDK_NGX_Parameter_CreationNodeMask, 1u);
        params->Set(NVSDK_NGX_Parameter_VisibilityNodeMask, 1u);
        params->Set(NVSDK_NGX_Parameter_Width, inputSize.width);
        params->Set(NVSDK_NGX_Parameter_Height, inputSize.height);
        params->Set(NVSDK_NGX_Parameter_OutWidth, outputSize.width);
        params->Set(NVSDK_NGX_Parameter_OutHeight, outputSize.height);
        params->Set(NVSDK_NGX_Parameter_PerfQualityValue, 2);
        params->Set(NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags, 0x6b);
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        require(d.vk.BeginCommandBuffer(cmd, &begin) == VK_SUCCESS, "begin");
#ifdef _WIN32
        check(NVSDK_NGX_VULKAN_CreateFeature1(d.handle, cmd, NVSDK_NGX_Feature_SuperSampling, params, &sr),
              "SR create");
#else
        check(NVSDK_NGX_VULKAN_CreateFeature(cmd, NVSDK_NGX_Feature_SuperSampling, params, &sr), "SR create");
#endif
        auto submitFrame = [&] {
            require(d.vk.EndCommandBuffer(cmd) == VK_SUCCESS, "end");
            VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &cmd;
            require(d.vk.QueueSubmit(queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "submit");
            require(vkQueueWaitIdle(queue) == VK_SUCCESS, "idle");
        };
        using Input = int (*)(VkCommandBuffer, int);
        Input input{};
        if (layer.active && pt::envInt("BG3PT_TEST_RR")) {
#ifdef _WIN32
            input = std::bit_cast<Input>(GetProcAddress(layer.library, "bg3ptNgxTestFrame"));
#else
            input = std::bit_cast<Input>(dlsym(layer.library, "bg3ptNgxTestFrame"));
#endif
            require(input, "Set BG3PT_NGX_TEST_HELPER=ON for the test layer");
            // The game can submit SR creation separately on a transfer queue.
            // End the recording here and check before the compute work starts.
            submitFrame();
            require(input(cmd, -1), "RR enabled on the SR creation command buffer");
            require(vkResetCommandPool(d.handle, pool, 0) == VK_SUCCESS, "reset before SR");
            require(d.vk.BeginCommandBuffer(cmd, &begin) == VK_SUCCESS, "begin SR evaluation");
        }
        // A frame without the game G-buffer must use the original SR handle.
        Surface color, depth, motion, output;
        color.create(d, cmd, VK_FORMAT_R16G16B16A16_SFLOAT, 0.2f);
        depth.create(d, cmd, VK_FORMAT_R32_SFLOAT, 0.75f);
        motion.create(d, cmd, VK_FORMAT_R16G16_SFLOAT, 0.f);
        output.create(d, cmd, VK_FORMAT_R16G16B16A16_SFLOAT, 0.f, true);
        NVSDK_NGX_VK_DLSS_Eval_Params eval{};
        eval.Feature.pInColor = &color.resource;
        eval.Feature.pInOutput = &output.resource;
        eval.pInDepth = &depth.resource;
        eval.pInMotionVectors = &motion.resource;
        eval.InReset = 1;
        eval.InMVScaleX = eval.InMVScaleY = -1;
        eval.InRenderSubrectDimensions = {inputSize.width, inputSize.height};
        eval.InPreExposure = 1.f;
        params->Reset();
        check(NGX_VULKAN_EVALUATE_DLSS_EXT(cmd, sr, params, &eval), "SR evaluate");
        submitFrame();
        if (input) {
            int requested = pt::envInt("BG3PT_TEST_RR_FRAMES");
            require(!requested || (requested >= 16 && requested <= 2000),
                    "BG3PT_TEST_RR_FRAMES must be in [16, 2000]");
            const unsigned warmup = requested ? 40 : 0;
            const unsigned total = requested ? requested + warmup : 4;
            std::vector<double> timings;
            float maxError = 0;
            if (requested) {
                require(validBits > 0 && validBits <= 64 && period > 0, "missing timestamp support");
                VkQueryPoolCreateInfo qc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                qc.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qc.queryCount = 2;
                require(vkCreateQueryPool(d.handle, &qc, nullptr, &timestamps) == VK_SUCCESS, "timestamps");
            }
            Pixel pixel;
            pixel.create(d);
            eval.InReset = 0;
            for (unsigned frame = 0; frame < total; ++frame) {
                require(vkResetCommandPool(d.handle, pool, 0) == VK_SUCCESS, "reset");
                require(d.vk.BeginCommandBuffer(cmd, &begin) == VK_SUCCESS, "begin RR");
                VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkClearColorValue black{};
                vkCmdClearColorImage(cmd, output.image, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &range);
                VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     0, 1, &b, 0, nullptr, 0, nullptr);
                require(input(cmd, 0), "test guide setup");
                params->Reset();
                // Time only the production adapter and NGX commands. The
                // guide clears and CPU-visible sample readback are outside
                // this range. The host still checks every output.
                if (timestamps) {
                    vkCmdResetQueryPool(cmd, timestamps, 0, 2);
                    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, timestamps, 0);
                }
                auto result = NGX_VULKAN_EVALUATE_DLSS_EXT(cmd, sr, params, &eval);
                if (timestamps)
                    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, timestamps, 1);
                if (!timestamps || !frame || NVSDK_NGX_FAILED(result))
                    check(result, "RR evaluate");
                bool rr = input(cmd, 1);
                pixel.record(cmd, output.image);
                submitFrame();
                require(rr, "adapter fell back to SR");
                maxError = std::max(maxError, pixel.checkOutput(!timestamps || !frame));
                if (timestamps && frame >= warmup) {
                    uint64_t ticks[2]{};
                    require(vkGetQueryPoolResults(
                                d.handle, timestamps, 0, 2, sizeof(ticks), ticks, sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS,
                            "GPU timing");
                    const auto elapsed = (ticks[1] - ticks[0]) & (UINT64_MAX >> (64 - validBits));
                    require(elapsed != 0, "empty RR timing");
                    timings.push_back(double(elapsed) * period * 1e-6);
                }
            }
            if (!timings.empty()) {
                std::sort(timings.begin(), timings.end());
                auto pct = [&](size_t p) { return timings[(timings.size() * p + 99) / 100 - 1]; };
                std::printf("RR requested preset=%d frames=%zu warmup=%u p50=%.4f p95=%.4f p99=%.4f ms "
                            "max_error=%.6f\n",
                            int(pt::ngx::rrRequest(std::getenv("BG3PT_RR_PRESET")).value), timings.size(),
                            warmup, pct(50), pct(95), pct(99), maxError);
            }
        }
        check(NVSDK_NGX_VULKAN_ReleaseFeature(sr), "release");
        sr = nullptr;
    }
};
} // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("RR test extent %ux%u -> %ux%u\n", inputSize.width, inputSize.height, outputSize.width,
                outputSize.height);
    Host app;
    app.open();
    app.test();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
