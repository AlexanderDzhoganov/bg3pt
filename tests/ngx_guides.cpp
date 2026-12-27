// Only built into the opt-in NGX test layer. Supply known guide values to the
// production adapter without reading any game buffers or requiring a window.
#include "render.hpp"

extern "C" PUBLIC int bg3ptNgxTestFrame(VkCommandBuffer cmd, int checkOnly) {
    using namespace pt;
    if (!envInt("BG3PT_SELFTEST") || !envInt("BG3PT_TEST_LAYER"))
        return 0;
    auto& d = dev(cmd);
    if (!d.renderer)
        return 0;
    auto& r = *d.renderer;
    auto& c = d.cmd(cmd);
    const bool dlaa = envInt("BG3PT_TEST_DLAA") != 0;
    const bool quality4k = envInt("BG3PT_TEST_4K_QUALITY") != 0;
    const u32 width = dlaa ? 3840 : quality4k ? 2560 : 1280, height = dlaa ? 2160 : quality4k ? 1440 : 720;
    const u32 targetW = dlaa || quality4k ? 3840 : 1920, targetH = dlaa || quality4k ? 2160 : 1080;
    if (checkOnly < 0)
        return !r.inputSize && !r.useRR && !r.rrActive;
    if (checkOnly)
        return c.stats.rr == 1 && c.stats.sr == 0 && r.rrActive && c.stats.width == width &&
               c.stats.height == height && c.stats.outWidth == targetW && c.stats.outHeight == targetH &&
               c.stats.quality == (dlaa ? 5u : 2u);
    std::lock_guard lock(r.guideMutex);
    if (!r.matches(width, height) || !r.useRR)
        return 0;
    if (!r.active) {
        auto t = std::make_shared<Targets>(d);
        if (!t->guides.create(width, height))
            return 0;
        r.active = std::move(t);
    }
    auto& active = *r.active;
    c.retain(r.active);
    auto& camera = active.camera;
    camera.frame = ++d.frame + 1;
    camera.view[0] = camera.view[5] = camera.view[10] = camera.view[15] = 1;
    camera.projection[0] = 1;
    camera.projection[5] = 16.f / 9.f;
    camera.projection[11] = 1;
    camera.projection[14] = 0.1f;
    auto& g = active.guides;
    g.begin(cmd);
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    auto clear = [&](GpuImage& im, VkClearColorValue value) {
        d.vk.CmdClearColorImage(cmd, im.image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
    };
    clear(g.diffuse, {{0.5f, 0.5f, 0.5f, 1}});
    clear(g.specular, {{0.04f, 0.04f, 0.04f, 1}});
    clear(g.normal, {{0, 0, -1, 0.6f}});
    clear(g.distance, {{65504, 0, 0, 0}});
    g.end(cmd);
    return 1;
}
