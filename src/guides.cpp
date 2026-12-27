#include "render.hpp"
#include <cmath>

namespace pt {
bool Guides::create(u32 w, u32 h) {
    width = w;
    height = h;
    return diffuse.create(w, h, VK_FORMAT_R8G8B8A8_UNORM) &&
           specular.create(w, h, VK_FORMAT_R8G8B8A8_UNORM) &&
           normal.create(w, h, VK_FORMAT_R16G16B16A16_SFLOAT) &&
           distance.create(w, h, VK_FORMAT_R16_SFLOAT) && motion.create(w, h, VK_FORMAT_R16G16_SFLOAT) &&
           emission.create(w, h, VK_FORMAT_B10G11R11_UFLOAT_PACK32);
}
void Guides::begin(VkCommandBuffer cb) {
    for (auto g : {&diffuse, &specular, &normal, &distance})
        g->transition(cb, initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                      VK_IMAGE_LAYOUT_GENERAL);
    initialized = true;
}
void Guides::end(VkCommandBuffer cb) {
    for (auto g : {&diffuse, &specular, &normal, &distance})
        g->transition(cb, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}
u64 Renderer::resolution(u32 w, u32 h, bool rr, u32 outputW, u32 outputH, u64 expected) {
    std::lock_guard lock(guideMutex);
    // A previous SR feature may finish its first evaluation after a resize.
    if (expected && expected != generation)
        return 0;
    enabled = false;
    useRR = rr;
    rrActive = false;
    lightingFrame = 0;
    earlyCamera.clear();
    resetFrame.store(d.frame.load() + 2);
    inputSize.store((u64(w) << 32) | h);
    // A native 1440p view and a 4K Quality view have the same input
    // dimensions. Only select the faster profile for the tested upscale.
    bool upscale = d.gameBuild == 7854485 && w == 2560 && h == 1440 && outputW == 3840 && outputH == 2160;
    bool next = rr && envInt("BG3PT_PERFORMANCE", upscale);
    if (active && (active->guides.width != w || active->guides.height != h || next != performance))
        active.reset();
    performance = next;
    if (active) {
        active->camera = {};
        active->restir.previous = {};
        active->guides.motionValid = false;
        active->guides.emissionValid = false;
    }
    return ++generation;
}
void Renderer::disable(u64 epoch) {
    std::lock_guard lock(guideMutex);
    if (epoch != generation)
        return;
    inputSize = 0;
    useRR = false;
    rrActive = false;
    enabled = false;
    lightingFrame = 0;
    active.reset();
    earlyCamera.clear();
    ++generation;
}
bool CameraSnapshot::read(const std::byte* ptr, u64 number) {
    std::memcpy(view, ptr, 64);
    std::memcpy(projection, ptr + 64, 64);
    std::memcpy(position, ptr + 208, 12);
    frame = 0;
    for (float v : view)
        if (!std::isfinite(v))
            return false;
    for (float v : projection)
        if (!std::isfinite(v))
            return false;
    for (float v : position)
        if (!std::isfinite(v))
            return false;
    if (projection[0] <= 0 || projection[11] != 1.f || projection[15] != 0.f)
        return false;
    jitter[0] = projection[8];
    jitter[1] = projection[9];
    projection[8] = projection[9] = 0.f;
    frame = number;
    return true;
}
bool CameraSnapshot::same(const CameraSnapshot& v) const {
    return frame && frame == v.frame && !std::memcmp(view, v.view, sizeof(view)) &&
           !std::memcmp(projection, v.projection, sizeof(projection)) &&
           !std::memcmp(jitter, v.jitter, sizeof(jitter)) &&
           !std::memcmp(position, v.position, sizeof(position));
}
// Ray Reconstruction can be recorded before lighting. Both recording
// orders have to agree about where a continuous camera move ends.
CameraSnapshot::Motion CameraSnapshot::since(const CameraSnapshot& previous) const {
    Motion m{};
    for (u32 j = 0; j < 3; ++j) {
        const float delta = previous.position[j] - position[j];
        m.distance2 += delta * delta;
        m.cosine += previous.view[j * 4 + 2] * view[j * 4 + 2];
    }
    const bool continuous = previous.frame && previous.frame + 1 == frame && m.cosine > 0.8f &&
                            std::abs(previous.projection[0] - projection[0]) < 0.08f;
    m.cut = !continuous || !(m.distance2 < 4);
    m.skyCut = !continuous || !(m.distance2 < 16);
    return m;
}
void EarlyCamera::clear() {
    std::lock_guard lock(mutex);
    last = 0;
    samples = {};
}
void EarlyCamera::observe(Source source, const CameraSnapshot& camera) {
    std::lock_guard lock(mutex);
    auto& s = samples[source];
    if (camera.frame <= last || camera.frame < s.camera.frame)
        return;
    if (camera.frame == s.camera.frame) {
        s.conflict |= !s.camera.same(camera);
        return;
    }
    s.camera = camera;
    s.conflict = false;
}
void EarlyCamera::confirm(const CameraSnapshot& camera) {
    std::lock_guard lock(mutex);
    if (!camera.frame || camera.frame <= last)
        return;
    last = camera.frame;
    for (auto& s : samples)
        s.confirmed = !s.conflict && s.camera.same(camera) ? last : 0;
}
bool EarlyCamera::get(u64 frame, CameraSnapshot& camera) {
    std::lock_guard lock(mutex);
    if (!last || frame != last + 1)
        return false;
    const CameraSnapshot* found = nullptr;
    for (auto& s : samples) {
        if (s.camera.frame != frame || s.confirmed != last)
            continue;
        if (s.conflict || (found && !found->same(s.camera)))
            return false;
        found = &s.camera;
    }
    if (!found)
        return false;
    camera = *found;
    return true;
}
bool Renderer::recordGuides(Command& c, const Inputs& v) {
    std::lock_guard lock(guideMutex);
    if (!matches(v.width, v.height))
        return false;
    if (!active) {
        auto resources = std::make_shared<Targets>(d);
        if (!resources->guides.create(v.width, v.height) ||
            (!guidesKernel.pipeline &&
             !guidesKernel.create("guides",
                                  {UBO, UBO, ReadImage, ReadImage, ReadImage, ReadImage, WriteImage,
                                   WriteImage, WriteImage, WriteImage, Scene},
                                  8))) {
            log("guide construction unavailable");
            useRR.store(false);
            return false;
        }
        active = std::move(resources);
    }
    c.retain(active);
    auto& g = active->guides;
    auto& camera = active->camera;
    auto& restir = active->restir;
    if (v.width != g.width || v.height != g.height)
        return false;
    {
        std::shared_lock tracker(d.mutex);
        auto p = d.mapped(v.camera.buffer, 224);
        if (!p) {
            if (shouldReportInputs(c))
                log("camera unavailable frame=%llu offset=%llu range=%llu", id(d.frame.load()),
                    id(v.camera.buffer.offset), id(v.camera.buffer.range));
            return false;
        }
        if (!camera.read(p, d.frame.load() + 1)) {
            if (shouldReportInputs(c))
                log("unsupported projection frame=%llu x=%g w=%g/%g", id(d.frame.load()),
                    camera.projection[0], camera.projection[11], camera.projection[15]);
            return false;
        }
        earlyCamera.confirm(camera);
    }
    int current = mode.load();
    if (current >= 6) {
        if (!restir.width && !restir.create(v.width, v.height, performance)) {
            log("ReSTIR unavailable, retaining game lighting");
            failed.store(true);
            return false;
        }
        restir.run(c, v, g, geo, camera, current, useRR.load(), resetFrame.load() >= camera.frame);
        if (restir.cameraCut && resetFrame.load() < camera.frame)
            resetFrame.store(camera.frame);
        return true;
    }
    if (!useRR.load())
        return true;
    if (c.trace)
        d.trace.begin(d, c, "pt-guides");
    auto cb = c.handle;
    g.begin(cb);
    u32 size[2] = {v.width, v.height};
    guidesKernel.run(cb, groups(v.width, 8), groups(v.height, 8),
                     {v.lighting, v.viewport, v.normal, v.base, v.material, v.depth, g.diffuse, g.specular,
                      g.normal, g.distance, geo.top},
                     size);
    g.end(cb);
    if (c.trace)
        d.trace.end(d, c);
    return true;
}
} // namespace pt

namespace pt {
void Renderer::copyMotion(Command& c) {
    std::lock_guard lock(guideMutex);
    auto& r = c.raster;
    if (!active || active->guides.width != r.width || active->guides.height != r.height)
        return;
    c.retain(active);
    auto& g = active->guides;
    auto cb = c.handle;
    auto copySource = [&](VkImage source, GpuImage& destination, bool initialized) {
        auto transition = [&](bool restore) {
            VkImageMemoryBarrier barriers[2]{};
            for (auto& b : barriers) {
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            }
            auto& src = barriers[0];
            src.image = source;
            src.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            src.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            auto& dst = barriers[1];
            dst.image = destination.image;
            dst.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            if (restore) {
                for (auto& b : barriers) {
                    std::swap(b.oldLayout, b.newLayout);
                    std::swap(b.srcAccessMask, b.dstAccessMask);
                }
                src.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            } else if (!initialized) {
                dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                dst.srcAccessMask = 0;
            }
            constexpr auto all = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
            d.vk.CmdPipelineBarrier(cb, restore ? transfer : all, restore ? all : transfer, 0, 0, nullptr, 0,
                                    nullptr, 2, barriers);
        };
        transition(false);
        VkImageCopy copy{};
        copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.extent = destination.size;
        d.vk.CmdCopyImage(cb, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destination.image,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        transition(true);
    };
    if (c.trace)
        d.trace.begin(d, c, "pt-motion");
    copySource(r.motion, g.motion, g.motionValid);
    g.motionValid = true;
    if (c.trace)
        d.trace.end(d, c);

    // In this profile the last emission pass precedes the camera motion
    // pass on the same queue. Its target stays in the attachment layout
    // until the subsequent transition for the fog composite. Never keep
    // a game image reference across a resource generation change.
    SkyTarget current;
    {
        std::shared_lock tracker(d.mutex);
        std::lock_guard guard(skyMutex);
        auto info = lookup(d.images, sky.image);
        if (info && info->serial == sky.serial && sky.frame + 1 >= d.frame.load() &&
            info->size.width == r.width && info->size.height == r.height)
            current = sky;
    }
    if (current.image) {
        if (c.trace)
            d.trace.begin(d, c, "pt-emission");
        copySource(current.image, g.emission, g.emissionValid);
        if (c.trace)
            d.trace.end(d, c);
    }
    g.emissionValid = current.image != nullptr;
}
} // namespace pt
