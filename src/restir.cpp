#include "render.hpp"
#include <cmath>
#include <fstream>

namespace pt {
namespace {
using Push = Restir::Push;
struct EmitterGrid {
    u32 width, height, slices, capacity;
    u32 points, spots, projectors, volumes;
    float step[2];
    u32 bounceGrid;
};
static_assert(sizeof(EmitterGrid) == 44);

const std::initializer_list<VkDescriptorType> resolveBindings{
    UBO,        UBO,        UBO,        UBO,        SSBO,       SSBO,
    SSBO,       SSBO,       SSBO,       ReadImage,  ReadImage,  ReadImage,
    ReadImage,  ReadImage,  Scene,      SSBO,       SSBO,       SSBO,
    SSBO,       WriteImage, WriteImage, WriteImage, WriteImage, WriteImage,
    WriteImage, SSBO,       ReadImage,  SSBO,       ReadImage,  VK_DESCRIPTOR_TYPE_SAMPLER,
    SSBO,       ReadImage};
} // namespace
LightingProbe::~LightingProbe() {
    if (historySampler)
        d.vk.DestroySampler(d.handle, historySampler, nullptr);
    for (auto event : seriesDone)
        if (event)
            d.vk.DestroyEvent(d.handle, event, nullptr);
    if (mediumDone)
        d.vk.DestroyEvent(d.handle, mediumDone, nullptr);
    if (volumeDone)
        d.vk.DestroyEvent(d.handle, volumeDone, nullptr);
    if (done)
        d.vk.DestroyEvent(d.handle, done, nullptr);
}
bool LightingProbe::init() {
    VkEventCreateInfo info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
    return d.vk.CreateEvent(d.handle, &info, nullptr, &done) == VK_SUCCESS &&
           samples.create(16 * (516 + 128 + 64 * 36 * 29 + 1 + 12), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          true) &&
           transport.create("transport", resolveBindings, sizeof(Push)) &&
           read.create("probe",
                       {UBO,       UBO,        UBO,        UBO,       SSBO,      SSBO,  SSBO,     SSBO, SSBO,
                        ReadImage, ReadImage,  ReadImage,  ReadImage, ReadImage, Scene, SSBO,     SSBO, SSBO,
                        SSBO,      WriteImage, WriteImage, SSBO,      SSBO,      SSBO,  ReadImage},
                       sizeof(Push));
}
void LightingProbe::capture(Command& c, const Inputs& v, Geometry& geo, History& current, const Arg& motion,
                            const GpuBuffer& work, const std::array<Arg, 32>& resolve, const void* push) {
    if (frame || d.vk.ResetEvent(d.handle, done) != VK_SUCCESS)
        return;
    frame = c.trace;
    captureBuffer = c.handle;
    std::memset(samples.ptr, 0, static_cast<size_t>(samples.size));
    auto cb = c.handle;
    auto probePush = *static_cast<const Push*>(push);
    {
        std::lock_guard lock(geo.pool.mutex);
        // A draw worker can already be assembling a different instance
        // list. Identify a mesh by the BLAS triangle offset returned by the
        // query. No Vulkan handles or device addresses enter the capture.
        instanceShapes.clear();
        for (auto& slot : geo.pool.slots)
            if (slot->ready)
                instanceShapes.emplace(slot->offset, slot->shape);
    }
    barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    read.run(cb, 8, 9,
             {v.lighting,
              v.camera,
              v.viewport,
              v.params,
              v.scale,
              v.clusters,
              v.indices,
              v.lights,
              v.projectors,
              v.normal,
              v.base,
              v.material,
              v.depth,
              motion,
              geo.top,
              geo.stream,
              current.direct,
              current.indirect,
              geo.textures.atlas,
              v.diffuse,
              v.specular,
              samples,
              work,
              geo.instance,
              v.fiber},
             &probePush);
    if (probePush.mode >= 6 && probePush.mode <= 8) {
        auto args = resolve;
        args[30] = samples;
        computeBarrier(d, cb);
        // The last two planes inspect the brightest diffuse and specular
        // samples at the exact coordinates from the full-frame reduction.
        transport.run(cb, 8, 9, 3, args, push);
    }
    captureDetail(cb, v, probePush.mode);
    finish(cb);
}
// An optional per-material comparison needs a denser grid than the
// lighting audit. It shares the completion fence and never runs at play.
void LightingProbe::captureDetail(VkCommandBuffer cb, const Inputs& v, u32 mode) {
    detailBytes = 0;
    sectionBytes = 0;
    if (!envInt("BG3PT_PROBE_DETAIL"))
        return;
    constexpr u32 limitX = 1920, limitY = 1080;
    constexpr u64 capacity = 32 * (u64(limitX) * limitY + 1);
    if (!detail.pipeline) {
        if (detail.layout || capacity > d.props.limits.maxStorageBufferRange ||
            !detail.create("detail",
                           {UBO, SSBO, ReadImage, ReadImage, ReadImage, ReadImage, WriteImage, WriteImage,
                            SSBO, ReadImage},
                           16) ||
            !records.create(capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true))
            return;
    }
    if (!records.ptr)
        return;
    u32 w = std::min(v.width, limitX), h = std::min(v.height, limitY);
    u32 config[] = {w, h, mode, u32(frame)};
    detailBytes = 32 * (w * h + 1);
    detail.run(
        cb, groups(w, 8), groups(h, 8),
        {v.camera, v.scale, v.normal, v.base, v.material, v.depth, v.diffuse, v.specular, records, v.fiber},
        config);
}
void LightingProbe::captureReference(Command& c) {
    Inputs v{};
    if (frame || !v.resolve(d, c.csSets))
        return;
    Descriptor mask;
    {
        std::shared_lock tracker(d.mutex);
        mask = c.csSets.read(d, 1, 7);
        auto view = lookup(d.views, mask.image.imageView);
        auto img = view ? lookup(d.images, view->image) : nullptr;
        if (!img || mask.type != ReadImage || view->type != VK_IMAGE_VIEW_TYPE_2D || view->range.baseMipLevel)
            return;
        // A scene without a directional shadow map (e.g. the Underdark)
        // binds the engine's small placeholder. The probe must never
        // index it at screen coordinates or report it as a sun mask.
        const bool full =
            view->format == VK_FORMAT_R8_UNORM && img->size.width == v.width && img->size.height == v.height;
        const bool placeholder =
            view->format == VK_FORMAT_R8G8B8A8_UNORM && img->size.width == 16 && img->size.height == 16;
        if (!full && !placeholder)
            return;
    }
    if (!reference.pipeline && !reference.create("reference",
                                                 {UBO, UBO, SSBO, ReadImage, ReadImage, ReadImage, ReadImage,
                                                  ReadImage, WriteImage, WriteImage, SSBO},
                                                 0))
        return;
    if (d.vk.ResetEvent(d.handle, done) != VK_SUCCESS)
        return;
    frame = c.trace;
    std::memset(samples.ptr, 0, static_cast<size_t>(samples.size));
    computeBarrier(d, c.handle);
    captureBuffer = c.handle;
    reference.run(c.handle, 8, 9,
                  {v.lighting, v.camera, v.scale, v.normal, v.base, v.material, v.depth, mask, v.diffuse,
                   v.specular, samples});
    captureDetail(c.handle, v, 0);
    finish(c.handle);
    computeBarrier(d, c.handle);
    restoreCompute(d, c);
}
// The standard one-frame capture is sampled in multiples of eight
// presents. That aliases short repeating sequences. A developer can
// request a bounded run of consecutive fog columns without copying
// images, reading shadow maps, or waiting on the GPU between frames.
bool LightingProbe::beginSeries(u64 start, u32 mode) {
    if (seriesCount || frame || pendingVolume)
        return false;
    if (!series.buffer && !series.create(u64(seriesFrames) * (seriesBytes + motionBytes),
                                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true))
        return false;
    if (!series.ptr)
        return false;
    VkEventCreateInfo info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
    for (auto& event : seriesDone) {
        if (!event && d.vk.CreateEvent(d.handle, &info, nullptr, &event) != VK_SUCCESS)
            return false;
        if (d.vk.ResetEvent(d.handle, event) != VK_SUCCESS)
            return false;
    }
    seriesStart = start;
    seriesMode = mode;
    seriesInvalid = false;
    return true;
}
bool LightingProbe::finishSeries(u64 now) {
    // A submitted slice can only be reused after its own completion
    // event. Quarantine the buffer after a timeout (e.g. a discarded
    // command buffer) until device teardown.
    if (now > seriesStart + seriesFrames + 60) {
        log("fog series timed out after %u samples", seriesCount);
        return true;
    }
    if (!seriesInvalid && seriesCount < seriesFrames)
        return false;
    for (u32 j = 0; j < seriesCount; ++j)
        if (d.vk.GetEventStatus(d.handle, seriesDone[j]) != VK_EVENT_SET)
            return false;
    bool ok = false;
    if (!seriesInvalid && seriesCount == seriesFrames) {
        std::ofstream out(dataDir() / "fog.bin", std::ios::binary);
        const u32 header[] = {64, 36, seriesCount, seriesMode, u32(seriesFirst), u32(seriesFirst >> 32)};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(static_cast<const char*>(series.ptr), u64(seriesCount) * (seriesBytes + motionBytes));
        out.close();
        ok = bool(out);
    }
    log("fog series complete first=%llu mode=%u frames=%u write=%u", id(seriesFirst), seriesMode, seriesCount,
        u32(ok));
    seriesCount = 0;
    return true;
}
// Compare incident volumetric lighting only for explicit captures. Depth
// maps are read exclusively in stock mode. Keep both sets of diagnostics
// on the command buffer of the surface capture to order their GPU writes.
// Match the horizontal sections in volume.bin with the material before
// lighting. In particular a dark column might contain very little fog.
// Copy only the requested rows and only for an explicit diagnostic frame.
void LightingProbe::captureMedium(Command& c) {
    if (!readSections || !frame || frame != c.trace || captureBuffer != c.handle || mediumHeader[0])
        return;
    constexpr u32 rows = 16, capacity = 512 * rows * 128 * 8;
    VkImage image{};
    VkExtent3D size{};
    {
        std::shared_lock tracker(d.mutex);
        auto output = c.csSets.read(d, 1, 0);
        auto v = lookup(d.views, output.image.imageView);
        if (output.type != WriteImage || output.image.imageLayout != VK_IMAGE_LAYOUT_GENERAL || !v ||
            v->format != VK_FORMAT_R16G16B16A16_SFLOAT || v->type != VK_IMAGE_VIEW_TYPE_3D ||
            v->range.baseMipLevel || v->range.baseArrayLayer)
            return;
        auto i = lookup(d.images, v->image);
        if (!i || !(i->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) || i->format != v->format)
            return;
        size = i->size;
        image = v->image;
    }
    VkEventCreateInfo info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
    const auto stride = u64(size.width) * size.depth * 8;
    if (!size.height || !stride || stride * rows > capacity ||
        (!medium.buffer && !medium.create(capacity, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true)) || !medium.ptr ||
        (!mediumDone && d.vk.CreateEvent(d.handle, &info, nullptr, &mediumDone) != VK_SUCCESS) ||
        d.vk.ResetEvent(d.handle, mediumDone) != VK_SUCCESS)
        return;
    VkBufferImageCopy strips[rows]{};
    for (u32 j = 0; j < rows; ++j) {
        strips[j].bufferOffset = j * stride;
        strips[j].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        strips[j].imageOffset.y = int((2 * j + 1) * size.height / (2 * rows));
        strips[j].imageExtent = {size.width, 1, size.depth};
    }
    auto cb = c.handle;
    barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    d.vk.CmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_GENERAL, medium.buffer, rows, strips);
    barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    d.vk.CmdSetEvent(cb, mediumDone, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    mediumHeader = {size.width, size.height, size.depth, rows, u32(d.frame.load()), 2, 0, 0};
}
void LightingProbe::captureVolume(Command& c, bool baseline, bool sequence) {
    const auto now = d.frame.load();
    if (sequence) {
        if (seriesInvalid || seriesCount >= seriesFrames || !series.ptr)
            return;
        if (!seriesCount)
            seriesFirst = now;
        if (now != seriesFirst + seriesCount || baseline != (seriesMode == 0)) {
            seriesInvalid = true;
            return;
        }
    } else if (!frame || frame != c.trace || pendingVolume || captureBuffer != c.handle)
        return;
    Descriptor grid, maps, output, end, scale, repro, viewport, prevEnd, oldScale, prevField, world;
    VkExtent3D size{};
    bool shadow = false, field = false;
    {
        std::shared_lock tracker(d.mutex);
        auto at = [&](u32 b) { return c.csSets.read(d, 1, b); };
        grid = at(42);
        if (!grid.buffer.buffer || grid.buffer.range < 416 ||
            (grid.type != UBO && grid.type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC))
            return;
        if (baseline && !sequence) {
            maps = at(24);
            auto view = lookup(d.views, maps.image.imageView);
            shadow = view && maps.type == ReadImage && view->type == VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
                     view->format == VK_FORMAT_D16_UNORM;
        }
        output = at(0);
        end = at(12);
        scale = at(16);
        viewport = c.csSets.read(d, 0, 4);
        world = c.csSets.read(d, 0, 1);
        repro = at(10);
        prevEnd = at(13);
        oldScale = at(2);
        prevField = at(1);
        auto vol = lookup(d.views, output.image.imageView);
        auto limit = lookup(d.views, end.image.imageView);
        auto src = vol ? lookup(d.images, vol->image) : nullptr;
        auto map = limit ? lookup(d.images, limit->image) : nullptr;
        auto previous = lookup(d.views, prevField.image.imageView);
        if (src)
            size = src->size;
        field = world.buffer.buffer && world.buffer.range >= 400 && previous &&
                previous->type == VK_IMAGE_VIEW_TYPE_3D && prevField.type == ReadImage &&
                viewport.buffer.buffer && repro.buffer.buffer && repro.buffer.range >= 192 &&
                prevEnd.image.imageView && prevEnd.type == ReadImage && oldScale.buffer.buffer && src &&
                map && output.type == WriteImage && output.image.imageLayout == VK_IMAGE_LAYOUT_GENERAL &&
                vol->type == VK_IMAGE_VIEW_TYPE_3D && vol->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
                end.type == ReadImage && limit->type == VK_IMAGE_VIEW_TYPE_2D &&
                src->size.width == map->size.width && src->size.height == map->size.height &&
                scale.buffer.buffer && scale.buffer.range >= 4;
    }
    if (shadow && !blockers.pipeline)
        shadow = blockers.create("blockers", {UBO, ReadImage, SSBO});
    if (field && !historySampler) {
        VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        field = d.vk.CreateSampler(d.handle, &sampler, nullptr, &historySampler) == VK_SUCCESS;
    }
    if (field && !volume.pipeline)
        field = !volume.layout && volume.create("volume_probe",
                                                {UBO, WriteImage, ReadImage, SSBO, SSBO, UBO, UBO, ReadImage,
                                                 SSBO, ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER, UBO},
                                                16);
    if (!field && sequence)
        seriesInvalid = true;
    if (!field && !shadow)
        return;
    if (!sequence) {
        VkEventCreateInfo info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
        if (!volumeDone && d.vk.CreateEvent(d.handle, &info, nullptr, &volumeDone) != VK_SUCCESS)
            return;
        if (d.vk.ResetEvent(d.handle, volumeDone) != VK_SUCCESS)
            return;
        pendingVolume = true;
    }
    auto cb = c.handle;
    computeBarrier(d, cb);
    if (shadow)
        blockers.run(cb, 8, 9, {grid, maps, samples});
    if (field) {
        if (shadow)
            computeBarrier(d, cb);
        // Append the overlap measurement after all the original mean/peak
        // samples. Each vector describes the same visible length in two
        // consecutive camera frames, in exposure-independent units.
        u32 offset = sequence ? seriesCount * (seriesBytes / 16) : 516 + 128 + 1 + 16 * 64 * 36;
        u32 delta = sequence ? (seriesFrames * seriesBytes + seriesCount * motionBytes) / 16 : 0;
        u32 push[] = {offset, 0, delta, u32(now)};
        VkDescriptorImageInfo linear{historySampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        Arg args[] = {grid,   output,   end,     scale,    sequence ? series : samples,
                      repro,  viewport, prevEnd, oldScale, prevField,
                      linear, world};
        volume.run(cb, 8, 9, 1, args, push);
        if (!sequence && readSections) {
            // Fixed memory budget. At 4K read back 16 horizontal sections
            // of incident light, preserving the original depth resolution.
            constexpr u32 rows = 16, capacity = 16 * (2 + 512 * rows * 128);
            u64 bytes = 16 * (2 + u64(size.width) * rows * size.depth);
            if (bytes <= capacity && capacity <= d.props.limits.maxStorageBufferRange &&
                (sections.buffer || sections.create(capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)) &&
                sections.ptr) {
                sectionBytes = u32(bytes);
                push[1] = rows;
                args[4] = sections;
                computeBarrier(d, cb);
                volume.run(cb, groups(size.width, 8), rows / 4, 1, args, push);
            }
        }
    }
    computeBarrier(d, cb);
    barrier(d, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    d.vk.CmdSetEvent(cb, sequence ? seriesDone[seriesCount++] : volumeDone,
                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    restoreCompute(d, c);
}
void LightingProbe::finish(VkCommandBuffer cb) {
    barrier(d, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    d.vk.CmdSetEvent(cb, done, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
}
void LightingProbe::flush(u64 capture) {
    if (!frame || d.vk.GetEventStatus(d.handle, done) != VK_EVENT_SET)
        return;
    if (pendingVolume && d.vk.GetEventStatus(d.handle, volumeDone) != VK_EVENT_SET)
        return;
    if (mediumHeader[0] && d.vk.GetEventStatus(d.handle, mediumDone) != VK_EVENT_SET)
        return;
    pendingVolume = false;
    captureBuffer = {};
    if (frame == capture) {
        if (sectionBytes) {
            std::ofstream sectionFile(dataDir() / "volume.bin", std::ios::binary);
            sectionFile.write(static_cast<const char*>(sections.ptr), sectionBytes);
            if (mediumHeader[0] && !std::memcmp(mediumHeader.data(), sections.ptr, sizeof(u32) * 5)) {
                std::ofstream material(dataDir() / "medium.bin", std::ios::binary);
                material.write(reinterpret_cast<const char*>(mediumHeader.data()), sizeof(mediumHeader));
                material.write(static_cast<const char*>(medium.ptr), (sectionBytes - 32) / 2);
            }
        }
        if (detailBytes) {
            std::ofstream detailFile(dataDir() / "surface.bin", std::ios::binary);
            detailFile.write(static_cast<const char*>(records.ptr), detailBytes);
        }
        std::ofstream out(dataDir() / "lighting.bin", std::ios::binary);
        out.write(static_cast<const char*>(samples.ptr), std::streamsize(samples.size));
        if (!instanceShapes.empty()) {
            constexpr u32 begin = 516 + 128 + 64 * 36 * 8 + 1;
            auto data = static_cast<const float*>(samples.ptr);
            Map<u32, u32> missing;
            for (u32 j = 0; j < 64 * 36; j++) {
                auto entry = data + 4 * (begin + j);
                if (entry[0] != 4 || !(entry[3] >= 16 && entry[3] < 16777216) || (u32(entry[3]) & 8))
                    continue;
                auto offset = ((u32(entry[3]) >> 4) - 1) * 64;
                if (instanceShapes.contains(offset))
                    ++missing[offset];
            }
            std::vector<std::pair<u32, u32>> top;
            for (auto& [offset, n] : missing)
                top.emplace_back(n, offset);
            auto count = std::min<size_t>(16, top.size());
            std::partial_sort(top.begin(), top.begin() + count, top.end(), std::greater<>());
            for (size_t j = 0; j < count; ++j) {
                auto [hits, index] = top[j];
                auto& s = instanceShapes[index];
                log("bounce fallback hits=%u base=%u vb=%llu+%u/%u ib=%llu+%u count=%u tile=%u masked=%d "
                    "terrain=%d",
                    hits, index, id(s.vertex), s.start, s.stride, id(s.index), s.first, s.count, s.tile,
                    s.cutout, int(s.terrain != 0));
            }
        }
        log("sampled lighting frame=%llu written=%d", id(frame), out.good());
    }
    mediumHeader = {};
    frame = 0;
    instanceShapes.clear();
}
bool History::create(u32 w, u32 h, u32 x, u32 y) {
    constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    return direct.create(u64(w) * h * 16, storage) && indirect.create(u64(x) * y * 32, storage);
}
Restir::~Restir() {
    if (linearRepeat)
        d.vk.DestroySampler(d.handle, linearRepeat, nullptr);
    if (linearClamp)
        d.vk.DestroySampler(d.handle, linearClamp, nullptr);
}
bool Restir::create(u32 w, u32 h, bool performance) {
    strideX = std::clamp(envInt("BG3PT_GI_STRIDE_X", performance ? 3 : 2), 1, 3);
    strideY = std::clamp(envInt("BG3PT_GI_STRIDE_Y", performance ? 3 : 2), 1, 3);
    sampleGlossy = envInt("BG3PT_SAMPLE_GLOSSY", performance) != 0;
    glossyRoulette = envInt("BG3PT_GLOSSY_ROULETTE", performance) != 0;
    log("GI stride=%ux%u sampleGlossy=%u glossyRoulette=%u compact=%u", strideX, strideY, u32(sampleGlossy),
        u32(glossyRoulette), u32(compact));
    spatial = std::clamp(envInt("BG3PT_SPATIAL", 1), 0, 4);
    candidates = std::clamp(envInt("BG3PT_LOCAL_CANDIDATES", 4), 1, 32);
    tilesX = groups(w, strideX);
    tilesY = groups(h, strideY);
    if (u64(w) * h * 16 > d.props.limits.maxStorageBufferRange ||
        u64(tilesX) * tilesY * 32 > d.props.limits.maxStorageBufferRange)
        return false;
    if (!parameters.create(sizeof(Push),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT))
        return false;
    const u64 pixels = u64(w) * h;
    // GI can borrow the work buffer until full-resolution resolve. Reserve
    // one exact, 26-word record per pilot. The dispatch never needs to
    // truncate a path, even if every pilot survives diffuse roulette.
    const u64 reflectionBytes = 32 + pixels * 8 + ((pixels + 7) / 8) * 64;
    const u64 pilots = u64(tilesX) * tilesY;
    // Start the 16-job tiles at byte 128. Round up for a partial final tile.
    const u64 giBytes = 128 + (pilots + 15) / 16 * 16 * 104;
    hasGIQueue = (queueGI || d.trace.detail) && multiBounce &&
                 pilots <= 128ull * d.props.limits.maxComputeWorkGroupCount[0] &&
                 giBytes <= d.props.limits.maxStorageBufferRange && giBytes <= 2 * reflectionBytes;
    const u64 workBytes = hasGIQueue ? std::max(reflectionBytes, giBytes) : reflectionBytes;
    if (workBytes > d.props.limits.maxStorageBufferRange ||
        !work.create(workBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT))
        return false;
    for (auto& set : history)
        if (!set.create(w, h, tilesX, tilesY))
            return false;
    const std::initializer_list<VkDescriptorType> giLayout{
        UBO,       UBO,       UBO,       UBO,   SSBO, SSBO, SSBO, SSBO, SSBO,      ReadImage, ReadImage,
        ReadImage, ReadImage, ReadImage, Scene, SSBO, SSBO, SSBO, SSBO, ReadImage, ReadImage, SSBO};
    if (!indirect.create("indirect", giLayout, sizeof(Push)))
        return false;
    if (hasGIQueue && (!giPrepare.create("gi_prepare", giLayout, sizeof(Push)) ||
                       !giFinish.create("gi_finish", giLayout, sizeof(Push))))
        return false;
    if (!viewAir.create(64, 36, VK_FORMAT_R16G16B16A16_SFLOAT, 64) ||
        !aerial.create("aerial",
                       {UBO, UBO, UBO, UBO, SSBO, SSBO, SSBO, SSBO, SSBO, ReadImage, ReadImage, ReadImage,
                        ReadImage, ReadImage, Scene, SSBO, SSBO, WriteImage},
                       sizeof(Push)))
        return false;
    if (!resolve.create("resolve", resolveBindings, sizeof(Push)) ||
        !refine.create("refine", resolveBindings, sizeof(Push)) ||
        !continuation.create("continuation", resolveBindings, sizeof(Push)))
        return false;
    // Specializing the ordinary play path lets the driver drop the
    // diagnostic views and the three location-specific emitter sets.
    resolveTiles3 = strideX == 3 && strideY == 3;
    const VkBool32 options[] = {VK_TRUE, VkBool32(resolveTiles3)};
    const VkSpecializationMapEntry entries[] = {{0, 0, sizeof(VkBool32)},
                                                {1, sizeof(VkBool32), sizeof(VkBool32)}};
    const VkSpecializationInfo specialization{2, entries, sizeof(options), options};
    if (envInt("BG3PT_SPECIALIZE_RESOLVE", 1) &&
        !resolveFull.create("resolve", resolveBindings, sizeof(Push), VK_NULL_HANDLE, {}, &specialization))
        log("Using dynamic lighting resolve for all modes");
    // The GI pair uses constant 0 for corrected reuse with one previous
    // receiver. Constant 1 selects the same pilot layout as the resolve.
    if (hasGIQueue && giReuse == 2 && spatial == 1 && envInt("BG3PT_SPECIALIZE_GI", 1) &&
        (!giPrepareFull.create("gi_prepare", giLayout, sizeof(Push), VK_NULL_HANDLE, {}, &specialization) ||
         !giFinishFull.create("gi_finish", giLayout, sizeof(Push), VK_NULL_HANDLE, {}, &specialization)))
        log("Using dynamic GI queue for all modes");
    const std::initializer_list<VkDescriptorType> fogLayout{
        UBO,        UBO,  UBO,       UBO,  SSBO,  SSBO, SSBO, SSBO,       SSBO,     ReadImage,
        WriteImage, SSBO, ReadImage, SSBO, Scene, SSBO, SSBO, WriteImage, ReadImage};
    if (!volumeMedium.create("volume_medium",
                             {ReadImage, ReadImage, WriteImage, VK_DESCRIPTOR_TYPE_SAMPLER}) ||
        !volume.create("volume", fogLayout, sizeof(Push)) ||
        !volumeGI.create("volume_gi", fogLayout, sizeof(Push)))
        return false;
    if (!volumeSmooth.create("volume_smooth",
                             {ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER, WriteImage, UBO, UBO, UBO, ReadImage,
                              ReadImage, SSBO, SSBO, ReadImage},
                             sizeof(FogFilter)))
        return false;
    if (!volumeFilter.create("volume_filter",
                             {UBO, UBO, UBO, ReadImage, ReadImage, ReadImage, ReadImage, SSBO, SSBO,
                              VK_DESCRIPTOR_TYPE_SAMPLER, WriteImage, ReadImage},
                             sizeof(FogFilter)))
        return false;
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (d.vk.CreateSampler(d.handle, &sampler, nullptr, &linearClamp) != VK_SUCCESS)
        return false;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    if (d.vk.CreateSampler(d.handle, &sampler, nullptr, &linearRepeat) != VK_SUCCESS ||
        !scatter.create("scatter", {UBO, UBO, SSBO}, 0) ||
        !atmosphere.create(
            "atmosphere", {UBO, UBO, SSBO, ReadImage, ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER, SSBO, UBO}, 4) ||
        !exposureMeter.create("meter", {UBO, SSBO, ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER, WriteImage}, 4) ||
        !solarMask.create("solar_mask", {UBO, ReadImage, ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER, SSBO}, 0) ||
        !cloudFilter.create("cloud_filter", {SSBO, SSBO, WriteImage, UBO, SSBO, ReadImage}, 8) ||
        !clouds.create("cloud",
                       {UBO, UBO, SSBO, ReadImage, ReadImage, ReadImage, ReadImage, ReadImage,
                        VK_DESCRIPTOR_TYPE_SAMPLER, WriteImage, SSBO, SSBO, SSBO, UBO, SSBO},
                       24))
        return false;
    if (!emitters.create("emitters", {UBO, UBO, UBO, UBO, SSBO, SSBO, SSBO, SSBO, SSBO}, sizeof(EmitterGrid)))
        return false;
    width = w;
    height = h;
    log("ReSTIR DI %ux%u GI %ux%u history=%llu MiB spatial=%u local=%u edgeReuse=%u roulette=%u "
        "sampleGlossy=%u queueGI=%u specializedResolve=%u specializedGI=%u",
        w, h, tilesX, tilesY, id((history[0].direct.size + history[0].indirect.size) >> 19), spatial,
        candidates, u32(edgeReuse), u32(multiBounce && roulette), u32(sampleGlossy),
        u32(hasGIQueue && queueGI), u32(resolveFull.pipeline != VK_NULL_HANDLE), u32(specializedGI()));
    return true;
}
void Restir::rememberSky(Command& c) {
    std::shared_lock tracker(d.mutex);
    for (u32 j = 0; j < 2; ++j) {
        backdrops[j] = {};
        auto in = c.gfxSets.read(d, 2, j + 1);
        auto view = lookup(d.views, in.image.imageView);
        auto img = view ? lookup(d.images, view->image) : nullptr;
        if (in.type == ReadImage && img && view->type == VK_IMAGE_VIEW_TYPE_2D &&
            view->range.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
            (img->usage & VK_IMAGE_USAGE_SAMPLED_BIT) &&
            !(img->usage & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)))
            backdrops[j] = {in.image, img->serial, d.frame.load()};
    }
}
bool Restir::cloud(Command& c, Geometry& geo, u32 mode) {
    auto& cache = geo.textures;
    if (!clouds.pipeline || !cache.enabled || cache.slots.size() <= TextureCache::skyTile)
        return false;
    std::array<Arg, 15> args{};
    Arg air, layers[2];
    u32 available = 0;
    u64 serial = 0;
    u32 w = 0, h = 0;
    {
        std::shared_lock tracker(d.mutex);
        auto at = [&](u32 set, u32 b) { return c.csSets.read(d, set, b); };
        args[0] = at(0, 1);
        args[1] = at(1, 0);
        args[2] = at(1, 2);
        args[13] = at(0, 0);
        for (auto [i, minimum] : {std::pair{0, 400u}, {1, 256u}, {2, 4u}, {13, 4u}})
            if (!args[i].buffer.buffer || args[i].buffer.range < minimum)
                return false;
        args[3] = at(1, 3);
        args[4] = at(1, 4);
        args[5] = at(1, 5);
        args[6] = at(5, 4);
        args[7] = at(5, 5);
        air = at(5, 0);
        if (!air.buffer.buffer || air.buffer.range < 64)
            return false;
        // A constant sky has no dependency on the placeholder textures
        // bound by the backdrop draw. Recording that draw concurrently
        // must not invalidate an otherwise usable cloud reservoir.
        float background[4]{1, 0, 0, 1};
        if (auto rows = d.mapped(args[0].buffer, 13 * 16))
            std::memcpy(background, rows + 12 * 16, sizeof(background));
        for (u32 j = 0; j < 2; ++j) {
            // A valid 2D descriptor is needed even for a constant sky.
            layers[j] = args[6];
            const auto& layer = backdrops[j];
            if (background[3 * j] != 1 || !layer.serial || d.frame.load() - layer.frame > 1)
                continue;
            auto view = lookup(d.views, layer.image.imageView);
            auto img = view ? lookup(d.images, view->image) : nullptr;
            if (img && img->serial == layer.serial) {
                layers[j] = layer.image;
                available |= 1u << j;
                serial = (serial ^ img->serial) * 1099511628211ull;
            }
        }
        args[8] = VkDescriptorImageInfo{linearRepeat, {}, {}};
        args[9] = at(1, 7);
        for (auto i : {9, 3, 4, 5, 6, 7}) {
            auto& in = args[i].image;
            auto view = lookup(d.views, in.imageView);
            auto img = view ? lookup(d.images, view->image) : nullptr;
            if (!img || view->type != ((i == 4 || i == 5) ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D) ||
                view->range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)
                return false;
            if (i == 9) {
                if (!(img->usage & VK_IMAGE_USAGE_STORAGE_BIT) ||
                    view->format != VK_FORMAT_R16G16B16A16_SFLOAT ||
                    in.imageLayout != VK_IMAGE_LAYOUT_GENERAL || view->range.baseMipLevel)
                    return false;
                w = img->size.width;
                h = img->size.height;
                if (!w || !h || w > width || h > height)
                    return false;
            } else {
                if (!(img->usage & VK_IMAGE_USAGE_SAMPLED_BIT))
                    return false;
                if (i == 3 &&
                    (view->format != VK_FORMAT_R16_SFLOAT || img->size.width != w || img->size.height != h))
                    return false;
                if (i > 3)
                    serial = (serial ^ img->serial) * 1099511628211ull;
            }
        }
        // Split-screen view rectangles require independent history ranges.
        auto viewport = at(0, 4);
        auto range = d.mapped(viewport.buffer, 40);
        u32 bounds[4]{};
        if (!range)
            return false;
        std::memcpy(bounds, range + 24, 16);
        if (bounds[0] || bounds[1] || bounds[2] != w - 1 || bounds[3] != h - 1)
            return false;
    }
    // Screen pixels, the world-space sky grid and five uint4 camera / light rows.
    const u64 bytes = (u64(w) * h + 128 * 64 + 5) * 16;
    if (!cloudWidth) {
        for (auto& workspace : cloudHistory) {
            if (!workspace.buffer && !workspace.create(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT))
                return false;
            if (workspace.size < bytes)
                return false;
        }
        cloudWidth = w;
        cloudHeight = h;
    }
    if (w != cloudWidth || h != cloudHeight)
        return false;
    u64 frame = d.frame.load() + 1;
    if (multipleSky && mode != 14) {
        serial ^= 0x8000000000000000ull;
        available |= 4u;
    }
    if (mode != 14 && hazePercent) {
        available |= u32(hazePercent) << 8;
        serial ^= u64(hazePercent) << 48;
    }
    bool reuse = cloudPass && cloudFrame + 1 == frame && cloudSerial == serial && mode == cloudMode;
    u32 push[] = {w, h, cloudPass, u32(reuse), mode, u32(authoredClouds)};
    args[10] = cloudHistory[(cloudPass + 1) & 1];
    args[11] = cloudHistory[cloudPass & 1];
    const auto offset = TextureCache::offset(TextureCache::skyTile);
    const VkDeviceSize partition = 16384 * 4;
    args[12] = VkDescriptorBufferInfo{cache.atlas.buffer, offset, partition};
    args[14] = VkDescriptorBufferInfo{cache.atlas.buffer, offset + partition, partition * 3};
    auto cb = c.handle;
    auto cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    bool timing = d.trace.timeStages();
    if (timing)
        d.trace.stamp(d, c, GpuPass::Sky, true);
    if (c.trace)
        d.trace.begin(d, c, "pt-atmosphere", "layers=" + std::to_string(available));
    barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, cs,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (available & 4u) {
        scatter.run(cb, 24, 1, {args[0], air, args[14]}, nullptr);
        computeBarrier(d, cb);
    }
    atmosphere.run(cb, 16, 8, {args[0], air, args[2], layers[0], layers[1], args[8], args[14], args[1]},
                   &available);
    computeBarrier(d, cb);
    if (c.trace) {
        d.trace.end(d, c);
        d.trace.begin(d, c, "pt-clouds",
                      std::to_string(w) + "x" + std::to_string(h) + " history=" + std::to_string(reuse));
    }
    clouds.run(cb, groups(std::max(w, 128u), 8), groups(h + 64, 8), 1, args, push);
    if (mode != 14) {
        computeBarrier(d, cb);
        cloudFilter.run(cb, groups(w, 8), groups(h, 8),
                        {args[2], args[11], args[9], args[1], args[14], args[3]}, push);
    }
    barrier(d, cb, cs, VK_ACCESS_SHADER_WRITE_BIT, cs | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT);
    restoreCompute(d, c);
    if (c.trace)
        d.trace.end(d, c);
    if (timing)
        d.trace.stamp(d, c, GpuPass::Sky, false);
    ++cloudPass;
    cloudFrame = frame;
    cloudSerial = serial;
    cloudMode = mode;
    return true;
}
bool Restir::meter(Command& c) {
    if (!meterLevel || !exposureMeter.pipeline)
        return false;
    Descriptor input, target, adaptation, window;
    {
        std::shared_lock tracker(d.mutex);
        auto at = [&](u32 b) { return c.csSets.read(d, 1, b); };
        input = at(1);
        adaptation = at(2);
        target = at(3);
        window = at(4);
        auto matches = [&](const Descriptor& x, VkFormat fmt, u32 w, u32 h, VkImageUsageFlags use) {
            auto view = lookup(d.views, x.image.imageView);
            auto img = view ? lookup(d.images, view->image) : nullptr;
            return img && (img->usage & use) != 0 && view->type == VK_IMAGE_VIEW_TYPE_2D &&
                   view->format == fmt && !view->range.baseMipLevel && img->size.width == w &&
                   img->size.height == h;
        };
        if (input.type != ReadImage ||
            !matches(input, VK_FORMAT_B10G11R11_UFLOAT_PACK32, width, height, VK_IMAGE_USAGE_SAMPLED_BIT) ||
            target.type != WriteImage || target.image.imageLayout != VK_IMAGE_LAYOUT_GENERAL ||
            !matches(target, VK_FORMAT_R16_SFLOAT, 64, 64, VK_IMAGE_USAGE_STORAGE_BIT) ||
            adaptation.type != SSBO || !adaptation.buffer.buffer || adaptation.buffer.range < 4 ||
            (window.type != UBO && window.type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) ||
            !window.buffer.buffer || window.buffer.range < 16)
            return false;
    }
    // Only the reduction into the 64x64 EV image changes. Leave temporal
    // adaptation, bias, bounds, re-exposure and tone mapping to the game.
    if (c.trace)
        d.trace.begin(d, c, "pt-meter", "level=" + std::to_string(meterLevel));
    VkDescriptorImageInfo linear{linearRepeat, {}, {}};
    exposureMeter.run(c.handle, 64, 64, {window, adaptation, input, linear, target}, &meterLevel);
    restoreCompute(d, c);
    if (c.trace)
        d.trace.end(d, c);
    return true;
}
void Restir::projectSun(VkCommandBuffer cb, Geometry& geo, const Inputs& v) {
    auto offset = TextureCache::offset(TextureCache::skyTile);
    VkDescriptorBufferInfo field{geo.textures.atlas.buffer, offset, 65536 * 4};
    VkDescriptorImageInfo wrap{linearRepeat, {}, {}};
    computeBarrier(d, cb);
    const Arg inputs[]{v.lighting, v.solarMask[0], v.solarMask[1], wrap, field};
    solarMask.run(cb, 8, 8, 2, inputs, nullptr);
    computeBarrier(d, cb);
}
bool Restir::assign(Command& c) {
    if (!emitters.pipeline || !width)
        return false;
    EmitterGrid p{};
    Arg args[9];
    {
        std::shared_lock tracker(d.mutex);
        auto at = [&](u32 binding) { return c.csSets.read(d, 1, binding).buffer; };
        auto params = at(42), config = at(3);
        auto data = d.mapped(config, 32);
        auto grid = d.mapped(params, 512);
        if (!data || !grid)
            return false;
        float dims[2];
        u32 counts[6], tile, maxZ;
        std::memcpy(&dims, grid + 488, 8);
        std::memcpy(&tile, grid + 496, 4);
        std::memcpy(&maxZ, grid + 500, 4);
        std::memcpy(&counts, data + 8, 24);
        std::memcpy(p.step, data, 8);
        if (!tile || maxZ >= 1024 ||
            !(p.step[0] > 0 && p.step[1] > 0 && dims[0] == groups(width, tile) &&
              dims[1] == groups(height, tile)))
            return false;
        p.width = u32(dims[0]);
        p.height = u32(dims[1]);
        p.slices = maxZ + 1;
        p.points = counts[0];
        p.spots = counts[1];
        p.projectors = counts[2];
        p.volumes = counts[4];
        p.capacity = counts[5];
        p.bounceGrid = bounceGrid;
        args[0] = c.csSets.read(d, 0, 1);
        args[1] = c.csSets.read(d, 0, 2);
        args[2] = c.csSets.read(d, 0, 4);
        args[3] = params;
        args[4] = at(28);
        args[5] = at(32);
        args[6] = at(4);
        args[7] = at(0);
        args[8] = at(1);
        for (auto& x : args)
            if (!x.buffer.buffer)
                return false;
        if (args[0].buffer.range < 400 || args[1].buffer.range < 224 || args[2].buffer.range < 48 ||
            p.points > 4095 || p.spots > 4095 || p.projectors > 1023 || p.volumes > 1024 ||
            u64(p.points + p.spots) * 80 > args[4].buffer.range ||
            u64(p.projectors) * 128 > args[5].buffer.range || u64(p.volumes) * 144 > args[6].buffer.range ||
            u64(p.width) * p.height * p.slices * 16 > args[7].buffer.range ||
            u64(p.capacity) * 4 > args[8].buffer.range ||
            p.capacity < 3u + p.points + p.spots + p.projectors + p.volumes)
            return false;
    }
    bool timing = d.trace.timeStages();
    if (timing)
        d.trace.stamp(d, c, GpuPass::Emitters, true);
    if (c.trace)
        d.trace.begin(d, c, "pt-emitters",
                      std::to_string(p.points) + " points " + std::to_string(p.spots) + " spots " +
                          std::to_string(p.projectors) + " projectors " + std::to_string(p.volumes) +
                          " media");
    barrier(d, c.handle, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    emitters.run(c.handle, groups(p.width, 4), groups(p.height, 4), groups(p.slices, 4), args, &p);
    computeBarrier(d, c.handle);
    restoreCompute(d, c);
    if (c.trace)
        d.trace.end(d, c);
    if (timing)
        d.trace.stamp(d, c, GpuPass::Emitters, false);
    return true;
}
void Restir::run(Command& c, const Inputs& v, Guides& g, Geometry& geo, const CameraSnapshot& camera,
                 int mode, bool rr, bool reset) {
    auto cb = c.handle;
    auto& old = history[(pass + 1) & 1];
    auto& current = history[pass & 1];
    Push p{};
    p.width = width;
    p.height = height;
    p.tilesX = tilesX;
    p.tilesY = tilesY;
    p.strideX = strideX;
    p.strideY = strideY;
    p.candidates = candidates;
    p.spatial = spatial;
    lastDepth = v.depth;
    p.frame = pass++;
    p.alphaBase = geo.maxTriangles;
    p.cells = u32(v.clusters.buffer.range / 16);
    p.listSize = u32(v.indices.buffer.range / 4);
    p.lightCount = u32(v.lights.buffer.range / 80);
    p.projectorCount = u32(v.projectors.buffer.range / 128);
    p.mode = u32(mode);
    p.flags = (rr ? 1u : 0u) | (g.emissionValid ? 2u : 0u) | (multiBounce ? 4u : 0u);
    if (edgeReuse && giReuse)
        p.flags |= 32u;
    if (multiBounce && roulette)
        p.flags |= 16u;
    // This compact field is otherwise used for the instance debug view.
    // The title camera descends into a separate set below the terrain.
    u32 rig = 0;
    if (mode != 10 && std::abs(camera.position[0] - 1000.f) < 32.f &&
        std::abs(camera.position[1] + 120.f) < 48.f && std::abs(camera.position[2] + 1082.f) < 32.f)
        rig = menuLights << 10;
    else if (mode != 10 && std::abs(camera.position[0] + 616.f) < 128.f &&
             std::abs(camera.position[1] - 14.f) < 128.f && std::abs(camera.position[2] - 353.f) < 128.f)
        rig = forgeLights << 10;
    else if (mode != 10 && std::abs(camera.position[0] - 99.f) < 56.f &&
             std::abs(camera.position[1] - 44.f) < 56.f && std::abs(camera.position[2] + 113.f) < 56.f)
        rig = colonyLights << 10;
    p.flags |= rig;
    if (sampleGlossy)
        p.flags |= 256u;
    if (glossyRoulette && mode != 10)
        p.flags |= 1u << 30;
    if (compact && mode != 10)
        p.flags |= 1u << 31;
    if (mode != 10 && giReuse >= 2)
        p.flags |= 512u;
    const auto motionDelta = camera.since(previous);
    for (int j = 0; j < 3; ++j) {
        p.previousForward[j] = previous.view[j * 4 + 2];
        float px = previous.projection[0], py = previous.projection[5];
        p.previousRight[j] = previous.view[j * 4] / (std::abs(px) > 1.e-6f ? px : 1.f);
        p.previousUp[j] = previous.view[j * 4 + 1] / (std::abs(py) > 1.e-6f ? py : 1.f);
        p.previousOrigin[j] = previous.position[j] - camera.position[j];
    }
    p.previousRight[3] = previous.jitter[0];
    p.previousUp[3] = previous.jitter[1];
    cameraCut = motionDelta.cut;
    if (cameraCut && d.trace.detail && previous.frame)
        log("camera discontinuity frame=%llu previous=%llu distance=%.3f cosine=%.4f projection=%.4f",
            id(camera.frame), id(previous.frame), std::sqrt(motionDelta.distance2), motionDelta.cosine,
            camera.projection[0] - previous.projection[0]);
    const bool continuous = !reset && g.motionValid && p.mode == lastMode;
    p.history = continuous && !cameraCut;
    permitHistory = p.history;
    // Projection jitter leaves the view transform unchanged. Keep the
    // regular moving filter while turning or translating, then let the
    // two levels of fog history catch up before favouring fine detail.
    if (!permitHistory)
        fogMotion = 14;
    else if (motionDelta.distance2 > .000225f || motionDelta.cosine < .99995f)
        fogMotion = 15;
    else if (fogMotion)
        --fogMotion;
    // BG3 records clouds and deferred lighting on separate workers. They
    // submit in that order, but the lighting worker can enter here before
    // this frame's cloud worker. The barrier below observes the GPU write
    // in either recording order. Fog and surface history must restart on
    // a camera collision. The atmosphere is world-space and the near
    // shadow grid has a 4 m cell, so a smaller translation alone need
    // not switch off the sky. Never bridge a reset, frame gap or relight.
    const u64 frame = d.frame.load() + 1;
    const bool lateCloud = cloudFrame && cloudFrame + 1 == frame && continuous && !motionDelta.skyCut;
    if (aerialLighting && cloudMode == p.mode && (cloudFrame == frame || lateCloud))
        p.flags |= 8u;
    if ((p.flags & 8u) && authoredClouds && v.solarMask[0].image.imageView &&
        v.solarMask[1].image.imageView && mode != 14)
        p.flags |= 64u;
    if (d.trace.detail && aerialLighting &&
        (c.trace || (cloudFrame && cloudFrame + 1 == frame && p.frame % 60 == 0)))
        log("aerial active=%u frame=%llu cloud=%llu mode=%d/%u", u32((p.flags & 8u) != 0), id(frame - 1),
            id(cloudFrame ? cloudFrame - 1 : 0), mode, cloudMode);
    // A fog path often meets a surface that receives no direct light.
    // Continue it to the sky or another emitter with the same survival
    // policy as surface GI. Never import screen-space emission into fog.
    weatherFlags = (p.flags & (4u | 8u | 16u | 64u | 512u)) | rig;
    previous = camera;
    lastMode = p.mode;
    if (c.trace || p.frame % 600 == 0)
        log("sample frame=%u history=%u motion=%u lists=%u/%u lights=%u/%u", p.frame, p.history,
            g.motionValid, p.cells, p.listSize, p.lightCount, p.projectorCount);
    VkDescriptorImageInfo motion = g.motionValid ? g.motion.descriptor() : v.normal.image;
    barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    p.cookieCount = cookieCount = geo.textures.uploadCookies(c, linearClamp);
    // Keep the 32-descriptor resolve within the Vulkan push-descriptor
    // budget. The tail of the reserved sky tile is outside both shadow
    // grids. Copy this frame's raw material coefficients, never light.
    static_assert(TextureCache::skyTile <= TextureCache::large);
    const auto tableEnd = TextureCache::offset(TextureCache::skyTile + 1);
    auto& atlas = geo.textures.atlas;
    if (v.profiles.buffer.buffer && atlas.size >= tableEnd)
        p.flags |= 128u;
    if (c.trace)
        log("transmission profiles=%u frame=%llu", u32((p.flags & 128u) != 0), id(frame - 1));
    // The forward command buffer can be recorded before this one on a
    // different thread. Submit the frame index and dimensions in GPU order.
    constexpr auto queueStages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    constexpr auto queueAccess =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    barrier(d, cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | queueStages,
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT | ((p.flags & 128u) ? VK_ACCESS_TRANSFER_READ_BIT : 0));
    if (p.flags & 128u) {
        const VkBufferCopy copy{0, tableEnd - Inputs::profileBytes, Inputs::profileBytes};
        d.vk.CmdCopyBuffer(cb, v.profiles.buffer.buffer, atlas.buffer, 1, &copy);
    }
    d.vk.CmdUpdateBuffer(cb, parameters.buffer, 0, sizeof(p), &p);
    // Keep Y in sync with workRows() for images above 4,194,304 pixels.
    const u32 rows = groups(width * height, 128 * 32768);
    const u32 header[] = {0, rows, 1, 0, 0, rows, 1, 0, 0, 1, 1, 0};
    d.vk.CmdUpdateBuffer(cb, work.buffer, 0, sizeof(header), header);
    barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, queueStages, queueAccess);
    g.begin(cb);
    if (!p.frame)
        viewAir.transition(cb, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    bool timing = d.trace.timeStages();
    if (p.flags & 8) {
        ++c.stats.aerial;
        c.stats.lateCloud += lateCloud;
        if (timing)
            d.trace.stamp(d, c, GpuPass::Aerial, true);
        if (p.flags & 64u) {
            if (c.trace)
                d.trace.begin(d, c, "pt-solar-mask", "64x64x2");
            projectSun(cb, geo, v);
            if (c.trace)
                d.trace.end(d, c);
        }
        if (c.trace)
            d.trace.begin(d, c, "pt-aerial", "64x36x32");
        aerial.run(cb, 32, 36,
                   {v.lighting, v.camera, v.viewport, v.params, v.scale, v.clusters, v.indices, v.lights,
                    v.projectors, v.normal, v.base, v.material, v.depth, motion, geo.top, geo.stream,
                    geo.textures.atlas, viewAir},
                   &p);
        if (c.trace)
            d.trace.end(d, c);
        if (timing)
            d.trace.stamp(d, c, GpuPass::Aerial, false);
        // No dependency between the aerial and indirect passes. The
        // barrier before the resolve covers both of their writes.
        if (mode == 6)
            computeBarrier(d, cb);
    }
    if (mode != 6) {
        if (timing)
            d.trace.stamp(d, c, GpuPass::Indirect, true);
        if (c.trace)
            d.trace.begin(d, c, "pt-gi");
        // The indirect pass always uses two new proposals at a bounce.
        // Its candidate field selects the diagnostic reuse policy instead.
        auto gi = p;
        gi.candidates = u32(giReuse);
        if (!giReuse)
            gi.history = 0;
        if (giReuse == 3)
            gi.spatial = 0;
        const std::array<Arg, 22> inputs{v.lighting,
                                         v.camera,
                                         v.viewport,
                                         v.params,
                                         v.scale,
                                         v.clusters,
                                         v.indices,
                                         v.lights,
                                         v.projectors,
                                         v.normal,
                                         v.base,
                                         v.material,
                                         v.depth,
                                         motion,
                                         geo.top,
                                         geo.stream,
                                         old.indirect,
                                         current.indirect,
                                         geo.textures.atlas,
                                         g.emissionValid ? g.emission.descriptor() : v.base.image,
                                         v.fiber,
                                         work};
        if (queueGI && hasGIQueue && multiBounce) {
            const bool fixed = specializedGI();
            const auto& prepare = fixed ? giPrepareFull : giPrepare;
            const auto& finish = fixed ? giFinishFull : giFinish;
            prepare.run(cb, groups(tilesX, 8), groups(tilesY, 8), 1, inputs, &gi);
            barrier(d, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, queueStages,
                    queueAccess);
            finish.bind(cb, inputs, &gi);
            d.vk.CmdDispatchIndirect(cb, work.buffer, 32);
            // Resolve can now recycle the same memory for its reflection queue.
            barrier(d, cb, queueStages, queueAccess, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        } else {
            indirect.run(cb, groups(tilesX, 8), groups(tilesY, 8), 1, inputs, &gi);
            computeBarrier(d, cb);
        }
        if (c.trace)
            d.trace.end(d, c);
        if (timing)
            d.trace.stamp(d, c, GpuPass::Indirect, false);
    }
    if (timing)
        d.trace.stamp(d, c, GpuPass::Resolve, true);
    if (c.trace)
        d.trace.begin(d, c, "pt-di-resolve", "mode=" + std::to_string(mode));
    const std::array<Arg, 32> resolveArgs{
        v.lighting,
        v.camera,
        v.viewport,
        v.params,
        v.scale,
        v.clusters,
        v.indices,
        v.lights,
        v.projectors,
        v.normal,
        v.base,
        v.material,
        v.depth,
        motion,
        geo.top,
        geo.stream,
        old.direct,
        current.direct,
        current.indirect,
        v.diffuse,
        v.specular,
        g.diffuse,
        g.specular,
        g.normal,
        g.distance,
        geo.textures.atlas,
        g.emissionValid ? g.emission.descriptor() : v.base.image,
        work,
        viewAir,
        VkDescriptorImageInfo{linearClamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED},
        old.indirect,
        v.fiber};
    resolveKernel(mode, rig).run(cb, groups(width, 8), groups(height, 8), 1, resolveArgs, &p);
    if (timing)
        d.trace.stamp(d, c, GpuPass::Resolve, false);
    if (c.trace)
        d.trace.end(d, c);
    if (mode != 6 && mode != 9 && mode != 10 && mode != 14) {
        if (c.trace)
            d.trace.begin(d, c, "pt-refine");
        barrier(d, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, queueStages,
                queueAccess);
        if (timing)
            d.trace.stamp(d, c, GpuPass::Refine, true);
        refine.bind(cb, resolveArgs, &p);
        d.vk.CmdDispatchIndirect(cb, work.buffer, 0);
        if (compact) {
            barrier(d, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, queueStages,
                    queueAccess);
            continuation.bind(cb, resolveArgs, &p);
            d.vk.CmdDispatchIndirect(cb, work.buffer, 16);
        }
        if (timing)
            d.trace.stamp(d, c, GpuPass::Refine, false);
        if (c.trace)
            d.trace.end(d, c);
    }
    barrier(d, cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    if (c.trace && envInt("BG3PT_PROBE")) {
        std::lock_guard guard(d.trace.mutex);
        if (!d.trace.probe) {
            auto probe = std::make_shared<LightingProbe>(d);
            if (probe->init())
                d.trace.probe = probe;
        }
        if (d.trace.probe)
            d.trace.probe->capture(c, v, geo, current, motion, work, resolveArgs, &p);
    }
    g.end(cb);
    restoreCompute(d, c);
}
} // namespace pt

namespace pt {
// The setup and lighting descriptors are different. Copy just the local
// material for a second scattering event immediately after setup. Never
// retain an engine view past its valid layout or reuse another view's data.
bool Restir::prepareMedium(Command& c) {
    mediumCommand = {};
    if (!scatterRadius || !pass || !c.replaced || !volumeLighting || lastMode == 14 ||
        (lastMode == 8 && volumeMode == 14))
        return false;
    Descriptor density, end;
    VkExtent3D size{};
    {
        std::shared_lock tracker(d.mutex);
        auto lighting = c.csSets.read(d, 0, 1);
        if (!lighting.buffer.buffer || lighting.buffer.range < 384)
            return false;
        // Only a daylight environment supplies the distant sources
        // sampled here. Lamps and closed interiors use their local paths.
        auto rows = d.mapped(lighting.buffer, 384);
        if (!rows)
            return false;
        float volumeSun, atmosphere, fixed;
        std::memcpy(&volumeSun, rows + 15 * 16 + 12, 4);
        std::memcpy(&atmosphere, rows + 15 * 16 + 4, 4);
        std::memcpy(&fixed, rows + 23 * 16 + 12, 4);
        if (!(volumeSun > 0 && atmosphere > 0 && fixed == 0))
            return false;
        density = c.csSets.read(d, 1, 0);
        end = c.csSets.read(d, 1, 12);
        auto view = lookup(d.views, density.image.imageView);
        auto limit = lookup(d.views, end.image.imageView);
        if (density.type != WriteImage || density.image.imageLayout != VK_IMAGE_LAYOUT_GENERAL || !view ||
            view->type != VK_IMAGE_VIEW_TYPE_3D || view->format != VK_FORMAT_R16G16B16A16_SFLOAT ||
            view->range.baseMipLevel || end.type != ReadImage || !limit ||
            limit->type != VK_IMAGE_VIEW_TYPE_2D || limit->format != VK_FORMAT_R8_UNORM ||
            limit->range.baseMipLevel)
            return false;
        auto src = lookup(d.images, view->image);
        auto last = lookup(d.images, limit->image);
        if (!src || !(src->usage & VK_IMAGE_USAGE_SAMPLED_BIT) || !last ||
            last->size.width != src->size.width || last->size.height != src->size.height ||
            src->size.depth <= 2)
            return false;
        size = src->size;
    }
    u32 w = groups(size.width, 4), h = groups(size.height, 4), depth = groups(size.depth, 2);
    if (!fogMaterial || fogMaterial->size.width != w || fogMaterial->size.height != h ||
        fogMaterial->size.depth != depth) {
        auto image = std::make_shared<GpuImage>(d);
        if (!image->create(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, depth))
            return false;
        fogMaterial = std::move(image);
    }
    c.fogFields.push_back(fogMaterial);
    if (d.trace.timeStages())
        d.trace.stamp(d, c, GpuPass::Volume, true);
    if (c.trace)
        d.trace.begin(d, c, "pt-medium",
                      std::to_string(w) + "x" + std::to_string(h) + "x" + std::to_string(depth));
    fogMaterial->transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    computeBarrier(d, c.handle);
    Arg args[] = {density, end, *fogMaterial,
                  VkDescriptorImageInfo{linearClamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED}};
    volumeMedium.run(c.handle, groups(w, 8), groups(h, 8), depth, args);
    if (c.trace)
        d.trace.end(d, c);
    restoreCompute(d, c);
    mediumCommand = c.handle;
    mediumPass = pass;
    mediumLimit = end.image.imageView;
    mediumSize = size;
    return true;
}

bool Restir::fog(Command& c, Geometry& geo) {
    if (!width || !pass || !c.replaced)
        return false;
    Descriptor lighting, camera, viewport, params, scale, cells, indices, lights, projectors, maxSlice,
        output, prevField, prevScale, repro, prevMax;
    VkExtent3D size{};
    u64 newSerial{};
    u32 reuse{};
    {
        std::shared_lock tracker(d.mutex);
        auto at = [&](u32 binding) { return c.csSets.read(d, 1, binding); };
        lighting = c.csSets.read(d, 0, 1);
        camera = c.csSets.read(d, 0, 2);
        viewport = c.csSets.read(d, 0, 4);
        params = at(42);
        scale = at(16);
        cells = at(26);
        indices = at(27);
        lights = at(28);
        projectors = at(32);
        maxSlice = at(12);
        output = at(0);
        prevField = at(1);
        prevScale = at(2);
        repro = at(10);
        prevMax = at(13);
        auto out = lookup(d.views, output.image.imageView);
        if (!out || out->format != VK_FORMAT_B10G11R11_UFLOAT_PACK32 || out->type != VK_IMAGE_VIEW_TYPE_3D ||
            !maxSlice.image.imageView || !lighting.buffer.buffer || !camera.buffer.buffer ||
            !viewport.buffer.buffer || !params.buffer.buffer || !scale.buffer.buffer ||
            !cells.buffer.buffer || !indices.buffer.buffer || !lights.buffer.buffer ||
            !projectors.buffer.buffer)
            return false;
        auto texture = lookup(d.images, out->image);
        if (!texture)
            return false;
        size = texture->size;
        auto oldView = lookup(d.views, prevField.image.imageView);
        auto old = oldView ? lookup(d.images, oldView->image) : nullptr;
        auto limitView = lookup(d.views, maxSlice.image.imageView);
        auto limit = limitView ? lookup(d.images, limitView->image) : nullptr;
        if (!old || old == texture || oldView->type != VK_IMAGE_VIEW_TYPE_3D || !limit ||
            limit->size.width != size.width || limit->size.height != size.height || size.depth <= 2 ||
            !prevMax.image.imageView || !prevScale.buffer.buffer || !repro.buffer.buffer ||
            repro.buffer.range < 192)
            return false;
        newSerial = texture->serial;
        reuse = permitHistory && pass == fogPass + 1 && fogSerial == old->serial && fogSerial &&
                old->size.width == size.width && old->size.height == size.height &&
                old->size.depth == size.depth;
    }
    u32 w = groups(size.width, 2), h = groups(size.height, 2), depth = groups(size.depth, 2);
    if (!fogField || fogField->size.width != w || fogField->size.height != h ||
        fogField->size.depth != size.depth) {
        auto field = std::make_shared<MediumField>(d);
        const u64 bytes = u64(groups(w, 2)) * groups(h, 2) * groups(depth, 2) * 32;
        if (bytes > d.props.limits.maxStorageBufferRange ||
            !field->paths.create(bytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
            !field->create(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, size.depth) ||
            !field->indirect.create(w, h, VK_FORMAT_R16G16B16A16_SFLOAT, depth) ||
            !field->filtered[0].create(groups(w, 2), groups(h, 2), VK_FORMAT_R16G16B16A16_SFLOAT, depth) ||
            !field->filtered[1].create(groups(w, 2), groups(h, 2), VK_FORMAT_R16G16B16A16_SFLOAT, depth))
            return false;
        fogField = std::move(field);
        reuse = 0;
    }
    c.fogFields.push_back(fogField);
    fogSerial = newSerial;
    fogPass = pass;
    Push p{};
    p.frame = pass - 1;
    p.candidates = candidates;
    p.width = width;
    p.height = height;
    p.mode = volumeLighting ? lastMode : 14u;
    if (p.mode == 8)
        p.mode = u32(volumeMode);
    if (!volumeLighting)
        reuse = 0;
    c.stats.volumeHistory += reuse;
    p.flags = weatherFlags | (interleave ? 1u << 31 : 0u) | (split ? 1u << 30 : 0u);
    p.cookieCount = cookieCount;
    p.alphaBase = geo.maxTriangles;
    // Volumetric candidates have their own 3D grid and no dependency on
    // surface reservoirs. Reuse the tile constants for the probe extent.
    p.tilesX = groups(w, 2);
    p.tilesY = groups(h, 2);
    p.strideX = groups(depth, 2);
    const bool ready = mediumCommand && mediumCommand == c.handle && mediumPass == pass &&
                       mediumLimit == maxSlice.image.imageView && mediumSize.width == size.width &&
                       mediumSize.height == size.height && mediumSize.depth == size.depth;
    mediumCommand = {};
    p.strideY = ready ? scatterRadius : 0;
    p.cells = u32(cells.buffer.range / 16);
    p.listSize = u32(indices.buffer.range / 4);
    p.lightCount = u32(lights.buffer.range / 80);
    p.projectorCount = u32(projectors.buffer.range / 128);
    auto& current = history[(pass - 1) & 1];
    bool timing = d.trace.timeStages();
    if (timing && !ready)
        d.trace.stamp(d, c, GpuPass::Volume, true);
    if (c.trace)
        d.trace.begin(d, c, "pt-volume",
                      std::to_string(size.width) + "x" + std::to_string(size.height) + "x" +
                          std::to_string(size.depth) + " history=" + std::to_string(reuse));
    Arg inputs[] = {lighting,
                    camera,
                    viewport,
                    params,
                    scale,
                    cells,
                    indices,
                    lights,
                    projectors,
                    maxSlice,
                    *fogField,
                    current.direct,
                    lastDepth,
                    fogField->paths,
                    geo.top,
                    geo.stream,
                    geo.textures.atlas,
                    fogField->indirect,
                    ready ? *fogMaterial : fogField->filtered[(p.frame + 1) & 1]};
    fogField->transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    fogField->indirect.transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    auto& filtered = fogField->filtered[p.frame & 1];
    auto& prior = fogField->filtered[(p.frame + 1) & 1];
    filtered.transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    // The unused descriptor on a reset still needs a defined image layout.
    if (!reuse)
        prior.transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    computeBarrier(d, c.handle);
    if (p.mode != 6 && p.mode != 14) {
        volumeGI.run(c.handle, groups(p.tilesX, 4), groups(p.tilesY, 4), groups(p.strideX, 4), inputs, &p);
        computeBarrier(d, c.handle);
    }
    volume.run(c.handle, groups(w, 4), groups(h, 4), groups(depth, 4), inputs, &p);
    computeBarrier(d, c.handle);
    VkDescriptorImageInfo linear{linearClamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    // Keep direct visibility and the indirect estimate separate. A broad
    // filter helps the latter but erases shafts of light in the former.
    Arg smoothArgs[] = {fogField->indirect, linear,  filtered, params, repro, viewport, prior, prevMax, scale,
                        prevScale,          maxSlice};
    FogFilter filter{};
    filter.flags = reuse | (interleave ? 2u : 0u);
    filter.frame = p.frame;
    filter.settling = fogMotion == 15 ? 0.f : std::min(1.f, fogMotion * .125f);
    filter.detail = std::max(0.f, 1.f - fogMotion * .2f);
    volumeSmooth.run(c.handle, groups(p.tilesX, 8), groups(p.tilesY, 8), depth, smoothArgs, &filter);
    computeBarrier(d, c.handle);
    Arg resolveArgs[] = {params,  repro, viewport,  *fogField, prevField, maxSlice,
                         prevMax, scale, prevScale, linear,    output,    filtered};
    volumeFilter.run(c.handle, groups(size.width, 8), groups(size.height, 4), groups(size.depth, 4),
                     resolveArgs, &filter);
    if (timing)
        d.trace.stamp(d, c, GpuPass::Volume, false);
    computeBarrier(d, c.handle);
    restoreCompute(d, c);
    if (c.trace)
        d.trace.end(d, c);
    return true;
}
} // namespace pt
