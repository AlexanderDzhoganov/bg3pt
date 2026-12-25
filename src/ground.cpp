#include "mesh.hpp"
#include "textures.hpp"
#include <cmath>

namespace pt {
namespace {
constexpr u64 terrainTag = 0xf51cb685125fa31bull;
constexpr u32 recordBytes = 112, layerCount = 64;
using Ground = TextureBatch::Ground;
static_assert(sizeof(Ground::Params) == 64);

const Image* source(Device& d, VkDescriptorImageInfo image, VkImageViewType type) {
    auto view = lookup(d.views, image.imageView);
    if (!view || view->type != type || view->range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
        (image.imageLayout != VK_IMAGE_LAYOUT_GENERAL &&
         image.imageLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL))
        return nullptr;
    auto src = lookup(d.images, view->image);
    return src && (src->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ? src : nullptr;
}
} // namespace

// Called while the tracker holds a shared lock on all the draw bindings.
// A depth-only draw has no paint data. It can reuse a patch baked in the
// camera pass, but cannot create or refresh a texture from stale bindings.
void TextureCache::terrain(Command& c, size_t first, u32 count) {
    auto& r = c.raster;
    if (!enabled || slots.empty() || !r.rigid)
        return;
    auto& items = r.rigid->entries;
    auto frame = d.frame.load();
    if (r.casterPass) {
        std::lock_guard lock(mutex);
        for (u32 j = 0; j < count; j++) {
            auto& shape = items[first + j].shape;
            if (auto id = lookup(ids, shape.terrain ^ terrainTag); id && slots[*id].ready) {
                shape.tile = *id;
                slots[*id].seen = frame;
            }
        }
        return;
    }
    auto pipeline = lookup(d.pipelines, c.graphics);
    if (!pipeline || pipeline->vertex() != 0x487f8519d5bacc24ull)
        return;
    bool array = pipeline->fragment() == 0x5c1ab423f9776b5bull;
    if (!array && pipeline->fragment() != 0xf7bd8b24145fbf66ull)
        return;
    auto& table = c.gfxSets.slots[2];
    auto set = lookup(d.sets, table.handle);
    auto material = c.gfxSets.read(d, 4, 0).buffer;
    auto params = d.mapped(material, 48);
    auto paint = c.gfxSets.read(d, 1, 2);
    auto metadata = c.gfxSets.read(d, 1, 4);
    auto desc = metadata.buffer;
    auto buffer = lookup(d.buffers, desc.buffer);
    auto weights = source(d, paint.image, array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D);
    if (!set || !set->layout || !(set->layout->materialStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
        set->layout->dynamics.size() != table.offsets.size() || set->materials.empty() || !params ||
        paint.type != ReadImage || !weights || !buffer ||
        !(buffer->usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) || metadata.type != SSBO ||
        desc.range < layerCount * recordBytes || desc.offset > buffer->size ||
        buffer->size - desc.offset < layerCount * recordBytes)
        return;

    Ground job{};
    job.layers = {desc.buffer, desc.offset, recordBytes * layerCount};
    job.weights = paint.image;
    job.textures = table;
    auto& p = job.params;
    std::memcpy(p.scale, params + 8, sizeof(p.scale));
    if (!(p.scale[0] > 0 && p.scale[0] <= 1 && p.scale[1] > 0 && p.scale[1] <= 1))
        return;
    std::memcpy(p.windows, params + 16, sizeof(p.windows));
    if (auto extended = d.mapped(material, 76)) {
        std::memcpy(&p.baseLayer, extended + 64, 4);
        std::memcpy(&p.transition, extended + 72, 4);
        if (!std::isfinite(p.transition))
            return;
        p.transition = std::max(p.transition, 1.e-5f);
    }
    u64 revision = hashBytes(&p, sizeof(p));
    auto mix = [&](u64 value) { revision = (revision ^ value) * 1099511628211ull; };
    mix(buffer->serial);
    mix(desc.offset);
    mix(weights->serial);
    mix(array);
    for (u32 j = 0; j < 2; j++) {
        if (!array) {
            job.indices[j] = job.weights;
            continue;
        }
        auto input = c.gfxSets.read(d, 1, 5 + j);
        auto index = source(d, input.image, VK_IMAGE_VIEW_TYPE_2D);
        if (input.type != ReadImage || !index)
            return;
        job.indices[j] = input.image;
        mix(index->serial);
        auto window = p.windows[j];
        if (!(std::abs(window[0]) < 1.e6f && std::abs(window[1]) < 1.e6f && window[2] >= 0 &&
              window[2] <= index->size.width && window[3] >= 0 && window[3] <= index->size.height))
            return;
    }
    // Guard each non-uniform sample, including gaps left by streaming.
    p.count = std::min(set->layout->materialCount, u32(set->materials.size()));
    if (!p.count || p.count > Set::materialLimit)
        return;
    for (u32 j = 0; j < p.count; j++) {
        auto image = set->materials[j];
        auto a = source(d, image, VK_IMAGE_VIEW_TYPE_2D);
        if (!a)
            continue;
        auto view = lookup(d.views, image.imageView);
        job.readable[j / 32] |= 1u << (j % 32);
        mix(a->serial ^ (u64(j) << 32) ^ view->range.baseMipLevel);
    }

    std::lock_guard lock(mutex);
    if (!groundKernels.contains(set->layout) && groundKernels.size() >= 8)
        return;
    auto& kernel = groundKernels[set->layout].variants[array];
    if (!kernel) {
        auto alive = lookup(d.layouts, set->layout->materialLayout);
        if (!alive || *alive != set->layout)
            return;
        kernel = std::make_unique<Kernel>(d);
        if (!kernel->create(array ? "ground_array" : "ground",
                            {SSBO, ReadImage, ReadImage, ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER,
                             VK_DESCRIPTOR_TYPE_SAMPLER, SSBO, SSBO},
                            sizeof(p), set->layout->materialLayout))
            return;
        log("terrain albedo %s ready, %u layer textures", array ? "array" : "RGBA", p.count);
    }
    if (!kernel->pipeline)
        return;
    job.kernel = kernel.get();
    if (!r.textures)
        r.textures = std::make_shared<TextureBatch>();
    auto& batch = *r.textures;
    for (u32 j = 0; j < count; j++) {
        auto& item = items[first + j];
        auto& shape = item.shape;
        u32 index = acquire(shape.terrain ^ terrainTag, false, frame);
        if (!index) {
            ++batch.missing;
            continue;
        }
        shape.tile = index;
        auto& slot = slots[index];
        // Textures can stream a new mip into an existing image. Refresh
        // each patch independently, retaining stable atlas and BLAS indices.
        if (slot.ready && slot.revision == revision &&
            (frame - slot.updated < 16 || ((frame + index) & 127u)))
            continue;
        auto origin = r.rigid->fields[item.field].params.origin;
        job.patches.push_back({origin[0], origin[1], index});
        slot.revision = revision;
        slot.ready = true;
        slot.updated = frame;
    }
    if (!job.patches.empty())
        batch.grounds.push_back(std::move(job));
}

void TextureCache::bakeGround(Command& c, Ground& job) {
    constexpr auto cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
    auto cb = c.handle;
    barrier(d, cb, cs, VK_ACCESS_SHADER_READ_BIT, transfer, VK_ACCESS_TRANSFER_WRITE_BIT);
    d.vk.CmdUpdateBuffer(cb, groundViews.buffer, 0, sizeof(job.readable), job.readable.data());
    barrier(d, cb, transfer, VK_ACCESS_TRANSFER_WRITE_BIT, cs, VK_ACCESS_SHADER_READ_BIT);
    const auto& table = job.textures;
    auto& kernel = *job.kernel;
    d.vk.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.layout, 1, 1, &table.handle,
                               u32(table.offsets.size()), table.offsets.data());
    VkDescriptorImageInfo edge{clamp, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    VkDescriptorImageInfo tile{repeat, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    for (auto& patch : job.patches) {
        auto& p = job.params;
        p.origin[0] = patch.x;
        p.origin[1] = patch.z;
        p.width = width(patch.slot);
        VkDescriptorBufferInfo out{atlas.buffer, offset(patch.slot), VkDeviceSize(p.width) * p.width * 4};
        kernel.run(cb, p.width / 8, p.width / 8,
                   {job.layers, job.weights, job.indices[0], job.indices[1], edge, tile, out, groundViews},
                   &p);
    }
}
} // namespace pt
