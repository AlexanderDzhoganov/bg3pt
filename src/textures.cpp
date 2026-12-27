#include "textures.hpp"
#include "material.hpp"
#include "mesh.hpp"
#include "upload.hpp"
#include <cmath>
#include <cstddef>
#include <tuple>

namespace pt {
void TextureBatch::track(u32 first, u32 count, bool cutout, u32 tile) {
    auto& list = ranges[cutout];
    if (!list.empty() && list.back().tile == tile)
        list.back().end = first + count;
    else
        list.push_back({first + count, tile});
}
void TextureBatch::defer(const Command& c, u32 start, u32 vertices, u32 copies, u32 first, int offset,
                         u32 instance, bool indexed) {
    auto& r = c.raster;
    pending.push_back({u32(ranges[1].size()),
                       start,
                       vertices,
                       copies,
                       first,
                       instance,
                       offset,
                       indexed,
                       {c.gfxSets.slots[0], c.gfxSets.slots[1]},
                       c.vertices,
                       c.vertexOffsets,
                       c.indices,
                       c.indexOffset,
                       c.indexType,
                       c.graphics,
                       r.drawKey,
                       r.vertexLayout,
                       r.alphaSource,
                       r.hasUV,
                       r.particles,
                       r.dissolve,
                       r.foliage,
                       r.strands,
                       r.leafAtZero,
                       r.alphaTest,
                       r.texture,
                       r.draws + 1,
                       r.attributeStart});
    // Reserve a distinct interval. The next untextured draw cannot merge
    // with an unresolved mask before we know its material.
    ranges[1].push_back({start + vertices / 3 * copies, ~1u});
}
u64 TextureBatch::order() {
    // Sort larger spans first, so that variable effects at the end do
    // not displace the large meshes at the beginning of a stream.
    u64 signature = 0xb564718299aef0c3ull;
    for (u32 cutout = 0; cutout < 2; ++cutout) {
        auto& draws = input[cutout];
        std::sort(draws.begin(), draws.end(), [](auto& a, auto& b) {
            // A singular transform can move a tiny draw between the
            // instance list and this stream. Keep such draws in a tail
            // whose size can vary within the BLAS's rounded capacity.
            if (a.transient != b.transient)
                return b.transient;
            if (a.topology() != b.topology())
                return a.topology() < b.topology();
            return std::tie(a.mesh, a.instance, a.first) < std::tie(b.mesh, b.instance, b.first);
        });
        for (auto& draw : draws) {
            // Do not hash a ring-buffer address. Different poses of the
            // same mesh frequently occupy different vertex buffers.
            u64 key = (u64(draw.vertices) << 32) ^ (u64(draw.allocated) << 1) ^ cutout;
            if (!draw.transient)
                signature = (signature ^ key ^ draw.placement ^ (u64(draw.index) * 0x94d049bb133111ebull)) *
                            1099511628211ull;
        }
    }
    return signature;
}
std::vector<TextureBatch::Interval> TextureBatch::intervals(u32 alphaBase, bool ordered) const {
    std::vector<Interval> table;
    table.reserve(ranges[0].size() + ranges[1].size() + input[0].size() + input[1].size());
    if (!ordered) {
        for (auto& list : ranges)
            for (auto& range : list)
                table.push_back({range.end, range.tile, 0, range.empty ? 0u : range.end});
        return table;
    }
    for (u32 cutout = 0; cutout < 2; ++cutout) {
        auto& draws = input[cutout];
        auto& list = ranges[cutout];
        u32 target = cutout ? alphaBase : 0;
        for (auto& draw : draws) {
            if (!draw.count) {
                table.push_back({target + draw.allocated, ~0u, 0, target});
                target += draw.allocated;
                continue;
            }
            u32 shift = draw.first - target;
            u32 end = draw.first + draw.count;
            auto at = std::upper_bound(list.begin(), list.end(), draw.first,
                                       [](u32 p, const Range& r) { return p < r.end; });
            while (at != list.end() && at->end < end) {
                u32 stop = at->end - shift;
                table.push_back({stop, at->tile, shift, at->empty ? 0u : stop});
                ++at;
            }
            table.push_back({target + draw.allocated, at == list.end() ? 0 : at->tile, shift,
                             at != list.end() && at->empty ? 0u : target + draw.count});
            target += draw.allocated;
        }
    }
    return table;
}

void FeedbackLayout::remember(const TextureBatch* batch) {
    for (u32 k = 0; k < 2; ++k) {
        base[k].clear();
        if (batch)
            for (auto& draw : batch->input[k])
                if (!draw.transient)
                    base[k].push_back(draw);
    }
}
bool FeedbackLayout::fit(TextureBatch& batch, u32 opaque, u32 masked, u32 maxNewOpaque, u32 maxNewMasked) {
    // All lists use TextureBatch::order. A merge keeps the old primitive
    // ranges for draws present in both frames, independent of vertex rings.
    // Always use the current frame's geometry and coverage.
    failure = RebuildCause::Layout;
    if (base[0].empty() && base[1].empty())
        return false;
    const u32 capacity[] = {opaque, masked}, budget[] = {maxNewOpaque, maxNewMasked};
    const auto allowed = [rate = changePermille()](u64 count) { return u32(count * rate / 1000); };
    const u32 maxDelta = allowed(u64(opaque) + masked);
    std::vector<Draw> output[2];
    u32 removed = 0, added[2]{};
    for (u32 k = 0; k < 2; ++k) {
        // A forest can have six times more cutout triangles than opaque
        // ones. The total alone can hide a large change in the smaller
        // group, leaving slow ray traversal until the next rebuild.
        // Allow one small batch to change within the overall budget.
        const u32 classLimit = std::max(batchTriangles, allowed(capacity[k]));
        const u32 previouslyRemoved = removed;
        auto tooMuchChange = [&] {
            return removed + added[0] + added[1] > maxDelta ||
                   removed - previouslyRemoved + added[k] > classLimit;
        };
        const auto& src = batch.input[k];
        auto& dst = output[k];
        dst.reserve(base[k].size() + src.size() / 4 + 8);
        std::vector<Draw> extra;
        size_t j = 0;
        u32 position = 0;
        auto gap = [&](u32 size) {
            if (!dst.empty() && dst.back().count == 0)
                dst.back().allocated += size;
            else
                dst.push_back({0, 0, size});
        };
        auto append = [&] {
            auto& item = src[j++];
            extra.push_back(item);
            added[k] += item.allocated;
            if (added[k] > budget[k]) {
                failure = k ? RebuildCause::MaskedSpace : RebuildCause::OpaqueSpace;
                return false;
            }
            if (tooMuchChange()) {
                failure = RebuildCause::Visibility;
                return false;
            }
            return true;
        };
        for (auto& old : base[k]) {
            position += old.allocated;
            while (j < src.size() && !src[j].transient && src[j].topology() < old.topology())
                if (!append())
                    return false;
            if (j < src.size() && !src[j].transient && src[j].topology() == old.topology())
                dst.push_back(src[j++]);
            else {
                gap(old.allocated);
                removed += old.allocated;
                if (tooMuchChange()) {
                    failure = RebuildCause::Visibility;
                    return false;
                }
            }
        }
        while (j < src.size() && !src[j].transient)
            if (!append())
                return false;
        if (position > capacity[k] || (k && position != capacity[k]))
            return false;
        if (position < capacity[k])
            gap(capacity[k] - position);
        dst.insert(dst.end(), extra.begin(), extra.end());
        dst.insert(dst.end(), src.begin() + j, src.end());
    }
    for (u32 k = 0; k < 2; ++k) {
        batch.input[k].swap(output[k]);
        entered[k] = added[k];
    }
    hidden = removed;
    failure = RebuildCause::None;
    return true;
}

VkDeviceSize TextureCache::offset(u32 slot) {
    constexpr VkDeviceSize prefix = cookieTable + ProjectorImages::limit * sizeof(u32);
    if (slot <= large)
        return prefix + VkDeviceSize(slot - 1) * 256 * 256 * 4;
    return prefix + VkDeviceSize(large) * 256 * 256 * 4 + VkDeviceSize(slot - large - 1) * 128 * 128 * 4;
}
TextureCache::~TextureCache() {
    if (repeat)
        d.vk.DestroySampler(d.handle, repeat, nullptr);
    if (clamp)
        d.vk.DestroySampler(d.handle, clamp, nullptr);
}
namespace {
// A mapped upload ring may live in write-combined memory. Read contiguous
// controls in bulk and keep the existing byte-for-byte key on the CPU.
template <size_t N> u64 mappedKey(const std::byte* ptr) {
    std::array<std::byte, N> data;
    std::memcpy(data.data(), ptr, N);
    return hashBytes(data.data(), N);
}
// The depth and colour passes are recorded by independent workers. Cache
// only the immutable coverage inputs shared by emitters on this mesh.
// Never key those by the transient instance count or camera-relative origin.
u64 sheetKey(Device& d, Command& c, u64 mesh) {
    auto cell = d.mapped(c.gfxSets.read(d, 1, 1).buffer, 16);
    auto vb = lookup(d.buffers, c.vertices[0]);
    auto ib = lookup(d.buffers, c.indices);
    if ((!c.raster.dissolve && !cell) || !vb || (c.indices && !ib))
        return 0;
    // The non-animated mask has its own UV controls, absent from the
    // colour pass. Distinguish it from the timed atlas variant.
    auto variant = c.raster.dissolve ? 0xf6725aa3a0b83aa3ull : mappedKey<16>(cell);
    return mesh ^ variant ^ (vb->serial * 0x94d049bb133111ebull) ^ (ib ? ib->serial * 1099511628211ull : 0);
}
u64 sampledImage(Device& d, VkDescriptorImageInfo info) {
    auto view = lookup(d.views, info.imageView);
    if (!view || view->type != VK_IMAGE_VIEW_TYPE_2D || view->range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT)
        return 0;
    auto img = lookup(d.images, view->image);
    if (!img || !(img->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
        (img->usage & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)))
        return 0;
    return img->serial;
}
} // namespace
u32 TextureCache::makeMap(Command& c, u32 first, u32 count) {
    auto& r = c.raster;
    auto in = r.alphaInput;
    const bool model = r.alphaSource == Command::AlphaSource::PaintedModel;
    if (model || r.alphaSource == Command::AlphaSource::PaintedAlpha) {
        if (!enabled || !r.textures || (!model && (!in || in->ambiguous || in->source != r.alphaSource)) ||
            !count || r.attributeStart + count > r.textures->attributeCount)
            return 0;
        const u32 tile = find(c);
        if (!tile)
            return 0;
        // Prepack the coordinates and coverage controls during UV
        // recovery, including per-instance paint from the colour draw.
        TextureBatch::Coordinates job{};
        job.indices = job.uv = attributes.descriptor();
        job.layout.total = count;
        job.layout.outputStart = first * 3;
        job.layout.uvStart = r.attributeStart * mapBytes;
        job.layout.paintedTile = tile;
        job.layout.scale = model ? 1.f : in->ramp[0];
        r.textures->coordinates.push_back(job);
        return mapTile;
    }
    if (!enabled || !r.textures || r.textures->maps.size() >= mapLimit ||
        !Command::hasCoverageMap(r.alphaSource) || !in || in->ambiguous || in->source != r.alphaSource ||
        !in->function || !in->function->shader || !count ||
        r.attributeStart + count > r.textures->attributeCount)
        return 0;
    const bool projected = r.alphaSource == Command::AlphaSource::ProjectedAlpha;
    const bool scrolling = r.alphaSource == Command::AlphaSource::Scrolling;
    TextureBatch::MapJob job{};
    job.function = in->function;
    job.first = first;
    job.attribute = r.attributeStart;
    job.count = count;
    {
        std::shared_lock tracker(d.mutex);
        for (u32 j = 0; j < (projected || scrolling ? 2u : 1u); ++j)
            if (!in->serial[j] || sampledImage(d, in->images[j]) != in->serial[j])
                return 0;
        job.noise = in->images[0];
        job.mask = projected || scrolling ? in->images[1] : job.noise;
        if (projected) {
            // Recover the absolute position from this draw's floating origin.
            job.globals = c.gfxSets.read(d, 0, 2).buffer;
            if (!job.globals.buffer || job.globals.range < 224)
                return 0;
            job.kernel = &projectedMask;
            r.textures->maps.push_back(job);
            return mapTile;
        }
        job.globals = c.gfxSets.read(d, 0, 0).buffer;
        if (!job.globals.buffer || job.globals.range < 32)
            return 0;
        // The coverage bits and a compact diffuse estimate fit in the
        // existing position stream. Visible hits still use the G-buffer.
        const u32 start = scrolling ? 0 : 16;
        auto raw = d.mapped(c.gfxSets.read(d, 1, 1).buffer, start + 28);
        if (raw) {
            std::memcpy(job.low, raw + start, 12);
            std::memcpy(job.high, raw + start + 16, 12);
        }
        for (u32 j = 0; j < 3; ++j) {
            if (!raw || !std::isfinite(job.low[j]))
                job.low[j] = 0.18f;
            if (!raw || !std::isfinite(job.high[j]))
                job.high[j] = 0.18f;
        }
    }
    {
        std::lock_guard lock(mapMutex);
        // Two moving effects have the same inputs and different discard
        // functions. Reusing the first linked kernel changes the silhouette.
        auto& kernel = mapKernels[job.function->shader->hash];
        if (!kernel) {
            kernel = std::make_unique<Kernel>(d);
            std::string why;
            auto binary = coverageKernel(job.function->shader->code, loadShader("coverage_map"), why);
            if (binary.empty() || !kernel->create("procedural coverage",
                                                  {SSBO, SSBO, UBO, UBO, UBO, ReadImage,
                                                   VK_DESCRIPTOR_TYPE_SAMPLER, SSBO, UBO, UBO, ReadImage},
                                                  48, VK_NULL_HANDLE, binary))
                log("coverage pipeline failed fs=%016llx %s", id(job.function->shader->hash), why.c_str());
            else
                log("linked coverage fs=%016llx", id(job.function->shader->hash));
        }
        if (!kernel->pipeline)
            return 0;
        job.kernel = kernel.get();
    }
    r.textures->maps.push_back(job);
    return mapTile;
}
void TextureCache::bakeMaps(Command& c, VkDescriptorBufferInfo coordinates,
                            VkDescriptorBufferInfo projected) {
    const auto& r = c.raster;
    auto& maps = r.textures->maps;
    if (maps.empty())
        return;
    const auto cb = c.handle;
    barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    for (size_t j = 0; j < maps.size(); ++j)
        d.vk.CmdUpdateBuffer(cb, controls.buffer, j * parameterStride, 64, maps[j].function->params.data());
    barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT);
    VkDescriptorImageInfo sampler{repeat, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    for (size_t j = 0; j < maps.size(); ++j) {
        auto& job = maps[j];
        struct Push {
            u32 attribute, first, w, h;
            float low[4], high[4];
        };
        static_assert(sizeof(Push) == 48);
        Push push{job.attribute, job.first, r.width, r.height};
        std::memcpy(push.low, job.low, sizeof(job.low));
        std::memcpy(push.high, job.high, sizeof(job.high));
        VkDescriptorBufferInfo params{controls.buffer, j * parameterStride, 64};
        // One workgroup evaluates a triangle. Large draws can span
        // several disjoint ranges of the same input and output buffers.
        for (u32 left = job.count; left;) {
            const u32 count = std::min(left, d.props.limits.maxComputeWorkGroupCount[0]);
            if (job.kernel == &projectedMask)
                job.kernel->run(cb, count, 1,
                                {attributes, coordinates, job.globals, params, job.noise, job.mask, sampler},
                                &push);
            else
                job.kernel->run(cb, count, 1,
                                {attributes, coordinates, job.globals, r.camera, params, job.noise, sampler,
                                 projected, r.light, r.camera, job.mask},
                                &push);
            push.attribute += count;
            push.first += count;
            left -= count;
        }
        computeBarrier(d, cb);
    }
}
void TextureCache::rememberFoliage(Command& c, u64 mesh) {
    auto& r = c.raster;
    if (!enabled || !r.masks)
        return;
    FoliageInput in{};
    in.frame = d.frame.load();
    {
        std::shared_lock tracker(d.mutex);
        auto p =
            d.mapped(c.gfxSets.read(d, 1, r.leafAtZero ? 0 : 1).buffer, r.strands ? 28 : sizeof(in.controls));
        if (!p)
            return;
        if (r.strands) {
            std::memcpy(in.controls, p, 24);
            std::memcpy(in.controls + 8, p + 24, 4);
            in.controls[9] = 1;
        } else
            std::memcpy(in.controls, p, sizeof(in.controls));
    }
    for (float f : in.controls)
        if (!std::isfinite(f))
            return;
    // Match the six or eight scalars shared with the colour pass palette.
    // The remaining coverage controls only exist in the depth pass.
    // Streaming may replace both images between recordings.
    auto key = mesh ^ hashBytes(in.controls, 32) ^ u64(r.strands);
    std::lock_guard lock(mutex);
    if (leaves.size() >= 1024) {
        std::erase_if(leaves,
                      [&](const auto& pair) { return pair.second.frame + coverageLifetime < in.frame; });
        if (leaves.size() >= 1024 && !leaves.contains(key))
            return;
    }
    auto [it, fresh] = leaves.try_emplace(key, in);
    if (!fresh) {
        auto& existing = it->second;
        if (existing.frame < in.frame)
            existing = in;
        else if (existing.frame == in.frame &&
                 std::memcmp(existing.controls, in.controls, sizeof(in.controls)))
            existing.ambiguous = true;
    }
}
// A mesh can be reused by signs or decals with different alpha images.
// Depth and colour draws can be reordered or use different ring offsets.
// Use their actual transforms when mapped, falling back only to a matching
// live GPU buffer and byte range. The caller holds the device lock.
struct AlphaKeys {
    u64 mesh{}, group{};
    std::vector<u64> instances;
};
static AlphaKeys alphaKeys(const Device& d, const Command& c, u64 mesh, u32 copies, u32 first) {
    AlphaKeys result;
    // The raster key uses engine handles. Include buffer generations when
    // a key can outlive the recording of a single depth pass.
    auto vb = lookup(d.buffers, c.vertices[0]);
    auto ib = lookup(d.buffers, c.indices);
    if (vb && (!c.indices || ib))
        result.mesh = mesh ^ vb->serial * 0x94d049bb133111ebull ^ (ib ? ib->serial * 1099511628211ull : 0);
    // Only the paired instanced variants consume a matching matrix stream
    // in both passes. Other colour shaders can use an instance transform
    // while their depth shader exposes a single material for the entire mesh.
    if (c.raster.alphaSource != Command::AlphaSource::Single &&
        c.raster.alphaSource != Command::AlphaSource::Product && !c.raster.cutaway)
        return result;
    auto& l = c.raster.vertexLayout;
    if (l.kind != VertexLayout::Instances || l.matrices >= c.vertices.size() || !copies || copies > 16384 ||
        first == ~0u || l.matrixStride < 48)
        return result;
    auto buffer = c.vertices[l.matrices];
    auto b = lookup(d.buffers, buffer);
    if (!b)
        return result;
    auto offset = c.vertexOffsets[l.matrices] + l.matrixOffset + u64(first) * l.matrixStride;
    auto bytes = u64(copies - 1) * l.matrixStride + 48;
    if (offset > b->size || bytes > b->size - offset)
        return result;
    u64 key = mesh ^ (u64(copies) * 0x9e3779b97f4a7c15ull);
    if (auto p = d.mapped({buffer, offset, bytes}, bytes)) {
        // The instance stream is relative to the camera. Match each member
        // in world space even if culling changed the size of the group.
        float origin[3]{};
        auto camera = d.mapped(c.gfxSets.read(d, 0, 2).buffer, 220);
        if (result.mesh && camera && copies <= 1024) {
            std::memcpy(origin, camera + 208, sizeof(origin));
            result.instances.reserve(copies);
        } else
            camera = nullptr;
        for (u32 j = 0; j < copies; ++j) {
            // This mapping can be write-combined. Copy the three rows
            // once before hashing bytes or adjusting the translation.
            VkTransformMatrixKHR pose;
            static_assert(sizeof(pose) == 48);
            std::memcpy(&pose, p + u64(j) * l.matrixStride, sizeof(pose));
            key = (key ^ hashBytes(&pose, sizeof(pose))) * 1099511628211ull;
            if (camera) {
                for (u32 i = 0; i < 3; ++i) {
                    auto& t = pose.matrix[i][3];
                    t = std::round((t + origin[i]) * 128.f);
                    if (t == 0)
                        t = 0.f;
                }
                result.instances.push_back(result.mesh ^ hashBytes(&pose, sizeof(pose)) ^
                                           0x3c79ac492ba7b653ull);
            }
        }
    } else {
        key ^= (b->serial * 0x94d049bb133111ebull) ^ offset ^ (u64(l.matrixStride) << 32);
    }
    result.group = key ? key : 1;
    return result;
}

void TextureCache::rememberCutaway(Command& c, u64 mesh, u32 copies, u32 first) {
    auto& r = c.raster;
    std::shared_lock tracker(d.mutex);
    auto toggle = d.mapped(c.gfxSets.read(d, 1, 0).buffer, sizeof(float));
    float on{};
    if (toggle)
        std::memcpy(&on, toggle, sizeof(on));
    // The prepass can split one collection of instances across several
    // draws. An ambiguous instance stays solid, as does a missing match.
    for (auto k : alphaKeys(d, c, mesh, copies, first).instances)
        r.masks->cutaways[k] |= on == 1 ? 1 : 2;
}

void TextureCache::applyCutaway(Command& c, size_t start, u32 copies, u32 first) {
    auto& r = c.raster;
    auto& batch = *r.rigid;
    if (!r.visibleMasks || r.visibleMasks->cutaways.empty() || !atlas.buffer ||
        atlas.size < cutawayOffset() + sizeof(batch.cutPlanes))
        return;
    std::shared_lock tracker(d.mutex);
    auto keys = alphaKeys(d, c, r.drawKey, copies, first);
    u32 clipped = 0;
    for (size_t j = 0; j < keys.instances.size(); ++j) {
        auto flag = lookup(r.visibleMasks->cutaways, keys.instances[j]);
        if (!flag || *flag != 1)
            continue;
        if (!batch.cutRead) {
            // Use this view's endpoints, even if the latest completed
            // depth draw recorded the instance flags one frame earlier.
            auto values = d.mapped(c.gfxSets.read(d, 0, 6).buffer, sizeof(batch.cutPlanes));
            if (!values)
                return;
            std::memcpy(batch.cutPlanes.data(), values, sizeof(batch.cutPlanes));
            for (float value : batch.cutPlanes)
                if (!std::isfinite(value))
                    return;
            if (batch.cutPlanes[3] <= .001f && batch.cutPlanes[7] <= .001f)
                return;
            batch.cutRead = true;
        }
        auto& shape = batch.entries[start + j].shape;
        shape.cutout = shape.cutaway = true;
        ++clipped;
    }
    if (c.trace && clipped)
        log("cutaway triangles=%u copies=%u/%u", batch.entries[start].shape.count, clipped, copies);
}

static bool sameCoverage(const Command::AlphaInput& a, const Command::AlphaInput& b) {
    if (a.function != b.function && (!a.function || !b.function || *a.function != *b.function))
        return false;
    return a.source == b.source && a.opacity == b.opacity && a.uvSerial == b.uvSerial &&
           a.uvOffset == b.uvOffset && a.uvStride == b.uvStride && a.uvFormat == b.uvFormat &&
           !std::memcmp(a.ramp, b.ramp, sizeof(a.ramp)) &&
           !std::memcmp(a.layers, b.layers, sizeof(a.layers)) &&
           !std::memcmp(a.serial, b.serial, sizeof(a.serial));
}

void TextureCache::rememberAlpha(Command& c, u64 mesh, u32 copies, u32 first) {
    auto& r = c.raster;
    using Source = Command::AlphaSource;
    if (!enabled || !r.masks || r.alphaSource == Source::None)
        return;
    Command::AlphaInput in{};
    in.frame = d.frame.load();
    in.source = r.alphaSource;
    std::shared_lock tracker(d.mutex);
    bool product = in.product();
    // The Lodge variant puts an object block before the paint scale
    // and its sampled image. Its fragment inputs match the dock panels.
    const bool objectPaint = in.source == Source::PaintedAlpha && r.vertexHash == Command::paintedObjectDepth;
    const u32 start = (in.source == Source::SkinnedProduct || objectPaint) ? 1 : 0;
    u32 texture = in.source == Source::Cutout20 ? 2 : start + 1;
    const bool projected = in.source == Source::ProjectedAlpha;
    if (Command::hasCoverageMap(in.source)) {
        const bool scrolling = in.source == Source::Scrolling;
        auto p = lookup(d.pipelines, c.graphics);
        const auto controls = c.gfxSets.read(d, 1, scrolling ? 1 : 0).buffer;
        const u32 bytes = projected                                            ? 40u
                          : p && p->fs && p->fs->hash == 0xaf0954630eaeefb0ull ? 16u
                          : scrolling                                          ? 32u
                                                                               : 64u;
        auto raw = d.mapped(controls, bytes);
        if (!p || !p->fs || (!projected && p->fs->code.empty()) || !raw)
            return;
        in.function = std::make_shared<Command::CoverageFunction>();
        in.function->shader = p->fs;
        std::memcpy(in.function->params.data(), raw, bytes);
        if (projected) {
            // The camera fade splits one colour draw into several depth
            // draws. Compare just the constants read by coverage_projected
            // so that the fade switch and unused controls cannot split the
            // same physical mask into conflicting materials.
            auto& params = in.function->params;
            params[3] = params[5] = params[8] = 0;
        }
        texture = projected || scrolling ? 2u : 1u;
    } else if (in.source == Source::ScaledAlpha || in.source == Source::PaintedAlpha) {
        auto params = d.mapped(c.gfxSets.read(d, 1, start).buffer, 4);
        if (!params)
            return;
        std::memcpy(in.ramp, params, 4);
        if (!std::isfinite(in.ramp[0]))
            return;
    } else if (in.source == Source::Layered) {
        auto params = d.mapped(c.gfxSets.read(d, 1, 0).buffer, sizeof(in.layers));
        if (!params)
            return;
        std::memcpy(in.layers, params, sizeof(in.layers));
        for (auto f : in.layers)
            if (!std::isfinite(f))
                return;
    } else if (product) {
        auto scale = d.mapped(c.gfxSets.read(d, 1, start).buffer, 4);
        if (!scale)
            return;
        std::memcpy(&in.opacity, scale, 4);
        if (!std::isfinite(in.opacity))
            return;
    } else if (in.source == Source::RedAlpha || in.source == Source::SmoothAlpha ||
               in.source == Source::BlueRamp) {
        u32 offset = in.source == Source::RedAlpha ? 40 : in.source == Source::BlueRamp ? 4 : 0;
        u32 size = in.source == Source::RedAlpha ? 4 : 8;
        auto params = d.mapped(c.gfxSets.read(d, 1, 1).buffer, offset + size);
        if (!params)
            return;
        std::memcpy(in.ramp, params + offset, size);
        if (!std::isfinite(in.ramp[0]) || !std::isfinite(in.ramp[1]))
            return;
        texture = in.source == Source::BlueRamp ? 3 : 2;
    }
    // The camera fade uses a noise lookup to soften the view-dependent
    // cutaway. That noise is not a surface property for secondary rays.
    const u32 inputs =
        in.source == Source::CameraFade                                                          ? 0u
        : product || projected || in.source == Source::Layered || in.source == Source::Scrolling ? 2u
                                                                                                 : 1u;
    for (u32 j = 0; j < inputs; ++j) {
        auto tex = c.gfxSets.read(d, 1, texture + (projected ? 2 * j : j));
        if (tex.type != ReadImage || !(in.serial[j] = sampledImage(d, tex.image)))
            return;
        in.images[j] = tex.image;
    }
    // Some colour shaders carry only positions. Their depth pass still
    // has the per-vertex UV stream used to test this mesh's coverage.
    const auto& layout = r.vertexLayout;
    if ((product || in.source == Source::Single) && layout.uvFormat && layout.uv < c.vertices.size()) {
        auto vb = c.vertices[layout.uv];
        auto desc = lookup(d.buffers, vb);
        auto offset = c.vertexOffsets[layout.uv] + layout.uvOffset;
        if (desc && (desc->usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) && offset < desc->size &&
            offset <= UINT32_MAX && offset % 4 == 0) {
            in.uv = vb;
            in.uvSerial = desc->serial;
            in.uvOffset = u32(offset);
            in.uvStride = layout.uvStride;
            in.uvFormat = layout.uvFormat;
        }
    }
    auto save = [&](auto& map, u64 key) {
        auto [it, fresh] = map.try_emplace(key, in);
        auto& earlier = it->second;
        if (!fresh && earlier.frame < in.frame)
            earlier = in;
        else if (!fresh && earlier.frame == in.frame && !sameCoverage(earlier, in))
            earlier.ambiguous = true;
    };
    save(r.masks->alpha, mesh);
    auto keys = alphaKeys(d, c, mesh, copies, first);
    if (keys.group)
        save(r.masks->placedAlpha, keys.group);
    if (keys.mesh) {
        std::lock_guard lock(mutex);
        if (in.source == Source::Scrolling) {
            // Generated geometry can have a new buffer and offset on every
            // frame. Keep the last frame's material independently of the mesh.
            std::erase_if(scrollingMasks,
                          [&](const auto& old) { return old.frame + 1 < in.frame || sameCoverage(old, in); });
            if (scrollingMasks.size() < 64)
                scrollingMasks.push_back(in);
        }
        if (traceMasks && !pendingMasks.empty()) {
            auto mark = pendingMasks.find(mesh);
            if (mark != pendingMasks.end()) {
                auto delay =
                    std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - mark->second);
                log("late mask frame=%llu source=%u draw=%016llx copies=%u image=%llu delay_us=%lld",
                    id(in.frame), u32(in.source), id(mesh), copies, id(in.serial[0]),
                    (long long)delay.count());
                pendingMasks.erase(mark);
            }
        }
        // Publish immediately. A different worker may already be recording
        // the colour draws with the preceding frame's completed prepass.
        if (depthMaterials.size() + keys.instances.size() + 1 > 8192) {
            std::erase_if(depthMaterials,
                          [&](auto& a) { return a.second.frame + coverageLifetime < in.frame; });
            if (depthMaterials.size() + keys.instances.size() + 1 > 8192)
                depthMaterials.clear();
        }
        if (!keys.group)
            save(depthMaterials, keys.mesh);
        for (auto k : keys.instances)
            save(depthMaterials, k);
    }
    if (c.trace)
        log("alpha source=%u scale=%.4g uv=%llu+%u/%u group=%016llx copies=%u image=%llu", u32(in.source),
            in.opacity, id(in.uvSerial), in.uvOffset, in.uvStride, id(keys.group), copies, id(in.serial[0]));
}

void TextureCache::transmission(Command& c, u64 mesh) {
    auto& r = c.raster;
    r.alphaInput = nullptr;
    if (!enabled || !mesh)
        return;
    std::shared_lock tracker(d.mutex);
    const auto key = alphaKeys(d, c, mesh, 0, 0).mesh;
    if (!key)
        return;
    const auto frame = d.frame.load();
    if (r.casterPass) {
        auto tex = c.gfxSets.read(d, 1, 1);
        Command::AlphaInput in{};
        if (tex.type != ReadImage || !(in.serial[0] = sampledImage(d, tex.image)))
            return;
        in.images[0] = tex.image;
        in.source = Command::AlphaSource::Transmission;
        in.frame = frame;
        std::lock_guard lock(mutex);
        if (transmissionMasks.size() >= 2048) {
            std::erase_if(transmissionMasks,
                          [&](auto& a) { return a.second.frame + coverageLifetime < frame; });
            if (transmissionMasks.size() >= 2048)
                transmissionMasks.clear();
        }
        auto [it, fresh] = transmissionMasks.try_emplace(key, in);
        if (!fresh && it->second.frame < frame)
            it->second = in;
        else if (!fresh && it->second.frame == frame && !sameCoverage(it->second, in))
            it->second.ambiguous = true;
        r.alphaCopy = in;
    } else {
        // The opaque colour shader covers both window glass and solid props.
        // Match the exact mesh and both buffer generations before using its
        // shadow-only transmission map in the camera acceleration structure.
        std::lock_guard lock(mutex);
        auto in = lookup(transmissionMasks, key);
        if (!in || in->ambiguous || frame - in->frame > coverageLifetime ||
            sampledImage(d, in->images[0]) != in->serial[0])
            return;
        r.alphaCopy = *in;
    }
    r.alphaInput = &r.alphaCopy;
    r.masked = true;
}
void TextureCache::matchScrolling(Command& c) {
    // When the colour worker records first, the scrolling effect still
    // provides the same noise and opacity images, UV scale, velocity,
    // time multiplier and distortion. Only the depth pass knows which
    // channel to test. Require a unique recent match for the entire set.
    auto& r = c.raster;
    std::shared_lock tracker(d.mutex);
    auto pipeline = lookup(d.pipelines, c.graphics);
    if (!pipeline)
        return;
    bool flow = pipeline->fragment() == 0xe2db78e20f31be3bull;
    if (!flow && pipeline->fragment() != 0xaae364e8f41422e6ull)
        return;
    const auto depth = flow ? 0xaf0954630eaeefb0ull : 0x67004afd4389e1c0ull;
    auto params = d.mapped(c.gfxSets.read(d, 1, 1).buffer, 48);
    if (!params)
        return;
    const auto noise = c.gfxSets.read(d, 1, 2);
    const auto mask = c.gfxSets.read(d, 1, 4);
    if (noise.type != ReadImage || mask.type != ReadImage)
        return;
    auto a = sampledImage(d, noise.image), b = sampledImage(d, mask.image);
    if (!a || !b)
        return;
    auto frame = d.frame.load();
    std::lock_guard lock(mutex);
    const Command::AlphaInput* match = nullptr;
    for (const auto& prior : scrollingMasks) {
        if (prior.frame + 1 < frame || prior.function->shader->hash != depth || prior.serial[0] != a ||
            prior.serial[1] != b || prior.images[0].imageView != noise.image.imageView ||
            prior.images[1].imageView != mask.image.imageView)
            continue;
        const auto* p = prior.function->params.data();
        const unsigned n = flow ? 2 : 4;
        if (std::memcmp(p, params + 32, n * 4) || std::memcmp(p + n, params + 12, 4) ||
            (!flow && std::memcmp(p + 5, params + 28, 4)))
            continue;
        if (match && !sameCoverage(*match, prior))
            return;
        match = &prior;
    }
    if (match) {
        r.alphaCopy = *match;
        r.alphaCopy.images[0] = noise.image;
        r.alphaCopy.images[1] = mask.image;
        r.alphaInput = &r.alphaCopy;
    }
}

void TextureCache::matchAlpha(Command& c, u32 copies, u32 first) {
    auto& r = c.raster;
    r.transparent = false;
    r.cameraFade = false;
    r.alphaInput = nullptr;
    if (r.transmission)
        return transmission(c, r.drawKey);
    if (!enabled || r.alphaSource == Command::AlphaSource::None ||
        r.alphaSource == Command::AlphaSource::PaintedModel)
        return;
    auto frame = d.frame.load();
    if (r.capture && r.alphaSource == Command::AlphaSource::Albedo) {
        // The d243be18/70970bd3 colour variant binds the same base image
        // at 1:4 that 99ec1fc8/1308712c binds at 1:1 in depth. Its UVs are
        // in the colour vertex output. This also covers a mesh entering
        // the view for the first time on an independent recording worker.
        std::shared_lock tracker(d.mutex);
        // The leaner colour variant omits the first material texture.
        auto tex = c.gfxSets.read(d, 1, r.vertexHash == 0x72cdf3494e529e56ull ? 3 : 4);
        if (tex.type == ReadImage) {
            if (auto serial = sampledImage(d, tex.image)) {
                r.alphaCopy = {};
                r.alphaCopy.source = r.alphaSource;
                r.alphaCopy.frame = frame;
                r.alphaCopy.images[0] = tex.image;
                r.alphaCopy.serial[0] = serial;
                r.alphaInput = &r.alphaCopy;
                return;
            }
        }
    }
    auto in = r.visibleMasks ? lookup(r.visibleMasks->alpha, r.drawKey) : nullptr;
    if (!in || in->ambiguous || in->frame != frame) {
        std::shared_lock tracker(d.mutex);
        const auto keys = alphaKeys(d, c, r.drawKey, copies, first);
        if (in && in->ambiguous)
            in = lookup(r.visibleMasks->placedAlpha, keys.group);
        if (in && frame - in->frame > 1)
            in = nullptr;
        if ((!in || in->frame != frame) && keys.mesh) {
            std::lock_guard lock(mutex);
            auto cached = !keys.group ? lookup(depthMaterials, keys.mesh) : nullptr;
            for (auto k : keys.instances) {
                auto p = lookup(depthMaterials, k);
                if (!p || p->ambiguous || frame - p->frame > coverageLifetime ||
                    (cached && !sameCoverage(*p, *cached))) {
                    cached = nullptr;
                    in = nullptr;
                    break;
                }
                cached = p;
            }
            if (cached && !cached->ambiguous && frame - cached->frame <= coverageLifetime) {
                // A zero opacity suppresses the entire draw. Recheck even
                // this case since it never reaches find() or recoverUV().
                for (u32 j = 0; j < 2; ++j)
                    if (cached->serial[j] && sampledImage(d, cached->images[j]) != cached->serial[j])
                        return;
                r.alphaCopy = *cached;
                in = &r.alphaCopy;
            }
        }
        if (c.trace && (!in || keys.group))
            log("coverage match group=%016llx copies=%u image=%llu cached=%u", id(keys.group), copies,
                in && !in->ambiguous ? id(in->serial[0]) : 0ull, in == &r.alphaCopy);
    }
    if (!in && r.capture && r.alphaSource == Command::AlphaSource::Scrolling)
        return matchScrolling(c);
    if (!in || in->ambiguous)
        return;
    // The position-only colour pass is shared by meshes with genuine
    // two-texture coverage and by opaque camera occluders. Only the matching
    // depth material can tell them apart. Never fade a shadow as the camera moves.
    if (r.alphaSource == Command::AlphaSource::SkinnedProduct &&
        in->source == Command::AlphaSource::CameraFade) {
        r.cameraFade = true;
        r.masked = false;
        return;
    }
    // The same instanced colour variant follows two depth shaders.
    if (in->source != r.alphaSource &&
        !(r.alphaSource == Command::AlphaSource::Product && in->source == Command::AlphaSource::Single))
        return;
    r.alphaInput = in;
    // Both product variants multiply their two alpha samples by this
    // scalar and discard below one half. Zero suppresses the entire mesh.
    r.transparent = in->opacity == 0;
}
void TextureCache::rememberSheet(Command& c, u64 mesh) {
    auto& r = c.raster;
    if (!enabled || !r.masks)
        return;
    std::shared_lock tracker(d.mutex);
    auto key = sheetKey(d, c, mesh);
    if (!key)
        return;
    Command::SheetInput input{};
    input.frame = d.frame.load();
    if (r.dissolve) {
        auto uv = d.mapped(c.gfxSets.read(d, 1, 1).buffer, 8);
        if (!uv)
            return;
        std::memcpy(input.scale, uv, 8);
        if (!std::isfinite(input.scale[0]) || !std::isfinite(input.scale[1]))
            return;
    }
    for (u32 j = 0; j < (r.dissolve ? 2u : 3u); ++j) {
        input.images[j] = c.gfxSets.read(d, 1, j + 2).image;
        input.serial[j] = sampledImage(d, input.images[j]);
        if (!input.serial[j])
            return;
    }
    input.erosion = r.erosion;
    // A rotating camera can cull the whole emitter for several frames.
    // Store its immutable image bindings independently of the visible set.
    std::lock_guard lock(mutex);
    if (sheetInputs.size() >= 256 && !sheetInputs.contains(key)) {
        std::erase_if(sheetInputs, [&](auto& a) { return a.second.frame + coverageLifetime < input.frame; });
        if (sheetInputs.size() >= 256)
            return;
    }
    auto [it, fresh] = sheetInputs.try_emplace(key, input);
    auto& old = it->second;
    if (!fresh && old.frame < input.frame)
        old = input;
    else if (!fresh && old.frame == input.frame) {
        if (std::memcmp(old.serial, input.serial, sizeof(input.serial)) ||
            std::memcmp(old.scale, input.scale, sizeof(input.scale)) ||
            old.erosion.binding != input.erosion.binding || old.erosion.offset != input.erosion.offset ||
            old.erosion.stride != input.erosion.stride || old.erosion.format != input.erosion.format ||
            old.erosion.rate != input.erosion.rate)
            old.ambiguous = true;
    }
}
// The colour pass binds the same instance streams as the depth pass, even
// though only the latter consumes age. Draw order and offsets vary each
// frame. Read the current draw's stream using the depth shader's layout.
static void sheetAges(Device& d, Command& c, const ParticleInput& a, u32 copies, u32 firstInstance) {
    auto& ages = c.raster.ages;
    if (a.stride >= 4 && a.binding < c.vertices.size() && a.rate == VK_VERTEX_INPUT_RATE_INSTANCE &&
        (a.format == VK_FORMAT_R8G8B8A8_UNORM || a.format == VK_FORMAT_B8G8R8A8_UNORM ||
         a.format == VK_FORMAT_R32G32B32A32_SFLOAT)) {
        // Sheet erosion reads red, while the independent dissolve uses
        // alpha. The two depth variants share the same vertex shader.
        bool alpha = c.raster.dissolve;
        bool fp = a.format == VK_FORMAT_R32G32B32A32_SFLOAT;
        u32 component = alpha ? 3u : a.format == VK_FORMAT_B8G8R8A8_UNORM ? 2u : 0u;
        auto pos = c.vertexOffsets[a.binding] + a.offset + VkDeviceSize(firstInstance) * a.stride +
                   component * (fp ? 4u : 1u);
        auto bytes = VkDeviceSize(copies - 1) * a.stride + (fp ? 4u : 1u);
        if (auto src = d.mapped({c.vertices[a.binding], pos, bytes}, bytes)) {
            ages.reserve(copies);
            for (u32 j = 0; j < copies; ++j) {
                auto p = src + j * a.stride;
                if (a.format == VK_FORMAT_R32G32B32A32_SFLOAT) {
                    float age = 0;
                    std::memcpy(&age, p, 4);
                    ages.push_back(std::isfinite(age) ? uint8_t(std::clamp(age, 0.f, 1.f) * 127 + 0.5f)
                                                      : 127);
                } else {
                    ages.push_back(uint8_t(p[0]) >> 1);
                }
            }
        }
    }
}
u32 TextureCache::findSheet(Command& c, u32 copies, u32 firstInstance) {
    auto& r = c.raster;
    r.ages.clear();
    if (!enabled || !copies || copies > 4096 || firstInstance == ~0u || slots.size() <= reserved)
        return 0;
    TextureBatch::Sheet job{};
    u64 key = 0;
    auto frame = d.frame.load();
    {
        std::shared_lock tracker(d.mutex);
        auto signature = sheetKey(d, c, r.drawKey);
        Command::SheetInput current{};
        {
            std::lock_guard lock(mutex);
            auto found = lookup(sheetInputs, signature);
            if (!found || found->ambiguous || frame - found->frame > coverageLifetime)
                return 0;
            current = *found;
        }
        const auto* input = &current;
        // Never reference a recycled image or a stale descriptor from
        // another frame, even when the mesh is still resident in the game.
        for (u32 j = 0; j < (r.dissolve ? 2u : 3u); ++j)
            if (!input->serial[j] || sampledImage(d, input->images[j]) != input->serial[j])
                return 0;
        job.erosion = input->images[0];
        job.gradient = input->images[1];
        job.silhouette = r.dissolve ? job.erosion : input->images[2];
        job.albedo = c.gfxSets.read(d, 1, r.dissolve ? 4 : 3).image;
        auto colour = sampledImage(d, job.albedo);
        if (!colour)
            return 0;
        u32 i = 0, nx = 1, ny = 1;
        if (r.dissolve) {
            job.dissolve = true;
            std::memcpy(job.scale, input->scale, sizeof(job.scale));
        } else {
            auto anim = d.mapped(c.gfxSets.read(d, 1, 1).buffer, 16);
            auto clock = d.mapped(c.gfxSets.read(d, 0, 0).buffer, 4);
            if (!clock || !anim)
                return 0;
            float t, cell[4];
            std::memcpy(&t, clock, 4);
            std::memcpy(cell, anim, 16);
            if (!(cell[2] >= 1 && cell[2] <= 128 && cell[3] >= 1 && cell[3] <= 128))
                return 0;
            nx = u32(cell[2]);
            ny = u32(cell[3]);
            float tick = std::fma(t * cell[0], 24.f, std::fmod(cell[1] * 24.f, float(nx * ny))) + 1e-5f;
            if (!std::isfinite(tick) || tick < 0)
                return 0;
            i = u32(std::fmod(tick, float(nx * ny)));
        }
        job.span[0] = 1.f / nx;
        job.span[1] = 1.f / ny;
        job.start[0] = (i % nx) * job.span[0];
        job.start[1] = (i / nx) * job.span[1];
        key = hashBytes(input->serial, sizeof(input->serial)) ^ colour;
        key = (key * 1099511628211ull) ^ hashBytes(job.start, sizeof(job.start)) ^
              hashBytes(job.span, sizeof(job.span));
        if (job.dissolve)
            key = (key * 1099511628211ull) ^ hashBytes(job.scale, sizeof(job.scale));
        sheetAges(d, c, input->erosion, copies, firstInstance);
        if (c.trace)
            log("animated sheet key=%llu frame=%u/%u copies=%u age=%u turn=%llu", id(key), i, nx * ny, copies,
                u32(r.ages.size()), id(frame - input->frame));
    }
    std::lock_guard lock(mutex);
    u32 index = 0;
    for (u32 i = 1; i <= sheetCount; ++i) {
        auto& slot = slots[i];
        if (slot.ready && slot.key == key) {
            slot.seen = frame;
            return 2048 + i - 1;
        }
        if (!slot.ready || (slot.seen != frame && (!index || slot.seen < slots[index].seen)))
            index = i;
    }
    if (!index) {
        ++r.textures->missing;
        return 0;
    }
    job.slot = index;
    r.textures->sheets.push_back(job);
    slots[index] = {key, frame, frame, true};
    return 2048 + index - 1;
}
void TextureCache::bakeSheet(Command& c, const TextureBatch::Sheet& job) {
    VkDescriptorImageInfo sample{clamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    constexpr VkDeviceSize lutSize = 128 * 128 * 4;
    VkDescriptorBufferInfo rgba{atlas.buffer, offset(job.slot), 256 * 256 * 4};
    VkDescriptorBufferInfo lut{atlas.buffer, offset(sheetCount + 1) + (job.slot - 1) * lutSize, lutSize};
    struct Params {
        float start[2], span[2], scale[2];
        u32 dissolve;
    };
    static_assert(sizeof(Params) == 28);
    Params params{{job.start[0], job.start[1]},
                  {job.span[0], job.span[1]},
                  {job.scale[0], job.scale[1]},
                  u32(job.dissolve)};
    sheet.run(c.handle, 32, 32, {job.albedo, job.erosion, job.gradient, job.silhouette, sample, rgba, lut},
              &params);
}
bool TextureCache::init(bool tiny) {
    auto n = enabled ? (tiny ? reserved + 4u : limit) : 1u;
    while (n > large && offset(n + 1) > d.props.limits.maxStorageBufferRange)
        --n;
    slots.resize(n + 1);
    // All painted, projected and animated draws share this stream. The
    // Lower City stairs alone have 83,630 painted triangles in one view.
    if (enabled && (!attributes.create((tiny ? 128ull : 256ull * 1024) * mapBytes,
                                       VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                           (tiny ? VK_BUFFER_USAGE_TRANSFER_DST_BIT : 0)) ||
                    !controls.create(parameterStride * mapLimit,
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)))
        return false;
    auto bytes = offset(n + 1);
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = info.minFilter = VK_FILTER_LINEAR;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (bytes > d.props.limits.maxStorageBufferRange ||
        d.vk.CreateSampler(d.handle, &info, nullptr, &clamp) != VK_SUCCESS ||
        !sheet.create("sheet",
                      {ReadImage, ReadImage, ReadImage, ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER, SSBO, SSBO},
                      28) ||
        !groundViews.create(Set::materialLimit / 8,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
        !atlas.create(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
        !stone.create(
            "stone",
            {ReadImage, ReadImage, ReadImage, ReadImage, ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER, SSBO},
            sizeof(TextureBatch::Update::Stone)) ||
        !projectedMask.create("coverage_projected",
                              {SSBO, SSBO, UBO, UBO, ReadImage, ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER}, 8) ||
        !panel.create("panel", {ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER, SSBO}) ||
        !cookie.create("projector", {ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER, SSBO}) ||
        !project.create("material", {SSBO, ReadImage, ReadImage, SSBO},
                        sizeof(TextureBatch::Update::Parameters)))
        return false;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    if (d.vk.CreateSampler(d.handle, &info, nullptr, &repeat) != VK_SUCCESS ||
        !foliage.create("foliage", {ReadImage, ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER, SSBO},
                        sizeof(TextureBatch::Update::Foliage)))
        return false;
    log("material atlas tiles=%u size=%llu KiB", n, id(bytes / 1024));
    return true;
}
u32 TextureCache::uploadCookies(Command& c, VkSampler sampler) {
    // At this point the game has made its projector textures readable for
    // this command buffer. Refer to them only here. Subsequent volume and
    // forward passes read the layer-owned linear colour cache.
    struct Pending {
        VkDescriptorImageInfo image;
        u32 slot;
    };
    std::array<Pending, ProjectorImages::tiles> updates;
    u32 count = 0, used = 0, skipped = 0;
    nextOffsets.clear();
    {
        std::shared_lock tracker(d.mutex);
        auto set = lookup(d.sets, c.csSets.slots[1].handle);
        if (!set || !set->masks)
            return 0;
        const auto& inputs = set->masks->images;
        for (u32 j = 0; j < inputs.size(); ++j) {
            const auto& input = inputs[j];
            if (!input.imageView)
                continue;
            auto view = lookup(d.views, input.imageView);
            if (!view || view->type != VK_IMAGE_VIEW_TYPE_2D ||
                !(view->range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT))
                continue;
            auto image = lookup(d.images, view->image);
            if (!image || !(image->usage & VK_IMAGE_USAGE_SAMPLED_BIT))
                continue;
            if (c.trace)
                log("projector mask=%u image=%llu size=%ux%u format=%d mip=%u", j, id(image->serial),
                    image->size.width, image->size.height, int(view->format), view->range.baseMipLevel);
            // Many levels have hundreds of cubemaps and just a handful
            // of projected 2D textures. Deduplicate aliases before baking.
            u32 tile = 0;
            while (tile < used &&
                   (cookies[tile].serial != image->serial || cookies[tile].view != input.imageView))
                ++tile;
            if (tile == cookies.size()) {
                ++skipped;
                continue;
            }
            nextOffsets.resize(j + 1);
            nextOffsets[j] = 1 + tile * (cookieBytes / sizeof(u32));
            if (tile < used)
                continue;
            ++used;
            auto& prev = cookies[tile];
            if (prev.serial == image->serial && prev.view == input.imageView &&
                !(image->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT)))
                continue;
            updates[count++] = {input, tile};
            prev = {image->serial, input.imageView};
        }
        if (c.trace)
            log("projector descriptors=%u tiles=%u baked=%u skipped=%u", u32(inputs.size()), used, count,
                skipped);
    }
    // A logical slot may move even if every physical tile is still valid.
    // Upload only the live prefix. The frame constants bound all reads.
    if (cookieOffsets != nextOffsets) {
        cookieOffsets.swap(nextOffsets);
        if (!cookieOffsets.empty()) {
            constexpr auto readers =
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            barrier(d, c.handle, readers | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            d.vk.CmdUpdateBuffer(c.handle, atlas.buffer, cookieTable, cookieOffsets.size() * sizeof(u32),
                                 cookieOffsets.data());
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, readers,
                    VK_ACCESS_SHADER_READ_BIT);
        }
    }
    if (count) {
        if (c.trace)
            d.trace.begin(d, c, "pt-projectors", std::to_string(count));
        VkDescriptorImageInfo linear{sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        for (u32 j = 0; j < count; ++j) {
            auto& item = updates[j];
            VkDescriptorBufferInfo tile{atlas.buffer, cookieBytes * item.slot, cookieBytes};
            cookie.run(c.handle, 32, 32, {item.image, linear, tile});
        }
        computeBarrier(d, c.handle);
        if (c.trace)
            d.trace.end(d, c);
    }
    return u32(cookieOffsets.size());
}
void TextureCache::missingMask(Command& c, bool space, u32 originalTile) {
    ++c.stats.missingMasks;
    if (!traceMasks && !envInt("BG3PT_PROBE") && !c.trace)
        return;
    std::shared_lock tracker(d.mutex);
    auto pipeline = lookup(d.pipelines, c.graphics);
    if (!pipeline)
        return;
    const auto fs = pipeline->fragment();
    auto& r = c.raster;
    {
        std::lock_guard lock(mutex);
        if (!c.trace &&
            (reportedMasks.size() >= 128 || !reportedMasks.insert(traceMasks ? r.drawKey ^ fs : fs).second))
            return;
        if (traceMasks && pendingMasks.size() < 128)
            pendingMasks[r.drawKey] = Clock::now();
        if (traceMasks && (r.stone >= 3 || r.panel)) {
            // Painted surfaces may acquire a page and lose its address
            // when the mesh lacks weights. Distinguish that case from a
            // full atlas at the point where coverage is lost.
            const auto frame = d.frame.load();
            u32 pages = 0, recent = 0, live = 0;
            for (u32 i = reserved + 1; i < slots.size() && i <= large; ++i) {
                ++pages;
                const auto& slot = slots[i];
                if (!slot.key)
                    continue;
                recent += slot.seen + keepFrames >= frame;
                live += slot.seen >= frame;
            }
            log("packed mask key=%016llx stone=%u panel=%u acquired=%u pages=%u recent=%u live=%u "
                "batch_full=%u skipped=%u unsupported=%u unmapped=%u invalid=%u",
                id(r.drawKey), r.stone, r.panel, originalTile, pages, recent, live,
                r.textures ? r.textures->missing : 0, r.textures ? r.textures->skipped : 0,
                r.rigid ? r.rigid->unsupported : 0, r.rigid ? r.rigid->notMapped : 0,
                r.rigid ? r.rigid->invalid : 0);
        }
    }
    if (traceMasks) {
        auto vb = lookup(d.buffers, c.vertices[0]);
        auto ib = lookup(d.buffers, c.indices);
        auto depth = r.visibleMasks ? lookup(r.visibleMasks->alpha, r.drawKey) : nullptr;
        std::string descriptors;
        d.trace.descriptors(d, c.gfxSets, descriptors, true);
        log("unresolved draw key=%016llx vb=%llu ib=%llu depth_seen=%u alphaTest=%u foliage=%u particle=%u "
            "table=%u%s",
            id(r.drawKey), vb ? id(vb->serial) : 0ull, ib ? id(ib->serial) : 0ull, depth ? 1 : 0, r.alphaTest,
            r.foliage, r.particles, r.texture.table, descriptors.c_str());
        auto pair = r.visibleMasks ? lookup(r.visibleMasks->programs, r.drawKey) : nullptr;
        if (pair)
            log("paired depth frame=%llu vs=%016llx fs=%016llx", id(r.visibleMasks->frame),
                pair->vs ? id(pair->vs->hash) : 0ull, pair->fs ? id(pair->fs->hash) : 0ull);
        if (envInt("BG3PT_CAPTURE_SHADERS")) {
            std::error_code ec;
            fs::create_directories(dataDir() / "spv", ec);
            d.trace.shader(pipeline->vs);
            d.trace.shader(pipeline->fs);
            if (pair) {
                d.trace.shader(pair->vs);
                d.trace.shader(pair->fs);
            }
        }
    }
    log("unresolved mask frame=%llu vs=%016llx fs=%016llx space=%u uv=%u tile=%u source=%u depth=%u",
        id(d.frame.load()), id(pipeline->vertex()), id(fs), space, r.hasUV || r.extraUV, r.tile,
        u32(r.alphaSource), r.alphaInput != nullptr);
}

u32 TextureCache::acquire(u64 key, bool masked, u64 frame, bool packed) {
    u32 index = 0;
    if (auto id = lookup(ids, key))
        index = *id;
    else {
        const auto end = u32(slots.size());
        const auto split = std::min(end, large + 1);
        auto available = [&](u32 first, u32 last) {
            u32 oldest = 0;
            for (u32 i = first; i < last; ++i) {
                if (!slots[i].key)
                    return i;
                if (slots[i].seen + keepFrames < frame && (!oldest || slots[i].seen < slots[oldest].seen))
                    oldest = i;
            }
            return oldest;
        };
        // A load or camera turn can replace several sets of streamed
        // textures within keepFrames. Layered cards and packed panels
        // need whole 256x256 pages. Ordinary alpha can use either size
        // and can still borrow this space when both pools fill.
        if (end == split || packed)
            index = available(reserved + 1, split);
        else if (masked) {
            constexpr u32 packedReserve = 96;
            constexpr u32 first = reserved + 1 + packedReserve;
            static_assert(first <= large);
            index = available(first, split);
            if (!index)
                index = available(split, end);
            if (!index)
                index = available(reserved + 1, first);
        } else
            index = available(split, end);
        if (!index)
            return 0;
        auto& old = slots[index];
        ids.erase(old.key);
        old = {key, frame, frame, false};
        ids.emplace(key, index);
    }
    auto& slot = slots[index];
    slot.seen = frame;
    return index;
}
u32 TextureCache::albedoTile(Command& c, const Shader& shader) {
    auto& batch = *c.raster.textures;
    TextureBatch::Albedo job{};
    u32 active{};
    {
        std::lock_guard lock(mapMutex);
        auto [it, fresh] = albedo.try_emplace(shader.hash);
        auto& pipeline = it->second;
        if (fresh) {
            std::string why;
            auto code = albedoKernel(shader.code, loadShader("albedo_map"), why, &pipeline.active);
            auto kernel = std::make_unique<Kernel>(d);
            if (code.empty() || !kernel->create("albedo_map",
                                                {SSBO,
                                                 UBO,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 ReadImage,
                                                 VK_DESCRIPTOR_TYPE_SAMPLER,
                                                 VK_DESCRIPTOR_TYPE_SAMPLER},
                                                4, VK_NULL_HANDLE, code)) {
                log("albedo pipeline failed fs=%016llx %s", id(shader.hash), why.c_str());
            } else {
                log("linked albedo fs=%016llx descriptors=%05x", id(shader.hash), pipeline.active);
                pipeline.kernel = std::move(kernel);
            }
        }
        job.kernel = pipeline.kernel.get();
        active = pipeline.active;
    }
    if (!job.kernel) {
        ++batch.skipped;
        return 0;
    }
    u64 key = 0;
    {
        std::shared_lock tracker(d.mutex);
        // Only this material's 496-byte parameter block enters the bake.
        // Set 0 contributes samplers only. Never copy a light or view buffer.
        auto uniform = c.gfxSets.read(d, 1, 1);
        constexpr size_t bytes = 496;
        auto params = d.mapped(uniform.buffer, bytes);
        if (!params || (uniform.type != UBO && uniform.type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)) {
            ++batch.skipped;
            if (c.trace)
                log("unmapped albedo controls fs=%016llx range=%llu", id(shader.hash),
                    id(uniform.buffer.range));
            return 0;
        }
        uniform.buffer.range = bytes;
        job.material = uniform.buffer;
        key = mappedKey<bytes>(params) ^ shader.hash;
        VkDescriptorImageInfo valid{};
        for (u32 j = 2; j <= 17; ++j) {
            if (!(active & (1u << j)))
                continue;
            auto input = c.gfxSets.read(d, 1, j);
            auto generation = sampledImage(d, input.image);
            if (input.type != ReadImage || !generation) {
                ++batch.skipped;
                if (c.trace)
                    log("missing albedo source fs=%016llx binding=%u", id(shader.hash), j);
                return 0;
            }
            auto& view = d.views.at(input.image.imageView);
            key = (key ^ generation) * 1099511628211ull;
            key = (key ^ u64(view.format) ^ (u64(view.range.baseMipLevel) << 32) ^
                   (u64(view.range.baseArrayLayer) << 40)) *
                  1099511628211ull;
            job.images[j - 2] = valid = input.image;
        }
        // The layout is fixed. An eliminated binding must still receive a
        // valid descriptor in the single push-descriptor update.
        for (auto& image : job.images)
            if (!image.imageView)
                image = valid;
        for (u32 j = 0; j < 2; ++j) {
            auto sampler = c.gfxSets.read(d, 0, 7 + j);
            job.samplers[j].sampler = sampler.type == VK_DESCRIPTOR_TYPE_SAMPLER && sampler.image.sampler
                                          ? sampler.image.sampler
                                      : j ? clamp
                                          : repeat;
        }
    }
    auto frame = d.frame.load();
    std::lock_guard lock(mutex);
    auto index = acquire(key, false, frame);
    if (!index) {
        ++batch.missing;
        return 0;
    }
    auto& slot = slots[index];
    if (!slot.ready) {
        job.slot = index;
        batch.colours.push_back(job);
        slot.ready = true;
        slot.updated = frame;
    }
    return index;
}
void TextureCache::bakeAlbedo(Command& c, const TextureBatch::Albedo& job) {
    auto width = TextureCache::width(job.slot);
    std::array<Arg, 20> inputs{};
    inputs[0] = VkDescriptorBufferInfo{atlas.buffer, offset(job.slot), VkDeviceSize(width) * width * 4};
    inputs[1] = job.material;
    for (u32 j = 0; j < 16; ++j)
        inputs[2 + j] = job.images[j];
    inputs[18] = job.samplers[0];
    inputs[19] = job.samplers[1];
    job.kernel->run(c.handle, width / 8, width / 8, 1, inputs, &width);
}
u32 TextureCache::find(Command& c) {
    auto& r = c.raster;
    auto& layout = r.texture;
    if (enabled && r.albedoShader && !r.masked && !r.casterPass && !r.alphaInput && r.hasUV) {
        if (!r.textures)
            r.textures = std::make_shared<TextureBatch>();
        return albedoTile(c, *r.albedoShader);
    }
    if (!enabled || Command::hasCoverageMap(r.alphaSource) ||
        (!layout.table && !r.panel && !r.foliage && !r.dyed && !r.stone && !r.alphaInput) ||
        (r.casterPass && (!r.elide || !r.masked)))
        return 0;
    if (!r.textures)
        r.textures = std::make_shared<TextureBatch>();
    auto& batch = *r.textures;
    TextureBatch::Update item{};
    u64 key = 0;
    {
        std::shared_lock tracker(d.mutex);
        if (auto in = r.alphaInput) {
            // Validate resource generations before publishing a job. Only
            // the atlas and its slot number survive the submitted draw.
            bool product = in->product() || in->source == Command::AlphaSource::Layered;
            for (u32 j = 0; j < (product ? 2u : 1u); ++j) {
                if (sampledImage(d, in->images[j]) != in->serial[j]) {
                    ++batch.skipped;
                    return 0;
                }
            }
            item.foliage = true;
            item.page = in->images[product ? 1 : 0];
            item.pool = in->images[0];
            item.leaves.mask[3] = in->opacity;
            std::memcpy(item.leaves.mask, in->ramp, sizeof(in->ramp));
            using Source = Command::AlphaSource;
            item.leaves.kind = product                              ? 2u
                               : in->source == Source::RedAlpha     ? 3u
                               : in->source == Source::SmoothAlpha  ? 4u
                               : in->source == Source::BlueRamp     ? 5u
                               : in->source == Source::Cutout20     ? 7u
                               : in->source == Source::Transmission ? 9u
                               : in->source == Source::ScaledAlpha  ? 10u
                                                                    : 1u;
            if (in->source == Source::Layered) {
                auto& f = item.leaves;
                f.kind = 6;
                f.mask[0] = in->layers[0] * in->layers[2];
                f.mask[1] = in->layers[1] * in->layers[2];
                f.mask[2] = in->layers[3];
                std::memcpy(f.colour, in->layers + 4, sizeof(f.colour));
            }
            key = hashBytes(&item.leaves, sizeof(item.leaves)) ^ 0xe258a02bda99062aull;
            for (u64 x : in->serial)
                key = (key ^ x) * 1099511628211ull;
        } else if (r.dyed) {
            // The first UV pair supplies the base material and its dye
            // weights. The primary view also has a vertex tint and a
            // secondary detail UV that are absent at a hidden ray hit.
            auto base = c.gfxSets.read(d, 1, 3), paint = c.gfxSets.read(d, 1, 4);
            auto controls = d.mapped(c.gfxSets.read(d, 1, 1).buffer, 44);
            const auto albedo = sampledImage(d, base.image);
            const auto weights = sampledImage(d, paint.image);
            if (r.masked || !controls || base.type != ReadImage || paint.type != ReadImage || !albedo ||
                !weights) {
                ++batch.skipped;
                return 0;
            }
            item.foliage = true;
            item.page = paint.image;
            item.pool = base.image;
            item.leaves.kind = 8;
            for (u32 j = 0; j < 3; ++j) {
                auto& tint = item.leaves.tints[j];
                std::memcpy(tint, controls + j * 16, 12);
                for (u32 k = 0; k < 3; ++k)
                    if (!std::isfinite(tint[k]))
                        return 0;
            }
            key = hashBytes(&item.leaves, sizeof(item.leaves)) ^ 0xea46ed891b16cf61ull;
            for (u64 x : {albedo, weights})
                key = (key ^ x) * 1099511628211ull;
        } else if (r.foliage) {
            u32 first = r.strands ? 4 : 3;
            auto noise = c.gfxSets.read(d, 1, first), mask = c.gfxSets.read(d, 1, first + 1);
            auto palette = d.mapped(c.gfxSets.read(d, 1, 1).buffer, 148);
            const u64 serial[] = {sampledImage(d, noise.image), sampledImage(d, mask.image)};
            if (!palette || noise.type != ReadImage || mask.type != ReadImage || !serial[0] || !serial[1]) {
                ++batch.skipped;
                return 0;
            }
            float shared[8]{};
            for (u32 j = 0; j < (r.strands ? 4u : 8u); ++j)
                std::memcpy(shared + j, palette + j * 16 + 12, 4);
            if (r.strands)
                std::memcpy(shared + 4, palette + 64, 8);
            const auto signature = r.drawKey ^ hashBytes(shared, sizeof(shared)) ^ u64(r.strands);
            u64 age;
            {
                std::lock_guard lock(mutex);
                auto in = lookup(leaves, signature);
                if (!in || in->ambiguous || (age = d.frame.load() - in->frame) > coverageLifetime ||
                    std::memcmp(in->controls, shared, sizeof(shared))) {
                    ++batch.skipped;
                    if (c.trace)
                        log("foliage unmatched mesh=%llu profile=%llu found=%d", id(r.drawKey), id(signature),
                            int(in != nullptr));
                    return 0;
                }
                std::memcpy(item.leaves.mask, in->controls + (r.strands ? 0 : 2), 8);
                std::memcpy(item.leaves.mask + 2, in->controls + 8, 8);
            }
            item.foliage = true;
            item.page = noise.image;
            item.pool = mask.image;
            // An off-screen bounce has no per-vertex tint. Use the authored
            // base palette blended by the current season for these hits.
            float tones[2][4], mix;
            std::memcpy(tones, palette, sizeof(tones));
            std::memcpy(&mix, palette + 144, 4);
            if (r.strands)
                mix = 0;
            for (int j = 0; j < 3; ++j) {
                auto& v = item.leaves.colour[j];
                v = std::lerp(tones[0][j], tones[1][j], mix);
                if (!std::isfinite(v))
                    return 0;
            }
            key = hashBytes(&item.leaves, sizeof(item.leaves)) ^ 0xe02f2187af084b38ull;
            for (u64 x : serial)
                key = (key ^ x) * 1099511628211ull;
            if (c.trace)
                log("foliage age=%llu warp=%.4g/%.4g mask=%.4g/%.4g", id(age), item.leaves.mask[0],
                    item.leaves.mask[1], item.leaves.mask[2], item.leaves.mask[3]);
        } else if (r.stone >= 3) {
            // The authored UV layers are independent of view-dependent fade.
            // Two variants also apply a world-space weathering overlay, which
            // this object-space cache cannot reconstruct from UVs alone.
            struct Layers {
                u32 count, image[5], scale[5];
            };
            static constexpr Layers layouts[] = {
                {3, {5, 6, 7}, {0, 1, 2}},
                {4, {8, 9, 10, 9}, {3, 7, 11, 12}},
                {5, {7, 8, 9, 10, 11}, {0, 1, 2, 3, 4}},
                {2, {6, 7}, {3, 7}},
            };
            if (!r.masked || r.stone - 3 >= std::size(layouts))
                return 0;
            // The depth variant exposes just the three maps at set 1,
            // bindings 1..3 and their UV scales at binding 0. Sharing
            // the normal atlas key also shares the page with a camera
            // draw when all three images and UV scales agree.
            static constexpr Layers shadow{3, {1, 2, 3}, {0, 1, 2}};
            const bool caster = r.vertexHash == paintedCasterVertex && r.casterPass && r.stone == 3;
            const auto& layers = caster ? shadow : layouts[r.stone - 3];
            const auto bytes = (layers.scale[layers.count - 1] + 1) * sizeof(float);
            auto params = d.mapped(c.gfxSets.read(d, 1, caster ? 0 : 1).buffer, bytes);
            if (!params)
                return 0;
            auto& p = item.stone;
            p.kind = r.stone;
            float* scales[] = {&p.primary, &p.secondary, &p.detail, &p.blendBias, &p.blendPower};
            for (u32 j = 0; j < layers.count; ++j) {
                std::memcpy(scales[j], params + layers.scale[j] * sizeof(float), sizeof(float));
                if (!(std::abs(*scales[j]) <= 1024))
                    return 0;
            }
            key = hashBytes(&p, sizeof(p)) ^ 0x88fa2143e516b1b1ull;
            VkDescriptorImageInfo* targets[] = {&item.page, &item.pool, &item.third, &item.weight,
                                                &item.noise};
            for (u32 j = 0; j < std::size(targets); ++j) {
                if (j >= layers.count) {
                    *targets[j] = item.page;
                    continue;
                }
                auto src = c.gfxSets.read(d, 1, layers.image[j]);
                auto serial = sampledImage(d, src.image);
                if (src.type != ReadImage || !serial) {
                    ++batch.skipped;
                    return 0;
                }
                *targets[j] = src.image;
                auto view = lookup(d.views, src.image.imageView);
                key = (key ^ serial ^ (u64(view->range.baseMipLevel) << 32)) * 1099511628211ull;
            }
        } else if (r.stone && !r.masked) {
            // The camera shader has three authored diffuse layers. Capture
            // their current views, scale controls and mask for bounce rays.
            auto values = d.mapped(c.gfxSets.read(d, 1, 1).buffer, 80);
            if (!values)
                return 0;
            auto& p = item.stone;
            float controls[20];
            std::memcpy(controls, values, sizeof(controls));
            for (float f : controls)
                if (!std::isfinite(f))
                    return 0;
            p.kind = r.stone;
            std::copy_n(controls, 3, p.tint);
            p.primary = controls[3];
            p.secondary = controls[7];
            p.detail = controls[11];
            p.blendBias = controls[13];
            p.blendPower = controls[14];
            p.bedBias = controls[15];
            p.bedPower = controls[16];
            p.minimum = controls[17];
            p.maximum = controls[18];
            key = hashBytes(&p, sizeof(p)) ^ 0xf3ac52147e60c5c6ull;
            const u32 primary[] = {9, 10, 11, 6, 5};
            const u32 secondary[] = {5, 6, 10, 8, 7};
            VkDescriptorImageInfo* targets[] = {&item.page, &item.pool, &item.third, &item.weight,
                                                &item.noise};
            for (u32 j = 0; j < 5; ++j) {
                auto src = c.gfxSets.read(d, 1, r.stone == 1 ? primary[j] : secondary[j]);
                auto serial = sampledImage(d, src.image);
                if (src.type != ReadImage || !serial) {
                    ++batch.skipped;
                    return 0;
                }
                *targets[j] = src.image;
                auto view = lookup(d.views, src.image.imageView);
                key = (key ^ serial ^ (u64(view->range.baseMipLevel) << 32)) * 1099511628211ull;
            }
        } else if (r.panel) {
            item.panel = true;
            auto mask = c.gfxSets.read(d, 1, 3);
            item.page = mask.image;
            auto view = lookup(d.views, item.page.imageView);
            auto img = view ? lookup(d.images, view->image) : nullptr;
            if (mask.type != ReadImage || !img || !(img->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
                view->type != VK_IMAGE_VIEW_TYPE_2D ||
                !(view->range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT)) {
                ++batch.skipped;
                return 0;
            }
            key = 0x9aca1d2c48116731ull ^ (img->serial * 1099511628211ull) ^ view->range.baseMipLevel;
        } else {
            auto u = c.gfxSets.read(d, 1, 0).buffer;
            MappedRange upload{};
            auto p =
                d.mapped(u, std::max<size_t>(size_t(layout.table) + 4, size_t(layout.rect) + 16), &upload);
            item.metadata = c.gfxSets.read(d, 0, 12).buffer;
            item.page = c.gfxSets.read(d, 1, layout.page).image;
            item.pool = c.gfxSets.read(d, 1, layout.pool).image;
            auto page = lookup(d.views, item.page.imageView), pool = lookup(d.views, item.pool.imageView);
            if (!p || !item.metadata.buffer || item.metadata.range < 128 || !page || !pool ||
                page->type != VK_IMAGE_VIEW_TYPE_2D || pool->type != VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
                page->format != VK_FORMAT_R32G32B32A32_SFLOAT ||
                (pool->format != VK_FORMAT_BC3_SRGB_BLOCK && pool->format != VK_FORMAT_BC3_UNORM_BLOCK &&
                 pool->format != VK_FORMAT_BC1_RGBA_SRGB_BLOCK && pool->format != VK_FORMAT_BC7_SRGB_BLOCK)) {
                ++batch.skipped;
                return 0;
            }
            auto pi = lookup(d.images, page->image), ai = lookup(d.images, pool->image);
            if (!pi || !ai)
                return 0;
            auto& rect = item.params.rect;
            readTextureFields(rect, item.params.table, p, layout.rect, layout.table, upload.available,
                              upload.uncached);
            if (item.params.table >= std::min<VkDeviceSize>(64, item.metadata.range / 128) ||
                !(rect[0] >= 0 && rect[1] >= 0 && rect[2] > 0 && rect[3] > 0 && rect[0] + rect[2] <= 1.001f &&
                  rect[1] + rect[3] <= 1.001f)) {
                ++batch.skipped;
                return 0;
            }
            // The same pages can supply different cutout silhouettes.
            // Include the threshold but exclude the chosen slot width.
            item.params.cutoff = r.masked ? r.virtualCutoff : 0;
            key = hashBytes(&item.params, offsetof(TextureBatch::Update::Parameters, size));
            for (u64 x : {pi->serial, ai->serial, u64(r.masked)})
                key = (key ^ x) * 1099511628211ull;
        }
    }
    const auto frame = d.frame.load();
    std::lock_guard lock(mutex);
    auto index = acquire(key, r.masked, frame, r.panel || r.stone >= 3);
    if (!index) {
        ++batch.missing;
        return 0;
    }
    auto& slot = slots[index];
    // Pages can be streamed in after a draw's first appearance. Refresh
    // periodically, distributing the work over different frames per tile.
    if (!slot.ready || (!item.panel && !item.foliage && !item.stone.kind && slot.updated != frame &&
                        ((frame + index) & 63) == 0)) {
        item.slot = index;
        item.params.size = width(index);
        batch.updates.push_back(item);
        slot.ready = true;
        slot.updated = frame;
    }
    // The unused high IDs encode a packed opacity field in an ordinary
    // large slot. They cannot overlap the animated sheets (2048+).
    return r.panel ? limit + index : r.stone >= 3 ? limit + large + index : index;
}
void TextureCache::upload(Command& c) {
    if (!c.raster.textures)
        return;
    auto& batch = *c.raster.textures;
    if (!c.raster.casterPass && (d.frame.load() % 240 == 0 || c.trace))
        log("material coverage triangles=%u cutouts=%u/%u updates=%u skipped=%u full=%u", batch.mapped,
            batch.alpha, batch.masked, u32(batch.updates.size()), batch.skipped, batch.missing);
    if (batch.updates.empty() && batch.sheets.empty() && batch.colours.empty() && batch.grounds.empty())
        return;
    if (c.trace)
        d.trace.begin(d, c, "pt-materials", std::to_string(batch.updates.size()));
    const auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    auto cb = c.handle;
    barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, compute,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    for (auto& job : batch.grounds)
        bakeGround(c, job);
    for (auto& job : batch.colours)
        bakeAlbedo(c, job);
    for (const auto& job : batch.sheets)
        bakeSheet(c, job);
    for (auto& u : batch.updates) {
        auto w = u.params.size;
        VkDescriptorBufferInfo out{atlas.buffer, offset(u.slot), VkDeviceSize(w) * w * 4};
        if (u.stone.kind) {
            VkDescriptorImageInfo linear{repeat, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            u.stone.width = w;
            stone.run(cb, w / 8, w / 8, {u.page, u.pool, u.third, u.weight, u.noise, linear, out}, &u.stone);
        } else if (u.foliage) {
            VkDescriptorImageInfo linear{repeat, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            u.leaves.width = w;
            foliage.run(cb, w / 8, w / 8, {u.page, u.pool, linear, out}, &u.leaves);
        } else if (u.panel) {
            VkDescriptorImageInfo linear{clamp, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
            panel.run(cb, 4, 128, {u.page, linear, out});
        } else
            project.run(cb, w / 8, w / 8, {u.metadata, u.page, u.pool, out}, &u.params);
    }
    barrier(d, cb, compute, VK_ACCESS_SHADER_WRITE_BIT, compute | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT);
    if (c.trace)
        d.trace.end(d, c);
    if (c.raster.casterPass)
        restoreCompute(d, c);
}
} // namespace pt
