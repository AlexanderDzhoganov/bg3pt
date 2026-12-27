#include "render.hpp"
#include "spirv.hpp"
#include <cmath>

namespace pt {
namespace {
constexpr auto buildStage = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
constexpr auto readAS = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
constexpr auto writeAS = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr auto xfb = VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT;
constexpr auto writeXfb = VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT;
constexpr u32 triangleStride = 3 * 16;
constexpr u32 batch = FeedbackLayout::batchTriangles;

struct Build {
    VkAccelerationStructureGeometryKHR geometries[2]{};
    VkAccelerationStructureBuildGeometryInfoKHR info{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    VkAccelerationStructureBuildRangeInfoKHR ranges[2]{};
    enum Kind { Scene, Transient, NewOpaque, Wind, Instances };
    Build(Kind kind, VkDeviceAddress input, u32 count, u32 alphaCount = 0, u32 alphaBase = 0) {
        const bool tlas = kind == Instances;
        auto& geometry = geometries[0];
        geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        geometry.flags =
            (kind == Transient || kind == Wind) ? 0u : VkGeometryFlagsKHR(VK_GEOMETRY_OPAQUE_BIT_KHR);
        if (tlas) {
            geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
            auto& desc = geometry.geometry.instances;
            desc = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
            desc.data.deviceAddress = input;
            info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        } else {
            geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            auto& desc = geometry.geometry.triangles;
            desc = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
            desc.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            desc.vertexData.deviceAddress = input;
            desc.vertexStride = 16;
            desc.maxVertex = count ? 3 * count - 1 : 0;
            desc.indexType = VK_INDEX_TYPE_NONE_KHR;
            info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
            if (kind == Scene || kind == Wind)
                info.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        }
        ranges[0].primitiveCount = count;
        info.geometryCount = 1;
        if (!tlas && alphaCount) {
            auto& alpha = geometries[1];
            alpha = geometry;
            alpha.flags = 0;
            auto& tri = alpha.geometry.triangles;
            tri.vertexData.deviceAddress += VkDeviceAddress(alphaBase) * triangleStride;
            tri.maxVertex = 3 * alphaCount - 1;
            ranges[1].primitiveCount = alphaCount;
            info.geometryCount = 2;
        }
        info.pGeometries = geometries;
    }
    VkAccelerationStructureBuildSizesInfoKHR sizes(Device& d) const {
        VkAccelerationStructureBuildSizesInfoKHR result{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        u32 counts[] = {ranges[0].primitiveCount, ranges[1].primitiveCount};
        d.vk.GetAccelerationStructureBuildSizesKHR(d.handle, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                   &info, counts, &result);
        return result;
    }
    void bind(Acceleration& output, VkDeviceAddress scratch, bool refit = false) {
        info.dstAccelerationStructure = output.handle;
        info.srcAccelerationStructure = refit ? output.handle : nullptr;
        info.mode = refit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                          : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        info.scratchData.deviceAddress = scratch;
    }
    void record(Device& d, VkCommandBuffer cb, Acceleration& output, VkDeviceAddress scratch) {
        bind(output, scratch);
        const auto* ptr = ranges;
        d.vk.CmdBuildAccelerationStructuresKHR(cb, 1, &info, &ptr);
    }
};
} // namespace

void WindPool::init(Device& d, u32 start, u32 budget, u32 interval, VkDeviceSize maxScratch, bool small) {
    // Triangle counts are bucketed so each device allocation can be reused
    // when the game culls one instance group and reveals another.
    struct Bucket {
        u32 triangles, slots;
    };
    constexpr Bucket full[] = {{24 * 1024, 12}, {48 * 1024, 10}, {64 * 1024, 12}, {96 * 1024, 6},
                               {128 * 1024, 4}, {160 * 1024, 5}, {256 * 1024, 2}};
    constexpr Bucket tiny[] = {{128, 2}};
    std::span<const Bucket> bins = small ? std::span<const Bucket>(tiny) : std::span<const Bucket>(full);
    u32 count = 0, total = 0;
    for (auto bin : bins) {
        count += bin.slots;
        total += bin.triangles * bin.slots;
    }
    if (!interval || interval > 3 || count > maxSlots || budget < total)
        return;
    VkDeviceSize bytes = u64(total) * triangleStride;
    auto reserve = [&] {
        for (auto bin : bins) {
            const auto sizes = Build(Build::Wind, 0, bin.triangles).sizes(d);
            if (std::max(sizes.buildScratchSize, sizes.updateScratchSize) > maxScratch)
                return false;
            for (u32 j = 0; j < bin.slots; ++j) {
                auto& slot = slots[size++];
                slot.tree = std::make_unique<Acceleration>(d);
                if (!slot.tree->create(sizes.accelerationStructureSize,
                                       VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR))
                    return false;
                slot.base = start + limit;
                slot.capacity = bin.triangles;
                slot.buildBytes = sizes.buildScratchSize;
                slot.updateBytes = sizes.updateScratchSize;
                limit += bin.triangles;
                bytes += sizes.accelerationStructureSize;
            }
        }
        return true;
    };
    if (!reserve()) {
        for (auto& slot : slots)
            slot.tree.reset();
        size = limit = 0;
        log("wind BLAS allocation unavailable, using per-frame feedback");
        return;
    }
    period = interval;
    d.trackWind.store(true, std::memory_order_relaxed);
    log("wind BLAS slots=%u capacity=%u interval=%u memory=%llu MiB", size, limit, period, id(bytes >> 20));
}

bool WindPool::schedule(MeshBatch& batch, u32 triangles, u32 end, u32 available) {
    auto& w = batch.wind;
    if (!period || !w.frame || !triangles || !w.source.matrices || !batch.cameraRead || w.queued > available)
        return false;
    for (u32 i = 0; i < 3; i++)
        if (!(std::abs(w.anchor[i]) < 1.e7f) || !(std::abs(batch.origin[i]) < 1.e7f))
            return false;
    std::lock_guard lock(mutex);
    u32 best = size;
    for (u32 i = 0; i < size; ++i) {
        auto& slot = slots[i];
        if (slot.capacity < triangles || slot.seen >= w.frame)
            continue;
        if (slot.count == triangles && slot.source == w.source) {
            best = i;
            break;
        }
        // Never evict a group from the last frame before it can claim
        // its slot. An oversubscribed view uses ordinary transform feedback.
        if (slot.seen && slot.seen + 1 >= w.frame)
            continue;
        if (best == size || slot.capacity < slots[best].capacity ||
            (slot.capacity == slots[best].capacity && slot.seen < slots[best].seen))
            best = i;
    }
    if (best == size)
        return false;
    auto& slot = slots[best];
    bool refit = slot.ready && slot.seen + 1 == w.frame && slot.count == triangles && slot.source == w.source;
    for (u32 i = 0; i < 3; i++)
        refit = refit && std::abs(w.anchor[i] - slot.anchor[i]) < .001f;
    // Keep a hard time limit as well as a frame limit, including after
    // loading, suspension or a long frame on a busy machine.
    bool refresh = !refit || w.frame % period == slot.phase || w.frame - slot.captured >= period ||
                   w.time < slot.time || w.time - slot.time > std::chrono::milliseconds(42);
    if (refresh && triangles > available - w.queued)
        return false;
    WindBatch::Job job{best, slot.base, triangles, w.source.shape.tile, {}};
    if (refresh) {
        if (!refit) {
            // A returning patch can match a slot near the start of the
            // array. Count the whole active set, excluding the previous
            // occupant of this slot, only when we need a new phase.
            std::array<u32, 3> costs{};
            for (u32 i = 0; i < size; ++i) {
                const auto& other = slots[i];
                if (i != best && other.seen && other.seen + 1 >= w.frame)
                    costs[other.phase] += other.count;
            }
            slot.phase = u32(std::min_element(costs.begin(), costs.begin() + period) - costs.begin());
        }
        w.queued += triangles;
        job.input = end - w.queued;
        job.refit = refit;
        slot.count = triangles;
        slot.source = w.source;
        slot.anchor = w.anchor;
        slot.origin = batch.origin;
        slot.time = w.time;
        slot.captured = w.frame;
    } else {
        for (u32 i = 0; i < 3; i++)
            job.translation[i] = slot.origin[i] - batch.origin[i];
    }
    slot.seen = w.frame;
    slot.ready = false;
    w.jobs.push_back(job);
    w.triangles += triangles;
    return true;
}

void WindPool::recorded(const WindBatch& w) {
    std::lock_guard lock(mutex);
    for (const auto& job : w.jobs) {
        auto& slot = slots[job.slot];
        if (slot.seen == w.frame)
            slot.ready = true;
    }
}

bool RenderPass::gbuffer() const {
    if (colors.size() != 5 || depth >= attachments.size() ||
        (attachments[depth].format != VK_FORMAT_D24_UNORM_S8_UINT &&
         attachments[depth].format != VK_FORMAT_D32_SFLOAT_S8_UINT))
        return false;
    for (u32 j = 0; j < 5; ++j) {
        auto index = colors[j];
        if (index >= attachments.size() ||
            attachments[index].format != (j ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_R16G16_SFLOAT))
            return false;
    }
    return true;
}

PipelinePatch::~PipelinePatch() {
    for (auto m : temporary)
        if (m)
            d.vk.DestroyShaderModule(d.handle, m, nullptr);
}
const VkGraphicsPipelineCreateInfo* PipelinePatch::apply(u32 count,
                                                         const VkGraphicsPipelineCreateInfo* infos) {
    if (!d.renderer)
        return infos;
    for (u32 j = 0; j < count; j++) {
        auto& ci = infos[j];
        if (!ci.pInputAssemblyState ||
            ci.pInputAssemblyState->topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST ||
            ci.pInputAssemblyState->primitiveRestartEnable)
            continue;
        std::shared_ptr<Shader> vs;
        Hash fragment = 0;
        u32 stageIndex = 0;
        {
            std::shared_lock lock(d.mutex);
            auto pass = lookup(d.passes, ci.renderPass);
            if (!pass || !pass->gbuffer())
                continue;
            for (u32 k = 0; k < ci.stageCount; k++) {
                if (ci.pStages[k].stage == VK_SHADER_STAGE_VERTEX_BIT) {
                    auto s = lookup(d.shaders, ci.pStages[k].module);
                    if (s) {
                        vs = *s;
                        stageIndex = k;
                    }
                } else if (ci.pStages[k].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                    if (auto shader = lookup(d.shaders, ci.pStages[k].module); shader && *shader)
                        fragment = (*shader)->hash;
                } else {
                    vs.reset();
                    break;
                }
            }
        }
        if (!vs)
            continue;
        bool hasUV = false;
        auto material = Command::coverageMaterial(vs->hash, fragment);
        auto attributes =
            material == Command::AlphaSource::ProjectedAlpha ? FeedbackAttributes::Projected
            : material == Command::AlphaSource::PaintedAlpha ? FeedbackAttributes::Painted
            : material == Command::AlphaSource::Procedural   ? FeedbackAttributes::Procedural
            : material == Command::AlphaSource::Scrolling || material == Command::AlphaSource::PaintedModel
                ? FeedbackAttributes::UVControlNormal
                : FeedbackAttributes::UV;
        auto code = positionFeedback(vs->code, &hasUV, attributes);
        if (code.empty())
            continue;
        if (patched.empty()) {
            patched.assign(infos, infos + count);
            temporary.resize(count);
            stages.resize(count);
            uv.resize(count);
        }
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = code.size() * 4;
        mi.pCode = code.data();
        if (d.vk.CreateShaderModule(d.handle, &mi, nullptr, &temporary[j]) != VK_SUCCESS) {
            temporary[j] = {};
            continue;
        }
        uv[j] = hasUV;
        auto& shaders = stages[j];
        shaders.assign(ci.pStages, ci.pStages + ci.stageCount);
        shaders[stageIndex].module = temporary[j];
        patched[j].pStages = shaders.data();
    }
    return patched.empty() ? infos : patched.data();
}

RefitMonitor::~RefitMonitor() {
    if (done)
        d.vk.DestroyEvent(d.handle, done, nullptr);
}

bool RefitMonitor::init(u32 capacity) {
    constexpr auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    static_assert(sizeof(Counts) == 16);
    if (enabled && envInt("BG3PT_TRACE_MOTION")) {
        if (envInt("BG3PT_TRACE_MOTION") >= 2)
            sampleStride = 8;
        traceSlots = groups(capacity, sampleStride * 4) * 4;
    }
    auto prefix = sizeof(Counts) + traceSlots * 4;
    if (!anchors.create(prefix + (enabled ? groups(capacity, sampleStride) * 16 : 0), usage))
        return false;
    VkEventCreateInfo info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
    if (enabled && (!result.create(prefix, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true) ||
                    d.vk.CreateEvent(d.handle, &info, nullptr, &done) != VK_SUCCESS))
        enabled = false;
    return true;
}

void RefitMonitor::describe(const TextureBatch& batch, u32 base, u32 opaque, u32 masked, u32 check) {
    // All ranges are in the output order, including empty ranges. Exclude
    // triangles routed to a separate BLAS, whose indices change every draw.
    if (check == 1)
        reference = std::make_shared<Owners>();
    else {
        previous = reference;
        traceFrame = d.frame.load();
        current.clear();
    }
    auto& dst = check == 1 ? *reference : current;
    for (u32 k = 0; k < 2; k++) {
        u32 first = k ? base : 0;
        u32 end = k ? base + masked : opaque;
        for (auto& draw : batch.input[k]) {
            if (first >= end)
                break;
            if (draw.count)
                dst.push_back({first, std::min(draw.count, end - first), draw.vertices, draw.instance,
                               draw.mesh, draw.placement, draw.vertexHash});
            first += draw.allocated;
        }
    }
}
void RefitMonitor::report(const Counts& counts) {
    if (!previous || current.empty() ||
        !(counts.distant || counts.moved || counts.activated || counts.retired))
        return;
    auto values = static_cast<const u32*>(result.ptr) + 4;
    struct Record {
        u32 slot, counts[4];
        const Owner* draw;
    };
    std::vector<Record> hits;
    for (auto& draw : current) {
        Record hit{0, {}, &draw};
        for (u32 i = groups(draw.first, sampleStride);
             i < traceSlots && i * sampleStride < draw.first + draw.count; ++i) {
            const auto code = values[i];
            if (!code || code > 4)
                continue;
            if (!hit.slot || code == 2)
                hit.slot = i + 1;
            ++hit.counts[code - 1];
        }
        if (hit.slot)
            hits.push_back(hit);
    }
    auto weight = [](const Record& r) {
        return r.counts[0] + r.counts[1] * 16 + (r.counts[2] + r.counts[3]) * 4;
    };
    auto end = hits.begin() + std::min<size_t>(hits.size(), 4);
    std::partial_sort(hits.begin(), end, hits.end(), [&](auto& a, auto& b) { return weight(a) > weight(b); });
    for (auto it = hits.begin(); it != end; ++it) {
        const auto& x = *it->draw;
        u32 prim = (it->slot - 1) * sampleStride;
        auto y = std::lower_bound(previous->begin(), previous->end(), prim, [](const Owner& item, u32 index) {
            return item.first + item.count <= index;
        });
        const Owner empty{};
        const auto& old = (y != previous->end() && y->first <= prim) ? *y : empty;
        log("refit motion frame=%llu sample=%u moved=%u distant=%u active=%u retired=%u "
            "vs=%016llx vertices=%u triangles=%u mesh=%016llx placement=%016llx instance=%u "
            "prev=%016llx/%016llx/%016llx/%u",
            id(traceFrame), prim, it->counts[0], it->counts[1], it->counts[2], it->counts[3],
            id(x.vertexHash), x.vertices, x.count, id(x.mesh), id(x.placement), x.instance,
            id(old.vertexHash), id(old.mesh), id(old.placement), old.instance);
    }
}

bool RefitMonitor::displaced(u32 triangles) {
    if (!pending || d.vk.GetEventStatus(d.handle, done) != VK_EVENT_SET)
        return false;
    auto measured = pending;
    pending = 0;
    if (traceSlots) {
        Counts counts{};
        std::memcpy(&counts, result.ptr, sizeof(counts));
        report(counts);
    }
    // A different topology may already have forced a new build.
    if (measured != generation)
        return false;
    std::memcpy(&latest, result.ptr, sizeof(latest));
    // Ignore isolated particles and normal wind. A few thousand distant
    // triangles or a larger mass of displaced vertices is significant.
    u32 samples = groups(triangles, sampleStride);
    return latest.distant >= std::max(4u, samples / 400) ||
           latest.activated + latest.retired >= std::max(6u, samples / 128) ||
           latest.moved >= std::max(10u, samples / 40);
}

u32 RefitMonitor::prepare(bool refit) {
    if (!enabled)
        return 0;
    if (!refit) {
        ++generation;
        latest = {};
        return 1;
    }
    // Never wait on the GPU. Skip the check if the previous measurement
    // has not yet been consumed, even across a full rebuild.
    if (pending || d.vk.ResetEvent(d.handle, done) != VK_SUCCESS)
        return 0;
    pending = generation;
    return 2;
}

void RefitMonitor::record(VkCommandBuffer cb) {
    barrier(d, cb, compute, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy region{0, 0, result.size};
    d.vk.CmdCopyBuffer(cb, anchors.buffer, result.buffer, 1, &region);
    barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_HOST_READ_BIT);
    d.vk.CmdSetEvent(cb, done, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
}

bool Geometry::init(u32 capacity) {
    if (!d.vk.CmdBeginTransformFeedbackEXT || !d.vk.GetBufferDeviceAddress ||
        !d.vk.CmdBuildAccelerationStructuresKHR)
        return false;
    maxTriangles = std::min(capacity, d.props.limits.maxStorageBufferRange / triangleStride) / batch * batch;
    u32 space = d.props.limits.maxStorageBufferRange / triangleStride - maxTriangles;
    bool large = false;
    if (d.gameBuild && d.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        for (u32 j = 0; j < d.memProps.memoryHeapCount; ++j) {
            const auto& heap = d.memProps.memoryHeaps[j];
            if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && heap.size >= (20ull << 30))
                large = true;
        }
    // Foliage often dominates the feedback stream. Reserving three opaque
    // triangles for every masked one used to leave most of this memory idle.
    u32 masked = capacity < 65536
                     ? maxTriangles / 3
                     : u32(std::clamp(envInt("BG3PT_MAX_CUTOUTS", large ? 7 * 512 * 1024 : 2 * 1024 * 1024),
                                      0, 16000000));
    maxCutouts = envInt("BG3PT_CUTOUTS", 1) ? std::min(space / batch, groups(masked, batch)) * batch : 0;
    u32 start = maxTriangles + maxCutouts;
    static_assert(batch % RigidPool::blockSize == 0);
    if (start > RigidPool::addressLimit)
        return false;
    u32 budget = std::min(space - maxCutouts, RigidPool::addressLimit - start);
    // One turn through the wreck requests over 15 million static
    // triangles across the view and all shadow cascades. Leave room
    // for the camera reserve, padding and changes of level of detail.
    int rigid = capacity < 65536 ? 8192 : (large ? 24 * 1024 * 1024 : RigidPool::smallBudget);
    u32 requested = u32(std::clamp(envInt("BG3PT_RIGID_TRIANGLES", rigid), 0, 32 * 1024 * 1024));
    u32 count = std::min(budget, requested) / 256 * 256;
    u32 limit = count ? (capacity < 65536 ? 32u : 16384u) : 1u;
    // A very large custom feedback stream can reach the range reserved
    // for static blocks. Keep particles in the primary BLAS in that case.
    if (ordered && start <= RigidPool::blockTag && envInt("BG3PT_PARTICLE_BLAS", 1))
        maxTransient = std::min(maxCutouts, (large ? 512u : 256u) * 1024);
    layout.changeLimit =
        capacity < 65536 ? 250 : std::clamp(envInt("BG3PT_REFIT_PERMILLE", large ? 125 : -1), -1, 250);
    if (maxTransient && envInt("BG3PT_VIEW_REFIT", 1)) {
        // Busy towns can exceed 800k opaque triangles. Moving actors in
        // that stream otherwise invalidate a mostly static foliage tree.
        const u32 opaque = splitOpaque ? (large ? 1024u : 512u) : 128u;
        maxNewOpaque = std::min(maxTriangles, opaque * 1024);
    }
    const bool small = capacity < 65536;
    if ((large || small) && ordered && stableWind && count && maxCutouts && start < RigidPool::blockTag &&
        clipOffset() * 3 > d.scratchAlignment) {
        u32 period = small ? 3u : u32(std::clamp(envInt("BG3PT_WIND_FRAMES", 3), 0, 3));
        wind.init(d, start, std::min(budget - count, RigidPool::blockTag - start), period,
                  clipOffset() * 3 - d.scratchAlignment, small);
    }
    const u32 instanceCapacity = limit + u32(maxTransient != 0) + u32(maxNewOpaque != 0) + wind.size;
    if (!pool.init(start + wind.limit, count, limit))
        return false;
    constexpr u32 asInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!textures.init(capacity < 65536) ||
        !ranges.create((8192 + wind.size) * sizeof(TextureBatch::Interval),
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !monitor.init(start) ||
        !coverageUV.create("coverage_uv", {SSBO, SSBO, SSBO}, sizeof(TextureBatch::Coordinates::Layout)) ||
        !unpack.create("unpack", {SSBO, UBO, UBO, SSBO, SSBO, SSBO, SSBO}, 48) ||
        !stream.create(VkDeviceSize(start + wind.limit + pool.limit) * triangleStride,
                       asInput | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           (capacity < 65536 ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0) |
                           VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !instance.create(sizeof(VkAccelerationStructureInstanceKHR) * instanceCapacity,
                         asInput | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
        return false;

    auto bl = Build(Build::Scene, stream.address, maxTriangles, maxCutouts, maxTriangles).sizes(d);
    auto tl = Build(Build::Instances, instance.address, instanceCapacity).sizes(d);
    sceneBuildBytes = bl.buildScratchSize;
    sceneUpdateBytes = bl.updateScratchSize;
    // Clip positions and UVs are dead before the first acceleration
    // structure build. Sharing its scratch arena keeps the reorder pass
    // independent of the ray-tracing vertex buffer.
    const auto base =
        std::max({bl.buildScratchSize, bl.updateScratchSize, tl.buildScratchSize, clipOffset()});
    const auto bytes = ordered ? std::max(base, clipOffset() * 3) : base;
    constexpr u32 usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                          VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!bottom.create(bl.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR) ||
        !top.create(tl.accelerationStructureSize, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR))
        return false;
    if (!scratch.create(bytes + d.scratchAlignment, usage)) {
        if (bytes == base || !scratch.create(base + d.scratchAlignment, usage))
            return false;
        ordered = false;
    }
    if (!ordered)
        maxTransient = 0;
    if (maxTransient) {
        auto tail = Build(Build::Transient, stream.address + u64(maxTriangles) * triangleStride, maxTransient)
                        .sizes(d);
        maskedBuildBytes = tail.buildScratchSize;
        if (tail.buildScratchSize > scratch.size - d.scratchAlignment ||
            !transient.create(tail.accelerationStructureSize,
                              VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)) {
            log("particle BLAS unavailable, retaining animated masks in the main stream");
            maxTransient = 0;
        }
    }
    if (!maxTransient)
        maxNewOpaque = 0;
    if (maxNewOpaque) {
        auto extra = Build(Build::NewOpaque, stream.address, maxNewOpaque).sizes(d);
        opaqueBuildBytes = extra.buildScratchSize;
        if (extra.buildScratchSize > scratch.size - d.scratchAlignment ||
            !newOpaque.create(extra.accelerationStructureSize,
                              VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR)) {
            log("auxiliary opaque BLAS unavailable, disabling visibility refits");
            maxNewOpaque = 0;
        }
    }
    splitLimit = maxNewOpaque;
    transientLimit = maxTransient;
    log("geometry capacity=%u masked=%u stream=%llu MiB BLAS=%llu MiB scratch=%llu MiB ordered=%u "
        "transient=%u extraOpaque=%u",
        maxTriangles, maxCutouts, id(stream.size >> 20), id(bottom.storage.size >> 20),
        id(scratch.size >> 20), ordered, maxTransient, maxNewOpaque);
    return true;
}
// The depth and colour pipelines use identical mesh indices. Only
// recover UVs for a matched draw with a live storage-capable buffer.
// The order here is the original draw order, before BLAS sorting.
bool Geometry::recoverUV(Command& c, u32 vertices, u32 copies, u32 first, int offset, u32 dst) {
    auto& r = c.raster;
    auto a = r.alphaInput;
    if (!r.textures || !a || !a->uv || !a->uvSerial || !a->uvStride || !a->uvFormat || a->uvFormat > 4 ||
        ((a->uvStride | a->uvOffset) & 3) || !vertices || vertices % 3 || !copies ||
        (c.indexType != VK_INDEX_TYPE_UINT16 && c.indexType != VK_INDEX_TYPE_UINT32))
        return false;
    const auto count = u64(vertices) * copies;
    const auto capacity = clipOffset() / 8;
    if (dst > capacity || count > capacity - dst)
        return false;
    std::shared_lock tracker(d.mutex);
    auto ib = lookup(d.buffers, c.indices);
    auto uv = lookup(d.buffers, a->uv);
    if (!ib || !uv || uv->serial != a->uvSerial ||
        !(ib->usage & uv->usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        ib->size > d.props.limits.maxStorageBufferRange || uv->size > d.props.limits.maxStorageBufferRange ||
        c.indexOffset > ib->size)
        return false;
    const u32 stride = c.indexType == VK_INDEX_TYPE_UINT16 ? 2 : 4;
    const auto start = c.indexOffset + u64(first) * stride;
    const auto end = start + u64(vertices) * stride;
    const auto uvEnd = u64(a->uvOffset) + (a->uvFormat == 2 ? 8u : 4u);
    if (start % stride || ((end + 3) & ~u64(3)) > ib->size || uvEnd > uv->size)
        return false;
    const u32 limit = 1 + u32((uv->size - uvEnd) / a->uvStride);
    r.textures->coordinates.push_back({{c.indices, 0, ib->size},
                                       {a->uv, 0, uv->size},
                                       {u32(start), stride, offset, vertices, u32(count), dst, a->uvOffset,
                                        a->uvStride, a->uvFormat, limit}});
    return true;
}
void Geometry::uploadUV(Command& c) {
    auto& batch = c.raster.textures;
    if (!batch || batch->coordinates.empty())
        return;
    auto cb = c.handle;
    barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, compute,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    VkDescriptorBufferInfo target{scratch.buffer, 0, clipOffset()};
    if (c.trace)
        d.trace.begin(d, c, "pt-coverage-uv", std::to_string(batch->coordinates.size()));
    for (auto& job : batch->coordinates) {
        auto n = groups(job.layout.total, 128);
        coverageUV.run(cb, std::min(n, 32768u), groups(n, 32768), {job.indices, job.uv, target}, &job.layout);
    }
    if (c.trace)
        d.trace.end(d, c);
}
void Geometry::retryCoverage(Command& c) {
    auto& batch = *c.raster.textures;
    // Process in reverse order. A recovered particle sheet can replace
    // one reserved range with several, and tracing can grow a draw record.
    for (auto it = batch.pending.rbegin(); it != batch.pending.rend(); ++it) {
        const auto& job = *it;
        Command draw;
        draw.trace = c.trace;
        draw.graphics = job.graphics;
        std::copy(job.sets.begin(), job.sets.end(), draw.gfxSets.slots.begin());
        draw.vertices = job.verticesBound;
        draw.vertexOffsets = job.vertexOffsets;
        draw.indices = job.indices;
        draw.indexOffset = job.indexOffset;
        draw.indexType = job.indexType;
        auto& r = draw.raster;
        r.capture = r.masked = true;
        r.drawKey = job.key;
        r.vertexLayout = job.layout;
        r.alphaSource = job.source;
        r.hasUV = job.uv;
        r.particles = job.particles;
        r.dissolve = job.dissolve;
        r.foliage = job.foliage;
        r.strands = job.strands;
        r.leafAtZero = job.leafAtZero;
        r.alphaTest = job.alphaTest;
        r.texture = job.texture;
        r.attributeStart = job.attribute;
        r.textures = c.raster.textures;
        r.visibleMasks = c.raster.visibleMasks;
        textures.matchAlpha(draw, job.copies, job.instance);
        auto& ranges = batch.ranges[1];
        ranges[job.range].tile = 0;
        if (r.transparent) {
            ranges[job.range].empty = true;
        } else if (r.cameraFade) {
            // The feedback range is already in the cutout stream. Tile 0
            // keeps all triangles opaque, just as on an immediate match.
            batch.masked -= job.vertices / 3 * job.copies;
        } else {
            r.tile = Command::needsAttributes(r.alphaSource)
                         ? textures.makeMap(draw, job.start, job.vertices / 3 * job.copies)
                     : r.particles ? textures.findSheet(draw, job.copies, job.instance)
                                   : textures.find(draw);
            if (!r.hasUV && job.indexed && r.tile)
                r.extraUV = recoverUV(draw, job.vertices, job.copies, job.first, job.offset, job.start * 3);
            if (!r.tile || !(r.hasUV || r.extraUV)) {
                textures.missingMask(draw, true);
                c.stats.missingMasks += draw.stats.missingMasks;
                continue;
            }
            const auto tris = job.vertices / 3 * job.copies;
            batch.mapped += tris;
            batch.alpha += tris;
            if (r.tile < 2048) {
                ranges[job.range].tile = r.tile;
            } else if (r.ages.size() == job.copies &&
                       ranges.size() + batch.ranges[0].size() + job.copies <= 4096) {
                ranges.insert(ranges.begin() + job.range, job.copies - 1, TextureBatch::Range{});
                for (u32 j = 0; j < job.copies; ++j)
                    ranges[job.range + j] = {job.start + (j + 1) * (job.vertices / 3),
                                             r.tile | (u32(r.ages[j]) << 4)};
            } else {
                ranges[job.range].tile = r.tile | (127u << 4);
            }
        }
        ++batch.recovered;
        ++c.stats.recoveredMasks;
        if (job.event && job.event <= c.events.size()) {
            auto& line = c.events[job.event - 1].detail;
            auto detail = r.transparent  ? "uv=0 tile=0 empty_mask=1"
                          : r.cameraFade ? "uv=0 tile=0 camera_fade=1"
                                         : "uv=1 tile=" + std::to_string(r.tile);
            line.replace(job.text, job.length, detail + " recovered=1");
        }
    }
    batch.pending.clear();
}
bool Geometry::transientDraw(const Command::Raster& r, bool cutout, u32 vertices, u32 triangles) const {
    if (!maxTransient || !cutout)
        return false;
    // The same mesh and instance count can describe a different group
    // after visibility culling. At the wreck, samples of these two shaders
    // moved over eight metres within a refit. Rebuild them with the debris
    // while keeping the original transform feedback and alpha coverage.
    return r.particles || (vertices <= 96 && triangles <= 128) || r.vertexHash == 0xe9155f3cdd7f8825ull ||
           r.vertexHash == 0xb65fcbdf1bf5e77cull;
}
void Geometry::capture(Command& c, u32 vertices, u32 instances, u32 first, int offsetVertex,
                       u32 firstInstance, bool indexed) {
    auto& r = c.raster;
    u64 tris = u64(vertices / 3) * instances;
    if (!r.draws) {
        std::shared_lock lock(d.mutex);
        r.light = c.gfxSets.read(d, 0, 1).buffer;
        r.camera = c.gfxSets.read(d, 0, 2).buffer;
    }
    if (!r.textures)
        r.textures = std::make_shared<TextureBatch>();
    auto& batch = *r.textures;
    r.extraUV = false;
    if (r.rigid) {
        r.rigid->windPlacements.clear();
        r.rigid->instanceBlock = 0;
        r.rigid->wind.source.matrices = 0;
    }
    r.windBase = 0;
    const auto remaining = maxCutouts - r.cutoutTriangles - (r.rigid ? r.rigid->wind.queued : 0u);
    textures.matchAlpha(c, instances, firstInstance);
    // Keep the raster draw. Turning its instanced bounds into solid
    // triangles puts a closed box in front of visible tent fabric.
    // The separate black shadow blockers still belong in the scene.
    if (r.boundsOnly && indexed && vertices == 36)
        r.transparent = true;
    if (r.transparent) {
        r.tile = 0;
        ++r.draws;
        return;
    }
    bool mapped = Command::needsAttributes(r.alphaSource);
    if (mapped) {
        // This feedback variant writes UVs, per-corner control and a
        // normal together. Never bind its 36-byte stride to an 8-byte slot.
        if (!r.hasUV || !r.feedback || !tris || !textures.attributes.buffer || tris > remaining ||
            tris + batch.attributeCount > textures.attributes.size / TextureCache::mapBytes) {
            ++r.missed;
            textures.missingMask(c, false);
            return;
        }
        r.attributeStart = batch.attributeCount;
        batch.attributeCount += u32(tris);
    }
    r.tile = mapped        ? textures.makeMap(c, maxTriangles + r.cutoutTriangles, u32(tris))
             : r.particles ? textures.findSheet(c, instances, firstInstance)
                           : textures.find(c);
    bool needsMask = r.masked;
    if (r.masked)
        batch.masked += u32(tris);
    // Keep an untextured cutout out of the rigid cache while the depth
    // worker is still recording. Capture its positions once in this draw.
    const bool retry = needsMask && !r.tile && textures.enabled && tris && r.feedback &&
                       (r.hasUV || indexed) && tris <= remaining &&
                       (r.particles || r.foliage || r.alphaSource != Command::AlphaSource::None) &&
                       batch.pending.size() < 256;
    if (!mapped && !retry && indexed && r.rigid &&
        pool.collect(*this, c, vertices, instances, first, offsetVertex, firstInstance)) {
        if (r.vertexLayout.kind == VertexLayout::Heightfield)
            r.tile = r.rigid->entries.back().shape.tile;
        r.extraUV = r.rigid->entries.back().shape.tile != 0;
        if (needsMask && !r.extraUV)
            textures.missingMask(c, true, r.tile);
        if (r.extraUV) {
            batch.mapped += u32(tris);
            if (r.masked)
                batch.alpha += u32(tris);
        }
        ++r.draws;
        return;
    }
    if (!mapped && !retry && indexed && r.rigid && r.rigid->wind.source.matrices && r.masked && r.hasUV &&
        r.feedback && !r.particles && r.tile && r.tile <= 1280 && r.stone < 3 && tris <= maxCutouts) {
        auto& w = r.rigid->wind;
        if (w.jobs.empty()) {
            w.frame = d.frame.load();
            w.time = Clock::now();
        }
        // Pack newly captured clip positions and UVs from the far end of
        // the cutout buffer. The base stream and its padding grow forwards.
        if (wind.schedule(*r.rigid, u32(tris), maxTriangles + maxCutouts, maxCutouts - r.cutoutTriangles)) {
            const auto& job = w.jobs.back();
            if (job.input) {
                VkDeviceSize firstByte = VkDeviceSize(*job.input) * triangleStride;
                VkDeviceSize offsets[] = {clipOffset() + firstByte, firstByte / 2};
                VkDeviceSize sizes[] = {tris * triangleStride, tris * triangleStride / 2};
                VkBuffer buffers[] = {scratch.buffer, scratch.buffer};
                d.vk.CmdBindTransformFeedbackBuffersEXT(c.handle, 0, 2, buffers, offsets, sizes);
                d.vk.CmdBeginTransformFeedbackEXT(c.handle, 0, 0, nullptr, nullptr);
                r.recording = true;
            }
            r.windBase = job.base - maxTriangles;
            batch.mapped += u32(tris);
            batch.alpha += u32(tris);
            ++r.draws;
            return;
        }
    }
    // Transform feedback only carries clip position and UV. Do not claim
    // valid coverage for a painted mesh without vertex weights.
    const u32 originalTile = r.tile;
    if (r.stone >= 3 && !mapped)
        r.tile = 0;
    bool cutout = r.masked && tris <= remaining;
    if (r.masked && !cutout)
        c.stats.overflowTriangles += u32(tris);
    if (!tris || !r.feedback || (!cutout && tris > maxTriangles - r.triangles)) {
        ++r.missed;
        return;
    }
    const VkDeviceSize offset = VkDeviceSize(cutout ? maxTriangles + r.cutoutTriangles : r.triangles) *
                                triangleStride,
                       size = tris * triangleStride;
    if (!r.hasUV && cutout && indexed && r.tile)
        r.extraUV = recoverUV(c, vertices, instances, first, offsetVertex, u32(offset / 16));
    auto tile = (r.hasUV || r.extraUV) ? r.tile : 0u;
    if (needsMask && !retry && !(cutout && tile))
        textures.missingMask(c, cutout, originalTile);
    if (tile) {
        batch.mapped += u32(tris);
        if (cutout)
            batch.alpha += u32(tris);
    }
    if (retry)
        batch.defer(c, u32(offset / triangleStride), vertices, instances, first, offsetVertex, firstInstance,
                    indexed);
    else if (tile >= 2048) {
        auto& ages = r.ages;
        u32 firstTri = u32(offset / triangleStride);
        if (ages.size() == instances && batch.ranges[0].size() + batch.ranges[1].size() + instances <= 4096) {
            u32 step = vertices / 3;
            for (u32 j = 0; j < instances; ++j)
                batch.track(firstTri + j * step, step, cutout, tile | (ages[j] << 4));
        } else
            batch.track(firstTri, u32(tris), cutout, tile | (127u << 4));
    } else
        batch.track(u32(offset / triangleStride), u32(tris), cutout, tile);
    VkDeviceSize offsets[] = {offset, offset / 2}, sizes[] = {size, size / 2};
    if (ordered)
        offsets[0] += clipOffset();
    VkBuffer buffers[] = {ordered ? scratch.buffer : stream.buffer, scratch.buffer};
    if (mapped) {
        buffers[1] = textures.attributes.buffer;
        offsets[1] = VkDeviceSize(r.attributeStart) * TextureCache::mapBytes;
        sizes[1] = tris * TextureCache::mapBytes;
    }
    d.vk.CmdBindTransformFeedbackBuffersEXT(c.handle, 0, r.hasUV ? 2u : 1u, buffers, offsets, sizes);
    d.vk.CmdBeginTransformFeedbackEXT(c.handle, 0, 0, nullptr, nullptr);
    u32 allocated = u32(tris);
    const bool animated = transientDraw(r, cutout, vertices, allocated);
    if (!animated &&
        ((r.particles && vertices == 96) || (ordered && cutout && vertices <= 96 && allocated < 128))) {
        // These animated debris instances shrink to singular matrices.
        // Capture their transformed triangles in a stable span so spawning
        // or retiring a particle cannot shift the rest of the scene.
        u32 padded = r.particles ? groups(allocated, 4096) * 4096 : 128;
        u32 space = cutout ? remaining : maxTriangles - r.triangles;
        if (padded <= space && padded != allocated) {
            r.padding.push_back({offset + size, VkDeviceSize(padded - allocated) * triangleStride});
            allocated = padded;
        }
    }
    if (ordered) {
        auto start = u32(offset / triangleStride);
        auto& dst = batch.input[cutout];
        const bool transient = animated || (cutout && vertices <= 96 && allocated == 128);
        if (!transient && r.rigid && r.rigid->windPlacements.size() == instances && allocated == tris &&
            instances <= 4096 && dst.size() + instances <= 4096) {
            u32 step = vertices / 3;
            for (u32 j = 0; j < instances; j++)
                dst.push_back({start + j * step, step, step, vertices, first, firstInstance + j, r.drawKey,
                               false, r.rigid->windPlacements[j], r.vertexHash});
        } else {
            dst.push_back({start, u32(tris), allocated, vertices, first, firstInstance, r.drawKey, transient,
                           !transient && r.rigid ? r.rigid->instanceBlock : 0, r.vertexHash});
        }
    }
    if (cutout)
        r.cutoutTriangles += allocated;
    else
        r.triangles += allocated;
    ++r.draws;
    // XFB expands indices into a nonindexed stream. Ring-buffer addresses
    // change on every pose update, but do not change triangle ownership.
    // Rebuild if a draw changes the offsets of subsequent primitives.
    auto key = (u64(vertices) << 32) ^ (u64(allocated) << 1) ^ u64(cutout);
    r.signature = (r.signature ^ key ^ (u64(first) * 0x94d049bb133111ebull)) * 1099511628211ull;
    r.recording = true;
}
void Geometry::finish(Command& c) {
    if (c.raster.recording) {
        d.vk.CmdEndTransformFeedbackEXT(c.handle, 0, 0, nullptr, nullptr);
        c.raster.recording = false;
    }
}
void Geometry::build(Command& c) {
    auto cb = c.handle;
    auto& r = c.raster;
    auto frame = d.frame.load();
    if ((!r.triangles && !r.cutoutTriangles &&
         (!r.rigid || (r.rigid->entries.empty() && r.rigid->wind.jobs.empty()))) ||
        !r.light.buffer || !r.camera.buffer || r.light.range < 160 || r.camera.range < 224) {
        if (!ready.load() || frame % 240 == 0)
            log("cannot build scene tris=%u draws=%u missed=%u uniform ranges=%llu/%llu", r.triangles,
                r.draws, r.missed, id(r.light.range), id(r.camera.range));
        return;
    }
    c.stats.missed += r.missed;
    bool timing = d.trace.timeStages();
    if (timing)
        d.trace.stamp(d, c, GpuPass::Geometry, true);
    if (r.textures && !r.textures->pending.empty())
        retryCoverage(c);
    textures.upload(c);
    uploadUV(c);
    const u32 roundedOpaque = std::max(batch, groups(r.triangles, batch) * batch);
    const u32 roundedMasked = groups(r.cutoutTriangles, batch) * batch;
    u32 primitives = roundedOpaque, cutouts = roundedMasked;
    const auto windWrites = r.rigid ? r.rigid->wind.queued : 0u;
    const bool separate = ordered && r.textures &&
                          (!r.textures->input[0].empty() || !r.textures->input[1].empty() || windWrites);
    bool sort = separate;
    // The sorted tail occupies the same stream and uses its original UV
    // addressing. Only the stable prefix participates in refit and monitoring.
    // If the transient budget overflows, keep the full contents in the main BLAS.
    bool split = false;
    transientTriangles = 0;
    const auto transientBudget = std::min(transientLimit, maxTransient);
    const auto opaqueBudget = std::min(splitLimit, maxNewOpaque);
    if (sort && transientBudget) {
        u32 tail = 0;
        for (auto& draw : r.textures->input[1])
            if (draw.transient)
                tail += draw.allocated;
        if (tail <= transientBudget && tail <= r.cutoutTriangles) {
            transientTriangles = tail;
            cutouts = r.cutoutTriangles - tail;
            split = true;
        }
    }
    // A dense moving crowd can invalidate the much larger canopy BLAS
    // every few frames. Keep the opaque part in a separately built range.
    bool ownOpaque = splitOpaque && split && cutouts && r.triangles && r.triangles <= opaqueBudget;
    if (ownOpaque) {
        primitives = 0;
        for (auto& draw : r.textures->input[0])
            draw.transient = true;
    }
    auto signature = sort ? r.textures->order() : r.signature;
    // Loading a material can bring in new skinned vertices with the
    // same index counts. Refresh the tree when coverage has recovered.
    if (c.stats.missingMasks)
        signature ^= 0x5d4ec94e68a17bb6ull;
    const bool displaced = monitor.displaced(lastPrimitives + lastCutouts);
    layout.observeMotion(displaced || !monitor.enabled);
    c.stats.cameraTriangles = r.triangles + r.cutoutTriangles;
    c.stats.opaqueTriangles = r.triangles;
    c.stats.maskedTriangles = r.cutoutTriangles;
    if (r.rigid) {
        c.stats.maskedTriangles += r.rigid->wind.triangles;
        c.stats.cameraTriangles += r.rigid->wind.triangles;
    }
    layout.failure = RebuildCause::Layout;
    if (displaced) {
        c.stats.moved = monitor.latest.moved;
        c.stats.distant = monitor.latest.distant;
        c.stats.activated = monitor.latest.activated;
        c.stats.retired = monitor.latest.retired;
    }
    bool refit =
        age < 180 && cutouts == lastCutouts && primitives == lastPrimitives && lastSignature == signature;
    bool changed = false;
    layout.entered[0] = layout.entered[1] = layout.hidden = 0;
    // Keep the full build as reference for a short run of changing views.
    // Never refit a different primitive count or a different geometry class.
    if (!refit && !displaced && split && (ownOpaque == (lastPrimitives == 0)) && opaqueBudget &&
        !c.stats.missingMasks && age < 180 && changedFrames < refreshLimit &&
        lastCutouts <= maxCutouts - transientTriangles &&
        layout.fit(*r.textures, lastPrimitives, lastCutouts,
                   std::min(opaqueBudget, maxTriangles - lastPrimitives),
                   std::min(transientBudget, maxCutouts - lastCutouts) - transientTriangles)) {
        signature = lastSignature;
        primitives = lastPrimitives;
        cutouts = lastCutouts;
        refit = changed = true;
    }
    std::vector<TextureBatch::Interval> table;
    if (r.textures && (separate || r.textures->mapped || r.textures->recovered || c.trace)) {
        table = r.textures->intervals(maxTriangles, sort);
        if (table.size() > ranges.size / sizeof(table[0]) - wind.size) {
            // Pathological draw counts retain the original contiguous
            // order. No partial permutation may leave old triangles live.
            sort = refit = changed = split = ownOpaque = false;
            layout.failure = RebuildCause::Intervals;
            table = r.textures->intervals(maxTriangles, false);
            signature = r.signature;
            primitives = roundedOpaque;
            cutouts = roundedMasked;
            layout.entered[0] = layout.entered[1] = layout.hidden = transientTriangles = 0;
            if (table.size() > ranges.size / sizeof(table[0]) - wind.size)
                table.clear();
        }
    }
    if (displaced) {
        if (c.trace || !monitor.lastReport || frame >= monitor.lastReport + 120) {
            monitor.lastReport = frame + 1;
            log("geometry displacement frame=%llu age=%u moved=%u distant=%u active=+%u/-%u", id(frame), age,
                monitor.latest.moved, monitor.latest.distant, monitor.latest.activated,
                monitor.latest.retired);
        }
        refit = false;
        ++c.stats.displacements;
    }
    if (!refit) {
        c.stats.rebuildCause = (!lastPrimitives && !lastCutouts)           ? RebuildCause::Initial
                               : displaced                                 ? RebuildCause::Displacement
                               : age >= 180                                ? RebuildCause::Age
                               : c.stats.missingMasks                      ? RebuildCause::Mask
                               : layout.failure == RebuildCause::Intervals ? RebuildCause::Intervals
                               : changedFrames >= refreshLimit             ? RebuildCause::Refresh
                               : split && lastCutouts > maxCutouts - transientTriangles
                                   ? RebuildCause::MaskedSpace
                                   : layout.failure;
    }
    changedFrames = changed ? changedFrames + 1 : 0;
    if (!refit)
        layout.remember(split && maxNewOpaque && !c.stats.missingMasks ? r.textures.get() : nullptr);
    r.signature = signature;
    if (ownOpaque)
        layout.entered[0] = r.triangles;
    const u32 newMasked = layout.entered[1] + transientTriangles, extra = layout.entered[0];
    const u32 totalOpaque = primitives + extra, totalMasked = cutouts + newMasked;
    c.stats.entered += extra + layout.entered[1];
    c.stats.hidden += layout.hidden;
    c.stats.enteredOpaque += extra;
    auto check = monitor.prepare(refit);
    if (check && monitor.traceSlots) {
        if (sort)
            monitor.describe(*r.textures, maxTriangles, primitives, cutouts, check);
        else if (check == 1)
            monitor.reference.reset();
        else
            monitor.current.clear();
    }
    if (c.trace) {
        auto info = std::to_string(r.triangles) + " ordered=" + std::to_string(sort) +
                    " intervals=" + std::to_string(table.size()) +
                    " transient=" + std::to_string(transientTriangles) + " entered=" + std::to_string(extra) +
                    ":" + std::to_string(layout.entered[1]) + " hidden=" + std::to_string(layout.hidden);
        if (r.textures && r.textures->recovered)
            info += " recovered=" + std::to_string(r.textures->recovered);
        if (sort) {
            // Diagnostics must map a hit back through the same permutation.
            info += " order=";
            for (u32 alpha = 0; alpha < 2; ++alpha) {
                if (alpha)
                    info += '|';
                bool comma = false;
                for (auto& draw : r.textures->input[alpha]) {
                    if (comma)
                        info += ',';
                    if (draw.count)
                        info += std::to_string(draw.first - (alpha ? maxTriangles : 0));
                    else
                        info += "-" + std::to_string(draw.allocated);
                    comma = true;
                }
            }
        }
        d.trace.begin(d, c, "pt-unpack", std::move(info));
    }
    if (!sort && !r.padding.empty()) {
        barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        for (auto span : r.padding)
            d.vk.CmdFillBuffer(cb, separate ? scratch.buffer : stream.buffer,
                               span.offset + (separate ? clipOffset() : 0), span.bytes, 0);
    }
    // Append the wind jobs in their own index space. Each interval maps
    // consecutive unpack threads to independent input and output offsets.
    u32 mainIntervals = u32(table.size());
    if (windWrites) {
        u32 t = 0;
        for (const auto& job : r.rigid->wind.jobs)
            if (job.input) {
                table.push_back({t + job.count, job.tile, *job.input - t, job.base - t});
                t += job.count;
            }
    }
    if (r.rigid && r.rigid->cutRead) {
        // The atlas is shared across submissions. Finish all previous
        // readers before replacing the three camera cutaway vectors.
        barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        const auto& planes = r.rigid->cutPlanes;
        d.vk.CmdUpdateBuffer(cb, textures.atlas.buffer, TextureCache::cutawayOffset(), sizeof(planes),
                             planes.data());
    }
    if (check == 2 || !table.empty()) {
        barrier(d, cb, compute | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        if (check == 2)
            d.vk.CmdFillBuffer(cb, monitor.anchors.buffer, 0, monitor.result.size, 0);
        constexpr size_t chunk = 65536 / sizeof(TextureBatch::Interval);
        for (size_t i = 0; i < table.size(); i += chunk)
            d.vk.CmdUpdateBuffer(cb, ranges.buffer, i * sizeof(table[0]),
                                 std::min(chunk, table.size() - i) * sizeof(table[0]), table.data() + i);
    }
    barrier(d, cb, compute | xfb | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | writeXfb | VK_ACCESS_TRANSFER_WRITE_BIT, compute,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    u32 push[12] = {changed ? totalOpaque : r.triangles,
                    totalOpaque,
                    changed ? totalMasked : r.cutoutTriangles,
                    totalMasked,
                    maxTriangles,
                    mainIntervals,
                    check && monitor.sampleStride == 8 ? check | 4u : check,
                    maxTriangles + cutouts,
                    primitives,
                    monitor.traceSlots,
                    windWrites,
                    u32(table.size())};
    const u32 n = groups(totalOpaque + totalMasked + windWrites, 128);
    VkDescriptorBufferInfo uv{scratch.buffer, 0, clipOffset()};
    VkDescriptorBufferInfo clip{separate ? scratch.buffer : stream.buffer, separate ? clipOffset() : 0,
                                clipOffset() * 2};
    if (r.textures && !r.textures->maps.empty())
        textures.bakeMaps(c, uv, clip);
    unpack.run(cb, std::min(32768u, n), groups(n, 32768),
               {stream, r.light, r.camera, uv, ranges, clip, monitor.anchors}, push);
    if (check == 2)
        monitor.record(cb);
    if (c.trace)
        d.trace.end(d, c);
    // All UV reads must finish before the first mesh or scene build can
    // overwrite the shared range. Include both real and synthetic inputs.
    barrier(d, cb, compute | xfb | VK_PIPELINE_STAGE_TRANSFER_BIT, writeXfb | VK_ACCESS_TRANSFER_WRITE_BIT,
            buildStage, readAS | writeAS);
    pool.assemble(*this, c, newMasked ? maxTriangles + cutouts : 0,
                  extra ? std::optional{primitives} : std::nullopt);
    c.stats.missed += pool.firstMiss;
    if (c.trace)
        d.trace.begin(d, c, refit ? "pt-refit" : "pt-build",
                      std::to_string(primitives) + " newMasked=" + std::to_string(newMasked) +
                          " newOpaque=" + std::to_string(extra));
    auto mask = static_cast<VkDeviceAddress>(d.scratchAlignment) - 1;
    auto temp = (scratch.address + mask) & ~mask;
    barrier(d, cb, compute | buildStage, VK_ACCESS_SHADER_WRITE_BIT | writeAS, buildStage,
            readAS | writeAS | VK_ACCESS_SHADER_READ_BIT);
    // The main, animated and newly visible geometry are independent. Give
    // each an aligned, disjoint scratch range from the now-dead feedback
    // buffers. Reuse a range only after its build has completed.
    Build primary(Build::Scene, stream.address, primitives, cutouts, maxTriangles);
    Build masked(Build::Transient, stream.address + u64(maxTriangles + cutouts) * triangleStride, newMasked);
    Build opaque(Build::NewOpaque, stream.address + u64(primitives) * triangleStride, extra);
    VkAccelerationStructureBuildGeometryInfoKHR infos[3 + WindPool::maxSlots];
    const VkAccelerationStructureBuildRangeInfoKHR* buildRanges[3 + WindPool::maxSlots];
    u32 pending = 0;
    auto cursor = temp;
    bottomCommands = 0;
    auto submit = [&]() {
        d.vk.CmdBuildAccelerationStructuresKHR(cb, pending, infos, buildRanges);
        barrier(d, cb, buildStage, writeAS, buildStage, readAS | writeAS | VK_ACCESS_SHADER_READ_BIT);
        pending = 0;
        cursor = temp;
        ++bottomCommands;
    };
    auto append = [&](Build& build, Acceleration& output, VkDeviceSize bytes, bool update = false) {
        if (pending && (!batchBuilds || cursor + bytes > scratch.address + scratch.size))
            submit();
        build.bind(output, cursor, update);
        infos[pending] = build.info;
        buildRanges[pending++] = build.ranges;
        cursor = (cursor + bytes + mask) & ~mask;
    };
    append(primary, bottom, refit ? sceneUpdateBytes : sceneBuildBytes, refit);
    if (newMasked)
        append(masked, transient, maskedBuildBytes);
    if (extra)
        append(opaque, newOpaque, opaqueBuildBytes);
    // Each Build owns the geometry and range arrays pointed to by the
    // pending Vulkan commands. Never move a builder before its submission.
    std::vector<Build> grass;
    if (r.rigid && !r.rigid->wind.jobs.empty()) {
        const auto& w = r.rigid->wind;
        grass.reserve(w.jobs.size());
        for (const auto& job : w.jobs) {
            if (!job.input)
                continue;
            auto& slot = wind.slots[job.slot];
            auto& b =
                grass.emplace_back(Build::Wind, stream.address + u64(job.base) * triangleStride, job.count);
            append(b, *slot.tree, job.refit ? slot.updateBytes : slot.buildBytes, job.refit);
        }
    }
    submit();
    if (r.rigid && !r.rigid->wind.jobs.empty()) {
        const auto& w = r.rigid->wind;
        wind.recorded(w);
        if (c.trace || frame % 240 == 0)
            log("wind frame=%llu jobs=%u triangles=%u captured=%u", id(frame), u32(w.jobs.size()),
                w.triangles, w.queued);
    }
    c.stats.transientTriangles += transientTriangles;
    if (c.trace) {
        d.trace.end(d, c);
        d.trace.begin(d, c, "pt-tlas",
                      std::to_string(pool.instances.size()) +
                          " bottomCommands=" + std::to_string(bottomCommands) +
                          " camera=" + std::to_string(pool.instances.size() - pool.offscreen) +
                          " hidden=" + std::to_string(pool.offscreen));
    }
    Build(Build::Instances, instance.address, u32(pool.instances.size())).record(d, cb, top, temp);
    barrier(d, cb, buildStage, writeAS, compute, readAS);
    if (c.trace)
        d.trace.end(d, c);
    restoreCompute(d, c);
    if (!ready.load() || frame % 240 == 0 || c.trace)
        log("geometry frame=%llu %ux%u draws=%u missed=%u triangles=%u cutouts=%u refit=%u", id(frame),
            r.width, r.height, r.draws, r.missed, r.triangles + r.cutoutTriangles, r.cutoutTriangles, refit);
    if (timing)
        d.trace.stamp(d, c, GpuPass::Geometry, false);
    if (refit)
        ++c.stats.refits;
    else
        ++c.stats.rebuilds;
    age = refit ? age + 1 : 0;
    lastCutouts = cutouts;
    lastPrimitives = primitives;
    lastSignature = r.signature;
    ready.store(frame + 1);
}
} // namespace pt
