// Exercise the mod's shaders and BVH on an analytic scene without BG3 or NGX.
#include "layer.hpp"
#include "ngx.hpp"
#include "render.hpp"
#include "upload.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <thread>
using namespace pt;

namespace {
void require(bool ok, const char* why) {
    if (!ok)
        throw std::runtime_error(why);
}
void checkRRPresets() {
    using namespace pt::ngx;
    require(rrRequest(nullptr).value == NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F,
            "RR should default to the second-generation transformer");
    for (auto k : {"K", "11", "6foo", "-1", "unknown"}) {
        auto request = rrRequest(k);
        require(!request.valid && request.value == NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F,
                "Invalid or SR-only preset passed through to RR");
    }
    require(rrRequest("0").value == NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default &&
                rrRequest("d").value == rrRequest("4").value && rrRequest("D").value == 4 &&
                rrRequest("E").value == rrRequest("5").value && rrRequest("e").value == 5 &&
                rrRequest("F").valid && rrRequest("6").valid && rrRequest("f").value == 6,
            "RR preset override ignored");
    auto checkHint = [](int quality, const char* expected) {
        auto key = rrHint(quality);
        require(key && std::string_view(key) == expected, "Wrong RR key for selected quality mode");
    };
    checkHint(NVSDK_NGX_PerfQuality_Value_DLAA,
              NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA);
    checkHint(NVSDK_NGX_PerfQuality_Value_MaxQuality,
              NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality);
    checkHint(NVSDK_NGX_PerfQuality_Value_Balanced,
              NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced);
    checkHint(NVSDK_NGX_PerfQuality_Value_MaxPerf,
              NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance);
    checkHint(NVSDK_NGX_PerfQuality_Value_UltraPerformance,
              NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance);
    checkHint(NVSDK_NGX_PerfQuality_Value_UltraQuality,
              NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraQuality);
    require(!rrHint(-1), "Unknown quality should not set a preset");
}
std::atomic<int> errors{};
int forwardedClears{};
void VKAPI_CALL beginExpectedPass(VkCommandBuffer, const VkRenderPassBeginInfo* begin,
                                  VkSubpassContents contents) {
    require(contents == VK_SUBPASS_CONTENTS_INLINE && begin->clearValueCount == 1 &&
                begin->pClearValues[0].color.float32[0] == 0.75f,
            "delayed pass lost its original clear");
    ++forwardedClears;
}
// A failed signature must restore both the ordering and the dynamic offsets
// of every skipped dispatch, even if a different pipeline is active now.
void checkClusterReplay() {
    struct Record {
        VkPipeline pipeline{};
        u32 offset{};
        std::vector<std::array<uintptr_t, 3>> calls;
    } record;
    auto d = std::make_unique<Device>();
    d->vk.CmdBindPipeline = [](VkCommandBuffer cb, VkPipelineBindPoint, VkPipeline pipeline) {
        reinterpret_cast<Record*>(cb)->pipeline = pipeline;
    };
    d->vk.CmdBindDescriptorSets = [](VkCommandBuffer cb, VkPipelineBindPoint, VkPipelineLayout, u32, u32,
                                     const VkDescriptorSet*, u32 n, const u32* offsets) {
        require(n == 1, "cluster replay lost dynamic offsets");
        reinterpret_cast<Record*>(cb)->offset = *offsets;
    };
    d->vk.CmdDispatchIndirect = [](VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset) {
        auto& r = *reinterpret_cast<Record*>(cb);
        require(buffer == reinterpret_cast<VkBuffer>(uintptr_t(19)),
                "cluster replay used the wrong argument buffer");
        r.calls.push_back({uintptr_t(r.pipeline), r.offset, uintptr_t(offset)});
    };
    auto renderer = std::make_unique<Renderer>(*d);
    renderer->raw = false;
    renderer->mode = 8;
    renderer->geo.ready = 1;
    Command c{};
    c.program = Program::Cluster;
    c.handle = reinterpret_cast<VkCommandBuffer>(&record);
    auto bind = [&](uintptr_t id) {
        c.compute = reinterpret_cast<VkPipeline>(id);
        auto& slot = c.csSets.slots[0];
        slot.handle = reinterpret_cast<VkDescriptorSet>(id);
        slot.layout = reinterpret_cast<VkPipelineLayout>(id);
        slot.offsets = {u32(id * 256)};
    };
    auto arguments = reinterpret_cast<VkBuffer>(uintptr_t(19));
    bind(1);
    require(renderer->dispatch(c, true, 0, arguments), "cluster 0 not postponed");
    bind(2);
    require(renderer->dispatch(c, true, 12, arguments), "cluster 1 not postponed");
    bind(3);
    require(!renderer->dispatch(c, true, 24, arguments), "invalid G-buffer accepted");
    c.flushCluster(*d);
    require(record.calls == decltype(record.calls){{1, 256, 0}, {2, 512, 12}} && c.stats.stock == 2 &&
                !c.deferred && uintptr_t(record.pipeline) == 3 && record.offset == 768 &&
                c.compute == record.pipeline,
            "cluster replay changed the caller or order");
    bind(4);
    require(renderer->dispatch(c, true, 0, arguments), "second cluster 0 not postponed");
    bind(5);
    require(!renderer->dispatch(c, true, 12, reinterpret_cast<VkBuffer>(uintptr_t(20))) && !c.deferred &&
                c.stats.stock == 3 && record.calls.back() == std::array<uintptr_t, 3>{4, 1024, 0} &&
                record.offset == 1280,
            "different indirect buffer did not interrupt the sequence");
}
void checkDeviceFailures() {
    Device d;
    auto forward = [&](VkResult result) {
        require(d.checked("Test", result) == result, "driver result changed");
    };
    for (auto result : {VK_SUCCESS, VK_TIMEOUT, VK_NOT_READY, VK_SUBOPTIMAL_KHR, VK_ERROR_OUT_OF_DATE_KHR})
        forward(result);
    require(d.failure == VK_SUCCESS, "normal fence or swapchain status reported as failure");
    forward(VK_ERROR_OUT_OF_DEVICE_MEMORY);
    forward(VK_ERROR_UNKNOWN);
    require(d.failure == VK_ERROR_OUT_OF_DEVICE_MEMORY, "first device failure overwritten");
    forward(VK_ERROR_DEVICE_LOST);
    forward(VK_ERROR_OUT_OF_DEVICE_MEMORY);
    require(d.failure == VK_ERROR_DEVICE_LOST, "device loss concealed by a different failure");
}
void checkPacing() {
    using namespace std::chrono_literals;
    FramePacer p;
    const auto now = Clock::time_point{} + 1s;
    require(p.advance(now, 100) == now, "pacing start");
    require(p.advance(now + 2ms, 100) == now + 10ms, "early frame");
    require(p.advance(now + 21ms, 100) == now + 21ms, "slightly late frame");
    require(p.advance(now + 25ms, 100) == now + 30ms, "cadence recovery");
    require(p.advance(now + 120ms, 100) == now + 120ms, "missed deadline");
    require(p.advance(now + 123ms, 100) == now + 130ms, "no catch-up burst");
    require(p.advance(now + 132ms, 60) == now + 132ms, "changed pace");
    require(p.advance(now + 133ms, 0) == now + 133ms, "uncapped");
}
void checkTriangleOrder() {
    // A masked draw has a distinct atlas slot per age and is followed
    // by an uninitialised tail. The next draw begins with the same tile.
    TextureBatch batch{};
    batch.input[1] = {{256, 2, 4, 3, 0, 7, 23}, {260, 6, 6, 18, 8, 0, 24}};
    batch.track(256, 1, true, 2112);
    batch.track(257, 1, true, 2128);
    batch.track(260, 6, true, 2128);
    batch.input[0] = {{0, 2, 2, 6, 6, 0, 1}, {2, 2, 2, 6, 3, 0, 2}};
    batch.track(0, 2, false, 1);
    batch.track(2, 2, false, 2);
    u64 key{};
    key = batch.order();
    auto intervals = batch.intervals(256, true);
    require(intervals.size() == 5, "compressed material range after reordering");
    auto check = [&](u32 i, u32 start, u32 count, u32 allocated, u32 source, u32 tile) {
        auto& span = intervals[i];
        require(span.end == start + allocated && span.validEnd == start + count &&
                    span.shift + start == source && span.tile == tile,
                "incorrect clip or material remap");
    };
    check(0, 0, 2, 2, 2, 2);
    check(1, 2, 2, 2, 0, 1);
    check(2, 256, 6, 6, 260, 2128);
    check(3, 262, 1, 1, 256, 2112);
    check(4, 263, 1, 3, 257, 2128);
    auto previous = key;
    batch.input[1][1].mesh++;
    batch.input[1][1].instance++;
    key = batch.order();
    require(previous == key, "vertex ring change required a rebuild");
    batch.input[1][0].index++;
    key = batch.order();
    require(previous != key, "new mesh incorrectly reused a topology key");

    previous = key;
    batch.input[1].push_back({266, 60, 128, 60, 9, 0, 25, true});
    batch.track(266, 60, true, 3);
    key = batch.order();
    intervals = batch.intervals(256, true);
    require(previous == key && intervals.size() == 6, "transient draw forced a rebuild");
    check(2, 256, 6, 6, 260, 2128);
    check(5, 266, 60, 128, 266, 3);
    std::swap(batch.input[1][0], batch.input[1][2]);
    batch.input[1][0].count = 40;
    key = batch.order();
    intervals = batch.intervals(256, true);
    require(previous == key && intervals.size() == 6, "resizing debris changed topology");
    check(5, 266, 40, 128, 266, 3);
}
void checkWindInputs() {
    VkVertexInputBindingDescription bindings[] = {{0, 20, VK_VERTEX_INPUT_RATE_VERTEX},
                                                  {1, 64, VK_VERTEX_INPUT_RATE_INSTANCE}};
    VkVertexInputAttributeDescription attributes[] = {
        {0, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0},  {1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
        {2, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 32}, {3, 0, VK_FORMAT_R8G8B8A8_UNORM, 16},
        {4, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},     {5, 0, VK_FORMAT_R16G16_SFLOAT, 12}};
    VkPipelineVertexInputStateCreateInfo inputs{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    inputs.vertexAttributeDescriptionCount = 6;
    inputs.pVertexAttributeDescriptions = attributes;
    inputs.vertexBindingDescriptionCount = 2;
    inputs.pVertexBindingDescriptions = bindings;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pVertexInputState = &inputs;
    ci.pInputAssemblyState = &ia;
    {
        auto shifted = std::to_array(attributes);
        for (u32 j = 0; j < 3; ++j)
            shifted[j].location = j + 2;
        shifted[3].location = 0;
        shifted[4].location = 5;
        shifted[5].location = 6;
        inputs.pVertexAttributeDescriptions = shifted.data();
        auto park = rigidLayout(ci, 0xad3771861f557175ull);
        require(park.wind && park.kind == VertexLayout::Instances && park.matrices == 1 &&
                    park.position == 0 && park.uvFormat == 1 && park.uvOffset == 12,
                "park canopy with two leading controls");
        inputs.pVertexAttributeDescriptions = attributes;
    }
    for (auto v : {0x76a60d2af7639975ull, 0xd2bca007e448fd15ull}) {
        auto layout = rigidLayout(ci, v);
        require(layout.kind == VertexLayout::Instances && layout.wind && layout.matrices == 1 &&
                    layout.matrixStride == 64 && layout.position == 0 && layout.uv == 0 &&
                    layout.uvOffset == 12 && layout.uvFormat == 1,
                "canopy variant layout");
    }
    for (u32 j = 0; j < 3; ++j)
        attributes[j].location = j + 1;
    attributes[3].location = 0;
    for (auto hash : {0x5baf143898c38983ull, 0x30814b14e2ea52ccull}) {
        auto secondary = rigidLayout(ci, hash);
        require(secondary.kind == VertexLayout::Instances && secondary.wind && secondary.matrices == 1 &&
                    secondary.matrixOffset == 0 && secondary.uvFormat == 1,
                "wind rows after controls");
    }
    for (u32 j = 0; j < 3; ++j)
        attributes[j].location = j;
    attributes[4] = {3, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
    attributes[3] = {4, 0, VK_FORMAT_R16G16_SFLOAT, 12};
    auto canopy = rigidLayout(ci, 0xdeaaf31a7763ea34ull);
    require(canopy.kind == VertexLayout::Translated && canopy.parameter == 32 && canopy.wind &&
                canopy.position == 0 && canopy.uvFormat == 1,
            "translated canopy layout");
    attributes[4].location = 0;
    for (u32 j = 0; j < 3; ++j)
        attributes[j].location = j + 1;
    for (auto hash : {0xbf0b6a66c1eb5996ull, 0xb9828e8c8eb37760ull}) {
        auto model = rigidLayout(ci, hash);
        require(model.kind == VertexLayout::Uniform && model.position == 0 && model.parameter == 96,
                "park model pose offset");
    }
    {
        auto shifted = std::to_array(attributes);
        inputs.pVertexAttributeDescriptions = shifted.data();
        shifted[0] = {1, 0, VK_FORMAT_R16G16_SFLOAT, 12};
        auto pose = rigidLayout(ci, 0xb6ebea9480b60052ull);
        require(pose.kind == VertexLayout::Uniform && pose.parameter == 76 && pose.uvFormat == 1 &&
                    pose.uvOffset == 12,
                "model with one vec3 before the pose index");
        std::swap(shifted[0].location, shifted[1].location);
        pose = rigidLayout(ci, 0xd58f7ae6d35ec673ull);
        require(pose.kind == VertexLayout::Uniform && pose.parameter == 96 && pose.uvFormat == 1 &&
                    pose.uvOffset == 12,
                "model UV after the first control");
        inputs.pVertexAttributeDescriptions = attributes;
    }
    for (auto hash :
         {0x197944778e748b70ull, 0xd94e0511dec7a414ull, 0xac2a7657ea925ae7ull, 0xca9b042801992b90ull,
          0xc9e08d36ad4f47c7ull, 0xd88329a434535551ull, 0x458232c0d48f6238ull}) {
        attributes[3].location =
            hash == 0x197944778e748b70ull || hash == 0xca9b042801992b90ull || hash == 0xc9e08d36ad4f47c7ull
                ? 4u
                : 5u;
        auto willow = rigidLayout(ci, hash);
        require(willow.wind && willow.kind == VertexLayout::Instances && willow.position == 0 &&
                    willow.matrices == 1 && willow.uvFormat == 1,
                "instanced animated coverage with varying UV location");
    }
    attributes[3].location = 4;
    for (auto hash :
         {0x488ce6c59a1d5d21ull, 0x78e96a7fd7d168eaull, 0xc7ad2ab8b9094cbaull, 0xe223421de8f3782eull}) {
        auto fixed = rigidLayout(ci, hash);
        auto translated = rigidLayout(ci, 0xce60e6d2b3982244ull);
        require(fixed.kind == VertexLayout::Instances && translated.kind == VertexLayout::Translated &&
                    !fixed.wind && !translated.wind && translated.parameter == 32 && fixed.matrices == 1 &&
                    translated.matrices == 1 && fixed.uvFormat == 1 && translated.uvFormat == 1,
                "affine forest instance layouts");
    }
    for (u32 j = 0; j < 3; ++j)
        attributes[j].location = j;
    for (const auto& [hash, loc] : std::initializer_list<std::pair<Hash, u32>>{{0x3e54034ae387c1beull, 1},
                                                                               {0x86b9c014b70c9933ull, 0},
                                                                               {0xbecdc841cfd765b0ull, 0},
                                                                               {0xe51face876745eb8ull, 0},
                                                                               {0x708b43b8c34a0052ull, 0},
                                                                               {0x6b4269b7cdfb7a97ull, 2}}) {
        attributes[loc].location = 3;
        attributes[4].location = loc;
        auto deformed = rigidLayout(ci, hash);
        require(deformed.kind == VertexLayout::Deformed && deformed.position == 0 && deformed.stride == 20 &&
                    !deformed.wind,
                "deformed pose position");
        attributes[loc].location = loc;
    }
    attributes[3].location = 3;
    attributes[4].location = 4;
    attributes[2].offset = 48;
    require(rigidLayout(ci, 0x76a60d2af7639975ull).kind == VertexLayout::Dynamic,
            "discontiguous canopy transform");
}
void checkWindOrder() {
    auto view = [](u64 first, u64 second) {
        TextureBatch t;
        // Two similarly sized plants and a large unchanged background.
        t.input[1] = {{0, 4, 4, 12, 0, 0, 4, false, first},
                      {4, 4, 4, 12, 0, 1, 4, false, second},
                      {8, 64, 64, 192, 0, 0, 7}};
        t.track(0, 4, true, 2);
        t.track(4, 4, true, 3);
        t.track(8, 64, true, 7);
        return t;
    };
    auto base = view(17, 21), reverse = view(21, 17), replace = view(21, 29);
    auto signature = base.order();
    require(reverse.order() == signature && reverse.input[1][1].first == 4, "wind instance reorder");
    require(replace.order() != signature, "equal-sized canopy incorrectly refitted");
    FeedbackLayout layout;
    layout.remember(&base);
    require(layout.changePermille() == 125, "stable geometry refit budget");
    layout.observeMotion(true);
    for (u32 j = 0; j < FeedbackLayout::recoveryFrames - 1; ++j)
        layout.observeMotion(false);
    require(layout.changePermille() == 10 && !layout.fit(replace, 0, 72, 0, 4),
            "displaced view refit budget");
    layout.observeMotion(false);
    auto recovered = view(21, 29);
    recovered.order();
    require(layout.changePermille() == 125 && layout.fit(recovered, 0, 72, 0, 4), "refit budget recovery");
    layout.changeLimit = 25;
    require(!layout.fit(replace, 0, 72, 0, 4) && layout.failure == RebuildCause::Visibility,
            "large visibility change accepted for update");
    layout.changeLimit = 250;
    layout.observeMotion(true);
    require(layout.changePermille() == 250, "explicit refit budget ignored");
    require(layout.fit(replace, 0, 72, 0, 4) && layout.hidden == 4 && layout.entered[1] == 4,
            "wind draw range replacement");
    auto spans = replace.intervals(0, true);
    require(spans.size() == 4 && spans[1].tile == ~0u && spans[2].tile == 2 && spans[2].shift + 68 == 0 &&
                spans[3].tile == 3 && spans[3].shift + 72 == 4,
            "wind opacity did not follow transform feedback");
}
void checkVisibilityBudget() {
    // Replace part of either geometry class while leaving the other,
    // much larger class unchanged. The two classes share a single BLAS.
    constexpr u32 large = 1048576;
    for (u32 k : {0u, 1u}) {
        auto view = [k](u32 small, u32 change, u32 index) {
            TextureBatch batch;
            batch.input[1 - k].push_back({0, large, large, 3 * large, 0, 0, 1});
            u32 rest = small - change;
            batch.input[k].push_back({0, rest, rest, 3 * rest, 0, 0, 2});
            batch.input[k].push_back({rest, change, change, 3 * change, index, 0, 3});
            batch.order();
            return batch;
        };
        // Charge both the removed and the added triangles. At 12.5%
        // each side can replace 4096 of 65536. For a smaller set the
        // single-batch allowance lets each side replace 2048 of 8192.
        auto check = [&](u32 small, u32 threshold) {
            for (u32 change : {threshold, threshold + 1}) {
                FeedbackLayout layout;
                auto base = view(small, change, 1), next = view(small, change, 2);
                layout.remember(&base);
                bool ok = layout.fit(next, k ? large : small, k ? small : large, change, change);
                if (change == threshold) {
                    require(ok && layout.entered[k] == change && layout.hidden == change,
                            "class visibility limit rejected the boundary");
                } else {
                    require(!ok && layout.failure == RebuildCause::Visibility && next.input[k].size() == 2 &&
                                next.input[k].back().index == 2,
                            "large class masked a visibility change in the other class");
                }
            }
        };
        check(65536, 4096);
        check(8192, 2048);
    }
}
void checkPlacements() {
    // Repeated grid translations collide in the low bits. Include zero,
    // a wrapping cluster and duplicates across multiple table growths.
    PlacementSet seen;
    std::unordered_set<u64> reference;
    for (u32 frame = 0; frame < 3; ++frame) {
        seen.clear();
        reference.clear();
        auto check = [&](u64 key) {
            require(seen.insert(key) == reference.insert(key).second, "duplicate shadow placement");
        };
        check(0);
        check(~0ull);
        check(0);
        for (u64 i = 1; i < 260; ++i)
            check((i << 32) | (i ^ 63));
        for (u64 i = 0; i < 14000; ++i) {
            check((i % 3899) << 19);
            check(i * 123456789);
        }
        check(0);
        check(~0ull);
        require(seen.size() == reference.size(), "shadow placement count");
    }

    // Camera transforms and world-relative casters use the same key.
    // Check translations, scale and orientation at both sides of ties.
    Shape shape{};
    for (auto v : {0.f, .5f, 1.5f, 10.5f, 65535.5f, 1048575.5f, 1.e9f}) {
        for (float f : {std::nextafter(v, -1.f), v, std::nextafter(v, 2.e9f)}) {
            VkTransformMatrixKHR t{};
            u64 key = 0;
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 4; ++k) {
                    float scale = k == 3 ? 256.f : 1024.f;
                    auto value = (j + k) % 2 ? -f : f;
                    t.matrix[j][k] = value / scale;
                    key = (key ^ u64(std::llround(value))) * 1099511628211ull;
                }
            }
            require(placementKey(shape, t) == key, "shadow placement rounding");
        }
    }
}

void checkMeshEviction() {
    Device device{};
    Geometry geo{device};
    auto& pool = geo.pool;
    MeshBatch requests;
    Placement caster{};
    caster.shape.count = 79;
    requests.entries = {caster, caster};
    device.trace.sampling = true;
    pool.measureRequests(8, requests, true);
    requests.entries[1].shape.tile = 2;
    pool.measureRequests(11, requests, false);
    require(pool.demand && pool.demand->pages.size() == 2 && pool.demand->camera == 256 &&
                pool.demand->triangles == 256 && pool.demand->distinct == 128,
            "overlapping requests inflated the mesh budget");
    requests.entries.clear();
    pool.measureRequests(308, requests, true);
    require(pool.demand->start == 308 && !pool.demand->triangles, "working set carried across samples");
    device.trace.sampling = false;
    pool.measureRequests(309, requests, true);
    require(!pool.demand, "disabled workload measurement retained requests");
    // Simulate a full arena without allocating GPU storage. The idle
    // pages of a rotating shadow cascade return after more than 12 frames.
    auto page = [&](u32 size, u64 seen, u64 requested) {
        auto slot = std::make_unique<RigidPool::Slot>();
        slot->shape.vertex = 1 + pool.slots.size();
        slot->capacity = slot->shape.count = size;
        slot->seen = seen;
        slot->requested = requested;
        pool.cursor += size;
        pool.table.emplace(slot->shape, slot.get());
        return pool.slots.emplace_back(std::move(slot)).get();
    };
    auto recent = page(8192, 67, 82);
    auto aliased = page(8192, 20, 98);
    auto current = page(8192, 99, 22);
    auto small = page(128, 69, 69);
    auto old = page(8192, 22, 38);
    auto oldest = page(8192, 23, 24);
    pool.limit = pool.cursor;
    Shape patch{};
    patch.count = 8192;
    patch.vertex = 34;
    require(pool.acquire(geo, patch, 100, true) == oldest, "did not use the least recent page");
    ++patch.vertex;
    old->requested = 100;
    require(pool.acquire(geo, patch, 100, true) == recent, "evicted a newly requested caster");
    ++patch.vertex;
    require(pool.acquire(geo, patch, 100, true) == aliased, "did not use oldest standby page");
    ++patch.vertex;
    require(pool.acquire(geo, patch, 100, true) == old, "lost a standby page");
    ++patch.vertex;
    require(!pool.acquire(geo, patch, 100, true) && pool.find(current->shape) == current,
            "evicted visible mesh or reused undersized page");
    patch.count = 90;
    require(pool.acquire(geo, patch, 100) == small, "missed smaller page");
    // Both vertex/index pairs used to produce the same lookup key.
    // Keep the first page live while a second shadow caster requests
    // exactly the same range in a different pair of GPU buffers.
    patch.count = 8192;
    patch.vertex = 8;
    patch.index = 9;
    auto* a = pool.acquire(geo, patch, 150, true);
    const auto first = patch;
    patch.vertex = 12;
    patch.index = 11;
    auto* b = pool.acquire(geo, patch, 150, true);
    require(a && b && a != b && pool.find(first) == a && pool.find(patch) == b,
            "independent shadow casters displaced one another");
    // All remaining large pages are cold. The 128-triangle page is live.
    small->seen = 150;
    patch.count = 2;
    patch.vertex = 41;
    auto* prop = pool.acquire(geo, patch, 150, true);
    require(prop && prop != small && prop->capacity == 8192 && pool.find(first) == a,
            "small caster declined despite idle room in retired pages");
}
void checkTransformUploads() {
    // Use different bytes in adjacent rows and include unaligned offsets.
    // Refill the same storage to catch stale reads of a reused ring entry.
    alignas(64) std::byte bytes[128];
    for (unsigned pass = 0; pass < 3; ++pass) {
        for (size_t i = 0; i < sizeof(bytes); ++i)
            bytes[i] = std::byte((i * 13 + pass * 51) & 255);
        for (bool uncached : {false, true}) {
            for (size_t offset = 0; offset <= 64; ++offset) {
                VkTransformMatrixKHR instance{};
                float uniform[4][4]{};
                readTransform(instance, bytes + offset, uncached);
                readTransform(uniform, bytes + offset, uncached);
                require(!std::memcmp(&instance, bytes + offset, sizeof(instance)) &&
                            !std::memcmp(uniform, bytes + offset, sizeof(uniform)),
                        "mapped transform changed during copy");
                for (auto size : {12u, 16u}) {
                    float translation[4] = {0, 0, 0, 77};
                    readTranslation(translation, bytes + offset, size, uncached);
                    require(translation[3] == 77 && !std::memcmp(translation, bytes + offset, 12),
                            "mapped translation changed during copy");
                }
            }
        }
    }

    for (size_t tableOffset = 32; tableOffset < 64; ++tableOffset) {
        for (size_t available : {tableOffset + 4, size_t(96)}) {
            float rect[4];
            u32 table;
            readTextureFields(rect, table, bytes, 0, tableOffset, available, true);
            require(!std::memcmp(rect, bytes, sizeof(rect)) &&
                        !std::memcmp(&table, bytes + tableOffset, sizeof(table)),
                    "mapped texture fields changed during copy");
        }
    }

    Device device{};
    auto buffer = reinterpret_cast<VkBuffer>(uintptr_t(41));
    auto memory = reinterpret_cast<VkDeviceMemory>(uintptr_t(42));
    device.buffers[buffer] = {1, 160, 0, memory, 16};
    auto& mapped = device.memories[memory];
    mapped = {192, bytes, 32, sizeof(bytes)};
    MappedRange upload{0, true};
    VkDescriptorBufferInfo part{buffer, 80, 64};
    require(device.mapped(part, 64, &upload) == bytes + 64 && !upload.uncached && upload.available == 64,
            "cached mapped transform");
    mapped.uncached = true;
    require(device.mapped(part, 64, &upload) == bytes + 64 && upload.uncached && upload.available == 64,
            "uncached mapped transform");
    part.range = 63;
    require(device.mapped(part, 36, &upload) && upload.available == 63, "texture read past descriptor");
    require(!device.mapped(part, 64, &upload), "matrix crossed descriptor range");
    part.range = VK_WHOLE_SIZE;
    ++part.offset;
    require(!device.mapped(part, 64, &upload), "matrix crossed mapped range");
    part.offset = 15;
    require(!device.mapped(part, 48, &upload), "matrix began before mapped range");
}

void checkMaterialReuse() {
    Device device{};
    RigidPool pool{device};
    {
        TextureCache atlas{device};
        atlas.slots.resize(TextureCache::limit + 1);
        bool smallMask = false;
        for (u32 k = 1; k <= TextureCache::large; ++k) {
            auto slot = atlas.acquire(k, true, 100);
            require(slot > TextureCache::reserved && atlas.acquire(k, true, 101) == slot,
                    "ordinary opacity lost under pressure");
            smallMask |= TextureCache::width(slot) == 128;
        }
        // Three generations of 32 packed masks can coexist during
        // streaming, even when ordinary alpha arrived first.
        for (u32 j = 0; j < 96; ++j) {
            auto slot = atlas.acquire(5000 + j, true, 101 + j / 32, true);
            require(slot > TextureCache::reserved && slot <= TextureCache::large &&
                        atlas.slots[slot].key == 5000 + j,
                    "packed opacity displaced into a small slot");
        }
        require(smallMask && atlas.ids.size() == TextureCache::large + 96, "active alpha tile evicted");
        require(!atlas.acquire(6000, true, 101 + TextureCache::keepFrames, true),
                "overwrote a recently used page");
        require(atlas.acquire(6000, true, 102 + TextureCache::keepFrames, true),
                "expired packed pages unavailable");
        // Even the preferred large pages remain usable as a last resort.
        TextureCache ordinary{device};
        ordinary.slots.resize(TextureCache::limit + 1);
        for (u32 k = 1; k <= TextureCache::limit - TextureCache::reserved; ++k)
            require(ordinary.acquire(k, true, 100), "ordinary opacity hard limit");
    }
    TextureCache cache{device};
    cache.slots.resize(27);
    cache.slots[22] = {813, 100, 100, true};
    cache.slots[23] = {974, 100, 100, true};
    Shape geometry{};
    geometry.vertex = 93;
    geometry.index = 27;
    geometry.stride = 20;
    geometry.count = 16;
    geometry.first = 12;
    RigidPool::Slot source{};
    source.shape = geometry;
    source.shape.uv = 35;
    source.shape.uvStart = 4;
    source.shape.uvStride = 8;
    source.shape.uvFormat = 2;
    source.shape.tile = 22;
    source.ready = true;
    pool.rememberMaterial(cache, source, 100);
    require(pool.materialFor(cache, geometry, 101) == &source && cache.slots[22].seen == 101,
            "missing offscreen material");
    Shape other = geometry;
    other.first += 6;
    require(!pool.materialFor(cache, other, 101), "material reused on another face range");
    other = geometry;
    other.cutout = true;
    require(!pool.materialFor(cache, other, 101), "opaque material reused on cutout");
    cache.slots[22].key++;
    require(!pool.materialFor(cache, geometry, 101), "stale atlas assignment");
    cache.slots[22].key--;
    source.shape.base++;
    require(!pool.materialFor(cache, geometry, 101), "stale BLAS assignment");
    source.shape.base--;
    require(pool.materialFor(cache, geometry, 339) == &source &&
                pool.materialFor(cache, geometry, 496) == &source,
            "still visible caster lost a valid material");
    require(!pool.materialFor(cache, geometry, 737), "expired material");
    cache.slots[22].seen = 100;
    pool.rememberMaterial(cache, source, 100);
    auto variant = source;
    variant.shape.tile = 23;
    pool.rememberMaterial(cache, variant, 100);
    require(!pool.materialFor(cache, geometry, 101), "ambiguous material");
    RigidPool::Slot unlit{};
    unlit.shape = geometry;
    unlit.shape.unlitBlack = true;
    unlit.ready = true;
    pool.rememberMaterial(cache, unlit, 102);
    require(pool.materialFor(cache, geometry, 103) == &unlit && unlit.shape.key() != geometry.key(),
            "missing textureless black blocker");
    cache.slots[22].seen = 102;
    pool.rememberMaterial(cache, source, 102);
    require(!pool.materialFor(cache, geometry, 103), "ambiguous unlit blocker");
    pool.rememberMaterial(cache, unlit, 102);
    require(!pool.materialFor(cache, geometry, 103), "ambiguity cleared by repeated blocker");
}
void checkDepthCoverage() {
    using namespace std::chrono_literals;
    DepthCoverage history;
    auto first = history.begin(19);
    first->meshes.insert(10);
    using Coverage = Command::Cutouts;
    constexpr u64 sheet = Coverage::materialKey(12, true, false);
    first->meshes.insert(sheet);
    require(!history.read(19), "incomplete depth record published");
    history.finish(first);
    auto next = history.begin(20);
    next->meshes.insert(20);
    require(history.read(19) == first && history.read(20) == first, "previous depth unavailable");
    auto& masks = history.read(20)->meshes;
    require(masks.contains(sheet) && !masks.contains(Coverage::materialKey(12, false, false)) &&
                !masks.contains(Coverage::materialKey(12, true, true)),
            "shared emitter mesh leaked its coverage into a different material");
    require(history.read(20, 50us) == first, "incomplete masks published on timeout");
    std::thread worker([&] {
        std::this_thread::sleep_for(1ms);
        next->meshes.insert(21);
        history.finish(next);
    });
    auto ready = history.read(20, 1s);
    worker.join();
    require(ready == next && ready->meshes.contains(21), "depth completion notification");
    history.finish(first);
    require(history.read(20) == next && !history.read(19), "out-of-order depth publication");
    auto empty = history.begin(21);
    history.finish(empty);
    require(history.read(21) == next && !history.read(22), "stale depth retained across frames");
    std::thread late([&] {
        std::this_thread::sleep_for(2ms);
        auto pass = history.begin(22);
        pass->meshes.insert(23);
        history.finish(pass);
    });
    auto joined = history.read(22, 1s);
    late.join();
    require(joined && joined->frame == 22 && joined->meshes.contains(23),
            "colour finished before depth recording started");
    auto older = history.begin(22);
    older->meshes.insert(24);
    auto newest = history.begin(22);
    require(history.read(22) == joined && history.read(22, 50us) == joined,
            "unfinished replacement must not hide the last completed masks");
    std::thread sameFrame([&] {
        std::this_thread::sleep_for(1ms);
        newest->meshes.insert(25);
        history.finish(newest);
    });
    auto current = history.read(22, 1s);
    sameFrame.join();
    require(current == newest && current->meshes.contains(25), "same-frame coverage retry");
    history.finish(older);
    require(history.read(22) == newest, "late depth worker rolled back same-frame masks");
    auto emptyReplacement = history.begin(22);
    history.finish(emptyReplacement);
    require(history.read(22) == newest, "empty depth recording erased coverage");
    // Finishing an earlier pass on the same presentation does not mean
    // the depth worker for a newly visible draw has even started yet.
    TextureBatch::Pending draw{};
    draw.key = 26;
    std::thread replacement([&] {
        std::this_thread::sleep_for(2ms);
        auto pass = history.begin(22);
        pass->meshes.insert(draw.key);
        history.finish(pass);
    });
    auto lateDraw = history.read(22, 1s, {&draw, 1});
    replacement.join();
    require(lateDraw && lateDraw->meshes.contains(draw.key), "returned before requested depth draw");
    // A draw that never arrives must leave the last snapshot usable.
    draw.key = 27;
    require(history.read(22, 50us, {&draw, 1}) == lateDraw, "coverage timeout hid the last snapshot");
    FrameCounts frame{}, stats{};
    stats.opaqueTriangles = 1234;
    stats.maskedTriangles = 9001;
    stats.overflowTriangles = 100;
    stats.viewJobs = 2;
    stats.casterJobs = 4;
    stats.viewBuildTris = 41;
    stats.casterBuildTris = 9801;
    stats.terrainBuildTris = 8192;
    stats.casterDeclined = 1;
    frame.add(stats);
    frame.add(stats);
    require(frame.opaqueTriangles == 2468 && frame.maskedTriangles == 18002 && frame.overflowTriangles == 200,
            "geometry budget accounting");
    require(frame.viewJobs == 4 && frame.casterJobs == 8 && frame.viewBuildTris == 82 &&
                frame.casterBuildTris == 19602 && frame.terrainBuildTris == 16384 &&
                frame.casterDeclined == 2,
            "static mesh workers did not accumulate");
    std::cout << "independent depth worker and coverage lifetime passed\n";
}
void checkEarlyCamera() {
    // Match the view, projection, jitter and absolute camera origin used
    // by the two command workers, including the origin outside the matrix.
    float data[56]{};
    data[0] = data[5] = data[10] = data[15] = data[16] = data[21] = data[27] = 1;
    data[24] = .000125f;
    data[25] = -.00025f;
    data[52] = 110;
    data[53] = -12;
    auto read = [&](u64 frame) {
        CameraSnapshot v;
        require(v.read(reinterpret_cast<const std::byte*>(data), frame), "invalid camera");
        return v;
    };
    auto a = read(22);
    require(!a.projection[8] && !a.projection[9] && a.jitter[0] == data[24] && a.jitter[1] == data[25] &&
                a.position[0] == data[52],
            "projection jitter or camera position");
    EarlyCamera history;
    CameraSnapshot result{};
    history.observe(EarlyCamera::Depth, a);
    history.observe(EarlyCamera::GBuffer, a);
    require(!history.get(22, result), "unconfirmed camera");
    history.confirm(a);
    require(!history.get(23, result), "stale camera");
    data[52] += 2.1f;
    auto b = read(23);
    history.observe(EarlyCamera::Depth, b);
    require(history.get(23, result) && result.same(b) && result.since(a).cut, "early camera cut");
    history.observe(EarlyCamera::GBuffer, b);
    history.observe(EarlyCamera::GBuffer, a);
    require(history.get(23, result) && result.same(b), "matching command workers");
    auto different = b;
    different.jitter[1] = 0;
    history.observe(EarlyCamera::Depth, different);
    require(!history.get(23, result), "conflicting depth cameras");
    history.confirm(b);
    data[52] += .2f;
    auto c = read(24);
    history.observe(EarlyCamera::Depth, c);
    require(!history.get(24, result), "untrusted worker");
    history.observe(EarlyCamera::GBuffer, c);
    require(history.get(24, result) && result.same(c) && !result.since(b).cut, "continuous camera");
    history.confirm(c);
    auto d = read(25);
    history.observe(EarlyCamera::Depth, d);
    d.position[1] += .1f;
    history.observe(EarlyCamera::GBuffer, d);
    require(!history.get(25, result), "conflicting command workers");
    history.clear();
    history.observe(EarlyCamera::Motion, c);
    history.confirm(c);
    history.observe(EarlyCamera::Motion, d);
    require(history.get(25, result) && result.same(d), "motion worker before geometry");
    history.clear();
    history.observe(EarlyCamera::GBuffer, d);
    require(!history.get(25, result) && d.since(b).cut, "track survived reset or frame gap");
    data[52] = std::numeric_limits<float>::quiet_NaN();
    require(!d.read(reinterpret_cast<const std::byte*>(data), 26) && !d.frame, "nonfinite camera");
}
void checkWindLayout() {
    WindPool pool;
    pool.period = 3;
    pool.size = 2;
    for (u32 i = 0; i < 2; ++i) {
        pool.slots[i].base = 1000 + i * 128;
        pool.slots[i].capacity = 128;
    }
    MeshBatch mesh;
    mesh.cameraRead = true;
    auto& w = mesh.wind;
    w.source.matrices = 1;
    auto plan = [&](u32 n, u32 ms, bool capture, bool update = false) {
        w.frame = n;
        w.time = Clock::time_point{} + std::chrono::milliseconds(ms);
        w.jobs.clear();
        w.queued = w.triangles = 0;
        require(!pool.schedule(mesh, 129, 256, 256), "oversized wind group accepted");
        require(pool.schedule(mesh, 123, 256, 256), "eligible wind group declined");
        const auto& job = w.jobs[0];
        require(job.input.has_value() == capture && job.refit == update, "wind lifetime");
        pool.recorded(w);
    };
    w.frame = 2;
    require(!pool.schedule(mesh, 123, 256, 122) && w.jobs.empty() && w.queued == 0,
            "wind group overlapped main capture");
    plan(3, 0, true);
    plan(4, 16, false);
    plan(5, 50, true, true);
    plan(6, 66, true, true);
    ++w.source.versions[0];
    plan(7, 82, true);
    w.anchor[1] = 2;
    plan(8, 98, true);
    plan(10, 115, true);
    w.source.offset = 300;
    w.jobs.clear();
    w.queued = w.triangles = 0;
    w.frame = 11;
    require(pool.schedule(mesh, 123, 256, 256), "second wind slot");
    ++w.source.matrices;
    require(!pool.schedule(mesh, 123, 256, 256), "evicted a visible wind slot");
    w.jobs.clear();
    w.queued = w.triangles = 0;
    --w.source.matrices;
    // The command buffer was discarded before the job was built.
    plan(12, 155, true);
    // Full-rate captures should still refit a group with stable inputs.
    pool.period = 1;
    plan(13, 165, true, true);
    plan(14, 176, true, true);
    w.jobs.clear();
    w.queued = w.triangles = 0;
    w.frame = 15;
    auto skipped = [&] { return !pool.schedule(mesh, 123, 256, 256) && w.jobs.empty() && !w.queued; };
    mesh.cameraRead = false;
    require(skipped(), "wind group without a camera");
    mesh.cameraRead = true;
    mesh.origin[2] = std::numeric_limits<float>::quiet_NaN();
    require(skipped(), "wind group with a non-finite origin");
    mesh.origin[2] = 0;
    pool.period = 0;
    require(skipped(), "disabled wind pool accepted a draw");

    // Three patches leave the camera together, then return in reverse
    // order. A slot lookup can stop early, but phase selection must see
    // all the work already scheduled, even in later slots.
    WindPool patches;
    patches.period = patches.size = 3;
    for (u32 i = 0; i < patches.size; ++i) {
        patches.slots[i].base = 1000 + i * 128;
        patches.slots[i].capacity = 128;
    }
    for (u32 n : {1, 3, 4, 5, 6, 7}) {
        w.frame = n;
        w.time = Clock::time_point{} + std::chrono::milliseconds(16 * n);
        w.jobs.clear();
        w.queued = w.triangles = 0;
        for (u32 i = 0; i < patches.size; ++i) {
            w.source.offset = 1024 * (n == 1 ? i : 2 - i);
            require(patches.schedule(mesh, 120, 512, 512), "returning wind patch declined");
        }
        require(w.queued == (n <= 3 ? 360u : 120u), "returning wind patches update together");
        patches.recorded(w);
    }
}

void checkPassSelection() {
    Set array;
    array.layout = std::make_shared<Layout>();
    array.layout->materialCount = 5;
    VkDescriptorImageInfo images[2]{};
    images[0].imageView = reinterpret_cast<VkImageView>(uintptr_t(63));
    images[1].imageView = reinterpret_cast<VkImageView>(uintptr_t(72));
    array.writeMaterials(1, 2, images);
    array.writeMaterials(4, 2, images);
    array.writeMaterials(~0u, 2, images);
    require(array.materials.size() == 5 && !array.imageAt(32, 0).imageView &&
                array.imageAt(32, 2).imageView == images[1].imageView &&
                array.imageAt(32, 4).imageView == images[0].imageView && !array.imageAt(32, 5).imageView,
            "sparse terrain bindings");
    Dispatch vk{};
    vk.CmdBeginRenderPass = beginExpectedPass;
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = reinterpret_cast<VkRenderPass>(uintptr_t(41));
    begin.renderArea.extent = {256, 128};
    VkClearValue clear{};
    clear.color.float32[0] = 0.75f;
    begin.clearValueCount = 1;
    begin.pClearValues = &clear;
    PendingPass pass{};
    require(!pass.hold(begin, VK_SUBPASS_CONTENTS_INLINE, 256, 128), "held an unrelated pass");
    pass.expected = Program::AO;
    require(!pass.hold(begin, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS, 256, 128) &&
                !pass.hold(begin, VK_SUBPASS_CONTENTS_INLINE, 512, 512),
            "held an unsafe pass");
    require(pass.hold(begin, VK_SUBPASS_CONTENTS_INLINE, 256, 128) && !pass.discard(),
            "empty pass must still clear");
    clear = {};
    auto other = pass;
    pass.skipped = true;
    require(pass.discard(), "confirmed suppressed pass reached the driver");
    other.start(vk, {});
    other.start(vk, {});
    require(!other.active() && !other.discard() && forwardedClears == 1, "forwarded pass count");
    Device d;
    Command c;
    Renderer r(d);
    c.program = identify(0x69baee71dd67190dull);
    r.mode = 8;
    require(c.program == Program::Atmosphere && !r.dispatch(c, false, 0), "early atmosphere");
    r.enabled = true;
    require(r.dispatch(c, false, 0) && r.dispatch(c, true, 0) && r.removedCompute == 2,
            "atmospheric suppression");
    r.mode = 0;
    require(!r.dispatch(c, false, 0), "stock atmosphere");
    r.mode = 8;
    c.program = Program::AuxiliaryLighting;
    require(!r.dispatch(c, false, 0), "unverified orthographic lighting");
    for (auto program : {0xd726296b0db31cfbull, 0xde4eadbb38ddccf8ull, 0xcb19a50635e9d46cull})
        require(identify(program) == Program::AuxiliaryLighting, "missed probe integration program");
    for (auto program :
         {Program::Cluster, Program::Classify, Program::ClusterAssignment, Program::ClusterClear,
          Program::ShadowResolve, Program::ShadowDownsample, Program::AO, Program::SSR, Program::GodRays,
          Program::GodRaysCombine, Program::CloudLight, Program::FogLight, Program::Atmosphere, Program::Sky,
          Program::AuxiliaryLighting})
        require(isStockLighting(program), "unreported lighting program");
    for (auto program : {Program::Other, Program::Velocity, Program::Depth, Program::DiffuseBlur,
                         Program::Exposure, Program::ExposureMeter, Program::CloudDepth,
                         Program::CloudResolve, Program::FogSetup, Program::FogResolve})
        require(!isStockLighting(program), "composition misclassified as lighting");
    // A shader in a previously unseen pass still contributes to the timing
    // counters. Only confirmed replacement targets may drop its draw.
    c.graphics = reinterpret_cast<VkPipeline>(uintptr_t(42));
    auto shader = d.pipelines[c.graphics].fs = std::make_shared<Shader>();
    shader->hash = 0x667dea7f88c328ecull;
    require(r.beginDraw(c, 3, 1) && c.stats.stock == 1, "unrecognised AO pass went unreported");
    c.raster = {};
    c.raster.checkFragment = true;
    require(!r.beginDraw(c, 3, 1) && c.stats.stock == 1, "suppressed draw counted as executed");
    c.raster = {};
    shader->hash = 0x4cda791bc2f9ac62ull;
    require(r.beginDraw(c, 3, 1) && c.stats.stock == 1, "exposure counted as lighting");
    shader->forward = true;
    r.bind(c, VK_PIPELINE_BIND_POINT_GRAPHICS, c.graphics);
    require(r.beginDraw(c, 3, 1) && c.stats.stock == 2, "unlinked forward draw went unreported");

    // A bounds draw must still reach rasterization. No feedback buffer is
    // available here, so any other geometry must report a missed capture.
    auto vertex = d.pipelines[c.graphics].vs = std::make_shared<Shader>();
    vertex->hash = 0xacab8b5db1936802ull;
    shader->hash = 0x4b5c3f94454ab097ull;
    shader->forward = false;
    c.raster = {};
    c.raster.capture = true;
    c.raster.draws = 1;
    auto bounds = [&](u32 vertices, bool indexed) {
        auto before = c.raster.missed;
        require(r.beginDraw(c, vertices, 2, 0, 0, 0, indexed), "bounds draw lost from raster pass");
        require(!c.raster.recording && c.raster.triangles == 0, "unexpected transform feedback");
        return c.raster.transparent && c.raster.missed == before;
    };
    require(bounds(36, true), "visibility box cast a ray-traced shadow");
    require(!bounds(6, true) && !bounds(36, false), "other geometry classified as bounds");
    require(bounds(36, true), "second instance batch not recognized");
    ++shader->hash;
    r.bind(c, VK_PIPELINE_BIND_POINT_GRAPHICS, c.graphics);
    require(!bounds(36, true) && c.raster.missed == 3,
            "bounds classification leaked to a different material");
    vertex->hash = 0x76a60d2af7639975ull;
    shader->hash = 0xf57e731ab8ff5d33ull;
    r.bind(c, VK_PIPELINE_BIND_POINT_GRAPHICS, c.graphics);
    require(c.raster.treeCaster, "tree caster shader pair");
    ++shader->hash;
    r.bind(c, VK_PIPELINE_BIND_POINT_GRAPHICS, c.graphics);
    require(!c.raster.treeCaster, "a different wind material was classified as a tree trunk");
    auto cutoff = [&](Hash vs, Hash fs) {
        vertex->hash = vs;
        shader->hash = fs;
        r.bind(c, VK_PIPELINE_BIND_POINT_GRAPHICS, c.graphics);
        return c.raster.virtualCutoff;
    };
    require(cutoff(0x2f91b4ee50d8dd13ull, 0xcd91d90db3cb04cfull) == 57 &&
                cutoff(0xf3c7fc8a8509c18bull, 0x55ea622457971c9eull) == 57,
            "canopy cutoff must agree between shadow and camera draws");
    require(cutoff(0x76a60d2af7639975ull, 0xf57e731ab8ff5d33ull) == 85 &&
                cutoff(0xd2bca007e448fd15ull, 0x05de65cb81e6d672ull) == 85,
            "trunk cutoff must agree between shadow and camera draws");
    require(!cutoff(0x2f91b4ee50d8dd13ull, 0xf57e731ab8ff5d33ull),
            "virtual cutoff leaked to an unrelated shader pair");
}
VkBool32 VKAPI_CALL report(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                           const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT && ++errors <= 10)
        std::cerr << data->pMessage << "\n";
    return VK_FALSE;
}

struct Fixture {
    test::Layer layer;
    Device d;
    VkDebugUtilsMessengerEXT messenger{};
    VkQueue queue{};
    VkCommandPool pool{};
    Command c{};
    bool indexedImages{};
    bool open() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "BG3PT synthetic scene";
        app.apiVersion = layer.active ? VK_API_VERSION_1_1 : VK_API_VERSION_1_2;
        const char *validation = "VK_LAYER_KHRONOS_validation", *debug = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        VkValidationFeatureEnableEXT sync = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
        VkValidationFeaturesEXT vf{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
        vf.enabledValidationFeatureCount = 1;
        vf.pEnabledValidationFeatures = &sync;
        if (envInt("BG3PT_TEST_VALIDATION", 1)) {
            ci.enabledLayerCount = ci.enabledExtensionCount = 1;
            ci.ppEnabledLayerNames = &validation;
            ci.ppEnabledExtensionNames = &debug;
            ci.pNext = &vf;
        }
        auto rc = layer.instance(ci, &d.instance);
        if (rc == VK_ERROR_LAYER_NOT_PRESENT || rc == VK_ERROR_EXTENSION_NOT_PRESENT) {
            ci.enabledLayerCount = ci.enabledExtensionCount = 0;
            ci.pNext = nullptr;
            rc = layer.instance(ci, &d.instance);
        }
        if (rc != VK_SUCCESS)
            return false;
        if (ci.enabledLayerCount) {
            VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
            mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            mi.messageType =
                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
            mi.pfnUserCallback = report;
            auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(d.instance, "vkCreateDebugUtilsMessengerEXT"));
            if (!create || create(d.instance, &mi, nullptr, &messenger) != VK_SUCCESS)
                return false;
        }
        u32 n = 0;
        vkEnumeratePhysicalDevices(d.instance, &n, nullptr);
        if (!n)
            return false;
        std::vector<VkPhysicalDevice> devices(n);
        vkEnumeratePhysicalDevices(d.instance, &n, devices.data());
        VkPhysicalDeviceAccelerationStructureFeaturesKHR as{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
        VkPhysicalDeviceRayQueryFeaturesKHR rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, &as};
        VkPhysicalDeviceBufferDeviceAddressFeatures addr{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, &rq};
        VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT, &addr};
        VkPhysicalDeviceDescriptorIndexingFeatures indexing{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
        as.pNext = &indexing;
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &xfb};
        for (auto device : devices) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(device, &props);
            if (auto name = std::getenv("BG3PT_TEST_GPU");
                name && *name && !std::strstr(props.deviceName, name))
                continue;
            vkGetPhysicalDeviceFeatures2(device, &features);
            if (as.accelerationStructure && rq.rayQuery && addr.bufferDeviceAddress &&
                xfb.transformFeedback) {
                d.physical = device;
                break;
            }
        }
        if (!d.physical)
            return false;
        vkGetPhysicalDeviceProperties(d.physical, &d.props);
        vkGetPhysicalDeviceMemoryProperties(d.physical, &d.memProps);
        vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &n, nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        vkGetPhysicalDeviceQueueFamilyProperties(d.physical, &n, families.data());
        u32 family = 0;
        while (family < n && !(families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT))
            ++family;
        if (family == n)
            return false;
        float priority = 0.4f;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = family;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        const char* names[] = {"VK_KHR_acceleration_structure", "VK_KHR_deferred_host_operations",
                               "VK_KHR_ray_query", "VK_EXT_transform_feedback", "VK_KHR_push_descriptor"};
        VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        indexedImages = indexing.runtimeDescriptorArray && indexing.shaderSampledImageArrayNonUniformIndexing;
        indexing = {indexing.sType};
        indexing.runtimeDescriptorArray = indexing.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        as = {as.sType, indexedImages ? &indexing : nullptr, VK_TRUE};
        xfb = {xfb.sType, &addr, VK_TRUE};
        rq = {rq.sType, &as, VK_TRUE};
        addr = {addr.sType, &rq, VK_TRUE};
        features.features = {};
        features.features.shaderStorageImageExtendedFormats = VK_TRUE;
        deviceInfo.pNext = &features;
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos = &q;
        deviceInfo.enabledExtensionCount = std::size(names);
        deviceInfo.ppEnabledExtensionNames = names;
        require(layer.device(d, deviceInfo, features, false, indexedImages) == VK_SUCCESS, "vkCreateDevice");
        d.vk.gipa = layer.api.pfnGetInstanceProcAddr;
        d.vk.gdpa = layer.api.pfnGetDeviceProcAddr;
        d.vk.load(d.handle);
        if (layer.active) {
            require(d.vk.CreateAccelerationStructureKHR && d.vk.CmdBeginTransformFeedbackEXT &&
                        d.vk.gdpa(d.handle, "vkCreateShaderModule") !=
                            vkGetDeviceProcAddr(d.handle, "vkCreateShaderModule"),
                    "missing layer hooks or ray tracing features");
            std::cout
                << "BG3PT loader interface v2 active, ray queries and transform feedback enabled by layer\n";
        }
        d.vk.GetDeviceQueue(d.handle, family, 0, &queue);
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = family;
        require(d.vk.CreateCommandPool(d.handle, &poolInfo, nullptr, &pool) == VK_SUCCESS, "command pool");
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.commandBufferCount = 1;
        require(d.vk.AllocateCommandBuffers(d.handle, &ai, &c.handle) == VK_SUCCESS, "command buffer");
        std::cout << d.props.deviceName << " validation=" << (messenger ? "on" : "off") << "\n";
        return true;
    }
    void begin() {
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        require(d.vk.BeginCommandBuffer(c.handle, &begin) == VK_SUCCESS, "begin");
    }
    void submit() {
        require(d.vk.EndCommandBuffer(c.handle) == VK_SUCCESS, "end");
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = 1;
        info.pCommandBuffers = &c.handle;
        require(d.vk.QueueSubmit(queue, 1, &info, nullptr) == VK_SUCCESS, "submit");
        require(d.vk.QueueWaitIdle(queue) == VK_SUCCESS, "wait");
        ++d.frame;
    }
    ~Fixture() {
        // An assertion can unwind before a test releases the recording.
        // Destroy retained buffers and images while the device is live.
        c.reset();
        d.trace.probe.reset();
        if (pool)
            d.vk.DestroyCommandPool(d.handle, pool, nullptr);
        if (d.handle)
            d.vk.DestroyDevice(d.handle, nullptr);
        if (messenger)
            reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(
                d.instance, "vkDestroyDebugUtilsMessengerEXT"))(d.instance, messenger, nullptr);
        if (d.instance)
            reinterpret_cast<PFN_vkDestroyInstance>(
                layer.api.pfnGetInstanceProcAddr(d.instance, "vkDestroyInstance"))(d.instance, nullptr);
    }
};
u32 w = 96, h = 64;
using Vec = std::array<float, 4>;
float red(u32 b) {
    auto mantissa = b & 63;
    int exponent = (b >> 6) & 31;
    if (exponent == 31)
        throw std::runtime_error("nonfinite pixel");
    if (!exponent)
        return std::ldexp(float(mantissa), -20);
    return std::ldexp(1.f + float(mantissa) / 64, exponent - 15);
}
double reference(int count);
bool fullyLit(float v) {
    static const double open = reference(0);
    return std::abs(v - open) < open * 0.02;
}
#include "albedo_test.h"
#include "coverage_test.h"
#include "sky.hpp"
struct SceneTest {
    Fixture& f;
    Device& d = f.d;
    Geometry geo{d};
    Guides g{d};
    Restir restir{d};
    Inputs v{};
    CameraSnapshot camera{};
    std::vector<std::unique_ptr<GpuBuffer>> buffers;
    std::vector<std::unique_ptr<GpuImage>> images;
    GpuBuffer readback{d}, reservoir{d};
    GpuImage diffuse{d}, specular{d};
    Vec *world{}, *lights{}, *eyeRows{};
    float* exposure{};
    GpuImage *primaryDepth{}, *primaryBase{}, *primaryMaterial{}, *primaryFiber{}, *primaryNormal{};
    u32* cell{};
    explicit SceneTest(Fixture& f) : f(f) {}
    void* buffer(Descriptor& out, u32 bytes, VkDescriptorType type = SSBO) {
        auto& b = *buffers.emplace_back(std::make_unique<GpuBuffer>(d));
        require(
            b.create(bytes,
                     type == UBO ? VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     true),
            "buffer");
        std::memset(b.ptr, 0, bytes);
        out.type = type;
        out.buffer = b.descriptor();
        return b.ptr;
    }
    void clear(GpuImage& img, Vec pixel) {
        img.transition(f.c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkClearColorValue value{};
        std::memcpy(value.float32, pixel.data(), 16);
        vkCmdClearColorImage(f.c.handle, img.image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
    }
    void image(Descriptor& out, VkFormat format, Vec p) {
        auto& i = *images.emplace_back(std::make_unique<GpuImage>(d));
        require(i.create(w, h, format), "image");
        clear(i, p);
        out.type = ReadImage;
        out.image = i.descriptor();
    }
    void init(u32 capacity = 8192) {
        require(geo.init(capacity), "geometry");
        require(g.create(w, h), "guides");
        require(restir.create(w, h), "kernels");
        require(readback.create(w * h * 4 + 32, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true), "readback");
        require(reservoir.create(w * h * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true), "reservoir readback");
        f.begin();
        v.width = w;
        v.height = h;
        auto viewport = static_cast<Vec*>(buffer(v.viewport, 48, UBO));
        viewport[0] = {1, 1, 0, 0};
        auto cam = static_cast<Vec*>(buffer(v.camera, 224, UBO));
        eyeRows = cam;
        cam[4][0] = cam[5][1] = 1;
        cam[12] = {0.1f, 100, 0, 0};
        world = static_cast<Vec*>(buffer(v.lighting, 400, UBO));
        world[0] = {0, 0, -1, 0};
        world[1] = {2, 2, 2, 0};
        world[10] = {0.12f, 0.12f, 0.12f, 1};
        world[3] = {1, 0, 0, 0};
        world[4] = {0, 1, 0, 0};
        world[5] = {0, 0, 1, 0};
        world[7] = {-100, 100, 100, 0};
        world[8] = {300, 100, 100, 0};
        world[9] = {-100, -300, 100, 0};
        auto grid = static_cast<Vec*>(buffer(v.params, 512, UBO));
        grid[30] = {0, 0, 1, 1};
        u32 tileSize = std::max(128u, w);
        std::memcpy(&grid[31], &tileSize, 4);
        cell = static_cast<u32*>(buffer(v.clusters, 16));
        exposure = static_cast<float*>(buffer(v.scale, 4));
        *exposure = 1;
        auto ids = static_cast<u32*>(buffer(v.indices, 16));
        ids[1] = 1;
        lights = static_cast<Vec*>(buffer(v.lights, 160));
        buffer(v.projectors, 128);
        for (int i = 0; i < 2; ++i) {
            auto light = lights + 5 * i;
            light[0] = {i ? 1.f : 0.f, 0, 2, 0.1f};
            light[1] = {i ? 90.f : 32.f, 48, 24, 0};
            light[3][1] = 2;
            u32 mask = 1;
            std::memcpy(&light[3][3], &mask, 4);
        }
        image(v.normal, VK_FORMAT_R16G16_SFLOAT, {0.5f, 0.5f, 0, 0});
        primaryNormal = images.back().get();
        image(v.base, VK_FORMAT_R8G8B8A8_UNORM, {128.f / 255, 128.f / 255, 128.f / 255, 0});
        primaryBase = images.back().get();
        image(v.material, VK_FORMAT_R8G8B8A8_UNORM, {128.f / 255, 0, 0, 0});
        primaryMaterial = images.back().get();
        image(v.fiber, VK_FORMAT_R8G8B8A8_UNORM, {1, 248.f / 255, 0, 1});
        primaryFiber = images.back().get();
        image(v.depth, VK_FORMAT_R32_SFLOAT, {0.04f, 0, 0, 0});
        primaryDepth = images.back().get();
        clear(g.motion, {0, 0, 0, 0});
        g.motionValid = true;
        require(diffuse.create(w, h, VK_FORMAT_B10G11R11_UFLOAT_PACK32) &&
                    specular.create(w, h, VK_FORMAT_B10G11R11_UFLOAT_PACK32),
                "lighting outputs");
        clear(diffuse, {});
        clear(specular, {});
        v.diffuse.image = diffuse.descriptor();
        v.specular.image = specular.descriptor();
        camera.view[0] = camera.view[5] = camera.view[10] = camera.view[15] = 1;
        camera.projection[0] = 1;
        f.submit();
    }
    // Cluster offset zero omits binding 4. Resolve it only from a live,
    // unambiguous framebuffer with the same three sibling views. The
    // last cluster, used by the stock probe, binds it explicitly.
    void clusterInputs() {
        auto set0 = reinterpret_cast<VkDescriptorSet>(uintptr_t(151));
        auto set1 = reinterpret_cast<VkDescriptorSet>(uintptr_t(152));
        auto handle = reinterpret_cast<VkFramebuffer>(uintptr_t(153));
        auto other = reinterpret_cast<VkFramebuffer>(uintptr_t(154));
        BoundSets sets;
        sets.slots[0].handle = set0;
        sets.slots[1].handle = set1;
        d.sets[set0].bindings = {{1, v.lighting}, {2, v.camera}, {4, v.viewport}};
        auto& b = d.sets[set1].bindings;
        b = {{1, v.normal},
             {2, v.base},
             {3, v.material},
             {5, v.depth},
             {10, {WriteImage, diffuse.descriptor()}},
             {11, {WriteImage, specular.descriptor()}},
             {13, v.scale},
             {23, v.clusters},
             {24, v.indices},
             {25, v.lights},
             {29, v.projectors},
             {39, v.params}};
        std::vector<GpuImage*> tracked;
        for (auto& i : images)
            tracked.push_back(i.get());
        tracked.push_back(&diffuse);
        tracked.push_back(&specular);
        u64 serial = 901;
        for (auto i : tracked) {
            d.images[i->image] = {serial++, i->format, i->size, VK_IMAGE_USAGE_SAMPLED_BIT};
            d.views[i->view] = {
                i->image, i->format, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, VK_IMAGE_VIEW_TYPE_2D};
        }
        for (u32 j : {1u, 2u, 3u, 5u})
            b[j].image.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        auto& fb = d.framebuffers[handle];
        fb.gbuffer = {b[1].image.imageView, b[2].image.imageView, b[3].image.imageView, primaryFiber->view};
        fb.fiberSerial = d.images[primaryFiber->image].serial;
        auto resolve = [&] {
            Inputs input{};
            return input.resolve(d, sets) && input.fiber.image.imageView == primaryFiber->view &&
                   input.fiber.image.imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        };
        require(resolve(), "first cluster did not recover the strand attachment");
        ++fb.fiberSerial;
        require(!resolve(), "recycled strand view accepted");
        --fb.fiberSerial;
        std::swap(fb.gbuffer[1], fb.gbuffer[2]);
        require(!resolve(), "unrelated framebuffer accepted");
        std::swap(fb.gbuffer[1], fb.gbuffer[2]);
        auto& alt = d.framebuffers[other];
        alt.gbuffer = fb.gbuffer;
        alt.gbuffer[3] = primaryMaterial->view;
        alt.fiberSerial = d.images[primaryMaterial->image].serial;
        require(!resolve(), "ambiguous strand attachment accepted");
        fb.recordedFrame.store(d.frame.load() + 1);
        require(resolve(), "cached framebuffer hid the current strand attachment");
        alt.recordedFrame.store(d.frame.load() + 1);
        require(!resolve(), "conflicting current strand attachments accepted");
        auto setNext = reinterpret_cast<VkDescriptorSet>(uintptr_t(155));
        BoundSets next = sets;
        next.slots[1].handle = setNext;
        auto& nextBindings = d.sets[setNext].bindings;
        nextBindings = b;
        nextBindings[4] = v.fiber;
        nextBindings[4].image.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        auto resolveNext = [&] {
            Inputs input{};
            return input.resolve(d, sets, &next) && input.fiber.image.imageView == primaryFiber->view;
        };
        require(resolveNext(), "next cluster did not disambiguate strand views");
        BoundSets third = next;
        auto setThird = reinterpret_cast<VkDescriptorSet>(uintptr_t(156));
        auto table = reinterpret_cast<VkBuffer>(uintptr_t(157));
        third.slots[1].handle = setThird;
        auto& finalBindings = d.sets[setThird].bindings;
        finalBindings = nextBindings;
        auto& source = d.buffers[table];
        source.size = Inputs::profileBytes;
        source.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        Inputs resolved{};
        auto readProfiles = [&] { return resolved.resolve(d, sets, &next, &third); };
        require(readProfiles() && !resolved.profiles.buffer.buffer, "missing table must retain the default");
        finalBindings[28] = {SSBO, {}, {table, 0, Inputs::profileBytes}};
        require(readProfiles() && resolved.profiles.buffer.buffer == table, "material table missing");
        finalBindings[28].buffer.range -= 4;
        require(readProfiles() && !resolved.profiles.buffer.buffer, "short material table accepted");
        finalBindings[28].buffer.range += 4;
        source.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        require(readProfiles() && !resolved.profiles.buffer.buffer, "unsupported table copy");
        finalBindings[4].image.imageView = primaryMaterial->view;
        require(!readProfiles(), "table on an unrelated strand view accepted");
        d.buffers.erase(table);
        d.sets.erase(setThird);
        std::swap(nextBindings[10], nextBindings[11]);
        require(!resolveNext(), "deferred cluster accepted different lighting targets");
        std::swap(nextBindings[10], nextBindings[11]);
        nextBindings.erase(4);
        require(!resolveNext(), "deferred cluster did not require explicit strands");
        d.sets.erase(setNext);
        ++d.frame;
        require(!resolve(), "stale frame disambiguated the strand attachment");
        --d.frame;
        d.framebuffers.erase(other);
        d.framebuffers.erase(handle);
        require(!resolve(), "missing strand view accepted");
        b[4] = v.fiber;
        b[4].image.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        require(resolve(), "explicit strand view rejected");
        d.sets.erase(set0);
        d.sets.erase(set1);
        for (auto i : tracked) {
            d.views.erase(i->view);
            d.images.erase(i->image);
        }
    }
    void plane(float z, float edge, bool cutout = false, float back = 0, float cutoutZ = 3.f) {
        f.begin();
        auto cb = f.c.handle;
        Vec A = {-100, -100, 0.1f, z}, B = {edge, -100, 0.1f, z}, C = {edge, 100, 0.1f, z},
            D = {-100, 100, 0.1f, z};
        Vec triangle[6] = {A, B, C, A, C, D};
        vkCmdUpdateBuffer(cb, geo.stream.buffer, 0, sizeof(triangle), triangle);
        if (back) {
            for (auto& v : triangle)
                v[3] = back;
            vkCmdUpdateBuffer(cb, geo.stream.buffer, sizeof(triangle), sizeof(triangle), triangle);
        }
        if (cutout) {
            for (auto& v : triangle)
                v[3] = cutoutZ;
            vkCmdUpdateBuffer(cb, geo.stream.buffer, geo.maxTriangles * 48ull, sizeof(triangle), triangle);
        }
        barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        auto& r = f.c.raster;
        r.light = v.lighting.buffer;
        r.camera = v.camera.buffer;
        r.width = w;
        r.height = h;
        r.triangles = back ? 4 : 2;
        r.cutoutTriangles = cutout ? 2 : 0;
        r.draws = 1;
        geo.build(f.c);
        f.submit();
    }
    void menuLightScene() {
        // Aim a plane straight at one sphere. A uniformly emissive ball
        // subtends a disk with mean chord length 2/3 of its diameter.
        // At normal incidence the cosine-weighted projected disk is
        // pi r^2/d^2, and the grazing diffuse correction here is < 0.01%.
        std::array<Vec, 25> save{};
        std::copy_n(world, save.size(), save.data());
        auto previous = camera;
        auto previousMenu = restir.menuLights;
        auto count = cell[1];
        cell[1] = 0;
        restir.menuLights = 8;
        world[0] = {-.072416f, .6455f, -.76032f, 0};
        world[1] = {};
        world[6] = {998, -136, -1075, 1};
        world[15] = {350, 600, 0, 0};
        world[23] = {1.f / 390, 1.f / 490, 1.f / 750, 1};
        world[7] = world[8] = world[9] = {0, 0, 100, 0};
        render(6);
        require(average() == 0, "title lights outside the title set");
        std::copy_n(world[6].data(), 3, camera.position);
        world[15][0] = 20;
        render(6);
        require(average() == 0, "title lights without the title sky");
        world[15][0] = 350;
        render(6);
        constexpr double a = 128. / 255.;
        constexpr double exact = a * (1 - a + a / 1.51) / 6;
        std::cout << "area light " << average() << " reference " << exact << "\n";
        require(std::abs(average() - exact) < exact * .035, "sphere chord integral");
        render(14);
        require(average() == 0, "area lights in transport-off mode");
        std::copy_n(save.data() + 7, 3, world + 7);
        plane(1, 100);
        world[7] = world[8] = world[9] = {0, 0, 100, 0};
        render(6);
        require(average() == 0, "area light behind opaque wall");
        auto previousForge = restir.forgeLights;
        restir.forgeLights = 8u << 15;
        world[0] = {0, 1, 0, 0};
        world[11] = {};
        world[13][2] = 1;
        world[6] = {-623.4f, 17.4f, 350, 1};
        std::copy_n(world[6].data(), 3, camera.position);
        world[15] = {};
        render(6);
        require(average() == 0, "forge source behind opaque wall");
        std::copy_n(save.data() + 7, 3, world + 7);
        plane(4, 100);
        world[7] = world[8] = world[9] = {0, 0, 100, 0};
        render(6);
        require(average() > 0, "missing forge light in cavern");
        world[11][0] = 1;
        render(6);
        require(average() == 0, "forge source in unrelated sky");
        world[11][0] = 0;
        world[6][0] += 90;
        std::copy_n(world[6].data(), 3, camera.position);
        render(6);
        require(average() == 0, "forge source outside its region");
        restir.forgeLights = previousForge;
        auto previousColony = restir.colonyLights;
        restir.colonyLights = 8;
        world[0] = {-.556f, .469f, -.686f, 0};
        world[6] = {89.2f, 46.6f, -106.2f, 1};
        world[10] = {8.23f, 8.62f, 10.7f, 1};
        std::copy_n(world[6].data(), 3, camera.position);
        render(6);
        require(average() > 0, "missing mushroom light");
        world[0][0] = .556f;
        render(6);
        require(average() == 0, "mushroom light in unrelated region");

        // A diffuse bounce from z=1 sees two sources at different
        // distances. Sampling one by projected power must leave their
        // combined energy equal to the sum of the independent estimates.
        world[0][0] = -.556f;
        world[6] = {89, 46, -123, 1};
        std::copy_n(world[6].data(), 3, camera.position);
        std::copy_n(save.data() + 7, 3, world + 7);
        plane(1, 100);
        auto indirect = [&](u32 sources) {
            restir.colonyLights = sources;
            render(7, 12);
            return average();
        };
        auto dark = indirect(0);
        auto first = indirect(20), second = indirect(4 << 5);
        auto both = indirect(20 | (4 << 5));
        std::cout << "indirect area lights " << first << " + " << second << " vs " << both << " (background "
                  << dark << ")\n";
        require(first > dark && second > dark && std::abs(first + second - dark - both) < .1f * both,
                "secondary area selection energy");
        // The small rim source is linked to character hair alone.
        restir.colonyLights = 8u << 15;
        world[6] = {102.25f, 45.55f, -102.9f, 1};
        std::copy_n(world[6].data(), 3, camera.position);
        plane(4, 100);
        world[7] = world[8] = world[9] = {0, 0, 100, 0};
        auto rim = [&](u32 kind, u32 channel) {
            f.begin();
            clear(*primaryMaterial, {128.f / 255, .5f, 1, float(kind | (channel << 4)) / 255});
            f.submit();
            render(6);
            return average();
        };
        require(rim(5, 3) > 0 && rim(5, 0) == 0 && rim(3, 3) == 0 && rim(0, 3) == 0, "hair light linking");
        f.begin();
        clear(*primaryMaterial, {128.f / 255, 0, 0, 0});
        f.submit();
        restir.colonyLights = previousColony;
        std::copy(save.begin(), save.end(), world);
        camera = previous;
        restir.menuLights = previousMenu;
        cell[1] = count;
        plane(4, 100);
    }
    void skySlats(double openSky) {
        // At z=4 the receiver spans eight periods. Translate any direction
        // across the plane and exactly half its rays escape between slats.
        // Black slats make the reference exactly half the open sky integral.
        std::vector<Vec> triangles;
        for (int j = -48; j < 48; ++j) {
            float x = float(j);
            Vec a{x, -128, .1f, 3}, b{x + .5f, -128, .1f, 3}, c{x + .5f, 128, .1f, 3}, e{x, 128, .1f, 3};
            triangles.insert(triangles.end(), {a, b, c, a, c, e});
        }
        f.begin();
        auto cb = f.c.handle;
        vkCmdUpdateBuffer(cb, geo.stream.buffer, 0, triangles.size() * sizeof(Vec), triangles.data());
        barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        auto& r = f.c.raster;
        r.light = v.lighting.buffer;
        r.camera = v.camera.buffer;
        r.width = w;
        r.height = h;
        r.triangles = u32(triangles.size() / 3);
        r.cutoutTriangles = 0;
        r.draws = 1;
        geo.build(f.c);
        f.submit();
        auto sun = world[1];
        auto oldPolicy = restir.giReuse;
        bool multi = restir.multiBounce;
        restir.multiBounce = false;
        world[1] = {};
        // Compare policies on the same sequences regardless of which tests ran first.
        // Each sequence starts with cleared history and six warm-up frames.
        constexpr int rounds = 4;
        const u32 savedPass = restir.pass;
        for (int policy : {0, 1, 2, 3}) {
            restir.giReuse = policy;
            double result = 0, peak = 0, square = 0, pilots = 0;
            for (int sample = 0; sample < rounds; ++sample) {
                restir.pass = 512 + sample * 256;
                render(7, 6);
                // A stable image mean can conceal a few very bright samples.
                // Compare individual pixels after the same 12-frame integration
                // and keep the largest unfiltered sample as a separate diagnostic.
                std::vector<double> integrated(w * h);
                // Match pilotAt() to distinguish sampling at the original
                // receiver from shading another pixel with the same reservoir.
                auto pilot = [&](u32 id) {
                    u32 x = (id ^ (id >> 16)) * 0x7feb352du;
                    x = (x ^ (x >> 15)) * 0x846ca68bu;
                    u32 index = (x ^ (x >> 16)) + restir.pass - 1;
                    u32 i = id % restir.tilesX * restir.strideX, j = id / restir.tilesX * restir.strideY;
                    u32 spanX = std::min(w - i, restir.strideX), spanY = std::min(h - j, restir.strideY);
                    return (j + (index / spanX) % spanY) * w + i + index % spanX;
                };
                for (int j = 0; j < 12; ++j) {
                    render(7, 1, false);
                    auto pixels = static_cast<const u32*>(readback.ptr);
                    for (u32 i = 0; i < w * h; ++i) {
                        double v = red(pixels[i]) / openSky;
                        peak = std::max(peak, v);
                        integrated[i] += v / 12;
                    }
                    for (u32 i = 0; i < restir.tilesX * restir.tilesY; ++i)
                        pilots += red(pixels[pilot(i)]) / openSky;
                }
                for (double v : integrated) {
                    result += v;
                    square += (v - 0.5) * (v - 0.5);
                }
            }
            pilots /= rounds * 12 * restir.tilesX * restir.tilesY;
            double fraction = result / (rounds * w * h);
            double rms = std::sqrt(square / (rounds * w * h));
            std::cout << "sky between slats, policy=" << policy << " fraction=" << fraction
                      << " pilots=" << pilots << " rms=" << rms << " peak=" << peak << "\n";
            require(std::isfinite(fraction) && fraction >= 0, "sky visibility value");
            if (policy == 2) {
                require(std::abs(fraction - .5) < .03 && std::abs(pilots - .5) < .03,
                        "sky energy after visibility correction");
                require(peak < 4 && rms < .34, "unstable GI weights at visibility boundaries");
            }
        }
        restir.pass = savedPass;
        restir.giReuse = oldPolicy;
        restir.multiBounce = multi;
        world[1] = sun;
        plane(4, 100);
    }
    void refitQuality() {
        if (!geo.monitor.enabled)
            return;
        auto& r = f.c.raster;
        f.c.stats = {};
        auto draw = [&](float origin, float x, bool visible = true) {
            f.begin();
            eyeRows[13][0] = origin;
            std::array<Vec, 3 * 1024> vertices{};
            float z = visible ? .1f : 0.f;
            for (u32 j = 0; j < 1024; ++j) {
                float a = x - origin + (j % 32), b = float(j / 32);
                vertices[3 * j] = {a, b, z, 4};
                vertices[3 * j + 1] = {a + 1, b, z, 4};
                vertices[3 * j + 2] = {a, b + 1, z, 4};
            }
            vkCmdUpdateBuffer(f.c.handle, geo.stream.buffer, 0, sizeof(vertices), vertices.data());
            r.light = v.lighting.buffer;
            r.camera = v.camera.buffer;
            r.triangles = 1024;
            r.draws = 1;
            r.signature = 0xb3ed;
            geo.build(f.c);
            f.submit();
            return geo.age;
        };
        require(draw(0, 0) == 0 && draw(21, 0) == 1 && draw(-14, 0) == 2 && draw(0, 0) == 3,
                "view motion rebuilt the BLAS");
        require(draw(0, 12) == 4 && draw(0, 12) == 0, "missed a large world displacement");
        require(draw(0, 12, false) == 1 && draw(0, 12, false) == 0, "missed a retired surface");
        require(draw(0, 12) == 1 && draw(0, 12) == 0, "missed an activated surface");
        require(f.c.stats.displacements == 3, "missing displacement telemetry");
        f.c.stats = {};
        r.signature = 0;
        std::cout << "camera-invariant BLAS displacement, activation and retirement passed\n";
    }
    void temporal() {
        auto mass = [&] { return static_cast<u32*>(reservoir.ptr)[0] >> 24; };
        auto depth = [&](float z) {
            f.begin();
            clear(*primaryDepth, {z / 100, 0, 0, 0});
            f.submit();
        };
        auto lampA = lights[0], lampB = lights[5];
        auto origin = world[6];
        auto eye = camera.position[2];
        // Same receiver in world space. A depth-only comparison in the
        // current view would discard its history after this dolly.
        camera.position[2] += 0.6f;
        world[6][2] += 0.6f;
        lights[0][2] -= 0.6f;
        lights[5][2] -= 0.6f;
        depth(3.4f);
        render(6, 1, false);
        auto retained = mass();
        require(retained > 1, "camera-relative reprojection lost the receiver");
        depth(4);
        render(6, 1, false);
        require(mass() == 1, "prior depth accepted across a disocclusion");
        render(6, 3, false);
        require(mass() > 1, "stable light list failed to accumulate");
        // Both light buffer slots are now other emitters with the same IDs.
        lights[0][0] += 2;
        lights[5][0] += 2;
        render(6, 1, false);
        require(mass() == 1, "reused a remapped light index");
        camera.position[2] += 5;
        render(6, 1, false);
        require(restir.cameraCut && !restir.permitHistory && mass() == 1, "camera cut did not reset");
        std::cout << "camera dolly retained M=" << retained << " disocclusion and light remap rejected\n";
        lights[0] = lampA;
        lights[5] = lampB;
        world[6] = origin;
        camera.position[2] = eye;
    }
    void sparseCluster(double reference) {
        // Test the production budget against an uneven stride. Every slot
        // is the only contributing light once, including both boundaries.
        auto savedIndices = v.indices;
        auto savedLights = v.lights;
        auto savedCount = cell[1];
        auto savedBudget = restir.candidates;
        constexpr u32 count = 9;
        auto slots = static_cast<u32*>(buffer(v.indices, sizeof(u32) * count));
        auto cluster = static_cast<Vec*>(buffer(v.lights, sizeof(Vec) * 5 * count));
        for (u32 j = 0; j < count; ++j) {
            slots[j] = j;
            std::copy_n(lights, 5, cluster + 5 * j);
            cluster[5 * j + 1] = {};
        }
        cell[1] = count;
        restir.candidates = 4;
        double first = 0, pooled = 0;
        auto history = static_cast<const u32*>(reservoir.ptr);
        for (u32 j = 0; j < count; ++j) {
            cluster[5 * j + 1] = lights[1];
            render(6, 1, j == 0);
            double start = average();
            require(std::abs(start - reference) < .08 * reference, "DI missed an emitter stratum");
            for (u32 p = 0; p < w * h; ++p)
                require((history[4 * p] >> 24) == 1, "changed cluster retained samples");
            render(6, 7, false);
            double last = average();
            require((history[0] >> 24) > 1 && std::abs(last - reference) < .055 * reference,
                    "DI reuse in a sparse cluster");
            first += start / count;
            pooled += last / count;
            cluster[5 * j + 1] = {};
        }
        std::cout << "sparse DI 4 of 9, reference=" << reference << " initial=" << first
                  << " reused=" << pooled << "\n";
        require(std::abs(first - reference) < .025 * reference &&
                    std::abs(pooled - reference) < .025 * reference,
                "sparse cluster energy");
        cell[1] = savedCount;
        v.lights = savedLights;
        v.indices = savedIndices;
        restir.candidates = savedBudget;
    }
    void lightSlotHint() {
        // Force a tag collision and isolate one temporal sample per pixel.
        // Slot 65 and slot 1 have the same low six bits. Only slot 65 lights
        // the receiver, so trusting the truncated position loses energy.
        auto savedIndices = v.indices;
        auto savedLights = v.lights;
        // Leave the random sequence of the later lighting comparisons intact.
        const auto savedPass = restir.pass;
        auto count = cell[1], tag = cell[3];
        auto spatial = restir.spatial, budget = restir.candidates;
        constexpr u32 n = 66, bright = 65;
        auto slots = static_cast<u32*>(buffer(v.indices, n * sizeof(u32)));
        auto cluster = static_cast<Vec*>(buffer(v.lights, n * 5 * sizeof(Vec)));
        for (u32 j = 0; j < n; ++j) {
            slots[j] = j;
            std::copy_n(lights, 5, cluster + 5 * j);
            if (j != bright)
                cluster[5 * j + 1] = {};
        }
        cell[1] = n;
        cell[3] = 0x50543210u;
        restir.spatial = 0;
        restir.candidates = 4;
        auto history = static_cast<const u32*>(reservoir.ptr);
        render(6);
        std::vector<u32> lit;
        for (u32 i = 0; i < w * h; ++i)
            if (history[4 * i + 1])
                lit.push_back(i);
        require(!lit.empty(), "long light list lacks a lit sample");
        auto verify = [&](u32 slot, u32 mass) {
            for (auto i : lit) {
                u32 entry = history[4 * i];
                require(history[4 * i + 1] && (entry & 0x3ffffu) == (0x10000u | bright) &&
                            ((entry >> 18) & 63) == (slot & 63) && entry >> 24 == mass,
                        "light list position confused with emitter identity");
            }
        };
        verify(bright, 1);
        render(6, 1, false);
        verify(bright, 2);
        std::swap(slots[bright], slots[7]);
        render(6, 1, false);
        verify(7, 3);
        // Keep the emitter alive in the buffer, but remove it from this
        // cell. The same tag and in-range slot must not authorize its reuse.
        std::swap(slots[bright], slots[7]);
        cell[1] = n - 1;
        render(6, 1, false);
        require(average() == 0, "removed light survived a tag collision");
        for (auto i : lit)
            require((history[4 * i] >> 24) == 1, "removed light retained proposal mass");
        std::cout << "long light lists, moved entries and removed emitters passed\n";
        v.indices = savedIndices;
        v.lights = savedLights;
        cell[1] = count;
        cell[3] = tag;
        restir.pass = savedPass;
        restir.spatial = spatial;
        restir.candidates = budget;
    }
    void sparseDirect() {
        // Only one candidate has support on the receiver. A zero estimate
        // is still a draw. Reusing only the bright half biases later frames.
        auto sun = world[1], a = lights[1], b = lights[6];
        auto budget = restir.candidates;
        world[1] = lights[6] = {};
        restir.candidates = 2;
        render(6);
        double exact = average();
        restir.candidates = 1;
        double first = 0, pooled = 0;
        constexpr int rounds = 8;
        for (int i = 0; i < rounds; ++i) {
            render(6);
            first += average();
            render(6, 7, false);
            pooled += average();
        }
        first /= rounds;
        pooled /= rounds;
        std::cout << "sparse DI enumeration=" << exact << " initial=" << first << " reused=" << pooled
                  << "\n";
        require(exact > 0 && std::abs(first - exact) < .02 * exact && std::abs(pooled - exact) < .03 * exact,
                "partial DI ignored zero-weight samples");
        lights[1] = {};
        render(6, 1, false);
        require(average() == 0, "extinguished lamps left direct light");
        auto data = static_cast<u32*>(reservoir.ptr);
        for (u32 j = 0; j < w * h; ++j)
            require((data[4 * j] >> 24) == 1, "changed light list accepted partial history");
        render(6, 3, false);
        require(average() == 0 && (data[0] >> 24) > 1, "dark receiver lost its history");
        lights[1] = a;
        render(6, 1, false);
        for (u32 j = 0; j < w * h; ++j)
            require((data[4 * j] >> 24) == 1, "new lamp inherited dark history");
        require(std::abs(average() - exact) < .04 * exact, "relit lamp did not recover");
        sparseCluster(exact);
        lightSlotHint();
        lights[6] = b;
        world[1] = sun;
        restir.candidates = budget;
    }
    // The global emitter header should win over the receiver's cluster,
    // including an empty global list. A raw or truncated list must fall
    // back to the full local counts. Use sky paths to isolate the domain
    // from changes in the lamps sampled at finite vertices.
    void checkSourceDomain() {
        GpuBuffer samples{d};
        require(samples.create(restir.history[0].indirect.size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true),
                "source domain readback");
        auto saved = v.indices;
        std::array<u32, 4> cluster;
        std::copy_n(cell, 4, cluster.begin());
        auto list = static_cast<u32*>(buffer(v.indices, sizeof(u32) * 5));
        list[1] = list[2] = list[3] = 0;
        list[4] = 1;
        cell[0] = 3;
        auto domain = [&](u32 local, u32 global, bool header) {
            cell[1] = local;
            cell[3] = header ? 0x50543210u : 0;
            list[0] = global;
            render(7, 1, true, false, &samples);
            auto words = static_cast<const u32*>(samples.ptr);
            for (u32 j = 0; j < restir.tilesX * restir.tilesY; ++j)
                if (words[8 * j + 7] & 512)
                    return words[8 * j + 3] >> 16;
            throw std::runtime_error("missing sky sample for source domain");
        };
        auto empty = domain(0, 2, false);
        auto one = domain(1, 2, false);
        auto two = domain(2, 0, false);
        require(empty != one && one != two && two != empty, "ignored local source counts");
        require(domain(1, 2, true) == two && domain(1, 0, true) == empty,
                "GI domain changed with the local cluster");
        require(domain(1, 3, true) == one, "accepted a truncated global emitter list");
        std::copy_n(cluster.begin(), 4, cell);
        v.indices = saved;
    }
    void checkPilots() {
        if (!restir.hasGIQueue)
            return;
        const bool savedQueue = restir.queueGI, savedRoulette = restir.roulette;
        const bool fixed = restir.specializedGI();
        if (envInt("BG3PT_SPECIALIZE_GI", 1) && envInt("BG3PT_GI_REUSE", 2) == 2 &&
            envInt("BG3PT_SPATIAL", 1) == 1)
            require(fixed, "missing specialized GI pair");
        if (fixed) {
            for (int policy : {0, 1, 3}) {
                restir.giReuse = policy;
                require(!restir.specializedGI(), "ignored live GI reuse change");
            }
            restir.giReuse = 2;
            for (u32 budget : {0u, 2u, 4u}) {
                restir.spatial = budget;
                require(!restir.specializedGI(), "ignored live GI spatial change");
            }
            restir.spatial = 1;
            if (restir.resolveTiles3) {
                for (auto stride : {&restir.strideX, &restir.strideY}) {
                    *stride = 2;
                    require(!restir.specializedGI(), "ignored live pilot layout change");
                    *stride = 3;
                }
            }
            require(restir.specializedGI(), "GI specialization did not recover");
        }
        const auto first = restir.pass;
        const auto previous = restir.previous;
        const auto frame = camera.frame;
        // The final image can hide a damaged path if a neighbour
        // supplies the same radiance. Check each packed pilot too,
        // including visibility data, age, mass and proposal weight.
        GpuBuffer samples{d};
        require(samples.create(restir.history[0].indirect.size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true),
                "indirect history readback");
        auto capture = [&](bool queued, int frames) {
            restir.queueGI = queued;
            restir.pass = first;
            restir.previous = previous;
            camera.frame = frame;
            render(7, frames, true, false, &samples);
            auto pixels = static_cast<const u32*>(readback.ptr);
            auto pilots = static_cast<const u32*>(samples.ptr);
            require(average() > 0, "pilot compaction fixture was black");
            return std::pair{std::vector<u32>(pixels, pixels + w * h),
                             std::vector<u32>(pilots, pilots + samples.size / sizeof(u32))};
        };
        // Keep every eligible continuation first, then use roulette and
        // reservoir reuse across frames.
        for (int frames : {1, 4}) {
            restir.roulette = frames != 1;
            auto plain = capture(false, frames);
            auto queued = capture(true, frames);
            require(plain.first == queued.first, "compaction changed indirect pilot paths");
            require(plain.second == queued.second, "compaction changed packed GI reservoirs");
            if (fixed) {
                // Reject the whole pair if either specialized kernel is unavailable.
                Kernel saved{d};
                auto& stage = frames == 1 ? restir.giPrepareFull : restir.giFinishFull;
                std::swap(saved.pipeline, stage.pipeline);
                require(!restir.specializedGI(), "accepted an incomplete GI pair");
                auto dynamic = capture(true, frames);
                std::swap(saved.pipeline, stage.pipeline);
                require(dynamic == queued, "specialization changed GI radiance or reservoirs");
            }
        }
        restir.queueGI = savedQueue;
        restir.roulette = savedRoulette;
        std::cout << "compact GI pilots match inline radiance and reservoirs on " << w << "x" << h << "\n";
    }
    void checkReflections(u32 first) {
        f.begin();
        clear(*primaryMaterial, {0.1f, 0.5f, 0, 0});
        f.submit();
        restir.roulette = false;
        restir.glossyRoulette = false;
        restir.compact = false;
        restir.pass = first;
        render(7, 1, true, true);
        auto pixels = static_cast<const u32*>(readback.ptr);
        require(average() > 0, "reflection queue fixture was black");
        std::vector<u32> reference(pixels, pixels + w * h);
        restir.compact = true;
        restir.pass = first;
        render(7, 1, true, true);
        require(pixels[w * h + 7] > groups(w * h, 8), "missing continuation queue overflow");
        require(std::equal(reference.begin(), reference.end(), pixels),
                "compaction changed the reflected path sample");
    }
    void readGuidePixel(GpuImage& guide) {
        f.begin();
        auto cb = f.c.handle;
        guide.transition(cb, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageOffset = {int(w / 2), int(h / 2), 0};
        copy.imageExtent = {1, 1, 1};
        vkCmdCopyImageToBuffer(cb, guide.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer, 1,
                               &copy);
        guide.transition(cb, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
    }
    void indirectSpot() {
        // Camera surface at +4, a mirror-facing diffuse wall at +2 and a
        // spotlight in between. The spot points away from the first bounce.
        // Only a second diffuse scattering event can reach its lit surface.
        auto saved = lights[0], axis = lights[2], power = lights[1];
        cell[1] = 1u << 12;
        lights[0] = {0, 0, 3, 0.04f};
        lights[1] = {512, 512, 512, 0.01f};
        lights[2] = {0, 0, 1, 0.1f};
        plane(2, 100, false, 4);
        restir.multiBounce = false;
        render(7, 4);
        require(average() < 0.0001f, "unlit wall received directional spill");
        restir.multiBounce = true;
        render(7, 4);
        float received = average();
        std::cout << "two finite bounces to spot=" << received << "\n";
        require(received > 0.02f && received < 1.f, "second finite bounce");
        // Compare equal sets of seeds with no temporal history. The
        // spotlight is invisible to every path that stops at the wall.
        const bool savedRoulette = restir.roulette;
        const u32 first = restir.pass;
        auto mean = [&](bool useRoulette) {
            restir.roulette = useRoulette;
            restir.pass = first;
            double sum = 0;
            constexpr int frames = 64;
            for (int j = 0; j < frames; ++j) {
                render(7);
                sum += average();
            }
            return sum / frames;
        };
        double full = mean(false), thinned = mean(true);
        restir.roulette = savedRoulette;
        std::cout << "spot indirect mean=" << full << " roulette=" << thinned << "\n";
        require(full > .02 && std::abs(thinned - full) < full * .065, "diffuse continuation probability");
        checkPilots();
        // A smooth dielectric reflects the same unlit wall. Any light
        // in the specular output must survive the extra diffuse bounce.
        // Check the compensation and the number of paths reaching the wall.
        const bool savedGlossy = restir.glossyRoulette;
        const bool savedCompact = restir.compact;
        checkReflections(first);
        auto reflected = [&](bool thin) {
            restir.roulette = restir.glossyRoulette = thin;
            restir.pass = first;
            double sum = 0;
            constexpr int frames = 96;
            for (int j = 0; j < frames; ++j) {
                render(7, 1, true, true);
                auto counts = static_cast<const u32*>(readback.ptr) + w * h;
                require(counts[3] == w * h, "missing reflection tasks");
                sum += average();
            }
            return sum / frames;
        };
        double reflectedFull = reflected(false), reflectedThin = reflected(true);
        std::cout << "spot reflected mean=" << reflectedFull << " roulette=" << reflectedThin << "\n";
        require(reflectedFull > .0001 && std::abs(reflectedThin - reflectedFull) < reflectedFull * .07,
                "reflection continuation probability");
        restir.roulette = savedRoulette;
        restir.glossyRoulette = savedGlossy;
        // Reflection distance belongs to the queued primary ray, even
        // when the wall itself returns no light. Moving the wall out
        // of view must replace the old hit with the FP16 miss value.
        restir.multiBounce = false;
        for (int mode : {7, 8}) {
            auto distance = [&] {
                render(mode);
                readGuidePixel(g.distance);
                return *static_cast<const uint16_t*>(readback.ptr);
            };
            auto hit = distance();
            plane(4, -100);
            auto miss = distance();
            std::cout << "reflection distance " << mode << " wall=" << hit << " miss=" << miss << "\n";
            // The camera surface is two units from the wall. Accept
            // distances between 1.5 and 3 for the rough reflection.
            require(hit > 0x3e00 && hit < 0x4200 && miss == 0x7bff, "invalid reflection distance guide");
            plane(2, 100, false, 4);
        }
        restir.multiBounce = true;
        restir.compact = savedCompact;
        f.begin();
        clear(*primaryMaterial, {128.f / 255, 0, 0, 0});
        f.submit();
        // A disabled or reassigned emitter can keep exactly the same slot
        // and type. Indirect energy from *either* vertex must be retired on
        // the first frame, even when the light count does not change.
        for (int vertex : {2, 3}) {
            lights[2] = {0, 0, vertex == 2 ? -1.f : 1.f, 0.1f};
            lights[1] = {512, 512, 512, 0.01f};
            render(7, 5);
            auto before = average();
            require(before > 0.01f, "spot setup for secondary history");
            lights[1] = {0, 0, 0, 0.01f};
            render(7, 1, false);
            std::cout << "spot vertex " << vertex << " before=" << before << " disabled=" << average()
                      << "\n";
            require(restir.permitHistory && average() == 0, "disabled spot remained in the indirect history");
            lights[1] = {512, 512, 512, 0.01f};
            render(7, 4);
            require(average() > 0.01f, "spot re-enable");
            lights[0][0] += 1000;
            render(7, 1, false);
            require(restir.permitHistory && average() == 0, "moved spot remained in the indirect history");
            lights[0][0] -= 1000;
        }
        render(7, 5);
        lights[0] = saved;
        lights[1] = power;
        lights[2] = axis;
        cell[1] = 0;
        render(7, 1, false);
        require(average() == 0, "deleted spot remained in the temporal reservoir");
        render(7, 4);
        require(average() == 0, "light left in secondary history");
    }
    void resize() {
        Renderer r{d};
        Command recorded{};
        auto pending = r.resolution(0, 0, false);
        require(!r.inputSize && !r.useRR && !r.enabled, "premature RR activation");
        auto epoch = r.resolution(96, 64, true, 96, 64, pending);
        require(r.matches(96, 64) && r.useRR, "input extent");
        r.active = std::make_shared<Targets>(d);
        require(r.active->guides.create(96, 64), "resize resource");
        recorded.retain(r.active);
        recorded.retain(r.active);
        std::weak_ptr<Targets> old = r.active;
        auto next = r.resolution(128, 96, true);
        require(!r.resolution(96, 64, true, 96, 64, pending), "stale RR activation");
        r.disable(epoch);
        require(r.matches(128, 96) && !r.active && r.useRR && !r.enabled, "out-of-order feature release");
        require(!old.expired() && recorded.targets.size() == 1, "premature release");
        recorded.reset();
        require(old.expired(), "resize resources did not retire");
        r.disable(next);
        require(!r.inputSize && !r.useRR, "feature shutdown");
        if (!std::getenv("BG3PT_PERFORMANCE")) {
            const auto prior = d.gameBuild;
            d.gameBuild = 7854485;
            r.resolution(2560, 1440, true, 2560, 1440);
            require(!r.performance, "native 1440p inherited the 4K sampling profile");
            r.active = std::make_shared<Targets>(d);
            r.active->guides.width = 2560;
            r.active->guides.height = 1440;
            r.resolution(2560, 1440, true, 3840, 2160);
            require(r.performance && !r.active, "4K Quality retained the native resolution history");
            r.resolution(3840, 2160, true, 3840, 2160);
            require(!r.performance, "4K DLAA inherited the upscaling profile");
            r.disable(r.generation);
            d.gameBuild = prior;
        }
        std::cout << "resize and history retirement passed\n";
    }
    void emitterScene() {
        // One cell with two point sources, one projector, one fog volume
        // and dummy probe counts. Remove the second source from the frustum
        // to exercise the global list and force a separate overflow case.
        Descriptor cells{}, ids{}, cfg{}, volumes{}, projector{};
        auto head = static_cast<u32*>(buffer(cells, 16));
        auto list = static_cast<u32*>(buffer(ids, 64 * 4));
        auto counts = static_cast<u32*>(buffer(cfg, 32, UBO));
        counts[0] = counts[1] = std::bit_cast<u32>(1.f);
        counts[2] = 2;
        counts[4] = 1;
        counts[5] = 12;
        counts[6] = 1;
        counts[7] = 64;
        auto fog = static_cast<Vec*>(buffer(volumes, 144));
        fog[0] = {10, 100, 0, 0};
        auto proj = static_cast<Vec*>(buffer(projector, 128));
        proj[3][3] = proj[4][3] = proj[5][3] = 0.5f;
        auto& c = f.c;
        // These are tracker keys only. No opaque test handles are ever
        // passed down the Vulkan dispatch chain.
        auto set0 = reinterpret_cast<VkDescriptorSet>(uintptr_t(111));
        auto set1 = reinterpret_cast<VkDescriptorSet>(uintptr_t(112));
        c.csSets.slots[0].handle = set0;
        c.csSets.slots[1].handle = set1;
        d.sets[set0].bindings = {{1, v.lighting}, {2, v.camera}, {4, v.viewport}};
        d.sets[set1].bindings = {{42, v.params}, {3, cfg},   {28, v.lights}, {32, projector},
                                 {4, volumes},   {0, cells}, {1, ids}};
        for (auto& b : buffers) {
            if (b->buffer != cfg.buffer.buffer && b->buffer != v.params.buffer.buffer)
                continue;
            d.buffers[b->buffer] = {21, b->size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, b->memory};
            d.memories[b->memory] = {b->size, static_cast<std::byte*>(b->ptr), 0, b->size};
        }
        auto run = [&]() {
            f.begin();
            require(restir.assign(c), "emitter grid input validation");
            barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            require((head[3] >> 16) == 0x5054 && list[0] == 2 && !list[1] && list[2] == 1 && list[3] == 0 &&
                        list[4] == 1 && list[5] == 0 && list[6] == 0,
                    "global emitter list");
        };
        run();
        auto tag = head[3];
        auto savedPower = lights[6];
        lights[6] = {};
        run();
        require(head[3] != tag, "unselected light status missing from grid identity");
        lights[6] = savedPower;
        run();
        require(head[3] == tag, "unstable grid identity");
        require(head[0] == 7 && head[1] == 2 && head[2] == 1025 && list[7] == 0 && list[8] == 1 &&
                    list[9] == 0 && list[10] == 0,
                "cell contents");
        lights[5][0] = 2000;
        run();
        require(head[0] == 7 && head[1] == 1 && head[2] == 1025 && list[7] == 0 && list[8] == 0 &&
                    list[9] == 0,
                "emitter culling and fog offset");
        counts[7] = 8;
        run();
        require(head[0] == 3 && head[1] == 2 && head[2] == 1025 && head[3] != tag, "overflow fallback");
        lights[5][0] = 1;
        run();
        require(head[3] == tag, "equivalent local and global lists have different tags");
        // A cell behind the camera should see a near point and a projector
        // without sampling a distant spot. The shared prefix still holds
        // all emitters and media for history and fallback lookups.
        constexpr u32 bounceWords = 32 * 4096;
        Descriptor wide{}, dense{};
        auto extended = static_cast<u32*>(buffer(wide, (bounceWords + 128) * 4));
        auto local = static_cast<Vec*>(buffer(dense, 32 * 80));
        d.sets[set1].bindings.at(1) = wide;
        d.sets[set1].bindings.at(28) = dense;
        const bool previousGrid = restir.bounceGrid;
        restir.bounceGrid = true;
        counts[2] = 1;
        counts[3] = 1;
        counts[7] = bounceWords + 128;
        local[0] = {0, 0, -2, 2};
        local[5] = {12, 0, -2, 2};
        auto buildGrid = [&]() {
            f.begin();
            require(restir.assign(c), "indirect light grid");
            barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
        };
        buildGrid();
        require(extended[0] == 1 && extended[1] == 1 && extended[2] == (1u | (7u << 16)) &&
                    extended[3] == 0 && extended[4] == 1 && extended[5] == 0 && extended[6] == 0,
                "indirect grid overwrote global lights or media");
        require(head[0] == 7 + bounceWords && head[2] == 1025, "frustum list offset after indirect grid");
        auto at = [&](u32 x, u32 y, u32 z) {
            return extended + (extended[2] >> 16) + 32 * (x + 16 * (y + 16 * z));
        };
        auto nearPoint = at(8, 8, 6), nearSpot = at(11, 8, 6), farCorner = at(0, 0, 0);
        require(nearPoint[0] == (1u | (2u << 16)) && nearPoint[1] == 0 && nearPoint[2] == 0,
                "offscreen point and projector");
        require(nearSpot[0] == ((1u << 8) | (2u << 16)) && nearSpot[1] == 1 && nearSpot[2] == 0,
                "offscreen spot and projector");
        require(farCorner[0] == (1u << 16) && farCorner[1] == 0, "projector-only bounce cell");
        // Even a completely empty cell must replace the previous list.
        proj[3][3] = 2;
        buildGrid();
        require(*farCorner == 0, "stale offscreen emitter after moving a projector");
        counts[2] = 32;
        counts[3] = 0;
        for (int i = 0; i < 32; ++i)
            local[5 * i] = {0, 0, 0, .01f};
        buildGrid();
        require((extended[2] >> 16) == 37 && *at(8, 8, 6) == ~0u, "dense bounce cell truncated its list");
        restir.bounceGrid = false;
        buildGrid();
        require(extended[2] == 1 && head[0] == 37, "stale bounce table after disabling grid");
        restir.bounceGrid = previousGrid;
        d.sets.erase(set0);
        d.sets.erase(set1);
        for (auto& b : buffers) {
            d.buffers.erase(b->buffer);
            d.memories.erase(b->memory);
        }
        c.csSets = {};
        std::cout << "light culling, media, off-camera sampling and overflow passed\n";
    }
    void texturedPlane(float cardDepth = 3.f, u32 cutoff = 0, u32 leftAlpha = 0, u32 rightAlpha = 255) {
        // A two-texel virtual texture, transparent on its left half. The
        // physical image is offset one page to the right in a 2-page pool.
        GpuImage page{d}, pool{d};
        GpuBuffer stage{d};
        require(page.create(1, 1, VK_FORMAT_R32G32B32A32_SFLOAT) &&
                    pool.create(4, 1, VK_FORMAT_R8G8B8A8_UNORM) &&
                    stage.create(16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true),
                "texture inputs");
        VkImageViewCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ci.image = pool.image;
        ci.format = pool.format;
        ci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        VkImageView array{};
        require(d.vk.CreateImageView(d.handle, &ci, nullptr, &array) == VK_SUCCESS, "pool view");
        auto data = static_cast<u32*>(stage.ptr);
        data[0] = data[1] = 0xff001111;
        data[2] = 0x000000ff | (leftAlpha << 24);
        data[3] = 0x0000ff00 | (rightAlpha << 24);
        Descriptor meta{};
        auto info = static_cast<Vec*>(buffer(meta, 128));
        info[2] = {1, 1, 0, 0};
        info[3] = {1, 1, 2202, 0};
        info[4] = {0.5f, 1, 0, 0};
        f.begin();
        auto cb = f.c.handle;
        // The hardware page table stores integer bits in a float image.
        clear(page, {std::bit_cast<float>(16384u), 0, 0, 0});
        pool.transition(cb, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {4, 1, 1};
        d.vk.CmdCopyBufferToImage(cb, stage.buffer, pool.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        auto& batch = f.c.raster.textures;
        batch = std::make_shared<TextureBatch>();
        batch->updates.push_back({meta.buffer,
                                  page.descriptor(),
                                  {nullptr, array, VK_IMAGE_LAYOUT_GENERAL},
                                  {{0, 0, 1, 1}, 0, cutoff, 256},
                                  1});
        geo.textures.upload(f.c);
        float uv[][2] = {{-12, 0}, {13, 0}, {13, 0}, {-12, 0}, {13, 0}, {-12, 0}};
        d.vk.CmdUpdateBuffer(cb, geo.scratch.buffer, 24ull * geo.maxTriangles, sizeof(uv), uv);
        barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        f.submit();
        d.vk.DestroyImageView(d.handle, array, nullptr);
        batch = std::make_shared<TextureBatch>();
        batch->track(0, 2, false, 0);
        batch->track(geo.maxTriangles, 2, true, 1);
        batch->mapped = 2;
        plane(4, 100, true, 0, cardDepth);
        batch.reset();
    }
    void textureScene() {
        texturedPlane();
        render(6);
        float left = average(0, w / 2), right = average(w / 2, w);
        std::cout << "texture alpha transparent=" << left << " opaque=" << right << "\n";
        require(fullyLit(left) && right < 0.003f, "virtual texture alpha and UV interpolation");
        // Trace both sides of each 8-bit boundary, including the
        // ordinary half-alpha path after a tree material used the slot.
        for (u32 cutoff : {57u, 85u, 0u}) {
            const u32 first = cutoff ? cutoff : 128u;
            texturedPlane(3.f, cutoff, first - 1, first);
            render(6);
            require(fullyLit(average(0, w / 2)) && average(w / 2, w) < .003f,
                    "virtual texture alpha boundary");
        }
        // A fallen leaf sits a few millimetres above the paving. Treating
        // a depth near the card as proof of coverage casts a solid outline.
        texturedPlane(3.994f);
        render(6);
        left = average(0, w / 2);
        right = average(w / 2, w);
        std::cout << "contact alpha transparent=" << left << " opaque=" << right << "\n";
        require(fullyLit(left) && right < .003f, "transparent contact shadow");
        // Exercise the visibility query, not just the atlas writer.
        // On this contact plane a missing texel falls back to depth,
        // which accepts the card. Transparent texels must still pass.
        for (u32 rgba : {0x01ffffffu, 0x7fffffffu, 0x80000000u, 0xffffffffu}) {
            f.begin();
            auto cb = f.c.handle;
            d.vk.CmdFillBuffer(cb, geo.textures.atlas.buffer, TextureCache::offset(1),
                               TextureCache::offset(2) - TextureCache::offset(1), rgba);
            barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            f.submit();
            render(6);
            float light = average();
            require(rgba >> 31 ? light < .003f : fullyLit(light), "alpha cutoff at a depth contact");
        }
        // The ordering and wind tests below use the original split card.
        texturedPlane(3.994f);
        if (geo.ordered) {
            reorderedCutouts();
            visibilityRefit();
            windFeedback();
        }
    }
    void windFeedback() {
        auto& c = f.c;
        auto& r = c.raster;
        auto& pool = geo.wind;
        require(pool.period == 3 && pool.size == 2, "test wind BLAS unavailable");
        const auto end = geo.maxTriangles + geo.maxCutouts;
        auto frame = [&](u32 tick, float x, bool front, bool refresh, bool update, bool reversed = false) {
            c.stats = {};
            r.textures = std::make_shared<TextureBatch>();
            r.rigid = std::make_shared<MeshBatch>();
            auto& m = *r.rigid;
            auto& wind = m.wind;
            m.cameraRead = true;
            m.origin = {x, 0, 0};
            if (tick == 0)
                geo.age = 180;
            wind.frame = 30 + tick;
            wind.time = Clock::time_point{} + std::chrono::milliseconds(16 * tick);
            f.begin();
            auto put = [&](u32 start, float pos, float z, bool textured) {
                Vec a = {-100 - pos, -100, .1f, z}, b = {100 - pos, -100, .1f, z};
                Vec e = {100 - pos, 100, .1f, z}, h = {-100 - pos, 100, .1f, z};
                Vec face[] = {a, b, e, a, e, h};
                vkCmdUpdateBuffer(c.handle, geo.scratch.buffer, geo.clipOffset() + start * 48ull,
                                  sizeof(face), face);
                if (textured) {
                    float uv[][2] = {{-12, 0}, {13, 0}, {13, 0}, {-12, 0}, {13, 0}, {-12, 0}};
                    vkCmdUpdateBuffer(c.handle, geo.scratch.buffer, start * 24ull, sizeof(uv), uv);
                }
            };
            put(0, 0, 4, false);
            r.textures->input[0].push_back({0, 2, 2, 6, 0, 0, 6});
            r.textures->track(0, 2, false, 0);
            r.triangles = 2;
            r.cutoutTriangles = 0;
            r.draws = 1;
            for (u32 j = 0; j < 2; j++) {
                const bool closer = (j == 0) != reversed;
                if (closer && !front)
                    continue;
                wind.source.matrices = closer ? 51 : 52;
                wind.source.shape.tile = 1;
                require(pool.schedule(m, 2, end, geo.maxCutouts), "failed to schedule wind group");
                const auto& job = wind.jobs.back();
                if (closer) {
                    require(job.input.has_value() == refresh && job.refit == update,
                            "wrong wind update mode");
                    if (!refresh)
                        require(job.translation[0] == -x, "wrong camera translation");
                }
                if (job.input) {
                    require(*job.input == end - wind.queued, "overlapping wind feedback ranges");
                    put(*job.input, x, closer ? 3.f : 8.f, true);
                }
                ++r.draws;
            }
            geo.build(c);
            f.submit();
            require(c.stats.cameraTriangles == 2 + wind.triangles &&
                        c.stats.maskedTriangles == wind.triangles,
                    "wind triangle accounting");
            require(geo.pool.instances.size() == 1 + wind.jobs.size(), "wind instance accounting");
            require(
                geo.pool.instances.front().instanceShaderBindingTableRecordOffset ==
                        geo.pool.instances.size() &&
                    (wind.jobs.empty() || !geo.pool.instances.back().instanceShaderBindingTableRecordOffset),
                "wind instances were tagged as hidden");
            for (u32 j = 0; j < wind.jobs.size(); ++j)
                require(geo.pool.instances[j + 1].instanceCustomIndex == wind.jobs[j].base,
                        "wind material lost its primitive offset");
            r.rigid.reset();
            r.textures.reset();
            render(6);
            const auto left = average(0, w / 2), right = average(w / 2, w);
            require(fullyLit(left) && (front && !x ? right < .003f : fullyLit(right)),
                    "incorrect wind coverage");
        };
        // The first slot is on phase zero. A camera move must carry its
        // old geometry offscreen, with the original UVs when we return.
        frame(0, 0, true, true, false);
        frame(1, 300, true, false, false, true);
        frame(2, 0, true, false, false);
        frame(3, 0, true, true, true, true);
        frame(4, 0, false, false, false);
        frame(5, 0, true, true, false);
        std::cout << "wind feedback camera, coverage and culling passed\n";
    }
    void visibilityRefit() {
        if (!geo.maxNewOpaque)
            return;
        auto& c = f.c;
        auto& r = c.raster;
        // This fixture specifically checks the mixed BLAS with two
        // independently growing tails. reorderedCutouts covers split opaque.
        const bool wasSplit = geo.splitOpaque;
        geo.splitOpaque = false;
        // Hold one surface fixed. A foreground opaque quad blocks the
        // left half and an alpha-tested quad blocks only the right half.
        // Entries can arrive in either order and disappear independently.
        auto frame = [&](u32 mask, bool reset = false) {
            c.stats = {};
            r.textures = std::make_shared<TextureBatch>();
            auto& data = *r.textures;
            r.triangles = r.cutoutTriangles = r.draws = 0;
            f.begin();
            auto add = [&](u32 key, bool alpha, float right, float depth) {
                Vec a = {-100, -100, .1f, depth}, b = {right, -100, .1f, depth};
                Vec e = {right, 100, .1f, depth}, h = {-100, 100, .1f, depth};
                Vec face[] = {a, b, e, a, e, h};
                u32 first = alpha ? geo.maxTriangles + r.cutoutTriangles : r.triangles;
                vkCmdUpdateBuffer(c.handle, geo.scratch.buffer, geo.clipOffset() + first * 48ull,
                                  sizeof(face), face);
                if (alpha) {
                    float uv[][2] = {{-12, 0}, {13, 0}, {13, 0}, {-12, 0}, {13, 0}, {-12, 0}};
                    vkCmdUpdateBuffer(c.handle, geo.scratch.buffer, first * 24ull, sizeof(uv), uv);
                }
                data.input[alpha].push_back({first, 2, 2, 6, key, 0, key});
                data.track(first, 2, alpha, alpha ? 1u : 0u);
                (alpha ? r.cutoutTriangles : r.triangles) += 2;
                ++r.draws;
            };
            if (mask & 1)
                add(4, false, 0, 3);
            add(55, false, 100, 4);
            if (mask & 2)
                add(1, true, 100, 3);
            if (reset)
                geo.age = 180;
            geo.build(c);
            f.submit();
            r.textures.reset();
            render(6);
            const float l = average(0, w / 2), h = average(w / 2, w);
            require((mask & 1 ? l < .003f : fullyLit(l)) && (mask & 2 ? h < .003f : fullyLit(h)),
                    "wrong occluder after visibility refit");
        };
        const bool batch = geo.batchBuilds;
        geo.batchBuilds = false;
        frame(0, true);
        frame(3);
        require(geo.bottomCommands == 3, "independent build reference");
        geo.batchBuilds = true;
        frame(0, true);
        frame(3);
        const auto alignment = VkDeviceSize(d.scratchAlignment);
        auto align = [&](VkDeviceSize value) { return (value + alignment - 1) & ~(alignment - 1); };
        const auto end = align(geo.scratch.address) + align(geo.sceneUpdateBytes) +
                         align(geo.maskedBuildBytes) + geo.opaqueBuildBytes;
        require(end > geo.scratch.address + geo.scratch.size || geo.bottomCommands == 1,
                "disjoint BLAS scratch ranges were serialized");
        std::cout << "camera bottom level commands 3 -> " << geo.bottomCommands << "\n";
        geo.batchBuilds = batch;
        require(geo.age == 1 && c.stats.entered == 4 && c.stats.enteredOpaque == 2 &&
                    geo.pool.instances.size() == 3 &&
                    geo.pool.instances[1].instanceCustomIndex == geo.maxTriangles &&
                    geo.pool.instances[2].instanceCustomIndex == 4096,
                "new opaque and masked draws rebuilt the stable mesh");
        frame(1);
        require(geo.age == 2 && geo.pool.instances.size() == 2 && c.stats.entered == 2,
                "stale masked geometry");
        frame(2);
        require(geo.age == 3 && !c.stats.enteredOpaque && geo.pool.instances.size() == 2,
                "stale opaque geometry");
        frame(0);
        require(geo.age == 4 && geo.pool.instances.size() == 1, "stale auxiliary instances");
        frame(3, true);
        frame(0);
        require(geo.age == 1 && c.stats.hidden == 4 && !c.stats.entered, "failed to retire old occluders");
        frame(3);
        require(geo.age == 2 && c.stats.hidden == 0, "return to full visibility");
        for (u32 j = 0; j < 12; ++j)
            frame(2);
        require(geo.age == 14 && c.stats.hidden == 2, "short run refit");
        frame(2);
        require(!geo.age && !c.stats.hidden && c.stats.rebuildCause == RebuildCause::Refresh,
                "failed to refresh long-lived holes");
        const auto limit = geo.maxNewOpaque;
        geo.maxNewOpaque = 1;
        frame(3);
        require(!geo.age && !c.stats.entered && geo.pool.instances.size() == 1 &&
                    c.stats.rebuildCause == RebuildCause::OpaqueSpace,
                "failed to rebuild on auxiliary overflow");
        geo.maxNewOpaque = limit;
        geo.splitOpaque = wasSplit;
        c.stats = {};
        r.signature = 0;
        std::cout << "camera visibility refits, disjoint masks, retirement and overflow passed\n";
    }
    void reorderedCutouts() {
        // The coverage pattern follows the foreground sheet as two draws
        // change places in the capture stream. An unused slot contains a
        // stale opaque triangle that must never appear in the BLAS.
        auto& r = f.c.raster;
        const auto capacity = geo.maxTransient;
        Command::Raster group{};
        require(!geo.transientDraw(group, true, 510, 850), "unclassified mesh became transient");
        for (auto program : {0xe9155f3cdd7f8825ull, 0xb65fcbdf1bf5e77cull}) {
            group.vertexHash = program;
            require(!geo.transientDraw(group, false, 510, 850), "opaque mesh entered the cutout stream");
            require(geo.transientDraw(group, true, 510, 850) == (capacity != 0),
                    "moving cutout group did not follow transient capacity");
        }
        for (u32 j = 0; j < (capacity ? 9u : 3u); ++j) {
            // Entries 3..7 move the foreground quad into the independent
            // stream, remove it for one frame and change optional geometry.
            // Entry 8 forces overflow back to a single combined BLAS.
            const bool split = j >= 3, removed = j == 6;
            if (j == 8)
                geo.maxTransient = 1;
            f.c.stats = {};
            f.begin();
            auto cb = f.c.handle;
            r.textures = std::make_shared<TextureBatch>();
            Vec A = {-100, -100, .1f, 4}, B = {100, -100, .1f, 4}, C = {100, 100, .1f, 4},
                D = {-100, 100, .1f, 4};
            Vec quad[] = {A, B, C, A, C, D};
            vkCmdUpdateBuffer(cb, geo.scratch.buffer, geo.clipOffset(), sizeof(quad), quad);
            r.textures->input[0].push_back({0, 2, 2, 6, 0, 0, 1});
            r.textures->track(0, 2, false, 0);
            auto first = geo.maxTriangles;
            auto draw = [&](bool front) {
                if (front && removed)
                    return;
                u32 count = front ? 2 : 1 + j % 2;
                r.textures->input[1].push_back({first, count, 2, front ? 6u : 3u, 1, j, 5, split && front});
                r.textures->track(first, count, true, front ? 1u : 0u);
                for (u32 i = 0; i < 6; ++i)
                    quad[i][3] = front || i >= count * 3 ? 3.f : 4.f;
                vkCmdUpdateBuffer(cb, geo.scratch.buffer, geo.clipOffset() + first * 48ull, sizeof(quad),
                                  quad);
                if (front) {
                    float l = j % 2 ? 13.f : -12.f, h = 1 - l;
                    float uv[][2] = {{l, 0}, {h, 0}, {h, 0}, {l, 0}, {h, 0}, {l, 0}};
                    vkCmdUpdateBuffer(cb, geo.scratch.buffer, first * 24ull, sizeof(uv), uv);
                }
                first += 2;
            };
            draw(j % 2 == 0);
            draw(j % 2 != 0);
            u32 moving = 0;
            if (split && !removed) {
                // A mass of animated triangles behind the receiver moves
                // farther than the displacement threshold each frame.
                std::vector<Vec> distant((1024 - (j % 2) * 2) * 3);
                moving = u32(distant.size() / 3);
                for (u32 k = 0; k < distant.size(); ++k) {
                    distant[k] = quad[k % 6];
                    distant[k][0] += 25.f * j;
                    distant[k][3] = 8.f;
                }
                vkCmdUpdateBuffer(cb, geo.scratch.buffer, geo.clipOffset() + first * 48ull,
                                  distant.size() * sizeof(Vec), distant.data());
                group.vertexHash = j % 2 ? 0xe9155f3cdd7f8825ull : 0xb65fcbdf1bf5e77cull;
                const bool animate = geo.transientDraw(group, true, moving * 3, moving);
                r.textures->input[1].push_back({first, moving, moving, moving * 3, 3, 0, 7, animate});
                r.textures->track(first, moving, true, 0);
                first += moving;
                moving += 2;
            }
            r.textures->mapped = removed ? 0u : 2u;
            r.triangles = 2;
            r.cutoutTriangles = first - geo.maxTriangles;
            r.draws = removed ? 2u : 3u + u32(split);
            geo.build(f.c);
            f.submit();
            r.textures.reset();
            const auto expected = j == 8 ? 0u : moving;
            // With both opaque triangles in their own BLAS this fixture
            // has just four stable masked triangles. Removing two exceeds
            // its 12.5% reuse budget, so a new reference is required at j=3.
            const bool retained = split && j != 8 && geo.maxNewOpaque && !geo.splitOpaque;
            require(geo.age == (j == 8               ? 0u
                                : split && !retained ? j - 3
                                                     : j) &&
                        f.c.stats.hidden == (retained ? 2u : 0u),
                    "permuted feedback required a rebuild");
            const bool separateOpaque = geo.splitOpaque && capacity && geo.maxNewOpaque && j != 8;
            if (separateOpaque)
                require(!geo.lastPrimitives && geo.pool.instances.back().instanceCustomIndex == 0 &&
                            geo.pool.instances.back().accelerationStructureReference == geo.newOpaque.address,
                        "separate opaque prefix at index zero");
            require(geo.transientTriangles == expected && f.c.stats.transientTriangles == expected &&
                        geo.pool.instances.size() == (expected ? 2u : 1u) + u32(separateOpaque) &&
                        (!expected || (geo.pool.instances[1].instanceCustomIndex ==
                                           geo.maxTriangles + (retained ? 4u : 2u) &&
                                       geo.pool.instances[1].mask == 1)),
                    "particle BLAS placement or fallback");
            render(6);
            float left = average(0, w / 2), right = average(w / 2, w);
            if (j % 2)
                std::swap(left, right);
            require(fullyLit(left) && (removed ? fullyLit(right) : right < .003f),
                    "permuted cutouts, padding or UV ownership");
        }
        geo.maxTransient = capacity;
        f.c.stats = {};
        r.signature = 0;
        std::cout << "reordered masked draws retained UVs and refitted twice\n";
        if (capacity)
            std::cout << "particle BLAS motion, retirement, opacity and overflow passed\n";
    }
    void proceduralScene() {
        auto& c = f.c;
        auto& r = c.raster;
        GpuImage noise{d};
        GpuBuffer material{d};
        require(noise.create(1, 1, VK_FORMAT_R8G8B8A8_UNORM) &&
                    material.create(96, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true),
                "coverage inputs");
        f.begin();
        clear(noise, {1, 1, 1, 1});
        d.images[noise.image] = {876, noise.format, noise.size, VK_IMAGE_USAGE_SAMPLED_BIT};
        d.views[noise.view] = {
            noise.image, noise.format, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, VK_IMAGE_VIEW_TYPE_2D};
        d.buffers[material.buffer] = {877, material.size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                      material.memory};
        d.memories[material.memory] = {material.size, static_cast<std::byte*>(material.ptr), 0,
                                       material.size};
        auto global = reinterpret_cast<VkDescriptorSet>(uintptr_t(845));
        auto set = reinterpret_cast<VkDescriptorSet>(uintptr_t(846));
        auto pipeline = reinterpret_cast<VkPipeline>(uintptr_t(847));
        auto& fs = d.pipelines[pipeline].fs;
        fs = std::make_shared<Shader>();
        static_assert(sizeof(testCoverage) % 4 == 0);
        fs->code.resize(sizeof(testCoverage) / 4);
        std::memcpy(fs->code.data(), testCoverage, sizeof(testCoverage));
        c.graphics = pipeline;
        c.gfxSets.slots[0].handle = global;
        c.gfxSets.slots[1].handle = set;
        d.sets[global].bindings = {{0, v.params}};
        auto u = static_cast<float*>(material.ptr);
        std::fill_n(u, 24, 0.f);
        u[4] = u[8] = 1;
        r.masked = true;
        r.alphaSource = Command::AlphaSource::Procedural;
        // A 2-triangle quad with separate material constants per triangle.
        // Leave the first feedback slot unused and emit the jobs in reverse.
        float data[6][9]{};
        data[1][0] = data[2][0] = data[4][0] = 1;
        d.vk.CmdUpdateBuffer(c.handle, geo.textures.attributes.buffer, TextureCache::mapBytes, sizeof(data),
                             data);
        f.submit();
        for (bool split : {false, true}) {
            r.textures = std::make_shared<TextureBatch>();
            auto& batch = *r.textures;
            batch.attributeCount = 3;
            r.masks = std::make_shared<Command::Cutouts>();
            r.visibleMasks = r.masks;
            for (u32 j : {1u, 0u}) {
                r.drawKey = 818 + j;
                r.attributeStart = j + 1;
                u[0] = split ? (j ? -.1f : 1.1f) : .5f;
                d.sets[set].bindings = {{0, {UBO, {}, material.descriptor()}},
                                        {1, {ReadImage, noise.descriptor()}}};
                geo.textures.rememberAlpha(c, r.drawKey, 1, 0);
                d.sets[set].bindings = {{1, {UBO, {}, material.descriptor()}}};
                geo.textures.matchAlpha(c, 1, 0);
                require(r.alphaInput && r.alphaInput->function, "coverage pairing");
                d.images[noise.image].serial++;
                require(!geo.textures.makeMap(c, geo.maxTriangles + j, 1), "stale coverage texture");
                d.images[noise.image].serial--;
                require(geo.textures.makeMap(c, geo.maxTriangles + j, 1) == TextureCache::mapTile,
                        "coverage map");
            }
            batch.track(0, 2, false, 0);
            batch.track(geo.maxTriangles, 2, true, TextureCache::mapTile);
            batch.mapped = 2;
            plane(4, 100, true);
            f.begin();
            barrier(d, c.handle, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy region{geo.maxTriangles * 48ull, 0, 96};
            d.vk.CmdCopyBuffer(c.handle, geo.stream.buffer, readback.buffer, 1, &region);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            auto out = static_cast<u32*>(readback.ptr);
            for (u32 j = 0; j < 2; ++j) {
                require(out[12 * j + 3] == 0x8003f, "coverage header");
                for (u32 bit = 0; bit < 64; ++bit) {
                    u32 x = bit % 8, y = bit / 8;
                    bool reflected = x + y >= 8;
                    // X of the two triangles is the sum of their barycentrics
                    // or the first barycentric alone, respectively.
                    bool expected = split ? j != 0
                                    : j   ? (reflected ? x < 4 : x >= 4)
                                          : (reflected ? x + y < 12 : x + y >= 4);
                    bool actual = (out[12 * j + 7 + 4 * (bit / 32)] >> (bit % 32)) & 1;
                    require(expected == actual, "procedural subtriangle");
                }
            }
            r.textures.reset();
            if (!split) {
                render(6);
                float left = average(0, w / 2), right = average(w / 2, w);
                std::cout << "procedural shadow transparent=" << left << " opaque=" << right << "\n";
                require(fullyLit(left) && right < .003f, "procedural coverage ray");
            }
        }
        // Only green paint enables the cutout. The Lodge material has
        // an extra object block before the scale and image. Use different
        // scales to verify both layouts all the way through UV packing.
        VkBufferCopy packed{geo.maxTriangles * 24ull, 0, 40};
        auto coords = static_cast<u32*>(readback.ptr);
        const auto previousVertex = r.vertexHash;
        for (bool object : {false, true}) {
            r.textures = std::make_shared<TextureBatch>();
            r.textures->attributeCount = 3;
            r.masks = std::make_shared<Command::Cutouts>();
            r.visibleMasks = r.masks;
            r.attributeStart = 1;
            r.vertexHash = object ? 0x6824a84447c6bca6ull : 0xc0db8e30b7675b26ull;
            r.alphaSource = Command::coverageMaterial(r.vertexHash,
                                                      object ? 0xc16a0743adbbc520ull : 0x153feccddd3bd443ull);
            const u32 first = object ? 1 : 0;
            d.sets[set].bindings = {{first, {UBO, {}, material.descriptor()}},
                                    {first + 1, {ReadImage, noise.descriptor()}}};
            u[0] = object ? .25f : .5f;
            r.drawKey = object ? 1295 : 295;
            geo.textures.rememberAlpha(c, r.drawKey);
            r.vertexHash = object ? 0x322f9b8e2edac748ull : 0x273057b5a1eb52d1ull;
            r.alphaSource = Command::coverageMaterial(r.vertexHash,
                                                      object ? 0x360113a50027cc17ull : 0xff769b9dd91a54aaull);
            geo.textures.matchAlpha(c);
            require(r.alphaSource == Command::AlphaSource::PaintedAlpha && r.alphaInput &&
                        r.alphaInput->ramp[0] == u[0],
                    "painted coverage pairing");
            ++d.images[noise.image].serial;
            require(!geo.textures.makeMap(c, geo.maxTriangles, 2), "stale painted texture");
            --d.images[noise.image].serial;
            require(geo.textures.makeMap(c, geo.maxTriangles, 2) == TextureCache::mapTile &&
                        r.textures->coordinates.size() == 1,
                    "painted triangle selector");
            const auto tile = r.textures->coordinates.front().layout.paintedTile;
            data[0][0] = 1.25f;
            data[0][1] = -.5f;
            data[2][3] = 1;
            data[4][2] = 1; // red alone is opaque
            f.begin();
            d.vk.CmdUpdateBuffer(c.handle, geo.textures.attributes.buffer, TextureCache::mapBytes,
                                 sizeof(data), data);
            geo.textures.upload(c);
            geo.uploadUV(c);
            barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            d.vk.CmdCopyBuffer(c.handle, geo.scratch.buffer, readback.buffer, 1, &packed);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            const u32 anchor = object ? (320u << 10) | 896u : (640u << 10) | 768u;
            const u32 delta = object ? 0x3000ac00u : 0x3400b000u;
            require(tile && coords[0] == ((tile << 20) | anchor) && coords[1] == delta &&
                        coords[2] == delta && coords[6] == 0 && coords[7] == 0 && coords[8] == 0,
                    "painted alpha and UV recovery");
            r.textures.reset();
        }
        r.vertexHash = previousVertex;
        // Instanced panels use the same feedback stream, with both red
        // and green used to blend three maps. No paired prepass needed.
        r.textures = std::make_shared<TextureBatch>();
        r.textures->attributeCount = 3;
        r.alphaInput = {};
        r.alphaSource = Command::coverageMaterial(0x78622222a9eb144bull, 0x1e02cc267cef7eb7ull);
        r.stone = 3;
        d.sets[set].bindings = {{1, {UBO, {}, material.descriptor()}},
                                {5, {ReadImage, noise.descriptor()}},
                                {6, {ReadImage, noise.descriptor()}}};
        require(Command::needsAttributes(r.alphaSource) && !geo.textures.makeMap(c, geo.maxTriangles, 2),
                "incomplete instanced paint");
        d.sets[set].bindings[7] = {ReadImage, noise.descriptor()};
        require(geo.textures.makeMap(c, geo.maxTriangles, 2) == TextureCache::mapTile &&
                    r.textures->coordinates.size() == 1,
                "instanced paint coordinates");
        const auto modelTile = r.textures->coordinates.front().layout.paintedTile;
        f.begin();
        geo.textures.upload(c);
        geo.uploadUV(c);
        barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        d.vk.CmdCopyBuffer(c.handle, geo.scratch.buffer, readback.buffer, 1, &packed);
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require(modelTile > 1536 && modelTile <= 1792 &&
                    coords[0] == ((modelTile << 20) | (128u << 9) | 256u) && (coords[1] >> 20) == 0 &&
                    (coords[2] >> 20) == 0xf00 && coords[6] == (modelTile << 20) &&
                    (coords[7] >> 20) == 0xf00 && (coords[8] >> 20) == 0,
                "instanced paint weights and UVs");
        r.stone = 0;
        r.textures.reset();
        // Keep UVs and the transparent base layer the same. The same
        // point picks opposite halves of a projected layer when its
        // normal turns from +Z to +X. The floating origin contributes X.
        GpuImage weather{d};
        GpuBuffer origin{d}, ramp{d};
        require(weather.create(2, 1, VK_FORMAT_R8G8B8A8_UNORM) &&
                    origin.create(224, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true) &&
                    ramp.create(8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true),
                "projected coverage inputs");
        std::memset(origin.ptr, 0, 224);
        static_cast<float*>(origin.ptr)[52] = .25f;
        const u32 pixels[] = {0x00008000, 0x000080ff};
        std::memcpy(ramp.ptr, pixels, sizeof(pixels));
        f.begin();
        clear(noise, {0, 0, 0, 0});
        weather.transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {2, 1, 1};
        d.vk.CmdCopyBufferToImage(c.handle, ramp.buffer, weather.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        std::memset(data, 0, sizeof(data));
        for (u32 j = 0; j < 6; ++j) {
            data[j][4] = .75f;
            data[j][j < 3 ? 8 : 6] = 1;
        }
        d.vk.CmdUpdateBuffer(c.handle, geo.textures.attributes.buffer, TextureCache::mapBytes, sizeof(data),
                             data);
        f.submit();
        d.images[weather.image] = {879, weather.format, weather.size, VK_IMAGE_USAGE_SAMPLED_BIT};
        d.views[weather.view] = {
            weather.image, weather.format, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, VK_IMAGE_VIEW_TYPE_2D};
        d.sets[global].bindings = {{2, {UBO, {}, origin.descriptor()}}};
        d.sets[set].bindings = {{0, {UBO, {}, material.descriptor()}},
                                {2, {ReadImage, noise.descriptor()}},
                                {4, {ReadImage, weather.descriptor()}}};
        std::fill_n(u, 24, 0.f);
        u[3] = u[4] = u[6] = 1;
        u[7] = .75f;
        u[9] = .5f;
        r.textures = std::make_shared<TextureBatch>();
        r.textures->attributeCount = 3;
        r.attributeStart = 1;
        r.drawKey = 296;
        r.alphaSource = Command::coverageMaterial(0xf861fcfe2b51ac3cull, 0x37a38cf3053dcbcfull);
        geo.textures.rememberAlpha(c, r.drawKey);
        // A subset of the same colour draw has its camera fade disabled.
        u[3] = 0;
        u[5] = 2;
        u[8] = .75f;
        geo.textures.rememberAlpha(c, r.drawKey);
        require(!r.masks->alpha.at(r.drawKey).ambiguous, "projected camera fade split the material");
        geo.textures.rememberAlpha(c, 297);
        u[7] = .25f;
        geo.textures.rememberAlpha(c, 297);
        require(r.masks->alpha.at(297).ambiguous, "projected edge threshold lost");
        u[7] = .75f;
        r.alphaSource = Command::coverageMaterial(0x488f76b04f9c272aull, 0x02abb80e68d059c4ull);
        geo.textures.matchAlpha(c);
        require(r.alphaSource == Command::AlphaSource::ProjectedAlpha && r.alphaInput,
                "projected coverage pairing");
        ++d.images[weather.image].serial;
        require(!geo.textures.makeMap(c, geo.maxTriangles, 2), "stale projected texture");
        --d.images[weather.image].serial;
        // Force the two triangles into separate dispatches. Only the
        // second is opaque, so both offsets must advance together.
        auto& maxGroups = d.props.limits.maxComputeWorkGroupCount[0];
        const u32 realLimit = maxGroups;
        maxGroups = 1;
        require(geo.textures.makeMap(c, geo.maxTriangles, 2) == TextureCache::mapTile,
                "projected coverage scheduling");
        r.textures->track(0, 2, false, 0);
        r.textures->track(geo.maxTriangles, 2, true, TextureCache::mapTile);
        r.textures->mapped = 2;
        plane(4, 100, true);
        f.begin();
        barrier(d, c.handle, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy result{geo.maxTriangles * 48ull, 0, 96};
        d.vk.CmdCopyBuffer(c.handle, geo.stream.buffer, readback.buffer, 1, &result);
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require(coords[3] == 0x80000 && coords[7] == ~0u && coords[11] == ~0u && coords[15] == 0x80000 &&
                    coords[19] == 0 && coords[23] == 0,
                "projected weather coverage");
        maxGroups = realLimit;
        r.textures.reset();
        d.images.erase(weather.image);
        d.views.erase(weather.view);
        std::cout << "painted coverage, projected masks and texture generations passed\n";
        d.frame += 17; // let the next fixture use all four test atlas slots
        r.drawKey = 0;
        c.graphics = {};
        c.gfxSets = {};
        r.attributeStart = 0;
        r.masked = false;
        r.alphaInput = nullptr;
        r.masks.reset();
        r.visibleMasks.reset();
        r.alphaSource = Command::AlphaSource::None;
        d.sets.erase(set);
        d.sets.erase(global);
        d.pipelines.erase(pipeline);
        d.memories.erase(material.memory);
        d.buffers.erase(material.buffer);
        d.images.erase(noise.image);
        d.views.erase(noise.view);
        std::cout
            << "procedural discard, 256 coverage bits, independent constants and image generations passed\n";
    }
    void foliageScene() {
        GpuImage noise{d}, mask{d};
        GpuBuffer stage{d}, material{d};
        require(noise.create(1, 1, VK_FORMAT_R8G8B8A8_UNORM) && mask.create(2, 1, VK_FORMAT_R8G8B8A8_UNORM) &&
                    stage.create(8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true) &&
                    material.create(496, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true),
                "foliage resources");
        auto& c = f.c;
        auto& r = c.raster;
        u32 texels[] = {0x40000000, 0xffff0000};
        std::memcpy(stage.ptr, texels, sizeof(texels));
        f.begin();
        clear(noise, {1, 0, 0, 0});
        mask.transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {2, 1, 1};
        d.vk.CmdCopyBufferToImage(c.handle, stage.buffer, mask.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        auto set = reinterpret_cast<VkDescriptorSet>(uintptr_t(143));
        c.gfxSets.slots[1].handle = set;
        d.sets[set].bindings = {{1, {UBO, {}, material.descriptor()}},
                                {3, {ReadImage, noise.descriptor()}},
                                {4, {ReadImage, mask.descriptor()}}};
        d.buffers[material.buffer] = {49, material.size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, material.memory};
        d.memories[material.memory] = {material.size, static_cast<std::byte*>(material.ptr), 0,
                                       material.size};
        for (auto image : {&noise, &mask}) {
            d.images[image->image] = {image == &mask ? 51u : 50u, image->format, image->size,
                                      VK_IMAGE_USAGE_SAMPLED_BIT};
            d.views[image->view] = {
                image->image, image->format, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, VK_IMAGE_VIEW_TYPE_2D};
        }
        r.foliage = r.masked = true;
        r.drawKey = 99;
        r.textures = std::make_shared<TextureBatch>();
        auto place = [&](float offset, float erosion) {
            r.masks = std::make_shared<Command::Cutouts>();
            auto values = static_cast<float*>(material.ptr);
            std::fill_n(values, 40, 0.f);
            values[2] = values[9] = 1;
            values[3] = offset;
            values[4] = values[8] = erosion;
            geo.textures.rememberFoliage(c, r.drawKey);
            r.visibleMasks = r.masks;
            // Bind the colour pass's palette at the same slot.
            std::fill_n(values, 40, 0.f);
            values[1] = 0.5f;
            values[11] = 1.f;
            values[15] = offset;
            values[19] = erosion;
            auto id = geo.textures.find(c);
            require(id > TextureCache::reserved && id <= TextureCache::large, "foliage tile");
            require(geo.textures.find(c) == id, "foliage caching");
            return id;
        };
        auto base = place(0, 0), shifted = place(.5f, 0), eroded = place(.5f, .8f);
        // A newly streamed image is read from the current draw even if
        // another worker has published a different collection of masks.
        r.visibleMasks.reset();
        require(geo.textures.find(c) == eroded, "lost depth profile after prepass replacement");
        d.images[mask.image].serial++;
        auto streamed = geo.textures.find(c);
        require(streamed > TextureCache::reserved && streamed != eroded, "stale foliage image reuse");
        require(r.textures->updates.size() == 4, "duplicate foliage uploads");
        auto values = static_cast<float*>(material.ptr);
        values[15] += .02f;
        require(!geo.textures.find(c), "different foliage material reused a depth profile");
        values[15] = .5f;
        d.frame += 5;
        require(geo.textures.find(c) == streamed, "reappearing foliage lost coverage");
        d.frame += TextureCache::coverageLifetime;
        require(!geo.textures.find(c), "expired foliage profile");
        // Publish two conflicting profiles for one frame. Advance time
        // monotonically so the earlier atlas slots can retire normally.
        std::fill_n(values, 40, 0.f);
        values[2] = 1;
        values[3] = .5f;
        values[4] = .8f;
        values[8] = .8f;
        geo.textures.rememberFoliage(c, r.drawKey);
        values[8] = 0.f;
        geo.textures.rememberFoliage(c, r.drawKey);
        std::fill_n(values, 40, 0.f);
        values[11] = 1.f;
        values[15] = .5f;
        values[19] = .8f;
        require(!geo.textures.find(c), "ambiguous foliage profile");
        geo.textures.upload(c);
        barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        u32 i = 0;
        for (auto slot : {base, shifted, eroded}) {
            for (u32 x : {64u, 192u}) {
                VkBufferCopy range{TextureCache::offset(slot) + x * 4, i++ * 4, 4};
                vkCmdCopyBuffer(c.handle, geo.textures.atlas.buffer, readback.buffer, 1, &range);
            }
        }
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        auto pixel = static_cast<u32*>(readback.ptr);
        constexpr u32 open = 0x8000, filled = open | 0xfe000000;
        require(pixel[0] == open && pixel[1] == filled && pixel[2] == filled && pixel[3] == filled &&
                    pixel[4] == open && pixel[5] == open,
                "foliage coverage and albedo");
        std::cout << "foliage alpha, distortion, erosion and image lifetime passed\n";
        // Red base with black and blue dye weights. The blue palette
        // controls the right half independently of the unpainted left.
        d.frame += 17;
        f.begin();
        r.textures = std::make_shared<TextureBatch>();
        r.foliage = r.masked = false;
        r.dyed = true;
        std::fill_n(values, 40, 0.f);
        values[8] = .25f;
        auto dyed = geo.textures.find(c);
        require(dyed > TextureCache::reserved && dyed == geo.textures.find(c), "missing dyed material");
        values[8] = .75f;
        auto recoloured = geo.textures.find(c);
        require(recoloured > TextureCache::reserved && recoloured != dyed, "palette change ignored");
        values[0] = std::numeric_limits<float>::quiet_NaN();
        require(!geo.textures.find(c), "nonfinite palette accepted");
        geo.textures.upload(c);
        barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        i = 0;
        for (auto slot : {dyed, recoloured}) {
            auto w = TextureCache::width(slot);
            for (auto x : {w / 4, 3 * w / 4}) {
                VkBufferCopy range{TextureCache::offset(slot) + x * 4, i++ * 4, 4};
                vkCmdCopyBuffer(c.handle, geo.textures.atlas.buffer, readback.buffer, 1, &range);
            }
        }
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require((pixel[0] & 255) >= 252 && (pixel[2] & 255) >= 252 && pixel[1] >= 0xfe00003eu &&
                    pixel[1] <= 0xfe000043u && pixel[3] >= 0xfe0000bcu && pixel[3] <= 0xfe0000c3u,
                "palette channels or UV selection");
        std::cout << "dyed base colour and palette invalidation passed\n";
        r.dyed = false;
        // The authored colour uses two textures and a UBO. The discarded
        // output depends on a view input and a deliberately absent texture.
        d.frame += 17;
        f.begin();
        r.textures = std::make_shared<TextureBatch>();
        r.hasUV = true;
        r.albedoShader = std::make_shared<Shader>();
        static_assert(sizeof(testAlbedo) % 4 == 0);
        r.albedoShader->code.resize(sizeof(testAlbedo) / 4);
        std::memcpy(r.albedoShader->code.data(), testAlbedo, sizeof(testAlbedo));
        r.albedoShader->hash = hashBytes(testAlbedo, sizeof(testAlbedo));
        std::fill_n(values, 124, 0.f);
        values[0] = .25f;
        values[3] = .5f;
        d.sets[set].bindings = {{1, {UBO, {}, material.descriptor()}},
                                {2, {ReadImage, noise.descriptor()}},
                                {17, {ReadImage, mask.descriptor()}}};
        auto authored = geo.textures.find(c);
        require(authored > TextureCache::reserved && geo.textures.find(c) == authored &&
                    r.textures->colours.size() == 1,
                "albedo shader or repeated material");
        geo.textures.upload(c);
        barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        auto x = 3 * TextureCache::width(authored) / 4;
        VkBufferCopy region{TextureCache::offset(authored) + 4 * x, 0, 4};
        vkCmdCopyBuffer(c.handle, geo.textures.atlas.buffer, readback.buffer, 1, &region);
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require(pixel[0] == 0xfe800040u, "colour link returned incorrect material");
        values[0] = .75f;
        auto tinted = geo.textures.find(c);
        require(tinted && tinted != authored, "linked albedo ignored material controls");
        ++d.images[mask.image].serial;
        auto replaced = geo.textures.find(c);
        require(replaced && replaced != tinted && replaced != authored,
                "linked albedo ignored replacement image");
        d.sets[set].bindings.erase(17);
        require(!geo.textures.find(c), "linked albedo accepted missing texture");
        std::cout << "UV-only base colour, descriptor isolation and material updates passed\n";
        r.albedoShader.reset();
        r.hasUV = false;
        r.foliage = r.masked = true;
        // Recycle the small test atlas after the first batch has retired.
        d.frame += 17;
        f.begin();
        r.textures = std::make_shared<TextureBatch>();
        r.masks = std::make_shared<Command::Cutouts>();
        r.strands = true;
        d.sets[set].bindings = {{1, {UBO, {}, material.descriptor()}},
                                {4, {ReadImage, noise.descriptor()}},
                                {5, {ReadImage, mask.descriptor()}}};
        std::fill_n(values, 40, 0.f);
        values[0] = 1;
        values[4] = .4f;
        geo.textures.rememberFoliage(c, 99);
        std::fill_n(values, 40, 0.f);
        values[0] = .5f;
        values[3] = 1;
        values[16] = .4f;
        auto strands = geo.textures.find(c);
        require(strands > TextureCache::reserved, "strand profile");
        r.strands = r.foliage = false;

        using Source = Command::AlphaSource;
        auto masked = [&](Source source, float opacity, GpuImage& other) {
            r.masks = std::make_shared<Command::Cutouts>();
            r.alphaSource = source;
            auto shift = source == Source::SkinnedProduct ? 1u : 0u;
            d.sets[set].bindings = {{shift, {UBO, {}, material.descriptor()}},
                                    {shift + 1, {ReadImage, mask.descriptor()}},
                                    {shift + 2, {ReadImage, other.descriptor()}}};
            values[0] = opacity;
            geo.textures.rememberAlpha(c, 99);
            r.visibleMasks = r.masks;
            geo.textures.matchAlpha(c);
            require(r.alphaInput != nullptr, "lost product alpha");
            return r.transparent ? 0 : geo.textures.find(c);
        };
        auto albedo = masked(Source::Albedo, 0, noise);
        auto product = masked(Source::Product, .75f, mask);
        auto invisible = masked(Source::SkinnedProduct, 1, noise);
        require(albedo && product && invisible && r.textures->updates.size() == 4, "coverage cache alias");
        ++d.images[mask.image].serial;
        require(!geo.textures.find(c), "alpha image generation");
        --d.images[mask.image].serial;
        require(!masked(Source::SkinnedProduct, 0, mask) && r.transparent, "empty depth coverage");
        values[0] = 1;
        geo.textures.rememberAlpha(c, 99);
        geo.textures.matchAlpha(c);
        require(!r.transparent && !r.alphaInput, "ambiguous alpha control");
        {
            // Simulate the camera worker winning the race. Nothing from the
            // depth pass has been published when these three draws arrive.
            Command early;
            auto& view = early.raster;
            view.textures = std::make_shared<TextureBatch>();
            auto& spans = *view.textures;
            view.alphaSource = Source::SkinnedProduct;
            view.capture = view.masked = view.recording = view.hasUV = true;
            early.graphics = reinterpret_cast<VkPipeline>(uintptr_t(153));
            d.pipelines[early.graphics] = {};
            early.events.emplace_back();
            for (u32 j = 0; j < 3; ++j) {
                view.drawKey = 807 + j;
                spans.defer(early, 90 + j * 2, 6, 1, 0, 0, 0, false);
                spans.input[1].push_back({90 + j * 2, 2, 2, 6, 0, 0, view.drawKey});
                ++view.draws;
                d.trace.draw(d, early, "Draw", 6, 1, 0, 0);
            }
            spans.track(96, 2, true, 0);
            r.masks = std::make_shared<Command::Cutouts>();
            d.sets[set].bindings[3] = {ReadImage, noise.descriptor()};
            values[0] = 1;
            geo.textures.rememberAlpha(c, 807);
            values[0] = 0;
            geo.textures.rememberAlpha(c, 808);
            view.visibleMasks = r.masks;
            geo.retryCoverage(early);
            const auto& text = early.events.back().detail;
            require(spans.pending.empty() && spans.recovered == 2 && early.stats.recoveredMasks == 2 &&
                        spans.alpha == 2 && early.stats.missingMasks == 1 && spans.ranges[1].size() == 4 &&
                        spans.ranges[1][0].tile == invisible && spans.ranges[1][1].empty &&
                        !spans.ranges[1][2].tile && !spans.ranges[1][3].empty &&
                        text.find("tile=" + std::to_string(invisible) + " recovered=1") !=
                            std::string::npos &&
                        text.find("tile=0 empty_mask=1 recovered=1") != std::string::npos,
                    "late depth coverage, transparent or unresolved draws");
            for (bool ordered : {false, true}) {
                auto table = spans.intervals(90, ordered);
                require(table.size() >= 3 && table[0].validEnd == 92 && table[1].validEnd == 0 &&
                            table[2].validEnd == 96,
                        "empty surface reactivated");
            }
            geo.retryCoverage(early);
            require(early.stats.missingMasks == 1, "duplicate coverage retry");
            d.pipelines.erase(early.graphics);
            std::cout << "late depth coverage, empty and missing draws passed\n";
        }
        geo.textures.upload(c);
        barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        i = 0;
        for (auto slot : {albedo, product, invisible, strands})
            for (u32 x : {64u, 192u}) {
                VkBufferCopy range{TextureCache::offset(slot) + x * 4, i++ * 4, 4};
                vkCmdCopyBuffer(c.handle, geo.textures.atlas.buffer, readback.buffer, 1, &range);
            }
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require(!(pixel[0] >> 24) && (pixel[1] >> 24) == 254 && !(pixel[2] >> 24) &&
                    (pixel[3] >> 24) == 254 && !(pixel[4] >> 24) && !(pixel[5] >> 24) && !(pixel[6] >> 24) &&
                    pixel[7] == 0xfe000080u,
                "strand and product coverage");
        std::cout << "strand, albedo, dual alpha and hidden surfaces passed\n";
        d.frame += 17;
        f.begin();
        r.textures = std::make_shared<TextureBatch>();
        auto single = masked(Source::Single, 0, noise);
        r.alphaSource = Source::Product;
        geo.textures.matchAlpha(c);
        require(single && r.alphaInput && !r.transparent && geo.textures.find(c) == single,
                "single alpha variant");
        auto ramp = [&](Source source, float x, float y) {
            r.masks = std::make_shared<Command::Cutouts>();
            r.alphaSource = source;
            d.sets[set].bindings = {{1, {UBO, {}, material.descriptor()}},
                                    {2, {ReadImage, mask.descriptor()}},
                                    {3, {ReadImage, mask.descriptor()}}};
            std::fill_n(values, 40, 0.f);
            u32 index = source == Source::RedAlpha ? 10 : source == Source::SmoothAlpha ? 0 : 1;
            values[index] = x;
            values[index + 1] = y;
            geo.textures.rememberAlpha(c, 99);
            r.visibleMasks = r.masks;
            geo.textures.matchAlpha(c);
            require(r.alphaInput && !r.transparent, "bad single-channel alpha controls");
            return geo.textures.find(c);
        };
        auto redMask = ramp(Source::RedAlpha, 0, 0);
        auto smooth = ramp(Source::SmoothAlpha, .25f, 1);
        auto blue = ramp(Source::BlueRamp, .8f, .2f);
        require(single == albedo && redMask && smooth && blue && r.textures->updates.size() == 3,
                "coverage ramp caching");
        geo.textures.upload(c);
        barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        i = 0;
        for (auto slot : {single, redMask, smooth, blue})
            for (u32 x : {64u, 192u}) {
                VkBufferCopy range{TextureCache::offset(slot) + x * 4, i++ * 4, 4};
                vkCmdCopyBuffer(c.handle, geo.textures.atlas.buffer, readback.buffer, 1, &range);
            }
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require((pixel[0] >> 24) == 0 && (pixel[1] >> 24) == 254 && (pixel[2] >> 24) == 0 &&
                    (pixel[3] >> 24) == 0 && (pixel[4] >> 24) == 0 && (pixel[5] >> 24) == 254 &&
                    (pixel[6] >> 24) == 0 && (pixel[7] >> 24) == 0,
                "alpha ramps");
        d.frame += 17;
        f.begin();
        r.textures = std::make_shared<TextureBatch>();
        // A glass surface writes primary depth, but its dedicated shadow
        // material can still pass a ray. Use opposite red values with the
        // same UVs and make sure only the matching geometry gets the mask.
        const auto oldVertex = c.vertices[0], oldIndex = c.indices;
        c.vertices[0] = c.indices = material.buffer;
        const auto oldKey = r.drawKey;
        const auto wasMasked = r.masked;
        auto windowMask = [&](u64 key, GpuImage& image) {
            r.drawKey = key;
            r.casterPass = r.elide = true;
            d.sets[set].bindings = {{1, {ReadImage, image.descriptor()}}};
            geo.textures.transmission(c, key);
            auto tile = geo.textures.find(c);
            require(tile && r.masked, "dedicated glass material");
            r.casterPass = r.elide = false;
            r.transmission = true;
            r.masked = false;
            geo.textures.matchAlpha(c);
            require(r.masked && r.alphaInput && geo.textures.find(c) == tile, "glass not paired to view");
            return tile;
        };
        auto clearGlass = windowMask(482, noise);
        auto frame = windowMask(483, mask);
        require(clearGlass != frame, "glass coverage alias");
        r.masked = false;
        ++d.images[mask.image].serial;
        geo.textures.matchAlpha(c);
        require(!r.masked && !r.alphaInput, "stale shadow material");
        --d.images[mask.image].serial;
        ++d.buffers[material.buffer].serial;
        geo.textures.matchAlpha(c);
        require(!r.masked && !r.alphaInput, "stale shadow geometry");
        --d.buffers[material.buffer].serial;
        r.drawKey = 484;
        geo.textures.matchAlpha(c);
        require(!r.masked && !r.alphaInput, "transmission on unrelated solid");
        r.drawKey = oldKey;
        r.masked = wasMasked;
        r.transmission = false;
        c.vertices[0] = oldVertex;
        c.indices = oldIndex;
        r.masks = std::make_shared<Command::Cutouts>();
        r.drawKey = 485;
        r.alphaSource = Command::coverageMaterial(0x99ec1fc85d14e593ull, 0xefd228905e9b588cull);
        d.sets[set].bindings = {{0, {UBO, {}, material.descriptor()}}, {1, {ReadImage, mask.descriptor()}}};
        values[0] = 2.f;
        geo.textures.rememberAlpha(c, r.drawKey);
        r.visibleMasks = r.masks;
        r.alphaSource = Command::coverageMaterial(0x78e96a7fd7d168eaull, 0xf6e37448b199d5deull);
        geo.textures.matchAlpha(c);
        require(r.alphaSource == Source::ScaledAlpha && r.alphaInput && r.alphaInput->ramp[0] == 2,
                "scaled coverage pairing");
        auto scaled = geo.textures.find(c);
        require(scaled != 0, "scaled coverage slot");
        r.drawKey = oldKey;
        geo.textures.upload(c);
        barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        i = 0;
        for (auto slot : {clearGlass, frame, scaled})
            for (u32 x : {32u, 96u}) {
                VkBufferCopy range{TextureCache::offset(slot) + x * 4, i++ * 4, 4};
                vkCmdCopyBuffer(c.handle, geo.textures.atlas.buffer, readback.buffer, 1, &range);
            }
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require(pixel[0] == 0x01ffffff && pixel[1] == 0x01ffffff && (pixel[2] >> 24) == 254 &&
                    (pixel[3] >> 24) == 254,
                "inverse red transmission");
        require((pixel[4] >> 24) == 0 && (pixel[5] >> 24) == 254, "scaled opacity coordinates");
        std::cout << "single alpha, channel selection, glass transmission and opacity ramps passed\n";
        // The animated effect gets new mesh addresses every frame. Simulate
        // a colour worker arriving before this frame's matching depth draw.
        {
            Command early;
            auto& view = early.raster;
            view.masks = std::make_shared<Command::Cutouts>();
            view.alphaSource = Source::Scrolling;
            early.vertices[0] = early.indices = material.buffer;
            early.gfxSets.slots[1] = c.gfxSets.slots[1];
            auto depth = reinterpret_cast<VkPipeline>(uintptr_t(361));
            auto colour = reinterpret_cast<VkPipeline>(uintptr_t(362));
            auto shader = d.pipelines[depth].fs = std::make_shared<Shader>();
            shader->hash = 0x67004afd4389e1c0ull;
            shader->code.push_back(1); // only testing material matching
            d.pipelines[colour].fs = std::make_shared<Shader>();
            d.pipelines[colour].fs->hash = 0xaae364e8f41422e6ull;
            auto& bindings = d.sets[set].bindings;
            bindings = {{1, {UBO, {}, material.descriptor()}},
                        {2, {ReadImage, noise.descriptor()}},
                        {3, {ReadImage, mask.descriptor()}},
                        {4, {ReadImage, mask.descriptor()}}};
            auto record = [&](float channel) {
                early.graphics = depth;
                float controls[8] = {.25f, .5f, .4f, -.4f, 1, .2f, channel, 0};
                std::copy_n(controls, 8, values);
                geo.textures.rememberAlpha(early, 818);
                std::fill_n(values, 20, 0.f);
                std::copy_n(controls, 4, values + 8);
                values[3] = controls[4];
                values[7] = controls[5];
                early.graphics = colour;
            };
            record(0);
            ++d.frame;
            view.capture = true;
            view.drawKey = 819;
            geo.textures.matchAlpha(early);
            require(view.alphaInput && view.alphaInput->function->shader == shader &&
                        view.alphaInput->images[1].imageView == mask.view,
                    "animated coverage lost when mesh changes");
            values[7] = 0;
            geo.textures.matchAlpha(early);
            require(!view.alphaInput, "different distortion reused opacity");
            values[7] = .2f;
            ++d.images[mask.image].serial;
            geo.textures.matchAlpha(early);
            require(!view.alphaInput, "expired scrolling mask image");
            --d.images[mask.image].serial;
            record(1);
            geo.textures.matchAlpha(early);
            require(!view.alphaInput, "ambiguous animated opacity channel");
            d.frame += 2;
            geo.textures.matchAlpha(early);
            require(!view.alphaInput, "stale animated opacity channel");
            auto flow = d.pipelines[depth].fs = std::make_shared<Shader>();
            flow->hash = 0xaf0954630eaeefb0ull;
            flow->code.push_back(1);
            record(0);
            values[3] = .4f;
            geo.textures.matchAlpha(early);
            require(!view.alphaInput, "different effect with shared opacity textures");
            d.pipelines[colour].fs->hash = 0xe2db78e20f31be3bull;
            geo.textures.matchAlpha(early);
            require(view.alphaInput && view.alphaInput->function->shader == flow,
                    "short flow material not paired");
            values[3] = 0.f;
            geo.textures.matchAlpha(early);
            require(!view.alphaInput, "flow mask ignored time multiplier");
            d.pipelines.erase(depth);
            d.pipelines.erase(colour);
        }
        // Two copies of one mesh have distinct depth materials. Record
        // their transforms in a different order than the colour draws.
        r.vertexLayout.kind = VertexLayout::Instances;
        r.vertexLayout.matrices = 7;
        r.vertexLayout.matrixStride = 48;
        c.vertices[7] = material.buffer;
        r.alphaSource = Source::Single;
        std::fill_n(values, 40, 0.f);
        values[0] = values[24] = 1;
        values[12] = 2;
        r.masks = std::make_shared<Command::Cutouts>();
        d.sets[set].bindings = {{1, {ReadImage, mask.descriptor()}}};
        geo.textures.rememberAlpha(c, 99, 1, 0);
        d.sets[set].bindings = {{1, {ReadImage, noise.descriptor()}}};
        geo.textures.rememberAlpha(c, 99, 1, 1);
        r.visibleMasks = r.masks;
        r.alphaSource = Source::Product;
        geo.textures.matchAlpha(c, 1, 1);
        require(r.alphaInput && r.alphaInput->images[0].imageView == noise.view, "second instance material");
        geo.textures.matchAlpha(c, 1, 2);
        require(r.alphaInput && r.alphaInput->images[0].imageView == mask.view,
                "relocated instance material");
        // Preserve the last row, including its translation, and ignore
        // padding after this matrix in the mapped ring.
        values[36] = 4;
        geo.textures.matchAlpha(c, 1, 2);
        require(r.alphaInput && r.alphaInput->images[0].imageView == mask.view, "matrix tail padding");
        values[35] = 1;
        geo.textures.matchAlpha(c, 1, 2);
        require(!r.alphaInput, "last transform row missing from coverage key");
        values[35] = 0;
        values[24] = 3;
        geo.textures.matchAlpha(c, 1, 2);
        require(!r.alphaInput, "unmatched placement selected a different alpha texture");
        // Publish a depth draw while the colour worker still holds a
        // different completed pass. The next frame moves the origin and
        // culls one instance. Material identity has to survive both.
        GpuBuffer view{d};
        require(view.create(224, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true), "coverage camera");
        auto globals = reinterpret_cast<VkDescriptorSet>(uintptr_t(145));
        c.gfxSets.slots[0].handle = globals;
        d.sets[globals].bindings = {{2, {UBO, {}, view.descriptor()}}};
        d.buffers[view.buffer] = {52, view.size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, view.memory};
        d.memories[view.memory] = {view.size, static_cast<std::byte*>(view.ptr), 0, view.size};
        auto globalsData = static_cast<float*>(view.ptr);
        std::fill_n(globalsData, 56, 0.f);
        globalsData[52] = 10;
        c.vertices[0] = material.buffer;
        c.indices = {};
        r.visibleMasks = std::make_shared<Command::Cutouts>();
        r.masks = std::make_shared<Command::Cutouts>();
        r.alphaSource = Source::Single;
        std::fill_n(values, 40, 0.f);
        values[0] = values[12] = values[24] = 1;
        values[3] = 3;
        values[15] = 5;
        values[27] = 7;
        d.sets[set].bindings = {{1, {ReadImage, mask.descriptor()}}};
        geo.textures.rememberAlpha(c, 99, 2, 0);
        d.sets[set].bindings = {{1, {ReadImage, noise.descriptor()}}};
        geo.textures.rememberAlpha(c, 99, 1, 2);
        r.alphaSource = Source::Product;
        geo.textures.matchAlpha(c, 2, 0);
        require(r.alphaInput && r.alphaInput->images[0].imageView == mask.view,
                "concurrent depth publication");
        ++d.frame;
        globalsData[52] = -16.f;
        values[3] = 29;
        values[15] = 31.00002f;
        values[27] = 33;
        geo.textures.matchAlpha(c, 1, 1);
        require(r.alphaInput && r.alphaInput->images[0].imageView == mask.view, "origin change and culling");
        geo.textures.matchAlpha(c, 1, 2);
        require(r.alphaInput && r.alphaInput->images[0].imageView == noise.view,
                "reappearing different placement");
        geo.textures.matchAlpha(c, 2, 1);
        require(!r.alphaInput, "conflicting placement materials");
        ++d.images[mask.image].serial;
        geo.textures.matchAlpha(c, 1, 1);
        require(!r.alphaInput, "recycled cached coverage image");
        --d.images[mask.image].serial;
        ++d.buffers[material.buffer].serial;
        geo.textures.matchAlpha(c, 1, 2);
        require(!r.alphaInput, "recycled cached placement");
        --d.buffers[material.buffer].serial;
        d.frame += TextureCache::coverageLifetime;
        geo.textures.matchAlpha(c, 1, 2);
        require(!r.alphaInput, "expired coverage placement");
        // The albedo-only depth shader does not read the colour pass's
        // instance stream. It binds one cutout for this entire mesh.
        r.vertexLayout.kind = VertexLayout::Dynamic;
        r.alphaSource = Source::Albedo;
        r.drawKey = 101;
        r.masks = std::make_shared<Command::Cutouts>();
        geo.textures.rememberAlpha(c, 101, 2, 0);
        r.vertexLayout.kind = VertexLayout::Instances;
        geo.textures.matchAlpha(c, 2, 0);
        require(r.alphaInput && r.alphaInput->images[0].imageView == noise.view,
                "mesh-wide alpha with instanced colour pass");
        ++d.frame;
        r.visibleMasks = r.masks;
        geo.textures.matchAlpha(c, 1, 1);
        require(r.alphaInput && r.alphaInput->images[0].imageView == noise.view,
                "mesh-wide alpha from prior frame");
        // Current colour takes precedence over a stale completed prepass.
        r.capture = true;
        d.sets[set].bindings[4] = {ReadImage, mask.descriptor()};
        geo.textures.matchAlpha(c, 1, 1);
        require(r.alphaInput && r.alphaInput->images[0].imageView == mask.view &&
                    r.alphaInput->serial[0] == d.images[mask.image].serial && !r.transparent,
                "first frame albedo in colour");
        r.drawKey = 808;
        r.visibleMasks.reset();
        d.sets[set].bindings[4] = {ReadImage, noise.descriptor()};
        geo.textures.matchAlpha(c, 1, 1);
        require(r.alphaInput && r.alphaInput->images[0].imageView == noise.view,
                "albedo without depth worker");
        d.sets[set].bindings.erase(4);
        geo.textures.matchAlpha(c, 1, 1);
        require(!r.alphaInput, "albedo fallback after unbinding image");
        r.capture = false;
        r.drawKey = 889;
        r.alphaSource = Command::coverageMaterial(0x059ed414fd3b35c7ull, 0xe76935edb1ee5412ull);
        require(r.alphaSource == Source::CameraFade, "camera occluder depth material");
        Command::Cutouts coverage{};
        coverage.record(r.drawKey, r.alphaSource);
        require(!coverage.meshes.contains(r.drawKey), "camera fade classified as a physical mask");
        coverage.record(r.drawKey, Source::Product);
        coverage.record(r.drawKey, Source::CameraFade);
        require(coverage.meshes.contains(r.drawKey), "camera fade erased a physical mask");
        geo.textures.rememberAlpha(c, r.drawKey, 1, 0);
        r.visibleMasks = r.masks;
        r.alphaSource = Source::SkinnedProduct;
        r.masked = true;
        geo.textures.matchAlpha(c);
        require(r.cameraFade && !r.masked && !r.transparent && !r.alphaInput,
                "camera fade changes secondary visibility");
        r.drawKey = 890;
        r.masked = true;
        geo.textures.matchAlpha(c);
        require(!r.cameraFade && r.masked && !r.alphaInput, "camera fade leaked to unrelated mesh");
        r.drawKey = 99;
        d.memories.erase(view.memory);
        d.buffers.erase(view.buffer);
        d.sets.erase(globals);
        c.gfxSets.slots[0] = {};
        c.vertices[0] = {};
        c.vertices[7] = {};
        r.vertexLayout = {};
        std::cout << "depth coverage survived moving cameras and per-instance culling\n";

        // The two layers can independently invert the cutout. The red
        // control removes both halves, and green interpolates coverage.
        d.frame += 17;
        f.begin();
        r.textures = std::make_shared<TextureBatch>();
        r.alphaSource = Source::Layered;
        auto layers = [&](GpuImage& control, float bias) {
            r.masks = std::make_shared<Command::Cutouts>();
            d.sets[set].bindings = {{0, {UBO, {}, material.descriptor()}},
                                    {1, {ReadImage, mask.descriptor()}},
                                    {2, {ReadImage, control.descriptor()}}};
            std::fill_n(values, 40, 0.f);
            values[0] = values[1] = values[2] = values[4] = values[6] = 1;
            values[3] = bias;
            geo.textures.rememberAlpha(c, 99);
            r.visibleMasks = r.masks;
            geo.textures.matchAlpha(c);
            require(r.alphaInput && !r.transparent, "missing layered coverage");
            return geo.textures.find(c);
        };
        auto erased = layers(noise, 1);
        auto holes = layers(mask, 1);
        auto solid = layers(mask, 0);
        require(erased && holes && solid && r.textures->updates.size() == 3, "layered coverage cache alias");
        geo.textures.upload(c);
        barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        i = 0;
        for (auto slot : {erased, holes, solid})
            for (u32 x : {64u, 192u}) {
                VkBufferCopy range{TextureCache::offset(slot) + x * 4, i++ * 4, 4};
                vkCmdCopyBuffer(c.handle, geo.textures.atlas.buffer, readback.buffer, 1, &range);
            }
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require(!(pixel[0] >> 24) && !(pixel[1] >> 24) && !(pixel[2] >> 24) && (pixel[3] >> 24) == 254 &&
                    (pixel[4] >> 24) == 254 && (pixel[5] >> 24) == 254,
                "layered UV and control channels");
        std::cout << "separate placements and layered alpha coverage passed\n";
        // Both depth variants read the same UVs. 25% opacity has to cast
        // here, even though it fails the regular half-opacity test.
        d.frame += 17;
        f.begin();
        r.textures = std::make_shared<TextureBatch>();
        // Compare simultaneous assignments. The earlier albedo slot
        // retired many frames ago and is eligible for reuse.
        const u32 half = masked(Source::Albedo, 0, noise);
        const u32 faint = masked(Source::Cutout20, 1, mask);
        const u32 none = masked(Source::Cutout20, 1, noise);
        require(half && faint && none && faint != half && faint != none,
                "one-fifth coverage key and binding");
        geo.textures.upload(c);
        barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        i = 0;
        for (auto slot : {faint, none}) {
            VkBufferCopy range{TextureCache::offset(slot) + 64 * 4, i++ * 4, 4};
            vkCmdCopyBuffer(c.handle, geo.textures.atlas.buffer, readback.buffer, 1, &range);
        }
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require((pixel[0] >> 24) == 254 && !(pixel[1] >> 24), "cutout at 20% opacity");
        std::cout << "one-fifth alpha threshold passed\n";
        r.alphaSource = Source::None;
        r.alphaInput = nullptr;
        r.foliage = r.masked = false;

        d.frame += 17;
        f.begin();
        r.textures = std::make_shared<TextureBatch>();
        r.stone = 1;
        d.sets[set].bindings = {{1, {UBO, {}, material.descriptor()}}, {5, {ReadImage, noise.descriptor()}},
                                {6, {ReadImage, mask.descriptor()}},   {9, {ReadImage, noise.descriptor()}},
                                {10, {ReadImage, noise.descriptor()}}, {11, {ReadImage, mask.descriptor()}}};
        std::fill_n(values, 40, 0.f);
        for (auto k : {3, 7, 11, 14, 15, 16, 18})
            values[k] = 1;
        auto rock = geo.textures.find(c);
        require(rock && geo.textures.find(c) == rock, "layered rock material key");
        values[15] = 0;
        auto unblended = geo.textures.find(c);
        r.stone = 2;
        require(!geo.textures.find(c), "incomplete rock inputs");
        d.sets[set].bindings[7] = {ReadImage, noise.descriptor()};
        d.sets[set].bindings[8] = {ReadImage, mask.descriptor()};
        d.sets[set].bindings[10] = {ReadImage, mask.descriptor()};
        auto slope = geo.textures.find(c);
        require(unblended && slope && r.textures->updates.size() == 3, "material layer cache alias");
        geo.textures.upload(c);
        barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        i = 0;
        for (auto slot : {rock, unblended, slope})
            for (u32 x : {64u, 192u}) {
                VkBufferCopy range{TextureCache::offset(slot) + x * 4, i++ * 4, 4};
                vkCmdCopyBuffer(c.handle, geo.textures.atlas.buffer, readback.buffer, 1, &range);
            }
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require((pixel[0] & 255) > 250 && ((pixel[1] >> 16) & 255) > 250 && (pixel[2] & 255) > 250 &&
                    (pixel[3] & 255) > 250 && (pixel[4] & 255) == 128 && ((pixel[5] >> 16) & 255) >= 126 &&
                    (pixel[5] >> 24) == 254,
                "layered diffuse atlas");
        std::cout << "layered stone diffuse and control changes passed\n";
        r.stone = 0;
        c.gfxSets = {};
        r.masks.reset();
        r.visibleMasks.reset();
        r.textures.reset();
        d.sets.erase(set);
        d.memories.erase(material.memory);
        d.buffers.erase(material.buffer);
        for (auto image : {&noise, &mask}) {
            d.images.erase(image->image);
            d.views.erase(image->view);
        }
    }
    void animatedCutout() {
        // The left animation cell is transparent. The right is opaque only
        // while the per-instance erosion lookup is on its second row.
        GpuImage mask{d}, gradient{d};
        GpuBuffer stage{d};
        require(mask.create(2, 1, VK_FORMAT_R8G8B8A8_UNORM) &&
                    gradient.create(1, 2, VK_FORMAT_R8G8B8A8_UNORM) &&
                    stage.create(8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true),
                "animated coverage inputs");
        u32 texels[] = {0, 0xff8080ff};
        std::memcpy(stage.ptr, texels, sizeof(texels));
        f.begin();
        auto cb = f.c.handle;
        for (auto image : {&mask, &gradient}) {
            image->transition(cb, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = image == &mask ? VkExtent3D{2, 1, 1} : VkExtent3D{1, 2, 1};
            d.vk.CmdCopyBufferToImage(cb, stage.buffer, image->image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        }
        auto& batch = f.c.raster.textures;
        batch = std::make_shared<TextureBatch>();
        for (u32 j = 0; j < 2; ++j)
            batch->sheets.push_back({mask.descriptor(),
                                     mask.descriptor(),
                                     gradient.descriptor(),
                                     mask.descriptor(),
                                     {j * 0.5f, 0},
                                     {0.5f, 1},
                                     j + 1});
        // No silhouette on this variant. Force the erosion texture's
        // horizontal coordinate to zero while varying only the gradient row.
        batch->sheets.push_back({mask.descriptor(),
                                 mask.descriptor(),
                                 gradient.descriptor(),
                                 mask.descriptor(),
                                 {0, 0},
                                 {1, 1},
                                 3,
                                 {0, 1},
                                 true});
        geo.textures.upload(f.c);
        float uv[6][2];
        for (auto& coord : uv)
            coord[0] = coord[1] = 0.5f;
        d.vk.CmdUpdateBuffer(cb, geo.scratch.buffer, 24ull * geo.maxTriangles, sizeof(uv), uv);
        barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        f.submit();
        auto lit = [&](u32 cell, u32 age) {
            batch = std::make_shared<TextureBatch>();
            batch->track(0, 2, false, 0);
            batch->track(geo.maxTriangles, 2, true, 2048u | cell | (age << 4));
            batch->mapped = 2;
            plane(4, 100, true);
            batch.reset();
            render(6);
            return average();
        };
        float empty = lit(0, 127), solid = lit(1, 127), faded = lit(1, 0);
        std::cout << "animated empty=" << empty << " solid=" << solid << " faded=" << faded << "\n";
        require(fullyLit(empty) && solid < 0.003f && fullyLit(faded),
                "animated depth material and per-instance erosion");
        require(fullyLit(lit(2, 42)) && lit(2, 96) < .003f && lit(1, 42) < .003f,
                "unanimated erosion gradient or silhouette");

        // The entire emitter leaves the view. When it returns the colour
        // worker runs before the next depth pass. The texture binding can
        // be reused but the animation cell and particle age must be fresh.
        GpuBuffer controls{d};
        require(controls.create(64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true), "sheet controls");
        auto data = static_cast<float*>(controls.ptr);
        std::fill_n(data, 16, 0.f);
        data[4] = 1.f;
        data[6] = 2.f;
        data[7] = 1.f;
        data[8] = .5f;
        d.buffers[controls.buffer] = {81, controls.size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, controls.memory};
        d.memories[controls.memory] = {controls.size, static_cast<std::byte*>(controls.ptr), 0,
                                       controls.size};
        u64 serial = 82;
        for (auto image : {&mask, &gradient}) {
            d.images[image->image] = {serial++, image->format, image->size, VK_IMAGE_USAGE_SAMPLED_BIT};
            d.views[image->view] = {
                image->image, image->format, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, VK_IMAGE_VIEW_TYPE_2D};
        }
        auto& c = f.c;
        auto& r = c.raster;
        c.indices = {};
        c.vertices[0] = c.vertices[5] = controls.buffer;
        c.vertexOffsets[5] = 32;
        auto globals = reinterpret_cast<VkDescriptorSet>(uintptr_t(146));
        auto binding = reinterpret_cast<VkDescriptorSet>(uintptr_t(147));
        c.gfxSets.slots[0].handle = globals;
        c.gfxSets.slots[1].handle = binding;
        d.sets[globals].bindings = {{0, {UBO, {}, controls.descriptor()}}};
        d.sets[binding].bindings = {{1, {UBO, {}, {controls.buffer, 16, 16}}},
                                    {2, {ReadImage, mask.descriptor()}},
                                    {3, {ReadImage, gradient.descriptor()}},
                                    {4, {ReadImage, mask.descriptor()}}};
        r.masks = std::make_shared<Command::Cutouts>();
        r.drawKey = 606;
        r.erosion = {5, 0, 16, VK_FORMAT_R32G32B32A32_SFLOAT, VK_VERTEX_INPUT_RATE_INSTANCE};
        Command early;
        early.vertices = c.vertices;
        early.vertexOffsets = c.vertexOffsets;
        early.gfxSets = c.gfxSets;
        early.raster.hasUV = early.raster.particles = true;
        early.raster.drawKey = r.drawKey;
        early.raster.textures = std::make_shared<TextureBatch>();
        auto& pending = *early.raster.textures;
        pending.defer(early, 210, 6, 2, 0, 0, 0, false);
        pending.defer(early, 214, 6, 1, 0, 0, 0, false);
        data[12] = .25f;
        early.gfxSets = {};
        early.vertices = {};
        geo.textures.rememberSheet(c, r.drawKey);
        r.masks.reset();
        r.visibleMasks = std::make_shared<Command::Cutouts>();
        d.sets[binding].bindings[3] = {ReadImage, mask.descriptor()};
        batch = std::make_shared<TextureBatch>();
        const u32 first = geo.textures.findSheet(c, 1, 0);
        require(first >= 2048 && r.ages.size() == 1 && r.ages[0] == 64 && batch->sheets.size() == 1 &&
                    batch->sheets[0].start[0] == 0,
                "sheet binding publication");
        geo.retryCoverage(early);
        require(pending.recovered == 2 && pending.ranges[1].size() == 3 && pending.ranges[1][0].end == 212 &&
                    pending.ranges[1][1].end == 214 && pending.ranges[1][2].end == 216 &&
                    pending.ranges[1][0].tile == (first | (64u << 4)) &&
                    pending.ranges[1][1].tile == (first | (32u << 4)) &&
                    pending.ranges[1][2].tile == pending.ranges[1][0].tile,
                "late particle age ranges");
        d.frame += 93;
        data[0] = 1.f / 24;
        data[8] = 1;
        const u32 second = geo.textures.findSheet(c, 1, 0);
        require(second >= 2048 && second != first && r.ages.size() == 1 && r.ages[0] == 127 &&
                    batch->sheets.size() == 2 && batch->sheets[1].start[0] == .5f,
                "sheet return after culling");
        ++d.images[gradient.image].serial;
        require(!geo.textures.findSheet(c, 1, 0), "recycled sheet opacity view");
        --d.images[gradient.image].serial;
        ++d.buffers[controls.buffer].serial;
        require(!geo.textures.findSheet(c, 1, 0), "recycled sheet mesh");
        --d.buffers[controls.buffer].serial;
        d.frame += TextureCache::coverageLifetime;
        require(!geo.textures.findSheet(c, 1, 0), "expired sheet metadata");

        // The cave variant uses only two depth textures and reads .w of
        // the instance colour. Its camera material has unrelated controls.
        r.dissolve = true;
        r.masks = std::make_shared<Command::Cutouts>();
        d.sets[binding].bindings[3] = {ReadImage, gradient.descriptor()};
        d.sets[binding].bindings.erase(4);
        data[4] = 1.25f;
        data[5] = .75f;
        geo.textures.rememberSheet(c, r.drawKey);
        data[4] = 9;
        data[8] = 1;
        data[11] = .25f;
        d.sets[binding].bindings[4] = {ReadImage, mask.descriptor()};
        d.sets[globals].bindings.clear();
        batch = std::make_shared<TextureBatch>();
        const u32 single = geo.textures.findSheet(c, 1, 0);
        require(single >= 2048 && r.ages.size() == 1 && r.ages[0] == 32 && batch->sheets.size() == 1 &&
                    batch->sheets[0].dissolve && batch->sheets[0].scale[0] == 1.25f &&
                    batch->sheets[0].scale[1] == .75f && batch->sheets[0].albedo.imageView == mask.view,
                "cave mask must use depth scale, colour albedo and instance alpha");
        data[11] = .75f;
        require(geo.textures.findSheet(c, 1, 0) == single && r.ages.size() == 1 && r.ages[0] == 95 &&
                    batch->sheets.size() == 1,
                "changing age forced a new dissolve map");
        r.dissolve = false;
        r.masks.reset();
        std::cout << "dissolve scale, transfer threshold and instance alpha passed\n";
        c.gfxSets = {};
        c.vertices[0] = c.vertices[5] = {};
        c.vertexOffsets[5] = 0;
        r.erosion = {};
        r.visibleMasks.reset();
        batch.reset();
        d.sets.erase(globals);
        d.sets.erase(binding);
        d.memories.erase(controls.memory);
        d.buffers.erase(controls.buffer);
        for (auto image : {&mask, &gradient}) {
            d.images.erase(image->image);
            d.views.erase(image->view);
        }
        std::cout << "particle masks survived culling with fresh time and age\n";
    }
    void linkedLightScene() {
        // A wall between a visible point and an authored fill. Its shadow
        // controls are independent of its attenuation and colour.
        Vec saved = lights[3], previous = lights[4], sun = world[1];
        world[1] = {};
        cell[1] = 1;
        lights[3][2] = -0.5f;
        lights[4] = {};
        plane(3, 100);
        render(6);
        float fill = average();
        require(fill > 0.01f, "unshadowed authored fill lost");
        lights[4][0] = std::bit_cast<float>(3u);
        lights[4][1] = 1;
        render(6);
        require(average() < 0.0001f, "fill shadow ray");
        lights[4][1] = 0.5f;
        render(6);
        require(std::abs(average() / fill - 0.5f) < 0.02f, "partial shadow strength");
        lights[4] = {};
        lights[3] = saved;
        render(6);
        require(average() < 0.0001f, "physical light leaked through wall");
        // Equal inverse-square and fill power at half of the 10-unit radius.
        // An occluder blocks all direct power but only the linked part of
        // the authored fill. Moving the light itself isn't necessary.
        lights[3][2] = .04f;
        plane(1, 100);
        render(6);
        float open = average();
        require(open > .01f, "mixed lamp lost");
        plane(3, 100);
        render(6);
        require(std::abs(average() / open - .5f) < .02f, "mixed lamp contact shadow");
        lights[4][0] = std::bit_cast<float>(3u);
        lights[4][1] = 1;
        render(6);
        require(average() < .0001f, "mixed lamp ignored shadow control");
        if (geo.maxCutouts) {
            // Light the back of a thin receiver. The cover at 5.8 is
            // inside the source at 6, the card at 5 is outside it.
            auto position = lights[0];
            lights[0][2] = 6;
            lights[3] = saved;
            lights[4] = {};
            f.begin();
            clear(*primaryMaterial, {128.f / 255, 0, 0, 4.f / 255});
            f.submit();
            plane(1, 100, true, 0, 5.8f);
            render(6);
            require(average() > .001f, "point lamp trapped inside cutout fixture");
            lights[4][0] = std::bit_cast<float>(3u);
            lights[4][1] = 1;
            render(6);
            require(average() < .0001f, "shadowing light skipped a cutout");
            lights[4] = {};
            plane(1, 100, true, 0, 5);
            render(6);
            require(average() < .0001f, "point lamp skipped distant cutout");
            plane(5.8f, 100);
            render(6);
            require(average() < .0001f, "point lamp skipped solid blocker");
            lights[0] = position;
            f.begin();
            clear(*primaryMaterial, {128.f / 255, 0, 0, 0});
            f.submit();
        }
        lights[3] = saved;
        lights[4] = previous;
        world[1] = sun;
        cell[1] = 2;
        std::cout << "authored fill, partial occlusion and physical light visibility passed\n";
    }

    void meterScene() {
        Descriptor window{}, scale{};
        *static_cast<Vec*>(buffer(window, 16, UBO)) = {1.f / 1024, 1, 1.f / 1024, 1};
        *static_cast<float*>(buffer(scale, 4)) = .25f;
        GpuImage source{d}, target{d};
        GpuBuffer stripe{d};
        require(source.create(512, 512, VK_FORMAT_B10G11R11_UFLOAT_PACK32) &&
                    target.create(64, 64, VK_FORMAT_R16_SFLOAT) &&
                    stripe.create(512 * 512 * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true),
                "meter images");
        // Alternating black and white paths have a mean of .5. The same
        // signal in every pixel should give the same four-stop EV result.
        constexpr u32 one = 15u << 6 | 15u << 17 | 15u << 27;
        constexpr u32 gray = 14u << 6 | 14u << 17 | 14u << 27;
        for (u32 j = 0; j < 512 * 512; ++j) {
            u32 x = j % 512;
            static_cast<u32*>(stripe.ptr)[j] = x < 8 ? one : x < 16 ? gray : (j & 1) ? one : 0;
        }
        VkDescriptorImageInfo linear{restir.linearRepeat, {}, {}};
        for (u32 level : {1u, 2u, 3u}) {
            f.begin();
            auto cb = f.c.handle;
            source.transition(cb, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            target.transition(cb, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {512, 512, 1};
            vkCmdCopyBufferToImage(cb, stripe.buffer, source.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
            barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            restir.exposureMeter.run(cb, 64, 64, {window, scale, source, linear, target}, &level);
            barrier(d, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            copy.imageExtent = {1, 1, 1};
            for (int x : {0, 1, 63}) {
                copy.imageOffset = {x, 17, 0};
                vkCmdCopyImageToBuffer(cb, target.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &copy);
                copy.bufferOffset += 4;
            }
            barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            auto ev = static_cast<uint16_t*>(readback.ptr);
            require(ev[0] == 0x4500 && ev[2] == 0x4400, "meter position or EV convention");
            require(ev[4] == ev[2], "biased exposure from black path samples");
        }
    }
    void cloudScene() {
        // Odd output and a sub-128 width exercise the padded environment
        // pass. Separate, controlled textures specify material and weather.
        auto& c = f.c;
        constexpr u32 x = 13, y = 9;
        GpuImage field{d}, shape{d}, cloud{d}, depth{d};
        require(
            field.create(2, 2, VK_FORMAT_R8G8B8A8_UNORM) && shape.create(2, 2, VK_FORMAT_R8G8B8A8_UNORM, 2) &&
                cloud.create(x, y, VK_FORMAT_R16G16B16A16_SFLOAT) && depth.create(x, y, VK_FORMAT_R16_SFLOAT),
            "cloud inputs");
        Descriptor setup{}, control{}, clock{}, air{};
        auto medium = static_cast<Vec*>(buffer(air, 64, UBO));
        medium[0] = {636000, 642000, 642100, 0.1f};
        medium[1] = {800, 5.8e-5f, 1.35e-4f, 3.31e-4f};
        medium[2] = {120, 4e-5f, 4e-5f, 4e-5f};
        medium[3] = {4.4444e-5f, 4.4444e-5f, 4.4444e-5f, 0};
        auto view = static_cast<u32*>(buffer(control, 176, UBO));
        auto& b = *buffers.back();
        d.buffers[b.buffer] = {301, b.size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, b.memory};
        d.memories[b.memory] = {b.size, static_cast<std::byte*>(b.ptr), 0, b.size};
        view[8] = x - 1;
        view[9] = y - 1;
        auto params = static_cast<Vec*>(buffer(setup, 256, UBO));
        buffer(clock, 64, UBO);
        params[0][0] = params[1][2] = 0.2f;
        params[3][1] = 1;
        params[4][1] = 636000;
        params[6][1] = 15000;
        params[9][3] = 636000;
        params[10] = {100, 0, 0, 1};
        params[11] = {0.05f, 1, 0.2f, 0.3f};
        params[12] = {0, 1, 0, 0};
        params[14] = {3, 9, 0, 1};
        params[15] = {0, 0, x, y};
        auto set0 = reinterpret_cast<VkDescriptorSet>(uintptr_t(121));
        auto set1 = reinterpret_cast<VkDescriptorSet>(uintptr_t(122));
        auto set5 = reinterpret_cast<VkDescriptorSet>(uintptr_t(123));
        c.csSets.slots[0].handle = set0;
        c.csSets.slots[1].handle = set1;
        c.csSets.slots[5].handle = set5;
        d.sets[set0].bindings = {{1, v.lighting}, {4, control}, {0, clock}};
        d.sets[set1].bindings = {{0, setup},
                                 {2, v.scale},
                                 {3, {ReadImage, depth.descriptor()}},
                                 {4, {ReadImage, shape.descriptor()}},
                                 {5, {ReadImage, shape.descriptor()}},
                                 {7, {WriteImage, cloud.descriptor()}}};
        d.sets[set5].bindings = {
            {0, air}, {4, {ReadImage, field.descriptor()}}, {5, {ReadImage, field.descriptor()}}};
        u64 serial = 308;
        for (auto* a : {&field, &shape, &depth, &cloud}) {
            d.images[a->image] = {serial++, a->format, a->size,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT};
            d.views[a->view] = {a->image,
                                a->format,
                                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                a == &shape ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D};
        }
        auto axis = world[0], sky = world[10];
        GpuBuffer dome{d}, pattern{d};
        bool measureDome = false, asymmetric = false;
        world[0] = {0, 1, 0, 0};
        auto run = [&](float coverage, float farZ, u32 mode, bool consecutive = false) {
            if (!consecutive)
                ++d.frame;
            f.begin();
            if (asymmetric) {
                field.transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageExtent = field.size;
                d.vk.CmdCopyBufferToImage(c.handle, pattern.buffer, field.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                                          &copy);
            } else {
                clear(field, {coverage, 0, 1, 1});
            }
            clear(shape, {1, 1, 1, 1});
            clear(depth, {farZ, 0, 0, 0});
            clear(cloud, {});
            require(restir.cloud(c, geo, mode), "cloud dispatch");
            auto cb = c.handle;
            if (v.solarMask[0].image.imageView) {
                restir.projectSun(cb, geo, v);
                // The same cloud frame can be reused while the next one is
                // being recorded. Projection must not compound attenuation.
                restir.projectSun(cb, geo, v);
            }
            barrier(d, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageOffset = {x / 2, y / 2, 0};
            copy.imageExtent = {1, 1, 1};
            vkCmdCopyImageToBuffer(cb, cloud.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &copy);
            auto base = TextureCache::offset(TextureCache::skyTile);
            if (measureDome) {
                VkBufferCopy whole{base, 0, 128 * 64 * 4};
                vkCmdCopyBuffer(cb, geo.textures.atlas.buffer, dome.buffer, 1, &whole);
            }
            VkBufferCopy regions[]{{base + 4 * 128 * 63, 8, 4},
                                   {base + 4 * (8192 + 32 * 64 + 32), 12, 4},
                                   {base + 4 * (16384 + 8192), 16, 12},
                                   {base + 4 * (32768 + 128 * 63), 28, 4},
                                   {base + 4 * (40960 + 128 * 63), 32, 4},
                                   {base + 4 * (49152 + 128 * 63), 36, 4},
                                   {base + 4 * (57344 + 32 * 64 + 32), 44, 4},
                                   {base + 4 * (16384 + 8192 + 20), 48, 12}};
            vkCmdCopyBuffer(cb, geo.textures.atlas.buffer, readback.buffer, std::size(regions), regions);
            VkBufferCopy tags{16 * (y / 2 * x + x / 2) + 8, 40, 4};
            auto& history = restir.cloudHistory[(restir.cloudPass - 1) & 1];
            vkCmdCopyBuffer(cb, history.buffer, readback.buffer, 1, &tags);
            barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            auto pix = static_cast<uint16_t*>(readback.ptr);
            auto bits = static_cast<u32*>(readback.ptr);
            return std::array<u32, 15>{pix[0],         pix[3],   bits[2],  bits[3],  bits[4],
                                       bits[5],        bits[6],  bits[7],  bits[8],  bits[9],
                                       bits[10] >> 24, bits[11], bits[12], bits[13], bits[14]};
        };
        {
            std::array<Vec, 10> saved;
            std::copy_n(world + 13, saved.size(), saved.begin());
            v.solarMask[0] = {ReadImage, field.descriptor()};
            v.solarMask[1] = {ReadImage, depth.descriptor()};
            world[13] = {0, 0, .25f, .8f};
            world[15][2] = 0;
            world[17] = world[18] = {0, 1, 0, 0};
            world[19] = world[21] = {0, 0, 900000, .0001f};
            world[20] = world[22] = {};
            auto transmission = [&](float cover) { return std::bit_cast<float>(run(cover, 1, 8)[3]); };
            require(std::abs(transmission(0) - .8f) < .001f, "directional mask blend");
            // Only the left column is opaque. The two offsets move
            // the sample to opposite sides of the projected texture.
            constexpr u32 columns[] = {255, 0, 255, 0};
            require(pattern.create(sizeof(columns), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true), "mask pattern");
            std::memcpy(pattern.ptr, columns, sizeof(columns));
            world[13][2] = 0;
            world[19][3] = .00001f;
            asymmetric = true;
            world[19][0] = .25f;
            require(std::abs(transmission(0) - .2f) < .002f, "east mask offset");
            world[19][0] = -.25f;
            require(std::abs(transmission(0) - 1) < .002f, "west mask offset");
            world[19][0] = 0;
            // Put a 64 m half-repeat across two cells. The coarse
            // sample is 32 m east. The local sample is only 2 m east.
            auto eye = world[6];
            world[6] = {};
            world[19][3] = 1.f / 64;
            auto grids = run(0, 1, 8);
            require(std::abs(std::bit_cast<float>(grids[3]) - .2f) < .002f &&
                        std::abs(std::bit_cast<float>(grids[11]) - .575f) < .003f,
                    "near and far solar grids");
            world[6] = eye;
            world[19][3] = .00001f;
            asymmetric = false;
            world[13][2] = 1;
            require(std::abs(transmission(0) - .2f) < .001f, "second mask independent of cloud volume");
            world[21][2] = 0;
            require(std::abs(transmission(0) - 1) < .001f, "invalid projection must retain traced cloud");
            world[21][2] = 900000;
            world[15][2] = .5f;
            auto projected = transmission(1);
            v.solarMask[0] = v.solarMask[1] = {};
            auto withoutMask = transmission(1);
            world[15][2] = 1;
            auto raw = transmission(1);
            std::cout << "overcast factor=" << raw << " scaled=" << withoutMask << "\n";
            require(raw > 0 && raw < .1f, "clouds at full shadow strength");
            require(std::abs(withoutMask - (.5f + .5f * raw)) < .001f, "partial unprojected cloud shadow");
            require(std::abs(projected - (.1f + .1f * raw)) < .001f, "double-applied cloud shadow");
            world[15][2] = 0;
            require(transmission(1) == 1, "disabled shadows still dimmed unprojected sunlight");
            restir.authoredClouds = false;
            require(std::abs(transmission(1) - raw) < .001f, "unscaled cloud diagnostic");
            restir.authoredClouds = true;
            std::copy(saved.begin(), saved.end(), world + 13);
        }
        // Cloud illumination and shadow opacity are independent. Compare
        // the GPU inputs to both scattering events, before random walks
        // and temporal filtering can obscure the source calibration.
        auto checkCloudSource = [&](float fixedBeam = 0.f, float tintWeight = 1.f) {
            float level = params[6][1];
            auto bright = run(1, 1, 8);
            float beam = fixedBeam;
            if (fixedBeam == 0) {
                // In a planetary sky the weather brightness limits the
                // incident horizontal irradiance, in scene units.
                auto channel = [&](u32 k) { return std::bit_cast<float>(bright[12 + k]) / *exposure; };
                float horizontal =
                    world[24][1] * (.2126f * channel(0) + .7152f * channel(1) + .0722f * channel(2));
                beam = (1 - tintWeight) * world[15][1] + tintWeight * horizontal;
            }
            params[6][1] = beam * .25f / 3.14159265f;
            auto faint = run(1, 1, 8, true);
            params[6][1] = level;
            require(faint[10] == 1, "cloud history survived a brightness change");
            require(faint[11] == bright[11] && std::bit_cast<float>(bright[11]) < 1.f,
                    "cloud brightness changed optical depth");
            for (u32 j = 0; j < 3; ++j) {
                float full = std::bit_cast<float>(bright[12 + j]);
                float dim = std::bit_cast<float>(faint[12 + j]);
                require(full > 0 && std::abs(dim / full - .25f) < .001f, "cloud source scale");
                require(bright[4 + j] == faint[4 + j], "cloud brightness changed surface sun");
            }
            return bright;
        };
        {
            auto original = world[1];
            world[1] = {4, 6, 8, 0};
            auto full = checkCloudSource(8);
            for (u32 j = 0; j < 3; ++j)
                require(full[12 + j] == full[4 + j], "bright fixed weather amplified the sun");
            world[1] = {};
            auto noSun = run(1, 1, 8);
            require(!(noSun[12] | noSun[13] | noSun[14]), "weather introduced a new sun");
            world[1] = original;
        }
        auto empty = run(0, 1, 8);
        auto lit = run(1, 1, 8);
        auto again = run(1, 1, 8, true);
        auto hidden = run(1, 0, 8, true);
        require(lit[10] == 1 && again[10] > 1 && hidden[10] == 0, "cloud history and occlusion");
        // A 20 degree pan moves the centre ray four samples. Neither
        // it nor a direct neighbour of the same pixel can pass the previous
        // view test. Only geometric reprojection can retain the reservoir.
        auto right = params[0], front = params[3];
        auto turn = [&](float angle) {
            params[0] = {0.6f * std::cos(angle), -0.6f * std::sin(angle), 0, 0};
            params[3] = {std::sin(angle), std::cos(angle), 0, 0};
        };
        turn(0);
        auto first = run(1, 1, 8, true);
        turn(0.35f);
        auto panned = run(1, 1, 8, true);
        turn(-0.45f);
        auto outside = run(1, 1, 8, true);
        auto previousSun = world[1];
        world[1][0] += 1;
        auto changed = run(1, 1, 8, true);
        world[1] = previousSun;
        params[0] = right;
        params[3] = front;
        std::cout << "cloud path mass " << first[10] << " after turn " << panned[10] << " outside "
                  << outside[10] << " relit " << changed[10] << "\n";
        require(first[10] == 1 && panned[10] > 1 && outside[10] == 1 && changed[10] == 1,
                "cloud reprojection and invalidation");
        std::cout << "cloud opacity bits=" << lit[1] << " red=" << lit[0] << " sky=" << std::hex << lit[2]
                  << std::dec << "\n";
        require(!empty[0] && !empty[1] && empty[2], "clear environment");
        require(lit[0] > 0 && lit[0] < 0x7c00 && lit[1] > 0 && lit[1] <= 0x3c00 && again[0] && again[1] &&
                    lit[2] != empty[2],
                "scattered sun and sky");
        require(!hidden[0] && !hidden[1] && hidden[2], "cloud behind geometry");
        auto unlit = run(1, 1, 14);
        require(!unlit[0] && unlit[1] && !unlit[2], "transport-off cloud radiance");
        require(std::bit_cast<float>(empty[3]) == 1, "clear sky dimmed direct sunlight");
        world[10] = {};
        // A zero-intensity second layer must completely mask the first
        // in the indirect lighting environment as well as the visible sky.
        world[10] = {2, 1, 1, 1};
        world[13][2] = 1;
        auto second = run(0, 1, 8);
        require(!second[2], "indirect sky layer isolation");
        world[10] = {};
        world[13] = {};
        // A cloud with a black sky can still receive sunlight through
        // a second scatter. Isolate that path by switching the sun off.
        auto power = world[1];
        world[1] = {};
        auto onlySky = run(1, 1, 7);
        require(!onlySky[0] && onlySky[1] && !onlySky[2], "cloud view reset and skylight");
        world[1] = power;
        bool bounced = false;
        for (int i = 0; i < 4; ++i) {
            auto indirect = run(1, 1, 7);
            require(indirect[0] < 0x7c00 && indirect[1], "indirect cloud bounds");
            bounced |= indirect[0] > 0;
        }
        require(bounced, "missing second scatter with no background");
        // For a vertical ray both exponential density profiles have a
        // closed form integral. Validate all three colour channels.
        auto source = world[15], tint = world[23], direction = world[24];
        world[15] = {1, 1, 0, 0};
        world[23] = {1, 1, 1, 0};
        world[24] = {0, 1, 0, 1};
        params[5] = {.4f, .8f, 1.6f, 0};
        world[1] = {1, 1, 1, 0};
        checkCloudSource();
        world[24] = {.8f, .6f, 0, 1};
        *exposure = .125f;
        checkCloudSource();
        world[1] = {.5f, .5f, .5f, 0};
        checkCloudSource(0, .5f);
        world[1] = {};
        checkCloudSource(0, 0);
        world[1] = power;
        *exposure = 1;
        world[24] = {0, 1, 0, 1};
        params[5] = {};
        // Compare both uses of the same column at zenith. The primary
        // skydome already integrates the first order, so only the higher
        // orders may be present in its clear cloud composite.
        auto scatter = restir.multipleSky;
        restir.multipleSky = false;
        auto single = run(0, 1, 8);
        restir.multipleSky = true;
        auto clean = run(0, 1, 8);
        auto occluded = run(0, 0, 8);
        require(!single[0] && !clean[1] && !occluded[0] && !occluded[1], "multiple scattering depth");
        auto depthIntegral = [](double h) { return h * (std::exp(-100 / h) - std::exp(-6000 / h)); };
        for (u32 j = 0; j < 3; ++j) {
            double exact = std::exp(-medium[1][1 + j] * depthIntegral(medium[1][0]) -
                                    medium[3][j] * depthIntegral(medium[2][0]));
            float measured = std::bit_cast<float>(clean[4 + j]);
            require(std::abs(measured - exact) < 0.004, "atmospheric extinction");
        }
        std::cout << "atmospheric transmittance=" << std::bit_cast<float>(clean[4]) << " "
                  << std::bit_cast<float>(clean[5]) << " " << std::bit_cast<float>(clean[6]) << "\n";
        auto heights = params[14];
        auto distances = params[10];
        params[14] = {2500, 3500, 0, 1};
        params[10][0] = 20000;
        auto split = run(0, 1, 8);
        auto decode = [](u32 bits, u32 j) {
            return std::ldexp(double((bits >> (8 * j)) & 255) / 255., int(bits >> 24) - 127);
        };
        for (u32 j = 0; j < 3; ++j) {
            double foreground = decode(split[7], j), T = decode(split[8], j);
            double above = decode(split[9], j), combined = decode(split[2], j);
            double clearSky = decode(clean[2], j);
            double firstOrder = decode(single[2], j);
            std::cout << "scattering channel=" << j << " single=" << firstOrder
                      << " multiple=" << clearSky - firstOrder << "\n";
            require(firstOrder > 0 && clearSky > firstOrder && clearSky < 2 * firstOrder,
                    "sky scattering order energy");
            require(single[4 + j] == clean[4 + j], "scattering changed sunlight");
            if (j == 0) {
                double camera = std::ldexp(double(1024 + (clean[0] & 1023)), int(clean[0] >> 10) - 25);
                require(clean[0] >= 1024 && clean[0] < 0x7c00 &&
                            std::abs(camera - (clearSky - firstOrder)) < 0.02 * clearSky,
                        "sky scattering added twice");
            }
            std::cout << "sky split " << foreground << " T=" << T << " upper=" << above
                      << " combined=" << combined << " clear=" << clearSky << "\n";
            require(foreground > 0 && T > 0 && T < 1 && above > 0, "cloud air column");
            // Each packed value has one exponent shared by RGB. A small
            // red component can be only a few codes wide under a blue sky.
            // Compare against a propagated half-step in these actual codes.
            auto unit = [](u32 bits) { return std::ldexp(0.5 / 255., int(bits >> 24) - 127); };
            double rounding = unit(split[7]) + unit(split[2]) + T * unit(split[9]) +
                              (above + unit(split[9])) * unit(split[8]);
            require(std::abs(foreground + T * above - combined) <= rounding + 1e-6, "split sky conservation");
            require(std::abs(combined - clearSky) <= 0.02 * clearSky + unit(split[2]) + unit(clean[2]),
                    "clear sky changed with cloud altitude");
        }
        // Compare integrated horizontal irradiance, including the direct
        // beam, with and without the high scattering layer. Use a tilted
        // sun and a directional lobe to exercise both normalization terms.
        require(dome.create(128 * 64 * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true), "sky test readback");
        measureDome = true;
        auto initialSun = world[0], initialLight = world[15], initialDisk = world[24];
        int oldShare = restir.hazePercent;
        world[0] = {0.6f, 0.8f, 0, 0};
        world[24] = {0.6f, 0.8f, 0, 1};
        world[15] = {1, 10, 0, 1};
        medium[3][3] = 0.76f;
        auto skyPower = [&](u32 channel) {
            double total = 0;
            auto bits = static_cast<u32*>(dome.ptr);
            for (u32 j = 0; j < 128 * 64; ++j)
                total += (double(j / 128) + 0.5) / 64 * decode(bits[j], channel);
            return total * (2 * 3.141592653589793 / (128 * 64));
        };
        restir.hazePercent = 0;
        auto clearDay = run(0, 1, 8);
        double original[] = {skyPower(0), skyPower(1), skyPower(2)};
        restir.hazePercent = 12;
        auto hazyDay = run(0, 1, 8);
        double lastShare = 0;
        for (u32 j = 0; j < 3; ++j) {
            double beam = std::bit_cast<float>(clearDay[4 + j]);
            double reduced = std::bit_cast<float>(hazyDay[4 + j]);
            double gain = skyPower(j) - original[j];
            double loss = (beam - reduced) * world[0][1];
            std::cout << "solar balance channel=" << j << " sky gain=" << gain << " beam loss=" << loss
                      << "\n";
            double share = 1 - reduced / beam;
            require(beam > 0 && share > lastShare && share < 0.12, "spectral beam share");
            lastShare = share;
            require(gain > 0 && std::abs(gain - loss) < loss * 0.012, "hemispherical energy conservation");
        }
        require(hazyDay[0] > clearDay[0], "scattered sunlight missing from visible sky");
        world[15][3] = 0;
        auto noSun = run(0, 1, 8);
        require(noSun[4] == clearDay[4] && noSun[2] == clearDay[2], "interior sky changed");
        world[0] = initialSun;
        world[24] = initialDisk;
        world[15] = initialLight;
        medium[3][3] = 0;
        measureDome = false;
        restir.hazePercent = oldShare;
        auto darkCloud = run(1, 1, 14);
        require(!darkCloud[0] && darkCloud[1] && !darkCloud[2], "radiance leaked through cloud air");
        params[14] = heights;
        params[10] = distances;
        run(0, 1, 8);
        std::cout << "indirect cloud path and front-to-back sky composition passed\n";
        // Compare the clear-air integration to an independent finite
        // exponential column along one camera ray. All 32 nodes share
        // the eye. Both radiance and extinction must be monotone.
        auto cameraAir = [&](u32 mode) {
            restir.cloudFrame = d.frame.load() + 1;
            restir.cloudMode = mode;
            render(mode);
            f.begin();
            auto cb = c.handle;
            barrier(d, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageOffset = {31, 17, 0};
            copy.imageExtent = {1, 1, 64};
            vkCmdCopyImageToBuffer(cb, restir.viewAir.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1,
                                   &copy);
            barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            auto* p = static_cast<uint16_t*>(readback.ptr);
            auto value = [&](u32 i, u32 color) {
                u32 half = p[i * 4 + color];
                require(!(half & 32768) && (half >> 10) < 31, "negative or invalid camera air value");
                return std::ldexp(double((half & 1023) + (half >= 1024 ? 1024 : 0)),
                                  std::max(1, int(half >> 10)) - 25);
            };
            for (u32 j = 0; j < 3; ++j) {
                require(value(0, j) == 0 && value(32, j) == 1, "camera air boundary");
                for (u32 k = 1; k < 32; ++k) {
                    const double u = double(k) / 31, t = u * u * u;
                    constexpr double dy = 100. / 36, dx = -100. / 64;
                    const double ds = std::sqrt(1e4 + dy * dy + dx * dx);
                    auto column = [&](double scale) {
                        return std::exp(-100 / scale) * ds * scale / dy * (1 - std::exp(-t * dy / scale));
                    };
                    double expected =
                        mode == 14 ? 1
                                   : std::exp(-medium[1][1 + j] * column(800) - medium[3][j] * column(120));
                    require(std::abs(value(k + 32, j) - expected) < 0.0007, "camera air transmittance");
                    require(value(k, j) >= value(k - 1, j) && value(32 + k, j) <= value(31 + k, j),
                            "camera air prefix order");
                }
            }
            double light = value(31, 2);
            std::cout << "aerial mode=" << mode << " blue=" << light << " T=" << value(63, 2) << "\n";
            require(mode == 14 ? light == 0 : light > 0, "camera air scattering");
        };
        cameraAir(6);
        cameraAir(7);
        cameraAir(8);
        // Keep the GPU sky when cloud lighting is recorded second. Reject
        // a stale atlas and let camera collisions reset fog independently.
        restir.cloudFrame = d.frame.load();
        render(8, 1, false);
        require((restir.weatherFlags & 8) != 0, "sky lost to worker recording order");
        auto eye = camera.position[0];
        camera.position[0] = eye + 2.4f;
        restir.cloudFrame = d.frame.load();
        render(8, 1, false);
        require(restir.cameraCut && !restir.permitHistory && (restir.weatherFlags & 8) != 0,
                "abrupt dolly should keep the sky and reset view history");
        camera.position[0] = eye + 7;
        restir.cloudFrame = d.frame.load();
        render(8, 1, false);
        require(restir.cameraCut && (restir.weatherFlags & 8) == 0, "sky bridged a large camera jump");
        camera.position[0] = eye;
        restir.cloudFrame = d.frame.load() + 1;
        render(8);
        restir.cloudFrame = d.frame.load() - 1;
        render(8, 1, false);
        require((restir.weatherFlags & 8) == 0, "stale sky reused after a gap");
        restir.cloudFrame = d.frame.load();
        render(8, 1, true);
        require((restir.weatherFlags & 8) == 0, "previous sky survived a reset");
        restir.cloudFrame = d.frame.load();
        restir.cloudMode = 7;
        render(8, 1, false);
        require((restir.weatherFlags & 8) == 0, "previous sky survived a relight");
        cameraAir(14);
        {
            // A stock shaft composite changes render targets. Its replacement
            // must keep every HDR channel intact and ignore the shaft texture.
            GpuImage hdr{d};
            require(hdr.create(1, 1, VK_FORMAT_R16G16B16A16_SFLOAT), "HDR input");
            f.begin();
            clear(hdr, {.125f, 1.5f, 32.f, .25f});
            barrier(d, f.c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            f.submit();
            SkyTest handoff(d);
            handoff.setup(v.lighting, air, v.scale, field, restir.linearRepeat, &hdr);
            auto copyPass = handoff.material(0x63f153b41c683df4ull);
            f.begin();
            handoff.render(f.c.handle, copyPass->pipeline, readback.buffer);
            f.submit();
            Vec copied;
            std::memcpy(copied.data(), readback.ptr, sizeof(copied));
            require(copied == Vec{.125f, 1.5f, 32.f, 1.f}, "scene lost or clamped after shaft suppression");
        }
        {
            SkyTest skyPass(d);
            skyPass.setup(v.lighting, air, v.scale, field, restir.linearRepeat);
            auto sample = [&](VkPipeline p) {
                f.begin();
                skyPass.render(f.c.handle, p, readback.buffer);
                f.submit();
                Vec value;
                std::memcpy(value.data(), readback.ptr, 16);
                return value;
            };
            for (auto id : {0xcf6f6af6f4c53631ull, 0x184fc24b42baae08ull}) {
                auto pair = skyPass.material(id);
                auto lit = sample(pair->pipeline);
                auto dark = sample(pair->emissionOnly);
                require(lit[2] > lit[0] && lit[0] > 0 && lit[2] < 2 && lit[3] == 1, "sky in-scattering");
                require(dark[0] == 0 && dark[1] == 0 && dark[2] == 0 && dark[3] == 1, "sky transport off");
                world[12] = {1, 2, 0, 0};
                auto art = sample(pair->emissionOnly);
                // The authored transition factor is the third component
                // of row 13. A distinct direction starts at the next row.
                world[13][2] = .75f;
                world[14][0] = .05f;
                world[11] = {1, 0, 0, 1};
                auto blend = sample(pair->emissionOnly);
                require(blend[0] == .75f && blend[1] == 0 && blend[2] == .5f, "sky layer blend offset");
                world[12] = {};
                world[11] = {};
                world[13] = {};
                world[14] = {};
                require(art[2] == 2 && art[1] == 0 && art[0] == 0, "textured sky emission");
                std::cout << "skydome RGB=" << lit[0] << " " << lit[1] << " " << lit[2]
                          << " emission=" << art[2] << "\n";
            }
        }
        world[24][1] = -1;
        auto night = run(0, 1, 8);
        require(!night[0] && !night[2] && !night[4] && !night[5] && !night[6], "sun below horizon");
        world[15] = source;
        world[23] = tint;
        world[24] = direction;
        restir.multipleSky = scatter;
        world[10] = sky;
        world[0] = axis;
        c.csSets = {};
        for (auto* a : {&field, &shape, &depth, &cloud}) {
            d.images.erase(a->image);
            d.views.erase(a->view);
        }
        for (auto s : {set0, set1, set5})
            d.sets.erase(s);
        d.buffers.erase(b.buffer);
        d.memories.erase(b.memory);
        ++d.frame;
    }
    void fogScene() {
        // Odd dimensions exercise partial bricks. A uniform projector with
        // isotropic scattering should give exactly one in the incident grid.
        constexpr u32 x = 13, y = 9, z = 7;
        GpuImage fieldA{d}, fieldB{d}, limit{d};
        require(fieldA.create(x, y, VK_FORMAT_B10G11R11_UFLOAT_PACK32, z) &&
                    fieldB.create(x, y, VK_FORMAT_B10G11R11_UFLOAT_PACK32, z) &&
                    limit.create(x, y, VK_FORMAT_R8_UNORM),
                "fog resources");
        Descriptor setup{}, motion{}, light{};
        Vec* q = static_cast<Vec*>(buffer(setup, 544, UBO));
        q[23] = {0.02f, 19, 1000, -1};
        q[24] = {0.001f, 0, 0, 0};
        q[30] = {0, 0, 1, 1};
        q[31][0] = std::bit_cast<float>(128u);
        Vec* repro = static_cast<Vec*>(buffer(motion, 192, UBO));
        for (u32 j = 0; j < 4; ++j)
            repro[j][j] = 1;
        repro[4] = {0, 0.001f, 0, 0.001f};
        std::copy_n(q + 23, 3, repro + 5);
        repro[8] = {1.f / x, 1.f / y, 0, 0};
        repro[9] = {1.f / x, 1.f / y, 1.f / z, 0};
        repro[11] = {1, 1, 0, 0};
        Vec* src = static_cast<Vec*>(buffer(light, 128));
        src[0] = {0.39269908f, 0.39269908f, 0.39269908f, 0};
        src[1] = {0, 1, 0, 0};
        src[2] = {2, 2, 0, 0};
        src[3][3] = src[4][3] = src[5][3] = 0.5f;
        src[6] = {1, 1, 1, 0};
        src[7] = {0, 0, -1, 1};
        cell[1] = 0;
        cell[2] = 1;
        auto& c = f.c;
        auto set0 = reinterpret_cast<VkDescriptorSet>(uintptr_t(111));
        auto set1 = reinterpret_cast<VkDescriptorSet>(uintptr_t(112));
        c.csSets.slots[0].handle = set0;
        c.csSets.slots[1].handle = set1;
        d.sets[set0].bindings = {{1, v.lighting}, {2, v.camera}, {4, v.viewport}};
        auto& desc = d.sets[set1].bindings;
        Descriptor end{ReadImage, limit.descriptor()};
        desc = {{2, v.scale},     {10, motion},    {12, end},      {13, end},   {16, v.scale},
                {26, v.clusters}, {27, v.indices}, {28, v.lights}, {32, light}, {42, setup}};
        f.begin();
        u64 serial = 103;
        for (auto* a : {&fieldA, &fieldB, &limit}) {
            clear(*a, a == &limit ? Vec{1, 0, 0, 0} : Vec{});
            d.images[a->image] = {serial++, a->format, a->size};
            d.views[a->view] = {
                a->image, a->format, {}, a == &limit ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_3D};
        }
        f.submit();
        GpuImage* density = nullptr;
        Vec coefficients{};
        auto run = [&](GpuImage& target, GpuImage& previous, float gain, bool reset, float expected,
                       int mode = 6, GpuBuffer* material = nullptr) {
            src[7][3] = gain;
            ++camera.frame;
            f.begin();
            restir.run(c, v, g, geo, camera, mode, true, reset);
            c.replaced = true;
            if (density) {
                if (material) {
                    density->transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                    VkBufferImageCopy copy{};
                    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    copy.imageExtent = density->size;
                    vkCmdCopyBufferToImage(c.handle, material->buffer, density->image,
                                           VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
                } else
                    clear(*density, coefficients);
                barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
                desc[0] = {WriteImage, density->descriptor()};
                bool requested = restir.scatterRadius && mode >= 6 && mode <= 8;
                require(restir.prepareMedium(c) == requested, "volume material preparation");
            }
            desc[0] = {WriteImage, target.descriptor()};
            desc[1] = {ReadImage, previous.descriptor()};
            require(restir.fog(c, geo), "volume dispatch");
            barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = target.size;
            vkCmdCopyImageToBuffer(c.handle, target.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1,
                                   &copy);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            auto pixels = static_cast<u32*>(readback.ptr);
            double sum = 0;
            for (u32 j = 0; j < x * y * z; j++) {
                float value = red(pixels[j]);
                require(std::isfinite(value), "nonfinite incident radiance");
                sum += value;
                if (expected >= 0 && std::abs(value - expected) > 0.015f) {
                    std::cerr << "voxel " << j << " value=" << value << " expected=" << expected << "\n";
                    require(false, "volume scattering mismatch");
                }
            }
            return sum / (x * y * z);
        };
        run(fieldA, fieldB, 1, true, 0);
        {
            // At frame 156117 the fourth random number for incident cell
            // (0,1,2) is 1 - 2^-24. Adding it to slot 1 rounds to 2 in
            // FP32. Every slot must still be visited on a full traversal.
            Descriptor ids{}, lamps{};
            auto slots = static_cast<u32*>(buffer(ids, 3 * sizeof(u32)));
            auto list = static_cast<Vec*>(buffer(lamps, 3 * 128));
            for (u32 j = 0; j < 3; ++j) {
                slots[j] = j;
                std::copy_n(src, 8, list + 8 * j);
                list[8 * j + 7][3] = j == 1 ? 2 : 1;
            }
            auto savedPass = restir.pass;
            auto budget = restir.candidates;
            desc[27] = ids;
            desc[32] = lamps;
            cell[2] = restir.candidates = 3;
            restir.pass = 156117;
            run(fieldB, fieldA, 2, true, 1);
            restir.pass = savedPass;
            restir.candidates = budget;
            desc[27] = v.indices;
            desc[32] = light;
            cell[2] = 1;
        }
        run(fieldB, fieldA, 2, true, 1);
        {
            // Validate that the optional probe reads the same RGB field
            // and undoes both the volume encoding and exposure exactly.
            LightingProbe column(d);
            require(column.init(), "volume diagnostic init");
            f.begin();
            column.readSections = true;
            column.captureBuffer = c.handle;
            column.frame = c.trace = 1;
            column.finish(c.handle);
            GpuImage mist{d};
            require(mist.create(x, y, VK_FORMAT_R16G16B16A16_SFLOAT, z), "medium probe fixture");
            auto original = desc[0];
            column.captureMedium(c);
            require(!column.mediumHeader[0], "captured a light field as density");
            clear(mist, {1, 2, 4, 8});
            d.images[mist.image] = {serial++, mist.format, mist.size, VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
            d.views[mist.view] = {mist.image, mist.format, {}, VK_IMAGE_VIEW_TYPE_3D};
            desc[0] = {WriteImage, mist.descriptor()};
            column.captureMedium(c);
            desc[0] = original;
            auto p0 = world[7], p1 = world[8], p2 = world[9];
            world[7] = world[9] = {0, 0, 100, 0};
            world[8] = {200, 0, 100, 0};
            column.captureVolume(c, false);
            c.trace = 0;
            f.submit();
            require(column.pendingVolume && d.vk.GetEventStatus(d.handle, column.volumeDone) == VK_EVENT_SET,
                    "volume diagnostic completion");
            auto data = static_cast<Vec*>(column.samples.ptr) + 516 + 128 + 1 + 16 * 64 * 36;
            for (u32 j = 0; j < 64 * 36; ++j) {
                auto avg = data[j], peak = data[j + 64 * 36];
                require(avg[3] == z && std::abs(avg[0] * 32 - 1) <= .016 && std::abs(avg[0] - peak[0]) < 1e-5,
                        "volume column radiance");
            }
            require(column.sectionBytes == 16 * (2 + 16 * x * z), "wrong volume cross section size");
            require(column.mediumHeader[0] == x && column.mediumHeader[1] == y &&
                        column.mediumHeader[2] == z &&
                        d.vk.GetEventStatus(d.handle, column.mediumDone) == VK_EVENT_SET,
                    "missing medium sections");
            auto properties = static_cast<uint16_t*>(column.medium.ptr);
            for (u32 j = 0; j < 16 * x * z * 4; ++j)
                require(properties[j] == (15 + j % 4) * 1024, "incorrect medium cross section");
            d.images.erase(mist.image);
            d.views.erase(mist.view);
            auto slices = static_cast<Vec*>(column.sections.ptr);
            world[7] = p0;
            world[8] = p1;
            world[9] = p2;
            require(column.mediumHeader[5] == 2 && slices[1][3] == 0, "fog distance units");
            for (u32 j = 0; j < 16 * x * z; ++j) {
                auto p = slices[2 + j];
                require(std::abs(p[0] * 32 - 1) < .016, "volume section energy");
                double u = (j / z % x + .5) / x;
                double length = std::sqrt(1 + u * u) * (j % z + .5) * .1;
                require(std::abs(p[3] - length) < 1e-5, "volume section ray length");
            }
            // The one-shot event has retired. Check a contiguous series
            // and then a discarded sequence with a missing frame.
            column.flush(0);
            require(column.beginSeries(d.frame.load(), 6), "volume series startup");
            for (u32 j = 0; j < column.seriesFrames; ++j) {
                f.begin();
                column.captureVolume(c, false, true);
                f.submit();
            }
            require(column.seriesCount == column.seriesFrames && column.finishSeries(d.frame.load()),
                    "volume series retirement");
            auto columns = static_cast<Vec*>(column.series.ptr);
            for (u32 j = 0; j < column.seriesFrames * column.seriesBytes / sizeof(Vec); j += 2 * 64 * 36)
                require(columns[j][3] == z && std::abs(columns[j][0] * 32 - 1) < .016, "fog series indexing");
            auto overlap = columns + column.seriesFrames * column.seriesBytes / sizeof(Vec);
            for (u32 j = 0; j < column.seriesFrames * 64 * 36; ++j) {
                auto p = overlap[j];
                require(std::abs(p[0] * 32 - 1) < .016 && p[1] == 0 && p[2] > .9999f && p[3] < .0001f,
                        "overlap across identical cameras");
            }
            require(column.beginSeries(d.frame.load(), 6), "volume series restart");
            // A quarter-cell pan sees a bright column to the right and a
            // clipped one below. Light behind the clip must not contribute.
            constexpr u32 count = x * y * z, centre = (y / 2) * x + x / 2;
            GpuBuffer history{d};
            require(history.create(count * 4 + x * y, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true),
                    "fog history upload");
            auto rgb = static_cast<u32*>(history.ptr);
            std::fill_n(rgb, count, 0u);
            for (u32 j = 0; j < z; ++j) {
                auto i = j * x * y + centre;
                rgb[i + 1] = 17u << 6 | 17u << 17 | 17u << 27; // white, 4
                if (j)
                    rgb[i + x] = 19u << 6 | 19u << 17 | 19u << 27; // white, 16 behind the wall
            }
            auto ends = reinterpret_cast<uint8_t*>(rgb + count);
            std::fill_n(ends, x * y, 255);
            ends[centre + x] = 0;
            repro[3][0] = .5f / x;
            repro[3][1] = -.5f / y;
            f.begin();
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = fieldA.size;
            vkCmdCopyBufferToImage(c.handle, history.buffer, fieldA.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
            copy.bufferOffset = count * 4;
            copy.imageExtent = limit.size;
            vkCmdCopyBufferToImage(c.handle, history.buffer, limit.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            column.captureVolume(c, false, true);
            f.submit();
            // The first slice keeps all four weights. The rest drop 3/16
            // and normalize the right neighbour's 3/16 by the remaining 13/16.
            auto edge = overlap[18 * 64 + 32];
            float expected = (.75f + (z - 1) * (12.f / 13.f)) / z;
            std::cout << "fog edge history " << edge[1] * 32 << " expected " << expected << "\n";
            require(std::abs(edge[1] * 32 - expected) < .003f && edge[2] > .9999f &&
                        std::abs(edge[3] - std::sqrt(.125f)) < .001f,
                    "clipped fog history weights");
            repro[3][0] = repro[3][1] = 0;
            f.begin();
            clear(fieldA, {});
            clear(limit, {1, 0, 0, 0});
            f.submit(); // skip one frame to invalidate the series
            f.begin();
            column.captureVolume(c, false, true);
            f.submit();
            require(column.seriesInvalid && column.finishSeries(d.frame.load()),
                    "gap in fog series accepted");
        }
        run(fieldA, fieldB, 1, false, 1.f - .158f);
        // A real pan keeps the moving weight. Stopping briefly favours
        // new light while the reprojected coarse estimate catches up.
        {
            auto original = camera.position[0];
            run(fieldB, fieldA, 2, true, 1);
            camera.position[0] += .2f;
            run(fieldA, fieldB, 1, false, .89f);
            require(restir.fogMotion == 15, "fog did not detect camera translation");
            run(fieldB, fieldA, 2, false, .89f + .11f * .158f);
            require(restir.fogMotion == 14, "fog did not detect end of turn");
            camera.position[0] = original;

            // At rest every corner must be trusted once per cycle.
            // Compare a small light step with a sudden blackout.
            auto interleave = restir.interleave;
            restir.interleave = true;
            run(fieldB, fieldA, 2, true, 1);
            for (int j = 0; j < 7; ++j) {
                run(fieldA, fieldB, 2, false, 1);
                run(fieldB, fieldA, 2, false, 1);
            }
            require(restir.fogMotion == 0, "stationary fog history did not settle");
            run(fieldA, fieldB, 1.6f, false, -1);
            auto pixels = static_cast<u32*>(readback.ptr);
            auto cornerWeight = [&](u32 j) {
                u32 px = j % x, py = j / x % y, layer = j / (x * y);
                u32 phase = (restir.pass - 1) ^ layer ^ (layer >> 2);
                bool sameX = px == x - 1 || ((px ^ phase ^ (phase >> 1)) & 1) == 0;
                bool sameY = py == y - 1 || ((py ^ (phase >> 1)) & 1) == 0;
                return sameX && sameY ? .11f : sameX || sameY ? .035f : .015f;
            };
            for (u32 j = 0; j < x * y * z; ++j) {
                require(std::abs(red(pixels[j]) - (1 - .4f * cornerWeight(j))) < .007f,
                        "stationary beam corner or partial tile weight");
            }
            // A small light change is below one packed step per frame on
            // most corners. It must still travel through history in both
            // directions, including the five-bit mantissa in blue.
            constexpr float dim = .90625f;
            for (float end : {dim, 1.f}) {
                float start = end == dim ? 1.f : dim;
                run(fieldB, fieldA, 1 + start, true, start);
                restir.fogMotion = 0;
                for (u32 j = 0; j < 32; ++j) {
                    run(fieldA, fieldB, 1 + end, false, -1);
                    run(fieldB, fieldA, 1 + end, false, -1);
                }
                double error = 0, blue = 0;
                for (u32 j = 0; j < x * y * z; ++j) {
                    error += std::abs(red(pixels[j]) - end);
                    // Shift blue into the R11 decoder, padding the
                    // five-bit mantissa with one low zero bit.
                    blue += std::abs(red((pixels[j] >> 22) << 1) - end);
                }
                error /= x * y * z;
                blue /= x * y * z;
                std::cout << "fog step to " << end << " mean error=" << error << " blue=" << blue << "\n";
                require(error < .012 && blue < .015, "fog history stuck on a small light change");
            }
            // Equal time in a shaft and its shadow should keep the mean
            // radiance. In eight frames each corner sees both intensities
            // with every sampling weight, including on partial tiles.
            run(fieldB, fieldA, 2, true, 1);
            restir.fogMotion = 0;
            double energy = 0;
            for (u32 j = 0; j < 80; ++j) {
                float gain = (j ^ (j >> 2)) & 1 ? 2.75f : 1.25f;
                double value = j & 1 ? run(fieldB, fieldA, gain, false, -1)
                                     : run(fieldA, fieldB, gain, false, -1);
                if (j >= 32)
                    energy += value / 48;
            }
            std::cout << "alternating fog mean=" << energy << "\n";
            require(std::abs(energy - 1) < .035, "biased interleaved fog history");
            // A one-column shaft can be narrower than the 2x2 incident
            // grid. On slice zero every even column gets unit light and
            // every odd column is dark. Drive the source in phase with
            // the measured column, then check the time-averaged image.
            run(fieldB, fieldA, 1.5f, true, .5f);
            restir.fogMotion = 0;
            double lit = 0, shadow = 0;
            for (u32 j = 0; j < 80; ++j) {
                u32 phase = restir.pass;
                float gain = (phase ^ (phase >> 1)) & 1 ? 1.f : 2.f;
                if (j & 1)
                    run(fieldB, fieldA, gain, false, -1);
                else
                    run(fieldA, fieldB, gain, false, -1);
                if (j >= 48) {
                    for (u32 py = 0; py + 1 < y; ++py)
                        for (u32 px = 0; px + 1 < x; px += 2) {
                            lit += red(pixels[py * x + px]);
                            shadow += red(pixels[py * x + px + 1]);
                        }
                }
            }
            constexpr double samples = 32 * (y - 1) * (x / 2);
            lit /= samples;
            shadow /= samples;
            std::cout << "thin fog beams=" << lit << '/' << shadow << "\n";
            require(std::abs(lit + shadow - 1) < .02 && lit - shadow > .44,
                    "stationary shafts lost light or contrast");
            // Even a completely black sample can be a shadow miss.
            // At rest its weight also depends only on the footprint.
            // Verify the transient and convergence after a real blackout.
            run(fieldB, fieldA, 2, true, 1);
            restir.fogMotion = 0;
            for (u32 j = 0; j < 64; ++j) {
                double value = j & 1 ? run(fieldB, fieldA, 1, false, -1)
                                     : run(fieldA, fieldB, 1, false, -1);
                if (j == 0) {
                    for (u32 i = 0; i < x * y * z; ++i)
                        require(std::abs(red(pixels[i]) - (1 - cornerWeight(i))) <= 1.f / 128,
                                "unexpected stationary shadow weight");
                }
                if (j == 63) {
                    std::cout << "fog after blackout=" << value << "\n";
                    require(value < .05, "stationary shadow did not converge");
                }
            }
            restir.interleave = interleave;
        }
        // The last column is half a tile. A constant view with identical
        // current and previous grid pitch must leave a narrow beam fixed.
        // Using the padded width to compute the ray moves the beam by
        // almost half a cell at the right edge on every frame.
        {
            run(fieldA, fieldB, 2, true, 1);
            GpuBuffer stripe{d};
            require(stripe.create(x * y * z * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true), "beam upload");
            auto data = static_cast<u32*>(stripe.ptr);
            for (u32 j = 0; j < x * y * z; j++)
                data[j] = j % x == x - 2 ? 0x3c0u : 0; // red=1, G=B=0 in B10G11R11
            f.begin();
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = fieldA.size;
            vkCmdCopyBufferToImage(c.handle, stripe.buffer, fieldA.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            f.submit();
            repro[8][0] = 1.f / (x - .5f);
            run(fieldB, fieldA, 1, false, -1);
            auto pixels = static_cast<u32*>(readback.ptr);
            for (u32 j = 0; j < x * y * z; j++) {
                float reference = j % x == x - 2 ? 1.f - .158f : 0;
                require(std::abs(red(pixels[j]) - reference) < .015f,
                        "stationary shaft drifted on a partial grid");
            }
            repro[8][0] = 1.f / x;

            // Projection jitter fits within the centre cell. A nearby
            // column must stay dark in both directions of the jitter.
            auto interleave = restir.interleave;
            restir.interleave = true;
            repro[11][2] = .125f / x;
            run(fieldA, fieldB, 1, false, -1);
            repro[11][2] = -.125f / x;
            run(fieldB, fieldA, 1, false, -1);
            for (u32 j = 0; j < x * y * z; ++j)
                require(j % x == x - 2 ? red(pixels[j]) > .55f : red(pixels[j]) == 0,
                        "projection jitter blurred a stationary shaft");
            repro[11][2] = 0;
            restir.interleave = interleave;

            // Reproject a quarter texel right and down. Three columns
            // are visible, with weights 9, 3 and 3. Only one of the
            // latter two contains the stripe. The hidden column would
            // incorrectly increase its contribution from 1/5 to 1/4.
            GpuImage previousLimit{d};
            GpuBuffer limits{d};
            require(previousLimit.create(x, y, VK_FORMAT_R8_UNORM) &&
                        limits.create(x * y, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true),
                    "history edge inputs");
            auto endData = static_cast<unsigned char*>(limits.ptr);
            std::fill_n(endData, x * y, 255);
            endData[(y / 2 + 1) * x + x - 2] = 0;
            f.begin();
            previousLimit.transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            copy.imageExtent = previousLimit.size;
            vkCmdCopyBufferToImage(c.handle, limits.buffer, previousLimit.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                                   &copy);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            f.submit();
            desc[13] = {ReadImage, previousLimit.descriptor()};
            // Restore the red stripe after advancing the history image.
            auto edge = [&](float dx, float dy) {
                repro[11][2] = dx / x;
                repro[11][3] = dy / y;
                run(fieldA, fieldB, 1, true, 0);
                f.begin();
                copy.imageExtent = fieldA.size;
                vkCmdCopyBufferToImage(c.handle, stripe.buffer, fieldA.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                                       &copy);
                barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
                f.submit();
                run(fieldB, fieldA, 1, false, -1);
            };
            edge(.25f, .25f);
            auto center = ((z / 2) * y + y / 2) * x + x - 3;
            require(std::abs(red(pixels[center]) - (1.f - .158f) * .2f) < .01f &&
                        std::abs(red(pixels[center - x]) - (1.f - .158f) * .25f) < .01f,
                    "partially occluded shaft reprojection");
            // Move down the same stripe toward the clipped column. A
            // shift of .002 cells across the boundary between the two
            // must not erase the still-visible half of the footprint.
            auto stripeAt = [&](float dy) {
                edge(0, dy);
                return red(pixels[center + 1]);
            };
            float before = stripeAt(.499f), after = stripeAt(.501f);
            float quarter = stripeAt(.75f);
            // The column ends after the first slice. A position 3/8 of
            // a cell past its centre has half the normal confidence.
            repro[5][3] += .375f;
            float hidden = stripeAt(1.f);
            float last = red(pixels[(y / 2 + 1) * x - 2]);
            repro[5][3] -= .375f;
            std::cout << "shaft crossing " << before << " " << after << " " << quarter << " " << hidden
                      << "\n";
            require(before > .80f && std::abs(after - before) < .02f &&
                        std::abs(quarter - .5f * before) < .02f && hidden == 0,
                    "shaft blink at a moving depth edge");
            require(std::abs(last - quarter) < .02f, "shaft blink at the final depth slice");
            repro[11][2] = repro[11][3] = 0;
            desc[13] = end;
            restir.volumeMode = 7;
            run(fieldA, fieldB, 1, true, -1, 8);
            restir.volumeMode = 6;
            run(fieldB, fieldA, 2, true, 1, 8);
            restir.volumeMode = 8;
        }
        // Trace one ray per tile, with every nonempty combination of
        // clipped columns. Checkerboard light makes a half-texel shift
        // mix in the wrong neighbour even when every ray has weight one.
        {
            constexpr u32 w2 = (x + 1) / 2, h2 = (y + 1) / 2, count = w2 * h2 * z;
            auto& field = *restir.fogField;
            GpuBuffer upload{d};
            require(upload.create(count * 8 + x * y, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true),
                    "direct fog upload");
            auto data = static_cast<uint16_t*>(upload.ptr);
            for (u32 j = 0; j < count; ++j) {
                data[4 * j] = ((j % (w2 * h2)) & 1) ? 0x3c00 : 0x3800; // 1 or 0.5
                data[4 * j + 1] = data[4 * j + 2] = 0;
                data[4 * j + 3] = 0x3c00; // valid
            }
            auto ends = reinterpret_cast<uint8_t*>(data + count * 4);
            for (u32 py = 0; py < y; ++py)
                for (u32 px = 0; px < x; ++px) {
                    u32 tile = (py / 2) * (x / 2) + px / 2;
                    u32 mask = 1 + (tile % 15);
                    if (px == x - 1 || py == y - 1)
                        mask = 1; // also exercise the partial tiles
                    ends[py * x + px] = (mask >> ((py & 1) * 2 + (px & 1))) & 1 ? 255 : 0;
                }
            f.begin();
            clear(field.filtered[0], {});
            clear(fieldA, {.75f, 0, 0, 0});
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = field.size;
            vkCmdCopyBufferToImage(c.handle, upload.buffer, field.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
            copy.bufferOffset = count * 8;
            copy.imageExtent = limit.size;
            vkCmdCopyBufferToImage(c.handle, upload.buffer, limit.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            f.submit();
            VkDescriptorImageInfo linear{restir.linearClamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
            Arg args[] = {setup, motion,  v.viewport, field,  fieldA, end,
                          end,   v.scale, v.scale,    linear, fieldB, field.filtered[0]};
            auto reconstruct = [&](u32 flags) {
                Restir::FogFilter filter{};
                filter.flags = flags;
                filter.detail = 1;
                restir.volumeFilter.run(c.handle, groups(x, 8), groups(y, 4), groups(z, 4), args, &filter);
                barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                copy.bufferOffset = 0;
                copy.imageExtent = fieldB.size;
                vkCmdCopyImageToBuffer(c.handle, fieldB.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1,
                                       &copy);
                barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
                f.submit();
                return static_cast<u32*>(readback.ptr);
            };
            for (u32 reuse : {0u, 1u}) {
                f.begin();
                auto pixels = reconstruct(2 | reuse);
                float worst = 0;
                for (u32 j = 0; j < count; ++j) {
                    u32 layer = j / (w2 * h2), gx = j % w2, gy = j / w2 % h2;
                    u32 phase = layer ^ (layer >> 2);
                    u32 px = std::min(gx * 2 + ((phase ^ (phase >> 1)) & 1), x - 1);
                    u32 py = std::min(gy * 2 + ((phase >> 1) & 1), y - 1);
                    // The tracer prefers the same row, then the same column.
                    for (u32 step : {0u, 1u, 2u, 3u}) {
                        u32 i = px ^ (step & 1), k = py ^ (step >> 1);
                        if (i >= x || k >= y || layer > ends[k * x + i])
                            continue;
                        float ray = (gx + gy) & 1 ? 1.f : .5f;
                        float expected = reuse ? .75f + .11f * (ray - .75f) : ray;
                        float got = red(pixels[(layer * y + k) * x + i]);
                        worst = std::max(worst, std::abs(got - expected));
                        break;
                    }
                }
                std::cout << "direct fog corner reuse=" << reuse << " max error=" << worst << "\n";
                require(worst < .008f, "redirected fog ray lost its position or history weight");
            }
            // Light the last column, row and slab of the indirect field
            // in red, green and blue. Their centres are 12.5, 8.5 and
            // 6.5 on this grid. Check the ramp from each neighbour.
            auto& indirect = field.filtered[0];
            auto out = indirect.size;
            for (u32 j = 0; j < out.width * out.height * out.depth; ++j) {
                data[4 * j] = j % out.width + 1 == out.width ? 0x3c00 : 0;
                data[4 * j + 1] = j / out.width % out.height + 1 == out.height ? 0x3c00 : 0;
                data[4 * j + 2] = j / (out.width * out.height) + 1 == out.depth ? 0x3c00 : 0;
                data[4 * j + 3] = 0x3c00;
            }
            f.begin();
            clear(limit, {1, 0, 0, 0});
            clear(field, {});
            indirect.transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
            copy.imageExtent = out;
            vkCmdCopyBufferToImage(c.handle, upload.buffer, indirect.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                                   &copy);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            auto pixels = reconstruct(0);
            for (u32 j = 0; j < x * y * z; ++j) {
                float r = std::max(0.f, (j % x - 9.5f) / 2.5f);
                float g = std::max(0.f, (j / x % y - 5.5f) / 2.5f);
                auto ramp = [](float depth) { return std::clamp((depth - 5.f) / 1.5f, 0.f, 1.f); };
                float center = j / (x * y) + .5f;
                float b = .5f * (ramp(center - 1.2f) + ramp(center + 1.2f));
                require(std::abs(red(pixels[j]) - r) < .008f && std::abs(red(pixels[j] >> 11) - g) < .008f &&
                            std::abs(red((pixels[j] >> 22) << 1) - b) < .016f,
                        "misplaced indirect light in a partial brick");
            }
        }
        // A single valid light column surrounded by clipped samples
        // should be attenuated only by the corresponding sample weight.
        // At resolve its color divided by that weight must be unchanged.
        {
            auto& field = *restir.fogField;
            auto size = field.indirect.size;
            size_t texels = size.width * size.height * size.depth;
            GpuBuffer sparse{d};
            require(sparse.create(texels * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true), "indirect upload");
            auto data = static_cast<uint16_t*>(sparse.ptr);
            std::fill_n(data, texels * 4, 0);
            for (u32 j = 0; j < size.depth; j++) {
                auto k = 4 * ((j * size.height + size.height / 2) * size.width + size.width / 2);
                data[k] = data[k + 3] = 0x3c00;
            }
            f.begin();
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = size;
            vkCmdCopyBufferToImage(c.handle, sparse.buffer, field.indirect.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                                   &copy);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            VkDescriptorImageInfo linear{restir.linearClamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
            Arg smoothArgs[] = {field.indirect,    linear, field.filtered[0], setup,   motion, v.viewport,
                                field.filtered[1], end,    v.scale,           v.scale, end};
            Restir::FogFilter filter{};
            auto out = field.filtered[0].size;
            restir.volumeSmooth.run(c.handle, groups(out.width, 8), groups(out.height, 8), out.depth,
                                    smoothArgs, &filter);
            barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            copy.imageExtent = out;
            vkCmdCopyImageToBuffer(c.handle, field.filtered[0].image, VK_IMAGE_LAYOUT_GENERAL,
                                   readback.buffer, 1, &copy);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            auto pixels = static_cast<uint16_t*>(readback.ptr);
            size_t spread = 0;
            for (u32 j = 0; j < out.width * out.height * out.depth; j++) {
                auto pixel = pixels + 4 * j;
                spread += pixel[3] > 0;
                require(pixel[0] == pixel[3] && pixel[1] == 0 && pixel[2] == 0 && pixel[3] < 0x3c00,
                        "indirect light lost its normalization weight");
            }
            require(spread > out.depth, "indirect reconstruction didn't span neighboring rays");
            // The lone source texel contributes 1/4 to its bilinear
            // footprint. A normalized 2D tent gives it a peak weight
            // of 1/radius^2. The closest two even slabs use 8 and 4.
            auto peak = [&](u32 layer) { return pixels[4 * ((layer * out.height + 1) * out.width + 1)]; };
            require(out.depth == 4 && peak(0) == 0x1c00 && peak(2) == 0x2400 && peak(0) < peak(1) &&
                        peak(1) < peak(2) && peak(2) < peak(3),
                    "indirect footprint or filter normalization");
            // Current red with half the footprint valid, previous green
            // with one quarter valid and half today's exposure. History
            // must change chromaticity without adding coverage. A newly
            // revealed slice may not carry any of that green.
            Descriptor scale{};
            auto old = static_cast<float*>(buffer(scale, 4));
            *old = *exposure * .5f;
            smoothArgs[9] = scale;
            GpuImage now{d};
            GpuBuffer apertures{d};
            constexpr u32 pitch = (x * y + 3) & ~3u;
            require(now.create(x, y, VK_FORMAT_R8_UNORM) &&
                        apertures.create(2 * pitch, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true),
                    "indirect history depth maps");
            smoothArgs[10] = now;
            auto reproject = [&](bool visible, bool history, float dx = 0, int here = -1, int before = -1,
                                 int last = 4, float dy = 0) {
                repro[11][2] = dx / x;
                repro[11][3] = dy / y;
                f.begin();
                clear(field.indirect, {.5f, 0, 0, .5f});
                if (here < 0) {
                    clear(field.filtered[1], {0, .25f, 0, .25f});
                    clear(now, {1, 0, 0, 0});
                    clear(limit, {visible ? 1.f : 0.f, 0, 0, 0});
                } else {
                    // Only the two open tiles had green light. Neighbours
                    // carry weight but no green, so sampling off-centre
                    // at the truncated right and bottom edges is visible.
                    u32 n = out.width * out.height * out.depth;
                    std::fill_n(data, n * 4, 0);
                    for (u32 j = 0; j < n; ++j) {
                        u32 tile = j % (out.width * out.height);
                        if (tile == out.width + 1 || tile + 1 == out.width * out.height)
                            data[4 * j + 1] = 0x3400;
                        data[4 * j + 3] = 0x3400;
                    }
                    auto& prior = field.filtered[1];
                    prior.transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                    vkCmdCopyBufferToImage(c.handle, sparse.buffer, prior.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                                           &copy);
                    auto upload = [&](GpuImage& img, u32 offset, int opening) {
                        auto data = static_cast<uint8_t*>(apertures.ptr) + offset;
                        std::fill_n(data, x * y, 0);
                        data[(4 + opening / 4) * x + 4 + opening % 4] = last;
                        data[x * y - 1] = 4;
                        img.transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                        VkBufferImageCopy region{};
                        region.bufferOffset = offset;
                        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        region.imageExtent = img.size;
                        vkCmdCopyBufferToImage(c.handle, apertures.buffer, img.image, VK_IMAGE_LAYOUT_GENERAL,
                                               1, &region);
                    };
                    upload(now, 0, here);
                    upload(limit, pitch, before);
                }
                barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
                filter.flags = history;
                restir.volumeSmooth.run(c.handle, groups(out.width, 8), groups(out.height, 8), out.depth,
                                        smoothArgs, &filter);
                barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                vkCmdCopyImageToBuffer(c.handle, field.filtered[0].image, VK_IMAGE_LAYOUT_GENERAL,
                                       readback.buffer, 1, &copy);
                barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
                f.submit();
                if (here >= 0) {
                    auto probe = [&](u32 i, u32 j) {
                        return pixels + 4 * ((2 * out.height + j) * out.width + i);
                    };
                    auto middle = probe(1, 1);
                    if (here != before)
                        require(middle[0] == 0x3800 && !middle[1], "reused a disjoint fog opening");
                    else
                        require(middle[1] > 0x3b00 && middle[3] == 0x3800,
                                "lost indirect history in a narrow opening");
                    require(probe(out.width - 1, out.height - 1)[1] > 0x3b00,
                            "lost indirect history in a partial brick");
                    return;
                }
                for (u32 j = 0; j < out.width * out.height * out.depth; ++j) {
                    auto pixel = pixels + 4 * j;
                    require(pixel[3] == 0x3800 && pixel[2] == 0, "indirect history changed coverage");
                    float center = std::min((j % out.width + .5f) * 4, x - .5f);
                    if (visible && history && center + dx < x) {
                        // A shift of eight fine cells is two filtered probes.
                        // Green should retain 0.95 / (1 + 4 * 0.001) of history.
                        if (dx == 8)
                            require(pixel[1] >= 0x3b90 && pixel[1] <= 0x3b94,
                                    "moving indirect probe lost its reprojected history");
                        require(pixel[0] > 0 && pixel[0] < 0x3000 && pixel[1] > 0x3b00 && pixel[1] < 0x3c00,
                                "indirect history did not rescale exposure and weight");
                    } else {
                        require(pixel[0] == 0x3800 && pixel[1] == 0, "stale indirect light after reset");
                    }
                }
            };
            reproject(true, true, 8);
            reproject(false, true, 8);
            reproject(false, true);
            reproject(true, false);
            reproject(true, true);
            // Only the lower slice of slab two is visible, through a
            // single column. Exercise every position, including a change
            // of opening where no visible history overlaps the new one.
            for (int i = 0; i < 16; ++i) {
                reproject(true, true, 0, i, i);
                reproject(true, true, 0, i, i ^ 1);
            }
            // With both slices visible the geometric centre lies on
            // the corner of four columns. A sub-column projection shift
            // should keep testing the interior of the chosen opening.
            reproject(true, true, -.125f, 10, 10, 5);
            reproject(true, true, -.125f, 10, 9, 5);
            reproject(true, true, 0, 10, 10, 5, -.125f);
            reproject(true, true, 0, 10, 6, 5, -.125f);
            repro[11][3] = 0;
            f.begin();
            clear(limit, {1, 0, 0, 0});
            f.submit();
        }
        run(fieldB, fieldA, 1, true, 0);
        run(fieldA, fieldB, 2, true, 1);
        run(fieldB, fieldA, 2, false, 0, 14);
        auto uploadLimits = [&](auto last) {
            GpuBuffer limits{d};
            require(limits.create(x * y, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true), "fog depth upload");
            auto data = static_cast<uint8_t*>(limits.ptr);
            for (u32 i = 0; i < x * y; ++i)
                data[i] = last(i);
            f.begin();
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = limit.size;
            vkCmdCopyBufferToImage(c.handle, limits.buffer, limit.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            f.submit();
        };
        // No camera surface, no local lights, and only degenerate triangles.
        // This forces volumetric proposals to supply their own sky paths.
        auto oldSun = world[1], oldSky = world[10];
        cell[2] = 0;
        plane(4, -100);
        f.begin();
        clear(*primaryDepth, {1, 0, 0, 0});
        f.submit();
        world[1] = {};
        world[10] = {.0625f, .0625f, .0625f, 1};
        auto old7 = world[7], old8 = world[8], old9 = world[9];
        world[7] = world[8] = world[9] = {0, 100, 0, 0};
        {
            // At the centre of a sphere the full solid angle cancels
            // the isotropic phase and every ray crosses half a diameter.
            auto old0 = world[0], old6 = world[6], old15 = world[15], old23 = world[23];
            auto oldCamera = camera;
            auto oldRig = restir.menuLights;
            world[0] = {-.072416f, .6455f, -.76032f, 0};
            world[15] = {350, 600, 0, 0};
            world[23] = {1.f / 390, 1.f / 490, 1.f / 750, 1};
            auto atCentre = [&](Vec source, u32 index, double power) {
                std::copy_n(source.data(), 3, camera.position);
                world[6] = source;
                restir.menuLights = 8u << (5 * index);
                double signal = run(fieldA, fieldB, 1, true, -1);
                return signal / (32 * 0.5 * power * *exposure);
            };
            auto cool = atCentre({998, -136, -1081, 1}, 0, 1);
            auto warm = atCentre({970, -133, -1076, 1}, 3, 420);
            std::cout << "cave fog gain cool=" << cool << " warm=" << warm << "\n";
            require(std::abs(cool - .25) < .01 && std::abs(warm - .75) < .015, "cave fog gain");
            world[0] = old0;
            world[6] = old6;
            world[15] = old15;
            world[23] = old23;
            camera = oldCamera;
            restir.menuLights = oldRig;
        }
        {
            // Unit isotropic illumination from the sun, no sky or lamps.
            // Over two metres, sigma_t=.5 and albedo=.5 give a second
            // event with probability .5*(1-exp(-1)).
            GpuImage mist{d};
            require(mist.create(x, y, VK_FORMAT_R16G16B16A16_SFLOAT, z), "fog material");
            d.images[mist.image] = {serial++, mist.format, mist.size, VK_IMAGE_USAGE_SAMPLED_BIT};
            d.views[mist.view] = {mist.image, mist.format, {}, VK_IMAGE_VIEW_TYPE_3D};
            auto old0 = world[0], old1 = world[1], old10 = world[10], old15 = world[15], old23 = world[23];
            auto radius = restir.scatterRadius;
            auto interval = q[24][0];
            // The directions here point along +Y and have length 100.
            // Start the integration 16 metres out. Test a much shorter
            // segment at the eye separately, with the same coefficients.
            q[24][0] = .16f;
            world[0] = {0, 1, 0, 0};
            world[1] = {.39269908f, .39269908f, .39269908f, 0};
            world[10] = {};
            world[15] = {0, 1, 0, 1};
            world[23] = {};
            auto lamp = std::find_if(buffers.begin(), buffers.end(),
                                     [&](auto& b) { return b->buffer == v.lighting.buffer.buffer; });
            require(lamp != buffers.end(), "volume lighting buffer");
            auto& b = **lamp;
            d.buffers[b.buffer] = {serial++, b.size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, b.memory};
            d.memories[b.memory] = {b.size, static_cast<std::byte*>(b.ptr), 0, b.size};
            restir.scatterRadius = 2;
            density = &mist;
            coefficients = {2048, 2048, 2048, 4096};
            float beam = std::exp(-1.f);
            float second = .5f * (1 - beam);
            run(fieldA, fieldB, 1, true, beam, 6);
            run(fieldA, fieldB, 1, true, second, 7);
            run(fieldA, fieldB, 1, true, beam + second, 8);
            {
                // In a uniform medium the second solar event at g = 1/2
                // has the angular profile of the first event at g = 1/4.
                // Keep the jitter identical. Only the throughput changes.
                auto ray0 = world[7], ray1 = world[8], ray2 = world[9];
                auto phase = q[20][2];
                auto pass = restir.pass;
                world[7] = {-250, 100, -150, 0};
                world[8] = {750, 100, -150, 0};
                world[9] = {-250, 100, 450, 0};
                q[20][2] = .25f;
                run(fieldA, fieldB, 1, true, -1, 6);
                std::array<float, x * y * z> first{};
                auto pixels = static_cast<u32*>(readback.ptr);
                for (u32 j = 0; j < first.size(); ++j)
                    first[j] = red(pixels[j]);
                restir.pass = pass;
                q[20][2] = .5f;
                run(fieldA, fieldB, 1, true, -1, 7);
                float error = 0;
                for (u32 j = 0; j < first.size(); ++j)
                    error = std::max(error, std::abs(red(pixels[j]) - first[j] * second / beam));
                auto [lo, hi] = std::minmax_element(first.begin(), first.end());
                std::cout << "solar profile range=" << *hi - *lo << " max error=" << error << "\n";
                require(*hi - *lo > .2f && error < .017f, "second solar event lost the shaft profile");
                world[7] = ray0;
                world[8] = ray1;
                world[9] = ray2;
                q[20][2] = phase;
            }
            // Without absorption the isotropic response must conserve
            // energy. An absorbing medium leaves only the original beam.
            coefficients = {4096, 4096, 4096, 4096};
            run(fieldA, fieldB, 1, true, 1, 8);
            coefficients = {0, 0, 0, 4096};
            run(fieldA, fieldB, 1, true, beam, 8);
            // Leave just one column open behind an occluder. Every
            // position in the 4x4 brick must retain absorption, even
            // when all four usual material samples are behind the wall.
            // Set extinction only in open cells to catch misordered taps.
            GpuBuffer sparse{d};
            require(sparse.create(x * y * z * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true), "fog upload");
            auto values = static_cast<uint16_t*>(sparse.ptr);
            for (u32 j = 0; j < 16; ++j) {
                u32 hole = (4 + j / 4) * x + 4 + j % 4;
                uploadLimits([&](u32 i) { return i == hole || i == x * y - 1 ? z - 1 : 0; });
                std::fill_n(values, x * y * z * 4, 0);
                for (u32 i : {hole, x * y - 1})
                    for (u32 layer = 0; layer < z; ++layer)
                        values[(layer * x * y + i) * 4 + 3] = 0x6c00; // half 4096
                run(fieldA, fieldB, 1, true, -1, 6, &sparse);
                auto pixels = static_cast<u32*>(readback.ptr);
                for (u32 i : {hole, x * y - 1}) {
                    for (u32 layer : {4u, 5u, 6u}) {
                        float value = red(pixels[layer * x * y + i]);
                        if (std::abs(value - beam) > .015f)
                            std::cerr << "partial medium column=" << i << " slice=" << layer
                                      << " light=" << value << " expected=" << beam << "\n";
                        require(std::abs(value - beam) <= .015f, "fog material missed an open column");
                    }
                }
            }
            f.begin();
            clear(limit, {1, 0, 0, 0});
            f.submit();
            // Isolate escaping rays. In this homogeneous brick the
            // ratio is independent of the hemisphere's absolute power.
            auto unitSun = world[1];
            world[1] = {};
            world[10] = {.0625f, .0625f, .0625f, 1};
            auto sky = [&](float scattering, float extinction) {
                coefficients = {scattering, scattering, scattering, extinction};
                double energy = 0;
                for (int j = 0; j < 32; ++j)
                    energy += run(fieldA, fieldB, 1, true, -1, 7) / 32;
                return energy;
            };
            auto clearAir = sky(0, 0), absorbing = sky(0, 4096), white = sky(4096, 4096);
            std::cout << "isotropic sky clear=" << clearAir << " absorbing=" << absorbing
                      << " scattering=" << white << "\n";
            require(clearAir > .1 && std::abs(absorbing / clearAir - beam) < .05, "fog sky absorption");
            require(std::abs(white / clearAir - 1.) < .09, "fog sky energy");
            world[10] = {};
            world[1] = unitSun;
            coefficients = {0, 0, 0, 4096};
            restir.scatterRadius = 0;
            run(fieldA, fieldB, 1, true, 1, 8);
            restir.scatterRadius = 2;
            coefficients = {2048, 2048, 2048, 4096};
            q[24][0] = .0001f;
            double byEye = run(fieldA, fieldB, 1, true, 0, 7);
            require(byEye > 0 && byEye < .01, "multiple scattering by the eye");
            q[24][0] = .16f;
            run(fieldA, fieldB, 1, true, 0, 14);
            coefficients = {0, 0, 0, 4096};
            run(fieldA, fieldB, 1, true, 0, 7);
            coefficients = {};
            run(fieldA, fieldB, 1, true, 1, 8);
            density = nullptr;
            run(fieldA, fieldB, 1, true, 0, 7);
            d.buffers.erase(b.buffer);
            d.memories.erase(b.memory);
            d.images.erase(mist.image);
            d.views.erase(mist.view);
            restir.scatterRadius = radius;
            q[24][0] = interval;
            world[0] = old0;
            world[1] = old1;
            world[10] = old10;
            world[15] = old15;
            world[23] = old23;
        }
        for (float g : {0.f, .65f, -.5f}) {
            q[20][2] = g;
            double reference = 0, measured = 0;
            constexpr int N = 4096, frames = 48;
            for (int i = 0; i < N; ++i) {
                double mu = (2 * i + 1.) / N - 1, h = std::clamp((mu + .15) / .27, 0., 1.);
                double angular = (1 - g * g) / std::pow(1 + g * g - 2 * g * mu, 1.5);
                reference += 2. * angular * h * h * (3 - 2 * h) / N;
            }
            for (int i = 0; i < frames; ++i)
                measured += run(fieldA, fieldB, 1, true, -1, 7) / frames;
            std::cout << "volume sky g=" << g << " mean=" << measured << " reference=" << reference << "\n";
            require(std::abs(measured - reference) < 0.135, "volume phase integration");
        }
        // A foreground edge can leave just one visible column per brick.
        // Every brick with a visible column needs a proposal, including
        // partial bricks on the right and bottom. Close bricks 0 and 2
        // in layer one. On frame 6902397 the X jitter in brick 2 is
        // 1 - 2^-24, so 8 + 4*jitter rounds to the opening at (12,0).
        {
            // The second layer starts at slice 4. A column ending on slice
            // 2 or 3 cannot seed it. Brick 1 has one visible slice.
            uploadLimits([&](u32 i) {
                if (i % x % 4 || i / x % 4 || !i || i == 8)
                    return i % x < 8 ? 2u : 3u;
                return i == 4 ? 4u : z - 1;
            });
            auto savedPass = restir.pass;
            restir.pass = 6902397;
            for (int trial = 0; trial < 8; ++trial) {
                run(fieldA, fieldB, 1, true, -1, 7);
                f.begin();
                auto& paths = restir.fogField->paths;
                constexpr u32 bricks = ((x + 3) / 4) * ((y + 3) / 4);
                VkBufferCopy region{bricks * 32, 0, bricks * 32};
                require(paths.size == bricks * 64 && region.size <= reservoir.size, "fog probe extent");
                barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
                vkCmdCopyBuffer(c.handle, paths.buffer, reservoir.buffer, 1, &region);
                barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
                f.submit();
                auto words = static_cast<u32*>(reservoir.ptr);
                auto mass = [&](u32 j) { return words[j * 8 + 7] & 31u; };
                if (!trial)
                    std::cout << "fog probes by last slice 2=" << mass(0) << " 3=" << mass(2)
                              << " 4=" << mass(1) << "\n";
                for (u32 j = 0; j < bricks; ++j)
                    require(mass(j) == u32(j != 0 && j != 2), "probe behind fog depth limit");
            }
            restir.pass = savedPass + 8;
            uploadLimits([&](u32 i) { return i && i != 8 && i % x % 4 == 0 && i / x % 4 == 0 ? z - 1 : 0; });
            // Above layer zero, column (4,4) is the only opening in an
            // otherwise closed 2x2 footprint. Point its camera ray along
            // the sun. At g=0.5 the forward phase is exactly six times
            // isotropic. The other three rays miss that peak.
            auto old0 = world[0], old1 = world[1], old15 = world[15], old23 = world[23];
            world[0] = {0, 1, 0, 0};
            world[1] = {.39269908f, .39269908f, .39269908f, 0};
            world[15] = {0, 1, 0, 1};
            world[23] = {};
            world[7] = {-4.5f, 1, -4.5f, 0};
            world[8] = {2 * x - 4.5f, 1, -4.5f, 0};
            world[9] = {-4.5f, 1, 2 * y - 4.5f, 0};
            q[20][2] = .5f;
            auto interleave = restir.interleave;
            restir.interleave = true;
            for (int phase = 0; phase < 4; ++phase) {
                run(fieldA, fieldB, 1, true, -1, 6);
                auto pixels = static_cast<u32*>(readback.ptr);
                for (u32 layer : {4u, 5u}) {
                    float value = red(pixels[(layer * y + 4) * x + 4]);
                    if (std::abs(value - 6.f) > .07f)
                        std::cerr << "phase " << phase << " layer " << layer << " light " << value << "\n";
                    require(std::abs(value - 6.f) <= .07f, "shaft sampled a clipped neighbour");
                }
            }
            restir.interleave = interleave;
            world[0] = old0;
            world[1] = old1;
            world[15] = old15;
            world[23] = old23;
            f.begin();
            clear(limit, {1, 0, 0, 0});
            f.submit();
        }
        world[7] = old7;
        world[8] = old8;
        world[9] = old9;
        world[10] = {};
        q[20][2] = 0;
        run(fieldA, fieldB, 1, true, 0, 7);
        {
            // The first brick proposes a visible unit sky. Its X neighbour
            // proposes black, its Y neighbour an endpoint facing away, and
            // its Z neighbour is clipped. Only the clipped brick represents
            // no draw at all. Read the estimate before either spatial filter.
            auto& field = *restir.fogField;
            Restir::Push p{};
            p.width = w;
            p.height = h;
            p.mode = 7;
            p.tilesX = groups(x, 4);
            p.tilesY = groups(y, 4);
            p.strideX = groups(z, 4);
            p.alphaBase = geo.maxTriangles;
            Descriptor paths{};
            auto data = static_cast<u32*>(buffer(paths, p.tilesX * p.tilesY * p.strideX * 32));
            data[1] = std::bit_cast<u32>(1.f); // +Y
            data[4] = 0x7fffffffu;             // RGBE(1,1,1)
            data[5] = 0x3c00;                  // W = 1
            data[7] = 512 | 1;                 // environment, one draw
            data[8 + 7] = 1;
            auto hit = data + p.tilesX * 8;
            hit[1] = std::bit_cast<u32>(16.f);
            hit[3] = 0xff80; // +Y
            hit[4] = data[4];
            hit[5] = data[5];
            hit[7] = 1;
            auto& current = restir.history[(restir.pass - 1) & 1];
            Arg inputs[] = {v.lighting,
                            v.camera,
                            v.viewport,
                            setup,
                            v.scale,
                            v.clusters,
                            v.indices,
                            v.lights,
                            light,
                            end,
                            field,
                            current.direct,
                            restir.lastDepth,
                            paths,
                            geo.top,
                            geo.stream,
                            geo.textures.atlas,
                            field.indirect,
                            field.filtered[0]};
            f.begin();
            restir.volume.run(c.handle, 1, 1, 1, inputs, &p);
            barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {2, 2, 2};
            vkCmdCopyImageToBuffer(c.handle, field.indirect.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer,
                                   1, &copy);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            auto pixels = static_cast<uint16_t*>(readback.ptr);
            // Dividing a normal half by two drops one exponent step.
            require(pixels[0] > 0x800 && pixels[0] < 0x7c00 && pixels[4] + 0x400 == pixels[0] &&
                        pixels[16] == pixels[0],
                    "fog probe coverage and black path weight");
            require(pixels[8] == pixels[4], "failed fog reconnection amplified a sky sample");
        }
        plane(4, 100);
        world[1] = oldSun;
        double bounce = 0;
        for (int i = 0; i < 8; i++)
            bounce += run(fieldA, fieldB, 1, true, -1, 7) / 8;
        require(bounce > 0.1 && bounce < 10, "volumetric surface bounce");
        world[1] = {};
        // Strong forward scattering sends most probes into the unlit
        // plane. It must still be able to scatter light from the sky.
        world[10] = {.0625f, .0625f, .0625f, 1};
        q[20][2] = .88f;
        const bool multiple = restir.multiBounce;
        auto indirectMean = [&](bool enabled) {
            restir.multiBounce = enabled;
            double sum = 0;
            for (int i = 0; i < 32; ++i)
                sum += run(fieldA, fieldB, 1, true, -1, 7) / 32;
            return sum;
        };
        auto single = indirectMean(false);
        auto withBounce = indirectMean(true);
        std::cout << "fog sky via surface single=" << single << " multiple=" << withBounce << "\n";
        require(withBounce > single + .025 && withBounce < 1.5, "fog omitted indirect surface light");
        restir.multiBounce = multiple;
        q[20][2] = 0;
        world[10] = {};
        run(fieldA, fieldB, 1, true, 0, 7);
        run(fieldA, fieldB, 1, true, 0, 14);
        f.begin();
        clear(*primaryDepth, {.04f, 0, 0, 0});
        f.submit();
        world[10] = oldSky;
        world[1] = oldSun;
        cell[2] = 1;
        // A sparse texture array with two distinct masks. Replacing the
        // third descriptor must affect both surface and volume estimates.
        GpuImage warm{d}, cool{d};
        auto& masks = d.sets[set1].masks;
        masks = std::make_unique<ProjectorImages>();
        require(masks->reserveRange(245, 6) == 6 && masks->reserveRange(ProjectorImages::limit, 1) == 0 &&
                    masks->images.size() == 251,
                "sparse projector range");
        f.begin();
        for (auto* a : {&warm, &cool}) {
            require(a->create(8, 8, VK_FORMAT_R8G8B8A8_UNORM), "projector tint");
            clear(*a, a == &warm ? Vec{0.75f, 0.3f, 0.1f, 1} : Vec{0.25f, 0.5f, 0.9f, 1});
            d.images[a->image] = {serial++, a->format, a->size, VK_IMAGE_USAGE_SAMPLED_BIT};
            d.views[a->view] = {
                a->image, a->format, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, VK_IMAGE_VIEW_TYPE_2D};
        }
        f.submit();
        auto saved = v.projectors;
        auto sun = world[1];
        world[1] = {};
        v.projectors = light;
        src[2][2] = std::bit_cast<float>(1u);
        render(6);
        float untinted = average();
        require(untinted > 0.05f, "baseline projector radiance");
        src[0][3] = std::bit_cast<float>(6u);
        masks->images[2] = warm.descriptor();
        run(fieldA, fieldB, 2, true, 0.75f);
        render(6);
        float a = average() / untinted;
        masks->images[2] = cool.descriptor();
        render(6);
        float b = average() / untinted;
        run(fieldB, fieldA, 2, true, 0.25f);
        std::cout << "projector masks red=" << a << " then " << b << "\n";
        require(std::abs(a - 0.75f) < 0.02f && std::abs(b - 0.25f) < 0.02f, "projector masks");
        // A sparse 2D descriptor may be above the old 32-slot limit.
        // Shift its logical slot without changing the resident texture.
        auto sampleMask = [&](u32 slot, float expected) {
            src[0][3] = std::bit_cast<float>(2u * (slot + 1));
            render(6);
            require(std::abs(average() / untinted - expected) < .02f, "sparse projector tint");
        };
        masks->images[250] = warm.descriptor();
        sampleMask(250, .75f);
        run(fieldA, fieldB, 2, true, .75f);
        sampleMask(249, 1.f);
        masks->images[250] = {};
        masks->images[46] = warm.descriptor();
        sampleMask(46, .75f);
        sampleMask(250, 1.f);
        masks->images[250] = warm.descriptor();
        masks->images[46] = {};
        sampleMask(46, 1.f);
        sampleMask(250, .75f);
        require(masks->reserveRange(ProjectorImages::limit - 1, 2) == 1, "projector range bound");
        for (u32 j = 3; j < 46; ++j)
            masks->images[j] = cool.descriptor();
        sampleMask(250, .75f);
        v.projectors = saved;
        world[1] = sun;
        for (auto* a : {&fieldA, &fieldB, &limit, &warm, &cool}) {
            d.views.erase(a->view);
            d.images.erase(a->image);
        }
        cell[1] = 2;
        cell[2] = 0;
        d.sets.erase(set0);
        d.sets.erase(set1);
        c.csSets = {};
        c.replaced = false;
        c.fogFields.clear();
        std::cout << "volume projector controls, reprojection, reset and edge cells passed\n";
    }
    void panelCorners() {
        // The two triangles share a diagonal. One transform comes from
        // host memory and the other from the device instance stream.
        InstanceMatrices matrices{d};
        GpuBuffer positions{d}, instances{d};
        using Instance = VkAccelerationStructureInstanceKHR;
        constexpr Vec p{1, .0003f, -1}, q{1, .0003f, 1}, r{-1, .0003f, 1}, s{-1, .0003f, -1};
        const Vec corners[] = {p, q, r, p, r, s, p, p, p};
        const VkTransformMatrixKHR model{{{2, 0, 3, 10}, {0, 1, 0, -7}, {-2, 0, 3, 2}}};
        require(matrices.init(4) &&
                    positions.create(sizeof(corners) * RigidPool::blockSize,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true) &&
                    instances.create(4 * sizeof(Instance), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true),
                "panel buffers");
        static_assert(RigidPool::blockIndex(RigidPool::addressLimit - RigidPool::blockSize) == 0xffffff);
        for (u32 j = 0; j < 3; ++j)
            std::memcpy(static_cast<Vec*>(positions.ptr) + j * 3 * RigidPool::blockSize, corners + j * 3,
                        3 * sizeof(Vec));
        auto out = static_cast<Instance*>(instances.ptr);
        for (u32 j = 0; j < 4; ++j) {
            out[j] = {};
            out[j].instanceCustomIndex = RigidPool::blockIndex((j % 3) * RigidPool::blockSize);
            out[j].mask = 8;
            if (j != 1)
                out[j].transform = model;
        }
        matrices.jobs = {{~0u, ~0u, 32, 0}, {~0u, 0, 33, 1}, {0, 1, 34, 1}, {~0u, 2, 35, 1}, {~0u, 3, 32, 1}};
        matrices.visible = 1;
        f.begin();
        d.vk.CmdUpdateBuffer(f.c.handle, matrices.snapshots.buffer, 0, sizeof(model), &model);
        matrices.run(f.c, instances, positions);
        barrier(d, f.c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require(!out[3].mask && out[2].mask == 8 && !std::memcmp(&model, &out[2].transform, sizeof(model)),
                "duplicate or degenerate panel");
        float error = 0;
        for (u32 i = 0; i < 6; ++i) {
            auto& v = corners[i];
            auto& inst = out[i / 3];
            require(inst.mask == 8 &&
                        inst.instanceCustomIndex == RigidPool::blockIndex(i / 3 * RigidPool::blockSize),
                    "panel visibility");
            auto linear = [&](const float* row) { return row[0] * v[0] + row[1] * v[1] + row[2] * v[2]; };
            double radius2 = 0, bent2 = 0;
            for (auto& row : model.matrix) {
                double x = linear(row);
                radius2 += x * x;
                bent2 += (x + 1) * (x + 1);
            }
            for (u32 j = 0; j < 3; ++j) {
                auto& row = inst.transform.matrix[j];
                auto& original = model.matrix[j];
                float target = original[3] + float((linear(original) + 1) * std::sqrt(radius2 / bent2));
                float delta = linear(row) + row[3] - target;
                require(std::isfinite(delta) && std::abs(delta) < .00001f, "bent panel corner");
                error = std::max(error, std::abs(delta));
            }
        }
        std::cout << "solar panel maximum corner error=" << error << "\n";
    }
    void blockerScene() {
        if (!geo.pool.limit || !geo.textures.enabled || !geo.maxCutouts)
            return;
        // Both sides use the same material. Its alpha values straddle
        // the 20% threshold and the local lamp sits behind the opaque half.
        struct Point {
            float x, y, z, u, v;
        };
        Point corners[] = {{-64, -64, 0, .25f, .5f}, {0, -64, 0, .25f, .5f}, {0, 64, 0, .25f, .5f},
                           {-64, 64, 0, .25f, .5f},  {0, -64, 0, .75f, .5f}, {64, -64, 0, .75f, .5f},
                           {64, 64, 0, .75f, .5f},   {0, 64, 0, .75f, .5f}};
        uint16_t indices[] = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7};
        GpuImage mask{d};
        GpuBuffer vb{d}, ib{d}, xf{d}, alpha{d};
        require(mask.create(2, 1, VK_FORMAT_R8G8B8A8_UNORM) &&
                    vb.create(sizeof(corners), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true) &&
                    ib.create(sizeof(indices), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true) &&
                    xf.create(48, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true) &&
                    alpha.create(8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true),
                "blocker inputs");
        u32 gray[] = {0x32000000, 0x34000000};
        std::memcpy(alpha.ptr, gray, sizeof(gray));
        std::memcpy(vb.ptr, corners, sizeof(corners));
        std::memcpy(ib.ptr, indices, sizeof(indices));
        auto& transform = *static_cast<VkTransformMatrixKHR*>(xf.ptr);
        transform = {};
        for (int i = 0; i < 3; i++)
            transform.matrix[i][i] = 1;
        transform.matrix[2][3] = 3;
        d.buffers[vb.buffer] = {41, vb.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vb.memory};
        d.buffers[ib.buffer] = {42, ib.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ib.memory};
        d.buffers[xf.buffer] = {43, xf.size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, xf.memory};
        d.memories[xf.memory] = {xf.size, static_cast<std::byte*>(xf.ptr), 0, xf.size};
        d.images[mask.image] = {44, mask.format, mask.size, VK_IMAGE_USAGE_SAMPLED_BIT};
        d.views[mask.view] = {
            mask.image, mask.format, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, VK_IMAGE_VIEW_TYPE_2D};
        auto set = reinterpret_cast<VkDescriptorSet>(uintptr_t(142));
        auto& c = f.c;
        auto& r = c.raster;
        c.gfxSets.slots[1].handle = set;
        d.sets[set].bindings[3] = {ReadImage, mask.descriptor()};
        c.vertices[0] = vb.buffer;
        c.vertices[1] = xf.buffer;
        c.indices = ib.buffer;
        c.indexType = VK_INDEX_TYPE_UINT16;
        c.indexOffset = 0;
        r.vertexLayout = {VertexLayout::Instances, 0, 0, 20, 1, 0, 48, 0, 0, 12, 20, 2};
        r.rigid = std::make_shared<MeshBatch>();
        r.rigid->cameraRead = true;
        r.casterPass = r.elide = r.panel = r.masked = true;
        r.tile = geo.textures.find(c);
        if (geo.pool.deviceTransforms) {
            GpuBuffer setup{d};
            require(setup.create(96, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true), "panel uniforms");
            d.buffers[setup.buffer] = {45, setup.size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, setup.memory};
            d.memories[setup.memory] = {setup.size, static_cast<std::byte*>(setup.ptr), 0, setup.size};
            auto args = static_cast<float*>(setup.ptr);
            std::fill_n(args, 24, 0.f);
            args[0] = args[2] = -1;
            args[1] = args[5] = .0003f;
            args[4] = args[6] = 1;
            args[8] = .6f;
            auto global = reinterpret_cast<VkDescriptorSet>(uintptr_t(143));
            auto saved = c.gfxSets.slots[0];
            c.gfxSets.slots[0].handle = global;
            d.sets[global].bindings[1] = {UBO, {}, {setup.buffer, 48, 48}};
            d.sets[set].bindings[0] = {UBO, {}, {setup.buffer, 0, 32}};
            d.sets[set].bindings[1] = {UBO, {}, {setup.buffer, 32, 16}};
            for (int j = 0; j < 3; ++j) {
                args[23] = j == 0 ? 0.f : 2.f;
                args[5] = j == 2 ? .5f : args[1];
                require(geo.pool.collect(geo, c, 6, 1, 0, 0, 0), "panel collection");
                auto& parts = r.rigid->entries;
                if (j == 1)
                    require(parts.size() == 2 && parts[0].panelBend && parts[1].panelBend &&
                                parts[0].shape.count == 1 && parts[1].shape.count == 1 &&
                                parts[1].shape.first == parts[0].shape.first + 6,
                            "panel split");
                else
                    require(parts.size() == 1 && !parts.front().panelBend && parts.front().shape.count == 2,
                            "inactive or non-flat panel was deformed");
                r.rigid = std::make_shared<MeshBatch>();
                r.rigid->cameraRead = true;
            }
            c.gfxSets.slots[0] = saved;
            d.sets.erase(global);
            d.sets[set].bindings.erase(0);
            d.sets[set].bindings.erase(1);
            d.buffers.erase(setup.buffer);
            d.memories.erase(setup.memory);
        }
        require(r.tile > TextureCache::limit && geo.pool.collect(geo, c, 12, 1, 0, 0, 0),
                "blocker placement");
        f.begin();
        mask.transition(c.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {2, 1, 1};
        d.vk.CmdCopyBufferToImage(c.handle, alpha.buffer, mask.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        geo.textures.upload(c);
        geo.pool.observe(geo, c);
        f.submit();
        r.rigid = std::make_shared<MeshBatch>();
        r.rigid->cameraRead = true;
        r.textures.reset();
        r.casterPass = r.elide = r.panel = r.masked = false;
        r.tile = 0;
        plane(4, 100);
        render(6);
        float left = average(0, w / 2), right = average(w / 2, w);
        require(geo.pool.offscreen == 1 && fullyLit(left) && right < .003f, "directional blocker opacity");
        const auto& instances = geo.pool.instances;
        require(instances.front().instanceShaderBindingTableRecordOffset == instances.size() &&
                    instances.back().instanceShaderBindingTableRecordOffset == instances.size() - 1,
                "hidden tail range");
        // Alter the CPU range before the debug view. Ray queries must
        // still identify the hidden panel from the submitted instance.
        geo.pool.offscreen = 0;
        render(10, 1, true, true);
        auto tag = static_cast<u32*>(readback.ptr)[w * (h / 2) + 3 * w / 4];
        require((tag >> 22) > 0 && (tag & 0x3fffff) == 0, "wrong panel classification");
        geo.pool.offscreen = 1;
        auto sun = world[1];
        world[1] = {};
        cell[1] = 1;
        render(6);
        float local = average();
        require(std::abs(local - (reference(1) - reference(0))) < .001,
                "directional panel blocked a point light");
        std::cout << "sun card transparent=" << left << " opaque=" << right << " local=" << local << "\n";
        world[1] = sun;
        cell[1] = 0;
        // A wind-animated camera draw must keep its exact vertex stream.
        // Match it against a shadow observation with a different origin.
        r.vertexLayout.wind = true;
        r.masked = r.casterPass = r.elide = true;
        r.rigid = std::make_shared<MeshBatch>();
        r.rigid->cameraRead = true;
        r.rigid->origin = {12, 6, 2};
        require(!geo.pool.collect(geo, c, 12, 1, 0, 0, 0) && r.rigid->missingAlpha == 1,
                "unmasked wind proxy");
        r.panel = true;
        r.tile = geo.textures.find(c);
        require(geo.pool.collect(geo, c, 12, 1, 0, 0, 0), "masked wind proxy");
        auto captured = r.rigid;
        f.begin();
        geo.pool.observe(geo, c);
        f.submit();
        r.rigid = std::make_shared<MeshBatch>();
        r.rigid->cameraRead = true;
        r.rigid->origin = {11, 6, 2};
        transform.matrix[0][3] = 1;
        r.masked = r.casterPass = r.elide = r.panel = false;
        r.tile = 0;
        require(!geo.pool.collect(geo, c, 12, 1, 0, 0, 0) && r.rigid->entries.empty() &&
                    r.rigid->animated.size() == 1,
                "wind lost transform feedback");
        plane(4, 100);
        render(6);
        require(!geo.pool.offscreen && fullyLit(average()), "duplicate rest pose in camera");
        r.rigid = captured;
        r.casterPass = r.elide = true;
        f.begin();
        geo.pool.observe(geo, c);
        f.submit();
        r.rigid = std::make_shared<MeshBatch>();
        r.rigid->cameraRead = true;
        r.rigid->origin = {12, 6, 2};
        r.casterPass = r.elide = false;
        plane(4, 100);
        render(6);
        require(geo.pool.offscreen == 1 && average(w / 2, w) < .003f && fullyLit(average(0, w / 2)),
                "hidden wind shadow");
        std::cout << "canopy camera overlap rejected, hidden opacity retained\n";

        // The crypt cards use per-vertex red/green to choose between
        // three alpha maps. Only the second layer is opaque here.
        GpuImage solid{d};
        GpuBuffer paint{d}, controls{d};
        require(solid.create(1, 1, VK_FORMAT_R8G8B8A8_UNORM) &&
                    paint.create(32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true) &&
                    controls.create(64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true),
                "vertex paint resources");
        f.begin();
        clear(solid, {0, 1, 0, 1});
        f.submit();
        d.images[solid.image] = {128, solid.format, solid.size, VK_IMAGE_USAGE_SAMPLED_BIT};
        d.views[solid.view] = {
            solid.image, solid.format, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, VK_IMAGE_VIEW_TYPE_2D};
        d.buffers[paint.buffer] = {129, paint.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, paint.memory};
        d.buffers[controls.buffer] = {130, controls.size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                      controls.memory};
        d.memories[controls.memory] = {controls.size, static_cast<std::byte*>(controls.ptr), 0,
                                       controls.size};
        std::fill_n(static_cast<float*>(controls.ptr), 16, 1.f);
        auto colours = static_cast<u32*>(paint.ptr);
        std::fill_n(colours, 4, 0xffu);
        std::fill_n(colours + 4, 4, 0xff00u);
        d.sets[set].bindings = {{1, {UBO, {}, controls.descriptor()}},
                                {5, {ReadImage, mask.descriptor()}},
                                {6, {ReadImage, solid.descriptor()}},
                                {7, {ReadImage, mask.descriptor()}}};
        d.frame += 17;
        transform.matrix[0][3] = 0;
        r.masked = true;
        r.stone = 3;
        r.vertexLayout.wind = false;
        r.erosion = {2, 0, 4, VK_FORMAT_R8G8B8A8_UNORM, VK_VERTEX_INPUT_RATE_VERTEX};
        c.vertices[2] = paint.buffer;
        r.textures = std::make_shared<TextureBatch>();
        r.tile = geo.textures.find(c);
        require(r.tile > 1536 && r.tile <= 1792, "painted coverage slot");
        for (u32 j = 0; j < 2; ++j) {
            r.rigid = std::make_shared<MeshBatch>();
            r.rigid->cameraRead = true;
            require(geo.pool.collect(geo, c, 12, 1, 0, 0, 0) &&
                        r.rigid->entries.front().shape.paint == 129 + j,
                    "painted geometry capture");
            plane(4, 100);
            render(6);
            left = average(0, w / 2);
            right = average(w / 2, w);
            require(j ? (fullyLit(left) && right < .003f) : (left < .003f && fullyLit(right)),
                    "painted opacity or recycled colour buffer");
            r.textures.reset();
            if (!j) {
                std::swap_ranges(colours, colours + 4, colours + 4);
                ++d.buffers[paint.buffer].serial;
            }
        }
        // The monastery depth pass has the same weights, with scales
        // and textures bound separately from the visible surface.
        d.frame += 17;
        auto& shadowMaps = d.sets[set].bindings;
        auto savedMaps = shadowMaps;
        shadowMaps = {{0, {UBO, {}, controls.descriptor()}},
                      {1, {ReadImage, mask.descriptor()}},
                      {2, {ReadImage, mask.descriptor()}}};
        r.vertexHash = paintedCasterVertex;
        r.casterPass = r.elide = true;
        r.rigid = std::make_shared<MeshBatch>();
        r.rigid->cameraRead = true;
        r.tile = geo.textures.find(c);
        require(!r.tile && !geo.pool.collect(geo, c, 12, 1, 0, 0, 0) && r.rigid->entries.empty() &&
                    r.rigid->missingAlpha == 1,
                "incomplete painted caster sealed a cutout");
        shadowMaps[3] = {ReadImage, solid.descriptor()};
        r.tile = geo.textures.find(c);
        require(r.tile > 1536 && r.tile <= 1792 && geo.pool.collect(geo, c, 12, 1, 0, 0, 0),
                "three-layer painted caster");
        auto paintedPass = r.rigid;
        f.begin();
        geo.textures.upload(c);
        geo.pool.observe(geo, c);
        r.rigid = std::make_shared<MeshBatch>();
        r.rigid->cameraRead = true;
        r.textures.reset();
        r.vertexHash = 0;
        r.casterPass = r.elide = false;
        require(geo.pool.collect(geo, c, 12, 1, 0, 0, 0) && r.rigid->entries.front().shape.cameraCopy,
                "same-frame shadow build displaced the painted camera draw");
        f.submit();
        plane(4, 100);
        render(6);
        require(!geo.pool.offscreen && average(0, w / 2) < .003f && fullyLit(average(w / 2, w)),
                "same-frame painted coverage");
        // Each camera view consumes the preceding shadow passes.
        // Observe the next one with the camera now looking away.
        r.rigid = paintedPass;
        r.casterPass = r.elide = true;
        f.begin();
        geo.pool.observe(geo, c);
        f.submit();
        r.casterPass = r.elide = false;
        r.rigid = std::make_shared<MeshBatch>();
        r.rigid->cameraRead = true;
        plane(4, 100);
        render(6);
        require(geo.pool.offscreen == 1 && average(0, w / 2) < .003f && fullyLit(average(w / 2, w)),
                "painted caster opacity");
        shadowMaps = savedMaps;
        // The four-layer variant repeats its second texture at a different
        // scale. Select it with blue. Only alpha selects the fifth layer.
        for (u32 kind : {4u, 5u, 6u}) {
            r.stone = kind;
            const u32 selector = kind == 4 ? 0x00ff0000u : kind == 5 ? 0xff000000u : 0xffu;
            std::fill_n(colours, 4, selector);
            std::fill_n(colours + 4, 4, 0u);
            ++d.buffers[paint.buffer].serial;
            auto& bindings = d.sets[set].bindings;
            const u32 solidLayer = kind == 4 ? 9 : kind == 5 ? 11 : 7;
            for (u32 i = 6; i <= 11; ++i)
                bindings[i] = {ReadImage, i == solidLayer ? solid.descriptor() : mask.descriptor()};
            d.frame += 17;
            r.textures = std::make_shared<TextureBatch>();
            r.tile = geo.textures.find(c);
            require(r.tile > 1536 && r.tile <= 1792, "multi-layer opacity slot");
            r.rigid = std::make_shared<MeshBatch>();
            r.rigid->cameraRead = true;
            require(geo.pool.collect(geo, c, 12, 1, 0, 0, 0), "multi-layer painted geometry");
            plane(4, 100);
            render(6);
            require(average(0, w / 2) < .003f && fullyLit(average(w / 2, w)),
                    "wrong layer selected by vertex paint");
            r.textures.reset();
        }
        std::cout << "vertex-painted opacity and recycled colour streams passed\n";
        r.masked = false;
        r.erosion = {};
        r.tile = r.stone = 0;
        c.vertices[2] = {};
        d.memories.erase(controls.memory);
        d.buffers.erase(controls.buffer);
        d.buffers.erase(paint.buffer);
        d.images.erase(solid.image);
        d.views.erase(solid.view);
        c.gfxSets = {};
        r.vertexLayout = {};
        r.textures.reset();
        r.rigid.reset();
        d.sets.erase(set);
        d.buffers.erase(vb.buffer);
        d.buffers.erase(ib.buffer);
        d.buffers.erase(xf.buffer);
        d.memories.erase(xf.memory);
        d.images.erase(mask.image);
        d.views.erase(mask.view);
    }
    void groundScene(VkDescriptorSet draw, Vec* params) {
        auto& c = f.c;
        auto& r = c.raster;
        d.frame += 24;
        params[4][2] = params[4][3] = .25f;
        params[5] = {0, 0, 1, 1};
        params[6] = {-500, -500, 0, 0};
        GpuImage red{d}, green{d}, paint{d}, ids{d};
        u64 serial = 200;
        for (auto* a : {&red, &green, &paint, &ids}) {
            require(a->create(1, 1, VK_FORMAT_R8G8B8A8_UNORM), "terrain texture");
            d.images[a->image] = {serial++, a->format, a->size, VK_IMAGE_USAGE_SAMPLED_BIT};
            d.views[a->view] = {
                a->image, a->format, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, VK_IMAGE_VIEW_TYPE_2D};
        }
        f.begin();
        clear(red, {1, 0, 0, 1});
        clear(green, {0, 1, 0, 1});
        clear(paint, {.25f, .75f, 0, 0});
        clear(ids, {1.f / 255, 1, 1, 1});
        f.submit();
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = paint.image;
        vi.format = paint.format;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView array{};
        require(d.vk.CreateImageView(d.handle, &vi, nullptr, &array) == VK_SUCCESS, "terrain paint array");
        d.views[array] = {paint.image, paint.format, vi.subresourceRange, vi.viewType};
        GpuBuffer layers{d};
        require(layers.create(64 * 112, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true), "terrain layer table");
        std::memset(layers.ptr, 0, layers.size);
        auto records = static_cast<Vec*>(layers.ptr);
        for (u32 j = 0; j < 2; j++) {
            records[7 * j][0] = float(2 + j);
            records[7 * j + 3] = {1, 0, 1, -1};
            records[7 * j + 4][0] = 1;
        }
        d.buffers[layers.buffer] = {206, layers.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, layers.memory};
        auto& limits = d.props.limits;
        const u32 capacity = f.layer.active && limits.maxPerStageDescriptorSampledImages >= 4100 &&
                                     limits.maxDescriptorSetSampledImages >= 4100 &&
                                     limits.maxPerStageResources >= 4104
                                 ? 4096
                                 : 4;
        VkShaderStageFlags stages = VK_SHADER_STAGE_FRAGMENT_BIT;
        if (capacity == 4)
            stages |= VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutBinding bindings[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            {32, ReadImage, capacity, stages, nullptr}};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 2;
        li.pBindings = bindings;
        VkDescriptorSetLayout layout{};
        require(d.vk.CreateDescriptorSetLayout(d.handle, &li, nullptr, &layout) == VK_SUCCESS,
                "terrain table layout");
        VkDescriptorPoolSize counts[] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
                                         {ReadImage, capacity}};
        VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        ci.maxSets = 1;
        ci.poolSizeCount = 2;
        ci.pPoolSizes = counts;
        VkDescriptorPool pool{};
        require(d.vk.CreateDescriptorPool(d.handle, &ci, nullptr, &pool) == VK_SUCCESS,
                "terrain descriptors");
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &layout;
        VkDescriptorSet table{};
        require(d.vk.AllocateDescriptorSets(d.handle, &alloc, &table) == VK_SUCCESS, "terrain global table");
        auto info = std::make_shared<Layout>();
        info->dynamics = {0};
        info->materialLayout = layout;
        info->materialStages = stages | VK_SHADER_STAGE_COMPUTE_BIT;
        info->materialCount = capacity;
        d.layouts[layout] = info;
        auto& set = d.sets[table];
        set.layout = info;
        set.materials.assign(capacity, green.descriptor());
        set.materials[3] = red.descriptor();
        auto& binds = d.sets[draw].bindings;
        VkWriteDescriptorSet writes[] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, table, 0, 0, 1,
                                          VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr,
                                          &binds[0].buffer, nullptr},
                                         {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, table, 32, 0,
                                          capacity, ReadImage, set.materials.data(), nullptr, nullptr}};
        d.vk.UpdateDescriptorSets(d.handle, 2, writes, 0, nullptr);
        c.gfxSets.slots[2] = {table, {}, {0}};
        binds[2] = {ReadImage, paint.descriptor()};
        binds[4] = {SSBO, {}, layers.descriptor()};
        binds[5] = binds[6] = {ReadImage, ids.descriptor()};
        auto prev = c.graphics;
        c.graphics = reinterpret_cast<VkPipeline>(uintptr_t(888));
        auto& pipeline = d.pipelines[c.graphics];
        pipeline.vs = std::make_shared<Shader>();
        pipeline.fs = std::make_shared<Shader>();
        pipeline.vs->hash = 0x487f8519d5bacc24ull;
        pipeline.fs->hash = 0xf7bd8b24145fbf66ull;
        auto collect = [&]() {
            r.textures = std::make_shared<TextureBatch>();
            r.rigid = std::make_shared<MeshBatch>();
            r.rigid->cameraRead = true;
            require(geo.pool.collect(geo, c, 12, 1, 0, 0, 1), "textured terrain collection");
            auto tile = r.rigid->entries.front().shape.tile;
            require(tile != 0, "unassigned terrain tile");
            return tile;
        };
        auto check = [&](u32 expected) {
            auto tile = collect();
            require(r.textures->grounds.size() == 1, "missing terrain refresh");
            plane(4, 100);
            f.begin();
            barrier(d, c.handle, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy region{TextureCache::offset(tile), 0, 4};
            d.vk.CmdCopyBuffer(c.handle, geo.textures.atlas.buffer, readback.buffer, 1, &region);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            auto color = *static_cast<u32*>(readback.ptr);
            if (color != expected)
                std::cerr << "ground " << std::hex << color << " expected " << expected << std::dec << "\n";
            require(color == expected, "incorrect indexed ground albedo");
            require(collect() == tile && r.textures->grounds.empty(), "redundant terrain bake");
            r.casterPass = true;
            require(collect() == tile && r.textures->grounds.empty(), "hidden ground reuse");
            r.casterPass = false;
        };
        // Green .25 and red .75. A one-unit transition gives green
        // approximately half its unadjusted weight, followed by normalization.
        check(0xfe0025da);
        params[8][2] = .2f;
        check(0xfe0000ff);
        params[8][2] = 1;
        pipeline.fs->hash = 0x5c1ab423f9776b5bull;
        binds[2].image.imageView = array;
        check(0xfe0000ff);
        // The unpainted fraction uses the default green layer, including
        // coverage outside the layer index windows.
        params[8][0] = std::bit_cast<float>(0u);
        check(0xfe0040bf);
        params[5][2] = 0;
        check(0xfe00ff00);
        params[8][0] = std::bit_cast<float>(1u);
        check(0xfe0000ff);
        params[8][0] = std::bit_cast<float>(255u);
        params[5][2] = 1;
        set.materials[3] = {};
        check(0xffffffff);
        // Our small test atlas uses low IDs. Exercise the actual vertex
        // encoding across the boundary to the 128x128 slots too.
        // No shading is dispatched with these synthetic material slots.
        for (u32 id : {256u, 257u, 511u, 512u, 768u, 1280u}) {
            collect();
            auto& shape = r.rigid->entries.front().shape;
            shape.tile = id;
            require(geo.pool.acquire(geo, shape, d.frame.load()), "terrain test slot");
            plane(4, 100);
            auto* slot = geo.pool.find(shape);
            require(slot && slot->ready, "missing terrain stream");
            f.begin();
            barrier(d, c.handle, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy region{VkDeviceSize(slot->offset) * 48 + 12, 0, 4};
            d.vk.CmdCopyBuffer(c.handle, geo.stream.buffer, readback.buffer, 1, &region);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            auto header = *static_cast<u32*>(readback.ptr);
            require((header >> 16) == 0x7100u + id, "overlapping terrain slot and type bits");
        }
        d.pipelines.erase(c.graphics);
        c.graphics = prev;
        r.textures.reset();
        d.sets.erase(table);
        d.layouts.erase(layout);
        d.vk.DestroyDescriptorPool(d.handle, pool, nullptr);
        d.vk.DestroyDescriptorSetLayout(d.handle, layout, nullptr);
        d.views.erase(array);
        d.vk.DestroyImageView(d.handle, array, nullptr);
        d.buffers.erase(layers.buffer);
        for (auto* a : {&red, &green, &paint, &ids}) {
            d.images.erase(a->image);
            d.views.erase(a->view);
        }
        std::cout << "terrain paint, nonuniform array, missing texture and hidden reuse passed (" << capacity
                  << " textures)\n";
    }
    void terrainScene() {
        if (!geo.pool.limit || !geo.pool.useTerrain)
            return;
        auto& c = f.c;
        auto& r = c.raster;
        GpuBuffer vb{d}, ib{d}, params{d};
        // Two adjacent cells share the fan topology and transform. One
        // centre vertex belongs to all four triangles of the local cell.
        uint16_t grid[] = {0, 0, 2, 0, 2, 1, 0, 1, 1, 0};
        uint16_t fan[] = {0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4};
        require(vb.create(sizeof(grid), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true) &&
                    ib.create(sizeof(fan), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true) &&
                    params.create(192, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true),
                "terrain buffers");
        std::memcpy(vb.ptr, grid, sizeof(grid));
        std::memcpy(ib.ptr, fan, sizeof(fan));
        d.buffers[vb.buffer] = {31, vb.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vb.memory};
        d.buffers[ib.buffer] = {32, ib.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ib.memory};
        d.buffers[params.buffer] = {33, params.size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, params.memory};
        d.memories[params.memory] = {params.size, static_cast<std::byte*>(params.ptr), 0, params.size};
        auto p = static_cast<Vec*>(params.ptr);
        std::memset(p, 0, 192);
        p[0] = {64, 0, 0, 0};
        p[1] = {0, 0, 1, 0};
        p[2] = {0, 128, 0, 0};
        p[3] = {-64, -64, 0, 1};
        p[4] = {.25f, .25f, 0, 0};
        p[7] = {8, 1, 3, 3};
        p[8] = {std::bit_cast<float>(255u), std::bit_cast<float>(255u), 1, 0};
        p[9] = {3, 0, 3, 0};
        p[10] = {0, 0, 0, 0};
        p[11] = {1, 0, 0, 0};
        GpuImage field{d}, solid{d}, hole{d};
        require(field.create(4, 4, VK_FORMAT_R32_SFLOAT) && solid.create(4, 4, VK_FORMAT_R8G8B8A8_UNORM) &&
                    hole.create(4, 4, VK_FORMAT_R8G8B8A8_UNORM),
                "height and coverage images");
        u64 serial = 34;
        for (auto* a : {&field, &solid, &hole}) {
            d.images[a->image] = {serial++, a->format, a->size, VK_IMAGE_USAGE_SAMPLED_BIT};
            d.views[a->view] = {
                a->image, a->format, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, VK_IMAGE_VIEW_TYPE_2D};
        }
        f.begin();
        clear(field, {.25f, 0, 0, 0});
        clear(solid, {0, 0, 0, 1});
        clear(hole, {});
        f.submit();
        auto set1 = reinterpret_cast<VkDescriptorSet>(uintptr_t(131));
        auto set4 = reinterpret_cast<VkDescriptorSet>(uintptr_t(134));
        c.gfxSets.slots[1].handle = set1;
        c.gfxSets.slots[4].handle = set4;
        d.sets[set1].bindings[0] = {UBO, {}, {params.buffer, 0, 64}};
        auto& sources = d.sets[set4].bindings;
        sources[0] = {UBO, {}, {params.buffer, 64, 80}};
        sources[1] = {UBO, {}, {params.buffer, 144, 48}};
        sources[2] = {ReadImage, field.descriptor()};
        sources[3] = {ReadImage, solid.descriptor()};
        c.vertices[0] = vb.buffer;
        c.indices = ib.buffer;
        c.indexOffset = 0;
        c.indexType = VK_INDEX_TYPE_UINT16;
        r.vertexLayout = {VertexLayout::Heightfield, 0, 0, 4, 0, 0, 0, 2};
        auto reset = [&]() {
            r.rigid = std::make_shared<MeshBatch>();
            r.rigid->cameraRead = true;
            r.rigid->origin = {12, 6, 2};
        };
        reset();
        require(geo.pool.collect(geo, c, 12, 1, 0, 0, 1), "terrain patch");
        plane(4, 100);
        render(6);
        require(average(0, w / 2) < .003f && fullyLit(average(w / 2, w)), "terrain fan extent");
        // Shadow-only submissions use absolute origins and are coalesced by
        // patch identity. The two patches have identical transforms.
        reset();
        r.casterPass = r.elide = true;
        require(geo.pool.collect(geo, c, 12, 2, 0, 0, 1), "two terrain patches");
        f.begin();
        geo.pool.observe(geo, c);
        f.submit();
        r.casterPass = r.elide = false;
        reset();
        plane(4, 100);
        render(6);
        require(geo.pool.offscreen == 2 && average() < .003f, "terrain caster overlap or missing tile");
        sources[3] = {ReadImage, hole.descriptor()};
        reset();
        require(geo.pool.collect(geo, c, 12, 2, 0, 0, 1), "terrain coverage");
        plane(4, 100);
        render(6);
        require(fullyLit(average()), "rays blocked by terrain holes");
        sources[3] = {ReadImage, solid.descriptor()};
        p[7][1] = 4;
        reset();
        require(geo.pool.collect(geo, c, 12, 2, 0, 0, 1), "height change");
        plane(4, 100);
        render(6);
        require(fullyLit(average()), "stale height scale or bias");
        if (f.indexedImages && geo.textures.enabled)
            groundScene(set1, p);
        r.rigid.reset();
        c.gfxSets = {};
        d.sets.erase(set1);
        d.sets.erase(set4);
        d.buffers.erase(vb.buffer);
        d.buffers.erase(ib.buffer);
        d.buffers.erase(params.buffer);
        d.memories.erase(params.memory);
        for (auto* a : {&field, &solid, &hole}) {
            d.images.erase(a->image);
            d.views.erase(a->view);
        }
        std::cout << "terrain fan, adjacent hidden patches, holes and height change passed\n";
    }
    void rigidScene() {
        if (!geo.pool.limit)
            return;
        {
            // Let one BLAS fill the first block except for one aligned
            // gap. A second mesh must grow the pool without moving the
            // first address. Keep the gap available for smaller requests.
            RigidPool cache{d};
            cache.first = geo.pool.first;
            cache.limit = geo.pool.limit;
            cache.budget = 2 * 1024 * 1024;
            auto* first = cache.grow(1024 * 1024);
            require(first && cache.committed == first->size, "initial rigid storage");
            Shape shape{};
            shape.vertex = 1;
            shape.count = 512;
            auto* a = cache.acquire(geo, shape, 1);
            require(a && first->next && first->next + 256 < first->size && first->next % 256 == 0,
                    "first rigid BLAS allocation");
            auto address = a->address;
            auto firstEnd = first->next;
            first->next = first->size - 256;
            ++shape.vertex;
            shape.cutout = true;
            auto* b = cache.acquire(geo, shape, 2);
            require(b && b != a && b->address && b->address != address && cache.storage.size() == 2 &&
                        cache.committed == cache.budget && cache.tail == 2 * firstEnd,
                    "rigid storage failed to grow");
            require(cache.spaceFor(256) == first && !cache.spaceFor(first->size) &&
                        cache.storage.size() == 2 && cache.committed == cache.budget,
                    "rigid block gaps or capacity");
            // Simulate an unavailable device-local memory type during
            // growth. Future draws should recycle existing pages, without
            // repeating failed allocations or losing the last small gap.
            cache.budget += first->size;
            auto types = d.memProps.memoryTypeCount;
            d.memProps.memoryTypeCount = 0;
            auto* unavailable = cache.spaceFor(first->size);
            d.memProps.memoryTypeCount = types;
            require(!unavailable && !cache.spaceFor(first->size) && cache.budget == cache.committed &&
                        cache.spaceFor(256) == first && cache.storage.size() == 2,
                    "rigid allocation failure discarded the pool");
            VkAccelerationStructureDeviceAddressInfoKHR query{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            query.accelerationStructure = a->blas;
            require(cache.acquire(geo, a->shape, 3) == a && a->address == address &&
                        d.vk.GetAccelerationStructureDeviceAddressKHR(d.handle, &query) == address,
                    "growing rigid storage invalidated a resident mesh");
        }
        GpuBuffer vb{d}, ib{d}, xf{d};
        require(
            vb.create(4 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true) &&
                ib.create(64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true) &&
                xf.create(4 * 48, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true),
            "mesh inputs");
        Vec corners[4] = {{-64, -64, 0, 0}, {0, -64, 0, 0}, {0, 64, 0, 0}, {-64, 64, 0, 0}};
        std::memcpy(vb.ptr, corners, sizeof(corners));
        uint16_t indices[] = {0xffff, 1, 2, 3, 1, 3, 4, 0};
        std::memcpy(ib.ptr, indices, sizeof(indices));
        u32 large[] = {0, 1, 2, 0, 2, 3};
        std::memcpy(static_cast<std::byte*>(ib.ptr) + 16, large, sizeof(large));
        // Triangle facing is defined in object space. Reverse the index
        // order rather than reflecting the instance transform.
        u32 reversed[] = {2, 1, 0, 3, 2, 0};
        std::memcpy(static_cast<std::byte*>(ib.ptr) + 40, reversed, sizeof(reversed));
        auto& c = f.c;
        auto& raster = c.raster;
        c.vertices[0] = vb.buffer;
        c.vertices[1] = xf.buffer;
        c.indices = ib.buffer;
        c.indexType = VK_INDEX_TYPE_UINT16;
        raster.vertexLayout = {VertexLayout::Instances, 0, 0, 16, 1, 0, 48, 0};
        d.buffers[vb.buffer] = {11, vb.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vb.memory};
        d.buffers[ib.buffer] = {12, ib.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, ib.memory};
        d.buffers[xf.buffer] = {13, xf.size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, xf.memory};
        d.memories[xf.memory] = {xf.size, static_cast<std::byte*>(xf.ptr), 0, xf.size};
        if (geo.stablePoses) {
            auto original = raster.vertexLayout;
            raster.vertexLayout.kind = VertexLayout::Uniform;
            raster.vertexLayout.parameter = 96;
            auto draw = reinterpret_cast<VkDescriptorSet>(uintptr_t(786));
            c.gfxSets.slots[1].handle = draw;
            d.sets[draw].bindings[0] = {UBO, {}, xf.descriptor()};
            auto pose = [&](float base, float x, u32 skin) {
                std::memset(xf.ptr, 0, xf.size);
                auto m = static_cast<float*>(xf.ptr);
                m[0] = m[5] = m[10] = m[15] = 1;
                m[12] = x;
                std::memcpy(&m[24], &skin, 4);
                raster.rigid = std::make_shared<MeshBatch>();
                raster.rigid->cameraRead = true;
                raster.rigid->origin[0] = base;
                require(!geo.pool.collect(geo, c, 6, 1, 1, -1, 0) && raster.rigid->entries.empty(),
                        "skinned mesh entered rigid cache");
                return raster.rigid->instanceBlock;
            };
            auto first = pose(0, 8, 2);
            require(first && first == pose(24, -16, 662) && first != pose(24, -32, 2),
                    "skinned placement changed with camera or skin allocation");
            require(!pose(0, std::numeric_limits<float>::quiet_NaN(), 12), "invalid skinned origin");
            raster.vertexLayout.kind = VertexLayout::Deformed;
            require(first == pose(4, 4, 0) && first != pose(4, 12, 0), "unskinned deformation placement");
            raster.casterPass = true;
            require(!pose(4, 4, 0), "deformed caster used static geometry");
            raster.casterPass = false;
            raster.rigid.reset();
            raster.vertexLayout = original;
            c.gfxSets.slots[1] = {};
            d.sets.erase(draw);
            std::cout << "skinned placement retained across camera rebasing and pose buffers\n";
        }
        // Position-only colour shaders must reuse the correct depth UV
        // stream even when the mesh is animated and cannot enter the
        // rigid cache. Test both index widths, a signed base and copies.
        Command::AlphaInput alpha{};
        alpha.uv = vb.buffer;
        alpha.uvSerial = 10;
        alpha.uvStride = 16;
        alpha.uvFormat = 2;
        raster.alphaInput = &alpha;
        raster.textures = std::make_shared<TextureBatch>();
        require(!geo.recoverUV(c, 6, 2, 1, -1, 0), "recycled coverage buffer");
        alpha.uvSerial = 11;
        // Leave only five indices for a draw of six.
        require(!geo.recoverUV(c, 6, 2, u32(ib.size / sizeof(uint16_t)) - 5, -1, 0), "coverage index bounds");
        require(!geo.recoverUV(c, 6, 2, 1, -1, u32(geo.clipOffset() / 8) - 11),
                "coverage destination bounds");
        for (auto type : {VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32}) {
            c.indexType = type;
            bool small = type == VK_INDEX_TYPE_UINT16;
            require(geo.recoverUV(c, 6, 2, small ? 1 : 4, small ? -1 : 0, 3), "depth UV gather");
            f.begin();
            geo.uploadUV(c);
            barrier(d, c.handle, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy span{3 * 8, 0, 12 * 8};
            vkCmdCopyBuffer(c.handle, geo.scratch.buffer, readback.buffer, 1, &span);
            barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            f.submit();
            auto values = static_cast<float*>(readback.ptr);
            for (u32 j = 0; j < 12; ++j)
                for (u32 axis = 0; axis < 2; ++axis)
                    require(values[2 * j + axis] == corners[large[j % 6]][axis], "coverage UV order");
            raster.textures->coordinates.clear();
        }
        raster.textures.reset();
        raster.alphaInput = nullptr;
        c.indexType = VK_INDEX_TYPE_UINT16;
        std::cout << "depth UV recovery passed for both index widths and duplicate instances\n";
        auto matrix = static_cast<VkTransformMatrixKHR*>(xf.ptr) + 1;
        *matrix = {};
        for (int i = 0; i < 3; i++)
            matrix->matrix[i][i] = 1;
        matrix->matrix[2][3] = 3;
        auto start = [&]() {
            raster.rigid = std::make_shared<MeshBatch>();
            raster.rigid->cameraRead = true;
        };
        if (geo.textures.atlas.buffer && geo.textures.atlas.size >= TextureCache::cutawayOffset() + 48) {
            // The depth pass draws the right and left halves separately.
            // Colour combines them in the reverse order. Only the left
            // copy has its camera cutaway enabled.
            GpuBuffer controls{d};
            require(controls.create(320, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true), "cutaway controls");
            std::memset(controls.ptr, 0, controls.size);
            d.buffers[controls.buffer] = {14, controls.size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                          controls.memory};
            d.memories[controls.memory] = {controls.size, static_cast<std::byte*>(controls.ptr), 0,
                                           controls.size};
            auto global = reinterpret_cast<VkDescriptorSet>(uintptr_t(787));
            auto local = reinterpret_cast<VkDescriptorSet>(uintptr_t(788));
            auto save = c.gfxSets;
            c.gfxSets = {};
            c.gfxSets.slots[0].handle = global;
            c.gfxSets.slots[1].handle = local;
            d.sets[global].bindings[2] = {UBO, {}, {controls.buffer, 0, 224}};
            d.sets[global].bindings[6] = {UBO, {}, {controls.buffer, 224, 48}};
            d.sets[local].bindings[0] = {UBO, {}, {controls.buffer, 272, 16}};
            auto data = static_cast<float*>(controls.ptr);
            data[58] = 3;
            data[59] = 16;
            matrix[1] = matrix[0];
            matrix[1].matrix[0][0] = -1;
            raster.cutaway = true;
            raster.masks = std::make_shared<Command::Cutouts>();
            raster.drawKey = 17;
            geo.textures.rememberCutaway(c, raster.drawKey, 1, 2);
            data[68] = 1;
            geo.textures.rememberCutaway(c, raster.drawKey, 1, 1);
            raster.visibleMasks = raster.masks;
            auto pair = [&] {
                start();
                require(geo.pool.collect(geo, c, 6, 2, 1, -1, 1), "cutaway instance collection");
                auto& entries = raster.rigid->entries;
                require(entries.size() == 2 && !entries[1].shape.cutout && !entries[1].shape.cutaway,
                        "cutaway leaked into a solid copy");
                return entries.front().shape.cutaway;
            };
            require(pair() && raster.rigid->cutRead && raster.rigid->entries[0].shape.cutout,
                    "clipped placement lost in the combined colour draw");
            plane(4, 100);
            render(6);
            require(average() < .003f, "camera cutaway leaked direct sunlight");
            render(7, 5);
            auto left = average(0, w / 2), right = average(w / 2, w);
            std::cout << "camera cutaway indirect " << left << " solid " << right << "\n";
            require(left > 2 * right && left > .001, "cutaway blocked indirect light");
            data[59] = std::numeric_limits<float>::quiet_NaN();
            require(!pair() && !raster.rigid->cutRead, "nonfinite cutaway");
            data[59] = 16;
            data[68] = 0;
            geo.textures.rememberCutaway(c, raster.drawKey, 1, 1);
            require(!pair(), "conflicting cutaway toggles");
            raster.cutaway = false;
            raster.masks.reset();
            raster.visibleMasks.reset();
            raster.drawKey = 0;
            c.gfxSets = save;
            d.sets.erase(local);
            d.sets.erase(global);
            d.buffers.erase(controls.buffer);
            d.memories.erase(controls.memory);
        }
        start();
        require(geo.pool.collect(geo, c, 6, 1, 1, -1, 1), "rigid 16-bit indices");
        plane(4, 100);
        render(6);
        require(average(0, w / 2) < 0.003f && fullyLit(average(w / 2, w)), "indexed object shadow");
        auto count = geo.pool.slots.size();
        matrix->matrix[0][0] = -1;
        start();
        require(geo.pool.collect(geo, c, 6, 1, 1, -1, 1), "rigid transform change");
        plane(4, 100);
        render(6);
        require(geo.pool.slots.size() == count, "unexpected static BLAS duplication");
        require(fullyLit(average(0, w / 2)) && average(w / 2, w) < 0.003f, "moving instance shadow");
        // Zero albedo light blockers remain opaque and distinct from
        // ordinary props that have not exposed a material yet.
        auto& blocker = raster.rigid->entries.front().shape;
        blocker.unlitBlack = true;
        auto* black = geo.pool.acquire(geo, blocker, d.frame.load());
        require(black, "black blocker cache entry");
        plane(4, 100);
        render(6);
        require(black->ready && average(w / 2, w) < 0.003f, "lost blocker shadow");
        f.begin();
        barrier(d, c.handle, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy tagRegion{VkDeviceSize(black->offset) * 48 + 12, 0, 4};
        d.vk.CmdCopyBuffer(c.handle, geo.stream.buffer, readback.buffer, 1, &tagRegion);
        barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        require(*static_cast<u32*>(readback.ptr) == 2, "missing zero albedo tag");
        // Force two pages for two copies of the same quad. The second
        // index range begins inside a 16-bit stream at a nonzero offset.
        const auto pageSize = geo.pool.pageTriangles;
        geo.pool.pageTriangles = 1;
        matrix[1] = *matrix;
        matrix[1].matrix[0][0] = 1;
        start();
        require(geo.pool.collect(geo, c, 6, 2, 1, -1, 1) && raster.rigid->entries.size() == 4 &&
                    raster.rigid->staticTris == 4 && raster.rigid->entries[0].shape.first == 2 &&
                    raster.rigid->entries[1].shape.first == 2 && raster.rigid->entries[2].shape.first == 8 &&
                    raster.rigid->entries[3].shape.first == 8,
                "rigid page ranges");
        plane(4, 100);
        render(6);
        require(average() < .003f && geo.pool.instances.size() == 5,
                "page geometry lost a triangle or an instance");
        geo.pool.pageTriangles = pageSize;
        // Record another object's geometry in a suppressed shadow pass. The
        // next view only knows the cached mesh and its absolute placement.
        c.indexType = VK_INDEX_TYPE_UINT32;
        c.indexOffset = 16;
        matrix->matrix[0][0] = 1;
        if (geo.pool.deviceTransforms) {
            // No host mapping is available to the layer. The view and
            // shadow buffers have different origins and lifetimes. One
            // placement overlaps the camera, one is unique, one singular.
            d.memories.erase(xf.memory);
            d.buffers[xf.buffer].usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            matrix[1] = *matrix;
            matrix[1].matrix[0][0] = -1;
            matrix[2] = {};
            geo.pool.pageTriangles = 1;
            start();
            raster.casterPass = raster.elide = true;
            raster.rigid->origin = {12, 6, 2};
            require(!geo.pool.collect(geo, c, 6, 4, 0, 0, 1), "matrix input overrun");
            require(geo.pool.collect(geo, c, 6, 3, 0, 0, 1), "GPU shadow matrices");
            f.begin();
            geo.pool.observe(geo, c);
            f.submit();
            raster.casterPass = raster.elide = false;
            start();
            raster.rigid->origin = {12, 5, 2};
            matrix->matrix[1][3] = 1;
            matrix[1] = {};
            require(!geo.pool.collect(geo, c, 6, 1, 0, 0, 1) && raster.rigid->markers.size() == 2,
                    "GPU camera marker");
            require(!geo.stableWind || raster.rigid->instanceBlock, "GPU camera placement key");
            plane(4, 100);
            render(6);
            std::cout << "instance jobs=" << geo.pool.matrices.jobs.size() << " lit=" << average(0, w / 2)
                      << " shadow=" << average(w / 2, w) << "\n";
            require(geo.pool.matrices.jobs.size() == 8 && fullyLit(average(0, w / 2)) &&
                        average(w / 2, w) < .003f,
                    "GPU instance copy, overlap or origin");
            geo.pool.pageTriangles = pageSize;
            // The camera and a caster pass can disagree about host
            // visibility. Test each direction and both camera pathways.
            for (int kind = 0; kind < 3; ++kind) {
                auto host = [&](bool mapped) {
                    if (mapped)
                        d.memories[xf.memory] = {xf.size, static_cast<std::byte*>(xf.ptr), 0, xf.size};
                    else
                        d.memories.erase(xf.memory);
                };
                matrix->matrix[1][3] = 0;
                matrix[1] = *matrix;
                matrix[1].matrix[0][0] = -1;
                start();
                host(kind == 0);
                raster.casterPass = raster.elide = true;
                raster.rigid->origin = {5, 11, 3};
                require(geo.pool.collect(geo, c, 6, 2, 0, 0, 1), "mixed transform sources");
                f.begin();
                geo.pool.observe(geo, c);
                f.submit();
                raster.casterPass = raster.elide = false;
                start();
                raster.rigid->origin = {5, 10, 3};
                matrix->matrix[1][3] = 1;
                host(kind != 0);
                raster.vertexLayout.wind = kind == 1;
                require(geo.pool.collect(geo, c, 6, 1, 0, 0, 1) == (kind == 2), "camera transform source");
                raster.vertexLayout.wind = false;
                plane(4, 100);
                if (envInt("BG3PT_PROBE"))
                    c.trace = 737 + kind;
                // Simulate a draw worker recording the next frame before
                // the CPU has dispatched this frame's lighting probes.
                const auto pending = geo.pool.offscreen;
                geo.pool.offscreen = 0;
                render(6);
                geo.pool.offscreen = pending;
                c.trace = 0;
                if (envInt("BG3PT_PROBE")) {
                    auto& probe = d.trace.probe;
                    require(probe && d.vk.GetEventStatus(d.handle, probe->done) == VK_EVENT_SET,
                            "mixed probe");
                    auto p = static_cast<Vec*>(probe->samples.ptr);
                    auto summary = p[516 + 128 + 64 * 36 * 8];
                    require(summary == Vec{kind == 2 ? 2.f : 1.f, 2, 1, 0}, "mixed instance counts");
                    probe->flush(0);
                }
                require(geo.pool.matrices.jobs.size() == 3 &&
                            (kind == 2 ? average(0, w / 2) < .003f : fullyLit(average(0, w / 2))) &&
                            average(w / 2, w) < .003f,
                        "mixed host and device overlap");
                host(false);
            }
            std::cout << "mixed host and GPU overlap passed for rigid and animated draws\n";
            // A re-used buffer handle with a different serial must not
            // supply rows to the old snapshot.
            start();
            raster.casterPass = raster.elide = true;
            require(geo.pool.collect(geo, c, 6, 1, 0, 0, 1), "GPU lifetime setup");
            ++d.buffers[xf.buffer].serial;
            f.begin();
            geo.pool.observe(geo, c);
            f.submit();
            raster.casterPass = raster.elide = false;
            start();
            plane(4, 100);
            render(6);
            require(!geo.pool.offscreen && fullyLit(average()), "GPU transform handle reuse");
            matrix->matrix[1][3] = 0;
            d.memories[xf.memory] = {xf.size, static_cast<std::byte*>(xf.ptr), 0, xf.size};
            std::cout << "GPU instance snapshot, camera overlap, rebasing and lifetime passed\n";
        }
        // A hidden closed mesh behind a cut surface can trap every
        // indirect path. Only the inside face should allow GI to escape.
        auto halfPlane = [&](u32 offset, bool hidden, bool tree = true) {
            start();
            c.indexOffset = offset;
            raster.casterPass = raster.elide = hidden;
            raster.treeCaster = tree;
            raster.rigid->origin = {12, 6, 2};
            require(geo.pool.collect(geo, c, 6, 1, 0, 0, 1), "one-sided GI caster");
            if (hidden) {
                f.begin();
                geo.pool.observe(geo, c);
                f.submit();
                raster.casterPass = raster.elide = false;
                start();
                raster.rigid->origin = {12, 6, 2};
            }
            plane(4, 100);
            render(6);
            require(average(0, w / 2) < .003f && fullyLit(average(w / 2, w)),
                    "direct light escaped through the back of a caster");
            render(7, 5);
            return average(0, w / 2);
        };
        auto front = halfPlane(16, true), back = halfPlane(40, true);
        auto visibleA = halfPlane(16, false), visibleB = halfPlane(40, false);
        auto other = halfPlane(40, true, false);
        std::cout << "GI winding hidden=" << front << "/" << back << " camera=" << visibleA << "/" << visibleB
                  << "\n";
        c.indexOffset = 16;
        start();
        raster.casterPass = raster.elide = true;
        raster.rigid->origin = {12, 6, 2};
        require(geo.pool.collect(geo, c, 6, 1, 0, 0, 1), "rigid 32-bit indices");
        f.begin();
        geo.pool.observe(geo, c);
        f.submit();
        raster.casterPass = raster.elide = false;
        start();
        raster.rigid->origin = {12, 6, 2};
        d.buffers.erase(vb.buffer);
        d.buffers.erase(ib.buffer);
        d.buffers.erase(xf.buffer);
        d.memories.erase(xf.memory);
        plane(4, 100);
        render(6);
        require(geo.pool.offscreen == 1 && average(0, w / 2) < 0.003f && fullyLit(average(w / 2, w)),
                "off-camera caster");
        start();
        plane(4, 100);
        render(6);
        require(geo.pool.offscreen == 0 && fullyLit(average()), "stale caster");
        render(7, 5);
        auto open = average(0, w / 2);
        require(open > 0 && std::abs(open - back) < .12f * open && front < .4f * open,
                "GI must escape a hidden back face and hit the front face");
        require(visibleA < .4f * open && visibleB < .4f * open, "GI crossed a visible mesh");
        require(other < .4f * open, "GI crossed a different hidden caster");
        raster.rigid.reset();
        // Force pressure without reallocating the pool. Recently seen slots
        // stay live, then a different offscreen mesh reuses an idle BLAS.
        auto& cache = geo.pool;
        u32 limit = cache.limit;
        cache.limit = cache.cursor;
        Shape extra = cache.slots.front()->shape;
        extra.vertex = 12345;
        u64 frame = d.frame.load();
        for (auto& slot : cache.slots)
            slot->seen = frame;
        require(!cache.acquire(geo, extra, frame, true), "premature BLAS eviction");
        auto standby = cache.slots.front().get();
        standby->requested = frame + 13;
        auto recycled = cache.acquire(geo, extra, frame + 13, true);
        require(recycled && recycled != standby && !recycled->ready && recycled->blas &&
                    cache.find(extra) == recycled,
                "no offscreen BLAS reuse after a level change");
        for (auto& slot : cache.slots)
            if (slot.get() != standby)
                slot->seen = frame + 13;
        auto underPressure = extra;
        underPressure.vertex += 10;
        require(cache.acquire(geo, underPressure, frame + 13, true) == standby,
                "redundant caster blocked a required BLAS under memory pressure");
        // A new room can reuse a matching slot while there is still
        // space in the pool. Recently seen slots must stay intact.
        cache.limit = std::min(limit, cache.cursor * 4);
        const auto cursor = cache.cursor;
        Shape newRoom = extra;
        newRoom.vertex++;
        newRoom.cutout = !newRoom.cutout;
        for (auto& slot : cache.slots)
            if (slot.get() != recycled)
                slot->seen = frame + 26;
        require(cache.acquire(geo, newRoom, frame + 26) == recycled && !cache.find(extra) &&
                    cache.cursor == cursor,
                "grew past idle mesh");
        cache.limit = limit;
        if (limit - cursor >= 64) {
            Shape tiny = extra;
            tiny.count = 2;
            tiny.vertex += 2;
            auto next = cache.acquire(geo, tiny, frame + 26);
            require(next && next->capacity == 64 && next != recycled &&
                        (VkDeviceSize(next->offset) * 48) % d.props.limits.minStorageBufferOffsetAlignment ==
                            0,
                    "small mesh range alignment");
        }
        std::cout << "mesh pages and cross-opacity allocation passed\n";
        std::cout << "cached mesh, moving instance, hidden caster and retirement passed\n";
    }
    void stageQueries() {
        auto& t = d.trace;
        if (!d.props.limits.timestampComputeAndGraphics)
            return;
        const bool detail = t.detail;
        t.detail = true;
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = 8;
        require(d.vk.CreateQueryPool(d.handle, &info, nullptr, &t.frameQueries) == VK_SUCCESS,
                "stage query pool");
        f.c.stats = {};
        t.nextQuery = 0;
        t.sampling = true;
        plane(4, 100);
        FrameCounts counts;
        counts.add(f.c.stats);
        f.c.stats = {};
        render(8);
        counts.add(f.c.stats);
        t.sampling = false;
        std::array<u64, 8> ticks{};
        auto result = d.vk.GetQueryPoolResults(d.handle, t.frameQueries, 0, 8, sizeof(ticks), ticks.data(),
                                               sizeof(u64), VK_QUERY_RESULT_64_BIT);
        d.vk.DestroyQueryPool(d.handle, t.frameQueries, nullptr);
        t.frameQueries = {};
        t.detail = detail;
        f.c.stats = {};
        require(result == VK_SUCCESS && t.nextQuery == 8 && counts.refits + counts.rebuilds == 1,
                "missing stage queries");
        u32 slot = 1;
        for (auto pass : {GpuPass::Geometry, GpuPass::Indirect, GpuPass::Resolve, GpuPass::Refine}) {
            require(counts.gpuQuery[u32(pass)] == slot && ticks[slot] >= ticks[slot - 1],
                    "incorrect stage timestamps");
            slot += 2;
        }
        require(counts.gpuQuery[u32(GpuPass::Ngx)] == 0 && counts.gpuQuery[u32(GpuPass::Volume)] == 0,
                "unrecorded stage");
        t.nextQuery = 0;
        std::cout << "independent geometry, GI, resolve and refinement timestamps passed\n";
    }
    void benchmark(int frames) {
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = 6 * frames;
        auto& t = d.trace;
        require(d.props.limits.timestampComputeAndGraphics &&
                    d.vk.CreateQueryPool(d.handle, &info, nullptr, &t.queries) == VK_SUCCESS,
                "timestamp queries");
        bool edges = envInt("BG3PT_BENCHMARK_EDGES");
        bool foliage = envInt("BG3PT_BENCHMARK_CUTOUTS");
        if (foliage)
            require(geo.maxCutouts && geo.textures.enabled, "cutout benchmark requires opacity cache");
        if (edges)
            stripes();
        std::cout << "synthetic pass timings in ms at " << w << "x" << h
                  << ", no game, reconstruction, or display cost. Material stripes=" << edges
                  << " temporal edges=" << restir.edgeReuse << "\n";
        std::array<u32, 3> counts{0, 1, 2};
        if (envInt("BG3PT_BENCHMARK_CLUSTER")) {
            // Exercise full enumeration and capped sampling with history.
            // Include lamps outside the receiver hemisphere or its channels.
            counts = {3, 4, 9};
            auto block = static_cast<Vec*>(buffer(v.lights, sizeof(Vec) * 5 * counts.back()));
            for (u32 j = 0; j < counts.back(); ++j) {
                auto light = block + 5 * j;
                std::copy_n(lights + 5 * (j & 1), 5, light);
                light[0] = {3.f * (float(j % 3) - 1), 3.f * (float(j / 3) - 1), j % 3 == 2 ? 5.f : 2.f,
                            j == 1 ? .35f : .1f};
                if (j % 4 == 3)
                    light[3][3] = std::bit_cast<float>(2u);
            }
        }
        // In the game the first three words give the point, spot and
        // projector counts. Keep raw lists available for fallback timing.
        const bool header = envInt("BG3PT_BENCHMARK_GRID");
        cell[0] = header ? 3 : 0;
        auto list = static_cast<u32*>(buffer(v.indices, sizeof(u32) * (cell[0] + counts.back())));
        for (u32 j = 0; j < counts.back(); ++j)
            list[cell[0] + j] = j;
        if (header)
            list[1] = list[2] = 0;
        std::cout << "global emitter header=" << header << "\n";
        for (u32 n : counts) {
            cell[1] = n;
            if (header) {
                list[0] = n;
                cell[3] = 0x50540000u | n;
            }
            for (u32 blocker = 0; blocker < (foliage ? 3u : 2u); ++blocker) {
                if (blocker == 2)
                    texturedPlane();
                else
                    plane(blocker ? 2.f : 4.f, blocker ? 0.f : 100.f);
                auto& c = f.c;
                auto batch = [&](u32 count) {
                    f.begin();
                    for (u32 j = 0; j < count; ++j) {
                        ++camera.frame;
                        restir.run(c, v, g, geo, camera, 8, true, false);
                    }
                    f.submit();
                };
                // One short warmup leaves an idle GPU at low clocks for
                // much of the first measurement. Keep batches small so
                // their descriptors are recycled before the next submit.
                if (n == counts.front() && !blocker)
                    for (int warm = 0; warm < 8; ++warm)
                        batch(48);
                batch(6);
                c.events.clear();
                t.used = 0;
                c.trace = t.capture = 1;
                batch(frames);
                c.trace = t.capture = 0;
                std::vector<uint64_t> times(t.used);
                require(t.used == info.queryCount &&
                            d.vk.GetQueryPoolResults(
                                d.handle, t.queries, 0, t.used, times.size() * sizeof(uint64_t), times.data(),
                                sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS,
                        "timings unavailable");
                std::cout << "locals=" << n << " blocker=" << blocker;
                for (u32 k : {0u, 1u, 2u, 3u}) {
                    std::vector<double> data;
                    for (u32 i = 0; i < times.size(); i += 6) {
                        u64 diff = k == 3 ? times[i + 5] - times[i] : times[i + 2 * k + 1] - times[i + 2 * k];
                        data.push_back(diff * d.props.limits.timestampPeriod * 1e-6);
                    }
                    std::sort(data.begin(), data.end());
                    std::cout << (k == 0   ? " gi="
                                  : k == 1 ? " resolve="
                                  : k == 2 ? " refine="
                                           : " total=")
                              << data[data.size() / 2];
                }
                std::cout << "\n";
            }
        }
        d.vk.DestroyQueryPool(d.handle, t.queries, nullptr);
        t.queries = {};
        require(!errors, "benchmark validation errors");
    }
    void render(int mode, int frames = 1, bool reset = true, bool readSpecular = false,
                GpuBuffer* pilots = nullptr) {
        f.begin();
        auto cb = f.c.handle;
        for (int j = 0; j < frames; ++j) {
            ++camera.frame;
            restir.run(f.c, v, g, geo, camera, mode, true, reset && j == 0);
        }
        auto& current = restir.history[(restir.pass - 1) & 1];
        barrier(d, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cb, readSpecular ? specular.image : diffuse.image, VK_IMAGE_LAYOUT_GENERAL,
                               readback.buffer, 1, &copy);
        VkBufferCopy header{0, VkDeviceSize(w) * h * 4, 32};
        vkCmdCopyBuffer(cb, restir.work.buffer, readback.buffer, 1, &header);
        VkBufferCopy range{0, 0, reservoir.size};
        vkCmdCopyBuffer(cb, current.direct.buffer, reservoir.buffer, 1, &range);
        if (pilots) {
            VkBufferCopy gi{0, 0, current.indirect.size};
            vkCmdCopyBuffer(cb, current.indirect.buffer, pilots->buffer, 1, &gi);
        }
        barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        f.submit();
        auto q = static_cast<const u32*>(readback.ptr) + w * h;
        require(q[1] == groups(w * h, 128 * 32768) && q[2] == 1 && q[3] <= w * h &&
                    q[0] == groups(q[3], 128 * q[1]),
                "indirect dispatch dimensions");
        require(q[5] == q[1] && q[6] == 1 && q[7] <= q[3] &&
                    q[4] == groups(std::min(q[7], groups(w * h, 8)), 128 * q[1]),
                "continuation dispatch dimensions");
        if (!restir.compact)
            require(!q[7], "unexpected continuation tasks");
        if (mode == 6 || mode == 14 || mode == 9 || mode == 10)
            require(q[3] == 0, "unnecessary fresh paths");
    }
    void stripes() {
        GpuBuffer stage{d};
        require(stage.create(w * h * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true), "material stripe upload");
        auto data = static_cast<u32*>(stage.ptr);
        for (u32 j = 0; j < w * h; ++j)
            data[j] = 128 | ((j & 1) << 25);
        f.begin();
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {w, h, 1};
        d.vk.CmdCopyBufferToImage(f.c.handle, stage.buffer, primaryMaterial->image, VK_IMAGE_LAYOUT_GENERAL,
                                  1, &copy);
        f.submit();
    }
    void stripeScene() {
        // Every tile straddles a material seam. Exactly half its pixels
        // reject the local receiver. A compatible nearby tile can supply a
        // path, while a pixel surrounded by incompatible pilots needs its own.
        if (restir.strideX != 2 || restir.strideY != 2)
            return;
        stripes();
        render(7);
        auto count = static_cast<u32*>(readback.ptr)[w * h + 3];
        std::cout << "alternating material fresh paths=" << count << " of " << w * h << "\n";
        require(count > 0 && count < w * h / 6, "GI tile compatibility at material edges");
        auto reuse = restir.edgeReuse;
        auto cold = average();
        auto queued = [&] {
            render(7, 1, false);
            return static_cast<u32*>(readback.ptr)[w * h + 3];
        };
        // Compare both paths using identical source reservoirs and random
        // numbers. The destination ping-pong buffer is overwritten twice.
        double fresh = 0, temporal = 0;
        u32 before = 0, after = 0;
        for (int frame = 0; frame < 12; ++frame) {
            auto previous = restir.previous;
            restir.edgeReuse = false;
            before += queued();
            fresh += average();
            --restir.pass;
            --camera.frame;
            restir.previous = previous;
            restir.edgeReuse = true;
            after += queued();
            temporal += average();
            if (!frame)
                require(!after, "missing edge history on first rotation");
        }
        std::cout << "alternating edges with history=" << after << "/" << before << " mean=" << temporal / 12
                  << " reference=" << fresh / 12 << "\n";
        require(after < before / 3 && cold > 0 && fresh > 0 && std::abs(temporal - fresh) < .015 * fresh,
                "temporal edge proposal");
        camera.position[0] += 10;
        require(queued() && restir.cameraCut, "edge proposal crossed a camera cut");
        camera.position[0] -= 10;
        require(queued() && !queued(), "edge reuse after camera cut");
        auto color = world[10];
        world[10] = {};
        require(queued() && average() == 0, "edge proposal ignored sky removal");
        world[10] = color;
        restir.edgeReuse = reuse;
        f.begin();
        clear(*primaryMaterial, {128.f / 255, 0, 0, 0});
        f.submit();
    }
    // The highest valid profile abuts the end of the sky tile. Vary the
    // thickness, tint and table contents at a fixed surface and sun.
    void sheetScene(double opaqueSky, double thinSky) {
        GpuBuffer profiles{d};
        require(profiles.create(Inputs::profileBytes,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true),
                "profile staging");
        auto data = static_cast<Vec*>(profiles.ptr);
        std::memset(data, 0xff, Inputs::profileBytes); // Unused entries contain NaNs.
        auto sun = world[0];
        world[0] = {0, 0, 1, 0};
        auto setup = [&](float thickness, float selector = 1) {
            f.begin();
            clear(*primaryMaterial, {128.f / 255, 0, 0, 4.f / 255});
            clear(*primaryFiber, {selector, 0, thickness, 0});
            f.submit();
        };
        auto center = [&] {
            render(6);
            auto pixel = static_cast<u32*>(readback.ptr)[(h / 2) * w + w / 2];
            return std::pair{red(pixel), red(pixel >> 11)};
        };
        setup(0);
        auto fallback = center();
        require(fallback.first > .01 && fallback.second == fallback.first, "sheet fallback missing");
        v.profiles = {SSBO, {}, profiles.descriptor()};
        require(center() == fallback, "NaN profile did not use the fallback");
        auto last = data + 255 * 4;
        last[0] = {1, 1, .5f, 10};
        last[1] = {.2f, .1f, .05f, 0};
        last[2] = {0, 3, 0, 0};
        auto open = center();
        require(std::abs(open.first / fallback.first - .8 / .43) < .04 &&
                    std::abs(open.second / open.first - .5) < .01,
                "sheet profile tint");
        setup(1);
        auto thick = center();
        auto target = .25 * (std::exp(-3.) + 3 * std::exp(-1.));
        std::cout << "profile transmission " << open.first << " thick " << thick.first << " reference ratio "
                  << target << "\n";
        require(std::abs(thick.first / open.first - target) < .01, "thickness outside diffusion profile");
        setup(0);
        last[1] = {};
        require(center().first == 0, "table update retained transmission");
        render(7, 8);
        require(std::abs(average() - opaqueSky) < .08 * opaqueSky, "opaque profile GI");
        last[1] = {.2f, .1f, .05f, 0};
        render(7, 8);
        double expected = opaqueSky + (thinSky - opaqueSky) * .8 / .43;
        require(std::abs(average() - expected) < .08 * expected, "profile tint missing from sky GI");
        setup(0, 0);
        require(center() == fallback, "unrelated material read the last profile");
        v.profiles = {};
        world[0] = sun;
    }
    // The effect of rotating a strand must survive compilation, push
    // descriptors, reservoir selection and output conversion. The card
    // itself stays fixed, so an isotropic response cannot pass.
    void fiberScene() {
        auto setup = [&](bool vertical, float scatter, float transmit, float pigment = 128.f / 255,
                         bool redTint = false) {
            f.begin();
            float other = redTint ? 3.f / 255 : pigment;
            clear(*primaryBase, {pigment, other, other, 0});
            clear(*primaryMaterial, {108.f / 255, .5f, scatter, 5.f / 255});
            // Two 12-bit octahedral axes: (2048,4095) and (4095,2048).
            clear(*primaryFiber,
                  vertical ? Vec{128.f / 255, 15.f / 255, 1, transmit} : Vec{1, 248.f / 255, 0, transmit});
            f.submit();
        };
        auto center = [&] {
            auto* p = static_cast<u32*>(readback.ptr);
            return red(p[(h / 2) * w + w / 2]);
        };
        auto sun = world[0];
        world[0] = {.8f, 0, -.6f, 0};
        setup(false, 1, 1);
        render(6);
        float parallel = average();
        render(6, 1, true, true);
        float along = center();
        setup(true, 1, 1);
        render(6);
        float perpendicular = average();
        render(6, 1, true, true);
        float across = center();
        std::cout << "strand direct diffuse=" << parallel << '/' << perpendicular << " specular=" << along
                  << '/' << across << "\n";
        // For the default normal (-Z) the incident direction in the
        // cross section is head-on for X strands and 0.6 for Y strands.
        const float projected = .6f * (1.f + .9f) / (1.f + .9f * .6f);
        require(perpendicular > 0.02f && std::abs(parallel / perpendicular - projected) < .04f,
                "hair did not follow projected cylinder area");
        require(across > along + 0.01f, "hair highlight ignored fiber direction");
        // Swap the lit and unlit sides of a card while keeping the
        // strand, light, eye, pigment and Fresnel fixed. The two sides
        // should add up to the response of two unoriented bundles.
        auto side = [&](float x) {
            f.begin();
            clear(*primaryNormal, {.5f + .5f * x / 1.7777f, .5f, 0, 0});
            f.submit();
            render(6);
            float d = average();
            render(6, 1, true, true);
            return std::pair{d, center()};
        };
        auto [lit, highlight] = side(1);
        auto [shade, reflected] = side(-1);
        auto [restored, gloss] = side(0);
        std::cout << "strand card diffuse=" << lit << '/' << shade << " specular=" << highlight << '/'
                  << reflected << "\n";
        require(shade > 0 && std::abs((lit - shade) / (lit + shade) - .72f) < .02f &&
                    std::abs((lit + shade) * .77f / perpendicular - 1) < .02f &&
                    std::abs(restored / perpendicular - 1) < .01f,
                "incorrect directional fiber scattering");
        require(reflected > 0 && std::abs((highlight - reflected) / (highlight + reflected) - .464f) < .03f &&
                    std::abs(gloss / across - 1) < .01f,
                "incorrect directional fiber highlights");
        if (envInt("BG3PT_PROBE")) {
            // The probe draws an independent GI sample from each of
            // 64 x 36 lanes. Its throughput estimates the white furnace
            // integral before visibility, resampling or reconstruction.
            f.c.trace = 721;
            render(8);
            f.c.trace = 0;
            auto& probe = f.d.trace.probe;
            require(probe && f.d.vk.GetEventStatus(f.d.handle, probe->done) == VK_EVENT_SET,
                    "fiber probe readback");
            constexpr u32 lanes = 64 * 36;
            auto p = static_cast<Vec*>(probe->samples.ptr) + 516 + 128 + 8 * lanes + 1;
            double mean = 0, second = 0, peak = 0;
            for (u32 j = 0; j < lanes; ++j) {
                double w = p[j][1];
                require(w >= 0 && std::isfinite(w) && p[j][0] > 0, "missing fiber direction sample");
                mean += w / lanes;
                second += w * w / lanes;
                peak = std::max(peak, w);
            }
            double sigma = std::sqrt(std::max(0., second - mean * mean));
            std::cout << "fiber sample mean=" << mean << " deviation=" << sigma << " peak=" << peak << "\n";
            require(std::abs(mean - .5) < .04 && sigma < .3 && peak < 1.65,
                    "incorrect fiber sampling distribution");
            probe->flush(0);
        }
        // Compare a weakly scattering dye with the reference above.
        // Gray and dyed fibers should keep the same response in their
        // strongest channel. Black fibers have no diffuse return.
        // Read the guide that RR receives. The light, strand axis and
        // Fresnel term are fixed in the dye tests, so the ratio of
        // diffuse radiances should match the ratio of albedos.
        auto diffuseGuide = [&] {
            readGuidePixel(g.diffuse);
            auto p = static_cast<const uint8_t*>(readback.ptr);
            return Vec{p[0] / 255.f, p[1] / 255.f, p[2] / 255.f, p[3] / 255.f};
        };
        // For grey pigment 128/255 and full scatter the reference
        // reflectance is (0.8*p + 0.2*sqrt(p)) * (1 - 0.41^2).
        constexpr float grey = .452f;
        auto broad = [&](float red, float scatter, bool dyed = false) {
            setup(true, scatter / 255, 1, red / 255, dyed);
            render(6);
            float ratio = average() / perpendicular;
            auto guide = diffuseGuide();
            std::cout << "strand guide=" << guide[0] << "/" << guide[1] << " expected red=" << ratio * grey
                      << "\n";
            require(std::abs(guide[0] - ratio * grey) < .008f && guide[1] == guide[2] && guide[3] == 1,
                    "incorrect fiber diffuse guide");
            if (scatter == 0 || red == 0)
                require(guide[0] == 0 && guide[1] == 0, "fiber guide without pigment or scattering");
            else if (dyed)
                require(guide[0] > guide[1] && guide[1] > 0, "missing hair guide tint");
            else
                require(guide[0] == guide[1], "tinted grey hair guide");
            return ratio;
        };
        float dyed = broad(15, 13, true);
        float gray = broad(15, 13);
        float dense = broad(15, 128, true);
        float pale = broad(185, 13);
        std::cout << "strand dye=" << dyed << " gray=" << gray << " dense=" << dense << " pale=" << pale
                  << "\n";
        require(dyed > .38f && dyed < .44f && std::abs(dyed - gray) < .01f,
                "dark dye lost its outer strand response");
        require(std::abs(dense - .106f) < .008f && std::abs(pale - .085f) < .008f,
                "extra scattering on dense or pale fibers");
        require(broad(0, 13) == 0 && broad(15, 0, true) == 0, "fiber scattering without pigment or weight");
        world[0] = {.6f, 0, .8f, 0};
        setup(true, 1, 0);
        render(6, 1, true, true);
        float opaque = center();
        setup(true, 1, 1);
        render(6, 1, true, true);
        float transmitted = center();
        require(transmitted > opaque + 0.01f, "fiber transmission missing");
        // Differencing the transmission mask removes the reflected paths.
        // At fixed incidence, TT crosses the pigment exactly once.
        setup(true, 1, 0, 64.f / 255);
        render(6, 1, true, true);
        float blockedHalf = center();
        setup(true, 1, 1, 64.f / 255);
        render(6, 1, true, true);
        float ttRatio = (center() - blockedHalf) / (transmitted - opaque);
        std::cout << "strand TT at half pigment=" << ttRatio << "\n";
        require(std::abs(ttRatio - .5f) < .035f, "incorrect attenuation of a single fiber traversal");
        world[0] = sun;
        setup(false, 1, 1);
        render(7, 6);
        auto sky = average();
        *exposure = 0.25f;
        render(7, 3, false);
        auto dimmed = average();
        *exposure = 1;
        std::cout << "strand transmission=" << transmitted << "/" << opaque << " sky=" << sky
                  << " dim=" << dimmed << "\n";
        require(sky > 0.015f && sky < 0.043f && std::abs(4 * dimmed - sky) < .12f * sky,
                "fiber GI or exposure");
        setup(false, 0, 1);
        render(7, 3);
        require(average() == 0, "fiber multiple scattering weight ignored");
        if (geo.maxCutouts) {
            auto direct = world[1];
            auto old = cell[1];
            world[1] = {};
            cell[1] = 1;
            setup(true, 1, 1);
            plane(4, 100);
            render(6);
            float open = center();
            plane(4, 100, true, 0, 3.995f);
            render(6);
            float through = center();
            std::cout << "strand visibility " << through << "/" << open << "\n";
            require(open > 0 && through > open * .6f && through < open * .8f,
                    "nearby strand layers blocked all local light");
            plane(3.995f, 100);
            render(6);
            require(center() == 0, "strand visibility skipped solid geometry");
            world[1] = direct;
            cell[1] = old;
            plane(4, 100);
        }
        // Keep the GGX inputs identical. Changing only the red/green
        // sheen must tint specular light on velvet and mixed embroidery.
        world[0] = {.8f, 0, -.6f, 0};
        auto cloth = [&](int kind, Vec sheen) {
            f.begin();
            clear(*primaryMaterial, {.45f, .5f, 0, float(kind) / 255});
            clear(*primaryFiber, sheen);
            f.submit();
            render(6, 1, true, true);
            auto pixel = static_cast<u32*>(readback.ptr)[(h / 2) * w + w / 2];
            return std::pair{red(pixel), red(pixel >> 11)};
        };
        auto plain = cloth(0, {.32f, .11f, .16f, 0});
        auto zero = cloth(7, {});
        require(plain == zero, "untinted trim changed the underlying material");
        for (int kind : {6, 7}) {
            auto [r, g] = cloth(kind, {.32f, .11f, .16f, 0});
            auto [u, v] = cloth(kind, {.11f, .32f, .16f, 0});
            std::cout << "cloth " << kind << " sheen " << r << "/" << g << " swapped " << u << "/" << v
                      << "\n";
            require(r > 1.6f * g && r == v && g == u,
                    "cloth sheen color did not follow the auxiliary buffer");
        }
        world[0] = sun;
        f.begin();
        clear(*primaryMaterial, {128.f / 255, 0, 0, 0});
        f.submit();
    }
    // At vanishing roughness the directional integral tends to the
    // mirror limit. Predict it from the view direction and the Fresnel
    // term without using the renderer's random sampler or reservoir.
    void mirrorScene() {
        f.begin();
        clear(*primaryMaterial, {0.07f, 0, 1, 0});
        f.submit();
        double reference = 0, mean = 0;
        float peak = 0;
        for (u32 j = 0; j < h; ++j)
            for (u32 i = 0; i < w; ++i) {
                double dx = (i + 0.5) * 2 / w - 1, dy = (j + 0.5) * 2 / h - 1;
                double nv = 1 / std::sqrt(1 + dx * dx + dy * dy);
                double fresnel = (128. + 127. * std::pow(1 - nv, 5)) / 255.;
                double t = std::clamp((-dy * nv + 0.15) / 0.27, 0., 1.);
                reference += 0.12 * fresnel * t * t * (3 - 2 * t);
            }
        reference /= w * h;
        for (int j = 0; j < 8; ++j) {
            render(7, 1, !j, true);
            mean += average() / 8;
            auto p = static_cast<u32*>(readback.ptr);
            require(p[w * h + 3] == w * h, "incomplete mirror work queue");
            for (u32 i = 0; i < w * h; ++i)
                peak = std::max(peak, red(p[i]));
        }
        std::cout << "mirror GI mean=" << mean << " reference=" << reference << " peak=" << peak << "\n";
        require(std::abs(mean - reference) < 0.025 * reference && peak <= 0.125f, "glossy path energy");
        auto saved = restir.sampleGlossy;
        restir.sampleGlossy = true;
        render(7, 1, false, true);
        require(static_cast<u32*>(readback.ptr)[w * h + 3] == w * h, "sampled mirror lost rays");
        f.begin();
        clear(*primaryMaterial, {74.f / 255, 0, 1, 0});
        f.submit();
        double full = 0, sampled = 0;
        u32 rays = 0;
        constexpr u32 n = 20;
        for (u32 j = 0; j < n; ++j) {
            // Trace identical local and reused candidates for both estimators.
            auto previous = restir.previous;
            restir.sampleGlossy = false;
            render(7, 1, j == 0, true);
            full += average();
            require(static_cast<u32*>(readback.ptr)[w * h + 3] == w * h, "incomplete transition queue");
            --restir.pass;
            --camera.frame;
            restir.previous = previous;
            restir.sampleGlossy = true;
            render(7, 1, j == 0, true);
            sampled += average();
            rays += static_cast<u32*>(readback.ptr)[w * h + 3];
        }
        restir.sampleGlossy = saved;
        double fraction = double(rays) / (n * w * h);
        std::cout << "transition specular mean=" << sampled / n << " reference=" << full / n
                  << " ray fraction=" << fraction << "\n";
        require(fraction > .68 && fraction < .74 && full > 0 && std::abs(full - sampled) < .02 * full,
                "sampled gloss energy or ray count");
        f.begin();
        clear(*primaryMaterial, {128.f / 255, 0, 0, 0});
        f.submit();
    }
    float average(u32 x0 = 0, u32 x1 = w) {
        double sum = 0;
        auto* p = static_cast<u32*>(readback.ptr);
        for (u32 y = 0; y < h; ++y)
            for (u32 x = x0; x < x1; ++x)
                sum += red(p[y * w + x]);
        return float(sum / ((x1 - x0) * h));
    }
};
} // namespace

namespace {
// Deterministic solid-angle quadrature across a plane lit only by a
// constant upper hemisphere. Compute in double precision independently
// of the reservoir, packing, and direction sampler.
double skyReference(bool thin = false) {
    constexpr double pi = 3.141592653589793, a = 128. / 255.;
    constexpr int grid = 12, polar = 48, azimuth = 128;
    double sum = 0, transmitted = 0;
    for (int it = 0; it < polar; ++it) {
        double nl = (it + 0.5) / polar, r = std::sqrt(1. - nl * nl);
        for (int ip = 0; ip < azimuth; ++ip) {
            double phi = 2 * pi * (ip + 0.5) / azimuth, x = r * std::cos(phi), y = r * std::sin(phi);
            double t = std::clamp((y + 0.15) / 0.27, 0., 1.);
            double light = 0.12 * t * t * (3 - 2 * t);
            if (thin)
                transmitted += light * nl * a * 0.43;
            for (int j = 0; j < grid; ++j)
                for (int i = 0; i < grid; ++i) {
                    double vx = 2. * (i + 0.5) / grid - 1, vy = 2. * (j + 0.5) / grid - 1;
                    double nv = 1. / std::sqrt(vx * vx + vy * vy + 1);
                    double factor = (1.5 + (vx * x + vy * y + nl) * nv) * a - 1;
                    sum += light * nl * a * (1 + factor * std::pow(1 - nv, 5)) *
                           (1 + factor * std::pow(1 - nl, 5));
                }
        }
    }
    return 2 * (sum * ((1 - a) + a / 1.51) / (grid * grid) + transmitted) / (polar * azimuth);
}
// Time the camera acceleration structures independently from shading and
// reconstruction. Each sequence starts with a full build, keeps animated
// leaves in a separate structure, then adds more opaque and masked draws.
void benchmarkGeometry(SceneTest& scene, u32 rounds) {
    auto& geo = scene.geo;
    auto& f = scene.f;
    auto& d = f.d;
    auto& trace = d.trace;
    auto& c = f.c;
    auto& r = c.raster;
    constexpr u32 unit = 2048, opaque = 128 * unit, masked = 640 * unit, moving = 16 * unit;
    constexpr u32 opaqueMax = opaque + 16 * unit, maskedMax = masked + 32 * unit + moving;
    require(geo.ordered && geo.maxTriangles >= opaqueMax && geo.maxCutouts >= maskedMax &&
                geo.maxTransient >= maskedMax - masked && geo.maxNewOpaque >= opaqueMax - opaque,
            "geometry benchmark requires separate streams at default capacity");
    require(d.props.limits.timestampComputeAndGraphics, "geometry benchmark timestamps");
    const VkDeviceSize bytes = 48ull * (opaqueMax + maskedMax);
    GpuBuffer input{d}, vertices{d};
    require(input.create(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true) &&
                vertices.create(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT),
            "benchmark vertex buffers");
    auto points = static_cast<Vec*>(input.ptr);
    for (u32 j = 0; j < opaqueMax + maskedMax; ++j) {
        float x = float(j % 512) * .1f - 25.6f;
        float y = float((j / 512) % 512) * .1f - 25.6f;
        float z = 2.f + float(j / (512 * 512)) * 1.1f + float((j * 51749u) >> 24) * .004f;
        points[3 * j] = {x, y, .1f, z};
        points[3 * j + 1] = {x + .09f, y, .1f, z + .02f};
        points[3 * j + 2] = {x, y + .09f, .1f, z};
    }
    f.begin();
    VkBufferCopy initial{0, 0, bytes};
    vkCmdCopyBuffer(c.handle, input.buffer, vertices.buffer, 1, &initial);
    barrier(d, c.handle, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    f.submit();
    VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = 2;
    require(d.vk.CreateQueryPool(d.handle, &info, nullptr, &trace.frameQueries) == VK_SUCCESS, "build timer");
    trace.detail = true;
    trace.sampling = true;
    r.light = scene.v.lighting.buffer;
    r.camera = scene.v.camera.buffer;
    geo.layout.changeLimit = 125;
    // Keep the topology fixed across a run. In the split layout each frame
    // rebuilds the entire opaque range separately, including the first one.
    if (geo.splitOpaque)
        require(geo.maxNewOpaque >= opaqueMax, "insufficient space for split opaque benchmark");
    std::cout << "geometry layout=" << (geo.splitOpaque ? "split" : "mixed") << '\n';
    std::vector<double> elapsed[2][2];
    u32 commands[2][2]{};
    for (u32 step = 0; step < 2 * (rounds + 1); ++step) {
        u32 batched = (step ^ (step >> 1)) & 1;
        geo.batchBuilds = batched;
        for (u32 j = 0; j < 8; ++j) {
            trace.nextQuery = 0;
            c.stats = {};
            r.textures = std::make_shared<TextureBatch>();
            r.triangles = opaque + 2 * j * unit;
            r.cutoutTriangles = masked + 4 * j * unit + moving;
            r.draws = (r.triangles + r.cutoutTriangles) / unit;
            for (u32 k = 0; k < 2; ++k) {
                u32 count = k ? r.cutoutTriangles : r.triangles;
                for (u32 i = 0; i < count; i += unit) {
                    u32 first = (k ? geo.maxTriangles : 0) + i;
                    r.textures->input[k].push_back(
                        {first, unit, unit, unit * 3, i, 0, i + 1, k && i >= count - moving});
                    r.textures->track(first, unit, k, k ? 1 : 0);
                }
            }
            if (!j)
                geo.age = 180;
            f.begin();
            d.vk.CmdFillBuffer(c.handle, geo.scratch.buffer, 0, geo.clipOffset(), 0);
            VkBufferCopy spans[] = {
                {0, geo.clipOffset(), r.triangles * 48ull},
                {opaqueMax * 48ull, geo.clipOffset() + geo.maxTriangles * 48ull, r.cutoutTriangles * 48ull}};
            vkCmdCopyBuffer(c.handle, vertices.buffer, geo.scratch.buffer, 2, spans);
            geo.build(c);
            f.submit();
            u32 newOpaque = geo.splitOpaque ? r.triangles : 2 * j * unit;
            require((j ? c.stats.refits : c.stats.rebuilds) == 1 && geo.transientTriangles == moving &&
                        c.stats.enteredOpaque == newOpaque && c.stats.entered == newOpaque + 4 * j * unit &&
                        !c.stats.missed,
                    "benchmark geometry topology");
            u64 ticks[2]{};
            require(trace.nextQuery == 2 &&
                        d.vk.GetQueryPoolResults(d.handle, trace.frameQueries, 0, 2, sizeof(ticks), ticks,
                                                 sizeof(u64), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                        ticks[1] > ticks[0],
                    "geometry timing readback");
            if (step >= 2) {
                elapsed[batched][!!j].push_back(double(ticks[1] - ticks[0]) * d.props.limits.timestampPeriod *
                                                1e-6);
                commands[batched][!!j] += geo.bottomCommands;
            }
        }
    }
    trace.sampling = false;
    d.vk.DestroyQueryPool(d.handle, trace.frameQueries, nullptr);
    trace.frameQueries = {};
    for (u32 b = 0; b < 2; ++b)
        for (u32 r = 0; r < 2; ++r) {
            auto& times = elapsed[b][r];
            std::sort(times.begin(), times.end());
            std::cout << "geometry sample batched=" << b << " refit=" << r << " count=" << times.size()
                      << " commands=" << double(commands[b][r]) / times.size()
                      << " median=" << times[times.size() / 2] << " p90=" << times[times.size() * 9 / 10]
                      << " ms\n";
        }
    require(!errors, "geometry validation errors");
}

void checkResolve(SceneTest& scene) {
    auto& light = scene.restir;
    require(&light.resolveKernel(8, 0) == &light.resolveFull, "missing tiled resolve");
    scene.cell[1] = 2;
    auto previous = light.previous;
    scene.render(8);
    auto pixels = static_cast<const u32*>(scene.readback.ptr);
    auto direct = static_cast<const u32*>(scene.reservoir.ptr);
    std::vector<u32> first(pixels, pixels + w * h);
    std::vector<u32> ids(direct, direct + 4 * w * h);
    require(scene.average() > 0, "empty full lighting result");
    --light.pass;
    --scene.camera.frame;
    light.previous = previous;
    Kernel saved{scene.d};
    std::swap(saved.pipeline, light.resolveFull.pipeline);
    scene.render(8);
    std::swap(saved.pipeline, light.resolveFull.pipeline);
    require(std::equal(first.begin(), first.end(), pixels),
            "specialized lighting differs from dynamic mode 8");
    require(std::equal(ids.begin(), ids.end(), direct), "specialized resolve changed DI reservoirs");
    std::cout << "lighting resolve matches dynamic at " << light.strideX << "x" << light.strideY
              << " stride on " << w << "x" << h << "\n";
}

double reference(int count) {
    // Integrate all delta lights on the unoccluded plane in double precision.
    constexpr double pi = 3.141592653589793;
    constexpr double a = 128. / 255.;
    double result = 0;
    for (int y = 0; y < int(h); y++)
        for (int x = 0; x < int(w); x++) {
            double px = 8 * (x + 0.5) / w - 4, py = 4 - 8 * (y + 0.5) / h;
            double cameraDistance = std::sqrt(px * px + py * py + 16);
            double nv = 4 / cameraDistance;
            for (int i = 0; i <= count; i++) {
                double dx = i ? (i - 1) - px : 0, dy = i ? -py : 0, dz = i ? -2 : -1;
                double d2 = dx * dx + dy * dy + dz * dz;
                double d = std::sqrt(d2);
                double nl = -dz / d;
                double vl = -(px * dx + py * dy + 4 * dz) / (cameraDistance * d);
                double factor = (1.5 + vl) * a - 1;
                double reflectance = a / pi * ((1 - a) + a / 1.51) * (1 + factor * std::pow(1 - nv, 5)) *
                                     (1 + factor * std::pow(1 - nl, 5));
                double power =
                    i ? (i == 1 ? 32. : 90.) * std::pow(1 - std::pow(d2 / 100, 2), 2) / (4 * pi * d2) : 2;
                result += power * nl * reflectance;
            }
        }
    return result / (w * h);
}
} // namespace
int main() try {
    checkRRPresets();
    checkDeviceFailures();
    checkPacing();
    checkClusterReplay();
    checkTriangleOrder();
    checkWindInputs();
    checkWindOrder();
    checkVisibilityBudget();
    checkPlacements();
    checkMeshEviction();
    checkTransformUploads();
    checkMaterialReuse();
    checkDepthCoverage();
    checkEarlyCamera();
    checkPassSelection();
    checkWindLayout();
    {
        Fixture fixture;
        if (!fixture.open())
            return 77;
        int frames = std::clamp(envInt("BG3PT_BENCHMARK"), 0, 96);
        if (frames) {
            w = 2560;
            h = 1440;
        }
        if (!frames && !envInt("BG3PT_BENCHMARK_GEOMETRY") && !envInt("BG3PT_TEST_LAYER") &&
            envInt("BG3PT_SPECIALIZE_RESOLVE", 1)) {
            // Several complete 64x256 blocks and partial groups on both
            // axes. Check the lit pixels and all DI reservoir words.
            auto oldWidth = w, oldHeight = h;
            w = 197;
            h = 531;
            {
                SceneTest tiled(fixture);
                tiled.init();
                tiled.plane(4, 100);
                tiled.restir.candidates = 4;
                tiled.restir.spatial = 1;
                checkResolve(tiled);
                tiled.checkSourceDomain();
                // Neither the 2x2 nor the 3x3 pilot grid fills the last job tile.
                tiled.plane(2, 100, false, 4);
                tiled.checkPilots();
                // The reflection queue holds 13,076 paths. Its last tile
                // has four entries and overflow still finishes in place.
                tiled.checkReflections(tiled.restir.pass);
            }
            w = oldWidth;
            h = oldHeight;
        }
        SceneTest scene(fixture);
        if (int rounds = std::clamp(envInt("BG3PT_BENCHMARK_GEOMETRY"), 0, 24)) {
            scene.init(512 * 1024);
            benchmarkGeometry(scene, rounds);
            return 0;
        }
        scene.init();
        scene.clusterInputs();
        if (frames) {
            scene.benchmark(frames);
            return 0;
        }
        scene.refitQuality();
        scene.stageQueries();
        scene.plane(4, 100);
        if (envInt("BG3PT_SPECIALIZE_RESOLVE", 1)) {
            // Replay full lighting through the fallback with the same
            // random sequence, empty history and receiver geometry.
            auto& light = scene.restir;
            require(light.resolveFull.pipeline && light.resolve.pipeline &&
                        light.resolveFull.pipeline != light.resolve.pipeline,
                    "lighting resolve pipelines");
            auto budget = light.candidates, neighbors = light.spatial;
            light.candidates = 4;
            light.spatial = 1;
            require(&light.resolveKernel(8, 0) == &light.resolveFull &&
                        &light.resolveKernel(6, 0) == &light.resolve &&
                        &light.resolveKernel(8, 1024) == &light.resolve,
                    "lighting resolve selection");
            require(light.resolveTiles3 == (light.strideX == 3 && light.strideY == 3),
                    "wrong lighting tile specialization");
            if (light.resolveTiles3) {
                light.strideY = 2;
                require(&light.resolveKernel(8, 0) == &light.resolve, "ignored live GI stride Y");
                light.strideY = 3;
                light.strideX = 1;
                require(&light.resolveKernel(8, 0) == &light.resolve, "ignored live GI stride X");
                light.strideX = 3;
            }
            light.spatial = 0;
            require(&light.resolveKernel(8, 0) == &light.resolve, "ignored spatial budget");
            light.spatial = 1;
            light.candidates = 2;
            require(&light.resolveKernel(8, 0) == &light.resolve, "ignored local budget");
            light.candidates = 4;
            checkResolve(scene);
            light.candidates = budget;
            light.spatial = neighbors;
        }
        for (int i : {0, 1, 2}) {
            scene.cell[1] = i;
            scene.render(6, 8);
            double actual = scene.average(), expected = reference(i);
            std::cout << "DI, " << i << (i == 1 ? " local light, " : " local lights, ") << "mean red "
                      << actual << " reference " << expected << "\n";
            require(std::abs(actual - expected) < expected * 0.02,
                    "direct estimate differs from exact solution");
            const auto* history = static_cast<u32*>(scene.reservoir.ptr);
            if (i == 2 && scene.restir.candidates >= 2) {
                for (u32 j = 0; j < w * h; ++j)
                    require(history[4 * j + 1] == 0 && history[4 * j] >> 24 == 1,
                            "full emitter enumeration carried temporal weight");
            }
            if (i == 1) {
                for (u32 j = 0; j < w * h; ++j)
                    require(history[4 * j + 1] == 0, "singleton proposal escaped its cell");
                scene.cell[1] = 2;
                scene.render(6, 1, false);
                require(scene.restir.permitHistory && (history[0] >> 24) == 1 &&
                            std::abs(scene.average() - reference(2)) < .02 * reference(2),
                        "new light inherited a single-emitter estimate");
            }
        }
        auto budget = scene.restir.candidates;
        scene.restir.candidates = 1;
        scene.render(6, 1, false);
        auto* partial = static_cast<u32*>(scene.reservoir.ptr);
        require((partial[0] >> 24) == 1, "new proposal inherited a fully sampled cell");
        scene.render(6, 8, false);
        require((partial[0] >> 24) > 1 && std::abs(scene.average() - reference(2)) < .02 * reference(2),
                "temporal samples not reused for a partial proposal");
        scene.temporal();
        scene.sparseDirect();
        scene.restir.candidates = budget;
        scene.render(14, 2, false);
        require(scene.average() == 0, "transport-off surface radiance");
        scene.menuLightScene();
        scene.resize();
        scene.emitterScene();
        scene.fogScene();
        if (scene.geo.textures.enabled)
            scene.meterScene();
        scene.cloudScene();
        scene.linkedLightScene();
        scene.world[1] = {1e7f, 1e7f, 1e7f, 0};
        scene.plane(1, 100);
        double localReference = reference(2) - reference(0);
        // Use independent chains to measure the mean. Spatial resampling
        // correlates nearby pixels within a single frame.
        for (u32 candidates : {1u, 4u}) {
            scene.restir.candidates = candidates;
            double sum = 0, squared = 0;
            constexpr int trials = 16;
            for (int j = 0; j < trials; ++j) {
                scene.render(6, 8);
                double red = scene.average();
                sum += red;
                squared += red * red;
            }
            double mean = sum / trials, variance = std::max(0., squared / trials - mean * mean);
            std::cout << "roof and local lights=" << mean << " sigma " << std::sqrt(variance)
                      << " candidates " << candidates << " reference " << localReference << "\n";
            require(std::abs(mean - localReference) < 0.02 * localReference,
                    "solar occlusion displaced local light");
        }
        scene.world[1] = {2, 2, 2, 0};
        scene.cell[1] = 0;
        scene.rigidScene();
        scene.terrainScene();
        scene.panelCorners();
        scene.blockerScene();
        scene.plane(3, 0);
        scene.render(6);
        float left = scene.average(0, w / 2), right = scene.average(w / 2, w);
        std::cout << "occluder left=" << left << " right=" << right << "\n";
        require(left < 0.003f && fullyLit(right), "shadow visibility");
        if (scene.geo.maxCutouts) {
            scene.plane(4, 100, true);
            scene.render(6);
            const auto* pixels = static_cast<u32*>(scene.readback.ptr);
            float center = red(pixels[w * h / 2 + w / 2]);
            float outside = red(pixels[w * h / 2]);
            std::cout << "cutout center=" << center << " unknown=" << outside << "\n";
            require(fullyLit(center) && outside == 0, "cutout coverage");
            if (scene.geo.textures.enabled) {
                scene.textureScene();
                scene.animatedCutout();
                scene.proceduralScene();
                scene.foliageScene();
            }
        }
        scene.plane(4, 100);
        scene.render(7, 5);
        auto sky = scene.average();
        double expectedSky = skyReference();
        std::cout << "GI escape to sky=" << sky << " reference " << expectedSky << "\n";
        require(std::abs(sky - expectedSky) < 0.065 * expectedSky, "sky radiance");
        *scene.exposure = 0.125f;
        scene.render(7, 1, false);
        require(std::abs(8 * scene.average() - expectedSky) < 0.075 * expectedSky, "sky exposure in history");
        *scene.exposure = 1;
        // A thin receiver needs light from the opposite hemisphere too.
        // Leave the actual quad in the TLAS to catch self-intersection
        // from offsetting a transmitted ray towards the front face.
        for (int kind : {4, 0}) {
            fixture.begin();
            scene.clear(*scene.primaryMaterial, {128.f / 255, 0, 0, float(kind) / 255});
            fixture.submit();
            scene.render(7, 6);
            double result = scene.average(), target = skyReference(kind != 0);
            std::cout << "transmittance GI class=" << kind << " mean=" << result << " reference=" << target
                      << "\n";
            require(std::abs(result - target) < 0.07 * target, "thin receiver indirect light");
        }
        if (scene.geo.textures.enabled)
            scene.sheetScene(expectedSky, skyReference(true));
        scene.fiberScene();
        scene.skySlats(expectedSky);
        scene.stripeScene();
        scene.mirrorScene();
        // Camera sees a surface whose normal faces -Z. Put a second plane in
        // that hemisphere and light its +Z side. The primary has no direct sun.
        scene.world[10] = {};
        scene.render(7, 1, false);
        require(scene.average() == 0, "sky removal left indirect energy");
        scene.world[0][2] = 1;
        scene.world[1] = {8, 8, 8, 0};
        scene.plane(2, 100);
        scene.render(6);
        require(scene.average() == 0, "unlit primary must have no direct light");
        scene.render(7, 6);
        float bounce = scene.average();
        std::cout << "GI finite bounce=" << bounce << "\n";
        require(bounce > 0.08f && bounce < 1.6f, "indirect bounce");
        // A sunlit secondary wall fills the view from the receiver. Its
        // light competes with a sky proposal, but that sky is occluded.
        // Rejecting the sky must preserve the wall's mean contribution.
        scene.restir.multiBounce = false;
        auto wall = [&](float sky) {
            scene.world[10] = {sky, sky, sky, 1};
            scene.render(7, 6);
            double mean = 0;
            for (int j = 0; j < 24; ++j) {
                scene.render(7, 1, false);
                mean += scene.average() / 24;
            }
            return mean;
        };
        auto blackSky = wall(0), brightSky = wall(2);
        std::cout << "wall bounce with black and occluded sky=" << blackSky << "/" << brightSky << "\n";
        require(blackSky > .08 && std::abs(blackSky - brightSky) < .06 * blackSky,
                "occluded sky changed the finite bounce");
        scene.world[10] = {};
        scene.restir.multiBounce = true;
        scene.world[1] = {0, 0, 0, 0};
        scene.render(7, 1, false);
        require(scene.average() == 0, "sun removal left indirect energy");
        scene.render(8, 3);
        require(scene.average() == 0, "residual lighting after reset");
        scene.world[10] = {0.5f, 0.5f, 0.5f, 1};
        scene.restir.multiBounce = false;
        scene.render(7, 4);
        require(scene.average() < 0.01, "blocked sky leaked through the secondary plane");
        scene.restir.multiBounce = true;
        scene.render(7, 4);
        std::cout << "second diffuse bounce to sky=" << scene.average() << "\n";
        require(scene.average() > 0.012 && scene.average() < 0.3, "secondary escape");
        scene.world[10] = {};
        scene.indirectSpot();
        // An emissive sheet almost coplanar with the first surface, within
        // the depth and projection tolerances used for material matching.
        scene.plane(3.96f, 100);
        fixture.begin();
        scene.clear(scene.g.emission, {2, 0, 0, 1});
        fixture.submit();
        scene.g.emissionValid = true;
        scene.render(7, 4);
        std::cout << "emissive sheet=" << scene.average() << "\n";
        require(scene.average() > 0.75f && scene.average() < 1.25f, "bounce from emissive material");
        scene.g.emissionValid = false;
        scene.render(8, 3);
        require(scene.average() == 0, "residual emission after reset");
        if (envInt("BG3PT_PROBE")) {
            scene.plane(4, 100);
            scene.world[0] = {0, 0, -1, 0};
            scene.cell[1] = 2;
            fixture.c.trace = 731;
            scene.world[1] = {1, 2, 3, 0};
            scene.render(8);
            fixture.c.trace = 0;
            auto& probe = fixture.d.trace.probe;
            require(probe && fixture.d.vk.GetEventStatus(fixture.d.handle, probe->done) == VK_EVENT_SET,
                    "diagnostic readback completion");
            auto data = static_cast<Vec*>(probe->samples.ptr);
            require(data[0] == Vec{1, 2, 3, 1} && std::abs(data[516][2] - 4) < 0.001f,
                    "diagnostic readback contents");
            auto checkTargets = [&](int mode) {
                constexpr u32 lanes = 64 * 36;
                auto p = static_cast<Vec*>(probe->samples.ptr);
                require(p[3][0] == mode && p[3][1] == w && p[3][2] == h, "probe extent");
                auto counts = p[516 + 128 + lanes * 8];
                require(counts[0] >= 1 && counts[1] >= counts[2] && counts[2] >= counts[3] &&
                            counts[0] + counts[1] == scene.geo.pool.instances.size(),
                        "active instance counts");
                float peak = 0, n = 0;
                u32 paths = 0;
                for (u32 j = 0; j < lanes; ++j) {
                    auto b = p[516 + 128 + lanes * 8 + 1 + j];
                    require(b[0] >= 0 && b[0] <= 4 && std::isfinite(b[1]) && b[1] >= 0 && b[2] >= 0 &&
                                b[2] <= 350.01f,
                            "invalid material probe");
                    paths += b[0] > 0;
                    auto cell = p[516 + 128 + lanes * 11 + 1 + j];
                    require(cell[0] == 2 && cell[1] >= 0 && cell[1] <= 2 && cell[2] == (mode == 14 ? 0 : 1) &&
                                cell[3] == 0,
                            "direct cell and history probe");
                    constexpr u32 blockers = 516 + 128 + 1 + lanes * 25 + 12;
                    auto lamp = p[blockers + j], local = p[516 + lanes * 6 + 128 + j];
                    float lost = std::max(0.f, local[0] - local[2]);
                    require(lamp[1] >= 0 && lamp[1] <= lost + .001f && lamp[2] >= 0 &&
                                std::abs(lamp[3]) <= 1.001f,
                            "strongest local occluder");
                    for (auto value : p[blockers + lanes + j])
                        require(value >= 0 && value <= lost + .001f, "visibility segment recovery");
                    float last = 0;
                    for (auto value : p[blockers + lanes * 2 + j]) {
                        require(value >= last && value <= lost + .001f, "cutout visibility recovery");
                        last = value;
                    }
                    auto result = p[516 + 128 + lanes * 7 + j];
                    peak = std::max({peak, result[0], result[1]});
                    n += result[3];
                    require(!result[2], "non-finite lighting targets");
                }
                require(paths > lanes / 2, "too few material rays");
                require(n == w * h && (mode == 14 ? peak == 0 : peak > 0.1f), "full-frame energy check");
                std::cout << "linear lighting mode=" << mode << " pixels=" << n << " peak=" << peak << "\n";
            };
            checkTargets(8);
            auto compareTransport = [&](int mode) {
                probe->flush(0);
                fixture.c.trace = 800 + mode;
                scene.render(mode);
                fixture.c.trace = 0;
                require(fixture.d.vk.GetEventStatus(fixture.d.handle, probe->done) == VK_EVENT_SET,
                        "transport readback completion");
                constexpr u32 lanes = 64 * 36;
                auto p = static_cast<Vec*>(probe->samples.ptr) + 516 + 128 + lanes * 12 + 1;
                double di{}, live{}, reference{}, sky{};
                for (u32 j = 0; j < lanes; ++j) {
                    require(p[3 * lanes + j][3] == 32, "transport path count");
                    auto records = static_cast<Vec*>(probe->samples.ptr);
                    auto maxima = records[516 + 128 + 7 * lanes + j];
                    auto location = p[6 * lanes + j];
                    for (u32 k = 0; k < 2; ++k) {
                        if (!maxima[k])
                            continue;
                        u32 x = u32(location[2 * k]), y = u32(location[2 * k + 1]);
                        require(x < w && y < h && (y % 36) * 64 + x % 64 == j, "bright pixel coordinate");
                        auto parts = p[(7 + k * 3) * lanes + j];
                        require(std::abs(parts[0] + parts[1] + parts[2] - maxima[k]) < 0.0001f,
                                "peak channel decomposition");
                        require(mode != 7 || parts[0] == 0, "direct contribution to indirect peak");
                    }
                    di += p[j][0];
                    live += p[j][1] + p[j][2];
                    sky += p[lanes + j][0] + p[lanes + j][2];
                    for (auto v : p[lanes + j])
                        reference += v;
                }
                std::cout << "transport mode=" << mode << " direct=" << di / lanes << " GI=" << live / lanes
                          << " reference=" << reference / lanes << "\n";
                require(mode == 7 ? di == 0 : di > 0.1 * lanes, "direct decomposition");
                require(sky > 0.02 * lanes && std::abs(live - (mode == 6 ? 0 : reference)) <
                                                  (mode == 6 ? 0.005 * lanes : reference * 0.1),
                        "indirect decomposition");
            };
            scene.world[10] = {.5f, .5f, .5f, 1};
            for (int mode : {6, 7, 8})
                compareTransport(mode);
            probe->flush(0);
            fixture.c.trace = 732;
            scene.render(14, 1, false);
            fixture.c.trace = 0;
            checkTargets(14);
            std::cout << "sparse emitter and blocker probes passed\n";
        }
    }
    require(!errors, "validation errors");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
