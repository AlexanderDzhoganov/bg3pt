#include "render.hpp"
#include <cstdarg>
#include <fstream>
#include <numeric>
#include <sstream>
#include <thread>
namespace pt {
namespace {
std::string fmt(const char* format, ...) {
    char buf[640];
    va_list list;
    va_start(list, format);
    std::vsnprintf(buf, sizeof(buf), format, list);
    va_end(list);
    return buf;
}
std::string imageInfo(const Device& d, VkImageView view) {
    auto v = lookup(d.views, view);
    if (!v)
        return "missing";
    auto m = lookup(d.images, v->image);
    if (!m)
        return fmt("%llu:external", id(v->image));
    return fmt("%llu:i%llu:%ux%ux%u:f%d:u%x:m%u:a%x", id(v->image), id(m->serial), m->size.width,
               m->size.height, m->size.depth, v->format, m->usage, v->range.baseMipLevel,
               v->range.aspectMask);
}
} // namespace
void Trace::shader(const std::shared_ptr<Shader>& s) {
    if (!s || s->code.empty())
        return;
    std::lock_guard lock(mutex);
    if (written.size() >= 2048 || !written.insert(s->hash).second)
        return;
    std::ofstream out(dataDir() / "spv" / fmt("%016llx.spv", id(s->hash)), std::ios::binary);
    out.write((char*)s->code.data(), s->code.size() * 4);
}
void Trace::descriptors(Device& d, const BoundSets& bound, std::string& out, bool buffers) {
    for (u32 j = 0; j < bound.slots.size(); j++) {
        const auto* set = lookup(d.sets, bound.slots[j].handle);
        if (!set)
            continue;
        for (auto& [b, x] : set->bindings) {
            if (x.type != VK_DESCRIPTOR_TYPE_SAMPLER && x.image.imageView) {
                out += fmt(" %u.%u[%d]=%s:L%d", j, b, x.type, imageInfo(d, x.image.imageView).c_str(),
                           x.image.imageLayout);
            }
            if (buffers && x.buffer.buffer) {
                auto info = bound.read(d, j, b).buffer;
                auto buf = lookup(d.buffers, info.buffer);
                out += fmt(" %u.%u[%d]=b%llu+%llu/%llu:u%x", j, b, x.type, buf ? id(buf->serial) : 0,
                           id(info.offset), id(info.range), buf ? buf->usage : 0);
                if (info.range <= 2048 && envInt("BG3PT_CAPTURE_UNIFORMS")) {
                    if (auto p = d.mapped(info, info.range)) {
                        auto name = fmt("%016llx", id(hashBytes(p, info.range)));
                        out += ":cb" + name;
                        std::ofstream(dataDir() / "cb" / (name + ".bin"), std::ios::binary)
                            .write((const char*)p, info.range);
                    }
                }
            }
        }
    }
}

void Trace::begin(Device& d, Command& c, std::string name, std::string detail) {
    Event e{~0u, std::move(name), std::move(detail)};
    if (queries && c.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && c.trace == capture.load() &&
        used.load() < limit) {
        auto slot = used.fetch_add(2);
        if (slot + 1 < limit) {
            e.query = slot;
            d.vk.CmdResetQueryPool(c.handle, queries, slot, 2);
            d.vk.CmdWriteTimestamp(c.handle, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, slot);
        }
    }
    c.events.push_back(std::move(e));
}
void Trace::end(Device& d, Command& c) {
    if (c.events.empty())
        return;
    auto q = c.events.back().query;
    if (q != ~0u)
        d.vk.CmdWriteTimestamp(c.handle, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, q + 1);
}
void Trace::pass(Device& d, Command& c) {
    std::string desc;
    {
        std::shared_lock lock(d.mutex);
        auto fb = lookup(d.framebuffers, c.framebuffer);
        auto rp = lookup(d.passes, c.pass);
        if (fb) {
            desc = fmt("%ux%u", fb->width, fb->height);
            for (size_t j = 0; j < fb->attachments.size(); j++) {
                desc += " " + imageInfo(d, fb->attachments[j]);
                if (rp && j < rp->attachments.size()) {
                    auto& a = rp->attachments[j];
                    desc += fmt(":l%d:s%d:L%d>%d", a.loadOp, a.storeOp, a.initialLayout, a.finalLayout);
                }
            }
        }
    }
    begin(d, c, c.raster.aoPass ? "elide-ao" : c.raster.elide ? "elide-shadow" : "pass", std::move(desc));
}
void Trace::draw(Device& d, Command& c, const char* op, u32 count, u32 instances, int offset,
                 u32 firstInstance) {
    if (c.events.empty())
        c.events.push_back({~0u, "secondary", {}});
    auto& e = c.events.back();
    ++e.draws;
    std::shared_lock lock(d.mutex);
    auto p = lookup(d.pipelines, c.graphics);
    if (!p)
        return;
    shader(p->vs);
    shader(p->fs);
    auto vb = lookup(d.buffers, c.vertices[0]);
    auto ib = lookup(d.buffers, c.indices);
    e.detail += fmt("\n  %s %u %u %d vs=%016llx fs=%016llx vb=%llu+%llu ib=%llu+%llu", op, count, instances,
                    offset, id(p->vertex()), id(p->fragment()), vb ? id(vb->serial) : 0,
                    id(c.vertexOffsets[0]), ib ? id(ib->serial) : 0, id(c.indexOffset));
    if (c.raster.capture) {
        auto& r = c.raster;
        e.detail += fmt(" geom=%s ends=%u:%u mask=%u ",
                        r.transparent ? "empty"
                        : r.windBase  ? "wind"
                        : r.recording ? "stream"
                                      : "rigid",
                        r.triangles, r.cutoutTriangles, r.masked);
        auto start = e.detail.size();
        e.detail += fmt("uv=%u tile=%u", r.hasUV || r.extraUV, r.tile);
        if (r.cameraFade)
            e.detail += " camera_fade=1";
        if (r.windBase)
            e.detail += fmt(" wind_base=%u wind_update=%u", r.windBase, u32(r.recording));
        if (!r.windBase && !r.recording && !r.transparent && r.rigid && !r.rigid->entries.empty() &&
            r.rigid->entries.back().shape.unlitBlack)
            e.detail += " unlit=1";
        if (r.recording && r.textures && !r.textures->pending.empty()) {
            auto& job = r.textures->pending.back();
            if (job.ordinal == r.draws) {
                job.event = c.events.size();
                job.text = start;
                job.length = e.detail.size() - start;
            }
        }
    }
    if (identify(p->fragment()) == Program::GodRaysCombine)
        e.detail += c.raster.forwardBound ? " scene=copy" : " scene=stock";
    if (identify(p->fragment()) == Program::Sky)
        e.detail += c.raster.forwardBound ? " sky=bg3pt" : " sky=stock";
    if (p->fs && p->fs->forward)
        e.detail += c.raster.forwardBound ? " forward=restir" : " forward=stock";
    bool animated =
        c.raster.particles || p->vertex() == 0xeff2f50caedd3dedull || p->vertex() == 0x2a21a9359886d102ull;
    const bool procedural = p->vertex() == 0x553ecc702c11316eull || p->vertex() == 0x659fd4a55ca25708ull;
    if (animated || c.raster.stone == 3 || procedural) {
        e.detail += fmt(" firstInstance=%u", firstInstance);
        for (u32 i = 1; i <= 4; ++i)
            if (auto stream = lookup(d.buffers, c.vertices[i]))
                e.detail += fmt(" vb%u=%llu+%llu", i, id(stream->serial), id(c.vertexOffsets[i]));
        auto& a = p->color;
        if (a.format && a.binding < c.vertices.size()) {
            e.detail +=
                fmt(" color=%u+%u/%u:f%u:i%u", a.binding, a.offset, a.stride, u32(a.format), u32(a.rate));
            u32 start = a.rate == VK_VERTEX_INPUT_RATE_INSTANCE ? firstInstance : std::max(offset, 0);
            for (u32 j = 0; j < std::min(16u, a.rate == VK_VERTEX_INPUT_RATE_INSTANCE ? instances : count);
                 ++j) {
                auto pos = c.vertexOffsets[a.binding] + a.offset + VkDeviceSize(j + start) * a.stride;
                auto bytes = d.mapped({c.vertices[a.binding], pos, 4}, 4);
                if (!bytes)
                    break;
                u32 packed{};
                std::memcpy(&packed, bytes, 4);
                e.detail += fmt(":%08x", packed);
            }
        }
    }
    if (c.raster.capture && p->vertexLayout.wind) {
        auto& l = p->vertexLayout;
        auto src = c.vertices[l.matrices];
        auto first = c.vertexOffsets[l.matrices] + l.matrixOffset + u64(firstInstance) * l.matrixStride;
        if (auto buf = lookup(d.buffers, src)) {
            auto data = d.mapped({src, first, 48}, 48);
            e.detail += fmt(" wind=b%llu+%llu/%u firstInstance=%u mapped=%d", id(buf->serial), id(first),
                            l.matrixStride, firstInstance, int(data != nullptr));
            if (data) {
                float at[3]{};
                for (u32 j = 0; j < 3; j++)
                    std::memcpy(&at[j], data + 16 * j + 12, 4);
                e.detail += fmt(" first-pos=%.4f,%.4f,%.4f", at[0], at[1], at[2]);
            }
        }
    }
    if (c.raster.capture && p->vertex() == 0x487f8519d5bacc24ull) {
        auto set = lookup(d.sets, c.gfxSets.slots[2].handle);
        auto info = c.gfxSets.read(d, 1, 4).buffer;
        auto layers = d.mapped(info, 112);
        e.detail += fmt(" terrain-array=%u:%u mapped=%d", set && set->layout ? set->layout->materialCount : 0,
                        set ? u32(set->materials.size()) : 0, int(layers != nullptr));
        if (set && set->layout) {
            u32 live = 0;
            for (auto& i : set->materials)
                if (auto v = lookup(d.views, i.imageView);
                    v && v->type == VK_IMAGE_VIEW_TYPE_2D && lookup(d.images, v->image))
                    ++live;
            auto view = lookup(d.views, c.gfxSets.read(d, 1, 2).image.imageView);
            e.detail += fmt(" stages=%x live=%u weights=%u:%u dyn=%u", set->layout->materialStages, live,
                            view ? view->type : 0, view ? view->range.layerCount : 0,
                            u32(set->layout->dynamics.size()));
        }
        if (layers) {
            float ids[4];
            std::memcpy(ids, layers, sizeof(ids));
            e.detail += fmt(" textures=%.0f,%.0f,%.0f,%.0f", ids[0], ids[1], ids[2], ids[3]);
        }
    }
    if (e.draws <= 4 || animated || c.raster.stone == 3 || procedural ||
        p->fragment() == 0xaae364e8f41422e6ull || p->fragment() == 0x454a1df1330e60c8ull ||
        p->vertex() == 0x487f8519d5bacc24ull || p->fragment() == 0x2e8f39e446dc6f34ull ||
        p->fragment() == 0x03e4a5a417d5d429ull || p->vertex() == 0x3d5ace3c83edef98ull ||
        p->vertex() == 0x26011c7954402b19ull || c.raster.foliage ||
        c.raster.alphaSource != Command::AlphaSource::None)
        descriptors(d, c.gfxSets, e.detail, true);
}
void Trace::dispatch(Device& d, Command& c, const char* name, u32 x, u32 y, u32 z) {
    std::string desc;
    {
        std::shared_lock lock(d.mutex);
        auto p = lookup(d.pipelines, c.compute);
        desc = fmt("%u,%u,%u cs=%016llx", x, y, z, p ? id(p->compute()) : 0);
        if (p)
            shader(p->cs);
        descriptors(d, c.csSets, desc, true);
    }
    begin(d, c, name, std::move(desc));
}
void FrameCounts::add(const FrameCounts& c) {
    replacements += c.replacements;
    emitterLists += c.emitterLists;
    volume += c.volume;
    cloud += c.cloud;
    aerial += c.aerial;
    lateCloud += c.lateCloud;
    volumeHistory += c.volumeHistory;
    rrReset += c.rrReset;
    rrEarly += c.rrEarly;
    rrPrevious += c.rrPrevious;
    forward += c.forward;
    skips += c.skips;
    missed += c.missed;
    missingMasks += c.missingMasks;
    recoveredMasks += c.recoveredMasks;
    displacements += c.displacements;
    cameraTriangles += c.cameraTriangles;
    opaqueTriangles += c.opaqueTriangles;
    maskedTriangles += c.maskedTriangles;
    overflowTriangles += c.overflowTriangles;
    viewJobs += c.viewJobs;
    casterJobs += c.casterJobs;
    viewBuildTris += c.viewBuildTris;
    casterBuildTris += c.casterBuildTris;
    terrainBuildTris += c.terrainBuildTris;
    casterDeclined += c.casterDeclined;
    if (c.rebuildCause != RebuildCause::None)
        rebuildCause = c.rebuildCause;
    moved += c.moved;
    distant += c.distant;
    activated += c.activated;
    retired += c.retired;
    transientTriangles += c.transientTriangles;
    entered += c.entered;
    hidden += c.hidden;
    enteredOpaque += c.enteredOpaque;
    rr += c.rr;
    sr += c.sr;
    stock += c.stock;
    rebuilds += c.rebuilds;
    refits += c.refits;
    for (u32 j = 0; j < gpuPassCount; ++j)
        if (c.gpuQuery[j])
            gpuQuery[j] = c.gpuQuery[j];
    if (c.replacements)
        mode = c.mode;
    if (c.rr) {
        width = c.width;
        height = c.height;
        outWidth = c.outWidth;
        outHeight = c.outHeight;
        quality = c.quality;
    }
}
void Trace::stamp(Device& d, Command& c, GpuPass pass, bool begin) {
    if (!frameQueries || c.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
        return;
    auto& query = c.stats.gpuQuery[u32(pass)];
    if (begin) {
        auto slot = nextQuery.fetch_add(2);
        if (slot >= queryCapacity()) {
            query = 0;
            return;
        }
        d.vk.CmdResetQueryPool(c.handle, frameQueries, slot, 2);
        query = slot + 1;
    }
    if (query)
        d.vk.CmdWriteTimestamp(c.handle, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, frameQueries,
                               query - u32(begin));
}
void Trace::measure(Device& d, Clock::time_point now) {
    const auto frame = d.frame.load();
    if (drainAfter) {
        if (frame >= drainAfter) {
            writeTimings(d);
            drainAfter = 0;
        }
        return;
    }
    if (!sampling.load()) {
        if (frame % 16 != 0 || start)
            return;
        auto path = dataDir() / "benchmark";
        std::error_code ec;
        if (!fs::is_regular_file(path, ec))
            return;
        unsigned duration = 60;
        std::ifstream in(path);
        if (!(in >> duration))
            duration = 60;
        in.close();
        if (!fs::remove(path, ec))
            return;
        seconds = std::clamp(duration, 1u, 180u);
        samples.clear();
        samples.reserve(seconds * 180);
        if (!frameQueries && d.props.limits.timestampComputeAndGraphics && envInt("BG3PT_TIMESTAMPS", 1)) {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = queryCapacity();
            if (d.vk.CreateQueryPool(d.handle, &info, nullptr, &frameQueries) != VK_SUCCESS)
                frameQueries = {};
        }
        nextQuery = 0;
        measureStart = now;
        submitTime = presentTime = 0;
        {
            std::lock_guard lock(mutex);
            submitted = {};
            sampling = true;
        }
        log("recording present intervals for %u seconds", seconds);
        return;
    }
    auto us = std::chrono::duration_cast<std::chrono::microseconds>(now - measureStart).count();
    bool finish = us >= seconds * 1000000ll || samples.size() >= maxFrames - 1;
    {
        std::lock_guard lock(mutex);
        auto& sample = samples.emplace_back(Sample{frame, u64(us), submitted, 0, 0});
        if (detail) {
            sample.submitTime = submitTime.exchange(0);
            sample.presentTime = presentTime.exchange(0);
        }
        if (d.renderer) {
            sample.limit = d.renderer->pacer.activeRate;
            sample.waitUs = d.renderer->pacer.waitUs;
        }
        submitted = {};
        if (finish)
            sampling = false;
    }
    // Give outstanding frames time to retire. Never wait for the queue
    // while sampling. The host timestamps include every real present.
    if (finish)
        drainAfter = frame + 8;
}
void Trace::writeTimings(Device& d) {
    struct Result {
        u64 value, available;
    };
    u32 count = std::min(nextQuery.load(), queryCapacity());
    std::vector<Result> results(count);
    if (frameQueries && count) {
        auto rc = d.vk.GetQueryPoolResults(d.handle, frameQueries, 0, count, results.size() * sizeof(Result),
                                           results.data(), sizeof(Result),
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (rc != VK_SUCCESS && rc != VK_NOT_READY)
            results.clear();
    }
    auto us = samples.empty() ? 0 : samples.back().us;
    const auto period = d.props.limits.timestampPeriod;
    const auto path = dataDir() / "timings.tmp";
    std::ofstream out(path);

    out << "frame\tus\tmode\tlighting\tclusters_skipped\temitter_lists\tvolume\tforward\tmissed_draws\t"
           "stock_programs\trr\tsr\tinput_w\tinput_h\toutput_w\toutput_h\tquality\tcloud\tgpu_end_ns\tngx_"
           "ns\tlimit_fps\tpace_us\trebuilds\trefits\tmissing_masks\tdisplacements\ttransient_triangles"
           "\tentered_triangles\thidden_triangles\tentered_opaque\trecovered_masks"
           "\tcamera_triangles\trebuild_cause\tmoved\tdistant\tactivated\tretired"
           "\topaque_triangles\tmasked_triangles\toverflow_triangles"
           "\tview_jobs\tcaster_jobs\tview_build_tris\tcaster_build_tris\tterrain_build_tris\tcaster_"
           "declined\taerial\tlate_cloud\tvolume_history\trr_reset";
    if (detail) {
        constexpr std::string_view stages[] = {"geometry", "gi",  "resolve", "refine",
                                               "volume",   "sky", "aerial",  "emitters"};
        static_assert(std::size(stages) + 1 == gpuPassCount);
        for (auto name : stages)
            out << '\t' << name << "_ns";
        out << "\tsubmit_time_ns\tlast_present_ns";
        for (auto name : stages)
            out << '\t' << name << "_begin_ns";
    }
    out << "\trr_early\trr_previous\n";
    for (auto& row : samples) {
        auto& c = row.counts;
        u64 end = 0;
        std::array<u64, gpuPassCount> starts{};
        auto duration = [&](u32 stage) -> u64 {
            auto i = c.gpuQuery[stage];
            if (!i || i >= results.size() || !results[i].available || !results[i - 1].available ||
                results[i].value <= results[i - 1].value)
                return 0;
            if (stage == u32(GpuPass::Ngx))
                end = u64(double(results[i].value) * period);
            else
                starts[stage] = u64(double(results[i - 1].value) * period);
            return u64(double(results[i].value - results[i - 1].value) * period);
        };
        auto elapsed = duration(u32(GpuPass::Ngx));
        out << row.present << '\t' << row.us << '\t' << c.mode << '\t' << c.replacements << '\t' << c.skips
            << '\t' << c.emitterLists << '\t' << c.volume << '\t' << c.forward << '\t' << c.missed << '\t'
            << c.stock << '\t' << c.rr << '\t' << c.sr << '\t' << c.width << '\t' << c.height << '\t'
            << c.outWidth << '\t' << c.outHeight << '\t' << c.quality << '\t' << c.cloud << '\t' << end
            << '\t' << elapsed << '\t' << row.limit << '\t' << row.waitUs << '\t' << c.rebuilds << '\t'
            << c.refits << '\t' << c.missingMasks << '\t' << c.displacements << '\t' << c.transientTriangles
            << '\t' << c.entered << '\t' << c.hidden << '\t' << c.enteredOpaque << '\t' << c.recoveredMasks
            << '\t' << c.cameraTriangles << '\t' << u32(c.rebuildCause) << '\t' << c.moved << '\t'
            << c.distant << '\t' << c.activated << '\t' << c.retired << '\t' << c.opaqueTriangles << '\t'
            << c.maskedTriangles << '\t' << c.overflowTriangles << '\t' << c.viewJobs << '\t' << c.casterJobs
            << '\t' << c.viewBuildTris << '\t' << c.casterBuildTris << '\t' << c.terrainBuildTris << '\t'
            << c.casterDeclined << '\t' << c.aerial << '\t' << c.lateCloud << '\t' << c.volumeHistory << '\t'
            << c.rrReset;
        if (detail) {
            for (u32 stage = 1; stage < gpuPassCount; ++stage)
                out << '\t' << duration(stage);
            out << '\t' << row.submitTime << '\t' << row.presentTime;
            for (u32 stage = 1; stage < gpuPassCount; ++stage)
                out << '\t' << starts[stage];
        }
        out << '\t' << c.rrEarly << '\t' << c.rrPrevious << '\n';
    }
    out.close();
    std::error_code ec;
    if (out)
        fs::rename(path, dataDir() / "timings.tsv", ec);
    log("timing complete frames=%u elapsed_ms=%.3f write=%d", u32(samples.size()), us / 1000.,
        int(bool(out) && !ec));
    samples.clear();
}
void Trace::submit(Device& d, VkQueue q, u32 count, const VkCommandBuffer* cmds) {
    if (sampling.load()) {
        FrameCounts counts;
        for (u32 j = 0; j < count; ++j)
            counts.add(d.cmd(cmds[j]).stats);
        std::lock_guard lock(mutex);
        submitted.add(counts);
    }
    if (!capture.load())
        return;
    std::ostringstream s;
    for (u32 j = 0; j < count; j++) {
        auto& c = d.cmd(cmds[j]);
        if (c.trace == 0)
            continue;
        s << "submit " << id(q) << " cmd " << id(c.handle) << " frame " << d.frame.load()
          << " stock=" << c.stats.stock << " missed=" << c.stats.missed
          << " missing_masks=" << c.stats.missingMasks << " rr=" << c.stats.rr << " sr=" << c.stats.sr
          << " replaced=" << c.stats.replacements << " skipped=" << c.stats.skips << "\n";
        for (auto& e : c.events)
            s << e.query << " " << e.name << " " << e.draws << " " << e.detail << "\n";
    }
    std::lock_guard guard(mutex);
    std::ofstream(dataDir() / "trace.txt", std::ios::app) << s.str();
}

void Trace::present(Device& d) {
    const auto now = Clock::now();
    if (!fogSeries.load())
        measure(d, now);
    if (d.lastPresent != Clock::time_point{}) {
        auto ms = std::chrono::duration<double, std::milli>(now - d.lastPresent).count();
        d.intervals.push_back(ms);
        if (d.intervals.size() == 240) {
            auto& v = d.intervals;
            auto mean = std::accumulate(v.begin(), v.end(), 0.) / v.size();
            std::sort(v.begin(), v.end());
            log("presents=%llu fps=%.2f mean=%.3f ms median=%.3f p99=%.3f max=%.3f", id(d.frame.load()),
                1000. / mean, mean, v[120], v[237], v.back());
            v.clear();
        }
    }
    d.lastPresent = now;
    const auto frame = d.frame.load();
    if (capture.load() && frame >= start + 1)
        capture.store(0);
    // The audited image was queued by the previous present. Keep the
    // next one out of the compositor while the test runner reads it.
    if (start && frame == start + 2 && detail) {
        auto path = dataDir() / "capture-hold";
        std::error_code ec;
        if (fs::is_regular_file(path, ec)) {
            const auto deadline = Clock::now() + std::chrono::seconds(6);
            log("capture holding frame=%llu", id(start));
            while (fs::is_regular_file(path, ec) && Clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::milliseconds(8));
            log("capture %s frame=%llu", fs::is_regular_file(path, ec) ? "expired" : "released", id(start));
        }
    }
    if (start && frame == start + 8) {
        auto count = std::min(limit, used.load()) - first;
        if (queries && count) {
            struct Value {
                u64 ticks, available;
            };
            std::vector<Value> v(count);
            auto rc = d.vk.GetQueryPoolResults(
                d.handle, queries, first, count, v.size() * sizeof(Value), v.data(), sizeof(Value),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
            std::ofstream out(dataDir() / "timestamps.tsv");
            out << "id\tstart\tend\tus\n";
            for (u32 j = 0; j + 1 < count; j += 2)
                if (v[j].available && v[j + 1].available)
                    out << j + first << '\t' << v[j].ticks << '\t' << v[j + 1].ticks << '\t'
                        << double(v[j + 1].ticks - v[j].ticks) * d.props.limits.timestampPeriod * 1e-3
                        << '\n';
            log("timestamp results=%d count=%u", rc, count);
        }
        {
            std::lock_guard guard(mutex);
            if (probe)
                probe->flush(start);
        }
        log("capture complete frame=%llu", id(start));
        start = 0;
    }
    if (fogSeries.load()) {
        std::lock_guard guard(mutex);
        if (probe->finishSeries(frame))
            fogSeries.store(false);
        return;
    }
    if (!start && !sampling.load() && !drainAfter && frame % 8 == 0) {
        std::error_code ec;
        if (detail && d.renderer && envInt("BG3PT_PROBE") &&
            fs::is_regular_file(dataDir() / "fog-series", ec) && fs::remove(dataDir() / "fog-series", ec)) {
            std::lock_guard guard(mutex);
            if (!probe) {
                auto candidate = std::make_shared<LightingProbe>(d);
                if (candidate->init())
                    probe = candidate;
            }
            if (probe && probe->beginSeries(frame, d.renderer->mode.load()))
                fogSeries.store(true);
            else
                log("fog series unavailable");
            return;
        }
        if (!fs::remove(dataDir() / "capture", ec))
            return;
        if (!queries && d.props.limits.timestampComputeAndGraphics && envInt("BG3PT_TIMESTAMPS", 1)) {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = limit;
            if (d.vk.CreateQueryPool(d.handle, &info, nullptr, &queries) != VK_SUCCESS)
                queries = nullptr;
        }
        fs::create_directories(dataDir() / "spv", ec);
        fs::create_directories(dataDir() / "cb", ec);
        std::ofstream(dataDir() / "trace.txt") << "frame " << frame << "\n";
        first = std::min(limit, used.load());
        start = frame;
        capture.store(frame);
        log("capture begin frame=%llu", id(frame));
    }
}
} // namespace pt
