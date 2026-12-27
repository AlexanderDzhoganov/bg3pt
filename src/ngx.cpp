#include "ngx.hpp"
#include "render.hpp"
#include <cstdlib>

#ifndef _WIN32
#include <algorithm>
#include <dlfcn.h>
#include <filesystem>
#endif

namespace pt::ngx {
#ifndef _WIN32
Api& api() {
    static Api a = [] {
        Api out;
#define NGX(field, symbol)                                                                                   \
    out.field = reinterpret_cast<decltype(out.field)>(dlsym(RTLD_NEXT, "NVSDK_NGX_VULKAN_" #symbol))
        NGX(create, CreateFeature);
        NGX(evaluate, EvaluateFeature_C);
        NGX(allocate, AllocateParameters);
        NGX(destroy, DestroyParameters);
        NGX(release, ReleaseFeature);
        NGX(capabilities, GetCapabilityParameters);
#undef NGX
        return out;
    }();
    return a;
}
#endif
namespace {
#define VALUE(name, type)                                                                                    \
    extern "C" void ptSet##name(Params*, const char*, type);                                                 \
    extern "C" Result ptGet##name(const Params*, const char*, type*);                                        \
    void set(Params* p, const char* key, type value) {                                                       \
        ptSet##name(p, key, value);                                                                          \
    }                                                                                                        \
    Result read(const Params* p, const char* key, type* value) {                                             \
        return ptGet##name(p, key, value);                                                                   \
    }
VALUE(Float, float)
VALUE(Int, int)
VALUE(UInt, unsigned int)
VALUE(Pointer, void*)
#undef VALUE
extern "C" void ptReset(Params*);
template <class T> T get(const Params* p, const char* key, T fallback = {}) {
    T value = fallback;
    if (!p || NVSDK_NGX_FAILED(read(p, key, &value)))
        return fallback;
    return value;
}
auto imageOf(const Params* p, const char* key) {
    auto r = static_cast<NVSDK_NGX_Resource_VK*>(get<void*>(p, key));
    return r ? r->Resource.ImageViewInfo : NVSDK_NGX_ImageViewInfo_VK{};
}
auto resource(const GpuImage& image) {
    NVSDK_NGX_Resource_VK out{};
    out.Type = NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW;
    out.Resource.ImageViewInfo = {image.view,   image.image,      {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                  image.format, image.size.width, image.size.height};
    return out;
}
constexpr auto missing = NVSDK_NGX_Result_FAIL_FeatureNotFound;

// Keep the device selection of CreateFeature1 across deferred creation,
// even when a different worker records the evaluation.
Result createOn(VkDevice device, VkCommandBuffer cb, NVSDK_NGX_Feature f, Params* p, Handle** out) {
    auto& a = api();
    if (device && a.create1)
        return a.create1(device, cb, f, p, out);
    return a.create ? a.create(cb, f, p, out) : missing;
}

struct Feature {
    std::weak_ptr<Renderer> owner;
    VkDevice explicitDevice{};
    u64 generation = 0;
    Params* params{};
    Handle* rr{};
    u32 width{}, height{}, targetW{}, targetH{};
    int quality{}, flags{};
    RRRequest preset{};
    u64 calls{}, last{}, skipped{};
    int previousMode = -1;
    Clock::time_point time{};
    void close() {
        if (rr) {
            log("releasing RR after %llu evaluations (%llu SR fallbacks)", id(calls), id(skipped));
            api().release(rr);
            rr = nullptr;
        }
        if (params) {
            api().destroy(params);
            params = nullptr;
        }
    }
    // Copy the creation parameters before the host reuses its SR block.
    // This stage must not record any commands in BG3's upload buffer.
    bool prepare(const Params* p) {
        auto& a = api();
        if (!a.allocate || !a.destroy || !a.evaluate || !a.release)
            return false;
        width = get<u32>(p, NVSDK_NGX_Parameter_Width);
        height = get<u32>(p, NVSDK_NGX_Parameter_Height);
        targetW = get<u32>(p, NVSDK_NGX_Parameter_OutWidth);
        targetH = get<u32>(p, NVSDK_NGX_Parameter_OutHeight);
        if (!width || !height || !targetW || !targetH)
            return false;
        if (a.capabilities) {
            Params* cap = nullptr;
            auto rc = a.capabilities(&cap);
            if (NVSDK_NGX_SUCCEED(rc) && cap) {
                int available = get<int>(cap, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, -1);
                int init = get<int>(cap, NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult, -1);
                log("NGX RR capabilities available=%d init=0x%x", available, init);
                a.destroy(cap);
            } else
                log("NGX capabilities returned 0x%x", rc);
        }
        Params* block = nullptr;
        auto rc = a.allocate(&block);
        if (NVSDK_NGX_FAILED(rc) || !block) {
            log("RR parameters failed 0x%x", rc);
            return false;
        }
        params = block;
        // BG3's DLAA path requests a full-resolution input and output
        // but still passes its SR Quality enum. Tell RR about native AA
        // explicitly so it selects the model and user hint for DLAA.
        const bool native = width == targetW && height == targetH;
        quality = native ? int(NVSDK_NGX_PerfQuality_Value_DLAA)
                         : get<int>(p, NVSDK_NGX_Parameter_PerfQualityValue,
                                    int(NVSDK_NGX_PerfQuality_Value_MaxQuality));
        // SR's sharpening bit was retired. Keep the hardware depth, motion
        // vector, scene-referred colour and exposure conventions of the game.
        flags = get<int>(p, NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags) & ~(1 << 5);
        set(params, NVSDK_NGX_Parameter_CreationNodeMask, 1u);
        set(params, NVSDK_NGX_Parameter_VisibilityNodeMask, 1u);
        set(params, NVSDK_NGX_Parameter_Width, width);
        set(params, NVSDK_NGX_Parameter_Height, height);
        set(params, NVSDK_NGX_Parameter_OutWidth, targetW);
        set(params, NVSDK_NGX_Parameter_OutHeight, targetH);
        set(params, NVSDK_NGX_Parameter_PerfQualityValue, quality);
        set(params, NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags, flags);
        set(params, NVSDK_NGX_Parameter_DLSS_Enable_Output_Subrects, 0);
        set(params, NVSDK_NGX_Parameter_DLSS_Denoise_Mode, int(NVSDK_NGX_DLSS_Denoise_Mode_DLUnified));
        set(params, NVSDK_NGX_Parameter_DLSS_Roughness_Mode, u32(NVSDK_NGX_DLSS_Roughness_Mode_Packed));
        set(params, NVSDK_NGX_Parameter_Use_HW_Depth, u32(NVSDK_NGX_DLSS_Depth_Type_HW));
        preset = rrRequest(std::getenv("BG3PT_RR_PRESET"));
        if (!preset.valid)
            log("Unsupported BG3PT_RR_PRESET, requesting F. Valid RR options are 0, D, E or F.");
        if (auto key = rrHint(quality))
            set(params, key, u32(preset.value));
        else
            preset = {NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default, "unset"};
        return true;
    }
    void activate(Renderer& r, VkCommandBuffer cb) {
        if (!params || rr)
            return;
        // SR creation can use a transfer-only queue. RR creation records
        // shader barriers, so append it to the first successful SR dispatch.
        // Leave the engine renderer active until that dispatch is recorded.
        auto rc = createOn(explicitDevice, cb, NVSDK_NGX_Feature_RayReconstruction, params, &rr);
        log("NGX RR creation 0x%x %ux%u -> %ux%u quality=%d flags=0x%x requested=%s(%u)", rc, width, height,
            targetW, targetH, quality, flags, preset.name, u32(preset.value));
        if (NVSDK_NGX_FAILED(rc) || !rr) {
            rr = nullptr;
            close();
            log("RR unavailable, keeping the engine renderer");
            return;
        }
        generation = r.resolution(width, height, true, targetW, targetH, generation);
    }
    bool run(Renderer& r, VkCommandBuffer cb, const Params* p, bool tracing, Result& result) {
        auto frame = r.d.frame.load() + 1;
        auto& a = api();
        if (!rr || !r.useRR || !r.mode.load() || r.failed.load())
            return false;
        std::shared_ptr<Targets> active;
        Guides* g;
        CameraSnapshot camera;
        bool early = false, cut = false;
        {
            std::lock_guard guard(r.guideMutex);
            active = r.active;
            if (!active || generation != r.generation)
                return false;
            g = &active->guides;
            camera = active->camera;
            r.d.cmd(cb).retain(active);
            if (!g->initialized || !camera.frame || camera.frame + 1 < frame || g->width != width ||
                g->height != height)
                return false;
            if (camera.frame < frame && r.earlyCamera.get(frame, camera)) {
                early = true;
                cut = camera.since(active->camera).cut;
            }
        }
        auto src = imageOf(p, NVSDK_NGX_Parameter_Color);
        auto dst = imageOf(p, NVSDK_NGX_Parameter_Output);
        auto z = imageOf(p, NVSDK_NGX_Parameter_Depth);
        auto v = imageOf(p, NVSDK_NGX_Parameter_MotionVectors);
        if (!src.Image || !dst.Image || !z.Image || !v.Image || src.Width != width || src.Height != height ||
            dst.Width != targetW || dst.Height != targetH)
            return false;
        auto diffuse = resource(g->diffuse), specular = resource(g->specular), normal = resource(g->normal),
             distance = resource(g->distance);
        auto now = Clock::now();
        auto dt = calls ? std::chrono::duration<float, std::milli>(now - time).count() : 16.667f;
        time = now;
        auto mode = r.mode.load();
        auto hostReset = get<int>(p, NVSDK_NGX_Parameter_Reset);
        cut |= r.resetFrame.load() >= frame;
        int reset = !calls || frame != last + 1 || mode != previousMode || hostReset || cut;
        if (hostReset) {
            // The game can request a reset after the lighting work for this
            // frame has already been recorded. Drop reuse on the next one.
            std::lock_guard guard(r.guideMutex);
            active->restir.previous = {};
            active->restir.cloudFrame = 0;
        }
        ptReset(params);
        for (auto key : {NVSDK_NGX_Parameter_Color, NVSDK_NGX_Parameter_Output, NVSDK_NGX_Parameter_Depth,
                         NVSDK_NGX_Parameter_MotionVectors, NVSDK_NGX_Parameter_ExposureTexture})
            set(params, key, get<void*>(p, key));
        for (auto key : {NVSDK_NGX_Parameter_Jitter_Offset_X, NVSDK_NGX_Parameter_Jitter_Offset_Y,
                         NVSDK_NGX_Parameter_MV_Scale_X, NVSDK_NGX_Parameter_MV_Scale_Y})
            set(params, key, get<float>(p, key));
        set(params, NVSDK_NGX_Parameter_DLSS_Pre_Exposure,
            std::max(1e-6f, get<float>(p, NVSDK_NGX_Parameter_DLSS_Pre_Exposure, 1)));
        auto exposure = get<float>(p, NVSDK_NGX_Parameter_DLSS_Exposure_Scale, 1.f);
        set(params, NVSDK_NGX_Parameter_DLSS_Exposure_Scale, exposure > 0 ? exposure : 1);
        set(params, NVSDK_NGX_Parameter_FrameTimeDeltaInMsec, std::clamp(dt, 0.2f, 150.f));
        set(params, NVSDK_NGX_Parameter_Reset, reset);
        set(params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Width, width);
        set(params, NVSDK_NGX_Parameter_DLSS_Render_Subrect_Dimensions_Height, height);
        set(params, NVSDK_NGX_Parameter_DiffuseAlbedo, static_cast<void*>(&diffuse));
        set(params, NVSDK_NGX_Parameter_SpecularAlbedo, static_cast<void*>(&specular));
        set(params, NVSDK_NGX_Parameter_GBuffer_Normals, static_cast<void*>(&normal));
        set(params, NVSDK_NGX_Parameter_DLSSD_SpecularHitDistance, static_cast<void*>(&distance));
        set(params, NVSDK_NGX_Parameter_DLSS_WORLD_TO_VIEW_MATRIX, static_cast<void*>(camera.view));
        set(params, NVSDK_NGX_Parameter_DLSS_VIEW_TO_CLIP_MATRIX, static_cast<void*>(camera.projection));
        result = a.evaluate(cb, rr, params, nullptr);
        if (tracing || reset || calls % 600 == 0 || NVSDK_NGX_FAILED(result))
            log("NGX RR evaluate 0x%x frame=%llu matrices=%llu reset=%d evaluations=%llu SR fallbacks=%llu "
                "host=%d cut=%d gap=%d early=%d",
                result, id(frame - 1), id(camera.frame - 1), reset, id(calls + 1), id(skipped), hostReset,
                int(cut), int(frame != last + 1), int(early));
        if (NVSDK_NGX_FAILED(result)) {
            r.disable(generation);
            return false;
        }
        auto& stats = r.d.cmd(cb).stats;
        stats.rrReset += reset;
        stats.rrEarly += early;
        stats.rrPrevious += camera.frame < frame;
        ++calls;
        previousMode = mode;
        last = frame;
        return true;
    }
};
std::mutex featuresMutex;
Map<const Handle*, std::shared_ptr<Feature>> features;
std::shared_ptr<Feature> featureFor(const Handle* h) {
    std::lock_guard guard(featuresMutex);
    auto f = lookup(features, h);
    return f ? *f : nullptr;
}
} // namespace

Result create(VkCommandBuffer cb, NVSDK_NGX_Feature f, Params* p, Handle** h, VkDevice device) {
    auto rc = createOn(device, cb, f, p, h);
    auto w = get<u32>(p, "Width"), height = get<u32>(p, "Height");
    log("NGX create %d returned 0x%x %ux%u -> %ux%u quality=%d flags=0x%x", f, rc, w, height,
        get<u32>(p, "OutWidth"), get<u32>(p, "OutHeight"), get<int>(p, "PerfQualityValue"),
        get<int>(p, NVSDK_NGX_Parameter_DLSS_Feature_Create_Flags));
    if (f == NVSDK_NGX_Feature_SuperSampling && NVSDK_NGX_SUCCEED(rc) && h && *h) {
        auto& d = dev(cb);
        if (d.renderer) {
            auto& r = *d.renderer;
            auto entry = std::make_shared<Feature>();
            entry->explicitDevice = device;
            bool request = envInt("BG3PT_RR", 1);
            if (request && !entry->prepare(p))
                log("RR unavailable, keeping the engine renderer");
            entry->owner = d.renderer;
            entry->generation = request ? r.resolution(0, 0, false) : r.resolution(w, height, false);
            std::lock_guard guard(featuresMutex);
            features[*h] = entry;
        }
    }
    return rc;
}
Result release(Handle* h) {
    if (!api().release)
        return missing;
    if (auto entry = featureFor(h)) {
        {
            std::lock_guard guard(featuresMutex);
            features.erase(h);
        }
        if (auto r = entry->owner.lock())
            r->disable(entry->generation);
        entry->close();
    }
    return api().release(h);
}
Result evaluate(VkCommandBuffer cb, const Handle* h, const Params* p,
                PFN_NVSDK_NGX_ProgressCallback_C callback) {
    if (!api().evaluate)
        return missing;
    auto& d = dev(cb);
    auto& c = d.cmd(cb);
    if (c.trace || d.frame.load() % 600 == 0 || get<int>(p, "Reset")) {
        auto src = imageOf(p, "Color"), dst = imageOf(p, "Output"), z = imageOf(p, "Depth"),
             v = imageOf(p, "MotionVectors");
        log("NGX eval frame=%llu src=%llu %ux%u f%d out=%llu %ux%u f%d depth=%llu f%d motion=%llu f%d "
            "mvScale=%.2f,%.2f jitter=%.4f,%.4f pre=%.3f reset=%d",
            id(d.frame.load()), id(src.Image), src.Width, src.Height, src.Format, id(dst.Image), dst.Width,
            dst.Height, dst.Format, id(z.Image), z.Format, id(v.Image), v.Format, get<float>(p, "MV.Scale.X"),
            get<float>(p, "MV.Scale.Y"), get<float>(p, "Jitter.Offset.X"), get<float>(p, "Jitter.Offset.Y"),
            get<float>(p, "DLSS.Pre.Exposure"), get<int>(p, "Reset"));
    }
    auto trace = c.trace;
    if (trace)
        d.trace.begin(d, c, "NGX");
    c.trace = 0;
    bool measure = d.trace.sampling.load();
    if (measure)
        d.trace.stamp(d, c, GpuPass::Ngx, true);
    auto entry = featureFor(h);
    Result rc = missing;
    bool used = entry && d.renderer && entry->run(*d.renderer, cb, p, trace != 0, rc);
    if (used) {
        ++c.stats.rr;
        c.stats.width = entry->width;
        c.stats.height = entry->height;
        c.stats.outWidth = entry->targetW;
        c.stats.outHeight = entry->targetH;
        c.stats.quality = u32(entry->quality);
    } else {
        ++c.stats.sr;
        if (entry)
            ++entry->skipped;
        rc = api().evaluate(cb, h, p, callback);
        if (entry && d.renderer && NVSDK_NGX_SUCCEED(rc))
            entry->activate(*d.renderer, cb);
    }
    if (d.renderer)
        d.renderer->rrActive.store(used);
    if (measure)
        d.trace.stamp(d, c, GpuPass::Ngx, false);
    c.trace = trace;
    if (trace) {
        c.events.back().name = used ? "NGX-RR" : "NGX-SR";
        d.trace.end(d, c);
    }
    return rc;
}
} // namespace pt::ngx

#ifndef _WIN32
// Linux drivers without a built-in Ray Reconstruction library can use
// NVIDIA's release library from a separate, explicitly chosen directory.
// Keep BG3's NGX client, version, application ID and existing paths intact.
extern "C" PUBLIC NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_Init(
    unsigned long long app, const wchar_t* data, VkInstance instance, VkPhysicalDevice physical,
    VkDevice device, PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa,
    const NVSDK_NGX_FeatureCommonInfo* common, NVSDK_NGX_Version version) {
    auto init = reinterpret_cast<decltype(&NVSDK_NGX_VULKAN_Init)>(dlsym(RTLD_NEXT, "NVSDK_NGX_VULKAN_Init"));
    if (!init)
        return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    // NGX derives a default search directory from the module that calls
    // Init. After interposition that module is the layer. Restore the
    // executable's own directory even when no extra RR path is configured.
    auto directory = std::getenv("BG3PT_NGX_DIR");
    NVSDK_NGX_FeatureCommonInfo extra{};
    std::wstring executableDir, featureDir;
    std::vector<const wchar_t*> paths;
    if (version <= NVSDK_NGX_Version_API) {
        try {
            // PathListInfo predates InternalData and LoggingInfo. Do not
            // read fields that an older NGX caller did not provide.
            if (common) {
                extra.PathListInfo = common->PathListInfo;
                if (unsigned(version) >= 0x13)
                    extra.InternalData = common->InternalData;
                if (unsigned(version) >= 0x14)
                    extra.LoggingInfo = common->LoggingInfo;
            }
            auto [list, count] = extra.PathListInfo;
            if ((!count || list) && count < 4096) {
                if (count)
                    paths.assign(list, list + count);
                auto append = [&](const std::filesystem::path& path, std::wstring& storage) {
                    if (!path.is_absolute())
                        return;
                    static_assert(sizeof(wchar_t) == 4);
                    auto chars = path.u32string();
                    storage.assign(chars.begin(), chars.end());
                    for (auto entry : paths)
                        if (entry && storage == entry)
                            return;
                    paths.push_back(storage.c_str());
                };
                std::error_code ec;
                auto binary = std::filesystem::read_symlink("/proc/self/exe", ec);
                if (!ec)
                    append(binary.parent_path(), executableDir);
                if (directory && *directory)
                    append(directory, featureDir);
                // The bundled SR library normally wins. A user who supplies
                // both modules can explicitly prefer that directory instead.
                const bool first = !featureDir.empty() && pt::envInt("BG3PT_NGX_FIRST") == 1;
                if (first) {
                    auto selected = std::find_if(paths.begin(), paths.end(), [&](const wchar_t* entry) {
                        return entry && featureDir == entry;
                    });
                    if (selected != paths.end())
                        std::rotate(paths.begin(), selected, selected + 1);
                }
                if (first || paths.size() != count) {
                    extra.PathListInfo = {paths.data(), unsigned(paths.size())};
                    common = &extra;
                }
                pt::log("NGX search paths app=%u executable=%u BG3PT_NGX_DIR=%u SDK=0x%x first=%u", count,
                        unsigned(!executableDir.empty()), unsigned(!featureDir.empty()), unsigned(version),
                        unsigned(first));
            }
        } catch (...) {
            pt::log("NGX could not prepare feature directories, retaining the original search paths");
        }
    }
    const auto rc = init(app, data, instance, physical, device, gipa, gdpa, common, version);
    if (NVSDK_NGX_FAILED(rc))
        pt::log("NGX init failed 0x%x", unsigned(rc));
    return rc;
}
// Report the features BG3 actually sees even if it drops DLAA before
// creating an SR handle. Leave the game's parameter block unmodified.
extern "C" PUBLIC NVSDK_NGX_Result NVSDK_CONV
NVSDK_NGX_VULKAN_GetCapabilityParameters(NVSDK_NGX_Parameter** out) {
    auto query = pt::ngx::api().capabilities;
    if (!query)
        return NVSDK_NGX_Result_FAIL_FeatureNotFound;
    auto rc = query(out);
    static std::atomic<bool> reported{};
    if (NVSDK_NGX_SUCCEED(rc) && out && *out && !reported.exchange(true)) {
        auto value = [&](const char* key) { return pt::ngx::get<int>(*out, key, -1); };
        pt::log("NGX app capabilities SR=%d init=0x%x RR=%d init=0x%x",
                value(NVSDK_NGX_Parameter_SuperSampling_Available),
                unsigned(value(NVSDK_NGX_Parameter_SuperSampling_FeatureInitResult)),
                value(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available),
                unsigned(value(NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult)));
    }
    return rc;
}
extern "C" PUBLIC NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_CreateFeature(VkCommandBuffer cb,
                                                                             NVSDK_NGX_Feature f,
                                                                             NVSDK_NGX_Parameter* p,
                                                                             NVSDK_NGX_Handle** out) {
    return pt::ngx::create(cb, f, p, out);
}
extern "C" PUBLIC NVSDK_NGX_Result NVSDK_CONV
NVSDK_NGX_VULKAN_EvaluateFeature_C(VkCommandBuffer cb, const NVSDK_NGX_Handle* h,
                                   const NVSDK_NGX_Parameter* p, PFN_NVSDK_NGX_ProgressCallback_C callback) {
    return pt::ngx::evaluate(cb, h, p, callback);
}
extern "C" PUBLIC NVSDK_NGX_Result NVSDK_CONV NVSDK_NGX_VULKAN_ReleaseFeature(NVSDK_NGX_Handle* h) {
    return pt::ngx::release(h);
}
#endif
