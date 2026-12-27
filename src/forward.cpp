#include "forward_cache.hpp"
#include "hooks.hpp"
#include "material.hpp"
#include "render.hpp"
#include <cstdlib>

namespace pt {
namespace {
const fs::path& cacheDirectory() {
    // The launcher selects a per-user state directory. Avoid the
    // shared temporary fallback used by manual layer-only launches.
    static const fs::path dir = [] {
#ifdef _WIN32
        auto root = _wgetenv(L"BG3PT_DATA");
#else
        auto root = std::getenv("BG3PT_DATA");
#endif
        if (!root || !*root || !envInt("BG3PT_FORWARD_CACHE", 1))
            return fs::path{};
        return dataDir() / "forward-cache";
    }();
    return dir;
}
constexpr std::array bindingTypes = {SSBO, Scene, SSBO, SSBO,      SSBO,
                                     SSBO, SSBO,  SSBO, ReadImage, VK_DESCRIPTOR_TYPE_SAMPLER};
}
ForwardLayout::~ForwardLayout() {
    if (layout)
        d.vk.DestroyPipelineLayout(d.handle, layout, nullptr);
}
ForwardVariant::~ForwardVariant() {
    if (emissionOnly)
        interface->d.vk.DestroyPipeline(interface->d.handle, emissionOnly, nullptr);
    if (pipeline)
        interface->d.vk.DestroyPipeline(interface->d.handle, pipeline, nullptr);
}
Forward::~Forward() {
    for (auto& [key, shader] : modules)
        if (shader.handle)
            d.vk.DestroyShaderModule(d.handle, shader.handle, nullptr);
    if (set)
        d.vk.DestroyDescriptorSetLayout(d.handle, set, nullptr);
}
std::shared_ptr<ForwardLayout> Forward::extend(const VkPipelineLayoutCreateInfo& ci) {
    if (!enabled || ci.pNext || ci.setLayoutCount < 3 ||
        ci.setLayoutCount >= d.props.limits.maxBoundDescriptorSets || !d.vk.CmdPushDescriptorSetKHR)
        return {};
    std::lock_guard lock(mutex);
    if (d.renderer->failed.load())
        return {};
    if (!set) {
        library = loadShader("forward");
        particle = loadShader("particle");
        std::string err;
        if (!validateForwardLibrary(library, err) ||
            !validateForwardLibrary(particle, err, ForwardKind::Particle)) {
            log("forward library unavailable, retaining the game renderer: %s", err.c_str());
            d.renderer->failed.store(true);
            return {};
        }
        std::array<VkDescriptorSetLayoutBinding, bindingTypes.size()> desc{};
        for (u32 j = 0; j < desc.size(); ++j)
            desc[j] = {j, bindingTypes[j], 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo x{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        x.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        x.bindingCount = desc.size();
        x.pBindings = desc.data();
        if (d.vk.CreateDescriptorSetLayout(d.handle, &x, nullptr, &set) != VK_SUCCESS) {
            set = nullptr;
            return {};
        }
        log("forward adapter ready, device allows %u sets", d.props.limits.maxBoundDescriptorSets);
    }
    auto ext = std::make_shared<ForwardLayout>(d);
    ext->index = ci.setLayoutCount;
    std::vector<VkDescriptorSetLayout> layouts(ci.pSetLayouts, ci.pSetLayouts + ci.setLayoutCount);
    layouts.push_back(set);
    VkPipelineLayoutCreateInfo extra = ci;
    extra.setLayoutCount++;
    extra.pSetLayouts = layouts.data();
    VkPipelineLayout layout{};
    if (d.vk.CreatePipelineLayout(d.handle, &extra, nullptr, &layout) != VK_SUCCESS)
        return {};
    ext->layout = layout;
    return ext;
}

VkResult VKAPI_CALL onCreatePipelineLayout(VkDevice h, const VkPipelineLayoutCreateInfo* info,
                                           const VkAllocationCallbacks* alloc, VkPipelineLayout* out) {
    auto& d = dev(h);
    auto rc = d.vk.CreatePipelineLayout(h, info, alloc, out);
    if (rc == VK_SUCCESS && d.renderer) {
        if (auto ext = d.renderer->forward.extend(*info)) {
            std::unique_lock lock(d.mutex);
            d.extended[*out] = std::move(ext);
        }
    }
    return rc;
}
void VKAPI_CALL onDestroyPipelineLayout(VkDevice h, VkPipelineLayout layout,
                                        const VkAllocationCallbacks* alloc) {
    auto& d = dev(h);
    if (d.renderer) {
        std::unique_lock lock(d.mutex);
        d.extended.erase(layout);
    }
    d.vk.DestroyPipelineLayout(h, layout, alloc);
}

std::shared_ptr<ForwardVariant> Forward::create(const VkGraphicsPipelineCreateInfo& ci,
                                                VkPipelineCache cache) {
    if (!enabled)
        return {};
    std::shared_ptr<Shader> material;
    std::shared_ptr<ForwardLayout> layout;
    u32 stage = 0;
    {
        std::shared_lock lock(d.mutex);
        for (; stage < ci.stageCount; ++stage)
            if (ci.pStages[stage].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
                break;
        if (stage == ci.stageCount)
            return {};
        auto s = lookup(d.shaders, ci.pStages[stage].module);
        if (s && (identify((*s)->hash) == Program::Sky || identify((*s)->hash) == Program::GodRaysCombine)) {
            Hash hash = (*s)->hash;
            lock.unlock();
            return createReplacement(ci, cache, stage, hash);
        }
        if (!s || !(*s)->forward)
            return {};
        material = *s;
        auto ext = lookup(d.extended, ci.layout);
        if (!ext) {
            log("forward shader %016llx has no free descriptor set", id(material->hash));
            return {};
        }
        layout = *ext;
    }
    // Pipeline creation can run on multiple game workers. Keep stable
    // map entries until device teardown, deduplicate identical modules
    // and let independent links proceed without blocking layout tracking.
    u64 key = material->hash ^ (u64(layout->index) * 0x9e3779b97f4a7c15ull);
    Module* cacheEntry;
    {
        std::lock_guard lock(mutex);
        cacheEntry = &modules.try_emplace(key).first->second;
    }
    std::call_once(cacheEntry->link, [&] {
        std::lock_guard compiler(compilers[key % compilers.size()]);
        std::string err;
        const auto& light = forwardKind(material->code) == ForwardKind::Particle ? particle : library;
        // A cache hit skips linking, optimization and the intermediate
        // validation. Check the final SPIR-V on both paths.
        auto create = [&](const std::vector<u32>& words) {
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = words.size() * 4;
            mi.pCode = words.data();
            VkShaderModule handle{};
            if (d.vk.CreateShaderModule(d.handle, &mi, nullptr, &handle) != VK_SUCCESS)
                return false;
            cacheEntry->handle = handle;
            return true;
        };
        ForwardCacheEntry saved(cacheDirectory(), material->code, light, layout->index);
        auto words = saved.read();
        if (!words.empty() && create(words)) {
            log("forward shader %016llx linked using set %u cache=1", id(material->hash), layout->index);
            return;
        }
        words = lightMaterial(material->code, light, layout->index, err);
        if (words.empty()) {
            if (envInt("BG3PT_CAPTURE_SHADERS")) {
                std::error_code ec;
                fs::create_directories(dataDir() / "spv", ec);
                d.trace.shader(material);
            }
            log("forward shader %016llx rejected: %s", id(material->hash), err.c_str());
            return;
        }
        if (!create(words))
            return;
        saved.write(words);
        log("forward shader %016llx linked using set %u cache=0", id(material->hash), layout->index);
    });
    VkShaderModule module = cacheEntry->handle;
    if (!module)
        return {};
    auto info = ci;
    std::vector<VkPipelineShaderStageCreateInfo> stages(ci.pStages, ci.pStages + ci.stageCount);
    stages[stage].module = module;
    info.pStages = stages.data();
    info.layout = layout->layout;
    info.flags &= ~VK_PIPELINE_CREATE_DERIVATIVE_BIT;
    info.basePipelineHandle = nullptr;
    info.basePipelineIndex = -1;
    auto variant = std::make_shared<ForwardVariant>();
    variant->interface = layout;
    auto rc = d.vk.CreateGraphicsPipelines(d.handle, cache, 1, &info, nullptr, &variant->pipeline);
    if (rc != VK_SUCCESS) {
        log("forward variant %016llx failed %d", id(material->hash), rc);
        return {};
    }
    return variant;
}
std::shared_ptr<ForwardVariant> Forward::createReplacement(const VkGraphicsPipelineCreateInfo& ci,
                                                           VkPipelineCache cache, u32 stage, Hash hash) {
    // Retain the game's vertex interface, descriptor layout and raster
    // state. The shaft composite always needs a clean scene colour, even
    // for the emission-only diagnostic. Only the sky has two variants.
    bool copy = identify(hash) == Program::GodRaysCombine;
    auto name = copy ? "scene_copy" : hash == 0x184fc24b42baae08ull ? "celestial" : "sky";
    auto words = loadShader(name);
    if (words.empty())
        return {};
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = 4 * words.size();
    mi.pCode = words.data();
    VkShaderModule module{};
    if (d.vk.CreateShaderModule(d.handle, &mi, nullptr, &module) != VK_SUCCESS)
        return {};
    auto variant = std::make_shared<ForwardVariant>();
    // The host layout is externally owned. Only hold the device reference.
    variant->interface = std::make_shared<ForwardLayout>(d);
    auto info = ci;
    std::vector<VkPipelineShaderStageCreateInfo> stages(ci.pStages, ci.pStages + ci.stageCount);
    info.pStages = stages.data();
    info.flags &= ~VK_PIPELINE_CREATE_DERIVATIVE_BIT;
    info.basePipelineHandle = nullptr;
    info.basePipelineIndex = -1;
    auto& pixel = stages[stage];
    pixel.module = module;
    pixel.pName = "main";
    VkSpecializationMapEntry entry{0, 0, sizeof(u32)};
    u32 emissionOnly = 0;
    VkSpecializationInfo spec{1, &entry, sizeof(u32), &emissionOnly};
    pixel.pSpecializationInfo = copy ? nullptr : &spec;
    for (; emissionOnly < (copy ? 1u : 2u); ++emissionOnly) {
        auto target = emissionOnly ? &variant->emissionOnly : &variant->pipeline;
        if (d.vk.CreateGraphicsPipelines(d.handle, cache, 1, &info, nullptr, target) != VK_SUCCESS) {
            variant.reset();
            break;
        }
    }
    d.vk.DestroyShaderModule(d.handle, module, nullptr);
    if (copy)
        canCopyScene.store(bool(variant));
    log("replacement shader %s %s", name, variant ? "ready" : "unavailable");
    return variant;
}
bool Forward::bind(Command& c, const Restir& r, const Geometry& g) {
    auto& v = *c.raster.forward;
    if (!r.pass || !g.ready.load() || r.width != c.raster.width || r.height != c.raster.height) {
        ++missed;
        return false;
    }
    std::array<Arg, bindingTypes.size()> inputs = {
        r.parameters,
        g.top,
        g.stream,
        r.history[0].direct,
        r.history[1].direct,
        r.history[0].indirect,
        r.history[1].indirect,
        g.textures.atlas,
        r.viewAir,
        VkDescriptorImageInfo{r.linearClamp, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED}};
    if (!c.raster.forwardBound)
        d.vk.CmdBindPipeline(c.handle, VK_PIPELINE_BIND_POINT_GRAPHICS, v.pipeline);
    pushDescriptors(d, c.handle, VK_PIPELINE_BIND_POINT_GRAPHICS, v.interface->layout, v.interface->index,
                    bindingTypes, inputs);
    ++draws;
    return true;
}
} // namespace pt
