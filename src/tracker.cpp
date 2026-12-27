#include "hooks.hpp"
#include "material.hpp"
#include "render.hpp"
#include "spirv.hpp"
#ifdef _WIN32
#include "ngx.hpp"
#endif
#include <utility>
namespace pt {
void Device::recordFailure(const char* operation, VkResult result) {
    auto expected = VK_SUCCESS;
    bool first = result == VK_ERROR_DEVICE_LOST
                     ? failure.exchange(result, std::memory_order_relaxed) != result
                     : failure.compare_exchange_strong(expected, result, std::memory_order_relaxed);
    if (first)
        log("Vulkan vk%s failed result=%d frame=%llu", operation, int(result),
            id(frame.load(std::memory_order_relaxed)));
}

void Command::reset() {
    graphics = compute = nullptr;
    pass = nullptr;
    program = Program::Other;
    raster = {};
    replaced = false;
    deferred.reset();
    stats = {};
    framebuffer = nullptr;
    for (auto sets : {&gfxSets, &csSets})
        for (auto& slot : sets->slots) {
            slot.handle = {};
            slot.layout = {};
            slot.offsets.clear();
        }
    vertices.fill(nullptr);
    indices = nullptr;
    events.clear();
    targets.clear();
    fogFields.clear();
    trace = 0;
}

Command& Device::cmd(VkCommandBuffer buffer) {
    struct Cache {
        Device* d;
        u64 epoch;
        VkCommandBuffer buffer;
        Command* record;
    };
    static thread_local Cache last{};
    if (last.d == this && last.buffer == buffer && last.epoch == commandEpoch.load(std::memory_order_acquire))
        return *last.record;
    std::shared_lock lock(mutex);
    auto rec = lookup(commands, buffer);
    if (!rec) {
        lock.unlock();
        std::unique_lock add(mutex);
        auto& entry = commands[buffer];
        if (!entry) {
            entry = std::make_unique<Command>();
            entry->handle = buffer;
        }
        return *entry;
    }
    last = {this, commandEpoch.load(), buffer, rec->get()};
    return *last.record;
}
const std::byte* Device::mapped(const VkDescriptorBufferInfo& desc, size_t bytes, MappedRange* range) const {
    auto b = lookup(buffers, desc.buffer);
    if (!b || bytes > desc.range || desc.offset > b->size || bytes > b->size - desc.offset)
        return nullptr;
    auto m = lookup(memories, b->memory);
    if (!m || !m->ptr || b->offset + desc.offset < m->mapOffset)
        return nullptr;
    auto begin = b->offset + desc.offset - m->mapOffset;
    if (begin > m->mapSize || bytes > m->mapSize - begin)
        return nullptr;
    if (range)
        *range = {std::min({desc.range, b->size - desc.offset, m->mapSize - begin}), m->uncached};
    return m->ptr + begin;
}
void BoundSets::bind(Device& d, VkPipelineLayout layout, u32 first, u32 count, const VkDescriptorSet* sets,
                     u32 n, const u32* dynamic) {
    u32 offset = 0;
    for (u32 j = 0; j < count && first + j < slots.size(); j++) {
        auto& s = slots[first + j];
        s.layout = layout;
        s.handle = sets[j];
        s.offsets.clear();
        if (offset < n) {
            u32 used = n - offset;
            if (j + 1 < count) {
                std::shared_lock lock(d.mutex);
                auto set = lookup(d.sets, sets[j]);
                if (set && set->layout)
                    used = std::min(used, (u32)set->layout->dynamics.size());
            }
            s.offsets.assign(dynamic + offset, dynamic + offset + used);
            offset += used;
        }
    }
}
Descriptor BoundSets::read(const Device& d, u32 sid, u32 binding) const {
    if (sid >= slots.size())
        return {};
    auto& slot = slots[sid];
    auto set = lookup(d.sets, slot.handle);
    if (!set)
        return {};
    auto p = lookup(set->bindings, binding);
    if (!p)
        return {};
    auto result = *p;
    if (set->layout && !slot.offsets.empty()) {
        const auto& dyn = set->layout->dynamics;
        for (size_t j = 0; j < dyn.size() && j < slot.offsets.size(); j++)
            if (dyn[j] == binding) {
                result.buffer.offset += slot.offsets[j];
                break;
            }
    }
    return result;
}
VkResult VKAPI_CALL onCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* pCreateInfo,
                                         const VkAllocationCallbacks* pAllocator,
                                         VkShaderModule* pShaderModule) {
    auto& d = dev(device);
    auto r = d.vk.CreateShaderModule(device, pCreateInfo, pAllocator, pShaderModule);
    if (r == VK_SUCCESS) {
        auto s = std::make_shared<Shader>();
        s->cutout = samplesCutout({pCreateInfo->pCode, pCreateInfo->codeSize / 4});
        s->forward =
            d.renderer && forwardKind({pCreateInfo->pCode, pCreateInfo->codeSize / 4}) != ForwardKind::None;
        if (d.renderer)
            s->texture = textureLayout({pCreateInfo->pCode, pCreateInfo->codeSize / 4});
        s->hash = hashBytes(pCreateInfo->pCode, pCreateInfo->codeSize);
        // Keep only the material inputs needed for local coverage and
        // albedo kernels when developer capture is turned off.
        const bool procedural =
            d.renderer && (s->hash == 0x2f9e25dcba1fa6b3ull || s->hash == 0x67004afd4389e1c0ull ||
                           s->hash == 0xaf0954630eaeefb0ull || s->hash == 0x89af35e5269a0b91ull);
        if (s->forward || procedural || envInt("BG3PT_CAPTURE_SHADERS") ||
            (d.renderer && isVertexShader({pCreateInfo->pCode, pCreateInfo->codeSize / 4})))
            s->code.assign(pCreateInfo->pCode, pCreateInfo->pCode + pCreateInfo->codeSize / 4);
        std::unique_lock lock(d.mutex);
        d.shaders[*pShaderModule] = std::move(s);
    }
    return r;
}
VkResult VKAPI_CALL onCreateGraphicsPipelines(VkDevice device, VkPipelineCache pipelineCache,
                                              uint32_t createInfoCount,
                                              const VkGraphicsPipelineCreateInfo* pCreateInfos,
                                              const VkAllocationCallbacks* pAllocator,
                                              VkPipeline* pPipelines) {
    auto& d = dev(device);
    PipelinePatch patch(d);
    auto infos = patch.apply(createInfoCount, pCreateInfos);
    auto r =
        d.vk.CreateGraphicsPipelines(device, pipelineCache, createInfoCount, infos, pAllocator, pPipelines);
    std::vector<std::shared_ptr<ForwardVariant>> variants;
    if (d.renderer) {
        variants.resize(createInfoCount);
        for (u32 j = 0; j < createInfoCount; ++j)
            if (pPipelines[j])
                variants[j] = d.renderer->forward.create(pCreateInfos[j], pipelineCache);
    }
    std::unique_lock lock(d.mutex);
    for (u32 j = 0; j < createInfoCount; j++)
        if (pPipelines[j]) {
            auto& ci = pCreateInfos[j];
            auto& p = d.pipelines[pPipelines[j]];
            p.layout = ci.layout;
            if (d.renderer)
                p.forward = std::move(variants[j]);
            p.feedback = !patch.temporary.empty() && patch.temporary[j];
            p.hasUV = p.feedback && patch.uv[j];
            p.topology = ci.pInputAssemblyState ? (u32)ci.pInputAssemblyState->topology : 0;
            for (u32 s = 0; s < ci.stageCount; s++) {
                auto m = lookup(d.shaders, ci.pStages[s].module);
                if (!m)
                    continue;
                if (ci.pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
                    p.fs = *m;
                if (ci.pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT)
                    p.vs = *m;
            }
            p.vertexLayout = rigidLayout(ci, p.vertex());
            const bool procedural =
                p.vertex() == 0x553ecc702c11316eull || p.vertex() == 0x659fd4a55ca25708ull;
            if (auto inputs = ci.pVertexInputState;
                inputs &&
                (procedural || p.vertex() == 0xeff2f50caedd3dedull || p.vertex() == 0x8f0668e2f8ef19d1ull ||
                 p.vertex() == 0x13adfb47500e8b05ull || p.vertex() == paintedCasterVertex)) {
                for (u32 n = 0; n < inputs->vertexAttributeDescriptionCount; ++n) {
                    const auto& a = inputs->pVertexAttributeDescriptions[n];
                    if (a.location != (procedural ? 0u : 5u))
                        continue;
                    for (u32 m = 0; m < inputs->vertexBindingDescriptionCount; ++m) {
                        const auto& b = inputs->pVertexBindingDescriptions[m];
                        if (a.binding == b.binding)
                            p.color = {a.binding, a.offset, b.stride, a.format, b.inputRate};
                    }
                }
            }
        }
    return r;
}
VkResult VKAPI_CALL onCreateComputePipelines(VkDevice device, VkPipelineCache pipelineCache,
                                             uint32_t createInfoCount,
                                             const VkComputePipelineCreateInfo* pCreateInfos,
                                             const VkAllocationCallbacks* pAllocator,
                                             VkPipeline* pPipelines) {
    auto& d = dev(device);
    auto r = d.vk.CreateComputePipelines(device, pipelineCache, createInfoCount, pCreateInfos, pAllocator,
                                         pPipelines);
    std::unique_lock lock(d.mutex);
    for (u32 j = 0; j < createInfoCount; j++)
        if (pPipelines[j]) {
            auto& ci = pCreateInfos[j];
            auto& p = d.pipelines[pPipelines[j]];
            p.layout = ci.layout;
            if (auto m = lookup(d.shaders, ci.stage.module))
                p.cs = *m;
        }
    return r;
}
void VKAPI_CALL onDestroyImage(VkDevice device, VkImage image, const VkAllocationCallbacks* pAllocator) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        d.images.erase(image);
    }
    d.vk.DestroyImage(device, image, pAllocator);
}
void VKAPI_CALL onDestroyImageView(VkDevice device, VkImageView imageView,
                                   const VkAllocationCallbacks* pAllocator) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        d.views.erase(imageView);
    }
    d.vk.DestroyImageView(device, imageView, pAllocator);
}
void VKAPI_CALL onDestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* pAllocator) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        d.buffers.erase(buffer);
    }
    d.vk.DestroyBuffer(device, buffer, pAllocator);
}
void VKAPI_CALL onDestroyFramebuffer(VkDevice device, VkFramebuffer framebuffer,
                                     const VkAllocationCallbacks* pAllocator) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        d.framebuffers.erase(framebuffer);
    }
    d.vk.DestroyFramebuffer(device, framebuffer, pAllocator);
}
void VKAPI_CALL onDestroyRenderPass(VkDevice device, VkRenderPass renderPass,
                                    const VkAllocationCallbacks* pAllocator) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        d.passes.erase(renderPass);
    }
    d.vk.DestroyRenderPass(device, renderPass, pAllocator);
}
void VKAPI_CALL onDestroyDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout descriptorSetLayout,
                                             const VkAllocationCallbacks* pAllocator) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        d.layouts.erase(descriptorSetLayout);
    }
    d.vk.DestroyDescriptorSetLayout(device, descriptorSetLayout, pAllocator);
}
void VKAPI_CALL onDestroyPipeline(VkDevice device, VkPipeline pipeline,
                                  const VkAllocationCallbacks* pAllocator) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        d.pipelines.erase(pipeline);
    }
    d.vk.DestroyPipeline(device, pipeline, pAllocator);
}
void VKAPI_CALL onDestroyShaderModule(VkDevice device, VkShaderModule shaderModule,
                                      const VkAllocationCallbacks* pAllocator) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        d.shaders.erase(shaderModule);
    }
    d.vk.DestroyShaderModule(device, shaderModule, pAllocator);
}
void VKAPI_CALL onFreeMemory(VkDevice device, VkDeviceMemory memory,
                             const VkAllocationCallbacks* pAllocator) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        d.memories.erase(memory);
    }
    d.vk.FreeMemory(device, memory, pAllocator);
}
VkResult VKAPI_CALL onCreateRenderPass(VkDevice device, const VkRenderPassCreateInfo* pCreateInfo,
                                       const VkAllocationCallbacks* pAllocator, VkRenderPass* pRenderPass) {
    auto& d = dev(device);
    auto r = d.vk.CreateRenderPass(device, pCreateInfo, pAllocator, pRenderPass);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        auto& p = d.passes[*pRenderPass];
        if (pCreateInfo->attachmentCount)
            p.attachments.assign(pCreateInfo->pAttachments,
                                 pCreateInfo->pAttachments + pCreateInfo->attachmentCount);
        p.subpasses = pCreateInfo->subpassCount;
        if (pCreateInfo->subpassCount) {
            const auto& sub = pCreateInfo->pSubpasses[0];
            for (u32 i = 0; i < sub.colorAttachmentCount; i++)
                p.colors.push_back(sub.pColorAttachments[i].attachment);
            if (sub.pDepthStencilAttachment)
                p.depth = sub.pDepthStencilAttachment->attachment;
        }
    }
    return r;
}
VkResult VKAPI_CALL onCreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* pCreateInfo,
                                        const VkAllocationCallbacks* pAllocator,
                                        VkFramebuffer* pFramebuffer) {
    auto& d = dev(device);
    auto r = d.vk.CreateFramebuffer(device, pCreateInfo, pAllocator, pFramebuffer);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        auto& fb = d.framebuffers[*pFramebuffer];
        fb.width = pCreateInfo->width;
        fb.height = pCreateInfo->height;
        if (pCreateInfo->attachmentCount && pCreateInfo->pAttachments &&
            !(pCreateInfo->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT))
            fb.attachments.assign(pCreateInfo->pAttachments,
                                  pCreateInfo->pAttachments + pCreateInfo->attachmentCount);
        auto rp = lookup(d.passes, pCreateInfo->renderPass);
        if (rp && rp->gbuffer() && fb.attachments.size() == rp->attachments.size()) {
            for (size_t j = 0; j < fb.gbuffer.size(); ++j)
                fb.gbuffer[j] = fb.attachments[rp->colors[j]];
            auto view = lookup(d.views, fb.gbuffer[3]);
            auto target = view ? lookup(d.images, view->image) : nullptr;
            fb.fiberSerial = target ? target->serial : 0;
        }
    }
    return r;
}
VkResult VKAPI_CALL onCreateImage(VkDevice device, const VkImageCreateInfo* pCreateInfo,
                                  const VkAllocationCallbacks* pAllocator, VkImage* pImage) {
    auto& d = dev(device);
    auto r = d.vk.CreateImage(device, pCreateInfo, pAllocator, pImage);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        auto& ci = *pCreateInfo;
        d.images[*pImage] = {++d.serial, ci.format, ci.extent, ci.usage, ci.mipLevels, ci.arrayLayers};
    }
    return r;
}
VkResult VKAPI_CALL onCreateImageView(VkDevice device, const VkImageViewCreateInfo* pCreateInfo,
                                      const VkAllocationCallbacks* pAllocator, VkImageView* pView) {
    auto& d = dev(device);
    auto r = d.vk.CreateImageView(device, pCreateInfo, pAllocator, pView);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        auto& ci = *pCreateInfo;
        d.views[*pView] = {ci.image, ci.format, ci.subresourceRange, ci.viewType};
    }
    return r;
}
VkResult VKAPI_CALL onCreateBuffer(VkDevice device, const VkBufferCreateInfo* pCreateInfo,
                                   const VkAllocationCallbacks* pAllocator, VkBuffer* pBuffer) {
    auto& d = dev(device);
    auto info = *pCreateInfo;
    // Read immutable mesh data on the GPU. The host allocation and upload
    // path remain unchanged, and no address flag is needed on game memory.
    if (d.renderer && !info.flags && !info.pNext &&
        (info.usage & (VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT)) &&
        info.size <= d.props.limits.maxStorageBufferRange) {
        info.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if (info.usage & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)
            info.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (info.usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT)
            info.size = (info.size + 3) & ~VkDeviceSize(3);
    }
    // A material profile holds four float4 rows. Make a GPU-only copy
    // possible for the exact table shape. Keep stock usage on failure.
    if (d.renderer && !info.flags && !info.pNext && info.size == Inputs::profileBytes &&
        info.usage == (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT))
        info.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    auto r = d.vk.CreateBuffer(device, &info, pAllocator, pBuffer);
    if (r != VK_SUCCESS && info.usage != pCreateInfo->usage) {
        info = *pCreateInfo;
        r = d.vk.CreateBuffer(device, &info, pAllocator, pBuffer);
    }
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        auto& b = d.buffers[*pBuffer];
        b = {++d.serial, info.size, info.usage};
        b.writable = (pCreateInfo->usage & (VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
                                            VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT)) != 0;
    }
    return r;
}
VkResult VKAPI_CALL onAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* pAllocateInfo,
                                     const VkAllocationCallbacks* pAllocator, VkDeviceMemory* pMemory) {
    auto& d = dev(device);
    auto r = d.vk.AllocateMemory(device, pAllocateInfo, pAllocator, pMemory);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        auto& m = d.memories[*pMemory];
        m = {pAllocateInfo->allocationSize};
        auto type = pAllocateInfo->memoryTypeIndex;
        if (type < d.memProps.memoryTypeCount) {
            auto flags = d.memProps.memoryTypes[type].propertyFlags;
            m.uncached = (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
                         !(flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        }
    }
    return r;
}
VkResult VKAPI_CALL onMapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
                                VkDeviceSize size, VkMemoryMapFlags flags, void** ppData) {
    auto& d = dev(device);
    auto r = d.vk.MapMemory(device, memory, offset, size, flags, ppData);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        auto& m = d.memories[memory];
        ++m.mappings;
        m.ptr = (std::byte*)*ppData;
        m.mapOffset = offset;
        m.mapSize = size == VK_WHOLE_SIZE ? m.size - offset : size;
    }
    return r;
}
void VKAPI_CALL onUnmapMemory(VkDevice device, VkDeviceMemory memory) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        d.memories[memory].ptr = nullptr;
    }
    d.vk.UnmapMemory(device, memory);
}
VkResult VKAPI_CALL onBindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory,
                                       VkDeviceSize memoryOffset) {
    auto& d = dev(device);
    auto r = d.vk.BindBufferMemory(device, buffer, memory, memoryOffset);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        auto& rec = d.buffers[buffer];
        rec.memory = memory;
        rec.offset = memoryOffset;
    }
    return r;
}
VkResult VKAPI_CALL onBindBufferMemory2(VkDevice device, uint32_t bindInfoCount,
                                        const VkBindBufferMemoryInfo* pBindInfos) {
    auto& d = dev(device);
    auto r = d.vk.BindBufferMemory2(device, bindInfoCount, pBindInfos);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        for (u32 j = 0; j < bindInfoCount; j++) {
            const auto& b = pBindInfos[j];
            auto& rec = d.buffers[b.buffer];
            rec.memory = b.memory;
            rec.offset = b.memoryOffset;
        }
    }
    return r;
}
VkResult VKAPI_CALL onBindImageMemory(VkDevice device, VkImage image, VkDeviceMemory memory,
                                      VkDeviceSize memoryOffset) {
    auto& d = dev(device);
    auto r = d.vk.BindImageMemory(device, image, memory, memoryOffset);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        auto& rec = d.images[image];
        rec.memory = memory;
        rec.offset = memoryOffset;
    }
    return r;
}
VkResult VKAPI_CALL onBindImageMemory2(VkDevice device, uint32_t bindInfoCount,
                                       const VkBindImageMemoryInfo* pBindInfos) {
    auto& d = dev(device);
    auto r = d.vk.BindImageMemory2(device, bindInfoCount, pBindInfos);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        for (u32 j = 0; j < bindInfoCount; j++) {
            const auto& b = pBindInfos[j];
            auto& rec = d.images[b.image];
            rec.memory = b.memory;
            rec.offset = b.memoryOffset;
        }
    }
    return r;
}
VkResult VKAPI_CALL onCreateDescriptorSetLayout(VkDevice device,
                                                const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
                                                const VkAllocationCallbacks* pAllocator,
                                                VkDescriptorSetLayout* pSetLayout) {
    auto& d = dev(device);
    // The terrain texture table is shared with the one-time albedo bake.
    // Preserve the original bindings and descriptor-indexing flags. No new
    // descriptors are allocated and the game retains ownership of the set.
    auto info = *pCreateInfo;
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    if (d.renderer) {
        for (u32 j = 0; j < info.bindingCount; ++j) {
            auto& b = info.pBindings[j];
            if (b.binding != Set::materialBinding || b.descriptorType != ReadImage ||
                b.descriptorCount != 4096 || b.stageFlags != VK_SHADER_STAGE_FRAGMENT_BIT)
                continue;
            bindings.assign(info.pBindings, info.pBindings + info.bindingCount);
            bindings[j].stageFlags |= VK_SHADER_STAGE_COMPUTE_BIT;
            info.pBindings = bindings.data();
            break;
        }
    }
    auto r = d.vk.CreateDescriptorSetLayout(device, &info, pAllocator, pSetLayout);
    if (r != VK_SUCCESS && !bindings.empty()) {
        info = *pCreateInfo;
        r = d.vk.CreateDescriptorSetLayout(device, &info, pAllocator, pSetLayout);
    }
    pCreateInfo = &info;
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        auto layout = std::make_shared<Layout>();
        for (u32 j = 0; j < pCreateInfo->bindingCount; j++) {
            auto& b = pCreateInfo->pBindings[j];
            if (b.binding == Set::materialBinding && b.descriptorType == ReadImage && b.descriptorCount > 1) {
                layout->materialCount = std::min(Set::materialLimit, b.descriptorCount);
                layout->materialLayout = *pSetLayout;
                layout->materialStages = b.stageFlags;
            }
            if (b.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                b.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
                layout->dynamics.insert(layout->dynamics.end(), b.descriptorCount, b.binding);
        }
        std::sort(layout->dynamics.begin(), layout->dynamics.end());
        d.layouts[*pSetLayout] = std::move(layout);
    }
    return r;
}
VkResult VKAPI_CALL onAllocateDescriptorSets(VkDevice device,
                                             const VkDescriptorSetAllocateInfo* pAllocateInfo,
                                             VkDescriptorSet* pDescriptorSets) {
    auto& d = dev(device);
    auto r = d.vk.AllocateDescriptorSets(device, pAllocateInfo, pDescriptorSets);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        auto pool = pAllocateInfo->descriptorPool;
        for (u32 j = 0; j < pAllocateInfo->descriptorSetCount; j++) {
            auto set = pDescriptorSets[j];
            d.sets[set] = {pool, d.layouts[pAllocateInfo->pSetLayouts[j]]};
            d.pools[pool].insert(set);
        }
    }
    return r;
}
VkResult VKAPI_CALL onFreeDescriptorSets(VkDevice device, VkDescriptorPool descriptorPool,
                                         uint32_t descriptorSetCount,
                                         const VkDescriptorSet* pDescriptorSets) {
    auto& d = dev(device);
    auto r = d.vk.FreeDescriptorSets(device, descriptorPool, descriptorSetCount, pDescriptorSets);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        for (u32 j = 0; j < descriptorSetCount; j++) {
            d.sets.erase(pDescriptorSets[j]);
            d.pools[descriptorPool].erase(pDescriptorSets[j]);
        }
    }
    return r;
}
VkResult VKAPI_CALL onResetDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool,
                                          VkDescriptorPoolResetFlags flags) {
    auto& d = dev(device);
    auto r = d.vk.ResetDescriptorPool(device, descriptorPool, flags);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        for (auto set : d.pools[descriptorPool])
            d.sets.erase(set);
        d.pools.erase(descriptorPool);
    }
    return r;
}
void VKAPI_CALL onDestroyDescriptorPool(VkDevice device, VkDescriptorPool descriptorPool,
                                        const VkAllocationCallbacks* pAllocator) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        for (auto set : d.pools[descriptorPool])
            d.sets.erase(set);
        d.pools.erase(descriptorPool);
    }
    d.vk.DestroyDescriptorPool(device, descriptorPool, pAllocator);
}
void Set::writeMaterials(u32 first, u32 count, const VkDescriptorImageInfo* values) {
    if (!layout || !count || !values || first >= layout->materialCount)
        return;
    count = std::min(count, layout->materialCount - first);
    if (materials.size() < first + count)
        materials.resize(first + count);
    std::copy_n(values, count, materials.begin() + first);
}
VkDescriptorImageInfo Set::imageAt(u32 binding, u32 element) const {
    if (binding == materialBinding && element < materials.size())
        return materials[element];
    if (binding == ProjectorImages::binding && masks && element < masks->images.size())
        return masks->images[element];
    if (auto item = lookup(bindings, binding); item && !element && item->type == ReadImage)
        return item->image;
    return {};
}
void VKAPI_CALL onUpdateDescriptorSets(VkDevice device, uint32_t descriptorWriteCount,
                                       const VkWriteDescriptorSet* pDescriptorWrites,
                                       uint32_t descriptorCopyCount,
                                       const VkCopyDescriptorSet* pDescriptorCopies) {
    auto& d = dev(device);
    d.vk.UpdateDescriptorSets(device, descriptorWriteCount, pDescriptorWrites, descriptorCopyCount,
                              pDescriptorCopies);
    std::unique_lock lock(d.mutex);
    for (u32 i = 0; i < descriptorWriteCount; i++) {
        const auto& w = pDescriptorWrites[i];
        // BG3 can request storage usage for an entire group of buffers.
        // Exclude the ones it actually supplies as storage descriptors,
        // including every element of arrays and dynamic bindings.
        if (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
            w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
            for (u32 j = 0; j < w.descriptorCount; j++) {
                if (auto it = d.buffers.find(w.pBufferInfo[j].buffer); it != d.buffers.end())
                    it->second.writable = true;
            }
        if (w.dstBinding == Set::materialBinding && w.descriptorType == ReadImage)
            d.sets[w.dstSet].writeMaterials(w.dstArrayElement, w.descriptorCount, w.pImageInfo);
        if (w.dstBinding == ProjectorImages::binding && w.descriptorType == ReadImage &&
            w.dstArrayElement < ProjectorImages::limit && w.descriptorCount) {
            auto& arr = d.sets[w.dstSet].masks;
            if (!arr)
                arr = std::make_unique<ProjectorImages>();
            auto n = arr->reserveRange(w.dstArrayElement, w.descriptorCount);
            std::copy_n(w.pImageInfo, n, arr->images.begin() + w.dstArrayElement);
        }
        if (w.dstArrayElement || !w.descriptorCount)
            continue;
        Descriptor x;
        x.type = w.descriptorType;
        switch (x.type) {
        case VK_DESCRIPTOR_TYPE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            x.image = *w.pImageInfo;
            break;
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            x.buffer = *w.pBufferInfo;
            break;
        default:
            continue;
        }
        d.sets[w.dstSet].bindings[w.dstBinding] = x;
    }
    for (u32 i = 0; i < descriptorCopyCount; i++) {
        const auto& c = pDescriptorCopies[i];
        auto& dst = d.sets[c.dstSet];
        auto src = lookup(d.sets, c.srcSet);
        if (!src)
            continue;
        if (c.dstBinding == Set::materialBinding && dst.layout &&
            c.dstArrayElement < dst.layout->materialCount) {
            const auto count = std::min(c.descriptorCount, dst.layout->materialCount - c.dstArrayElement);
            for (u32 j = 0; j < count; ++j) {
                auto image = src->imageAt(c.srcBinding, c.srcArrayElement + j);
                dst.writeMaterials(c.dstArrayElement + j, 1, &image);
            }
        }
        if (c.dstBinding == ProjectorImages::binding && c.dstArrayElement < ProjectorImages::limit) {
            if (!dst.masks)
                dst.masks = std::make_unique<ProjectorImages>();
            auto n = dst.masks->reserveRange(c.dstArrayElement, c.descriptorCount);
            // Vulkan forbids overlapping copies within a single set.
            for (u32 j = 0; j < n; ++j)
                dst.masks->images[c.dstArrayElement + j] = src->imageAt(c.srcBinding, c.srcArrayElement + j);
        }
        if (!c.srcArrayElement && !c.dstArrayElement) {
            if (auto item = lookup(src->bindings, c.srcBinding))
                dst.bindings[c.dstBinding] = *item;
            else
                dst.bindings.erase(c.dstBinding);
        }
    }
}
VkResult VKAPI_CALL onAllocateCommandBuffers(VkDevice device,
                                             const VkCommandBufferAllocateInfo* pAllocateInfo,
                                             VkCommandBuffer* pCommandBuffers) {
    auto& d = dev(device);
    auto r = d.vk.AllocateCommandBuffers(device, pAllocateInfo, pCommandBuffers);
    if (r == VK_SUCCESS) {
        std::unique_lock lock(d.mutex);
        for (u32 j = 0; j < pAllocateInfo->commandBufferCount; j++) {
            auto x = std::make_unique<Command>();
            x->handle = pCommandBuffers[j];
            x->pool = pAllocateInfo->commandPool;
            x->level = pAllocateInfo->level;
            d.commands[x->handle] = std::move(x);
        }
        ++d.commandEpoch;
    }
    return r;
}
void VKAPI_CALL onFreeCommandBuffers(VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount,
                                     const VkCommandBuffer* pCommandBuffers) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        for (u32 i = 0; i < commandBufferCount; i++)
            d.commands.erase(pCommandBuffers[i]);
        ++d.commandEpoch;
    }
    d.vk.FreeCommandBuffers(device, commandPool, commandBufferCount, pCommandBuffers);
}
void VKAPI_CALL onDestroyCommandPool(VkDevice device, VkCommandPool commandPool,
                                     const VkAllocationCallbacks* pAllocator) {
    auto& d = dev(device);
    {
        std::unique_lock lock(d.mutex);
        std::erase_if(d.commands, [&](auto& p) { return p.second->pool == commandPool; });
        ++d.commandEpoch;
    }
    d.vk.DestroyCommandPool(device, commandPool, pAllocator);
}
VkResult VKAPI_CALL onBeginCommandBuffer(VkCommandBuffer commandBuffer,
                                         const VkCommandBufferBeginInfo* pBeginInfo) {
    auto& d = dev(commandBuffer);
#ifdef _WIN32
    // A cold NGX startup can load the driver between vkCreateDevice and
    // the first frame. Catch the SR creation command buffer before present.
    if (d.renderer && d.frame.load(std::memory_order_relaxed) < 60)
        ngx::connectWindows();
#endif
    auto& c = d.cmd(commandBuffer);
    auto r = d.vk.BeginCommandBuffer(commandBuffer, pBeginInfo);
    if (r == VK_SUCCESS) {
        c.reset();
        c.flags = pBeginInfo->flags;
        c.trace = d.trace.capture.load();
    }
    return d.checked("BeginCommandBuffer", r);
}
VkResult VKAPI_CALL onEndCommandBuffer(VkCommandBuffer commandBuffer) {
    auto& d = dev(commandBuffer);
    d.cmd(commandBuffer).flushCluster(d);
    return d.checked("EndCommandBuffer", d.vk.EndCommandBuffer(commandBuffer));
}
bool PendingPass::hold(const VkRenderPassBeginInfo& begin, VkSubpassContents contents, u32 width,
                       u32 height) {
    if (expected == Program::Other || contents != VK_SUBPASS_CONTENTS_INLINE || begin.pNext ||
        begin.renderArea.offset.x || begin.renderArea.offset.y || begin.renderArea.extent.width != width ||
        begin.renderArea.extent.height != height || begin.clearValueCount > 1)
        return false;
    info = begin;
    if (info.clearValueCount)
        clear = begin.pClearValues[0];
    info.pClearValues = nullptr;
    return true;
}
void PendingPass::start(Dispatch& vk, VkCommandBuffer cb) {
    if (active()) {
        info.pClearValues = info.clearValueCount ? &clear : nullptr;
        vk.CmdBeginRenderPass(cb, &info, VK_SUBPASS_CONTENTS_INLINE);
        info = {};
    }
}
void VKAPI_CALL onCmdBeginRenderPass(VkCommandBuffer commandBuffer,
                                     const VkRenderPassBeginInfo* pRenderPassBegin,
                                     VkSubpassContents contents) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    c.flushCluster(d);
    c.pass = pRenderPassBegin->renderPass;
    c.framebuffer = pRenderPassBegin->framebuffer;
    if (d.renderer)
        d.renderer->beginPass(c);
    if (c.trace)
        d.trace.pass(d, c);
    if (!c.raster.elide &&
        !c.raster.pending.hold(*pRenderPassBegin, contents, c.raster.width, c.raster.height))
        d.vk.CmdBeginRenderPass(commandBuffer, pRenderPassBegin, contents);
}
void VKAPI_CALL onCmdNextSubpass(VkCommandBuffer cb, VkSubpassContents contents) {
    auto& d = dev(cb);
    auto& r = d.cmd(cb).raster;
    r.pending.start(d.vk, cb);
    if (!r.elide)
        d.vk.CmdNextSubpass(cb, contents);
}
void VKAPI_CALL onCmdEndRenderPass(VkCommandBuffer commandBuffer) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    if (c.raster.pending.discard()) {
        c.raster.elide = true;
        if (c.trace && !c.events.empty())
            c.events.back().name =
                c.raster.pending.expected == Program::AO ? "elide-ao" : "elide-shadow-mask";
    } else {
        c.raster.pending.start(d.vk, commandBuffer);
    }
    if (!c.raster.elide)
        d.vk.CmdEndRenderPass(commandBuffer);
    if (c.trace)
        d.trace.end(d, c);
    if (d.renderer)
        d.renderer->endPass(c);
    c.pass = nullptr;
    c.framebuffer = nullptr;
}
void VKAPI_CALL onCmdBindPipeline(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
                                  VkPipeline pipeline) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS)
        c.graphics = pipeline;
    else if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE)
        c.compute = pipeline;
    if (d.renderer)
        d.renderer->bind(c, pipelineBindPoint, pipeline);
    if (c.raster.pending.active() && (!c.raster.drop || c.raster.program != c.raster.pending.expected))
        c.raster.pending.start(d.vk, commandBuffer);
    d.vk.CmdBindPipeline(commandBuffer, pipelineBindPoint, pipeline);
}
void VKAPI_CALL onCmdBindDescriptorSets(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
                                        VkPipelineLayout layout, uint32_t firstSet,
                                        uint32_t descriptorSetCount, const VkDescriptorSet* pDescriptorSets,
                                        uint32_t dynamicOffsetCount, const uint32_t* pDynamicOffsets) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    auto& bound = pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS ? c.gfxSets : c.csSets;
    bound.bind(d, layout, firstSet, descriptorSetCount, pDescriptorSets, dynamicOffsetCount, pDynamicOffsets);
    d.vk.CmdBindDescriptorSets(commandBuffer, pipelineBindPoint, layout, firstSet, descriptorSetCount,
                               pDescriptorSets, dynamicOffsetCount, pDynamicOffsets);
}
void VKAPI_CALL onCmdBindVertexBuffers(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                                       uint32_t bindingCount, const VkBuffer* pBuffers,
                                       const VkDeviceSize* pOffsets) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    for (u32 j = 0; j < bindingCount && firstBinding + j < c.vertices.size(); j++) {
        c.vertices[firstBinding + j] = pBuffers[j];
        c.vertexOffsets[firstBinding + j] = pOffsets[j];
    }
    d.vk.CmdBindVertexBuffers(commandBuffer, firstBinding, bindingCount, pBuffers, pOffsets);
}
void VKAPI_CALL onCmdBindIndexBuffer(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
                                     VkIndexType indexType) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    c.indices = buffer;
    c.indexOffset = offset;
    c.indexType = indexType;
    d.vk.CmdBindIndexBuffer(commandBuffer, buffer, offset, indexType);
}
void VKAPI_CALL onCmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount, uint32_t instanceCount,
                          uint32_t firstVertex, uint32_t firstInstance) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    if (d.renderer && !d.renderer->beginDraw(c, vertexCount, instanceCount, firstVertex, 0, firstInstance))
        return;
    if (c.trace)
        d.trace.draw(d, c, "Draw", vertexCount, instanceCount);
    d.vk.CmdDraw(commandBuffer, vertexCount, instanceCount, firstVertex, firstInstance);
    if (d.renderer)
        d.renderer->endDraw(c);
}
void VKAPI_CALL onCmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount, uint32_t instanceCount,
                                 uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    if (d.renderer &&
        !d.renderer->beginDraw(c, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance, true))
        return;
    if (c.trace)
        d.trace.draw(d, c, "DrawIndexed", indexCount, instanceCount, vertexOffset, firstInstance);
    d.vk.CmdDrawIndexed(commandBuffer, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
    if (d.renderer)
        d.renderer->endDraw(c);
}
void VKAPI_CALL onCmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
                                  uint32_t drawCount, uint32_t stride) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    if (d.renderer && !d.renderer->beginDraw(c, 0, 0))
        return;
    if (c.trace)
        d.trace.draw(d, c, "DrawIndirect", drawCount, 0);
    d.vk.CmdDrawIndirect(commandBuffer, buffer, offset, drawCount, stride);
    if (d.renderer)
        d.renderer->endDraw(c);
}
void VKAPI_CALL onCmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset,
                                         uint32_t drawCount, uint32_t stride) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    if (d.renderer && !d.renderer->beginDraw(c, 0, 0))
        return;
    if (c.trace)
        d.trace.draw(d, c, "DrawIndexedIndirect", drawCount, 0);
    d.vk.CmdDrawIndexedIndirect(commandBuffer, buffer, offset, drawCount, stride);
    if (d.renderer)
        d.renderer->endDraw(c);
}
void VKAPI_CALL onCmdDispatch(VkCommandBuffer commandBuffer, uint32_t groupCountX, uint32_t groupCountY,
                              uint32_t groupCountZ) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    bool replaced = d.renderer && d.renderer->dispatch(c, false, 0, VK_NULL_HANDLE,
                                                       {groupCountX, groupCountY, groupCountZ});
    if (!replaced) {
        if (isStockLighting(c.program))
            ++c.stats.stock;
        if (c.trace)
            d.trace.dispatch(d, c, "dispatch", groupCountX, groupCountY, groupCountZ);
        d.vk.CmdDispatch(commandBuffer, groupCountX, groupCountY, groupCountZ);
        if (c.trace)
            d.trace.end(d, c);
    }
    if (c.program == Program::FogLight && d.renderer && d.trace.fogSeries.load()) {
        std::lock_guard guard(d.trace.mutex);
        if (d.trace.fogSeries.load()) {
            auto& probe = *d.trace.probe;
            if (u32(d.renderer->mode.load()) != probe.seriesMode || replaced != (probe.seriesMode != 0))
                probe.seriesInvalid = true;
            else
                probe.captureVolume(c, !replaced, true);
        }
    }
    if (c.program == Program::FogSetup && groupCountZ > 1 && c.replaced && d.renderer) {
        auto& renderer = *d.renderer;
        std::lock_guard lock(renderer.guideMutex);
        c.retain(renderer.active);
        if (renderer.active)
            renderer.active->restir.prepareMedium(c);
    }
    if (c.trace && c.program == Program::FogSetup && groupCountZ > 1 && d.renderer && envInt("BG3PT_PROBE")) {
        std::lock_guard guard(d.trace.mutex);
        if (d.trace.probe)
            d.trace.probe->captureMedium(c);
    }
    if (c.trace && c.program == Program::FogLight && d.renderer && envInt("BG3PT_PROBE")) {
        std::lock_guard guard(d.trace.mutex);
        if (d.trace.probe)
            d.trace.probe->captureVolume(c, !replaced && d.renderer->mode.load() == 0);
    }
}
void VKAPI_CALL onCmdDispatchIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer, VkDeviceSize offset) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    if (d.renderer && d.renderer->dispatch(c, true, offset, buffer))
        return;
    c.flushCluster(d);
    if (isStockLighting(c.program))
        ++c.stats.stock;
    if (c.trace)
        d.trace.dispatch(d, c, "indirect", (u32)offset, (u32)id(buffer), 0);
    d.vk.CmdDispatchIndirect(commandBuffer, buffer, offset);
    if (c.trace)
        d.trace.end(d, c);
    if (c.trace && offset == 13 * 12 && c.program == Program::Cluster && d.renderer &&
        d.renderer->mode.load() == 0 && envInt("BG3PT_PROBE")) {
        std::lock_guard guard(d.trace.mutex);
        if (!d.trace.probe) {
            auto probe = std::make_shared<LightingProbe>(d);
            if (probe->init())
                d.trace.probe = probe;
        }
        if (d.trace.probe)
            d.trace.probe->captureReference(c);
    }
}
namespace {
// Transfers are not shader draws. Record resource identity and ranges in
// the opt-in frame trace, so side work such as clearing a retired shadow
// image is visible. Never inspect upload buffers or pixel data.
struct Transfer {
    Device& d;
    Command* c{};
    explicit Transfer(Device& device, VkCommandBuffer cb) : d(device) {
        if (d.trace.capture.load(std::memory_order_relaxed)) {
            auto& cmd = d.cmd(cb);
            if (cmd.trace)
                c = &cmd;
        }
    }
    void changed(VkBuffer buffer) const {
        if (!d.trackWind.load(std::memory_order_relaxed))
            return;
        std::unique_lock lock(d.mutex);
        if (auto it = d.buffers.find(buffer); it != d.buffers.end())
            ++it->second.writes;
    }
    std::string image(VkImage handle) const {
        std::shared_lock tracker(d.mutex);
        auto img = lookup(d.images, handle);
        auto label = std::to_string(id(handle));
        if (!img)
            return label + ":external";
        return label + ":i" + std::to_string(img->serial) + ":" + extent(img->size) + ":f" +
               std::to_string(img->format);
    }
    std::string buffer(VkBuffer handle) const {
        std::shared_lock tracker(d.mutex);
        auto b = lookup(d.buffers, handle);
        return b ? "b" + std::to_string(b->serial) : "external";
    }
    static std::string extent(VkExtent3D e) {
        return std::to_string(e.width) + "x" + std::to_string(e.height) + "x" + std::to_string(e.depth);
    }
    static std::string range(VkDeviceSize first, VkDeviceSize size) {
        return "+" + std::to_string(first) + "/" + (size == VK_WHOLE_SIZE ? "all" : std::to_string(size));
    }
    void begin(const char* operation, std::string detail, u32 count) {
        d.trace.begin(d, *c, operation, detail + " regions=" + std::to_string(count));
    }
    ~Transfer() {
        if (c)
            d.trace.end(d, *c);
    }
};
} // namespace
void VKAPI_CALL onCmdCopyImage(VkCommandBuffer cb, VkImage from, VkImageLayout src, VkImage to,
                               VkImageLayout dst, u32 n, const VkImageCopy* regions) {
    auto& d = dev(cb);
    Transfer t(d, cb);
    if (t.c)
        t.begin("CopyImage", t.image(from) + " -> " + t.image(to) + " " + t.extent(regions[0].extent), n);
    d.vk.CmdCopyImage(cb, from, src, to, dst, n, regions);
}
void VKAPI_CALL onCmdBlitImage(VkCommandBuffer cb, VkImage from, VkImageLayout src, VkImage to,
                               VkImageLayout dst, u32 n, const VkImageBlit* regions, VkFilter filter) {
    auto& d = dev(cb);
    Transfer t(d, cb);
    if (t.c)
        t.begin("BlitImage",
                t.image(from) + " -> " + t.image(to) +
                    " mips=" + std::to_string(regions[0].srcSubresource.mipLevel) + ">" +
                    std::to_string(regions[0].dstSubresource.mipLevel),
                n);
    d.vk.CmdBlitImage(cb, from, src, to, dst, n, regions, filter);
}
void VKAPI_CALL onCmdResolveImage(VkCommandBuffer cb, VkImage from, VkImageLayout src, VkImage to,
                                  VkImageLayout dst, u32 n, const VkImageResolve* regions) {
    auto& d = dev(cb);
    Transfer t(d, cb);
    if (t.c)
        t.begin("ResolveImage", t.image(from) + " -> " + t.image(to) + " " + t.extent(regions[0].extent), n);
    d.vk.CmdResolveImage(cb, from, src, to, dst, n, regions);
}
void VKAPI_CALL onCmdCopyBuffer(VkCommandBuffer cb, VkBuffer from, VkBuffer to, u32 n,
                                const VkBufferCopy* regions) {
    auto& d = dev(cb);
    Transfer t(d, cb);
    if (t.c)
        t.begin("CopyBuffer",
                t.buffer(from) + t.range(regions[0].srcOffset, regions[0].size) + " -> " + t.buffer(to) +
                    t.range(regions[0].dstOffset, regions[0].size),
                n);
    t.changed(to);
    d.vk.CmdCopyBuffer(cb, from, to, n, regions);
}
void VKAPI_CALL onCmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer from, VkImage to, VkImageLayout dst,
                                       u32 n, const VkBufferImageCopy* regions) {
    auto& d = dev(cb);
    Transfer t(d, cb);
    if (t.c)
        t.begin("CopyBufferToImage",
                t.buffer(from) + " -> " + t.image(to) + " " + t.extent(regions[0].imageExtent), n);
    d.vk.CmdCopyBufferToImage(cb, from, to, dst, n, regions);
}
void VKAPI_CALL onCmdCopyImageToBuffer(VkCommandBuffer cb, VkImage from, VkImageLayout src, VkBuffer to,
                                       u32 n, const VkBufferImageCopy* regions) {
    auto& d = dev(cb);
    Transfer t(d, cb);
    if (t.c)
        t.begin("CopyImageToBuffer",
                t.image(from) + " -> " + t.buffer(to) + " " + t.extent(regions[0].imageExtent), n);
    t.changed(to);
    d.vk.CmdCopyImageToBuffer(cb, from, src, to, n, regions);
}
void VKAPI_CALL onCmdClearColorImage(VkCommandBuffer cb, VkImage img, VkImageLayout layout,
                                     const VkClearColorValue* color, u32 n,
                                     const VkImageSubresourceRange* r) {
    auto& d = dev(cb);
    Transfer t(d, cb);
    if (d.renderer && n == 1 && r->aspectMask == VK_IMAGE_ASPECT_COLOR_BIT && !r->baseMipLevel &&
        !r->baseArrayLayer && !(color->uint32[0] | color->uint32[1] | color->uint32[2]) &&
        d.renderer->replacesClear(img)) {
        if (t.c)
            t.begin("elide-light-clear", t.image(img), n);
        return;
    }
    if (t.c)
        t.begin("ClearColorImage", t.image(img), n);
    d.vk.CmdClearColorImage(cb, img, layout, color, n, r);
}
void VKAPI_CALL onCmdClearDepthStencilImage(VkCommandBuffer cb, VkImage img, VkImageLayout layout,
                                            const VkClearDepthStencilValue* clear, u32 n,
                                            const VkImageSubresourceRange* r) {
    auto& d = dev(cb);
    Transfer t(d, cb);
    if (t.c)
        t.begin("ClearDepthStencilImage", t.image(img), n);
    d.vk.CmdClearDepthStencilImage(cb, img, layout, clear, n, r);
}
void VKAPI_CALL onCmdFillBuffer(VkCommandBuffer cb, VkBuffer dst, VkDeviceSize first, VkDeviceSize size,
                                u32 data) {
    auto& d = dev(cb);
    Transfer t(d, cb);
    if (d.renderer && !first && !data && (size == VK_WHOLE_SIZE || size == 4) &&
        d.renderer->replacesFill(dst)) {
        if (t.c)
            t.begin("elide-counter", t.buffer(dst), 1);
        return;
    }
    if (t.c)
        t.begin("FillBuffer", t.buffer(dst) + t.range(first, size), 1);
    t.changed(dst);
    d.vk.CmdFillBuffer(cb, dst, first, size, data);
}
void VKAPI_CALL onCmdUpdateBuffer(VkCommandBuffer cb, VkBuffer dst, VkDeviceSize first, VkDeviceSize size,
                                  const void* data) {
    auto& d = dev(cb);
    Transfer t(d, cb);
    if (t.c)
        t.begin("UpdateBuffer", t.buffer(dst) + t.range(first, size), 1);
    t.changed(dst);
    d.vk.CmdUpdateBuffer(cb, dst, first, size, data);
}
void VKAPI_CALL onCmdPipelineBarrier(VkCommandBuffer commandBuffer, VkPipelineStageFlags srcStageMask,
                                     VkPipelineStageFlags dstStageMask, VkDependencyFlags dependencyFlags,
                                     uint32_t memoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers,
                                     uint32_t bufferMemoryBarrierCount,
                                     const VkBufferMemoryBarrier* pBufferMemoryBarriers,
                                     uint32_t imageMemoryBarrierCount,
                                     const VkImageMemoryBarrier* pImageMemoryBarriers) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    if (c.deferred)
        c.flushCluster(d);
    c.raster.pending.start(d.vk, commandBuffer);
    if (c.trace && imageMemoryBarrierCount) {
        std::string info;
        for (u32 j = 0; j < imageMemoryBarrierCount; ++j) {
            auto& b = pImageMemoryBarriers[j];
            info += std::to_string(id(b.image)) + "=" + std::to_string(b.oldLayout) + ">" +
                    std::to_string(b.newLayout) + " ";
        }
        c.events.push_back({~0u, "barrier", std::move(info)});
    }
    d.vk.CmdPipelineBarrier(commandBuffer, srcStageMask, dstStageMask, dependencyFlags, memoryBarrierCount,
                            pMemoryBarriers, bufferMemoryBarrierCount, pBufferMemoryBarriers,
                            imageMemoryBarrierCount, pImageMemoryBarriers);
}
void VKAPI_CALL onCmdExecuteCommands(VkCommandBuffer commandBuffer, uint32_t commandBufferCount,
                                     const VkCommandBuffer* pCommandBuffers) {
    auto& d = dev(commandBuffer);
    auto& c = d.cmd(commandBuffer);
    c.raster.pending.start(d.vk, commandBuffer);
    if (d.trace.sampling.load())
        for (u32 j = 0; j < commandBufferCount; ++j)
            c.stats.add(d.cmd(pCommandBuffers[j]).stats);
    if (c.trace) {
        for (u32 j = 0; j < commandBufferCount; j++) {
            const auto& secondary = d.cmd(pCommandBuffers[j]);
            for (const auto& e : secondary.events)
                c.events.push_back(e);
        }
    }
    if (!c.raster.elide)
        d.vk.CmdExecuteCommands(commandBuffer, commandBufferCount, pCommandBuffers);
}
VkResult VKAPI_CALL onGetFenceStatus(VkDevice device, VkFence fence) {
    auto& d = dev(device);
    return d.checked("GetFenceStatus", d.vk.GetFenceStatus(device, fence));
}
VkResult VKAPI_CALL onWaitForFences(VkDevice device, uint32_t count, const VkFence* fences, VkBool32 all,
                                    uint64_t timeout) {
    auto& d = dev(device);
    return d.checked("WaitForFences", d.vk.WaitForFences(device, count, fences, all, timeout));
}
VkResult VKAPI_CALL onDeviceWaitIdle(VkDevice device) {
    auto& d = dev(device);
    return d.checked("DeviceWaitIdle", d.vk.DeviceWaitIdle(device));
}
VkResult VKAPI_CALL onQueueWaitIdle(VkQueue queue) {
    auto& d = dev(queue);
    return d.checked("QueueWaitIdle", d.vk.QueueWaitIdle(queue));
}
VkResult VKAPI_CALL onAcquireNextImageKHR(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout,
                                          VkSemaphore semaphore, VkFence fence, uint32_t* index) {
    auto& d = dev(device);
    return d.checked("AcquireNextImageKHR",
                     d.vk.AcquireNextImageKHR(device, swapchain, timeout, semaphore, fence, index));
}
VkResult VKAPI_CALL onAcquireNextImage2KHR(VkDevice device, const VkAcquireNextImageInfoKHR* info,
                                           uint32_t* index) {
    auto& d = dev(device);
    return d.checked("AcquireNextImage2KHR", d.vk.AcquireNextImage2KHR(device, info, index));
}
VkResult VKAPI_CALL onWaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout) {
    auto& d = dev(device);
    return d.checked("WaitSemaphores", d.vk.WaitSemaphores(device, info, timeout));
}
VkResult VKAPI_CALL onWaitSemaphoresKHR(VkDevice device, const VkSemaphoreWaitInfo* info, uint64_t timeout) {
    auto& d = dev(device);
    return d.checked("WaitSemaphoresKHR", d.vk.WaitSemaphoresKHR(device, info, timeout));
}
VkResult VKAPI_CALL onQueueSubmit(VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits,
                                  VkFence fence) {
    auto& d = dev(queue);
    if (d.trace.capture.load() || d.trace.sampling.load())
        for (u32 j = 0; j < submitCount; j++)
            d.trace.submit(d, queue, pSubmits[j].commandBufferCount, pSubmits[j].pCommandBuffers);
    auto result = d.trace.queueTime([&] { return d.vk.QueueSubmit(queue, submitCount, pSubmits, fence); });
    return d.checked("QueueSubmit", result);
}
VkResult VKAPI_CALL onQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    auto& d = dev(queue);
    {
        std::lock_guard lock(d.presentMutex);
        if (d.renderer)
            d.renderer->pace();
        ++d.frame;
        d.trace.present(d);
        if (d.renderer)
            d.renderer->present();
    }
    auto result = d.trace.queueTime([&] { return d.vk.QueuePresentKHR(queue, pPresentInfo); }, true);
    return d.checked("QueuePresentKHR", result);
}
VkResult VKAPI_CALL onCreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* pCreateInfo,
                                         const VkAllocationCallbacks* pAllocator,
                                         VkSwapchainKHR* pSwapchain) {
    auto& d = dev(device);
    auto& ci = *pCreateInfo;
    log("swapchain %ux%u format=%d usage=%x present=%d", ci.imageExtent.width, ci.imageExtent.height,
        ci.imageFormat, ci.imageUsage, ci.presentMode);
    return d.vk.CreateSwapchainKHR(device, pCreateInfo, pAllocator, pSwapchain);
}
VkResult VKAPI_CALL onGetSwapchainImagesKHR(VkDevice device, VkSwapchainKHR swapchain,
                                            uint32_t* pSwapchainImageCount, VkImage* pSwapchainImages) {
    auto& d = dev(device);

    return d.vk.GetSwapchainImagesKHR(device, swapchain, pSwapchainImageCount, pSwapchainImages);
}

} // namespace pt
namespace pt {
static void traceSubmit2(Device& d, VkQueue queue, u32 count, const VkSubmitInfo2* submits) {
    if (!d.trace.capture.load() && !d.trace.sampling.load())
        return;
    for (u32 j = 0; j < count; j++) {
        const auto& s = submits[j];
        for (u32 k = 0; k < s.commandBufferInfoCount; k++)
            d.trace.submit(d, queue, 1, &s.pCommandBufferInfos[k].commandBuffer);
    }
}
static void traceBarrier2(Device& d, VkCommandBuffer cb, const VkDependencyInfo* info) {
    auto& c = d.cmd(cb);
    if (c.deferred)
        c.flushCluster(d);
    c.raster.pending.start(d.vk, cb);
    if (!d.trace.capture.load() || !info->imageMemoryBarrierCount)
        return;
    if (!c.trace)
        return;
    std::string desc;
    for (u32 i = 0; i < info->imageMemoryBarrierCount; i++) {
        const auto& b = info->pImageMemoryBarriers[i];
        desc += std::to_string(id(b.image)) + "=" + std::to_string(b.oldLayout) + ">" +
                std::to_string(b.newLayout) + " ";
    }
    c.events.push_back({~0u, "barrier", std::move(desc)});
}
VkResult VKAPI_CALL onQueueSubmit2KHR(VkQueue queue, u32 count, const VkSubmitInfo2* submits, VkFence fence) {
    auto& d = dev(queue);
    traceSubmit2(d, queue, count, submits);
    auto result = d.trace.queueTime([&] { return d.vk.QueueSubmit2KHR(queue, count, submits, fence); });
    return d.checked("QueueSubmit2KHR", result);
}
VkResult VKAPI_CALL onQueueSubmit2(VkQueue queue, u32 count, const VkSubmitInfo2* submits, VkFence fence) {
    auto& d = dev(queue);
    traceSubmit2(d, queue, count, submits);
    auto result = d.trace.queueTime([&] { return d.vk.QueueSubmit2(queue, count, submits, fence); });
    return d.checked("QueueSubmit2", result);
}
void VKAPI_CALL onCmdPipelineBarrier2KHR(VkCommandBuffer cb, const VkDependencyInfo* info) {
    auto& d = dev(cb);
    traceBarrier2(d, cb, info);
    d.vk.CmdPipelineBarrier2KHR(cb, info);
}
void VKAPI_CALL onCmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo* info) {
    auto& d = dev(cb);
    traceBarrier2(d, cb, info);
    d.vk.CmdPipelineBarrier2(cb, info);
}
} // namespace pt

namespace pt {
void VKAPI_CALL onCmdClearAttachments(VkCommandBuffer cb, u32 n, const VkClearAttachment* a, u32 count,
                                      const VkClearRect* rects) {
    auto& d = dev(cb);
    auto& r = d.cmd(cb).raster;
    r.pending.start(d.vk, cb);
    if (!r.elide)
        d.vk.CmdClearAttachments(cb, n, a, count, rects);
}
} // namespace pt
