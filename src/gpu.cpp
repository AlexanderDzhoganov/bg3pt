#include "gpu.hpp"
#include <cassert>
#include <cstdlib>
#include <fstream>

namespace pt {
namespace {
bool ok(VkResult rc, const char* op) {
    if (rc == VK_SUCCESS)
        return true;
    log("%s failed, VkResult=%d", op, rc);
    return false;
}
bool allocate(Device& d, const VkMemoryRequirements& req, bool host, bool bda, VkDeviceMemory& out) {
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    if (bda) {
        ai.pNext = &flags;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    }
    ai.allocationSize = req.size;
    VkMemoryPropertyFlags wanted =
        host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
             : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    for (u32 j = 0; j < d.memProps.memoryTypeCount; ++j) {
        auto props = d.memProps.memoryTypes[j].propertyFlags;
        if ((req.memoryTypeBits & (1u << j)) && (props & wanted) == wanted) {
            ai.memoryTypeIndex = j;
            VkDeviceMemory memory{};
            if (ok(d.vk.AllocateMemory(d.handle, &ai, nullptr, &memory), "allocation")) {
                out = memory;
                return true;
            }
            break;
        }
    }
    log("unable to allocate %llu bytes type bits=%x", id(req.size), req.memoryTypeBits);
    return false;
}
} // namespace
GpuBuffer::~GpuBuffer() {
    if (ptr)
        d.vk.UnmapMemory(d.handle, memory);
    if (buffer)
        d.vk.DestroyBuffer(d.handle, buffer, nullptr);
    if (memory)
        d.vk.FreeMemory(d.handle, memory, nullptr);
}
bool GpuBuffer::create(VkDeviceSize bytes, VkBufferUsageFlags usage, bool host) {
    if (buffer || !bytes)
        return false;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = bytes;
    ci.usage = usage;
    VkBuffer result{};
    if (!ok(d.vk.CreateBuffer(d.handle, &ci, nullptr, &result), "create buffer"))
        return false;
    // Keep creation transactional so an optional large allocation can
    // be retried with a smaller size after VK_ERROR_OUT_OF_DEVICE_MEMORY.
    GpuBuffer next(d);
    next.buffer = result;
    VkMemoryRequirements req;
    d.vk.GetBufferMemoryRequirements(d.handle, result, &req);
    bool bda = usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!allocate(d, req, host, bda, next.memory) ||
        !ok(d.vk.BindBufferMemory(d.handle, result, next.memory, 0), "bind buffer"))
        return false;
    void* mapping{};
    if (host && !ok(d.vk.MapMemory(d.handle, next.memory, 0, bytes, 0, &mapping), "map"))
        return false;
    next.ptr = mapping;
    if (bda) {
        VkBufferDeviceAddressInfo bi{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bi.buffer = result;
        next.address = d.vk.GetBufferDeviceAddress(d.handle, &bi);
        if (!next.address)
            return false;
    }
    size = bytes;
    address = next.address;
    std::swap(buffer, next.buffer);
    std::swap(memory, next.memory);
    std::swap(ptr, next.ptr);
    return true;
}

GpuImage::~GpuImage() {
    if (view)
        d.vk.DestroyImageView(d.handle, view, nullptr);
    if (image)
        d.vk.DestroyImage(d.handle, image, nullptr);
    if (memory)
        d.vk.FreeMemory(d.handle, memory, nullptr);
}
bool GpuImage::create(u32 w, u32 h, VkFormat fmt, u32 depth, VkImageUsageFlags extra) {
    if (image || !w || !h || !depth)
        return false;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = depth == 1 ? VK_IMAGE_TYPE_2D : VK_IMAGE_TYPE_3D;
    ci.format = format = fmt;
    ci.extent = size = {w, h, depth};
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.mipLevels = ci.arrayLayers = 1;
    ci.usage = extra | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
               VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!ok(d.vk.CreateImage(d.handle, &ci, nullptr, &image), "create image"))
        return false;
    VkMemoryRequirements req;
    d.vk.GetImageMemoryRequirements(d.handle, image, &req);
    if (!allocate(d, req, false, false, memory) ||
        !ok(d.vk.BindImageMemory(d.handle, image, memory, 0), "bind image"))
        return false;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image;
    vi.format = format;
    vi.viewType = depth == 1 ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_3D;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return ok(d.vk.CreateImageView(d.handle, &vi, nullptr, &view), "create image view");
}
void GpuImage::transition(VkCommandBuffer cb, VkImageLayout from, VkImageLayout to) const {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = from == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    d.vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                            nullptr, 0, nullptr, 1, &b);
}
Acceleration::~Acceleration() {
    if (handle)
        d.vk.DestroyAccelerationStructureKHR(d.handle, handle, nullptr);
}
bool Acceleration::create(VkDeviceSize size, VkAccelerationStructureTypeKHR type) {
    if (!storage.create(size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT))
        return false;
    VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    ci.buffer = storage.buffer;
    ci.size = size;
    ci.type = type;
    if (!ok(d.vk.CreateAccelerationStructureKHR(d.handle, &ci, nullptr, &handle), "create AS"))
        return false;
    VkAccelerationStructureDeviceAddressInfoKHR info{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    info.accelerationStructure = handle;
    address = d.vk.GetAccelerationStructureDeviceAddressKHR(d.handle, &info);
    return address != 0;
}

Kernel::~Kernel() {
    if (pipeline)
        d.vk.DestroyPipeline(d.handle, pipeline, nullptr);
    if (layout)
        d.vk.DestroyPipelineLayout(d.handle, layout, nullptr);
    if (set)
        d.vk.DestroyDescriptorSetLayout(d.handle, set, nullptr);
}
std::vector<u32> loadShader(const char* name) {
    auto path = binaryDir() / "shaders" / (std::string(name) + ".spv");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() < 20 || file.tellg() > 4000000 || file.tellg() % 4) {
        log("bad or missing shader %s.spv", name);
        return {};
    }
    std::vector<u32> code(size_t(file.tellg()) / 4);
    file.seekg(0);
    if (!file.read((char*)code.data(), code.size() * 4) || code[0] != 0x07230203)
        return {};
    return code;
}
bool Kernel::create(const char* name, std::initializer_list<VkDescriptorType> bindings, u32 bytes,
                    VkDescriptorSetLayout textures, std::span<const u32> linked,
                    const VkSpecializationInfo* specialization) {
    if (set || bindings.size() > limit || !d.vk.CmdPushDescriptorSetKHR)
        return false;
    std::vector<u32> loaded;
    if (linked.empty())
        loaded = loadShader(name);
    auto code = linked.empty() ? std::span<const u32>(loaded) : linked;
    if (code.empty())
        return false;
    types = bindings;
    std::array<VkDescriptorSetLayoutBinding, limit> bs{};
    for (u32 j = 0; j < types.size(); j++)
        bs[j] = {j, types[j], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    si.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    si.bindingCount = u32(types.size());
    si.pBindings = bs.data();
    if (!ok(d.vk.CreateDescriptorSetLayout(d.handle, &si, nullptr, &set), "create descriptors"))
        return false;
    pushSize = bytes;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    const VkDescriptorSetLayout sets[]{set, textures};
    li.setLayoutCount = textures ? 2 : 1;
    li.pSetLayouts = sets;
    if (bytes) {
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &range;
    }
    if (!ok(d.vk.CreatePipelineLayout(d.handle, &li, nullptr, &layout), "create pipeline layout"))
        return false;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = code.size() * 4;
    mi.pCode = code.data();
    VkShaderModule m{};
    if (!ok(d.vk.CreateShaderModule(d.handle, &mi, nullptr, &m), "load module"))
        return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.layout = layout;
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = m;
    ci.stage.pName = "main";
    ci.stage.pSpecializationInfo = specialization;
    auto result = d.vk.CreateComputePipelines(d.handle, nullptr, 1, &ci, nullptr, &pipeline);
    d.vk.DestroyShaderModule(d.handle, m, nullptr);
    return ok(result, name);
}
void pushDescriptors(Device& d, VkCommandBuffer cb, VkPipelineBindPoint point, VkPipelineLayout layout,
                     u32 index, std::span<const VkDescriptorType> types, std::span<const Arg> inputs) {
    constexpr auto limit = Kernel::limit;
    assert(types.size() == inputs.size() && types.size() <= limit);
    std::array<VkWriteDescriptorSet, limit> ws;
    std::array<VkWriteDescriptorSetAccelerationStructureKHR, limit> accels;
    for (u32 i = 0; i < types.size(); ++i) {
        auto& w = ws[i];
        w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = i;
        w.descriptorCount = 1;
        w.descriptorType = types[i];
        auto& a = inputs[i];
        if (w.descriptorType == Scene) {
            auto& desc = accels[i];
            desc = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
            desc.accelerationStructureCount = 1;
            desc.pAccelerationStructures = &a.as;
            w.pNext = &desc;
        } else if (w.descriptorType == SSBO || w.descriptorType == UBO) {
            w.pBufferInfo = &a.buffer;
        } else {
            w.pImageInfo = &a.image;
        }
    }
    d.vk.CmdPushDescriptorSetKHR(cb, point, layout, index, u32(types.size()), ws.data());
}
void Kernel::bind(VkCommandBuffer cb, std::span<const Arg> inputs, const void* push) const {
    assert(inputs.size() == types.size() && (!pushSize || push));
    d.vk.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    pushDescriptors(d, cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, types, inputs);
    if (pushSize)
        d.vk.CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize, push);
}
void Kernel::run(VkCommandBuffer cb, u32 gx, u32 gy, u32 gz, std::span<const Arg> inputs,
                 const void* push) const {
    bind(cb, inputs, push);
    d.vk.CmdDispatch(cb, gx, gy, gz);
}
void barrier(Device& d, VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags writes,
             VkPipelineStageFlags dst, VkAccessFlags reads) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = writes;
    b.dstAccessMask = reads;
    d.vk.CmdPipelineBarrier(cb, src, dst, 0, 1, &b, 0, nullptr, 0, nullptr);
}
void computeBarrier(Device& d, VkCommandBuffer cb) {
    barrier(d, cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}
void restoreCompute(Device& d, const Command& c) {
    if (!c.compute)
        return;
    d.vk.CmdBindPipeline(c.handle, VK_PIPELINE_BIND_POINT_COMPUTE, c.compute);
    for (u32 i = 0; i < c.csSets.slots.size(); i++) {
        const auto& slot = c.csSets.slots[i];
        if (slot.handle && slot.layout)
            d.vk.CmdBindDescriptorSets(c.handle, VK_PIPELINE_BIND_POINT_COMPUTE, slot.layout, i, 1,
                                       &slot.handle, u32(slot.offsets.size()), slot.offsets.data());
    }
}
} // namespace pt
