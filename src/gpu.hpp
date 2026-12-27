#pragma once
#include "state.hpp"
#include <span>

namespace pt {
// Layer-owned resources. All allocation and recording goes down the dispatch
// chain, never through the hooks that watch the engine.
struct GpuBuffer {
    Device& d;
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    VkDeviceAddress address{};
    VkDeviceSize size{};
    void* ptr{};
    explicit GpuBuffer(Device& d) : d(d) {}
    GpuBuffer(const GpuBuffer&) = delete;
    ~GpuBuffer();
    bool create(VkDeviceSize bytes, VkBufferUsageFlags usage, bool host = false);
    VkDescriptorBufferInfo descriptor() const { return {buffer, 0, size}; }
};

struct GpuImage {
    Device& d;
    VkImage image{};
    VkImageView view{};
    VkDeviceMemory memory{};
    VkFormat format{};
    VkExtent3D size{};
    explicit GpuImage(Device& d) : d(d) {}
    GpuImage(const GpuImage&) = delete;
    ~GpuImage();
    bool create(u32 w, u32 h, VkFormat fmt, u32 depth = 1, VkImageUsageFlags extra = 0);
    void transition(VkCommandBuffer cb, VkImageLayout from, VkImageLayout to) const;
    VkDescriptorImageInfo descriptor() const { return {nullptr, view, VK_IMAGE_LAYOUT_GENERAL}; }
};

struct Acceleration {
    Device& d;
    GpuBuffer storage{d};
    VkAccelerationStructureKHR handle{};
    VkDeviceAddress address{};
    explicit Acceleration(Device& d) : d(d) {}
    Acceleration(const Acceleration&) = delete;
    ~Acceleration();
    bool create(VkDeviceSize size, VkAccelerationStructureTypeKHR type);
};

inline constexpr auto SSBO = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
inline constexpr auto UBO = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
inline constexpr auto ReadImage = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
inline constexpr auto WriteImage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
inline constexpr auto Scene = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
struct Arg {
    VkDescriptorBufferInfo buffer{};
    VkDescriptorImageInfo image{};
    VkAccelerationStructureKHR as{};
    Arg() = default;
    Arg(VkDescriptorBufferInfo b) : buffer(b) {}
    Arg(VkDescriptorImageInfo i) : image(i) {}
    Arg(const GpuImage& x) : image(x.descriptor()) {}
    Arg(const GpuBuffer& x) : buffer(x.descriptor()) {}
    Arg(const Acceleration& x) : as(x.handle) {}
    Arg(const Descriptor& x) : buffer(x.buffer), image(x.image) {}
};
std::vector<u32> loadShader(const char* name);
void pushDescriptors(Device&, VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, u32,
                     std::span<const VkDescriptorType>, std::span<const Arg>);
struct Kernel {
    Device& d;
    static constexpr u32 limit = 32;
    std::vector<VkDescriptorType> types;
    VkDescriptorSetLayout set{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    u32 pushSize{};
    explicit Kernel(Device& d) : d(d) {}
    Kernel(const Kernel&) = delete;
    ~Kernel();
    bool create(const char* name, std::initializer_list<VkDescriptorType> bindings, u32 bytes = 0,
                VkDescriptorSetLayout textures = VK_NULL_HANDLE, std::span<const u32> linked = {},
                const VkSpecializationInfo* specialization = nullptr);
    void bind(VkCommandBuffer cb, std::span<const Arg> inputs, const void* push = nullptr) const;
    void run(VkCommandBuffer cb, u32 gx, u32 gy, u32 gz, std::span<const Arg> inputs,
             const void* push = nullptr) const;
    void run(VkCommandBuffer cb, u32 gx, u32 gy, std::initializer_list<Arg> inputs,
             const void* push = nullptr) const {
        run(cb, gx, gy, 1, inputs, push);
    }
};
void barrier(Device& d, VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags writes,
             VkPipelineStageFlags dst, VkAccessFlags reads);
void computeBarrier(Device& d, VkCommandBuffer cb);
void restoreCompute(Device&, const Command&);
constexpr u32 groups(u32 n, u32 width) {
    return (n + width - 1) / width;
}
} // namespace pt
