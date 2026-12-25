#include "instances.hpp"
#include <bit>

namespace pt {
namespace {
constexpr auto copy = VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr auto read = VK_ACCESS_SHADER_READ_BIT;
constexpr auto write = VK_ACCESS_SHADER_WRITE_BIT;
} // namespace
bool InstanceMatrices::init(u32 capacity) {
    constexpr auto storage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    // A view can reference at most two preceding observations. Keep both
    // intact while different threads record this frame's geometry.
    bytes = capacity * 3 * 64;
    hashMask = std::bit_ceil(8u * capacity) - 1;
    return snapshots.create(3 * bytes, storage) && work.create(2 * capacity * sizeof(Job), storage) &&
           owners.create((hashMask + 1) * 4, storage) &&
           transform.create("instances", {SSBO, SSBO, SSBO, SSBO, SSBO}, 16);
}
bool InstanceMatrices::acquire(Command& c, MatrixBatch& input, u64 current) {
    if (!input.size || input.copies.empty())
        return false;
    if (frame != current) {
        frame = current;
        used = 0;
    }
    if (input.size > bytes - used)
        return false;
    input.base = u32(current % 3) * bytes + used;
    // Batch the ranges from a common instance buffer, including strided
    // attributes. Copy commands need no extra descriptors on game memory.
    Map<VkBuffer, std::vector<VkBufferCopy>> ranges;
    {
        std::shared_lock tracker(d.mutex);
        for (auto& copy : input.copies) {
            auto b = lookup(d.buffers, copy.buffer);
            if (!b || b->serial != copy.serial)
                return false;
            auto region = copy.region;
            region.dstOffset += input.base;
            auto& list = ranges[copy.buffer];
            if (!list.empty() && list.back().srcOffset + list.back().size == region.srcOffset &&
                list.back().dstOffset + list.back().size == region.dstOffset)
                list.back().size += region.size;
            else
                list.push_back(region);
        }
    }
    auto cb = c.handle;
    barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, copy,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    for (auto& [buffer, list] : ranges)
        d.vk.CmdCopyBuffer(cb, buffer, snapshots.buffer, u32(list.size()), list.data());
    input.copies.clear();
    input.acquired = true;
    used += input.size;
    return true;
}
void InstanceMatrices::run(Command& c, const GpuBuffer& instances, const GpuBuffer& vertices) {
    u32 count = u32(jobs.size());
    if (count <= visible)
        return;
    auto cb = c.handle;
    if (c.trace)
        d.trace.begin(d, c, "pt-instances", std::to_string(visible) + "+" + std::to_string(count - visible));
    barrier(d, cb, compute | copy, write | VK_ACCESS_TRANSFER_WRITE_BIT, copy, VK_ACCESS_TRANSFER_WRITE_BIT);
    d.vk.CmdFillBuffer(cb, owners.buffer, 0, VK_WHOLE_SIZE, ~0u);
    constexpr u32 chunk = 65536 / sizeof(Job);
    for (u32 j = 0; j < count; j += chunk)
        d.vk.CmdUpdateBuffer(cb, work.buffer, j * sizeof(Job), std::min(chunk, count - j) * sizeof(Job),
                             jobs.data() + j);
    // Panel corner positions come from the rigid mesh gather pass.
    barrier(d, cb, copy | compute, VK_ACCESS_TRANSFER_WRITE_BIT | write, compute, read | write);
    auto place = [&](u32 start, u32 n) {
        u32 p[] = {start, n, hashMask, 0};
        transform.run(cb, groups(n, 64), 1, {snapshots, work, owners, instances, vertices}, p);
    };
    if (visible) {
        place(0, visible);
        barrier(d, cb, compute, write, compute, read | write);
    }
    place(visible, count - visible);
    barrier(d, cb, compute, write, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    if (c.trace)
        d.trace.end(d, c);
}
} // namespace pt
