#pragma once
#include "gpu.hpp"

namespace pt {
// Rows of an instanced vertex stream can live entirely in device memory.
// Only keep source handles until the end of their original pass. References
// used in a later frame point into the private GPU snapshot instead.
struct MatrixBatch {
    struct Copy {
        VkBuffer buffer;
        u64 serial;
        VkBufferCopy region;
    };
    std::vector<Copy> copies;
    u32 size{}, base{};
    bool acquired{};
};
struct InstanceMatrices {
    struct Job {
        u32 source, destination, mesh, bend;
        float offset[3], unused;
    };
    static_assert(sizeof(Job) == 32);
    Device& d;
    GpuBuffer snapshots{d}, work{d}, owners{d};
    Kernel transform{d};
    std::vector<Job> jobs;
    u32 bytes{}, used{}, visible{}, hashMask{};
    u64 frame = ~0ull;
    explicit InstanceMatrices(Device& d) : d(d) {}
    bool init(u32 capacity);
    bool acquire(Command&, MatrixBatch&, u64);
    void run(Command&, const GpuBuffer& instances, const GpuBuffer& vertices);
};
} // namespace pt
