#pragma once
#include "instances.hpp"
#include <optional>

namespace pt {
struct Geometry;
struct TextureCache;

// Instanced depth draw with independent paint weights and three opacity maps.
constexpr Hash paintedCasterVertex = 0xae482965f1543ebbull;

struct Shape {
    u64 vertex{}, index{};
    u32 start{}, stride{}, first{}, indexSize{}, count{};
    int base{};
    bool cutout{};
    u32 tile{}, uvStart{}, uvStride{}, uvFormat{}, gridBytes{};
    u64 uv{}, terrain{}, paint{};
    u32 paintStart{}, paintStride{}, paintFormat{};
    bool unlitBlack{}, cameraCopy{}, cutaway{};
    bool operator==(const Shape&) const = default;
    u64 key() const;
};
struct ShapeHash {
    size_t operator()(const Shape& s) const { return size_t(s.key()); }
};

u64 placementKey(const Shape&, const VkTransformMatrixKHR&);

// Camera and shadow passes can submit the same object many times.
// Keep only the keys from this frame, reusing storage across frames.
class PlacementSet {
    std::vector<u64> buckets;
    size_t count{};
    bool zero{};
    void grow();

  public:
    void clear();
    bool insert(u64 key);
    size_t size() const { return count + zero; }
};

struct TerrainSource {
    struct Params {
        float invSize[2], scale, bias;
        float bounds[2], origin[2];
    } params{};
    VkDescriptorImageInfo height{}, holes{};
    u64 heightId{}, holesId{};
    u64 key() const;
};
struct Placement {
    Shape shape;
    VkBuffer vertices{}, indices{}, uv{}, paint{};
    u32 field{}, matrix{}; // byte offset in MatrixBatch plus one, or zero for host transforms
    bool wind{}, panelBend{}, treeCaster{};
    VkTransformMatrixKHR transform{}; // camera relative for view draws, absolute for caster observations
};

// Only the two large grass meshes with verified GPU instance blocks use
// short-lived feedback reuse. Keep the source identity independent of draw
// order, camera position and the order in which the game binds descriptors.
struct WindSource {
    Shape shape;
    u64 matrices{};
    VkDeviceSize offset{};
    u32 stride{};
    std::array<u64, 4> versions{};
    bool operator==(const WindSource&) const = default;
};
struct WindBatch {
    struct Job {
        u32 slot, base, count, tile;
        // A missing input denotes an unchanged BLAS. The transform then
        // places its previous camera-relative origin into the current view.
        std::optional<u32> input;
        std::array<float, 3> translation{};
        bool refit{};
    };
    WindSource source{};
    std::array<float, 3> anchor{};
    std::vector<Job> jobs;
    u64 frame{};
    Clock::time_point time{};
    u32 queued{}, triangles{};
};

struct MeshBatch {
    std::vector<Placement> entries;
    std::vector<InstanceMatrices::Job> markers;
    std::vector<u32> hostMarkers;
    std::unordered_set<u64> deviceVertices;
    MatrixBatch stream;
    std::vector<TerrainSource> fields;
    // The primary view keeps deformed positions from transform feedback.
    // These identities prevent duplicate rest-pose shadows in that view.
    std::vector<u64> animated;
    // Preserve feedback ownership across culling and draw reordering.
    u64 instanceBlock{};
    WindBatch wind;
    std::vector<u64> windPlacements;
    std::unordered_set<u64> unknownPose;
    std::array<float, 3> origin{};
    std::array<float, 12> cutPlanes{};
    bool cutRead{};
    bool cameraRead{};
    u32 staticTris{}, notMapped{}, unsupported{}, uncached{}, invalid{};
    u32 missingMatrices{}, missingAlpha{}, windTris{};
};
struct RigidPool {
    // Match instance_offset.hlsli. Auxiliary camera streams have exact,
    // unaligned triangle offsets. Static meshes start on a 64-triangle
    // boundary, so their tagged 24-bit IDs can address 64M triangles.
    static constexpr u32 smallBudget = 7 * 1024 * 1024;
    static constexpr u32 blockTag = 0xf00000;
    static constexpr u32 blockSize = 64;
    static constexpr u32 addressLimit = (0x1000000 - blockTag) * blockSize;
    static constexpr u32 blockIndex(u32 offset) { return blockTag + offset / blockSize; }
    Device& d;
    // BLAS addresses may be referenced by earlier command buffers.
    // Append storage in place and keep all blocks alive with the pool.
    struct Block : GpuBuffer {
        using GpuBuffer::GpuBuffer;
        VkDeviceSize next{};
    };
    std::vector<std::unique_ptr<Block>> storage;
    VkDeviceSize budget{}, committed{};
    Block* grow(VkDeviceSize bytes);
    Block* spaceFor(VkDeviceSize bytes);
    Kernel gather{d}, terrain{d};
    InstanceMatrices matrices{d};
    bool deviceTransforms = envInt("BG3PT_GPU_INSTANCES", 1);
    std::mutex mutex;
    u32 first{}, limit{}, cursor{}, maxInstances{};
    u32 pageTriangles = 8192;
    VkDeviceSize tail{};
    struct Slot {
        Shape shape{};
        VkAccelerationStructureKHR blas{};
        VkDeviceAddress address{};
        u64 seen{}, usable{}, requested{};
        VkDeviceSize scratch{};
        u32 offset{}, capacity{};
        bool ready{};
    };
    struct Observation {
        u64 frame{};
        std::shared_ptr<MeshBatch> batch;
    };
    struct Demand {
        u64 start{};
        Map<u64, bool> pages;
        std::unordered_set<u64> positions;
        u32 triangles{}, camera{}, terrain{}, alpha{}, distinct{};
        bool capped{};
    };
    std::unique_ptr<Demand> demand;
    void measureRequests(u64 frame, const MeshBatch&, bool caster);
    std::vector<Observation> casters;
    std::vector<std::unique_ptr<Slot>> slots;
    // Distinct meshes must coexist even if their lookup keys coincide.
    std::unordered_map<Shape, Slot*, ShapeHash> table;
    // The shadow pass frequently omits UVs and binds no diffuse maps.
    // Reuse a matching textured BLAS only for an unambiguous opaque mesh.
    struct Material {
        Slot* slot{};
        // Track the camera assignment separately from its last successful
        // use. A caster can stay visible to secondary rays indefinitely.
        u64 frame{}, shape{}, texture{}, used{};
        bool ambiguous{};
    };
    Map<u64, Material> materials;
    void rememberMaterial(const TextureCache&, Slot&, u64 frame);
    Slot* materialFor(TextureCache&, const Shape&, u64 frame);
    // Each object has enough BLAS and scratch storage for either opacity
    // class. A class change is always a new build, never an update.
    // Reuse storage across scans. Each bucket holds slots of one capacity
    // in 64-triangle units, with the least recently requested page first.
    // Freeze the priority on insertion. Draws may touch the live slot
    // again before we pop it, in which case acquire checks it again.
    struct Retired {
        Slot* slot;
        u64 touched;
        bool operator<(const Retired& other) const { return touched > other.touched; }
    };
    using Buckets = std::vector<std::vector<Retired>>;
    Buckets idle, standby;
    u64 idleFrame = ~0ull;
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    PlacementSet seen;
    u32 offscreen{}, offscreenTris{}, added{}, firstMiss{}, recycled{}, casterMiss{};
    bool useCasters = envInt("BG3PT_CASTERS", 1);
    bool useTerrain = envInt("BG3PT_TERRAIN", 1);
    explicit RigidPool(Device& d) : d(d) {}
    ~RigidPool();
    bool init(u32 start, u32 count, u32 instanceCount);
    bool collect(Geometry&, Command&, u32 vertices, u32 copies, u32 firstIndex, int base, u32 firstInstance);
    void observe(Geometry&, Command&);
    void upload(Geometry&, Command&, bool castersOnly);
    void assemble(Geometry&, Command&, u32 transientBase, std::optional<u32> opaqueBase);
    Slot* find(const Shape&);
    Slot* acquire(Geometry&, const Shape&, u64 frame, bool caster = false);
};
VertexLayout rigidLayout(const VkGraphicsPipelineCreateInfo&, Hash);
} // namespace pt
