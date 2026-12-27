#pragma once
#include "gpu.hpp"
#include <tuple>

namespace pt {
struct TextureBatch {
    struct Update {
        VkDescriptorBufferInfo metadata;
        VkDescriptorImageInfo page, pool;
        struct Parameters {
            float rect[4];
            u32 table, cutoff, size;
        } params;
        u32 slot;
        bool panel{}, foliage{};
        struct Foliage {
            float mask[4], colour[3];
            u32 kind;
            float tints[3][4];
            u32 width;
        } leaves{};
        struct Stone {
            float tint[3], primary;
            float secondary, detail, blendBias, blendPower;
            float bedBias, bedPower, minimum, maximum;
            u32 kind, width;
        } stone{};
        VkDescriptorImageInfo third{}, weight{}, noise{};
    };
    // The global sampled image set stays live for this command buffer.
    // Only the baked diffuse tiles persist across frames.
    struct Ground {
        struct Params {
            float scale[2], origin[2], windows[2][4];
            u32 count, width, baseLayer = 255;
            float transition = 1;
        } params{};
        struct Patch {
            float x, z;
            u32 slot;
        };
        VkDescriptorBufferInfo layers{};
        VkDescriptorImageInfo weights{}, indices[2]{};
        BoundSets::Slot textures;
        Kernel* kernel{};
        std::array<u32, Set::materialLimit / 32> readable{};
        std::vector<Patch> patches;
    };
    std::vector<Ground> grounds;
    struct Coordinates {
        VkDescriptorBufferInfo indices, uv;
        struct Layout {
            u32 first, indexSize;
            int32_t base;
            u32 vertices, total, outputStart, uvStart, uvStride, format, maxUV;
            u32 paintedTile{};
            float scale{};
        } layout;
    };
    std::vector<Coordinates> coordinates;
    struct Sheet {
        VkDescriptorImageInfo albedo, erosion, gradient, silhouette;
        float start[2], span[2];
        u32 slot;
        float scale[2]{1, 1};
        bool dissolve{};
    };
    std::vector<Sheet> sheets;
    struct Albedo {
        Kernel* kernel{};
        VkDescriptorBufferInfo material{};
        VkDescriptorImageInfo images[16]{}, samplers[2]{};
        u32 slot{};
    };
    std::vector<Albedo> colours;
    struct MapJob {
        Kernel* kernel{};
        VkDescriptorBufferInfo globals{};
        std::shared_ptr<const Command::CoverageFunction> function;
        VkDescriptorImageInfo noise{}, mask{};
        u32 first{}, attribute{}, count{};
        float low[3]{}, high[3]{};
    };
    u32 attributeCount{};
    std::vector<MapJob> maps;
    struct Range {
        u32 end, tile;
        // A late zero-opacity result must yield new degenerate triangles,
        // even on a full build with no previous vertex positions.
        bool empty{};
    };
    // A worker recording colour can get ahead of the first depth draw.
    // Keep only bindings read by the coverage paths, until this pass ends.
    struct Pending {
        u32 range, start, vertices, copies, first, instance;
        int offset;
        bool indexed;
        std::array<BoundSets::Slot, 2> sets;
        decltype(Command::vertices) verticesBound;
        decltype(Command::vertexOffsets) vertexOffsets;
        VkBuffer indices;
        VkDeviceSize indexOffset;
        VkIndexType indexType;
        VkPipeline graphics;
        u64 key;
        VertexLayout layout;
        Command::AlphaSource source;
        bool uv, particles, dissolve, foliage, strands, leafAtZero, alphaTest;
        TextureLayout texture;
        u32 ordinal, attribute;
        size_t event{}, text{}, length{};
    };
    std::vector<Pending> pending;
    u32 recovered{};
    void defer(const Command&, u32 start, u32 vertices, u32 copies, u32 first, int offset, u32 instance,
               bool indexed);
    std::vector<Update> updates;
    std::vector<Range> ranges[2];
    // Output intervals are sorted by mesh to keep primitive ownership
    // stable when BG3 changes draw order. Only the input stream moves.
    struct Draw {
        u32 first, count, allocated, vertices, index, instance;
        u64 mesh;
        bool transient{};
        u64 placement{}, vertexHash{};
        auto topology() const { return std::tuple(~allocated, vertices, index, placement); }
    };
    struct Interval {
        u32 end, tile, shift, validEnd;
    };
    static_assert(sizeof(Interval) == 16);
    std::vector<Draw> input[2];
    u64 order();
    std::vector<Interval> intervals(u32 alphaBase, bool ordered) const;
    u32 mapped{}, masked{}, alpha{}, missing{}, skipped{};
    void track(u32 first, u32 count, bool cutout, u32 tile);
};

// Keep triangle indices stable across small changes to camera visibility.
// A removed draw becomes finite degenerate triangles until the next rebuild.
// Added draws go into short, independently built streams of the same opacity.
struct FeedbackLayout {
    static constexpr u32 batchTriangles = 4096;
    using Draw = TextureBatch::Draw;
    std::vector<Draw> base[2];
    u32 entered[2]{}, hidden{};
    RebuildCause failure{};
    // Changing visibility alone is cheap when the remaining triangles
    // stay together. After a large displacement, keep refits conservative
    // until the monitor has seen two seconds of stable builds at 60 FPS.
    static constexpr u32 recoveryFrames = 120;
    u32 stableFrames = recoveryFrames;
    int changeLimit = -1;
    void observeMotion(bool displaced) {
        if (displaced)
            stableFrames = 0;
        else if (stableFrames < recoveryFrames)
            ++stableFrames;
    }
    u32 changePermille() const {
        if (changeLimit >= 0)
            return u32(changeLimit);
        return stableFrames < recoveryFrames ? 10u : 125u;
    }
    void remember(const TextureBatch* batch);
    bool fit(TextureBatch& batch, u32 opaque, u32 masked, u32 maxNewOpaque, u32 maxNewMasked);
};

// A GPU-only material atlas. Index 0 selects a geometric fallback.
// Reserve the high-resolution part of the cache for alpha-tested surfaces.
struct TextureCache {
    static constexpr u32 large = 256, small = 1024, limit = large + small;
    Device& d;
    GpuBuffer atlas{d}, groundViews{d};
    // Tile 2047 is outside the static, panel and terrain ranges. It selects
    // a per-triangle opacity map in the feedback's auxiliary channel.
    static constexpr u32 mapTile = 2047, mapBytes = 36 * 3, mapLimit = 256;
    static constexpr VkDeviceSize parameterStride = 256;
    GpuBuffer attributes{d}, controls{d};
    std::mutex mapMutex;
    Map<Hash, std::unique_ptr<Kernel>> mapKernels;
    struct AlbedoPipeline {
        std::unique_ptr<Kernel> kernel;
        u32 active{};
    };
    Map<Hash, AlbedoPipeline> albedo;
    u32 albedoTile(Command&, const Shader&);
    void bakeAlbedo(Command&, const TextureBatch::Albedo&);
    u32 makeMap(Command&, u32 first, u32 count);
    void bakeMaps(Command&, VkDescriptorBufferInfo coordinates, VkDescriptorBufferInfo projected);
    struct GroundKernels {
        std::unique_ptr<Kernel> variants[2];
    };
    Map<std::shared_ptr<Layout>, GroundKernels> groundKernels;
    Kernel projectedMask{d}, project{d}, cookie{d}, sheet{d}, panel{d}, foliage{d}, stone{d};
    VkSampler clamp{}, repeat{};
    static constexpr u32 sheetCount = 16, skyTile = sheetCount + sheetCount / 4 + 1, reserved = skyTile;
    void rememberSheet(Command&, u64);
    struct FoliageInput {
        u64 frame{};
        float controls[10]{};
        bool ambiguous{};
    };
    // Depth and colour command buffers are recorded concurrently. Keep
    // short-lived CPU metadata only. Every referenced GPU resource is
    // checked against its current generation before it can enter a job.
    static constexpr u64 coverageLifetime = 240;
    Map<u64, FoliageInput> leaves;
    Map<u64, Command::AlphaInput> depthMaterials, transmissionMasks;
    std::vector<Command::AlphaInput> scrollingMasks;
    void matchScrolling(Command&);
    void transmission(Command&, u64 mesh);
    Map<u64, Command::SheetInput> sheetInputs;
    std::unordered_set<Hash> reportedMasks;
    bool traceMasks = envInt("BG3PT_TRACE_MASKS") != 0;
    Map<u64, Clock::time_point> pendingMasks;
    void missingMask(Command&, bool space, u32 originalTile = 0);
    void rememberFoliage(Command&, u64);
    void rememberCutaway(Command&, u64, u32 copies, u32 first);
    void applyCutaway(Command&, size_t start, u32 copies, u32 first);
    static VkDeviceSize cutawayOffset() { return offset(skyTile) + 32752u * 4u; }
    void rememberAlpha(Command&, u64, u32 copies = 1, u32 first = 0);
    void matchAlpha(Command&, u32 copies = 1, u32 first = 0);
    u32 findSheet(Command&, u32, u32);
    void bakeSheet(Command&, const TextureBatch::Sheet&);
    ~TextureCache();
    // Reserve the first 8.5 MiB for colour masks and their volume mips,
    // followed by a sparse descriptor-to-tile map (see atlas_layout.hlsli).
    static constexpr u32 cookieBytes = 4 * (256 * 256 + 64 * 64);
    static constexpr u32 cookieTable = cookieBytes * ProjectorImages::tiles;
    struct CookieSlot {
        u64 serial{};
        VkImageView view{};
    };
    std::array<CookieSlot, ProjectorImages::tiles> cookies{};
    std::vector<u32> cookieOffsets, nextOffsets;
    u32 uploadCookies(Command&, VkSampler);
    bool enabled = envInt("BG3PT_TEXTURES", 1);
    static constexpr u32 keepFrames = 16;
    struct Slot {
        u64 key{}, seen{}, updated{};
        bool ready{};
        u64 revision{};
    };
    std::mutex mutex;
    std::vector<Slot> slots;
    Map<u64, u32> ids;
    explicit TextureCache(Device& d) : d(d) {}
    bool init(bool tiny);
    u32 find(Command&);
    u32 acquire(u64 key, bool masked, u64 frame, bool packed = false);
    void terrain(Command&, size_t first, u32 count);
    void bakeGround(Command&, TextureBatch::Ground&);
    void upload(Command&);
    static VkDeviceSize offset(u32 slot);
    static u32 width(u32 slot) { return slot <= large ? 256 : 128; }
};
} // namespace pt
