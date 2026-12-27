#pragma once
#include "mesh.hpp"
#include "textures.hpp"
#include <condition_variable>
#include <span>

namespace pt {
// Sample the dynamic BLAS at its last full build. A change in the
// spatial grouping of triangles can make a legal refit very slow.
struct RefitMonitor {
    Device& d;
    GpuBuffer anchors{d}, result{d};
    VkEvent done{};
    u64 generation{}, pending{}, lastReport{};
    bool enabled = envInt("BG3PT_REFIT_MONITOR", 1) != 0;
    struct Counts {
        u32 moved, distant, activated, retired;
    };
    Counts latest{};
    // Optional ownership trace. Measurements are consumed only after
    // the event, never by blocking a game worker or waiting for the queue.
    u32 traceSlots{}, sampleStride{128};
    u64 traceFrame{};
    struct Owner {
        u32 first, count, vertices, instance;
        u64 mesh, placement, vertexHash;
    };
    using Owners = std::vector<Owner>;
    std::shared_ptr<Owners> reference, previous;
    Owners current;
    void describe(const TextureBatch&, u32 base, u32 opaque, u32 masked, u32 check);
    void report(const Counts&);
    explicit RefitMonitor(Device& d) : d(d) {}
    ~RefitMonitor();
    bool init(u32 capacity);
    bool displaced(u32 triangles);
    u32 prepare(bool refit);
    void record(VkCommandBuffer);
};
// Independent BLAS ranges keep a visibility change in one grass patch
// from forcing a rebuild of every other visible patch.
struct WindPool {
    static constexpr u32 maxSlots = 56;
    struct Slot {
        u32 base{}, capacity{}, phase{}, count{};
        u64 seen{}, captured{};
        Clock::time_point time{};
        WindSource source;
        std::array<float, 3> anchor{}, origin{};
        bool ready{};
        VkDeviceSize buildBytes{}, updateBytes{};
        std::unique_ptr<Acceleration> tree;
    };
    std::array<Slot, maxSlots> slots;
    std::mutex mutex;
    u32 size{}, limit{}, period{};
    void init(Device&, u32 start, u32 budget, u32 interval, VkDeviceSize maxScratch, bool small);
    bool schedule(MeshBatch&, u32 triangles, u32 end, u32 available);
    void recorded(const WindBatch&);
};

struct Geometry {
    Device& d;
    TextureCache textures{d};
    GpuBuffer ranges{d};
    GpuBuffer stream{d}, scratch{d}, instance{d};
    Acceleration bottom{d}, transient{d}, newOpaque{d}, top{d};
    Kernel unpack{d}, coverageUV{d};
    RefitMonitor monitor{d};
    RigidPool pool{d};
    WindPool wind;
    u32 maxTriangles{}, maxCutouts{}, lastCutouts{}, maxTransient{}, transientTriangles{};
    FeedbackLayout layout;
    u32 maxNewOpaque{}, changedFrames{}, bottomCommands{};
    u32 splitLimit{}, transientLimit{}, refreshLimit{12};
    VkDeviceSize sceneBuildBytes{}, sceneUpdateBytes{}, maskedBuildBytes{}, opaqueBuildBytes{};
    bool batchBuilds = envInt("BG3PT_BATCH_BLAS", 1) != 0;
    bool ordered = envInt("BG3PT_ORDERED_XFB", 1) != 0;
    bool splitOpaque = envInt("BG3PT_SPLIT_OPAQUE", 1) != 0;
    bool stableWind = envInt("BG3PT_STABLE_WIND", 1) != 0;
    bool stablePoses = envInt("BG3PT_STABLE_POSES", 1) != 0;
    VkDeviceSize clipOffset() const { return VkDeviceSize(maxTriangles + maxCutouts) * 24; }
    u32 lastPrimitives{}, age{};
    u64 lastSignature{};
    std::atomic<u64> ready{};
    explicit Geometry(Device& d) : d(d) {}
    bool init(u32 capacity);
    bool recoverUV(Command&, u32 vertices, u32 instances, u32 first, int offset, u32 dst);
    void uploadUV(Command&);
    void retryCoverage(Command&);
    bool transientDraw(const Command::Raster&, bool cutout, u32 vertices, u32 triangles) const;
    void capture(Command&, u32 vertices, u32 instances, u32 first, int offset, u32 firstInstance,
                 bool indexed);
    void finish(Command&);
    void build(Command&);
};

struct Inputs {
    u32 width{}, height{};
    u64 diffuseSerial{}, specularSerial{};
    Descriptor lighting, camera, viewport, params, scale, clusters, indices, lights, projectors;
    Descriptor normal, base, material, fiber, depth, diffuse, specular;
    Descriptor solarMask[2];
    static constexpr u32 profileBytes = 256 * 64;
    Descriptor profiles;
    bool resolve(Device& d, const BoundSets& bound, const BoundSets* next = nullptr,
                 const BoundSets* third = nullptr);
};

struct Guides {
    Device& d;
    GpuImage diffuse{d}, specular{d}, normal{d}, distance{d};
    GpuImage motion{d}, emission{d};
    u32 width{}, height{};
    bool initialized{}, motionValid{}, emissionValid{};
    explicit Guides(Device& d) : d(d) {}
    bool create(u32 w, u32 h);
    void begin(VkCommandBuffer);
    void end(VkCommandBuffer);
};
struct CameraSnapshot {
    float view[16]{}, projection[16]{};
    float position[3]{}, jitter[2]{};
    u64 frame{};
    bool read(const std::byte*, u64);
    bool same(const CameraSnapshot&) const;
    struct Motion {
        float distance2{}, cosine{};
        bool cut{}, skyCut{};
    };
    Motion since(const CameraSnapshot& previous) const;
};
// The depth, motion and G-buffer workers can publish a view before the
// lighting worker. Only use sources confirmed against the previous
// frame and reject conflicting views within a pass or across passes.
struct EarlyCamera {
    enum Source { Depth, GBuffer, Motion, Count };
    void observe(Source, const CameraSnapshot&);
    void confirm(const CameraSnapshot&);
    bool get(u64 frame, CameraSnapshot&);
    void clear();

  private:
    struct Sample {
        CameraSnapshot camera;
        u64 confirmed{};
        bool conflict{};
    };
    std::mutex mutex;
    std::array<Sample, Count> samples{};
    u64 last{};
};
struct History {
    Device& d;
    GpuBuffer direct{d}, indirect{d};
    explicit History(Device& d) : d(d) {}
    bool create(u32 w, u32 h, u32 x, u32 y);
};
struct LightingProbe {
    Device& d;
    GpuBuffer samples{d}, records{d}, sections{d}, medium{d};
    std::array<u32, 8> mediumHeader{};
    void captureMedium(Command&);
    VkSampler historySampler{};
    Kernel detail{d};
    u32 detailBytes{}, sectionBytes{};
    bool readSections = envInt("BG3PT_PROBE_VOLUME") != 0;
    void captureDetail(VkCommandBuffer, const Inputs&, u32);
    Map<u32, Shape> instanceShapes;
    Kernel read{d}, reference{d}, blockers{d}, transport{d}, volume{d};
    VkEvent done{}, volumeDone{}, mediumDone{};
    VkCommandBuffer captureBuffer{};
    bool pendingVolume{};
    u64 frame{};
    explicit LightingProbe(Device& d) : d(d) {}
    ~LightingProbe();
    bool init();
    void capture(Command&, const Inputs&, Geometry&, History&, const Arg& motion, const GpuBuffer& work,
                 const std::array<Arg, 32>& resolve, const void* push);
    void captureReference(Command&);
    static constexpr u32 seriesFrames = 64, seriesBytes = 64 * 36 * 16 * 2;
    static constexpr u32 motionBytes = 64 * 36 * 16;
    GpuBuffer series{d};
    std::array<VkEvent, seriesFrames> seriesDone{};
    u64 seriesStart{}, seriesFirst{};
    u32 seriesCount{}, seriesMode{};
    bool seriesInvalid{};
    bool beginSeries(u64, u32);
    bool finishSeries(u64);
    void captureVolume(Command&, bool baseline, bool sequence = false);
    void finish(VkCommandBuffer);
    void flush(u64 capture);
};
struct Restir {
    // Shared layout of Constants in scene.hlsli.
    struct Push {
        u32 width, height, frame, history;
        float previousOrigin[3];
        u32 mode;
        u32 tilesX, tilesY, strideX, strideY;
        u32 cells, listSize, lightCount, projectorCount;
        u32 candidates, spatial, flags, alphaBase;
        u32 cookieCount;
        float previousForward[3];
        float previousRight[4], previousUp[4];
    };
    static_assert(sizeof(Push) == 128);
    // Shared push constants for the coarse reconstruction and final fog grid.
    struct FogFilter {
        u32 flags{}, frame{};
        float settling{}, detail{};
    };
    struct MediumField : GpuImage {
        GpuBuffer paths;
        GpuImage indirect, filtered[2];
        explicit MediumField(Device& d)
            : GpuImage(d), paths(d), indirect(d), filtered{GpuImage(d), GpuImage(d)} {}
    };
    Device& d;
    Kernel giPrepare{d}, giFinish{d}, giPrepareFull{d}, giFinishFull{d};
    Kernel indirect{d}, resolve{d}, resolveFull{d}, refine{d}, continuation{d};
    Kernel volume{d}, volumeFilter{d}, emitters{d};
    std::shared_ptr<MediumField> fogField;
    Kernel volumeGI{d}, volumeSmooth{d}, volumeMedium{d};
    std::shared_ptr<GpuImage> fogMaterial;
    VkCommandBuffer mediumCommand{};
    VkImageView mediumLimit{};
    VkExtent3D mediumSize{};
    u32 mediumPass{};
    u32 scatterRadius = u32(std::clamp(envInt("BG3PT_VOLUME_SCATTER_RADIUS", 12), 0, 32));
    Kernel scatter{d}, atmosphere{d}, clouds{d}, cloudFilter{d}, aerial{d}, solarMask{d};
    Kernel exposureMeter{d};
    u32 meterLevel = u32(std::clamp(envInt("BG3PT_METER", 2), 0, 3));
    bool meter(Command& c);
    bool authoredClouds = envInt("BG3PT_AUTHORED_CLOUDS", 1) != 0;
    void projectSun(VkCommandBuffer cb, Geometry& geo, const Inputs& v);
    GpuImage viewAir{d};
    struct Backdrop {
        VkDescriptorImageInfo image{};
        u64 serial{}, frame{};
    } backdrops[2];
    void rememberSky(Command&);
    GpuBuffer cloudHistory[2]{GpuBuffer(d), GpuBuffer(d)};
    VkSampler linearRepeat{};
    u64 cloudFrame{}, cloudSerial{};
    u32 cloudPass{}, cloudWidth{}, cloudHeight{}, cloudMode{};
    bool cloud(Command&, Geometry&, u32);
    VkSampler linearClamp{};
    u64 fogSerial{};
    u32 fogPass{}, cookieCount{}, fogMotion{};
    bool permitHistory{}, cameraCut{};
    u32 weatherFlags{};
    GpuBuffer parameters{d}, work{d};
    History history[2]{History(d), History(d)};
    u32 width{}, height{}, tilesX{}, tilesY{}, strideX{}, strideY{};
    u32 pass{}, lastMode{}, spatial{}, candidates{};
    CameraSnapshot previous{};
    Descriptor lastDepth{};
    explicit Restir(Device& d) : d(d) {}
    ~Restir();
    int giReuse = std::clamp(envInt("BG3PT_GI_REUSE", 2), 0, 3);
    // Per-source intensity in eighths. The shader also checks the title sky.
    u32 colonyLights = envInt("BG3PT_COLONY_LIGHTS", 1) ? (5u | (5u << 5) | (6u << 10) | (20u << 15)) : 0;
    u32 forgeLights = envInt("BG3PT_FORGE_LIGHTS", 1) ? (5u | (2u << 5) | (6u << 10) | (6u << 15)) : 0;
    u32 menuLights = envInt("BG3PT_MENU_LIGHTS", 1) ? (7u | (8u << 5) | (9u << 10) | (8u << 15)) : 0;
    // Independent controls for isolating the two atmospheric contributions in a trace.
    bool volumeLighting = true, aerialLighting = true;
    bool interleave = envInt("BG3PT_VOLUME_INTERLEAVE", 1) != 0;
    bool split = envInt("BG3PT_VOLUME_SPLIT", 1) != 0;
    int volumeMode = 8;
    bool multipleSky = envInt("BG3PT_MULTI_SKY", 1) != 0;
    int hazePercent = std::clamp(envInt("BG3PT_HAZE_PERCENT", 12), 0, 50);
    bool bounceGrid = envInt("BG3PT_BOUNCE_GRID", 1) != 0;
    bool multiBounce = envInt("BG3PT_SECOND_BOUNCE", 1);
    bool roulette = envInt("BG3PT_ROULETTE", 1) != 0;
    bool edgeReuse = envInt("BG3PT_EDGE_REUSE", 1) != 0;
    bool sampleGlossy{}, glossyRoulette{};
    bool compact = envInt("BG3PT_COMPACT", 1) != 0;
    bool queueGI = envInt("BG3PT_QUEUE_GI", 1) != 0;
    bool hasGIQueue{}, resolveTiles3{};
    bool create(u32 w, u32 h, bool performance = false);
    bool pilotLayoutMatches() const {
        // A live stride change can invalidate the baked pilot coordinates.
        return !resolveTiles3 || (strideX == 3 && strideY == 3);
    }
    bool specializedGI() const {
        // Both shaders must agree on which pixel owns each queued path.
        return giReuse == 2 && spatial == 1 && pilotLayoutMatches() && giPrepareFull.pipeline &&
               giFinishFull.pipeline;
    }
    const Kernel& resolveKernel(int mode, u32 rig) const {
        // Match standardResolve in scene, direct and area. Keep custom
        // budgets and supplementary emitters on the dynamic path.
        const bool standard = mode == 8 && !rig && candidates == 4 && spatial == 1;
        return standard && pilotLayoutMatches() && resolveFull.pipeline ? resolveFull : resolve;
    }
    bool prepareMedium(Command&);
    bool fog(Command&, Geometry&);
    bool assign(Command&);
    void run(Command&, const Inputs&, Guides&, Geometry&, const CameraSnapshot&, int mode, bool rr,
             bool reset);
};
struct Forward {
    Device& d;
    std::mutex mutex;
    VkDescriptorSetLayout set{};
    struct Module {
        std::once_flag link;
        VkShaderModule handle{};
    };
    Map<u64, Module> modules;
    std::array<std::mutex, 4> compilers;
    std::vector<u32> library, particle;
    bool enabled = envInt("BG3PT_FORWARD", 1);
    std::atomic<u32> draws{}, missed{};
    std::atomic<bool> canCopyScene{};
    explicit Forward(Device& d) : d(d) {}
    ~Forward();
    std::shared_ptr<ForwardLayout> extend(const VkPipelineLayoutCreateInfo&);
    std::shared_ptr<ForwardVariant> create(const VkGraphicsPipelineCreateInfo&, VkPipelineCache);
    std::shared_ptr<ForwardVariant> createReplacement(const VkGraphicsPipelineCreateInfo&, VkPipelineCache,
                                                      u32 stage, Hash);
    bool bind(Command&, const Restir&, const Geometry&);
};
struct Targets {
    Guides guides;
    Restir restir;
    CameraSnapshot camera;
    explicit Targets(Device& d) : guides(d), restir(d) {}
};
// Pace the actual present call. Do not accumulate a backlog of deadlines
// over a loading screen, a stalled frame or a change of refresh target.
struct FramePacer {
    Clock::time_point next{};
    u32 activeRate{}, waitUs{};
    Clock::time_point advance(Clock::time_point now, u32 rate) {
        waitUs = 0;
        if (!rate || rate != activeRate || next == Clock::time_point{})
            next = now;
        activeRate = rate;
        if (!rate)
            return now;
        auto interval = std::chrono::round<Clock::duration>(std::chrono::nanoseconds(1'000'000'000 / rate));
        if (now > next + interval / 4)
            next = now;
        auto result = std::max(now, next);
        next += interval;
        return result;
    }
};
// Depth and colour command buffers are recorded by independent workers.
// Never read a worker's mutable tables. Wait only for a pending first-use
// material, and never while holding the device or geometry mutex.
struct DepthCoverage {
    using Inputs = Command::Cutouts;
    std::mutex mutex;
    std::condition_variable published;
    std::shared_ptr<const Inputs> completed;
    std::weak_ptr<Inputs> pending;
    u64 recording{};
    std::shared_ptr<Inputs> begin(u64 frame);
    void finish(const std::shared_ptr<Inputs>&);
    std::shared_ptr<const Inputs> read(u64 frame, std::chrono::microseconds budget = {},
                                       std::span<const TextureBatch::Pending> draws = {});
};
struct Renderer {
    Device& d;
    FramePacer pacer;
    u32 frameLimit = std::clamp(envInt("BG3PT_FRAME_LIMIT"), 0, 1000);
    void pace();
    std::mutex mutex;
    std::atomic<int> mode{8};
    std::atomic<bool> enabled{false};
    bool cull = envInt("BG3PT_CULL", 1);
    // Diagnostic runs can request unfiltered lighting on a secondary GPU.
    bool raw = envInt("BG3PT_RAW") && !envInt("BG3PT_RR", 1);
    std::atomic<u32> shadowDraws{}, removedPasses{}, removedCompute{}, replacedVolume{};
    std::atomic<bool> failed{false};
    std::atomic<u64> inputSize{};
    std::atomic<u64> lightingFrame{};
    std::atomic<u64> diffuseSerial{}, specularSerial{}, assignmentCounter{};
    std::atomic<u32> replacements{}, drops{};
    std::atomic<u32> inputWarnings{};
    bool shouldReportInputs(const Command& c) {
        return c.trace || (lightingFrame.load() && inputWarnings.fetch_add(1) < 16);
    }
    Forward forward{d};
    Geometry geo{d};
    DepthCoverage coverage;
    std::shared_ptr<Targets> active;
    bool performance{};
    u64 generation{};
    Kernel inspect{d};
    Kernel guidesKernel{d};
    std::mutex guideMutex;
    EarlyCamera earlyCamera;

    std::atomic<bool> useRR{false};
    std::atomic<bool> rrActive{false};
    std::atomic<u64> resetFrame{};
    bool recordGuides(Command&, const Inputs&);
    void copyMotion(Command&);
    struct SkyTarget {
        VkImage image{};
        u64 serial{}, frame{};
    } sky;
    std::mutex skyMutex;
    bool initialized{};
    explicit Renderer(Device& d) : d(d) { mode = envInt("BG3PT_MODE", 8); }
    u64 resolution(u32 w, u32 h, bool rr, u32 outputW = 0, u32 outputH = 0, u64 expected = 0);
    void disable(u64 epoch);
    bool matches(u32 w, u32 h) const { return inputSize.load() == ((u64(w) << 32) | h); }
    void beginPass(Command&);
    void endPass(Command&);
    void bind(Command&, VkPipelineBindPoint, VkPipeline);
    bool beginDraw(Command&, u32 count, u32 instances, u32 first = 0, int offset = 0, u32 firstInstance = ~0u,
                   bool indexed = false);
    void endDraw(Command&);
    bool dispatch(Command&, bool indirect, VkDeviceSize offset, VkBuffer arguments = VK_NULL_HANDLE,
                  VkExtent3D counts = {});
    bool replacesClear(VkImage image) const;
    bool replacesFill(VkBuffer buffer) const;
    void present();
    void render(Command&, const Inputs&);
};

struct PipelinePatch {
    Device& d;
    std::vector<VkGraphicsPipelineCreateInfo> patched;
    std::vector<std::vector<VkPipelineShaderStageCreateInfo>> stages;
    std::vector<VkShaderModule> temporary;
    std::vector<bool> uv;
    explicit PipelinePatch(Device& d) : d(d) {}
    ~PipelinePatch();
    const VkGraphicsPipelineCreateInfo* apply(u32 count, const VkGraphicsPipelineCreateInfo* infos);
};
} // namespace pt
