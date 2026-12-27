#pragma once
#include "dispatch.hpp"
#include "hash.hpp"
#include "program.hpp"
#include "spirv.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace pt {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using u32 = uint32_t;
using u64 = uint64_t;
using Hash = uint64_t;

template <class K, class V> using Map = std::unordered_map<K, V>;
template <class M, class K> const typename M::mapped_type* lookup(const M& map, K key) {
    auto it = map.find(key);
    return it != map.end() ? &it->second : nullptr;
}
template <class T> inline unsigned long long id(T v) {
    return (unsigned long long)(uintptr_t)v;
}
template <class Handle> void* dispatchKey(Handle h) {
    return *reinterpret_cast<void* const*>(h);
}

const fs::path& dataDir();
const fs::path& binaryDir();
void log(const char* fmt, ...);
int envInt(const char* name, int fallback = 0);
struct Device;
struct GpuImage;
struct LightingProbe;
struct Renderer;
struct Targets;
Device& deviceFor(void* key);
template <class Handle> Device& dev(Handle handle) {
    return deviceFor(dispatchKey(handle));
}

struct Shader {
    Hash hash{};
    bool cutout{}, forward{};
    TextureLayout texture{};
    std::vector<u32> code;
};
struct ForwardLayout {
    Device& d;
    VkPipelineLayout layout{};
    u32 index{};
    explicit ForwardLayout(Device& d) : d(d) {}
    ~ForwardLayout();
};
struct ForwardVariant {
    std::shared_ptr<ForwardLayout> interface;
    VkPipeline pipeline{}, emissionOnly{};
    ~ForwardVariant();
};
struct VertexLayout {
    enum Source : uint8_t { Dynamic, Instances, Translated, Uniform, Heightfield, Deformed } kind{};
    u32 position{}, offset{}, stride{};
    u32 matrices{}, matrixOffset{}, matrixStride{}, parameter{};
    u32 uv{}, uvOffset{}, uvStride{}, uvFormat{};
    bool wind{};
};
struct MeshBatch;
struct TextureBatch;
struct ParticleInput {
    u32 binding{}, offset{}, stride{};
    VkFormat format{};
    VkVertexInputRate rate{};
};
struct Pipeline {
    VkPipelineLayout layout{};
    std::shared_ptr<Shader> vs, fs, cs;
    u32 topology{};
    VertexLayout vertexLayout;
    ParticleInput color;
    bool feedback{}, hasUV{};
    std::shared_ptr<ForwardVariant> forward;
    Hash fragment() const { return fs ? fs->hash : 0; }
    Hash vertex() const { return vs ? vs->hash : 0; }
    Hash compute() const { return cs ? cs->hash : 0; }
};
struct Image {
    u64 serial{};
    VkFormat format{};
    VkExtent3D size{};
    VkImageUsageFlags usage{};
    u32 mips{}, layers{};
    VkDeviceMemory memory{};
    VkDeviceSize offset{};
};
struct View {
    VkImage image{};
    VkFormat format{};
    VkImageSubresourceRange range{};
    VkImageViewType type{};
};
struct Buffer {
    u64 serial{};
    VkDeviceSize size{};
    VkBufferUsageFlags usage{};
    VkDeviceMemory memory{};
    VkDeviceSize offset{};
    u64 writes{};
    bool writable{};
};
struct MappedRange {
    VkDeviceSize available{};
    bool uncached{};
};
struct Memory {
    VkDeviceSize size{};
    std::byte* ptr{};
    VkDeviceSize mapOffset{}, mapSize{};
    u64 mappings{};
    bool uncached{};
};
struct RenderPass {
    std::vector<VkAttachmentDescription> attachments;
    std::vector<uint32_t> colors;
    u32 depth = VK_ATTACHMENT_UNUSED;
    u32 subpasses{};
    bool gbuffer() const;
};
struct Framebuffer {
    u32 width{}, height{};
    std::vector<VkImageView> attachments;
    std::array<VkImageView, 4> gbuffer{};
    u64 fiberSerial{};
    // Multiple command buffers can record under the device's shared lock.
    mutable std::atomic<u64> recordedFrame{};
};
struct Descriptor {
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
    VkDescriptorImageInfo image{};
    VkDescriptorBufferInfo buffer{};
};
struct Layout {
    std::vector<u32> dynamics;
    u32 materialCount{};
    VkDescriptorSetLayout materialLayout{};
    VkShaderStageFlags materialStages{};
};
// Shared between deferred, volume and forward lighting. The deferred
// descriptor array (set 1, binding 45) carries the projector colour masks.
struct ProjectorImages {
    // Logical indices also count cubemaps. Only live 2D views need tiles.
    static constexpr u32 binding = 45, limit = 8192, tiles = 32;
    std::vector<VkDescriptorImageInfo> images;
    u32 reserveRange(u32 first, u32 count) {
        if (first >= limit || !count)
            return 0;
        count = std::min(count, limit - first);
        if (images.size() < first + count)
            images.resize(first + count);
        return count;
    }
};
struct Set {
    VkDescriptorPool pool{};
    std::shared_ptr<Layout> layout;
    Map<u32, Descriptor> bindings;
    std::unique_ptr<ProjectorImages> masks;
    // Terrain layer records index the shared texture array at 2:32.
    // Allocate storage lazily and mirror only the populated prefix.
    static constexpr u32 materialBinding = 32, materialLimit = 8192;
    std::vector<VkDescriptorImageInfo> materials;
    void writeMaterials(u32 first, u32 count, const VkDescriptorImageInfo*);
    VkDescriptorImageInfo imageAt(u32 binding, u32 element) const;
};
struct BoundSets {
    struct Slot {
        VkDescriptorSet handle{};
        VkPipelineLayout layout{};
        std::vector<u32> offsets;
    };
    std::array<Slot, 12> slots{};
    void bind(Device&, VkPipelineLayout, u32, u32, const VkDescriptorSet*, u32, const u32*);
    // Call with Device::mutex held. Dynamic offsets are included.
    Descriptor read(const Device&, u32 set, u32 binding) const;
};
struct Event {
    u32 query = ~0u;
    std::string name;
    std::string detail;
    u32 draws{};
};
enum class GpuPass : u32 { Ngx, Geometry, Indirect, Resolve, Refine, Volume, Sky, Aerial, Emitters, Count };
inline constexpr u32 gpuPassCount = u32(GpuPass::Count);

// Stable numeric values for the per-frame timing file. A build gets one
// primary reason even if multiple conditions changed on the same frame.
enum class RebuildCause : u32 {
    None,
    Initial,
    Layout,
    Displacement,
    Age,
    Mask,
    Refresh,
    OpaqueSpace,
    MaskedSpace,
    Visibility,
    Intervals
};
// A command can be recorded by any worker. Only fold these counters
// into the current frame at queue submission.
struct FrameCounts {
    u32 replacements{}, emitterLists{}, volume{}, cloud{}, forward{}, skips{}, missed{}, rr{}, sr{}, stock{};
    u32 aerial{}, lateCloud{}, volumeHistory{}, rrReset{}, rrEarly{}, rrPrevious{};
    u32 width{}, height{}, outWidth{}, outHeight{}, quality{}, mode{}, rebuilds{}, refits{};
    u32 missingMasks{}, recoveredMasks{}, displacements{}, transientTriangles{}, entered{}, hidden{},
        enteredOpaque{};
    RebuildCause rebuildCause{};
    u32 cameraTriangles{}, opaqueTriangles{}, maskedTriangles{}, overflowTriangles{};
    u32 moved{}, distant{}, activated{}, retired{};
    // Static geometry is built by several workers. Count actual builds,
    // including the caster batches recorded before the main camera pass.
    u32 viewJobs{}, casterJobs{}, viewBuildTris{}, casterBuildTris{}, terrainBuildTris{}, casterDeclined{};
    std::array<u32, gpuPassCount> gpuQuery{};
    void add(const FrameCounts& c);
};

// For the two full-size single-subpass effects, the framebuffer signature
// is necessary but insufficient. Wait for the shader identity before
// discarding an attachment LOAD_OP_CLEAR. Forward unknown and empty passes.
struct PendingPass {
    Program expected{};
    VkRenderPassBeginInfo info{};
    VkClearValue clear{};
    bool skipped{};
    bool hold(const VkRenderPassBeginInfo&, VkSubpassContents, u32 width, u32 height);
    bool active() const { return info.renderPass != VK_NULL_HANDLE; }
    void start(Dispatch&, VkCommandBuffer);
    bool discard() const { return active() && skipped; }
};
struct Command {
    VkCommandBuffer handle{};
    VkCommandPool pool{};
    VkCommandBufferLevel level{};
    VkCommandBufferUsageFlags flags{};
    VkPipeline graphics{}, compute{};
    BoundSets gfxSets, csSets;
    VkRenderPass pass{};
    VkFramebuffer framebuffer{};
    struct SheetInput {
        u64 frame{};
        VkDescriptorImageInfo images[3]{};
        u64 serial[3]{};
        ParticleInput erosion;
        float scale[2]{1, 1};
        bool ambiguous{};
    };
    enum class AlphaSource : uint8_t {
        None,
        Albedo,
        Product,
        SkinnedProduct,
        Single,
        RedAlpha,
        SmoothAlpha,
        BlueRamp,
        Layered,
        Cutout20,
        Procedural,
        Scrolling,
        Transmission,
        ScaledAlpha,
        PaintedAlpha,
        ProjectedAlpha,
        CameraFade,
        PaintedModel
    };
    static bool hasCoverageMap(AlphaSource source) {
        return source == AlphaSource::Procedural || source == AlphaSource::Scrolling ||
               source == AlphaSource::ProjectedAlpha;
    }
    static bool needsAttributes(AlphaSource source) {
        return source == AlphaSource::PaintedAlpha || source == AlphaSource::PaintedModel ||
               hasCoverageMap(source);
    }
    static constexpr Hash paintedObjectDepth = 0x6824a84447c6bca6ull;
    static AlphaSource coverageMaterial(Hash vertex, Hash fragment) {
        if ((vertex == 0x553ecc702c11316eull && fragment == 0x2f9e25dcba1fa6b3ull) ||
            (vertex == 0x659fd4a55ca25708ull && fragment == 0xbc644c22b29ba7eeull))
            return AlphaSource::Procedural;
        if ((vertex == 0xeff2f50caedd3dedull && fragment == 0x67004afd4389e1c0ull) ||
            (vertex == 0x1896d4c0271e8c51ull && fragment == 0xaae364e8f41422e6ull) ||
            (vertex == 0xeff2f50caedd3dedull && fragment == 0xaf0954630eaeefb0ull) ||
            (vertex == 0x6797c0550b731a4full && fragment == 0xe2db78e20f31be3bull))
            return AlphaSource::Scrolling;
        if ((vertex == 0x99ec1fc85d14e593ull && fragment == 0xefd228905e9b588cull) ||
            (vertex == 0x78e96a7fd7d168eaull && fragment == 0xf6e37448b199d5deull))
            return AlphaSource::ScaledAlpha;
        // Wyrm's Crossing. This variant binds colour per instance.
        // Capture the actual UV and weights emitted for each vertex.
        if (vertex == 0x78622222a9eb144bull && fragment == 0x1e02cc267cef7eb7ull)
            return AlphaSource::PaintedModel;
        // Only vertices with positive green weight use the first layer's
        // physical cutout. The extra dithered cutaway is camera-only.
        if ((vertex == 0xc0db8e30b7675b26ull && fragment == 0x153feccddd3bd443ull) ||
            (vertex == 0x273057b5a1eb52d1ull && fragment == 0xff769b9dd91a54aaull) ||
            (vertex == paintedObjectDepth && fragment == 0xc16a0743adbbc520ull) ||
            (vertex == 0x322f9b8e2edac748ull && fragment == 0x360113a50027cc17ull))
            return AlphaSource::PaintedAlpha;
        if ((vertex == 0xf861fcfe2b51ac3cull && fragment == 0x37a38cf3053dcbcfull) ||
            (vertex == 0x488f76b04f9c272aull && fragment == 0x02abb80e68d059c4ull))
            return AlphaSource::ProjectedAlpha;
        if ((vertex == 0x059ed414fd3b35c7ull || vertex == 0x1946f2a9dc1d3eebull) &&
            fragment == 0xe76935edb1ee5412ull)
            return AlphaSource::CameraFade;
        return AlphaSource::None;
    }
    struct CoverageFunction {
        std::shared_ptr<Shader> shader;
        std::array<u32, 16> params{};
        bool operator==(const CoverageFunction&) const = default;
    };
    struct AlphaInput {
        AlphaSource source{};
        std::shared_ptr<CoverageFunction> function;
        u64 frame{};
        VkDescriptorImageInfo images[2]{};
        u64 serial[2]{};
        VkBuffer uv{};
        u64 uvSerial{};
        u32 uvOffset{}, uvStride{}, uvFormat{};
        float opacity{1}, ramp[2]{}, layers[7]{};
        bool ambiguous{};
        bool product() const {
            return source == AlphaSource::Product || source == AlphaSource::SkinnedProduct;
        }
    };
    struct Cutouts {
        // Several effects share the same 96-index mesh. Their depth passes
        // bind different UV and opacity controls. Do not carry a sheet's
        // alpha test into another effect, even when it reuses that mesh.
        static constexpr u64 materialKey(u64 key, bool sheet, bool dissolve) {
            return key ^ (dissolve ? 0x9785727385647b3dull : sheet ? 0x3f98d7a38ad95ea1ull : 0ull);
        }
        u64 frame{}, recording{};
        struct Programs {
            std::shared_ptr<Shader> vs, fs;
        };
        Map<u64, Programs> programs;
        std::unordered_set<u64> meshes;
        // A depth-only camera fade cuts a view through solid geometry.
        // Keep its pairing for shared material variants, but never request
        // physical opacity from an otherwise opaque colour draw.
        void record(u64 key, AlphaSource source) {
            if (source != AlphaSource::CameraFade)
                meshes.insert(key);
        }
        Map<u64, AlphaInput> alpha, placedAlpha;
        // A depth draw can split a single colour draw into clipped and
        // solid copies. Remember the decision in world space per copy.
        Map<u64, unsigned char> cutaways;
    };
    struct Raster {
        PendingPass pending;
        bool prepass{}, alphaTest{}, masked{}, casterPass{}, aoPass{}, particles{}, dissolve{}, panel{},
            foliage{};
        bool strands{}, leafAtZero{}, transmission{}, dyed{}, transparent{}, cameraFade{}, extraUV{};
        bool boundsOnly{}, treeCaster{}, cameraRead{}, cutaway{};
        u32 stone{}, attributeStart{}, virtualCutoff{};
        AlphaSource alphaSource{};
        const AlphaInput* alphaInput{};
        AlphaInput alphaCopy{};
        struct Padding {
            VkDeviceSize offset, bytes;
        };
        std::vector<Padding> padding;
        ParticleInput erosion;
        u64 drawKey{}, vertexHash{};
        std::vector<uint8_t> ages;
        VertexLayout vertexLayout{};
        std::shared_ptr<MeshBatch> rigid;
        TextureLayout texture{};
        std::shared_ptr<TextureBatch> textures;
        bool hasUV{};
        std::shared_ptr<Shader> albedoShader;
        u32 tile{};
        u32 cutoutTriangles{};
        std::shared_ptr<Cutouts> masks;
        std::shared_ptr<const Cutouts> visibleMasks;
        bool capture{}, feedback{}, drop{}, recording{}, velocity{}, elide{}, checkFragment{};
        VkImage motion{};
        bool forwardTarget{}, forwardBound{}, graphicsReady{}, litForward{};
        std::shared_ptr<ForwardVariant> forward;
        u32 width{}, height{};
        u32 triangles{}, draws{}, missed{}, windBase{};
        u64 signature{};
        VkDescriptorBufferInfo light{}, camera{};
        Program program{};
    } raster;
    Program program{};
    bool replaced{};
    struct Cluster {
        struct Binding {
            VkPipeline pipeline{};
            BoundSets sets;
        };
        VkBuffer arguments{};
        std::array<Binding, 2> pending;
        u32 count{};

        bool accepts(VkBuffer buffer, VkDeviceSize offset) const {
            return buffer == arguments && offset == count * sizeof(VkDispatchIndirectCommand);
        }
    };
    std::unique_ptr<Cluster> deferred;
    void deferCluster(VkBuffer);
    void flushCluster(Device&);
    FrameCounts stats;
    // Retain every resolution referenced by this recording until a legal
    // command buffer reset or free. Resizing cannot free in-flight resources.
    std::vector<std::shared_ptr<Targets>> targets;
    std::vector<std::shared_ptr<GpuImage>> fogFields;
    void retain(const std::shared_ptr<Targets>& v) {
        if (v && (targets.empty() || targets.back() != v))
            targets.push_back(v);
    }
    std::array<VkBuffer, 16> vertices{};
    std::array<VkDeviceSize, 16> vertexOffsets{};
    VkBuffer indices{};
    VkDeviceSize indexOffset{};
    VkIndexType indexType{};
    u64 trace{};
    std::vector<Event> events;
    void reset();
};

struct Trace {
    std::shared_ptr<LightingProbe> probe;
    std::atomic<bool> fogSeries{};
    static constexpr u32 limit = 32768;
    std::atomic<u64> capture{};
    std::atomic<u32> used{};
    VkQueryPool queries{};
    u32 first{};
    u64 start{};
    std::mutex mutex;
    std::unordered_set<Hash> written;
    struct Sample {
        u64 present, us;
        FrameCounts counts;
        u32 limit, waitUs;
        u64 submitTime{}, presentTime{};
    };
    // One query pair per NGX evaluation with optional timestamps around
    // the ray tracing stages. Read back once the last frame has retired.
    static constexpr u32 maxFrames = 65536;
    VkQueryPool frameQueries{};
    bool detail = envInt("BG3PT_STAGE_TIMESTAMPS") != 0;
    u32 queryCapacity() const { return maxFrames * 2 * (detail ? gpuPassCount : 1u); }
    bool timeStages() const { return detail && sampling.load(); }
    std::atomic<u32> nextQuery{};
    u64 drainAfter{};
    std::atomic<bool> sampling{};
    std::vector<Sample> samples;
    // Host times only. Attribute a completed queue call to the next
    // present sample, independent of the GPU timestamps and frame limiter.
    std::atomic<u64> submitTime{}, presentTime{};
    template<class Call> VkResult queueTime(Call call, bool presenting = false) {
        if (!timeStages())
            return call();
        const auto start = Clock::now();
        auto result = call();
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        (presenting ? presentTime : submitTime).fetch_add(ns, std::memory_order_relaxed);
        return result;
    }
    FrameCounts submitted;
    Clock::time_point measureStart;
    u32 seconds{};
    void measure(Device&, Clock::time_point);
    void stamp(Device&, Command&, GpuPass, bool begin);
    void writeTimings(Device&);
    void present(Device&);
    void submit(Device&, VkQueue, u32, const VkCommandBuffer*);
    void begin(Device&, Command&, std::string, std::string = {});
    void end(Device&, Command&);
    void draw(Device&, Command&, const char*, u32, u32, int = 0, u32 = 0);
    void dispatch(Device&, Command&, const char*, u32, u32, u32);
    void pass(Device&, Command&);
    void descriptors(Device&, const BoundSets&, std::string&, bool);
    void shader(const std::shared_ptr<Shader>&);
};

struct Device {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice handle{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memProps{};
    Dispatch vk{};
    bool active = false;
    bool rt = false;
    bool xfb = false;
    u32 gameBuild{};
    u32 scratchAlignment = 256;
    std::shared_ptr<Renderer> renderer;
    std::atomic<u64> frame{};
    std::atomic<u64> commandEpoch{};
    std::atomic<bool> trackWind{};
    u64 serial{};
    std::shared_mutex mutex;
    Map<VkShaderModule, std::shared_ptr<Shader>> shaders;
    Map<VkPipeline, Pipeline> pipelines;
    Map<VkPipelineLayout, std::shared_ptr<ForwardLayout>> extended;
    Map<VkImage, Image> images;
    Map<VkImageView, View> views;
    Map<VkBuffer, Buffer> buffers;
    Map<VkDeviceMemory, Memory> memories;
    Map<VkRenderPass, RenderPass> passes;
    Map<VkFramebuffer, Framebuffer> framebuffers;
    Map<VkDescriptorSetLayout, std::shared_ptr<Layout>> layouts;
    Map<VkDescriptorSet, Set> sets;
    Map<VkDescriptorPool, std::unordered_set<VkDescriptorSet>> pools;
    Map<VkCommandBuffer, std::unique_ptr<Command>> commands;
    Trace trace;
    Clock::time_point lastPresent{};
    std::vector<double> intervals;
    std::mutex presentMutex;
    // Keep the first device error. Also report device loss if it surfaces later,
    // e.g. on a worker waiting for a fence after a failed submit.
    std::atomic<VkResult> failure{VK_SUCCESS};
    VkResult checked(const char* operation, VkResult result) {
        if (result < VK_SUCCESS && result != VK_ERROR_OUT_OF_DATE_KHR) [[unlikely]]
            recordFailure(operation, result);
        return result;
    }
    void recordFailure(const char* operation, VkResult result);
    Command& cmd(VkCommandBuffer buffer);
    // Caller holds mutex. Only reads data BG3 already mapped.
    const std::byte* mapped(const VkDescriptorBufferInfo&, size_t, MappedRange* range = nullptr) const;
};
} // namespace pt
