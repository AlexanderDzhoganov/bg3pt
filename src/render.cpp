#include "render.hpp"
#include "affinity.hpp"
#include <cmath>
#include <thread>
#include <utility>
#ifdef _WIN32
#include "ngx.hpp"
#endif
#include <fstream>

namespace pt {
bool Inputs::resolve(Device& d, const BoundSets& bound, const BoundSets* next, const BoundSets* third) {
    std::shared_lock lock(d.mutex);
    auto at = [&](u32 binding) { return bound.read(d, 1, binding); };
    lighting = bound.read(d, 0, 1);
    camera = bound.read(d, 0, 2);
    viewport = bound.read(d, 0, 4);
    params = at(39);
    scale = at(13);
    clusters = at(23);
    indices = at(24);
    lights = at(25);
    projectors = at(29);
    normal = at(1);
    base = at(2);
    material = at(3);
    fiber = at(4);
    profiles = {};
    if (next) {
        // The postponed variants must use the same camera and light
        // targets. Check the actual views, including the strand attachment
        // supplied by variant 1, before trusting variant 2's material table.
        auto matches = [&](const BoundSets& other, u32 slot) {
            auto a = slot == 4 ? fiber : at(slot), b = other.read(d, 1, slot);
            return a.type == b.type && a.image.imageView == b.image.imageView &&
                   a.image.imageLayout == b.image.imageLayout;
        };
        auto sameTarget = [&](const BoundSets& other) {
            auto b = other.read(d, 0, 2).buffer;
            if (camera.buffer.buffer != b.buffer || camera.buffer.offset != b.offset ||
                camera.buffer.range != b.range)
                return false;
            for (u32 slot : {1u, 2u, 3u, 4u, 5u, 10u, 11u})
                if (!matches(other, slot))
                    return false;
            return true;
        };
        fiber = next->read(d, 1, 4);
        if (!fiber.image.imageView || fiber.image.imageLayout != material.image.imageLayout ||
            fiber.image.imageView == base.image.imageView ||
            fiber.image.imageView == material.image.imageView || !sameTarget(*next) ||
            (third && !sameTarget(*third)))
            return false;
        if (third) {
            auto candidate = third->read(d, 1, 28);
            auto b = lookup(d.buffers, candidate.buffer.buffer);
            constexpr auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            if (candidate.type == SSBO && candidate.buffer.offset == 0 &&
                candidate.buffer.range == profileBytes && b && b->size == profileBytes &&
                (b->usage & usage) == usage)
                profiles = candidate;
        }
    }
    // The first indirect dispatch (offset zero) omits set 1 binding 4.
    // Later variants bind the fourth colour attachment of the same G-buffer
    // there. For diagnostic paths without a later variant match
    // the three *actual* sibling views, never just the extent or format.
    if (!fiber.image.imageView && normal.image.imageView && base.image.imageView &&
        material.image.imageView && material.image.imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
        normal.image.imageLayout == material.image.imageLayout &&
        base.image.imageLayout == material.image.imageLayout) {
        // The game caches framebuffers across changes to the fourth target.
        // Prefer a G-buffer recorded this frame. Two *active* candidates are
        // still ambiguous, as are two cached candidates without a current one.
        const u64 stamp = d.frame.load() + 1;
        bool current = false, ambiguous = false;
        for (auto& [_, fb] : d.framebuffers) {
            const auto& g = fb.gbuffer;
            if (g[0] != normal.image.imageView || g[1] != base.image.imageView ||
                g[2] != material.image.imageView || !g[3])
                continue;
            auto view = lookup(d.views, g[3]);
            auto target = view ? lookup(d.images, view->image) : nullptr;
            if (!target || target->serial != fb.fiberSerial || !(target->usage & VK_IMAGE_USAGE_SAMPLED_BIT))
                continue;
            const bool active = fb.recordedFrame.load(std::memory_order_relaxed) == stamp;
            if (current && !active)
                continue;
            if (active && !current) {
                current = true;
                ambiguous = false;
            } else if (fiber.image.imageView && fiber.image.imageView != g[3]) {
                ambiguous = true;
            }
            fiber.type = ReadImage;
            fiber.image = {VK_NULL_HANDLE, g[3], material.image.imageLayout};
        }
        if (ambiguous)
            return false;
    }
    depth = at(5);
    diffuse = at(10);
    specular = at(11);
    auto image = [&](const Descriptor& x, VkFormat format, VkDescriptorType type = ReadImage) {
        if (x.type != type || !x.image.imageView)
            return false;
        auto v = lookup(d.views, x.image.imageView);
        if (!v || v->format != format || v->type != VK_IMAGE_VIEW_TYPE_2D || v->range.baseMipLevel)
            return false;
        auto i = lookup(d.images, v->image);
        if (!i)
            return false;
        if (&x == &diffuse)
            diffuseSerial = i->serial;
        if (&x == &specular)
            specularSerial = i->serial;
        if (!width) {
            width = i->size.width;
            height = i->size.height;
        }
        return width == i->size.width && height == i->size.height;
    };
    auto uniform = [&](const Descriptor& x, u32 bytes) {
        return x.buffer.buffer && x.buffer.range >= bytes &&
               (x.type == UBO || x.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
    };
    // Optional sky masks are authored textures in the lighting set. A
    // missing or placeholder-only pair keeps the level-scaled volume shadow.
    solarMask[0] = solarMask[1] = {};
    if (uniform(lighting, 400)) {
        if (auto rows = d.mapped(lighting.buffer, 400)) {
            float mix[2];
            std::memcpy(mix, rows + 13 * 16 + 8, sizeof(mix));
            if (mix[1] > 0 && std::isfinite(mix[0]) && std::isfinite(mix[1])) {
                bool populated = false;
                for (u32 j = 0; j < 2; ++j) {
                    const auto value = at(42 + j);
                    auto view = lookup(d.views, value.image.imageView);
                    auto img = view ? lookup(d.images, view->image) : nullptr;
                    if (value.type != ReadImage || !img || view->type != VK_IMAGE_VIEW_TYPE_2D ||
                        view->range.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT ||
                        !(img->usage & VK_IMAGE_USAGE_SAMPLED_BIT))
                        break;
                    solarMask[j] = value;
                    if ((j ? mix[0] > 0 : mix[0] < 1) && img->size.width > 16 && img->size.height > 16)
                        populated = true;
                }
                if (!populated || !solarMask[1].image.imageView)
                    solarMask[0] = solarMask[1] = {};
            }
        }
    }
    return image(normal, VK_FORMAT_R16G16_SFLOAT) && image(base, VK_FORMAT_R8G8B8A8_UNORM) &&
           image(material, VK_FORMAT_R8G8B8A8_UNORM) && image(fiber, VK_FORMAT_R8G8B8A8_UNORM) &&
           image(depth, VK_FORMAT_R32_SFLOAT) &&
           image(diffuse, VK_FORMAT_B10G11R11_UFLOAT_PACK32, WriteImage) &&
           image(specular, VK_FORMAT_B10G11R11_UFLOAT_PACK32, WriteImage) && uniform(lighting, 400) &&
           uniform(camera, 224) && uniform(viewport, 48) && uniform(params, 512) && scale.type == SSBO &&
           clusters.type == SSBO && indices.type == SSBO && lights.type == SSBO && projectors.type == SSBO;
}

std::shared_ptr<DepthCoverage::Inputs> DepthCoverage::begin(u64 frame) {
    auto pass = std::make_shared<Inputs>();
    pass->frame = frame;
    std::lock_guard lock(mutex);
    pass->recording = ++recording;
    pending = pass;
    return pass;
}
void DepthCoverage::finish(const std::shared_ptr<Inputs>& pass) {
    {
        std::lock_guard lock(mutex);
        // A presentation can cover several depth recordings. A late
        // worker must not replace a newer snapshot with the same frame.
        const auto token = [](const Inputs& p) { return std::pair{p.frame, p.recording}; };
        if ((!pass->meshes.empty() || !pass->cutaways.empty()) &&
            (!completed || token(*pass) > token(*completed)))
            completed = pass;
        if (pending.lock() == pass)
            pending.reset();
    }
    published.notify_all();
}
std::shared_ptr<const DepthCoverage::Inputs>
DepthCoverage::read(u64 frame, std::chrono::microseconds budget,
                    std::span<const TextureBatch::Pending> draws) {
    std::unique_lock lock(mutex);
    if (budget.count() > 0) {
        // Only the colour pass with unresolved masks requests a wait.
        // Another depth pass may start after an earlier one has already
        // finished for this frame. Check the actual draw keys on each
        // publication, sharing a single time limit across replacements.
        published.wait_for(lock, budget, [&] {
            if (completed && completed->frame > frame)
                return true;
            if (auto pass = pending.lock(); pass && pass->frame >= frame)
                return pass->frame > frame;
            if (!completed || completed->frame < frame)
                return false;
            for (const auto& draw : draws)
                if (!completed->meshes.contains(draw.key) && !completed->alpha.contains(draw.key))
                    return false;
            return true;
        });
    }
    if (!completed || completed->frame > frame || frame - completed->frame > 1)
        return {};
    return completed;
}

void Renderer::beginPass(Command& c) {
    auto& r = c.raster;
    r = {};
    if (failed.load() || mode.load() == 0)
        return;
    {
        std::shared_lock lock(d.mutex);
        auto rp = lookup(d.passes, c.pass);
        auto fb = lookup(d.framebuffers, c.framebuffer);
        if (!rp || !fb)
            return;
        r.width = fb->width;
        r.height = fb->height;
        if (matches(r.width, r.height) && rp->colors.empty() && rp->depth < rp->attachments.size() &&
            (rp->attachments[rp->depth].format == VK_FORMAT_D24_UNORM_S8_UINT ||
             rp->attachments[rp->depth].format == VK_FORMAT_D32_SFLOAT_S8_UINT)) {
            r.prepass = true;
            r.masks = coverage.begin(d.frame.load());
        }
        if (geo.ready.load() && geo.pool.useCasters && geo.pool.limit && rp->subpasses == 1 &&
            rp->depth == 0 && rp->colors.empty() && rp->attachments.size() == 1 &&
            rp->attachments[0].format == VK_FORMAT_D16_UNORM && r.width == r.height && r.width >= 512 &&
            r.width <= 4096 && !(r.width & (r.width - 1))) {
            r.casterPass = true;
            r.rigid = std::make_shared<MeshBatch>();
        }
        if (enabled.load() && rp->attachments.size() == 4 && fb->attachments.size() == 4 &&
            matches(2 * r.width, 2 * r.height) && rp->depth == VK_ATTACHMENT_UNUSED) {
            // The four interleaved depth/obscurance layers use four views of
            // the same image, including a variant with one subpass per layer.
            VkImage shared{};
            bool exact = true;
            auto format = rp->attachments.front().format;
            for (u32 j = 0; j < 4; ++j) {
                auto& a = rp->attachments[j];
                auto view = lookup(d.views, fb->attachments[j]);
                if (!view || a.format != format || a.initialLayout != a.finalLayout ||
                    a.initialLayout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
                    (j && view->image != shared)) {
                    exact = false;
                    break;
                }
                shared = view->image;
            }
            if (exact && (format == VK_FORMAT_R8_UNORM || format == VK_FORMAT_R16_SFLOAT)) {
                r.drop = r.elide = r.aoPass = true;
                return;
            }
        }
        if (enabled.load() && rp->subpasses > 1)
            r.checkFragment = true;
        if (enabled.load() && rp->subpasses == 1) {
            if (rp->attachments.size() == 1 && fb->attachments.size() == 1 && r.width == r.height &&
                r.width >= 512 && !(r.width & (r.width - 1))) {
                auto& a = rp->attachments.front();
                auto view = lookup(d.views, fb->attachments.front());
                auto image = view ? lookup(d.images, view->image) : nullptr;
                bool depth = rp->depth == 0 && rp->colors.empty() &&
                             (a.format == VK_FORMAT_D16_UNORM || a.format == VK_FORMAT_D32_SFLOAT) &&
                             (image && image->layers >= 1) && r.width <= 4096;
                bool atlas = rp->colors.size() == 1 && a.format == VK_FORMAT_R16_UNORM && r.width >= 4096;
                if (image && (image->usage & VK_IMAGE_USAGE_SAMPLED_BIT) && (depth || atlas) &&
                    a.initialLayout == a.finalLayout && a.initialLayout != VK_IMAGE_LAYOUT_UNDEFINED) {
                    r.drop = r.elide = true;
                    ++removedPasses;
                    return;
                }
            }
            if (!rp->colors.empty() && rp->colors[0] < rp->attachments.size() &&
                rp->depth == VK_ATTACHMENT_UNUSED) {
                auto fmt = rp->attachments[rp->colors[0]].format;
                r.checkFragment = fmt == VK_FORMAT_R8_UNORM || fmt == VK_FORMAT_R16_SFLOAT ||
                                  fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || fmt == VK_FORMAT_R16_UNORM ||
                                  fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32;
                if (matches(r.width, r.height) && rp->attachments.size() == 1 && rp->colors.size() == 1 &&
                    fb->attachments.size() == 1) {
                    const auto& a = rp->attachments.front();
                    if (a.samples == VK_SAMPLE_COUNT_1_BIT &&
                        a.initialLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
                        a.finalLayout == a.initialLayout && a.storeOp == VK_ATTACHMENT_STORE_OP_STORE &&
                        a.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD) {
                        if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32)
                            r.pending.expected = Program::AO;
                        if (fmt == VK_FORMAT_R8_UNORM && a.loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                            r.pending.expected = Program::ShadowResolve;
                    }
                }
            }
        }
        if (matches(r.width, r.height) && rp->colors.size() == 1 && rp->depth != VK_ATTACHMENT_UNUSED &&
            rp->colors.front() < fb->attachments.size()) {
            auto view = lookup(d.views, fb->attachments[rp->colors.front()]);
            r.forwardTarget = view && view->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && mode.load() >= 6;
            if (view && view->format == VK_FORMAT_R16G16_SFLOAT) {
                auto img = lookup(d.images, view->image);
                if (img && (img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
                    rp->attachments[rp->colors.front()].finalLayout ==
                        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
                    r.motion = view->image;
            }
        }
        if (!rp->gbuffer() || !matches(r.width, r.height))
            return;
        fb->recordedFrame.store(d.frame.load() + 1, std::memory_order_relaxed);
    }
    r.visibleMasks = coverage.read(d.frame.load());
    {
        std::lock_guard lock(mutex);
        if (!initialized) {
            auto limit = std::clamp(envInt("BG3PT_MAX_TRIANGLES", 5 * 512 * 1024), 65536, 16000000);
            if (!geo.init(limit) || !inspect.create("inspect",
                                                    {UBO, UBO, UBO, ReadImage, ReadImage, ReadImage,
                                                     ReadImage, WriteImage, WriteImage, Scene, SSBO, SSBO},
                                                    16)) {
                log("renderer unavailable, keeping the engine lighting");
                failed.store(true);
                return;
            }
            initialized = true;
        }
    }
    r.capture = true;
    if (geo.pool.limit)
        r.rigid = std::make_shared<MeshBatch>();
    // The stream is reused in submission order, including across command buffers.
    barrier(d, c.handle,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT, VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT);
}
void Renderer::bind(Command& c, VkPipelineBindPoint point, VkPipeline pipeline) {
    if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
        std::shared_lock lock(d.mutex);
        auto p = lookup(d.pipelines, pipeline);
        c.program = p ? identify(p->compute()) : Program::Other;
    } else if (point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        c.raster.graphicsReady = true;
        std::shared_lock lock(d.mutex);
        auto p = lookup(d.pipelines, pipeline);
        c.raster.forwardBound = false;
        c.raster.litForward = p && p->fs && p->fs->forward;
        auto program = p ? identify(p->fragment()) : Program::Other;
        c.raster.program = program;
        if (!(c.raster.casterPass || c.raster.forwardTarget || c.raster.capture || c.raster.motion ||
              c.raster.checkFragment || c.raster.prepass || d.trace.sampling.load()))
            return;
        bool copy = c.raster.checkFragment && program == Program::GodRaysCombine;
        c.raster.forward = p && (c.raster.forwardTarget || copy) ? p->forward : nullptr;
        if (c.raster.forwardTarget) {
            if (p && identify(p->fragment()) == Program::Sky) {
                auto rp = lookup(d.passes, c.pass);
                auto fb = lookup(d.framebuffers, c.framebuffer);
                if (fb && rp && !rp->colors.empty() && rp->colors[0] < fb->attachments.size() &&
                    rp->colors[0] < rp->attachments.size() &&
                    rp->attachments[rp->colors[0]].finalLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                    auto view = lookup(d.views, fb->attachments[rp->colors[0]]);
                    auto src = view ? lookup(d.images, view->image) : nullptr;
                    if (src && src->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
                        src->size.width == c.raster.width && src->size.height == c.raster.height &&
                        src->layers == 1 && (src->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
                        std::lock_guard guard(skyMutex);
                        sky = {view->image, src->serial, d.frame.load()};
                    }
                }
            }
        }
        c.raster.vertexLayout = p ? p->vertexLayout : VertexLayout{};
        c.raster.texture = p && p->fs ? p->fs->texture : TextureLayout{};
        c.raster.hasUV = p && p->hasUV;
        c.raster.feedback = p && p->feedback;
        c.raster.vertexHash = p ? p->vertex() : 0;
        c.raster.panel = c.raster.casterPass && p && p->vertex() == 0x26011c7954402b19ull &&
                         p->fragment() == 0xd2a89c0b3eadad6eull;
        auto pair = [&](Hash vs, Hash fs) { return p && p->vertex() == vs && p->fragment() == fs; };
        c.raster.stone = c.raster.casterPass && pair(paintedCasterVertex, 0x251e6e6ceee7ab64ull) ? 3
                         : pair(0x8f0668e2f8ef19d1ull, 0x7073be65810658aeull)                    ? 3
                         : pair(0x13adfb47500e8b05ull, 0x5d89234c5cc2890full)                    ? 4
                         : pair(0x8f0668e2f8ef19d1ull, 0xd1bb5aeaf5529ee1ull)                    ? 5
                         : pair(0x13adfb47500e8b05ull, 0x6880f5b156f7bb61ull)                    ? 6
                         : pair(0x488f76b04f9c272aull, 0x2e8f39e446dc6f34ull)                    ? 1
                         : pair(0xb614eb2334cf553aull, 0x03e4a5a417d5d429ull)                    ? 2
                                                                                                 : 0;
        c.raster.albedoShader = pair(0x4cc5556fb7b129eaull, 0x89af35e5269a0b91ull) ? p->fs : nullptr;
        c.raster.dyed = pair(0x9382fd324ef459c8ull, 0x5a560242e2b39426ull);
        c.raster.cutaway = (c.raster.prepass && pair(0x99ec1fc85d14e593ull, 0x7d5845211dc50a2cull)) ||
                           (c.raster.capture && pair(0x488f76b04f9c272aull, 0x81904028f39cd9beull));
        c.raster.boundsOnly = pair(0xacab8b5db1936802ull, 0x4b5c3f94454ab097ull);
        c.raster.treeCaster = pair(0x76a60d2af7639975ull, 0xf57e731ab8ff5d33ull);
        // Tree depth and shadow materials clip at 2/9 or 1/3 alpha.
        // Match their G-buffer variants too, so a change of visibility
        // does not change the silhouette used by the ray tracer. The
        // first opaque 8-bit values are ceil(255 * cutoff).
        c.raster.virtualCutoff = 0;
        if (pair(0x2f91b4ee50d8dd13ull, 0xcd91d90db3cb04cfull) ||
            pair(0xf3c7fc8a8509c18bull, 0x55ea622457971c9eull) ||
            pair(0x5baf143898c38983ull, 0x034dd939b0628f45ull) ||
            pair(0xbfa2a4ed38fbb5dcull, 0xe5fd9a34d4c5821cull) ||
            pair(0xbfa2a4ed38fbb5dcull, 0x174b1303fce86b99ull))
            c.raster.virtualCutoff = 57;
        else if (c.raster.treeCaster || pair(0x00113d0ded4d4846ull, 0xf57e731ab8ff5d33ull) ||
                 pair(0xd2bca007e448fd15ull, 0x05de65cb81e6d672ull) ||
                 pair(0x5f34bc72c4d5e3e2ull, 0xaac0193f31425875ull) ||
                 pair(0x5f34bc72c4d5e3e2ull, 0x80c1a413b814b58cull))
            c.raster.virtualCutoff = 85;
        c.raster.strands = pair(0x71c4d545fbe9ec0aull, 0x135d3f20f9a1f030ull) ||
                           pair(0x3e54034ae387c1beull, 0x3401af28f1664322ull);
        c.raster.leafAtZero = pair(0x82cda852352a6416ull, 0x1595e7f7c27b5b49ull);
        c.raster.foliage = c.raster.strands || c.raster.leafAtZero ||
                           pair(0xa7c42894b6a4199cull, 0xb7d61f5d678c1185ull) ||
                           pair(0xbb04c6631ab7f6f7ull, 0x5ff943b4e5b71b63ull) ||
                           pair(0x589db5caeaa26a04ull, 0xfaf611cdf6923fbeull) ||
                           pair(0x9555192c298c09a3ull, 0xd9e0a456e15e15faull) ||
                           pair(0x6b4269b7cdfb7a97ull, 0xd6ce699409f08b93ull);
        using Source = Command::AlphaSource;
        c.raster.transmission = c.raster.casterPass ? pair(0x2285e12bbe434fd2ull, 0xf88d5f1137e6be5dull)
                                                    : pair(0x72cdf3494e529e56ull, 0xe20dfd3f07919df1ull);
        c.raster.alphaSource = Source::None;
        if (pair(0x99ec1fc85d14e593ull, 0x1308712ce8f72b67ull) ||
            pair(0xd243be1870c9851dull, 0x70970bd37fe57de3ull) ||
            pair(0x72cdf3494e529e56ull, 0xe9901924adae00d0ull) ||
            pair(0x72cdf3494e529e56ull, 0xf4f7404816294b9bull) ||
            pair(0x72cdf3494e529e56ull, 0xe126cf7366915451ull))
            c.raster.alphaSource = Source::Albedo;
        else if (pair(0x2285e12bbe434fd2ull, 0x66af33c30a5e2f14ull) ||
                 pair(0x7ae3c74d121a9aadull, 0x2b802cc9790e77a0ull))
            c.raster.alphaSource = Source::Product;
        else if (pair(0x8044841f04d01e8cull, 0x235b414c67412f63ull) ||
                 pair(0x48c0323ce1a0241aull, 0x7778b9d0631350c9ull))
            c.raster.alphaSource = Source::SkinnedProduct;
        else if (pair(0x2285e12bbe434fd2ull, 0xf967a217ba8cdd7eull) ||
                 pair(0xc7ad2ab8b9094cbaull, 0x1618c6cd8a10d0c2ull))
            c.raster.alphaSource = Source::Single;
        else if (pair(0xdaac07376f23119eull, 0xdf09306b830397eeull) ||
                 pair(0xc5ea9c07b02c6188ull, 0xedbd362d1ae864a7ull))
            c.raster.alphaSource = Source::RedAlpha;
        else if (pair(0x8044841f04d01e8cull, 0x9c17f8912b89fa43ull) ||
                 pair(0x9f9dbc5ce79f50caull, 0xf87bc9b556650793ull))
            c.raster.alphaSource = Source::SmoothAlpha;
        else if (pair(0x72a85d27dd4624f6ull, 0x359db1f9fb0044b9ull) ||
                 pair(0xe51face876745eb8ull, 0x02948560b3d6f776ull))
            c.raster.alphaSource = Source::BlueRamp;
        else if (pair(0x99ec1fc85d14e593ull, 0x21fab38411d4552aull) ||
                 pair(0x72cdf3494e529e56ull, 0x6331c2af4e5a4236ull))
            c.raster.alphaSource = Source::Layered;
        else if (pair(0xb62e2ca66794ddd6ull, 0xe633973eecbccf61ull) ||
                 pair(0x4541f3a189af896cull, 0x1b85fe1044e5da67ull))
            c.raster.alphaSource = Source::Cutout20;
        else if (p)
            c.raster.alphaSource = Command::coverageMaterial(p->vertex(), p->fragment());
        if (c.raster.alphaSource == Source::PaintedModel)
            c.raster.stone = 3;
        c.raster.alphaTest = c.raster.stone >= 3 || c.raster.panel || c.raster.foliage ||
                             c.raster.alphaSource != Source::None || (p && p->fs && p->fs->cutout);
        c.raster.dissolve = pair(0x731bd3beb2db55a8ull, 0xdf48afcce01db487ull) ||
                            pair(0xeff2f50caedd3dedull, 0xed43980530894600ull);
        c.raster.particles = c.raster.dissolve || pair(0x2a21a9359886d102ull, 0xbb12afa973da0863ull) ||
                             pair(0xeff2f50caedd3dedull, 0x0003d0d984e8cf56ull);
        c.raster.erosion = p ? p->color : ParticleInput{};
        if (c.raster.checkFragment) {
            c.raster.drop = program == Program::AO || program == Program::ShadowResolve ||
                            program == Program::ShadowDownsample || program == Program::SSR ||
                            (program == Program::GodRays && forward.canCopyScene.load());
            if (c.raster.drop && c.trace && !c.events.empty()) {
                c.events.back().detail += " suppressed=" + std::to_string(int(program));
            }
        }
        if (c.raster.motion && p && identify(p->fragment()) == Program::Velocity)
            c.raster.velocity = true;
    }
}
bool Renderer::beginDraw(Command& c, u32 vertices, u32 instances, u32 first, int offset, u32 firstInstance,
                         bool indexed) {
    // A graphics pipeline can remain bound across render pass boundaries.
    if (!c.raster.graphicsReady && c.graphics)
        bind(c, VK_PIPELINE_BIND_POINT_GRAPHICS, c.graphics);
    auto& pass = c.raster.pending;
    if (pass.active()) {
        if (c.raster.drop && c.raster.program == pass.expected)
            pass.skipped = true;
        else
            pass.start(d.vk, c.handle);
    }
    if (!c.raster.cameraRead && (c.raster.capture || c.raster.prepass || c.raster.motion) && useRR.load()) {
        CameraSnapshot view;
        {
            std::shared_lock tracker(d.mutex);
            auto uniform = c.gfxSets.read(d, 0, 2).buffer;
            if (auto p = d.mapped(uniform, 224)) {
                c.raster.cameraRead = true;
                view.read(p, d.frame.load() + 1);
            }
        }
        if (view.frame) {
            auto slot = c.raster.capture   ? EarlyCamera::GBuffer
                        : c.raster.prepass ? EarlyCamera::Depth
                                           : EarlyCamera::Motion;
            earlyCamera.observe(slot, view);
        }
    }
    auto meshKey = [&] {
        u64 key = (id(c.vertices[0]) + c.vertexOffsets[0]) * 0x9e3779b97f4a7c15ull;
        if (indexed)
            key ^= (id(c.indices) + c.indexOffset) * 0x94d049bb133111ebull;
        key ^= (u64(first) << 32) ^ u32(offset) ^ (u64(vertices) * 1099511628211ull);
        return key;
    };
    if (c.raster.casterPass && indexed && firstInstance != ~0u) {
        c.raster.alphaInput = nullptr;
        c.raster.masked = c.raster.alphaTest;
        if (c.raster.transmission && c.raster.elide)
            geo.textures.transmission(c, meshKey());
        c.raster.tile = geo.textures.find(c);
        if (!geo.pool.collect(geo, c, vertices, instances, first, offset, firstInstance) && c.trace) {
            std::shared_lock lock(d.mutex);
            auto p = lookup(d.pipelines, c.graphics);
            auto vb = lookup(d.buffers, c.vertices[0]);
            log("caster skip vs=%016llx vb=%llu vertices=%u instances=%u first=%u layout=%u",
                p ? id(p->vertex()) : 0, vb ? id(vb->serial) : 0, vertices, instances, firstInstance,
                u32(c.raster.vertexLayout.kind));
        }
    }
    if (c.raster.drop) {
        if (c.raster.elide && !c.raster.aoPass)
            ++shadowDraws;
        ++drops;
        return false;
    }
    auto& r = c.raster;
    if (r.program == Program::GodRaysCombine) {
        // Only the two half-resolution shaft draws are disposable. The
        // full-resolution target becomes the next post-process input.
        if (r.forward && r.forward->pipeline && enabled.load() && !r.forwardBound) {
            d.vk.CmdBindPipeline(c.handle, VK_PIPELINE_BIND_POINT_GRAPHICS, r.forward->pipeline);
            r.forwardBound = true;
        }
    } else if (r.forwardTarget && r.program == Program::Sky) {
        std::lock_guard lock(guideMutex);
        if (active)
            active->restir.rememberSky(c);
        if (enabled.load() && r.forward && r.forward->emissionOnly) {
            if (!r.forwardBound)
                d.vk.CmdBindPipeline(c.handle, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     mode.load() == 14 ? r.forward->emissionOnly : r.forward->pipeline);
            r.forwardBound = true;
        }
    } else if (r.forward) {
        std::lock_guard lock(guideMutex);
        c.retain(active);
        r.forwardBound = active && forward.bind(c, active->restir, geo);
        if (r.forwardBound)
            ++c.stats.forward;
    }
    // Count executed stock draws even if the material failed to link or
    // appeared in an unrecognised pass. An absent variant must fail the audit.
    if (r.casterPass || ((isStockLighting(r.program) || r.litForward) && !r.forwardBound))
        ++c.stats.stock;
    if (r.prepass && r.cutaway && indexed)
        geo.textures.rememberCutaway(c, meshKey(), instances, firstInstance);
    if (r.capture || (r.prepass && (r.alphaTest || r.particles))) {
        const u64 key = Command::Cutouts::materialKey(meshKey(), r.particles, r.dissolve);
        r.drawKey = key;
        if (r.prepass) {
            r.masks->record(key, r.alphaSource);
            if (geo.textures.traceMasks) {
                std::shared_lock tracker(d.mutex);
                if (auto pipe = lookup(d.pipelines, c.graphics))
                    r.masks->programs[key] = {pipe->vs, pipe->fs};
            }
            if (r.particles)
                geo.textures.rememberSheet(c, key);
            if (r.foliage)
                geo.textures.rememberFoliage(c, key);
            if (r.alphaSource != Command::AlphaSource::None)
                geo.textures.rememberAlpha(c, key, instances, firstInstance);
        }
        if (r.capture) {
            r.masked = r.alphaTest || r.particles || (r.visibleMasks && r.visibleMasks->meshes.contains(key));
            geo.capture(c, vertices, instances, first, offset, firstInstance, indexed);
        }
    }
    return true;
}
void Renderer::endDraw(Command& c) {
    if (c.raster.recording)
        geo.finish(c);
}
void Renderer::endPass(Command& c) {
    if (c.raster.casterPass) {
        if (c.raster.elide)
            geo.textures.upload(c);
        geo.pool.observe(geo, c);
    }
    if (c.raster.masks)
        coverage.finish(c.raster.masks);
    if (c.raster.capture) {
        // One bounded wait for the whole pass, only for unresolved draws.
        if (c.raster.textures && !c.raster.textures->pending.empty())
            c.raster.visibleMasks =
                coverage.read(d.frame.load(), std::chrono::milliseconds(3), c.raster.textures->pending);
        std::lock_guard lock(mutex);
        geo.build(c);
    }
    if (c.raster.velocity)
        copyMotion(c);
    c.raster = {};
}
void Renderer::render(Command& c, const Inputs& v) {
    if (c.trace)
        d.trace.begin(d, c, "pt-inspect");
    auto cb = c.handle;
    barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
    u32 push[4] = {v.width, v.height, u32(mode.load()), geo.maxTriangles};
    inspect.run(cb, groups(v.width, 8), groups(v.height, 8),
                {v.lighting, v.camera, v.viewport, v.normal, v.base, v.material, v.depth, v.diffuse,
                 v.specular, geo.top, geo.stream, geo.textures.atlas},
                push);
    computeBarrier(d, cb);
    restoreCompute(d, c);
    if (c.trace)
        d.trace.end(d, c);
}
// A successful resolve covers every pixel of each target. Only omit the
// redundant clear on subsequent frames, for those exact allocations.
// Vulkan can recycle a handle on a level transition, so compare serials.
bool Renderer::replacesClear(VkImage image) const {
    if (!enabled.load() || mode.load() < 6 || failed.load())
        return false;
    std::shared_lock tracker(d.mutex);
    auto i = lookup(d.images, image);
    return i && i->serial && (i->serial == diffuseSerial.load() || i->serial == specularSerial.load()) &&
           i->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && matches(i->size.width, i->size.height) &&
           i->size.depth == 1 && i->layers == 1 && i->mips == 1;
}
bool Renderer::replacesFill(VkBuffer buffer) const {
    if (!enabled.load() || mode.load() < 6 || failed.load())
        return false;
    std::shared_lock tracker(d.mutex);
    auto b = lookup(d.buffers, buffer);
    return b && b->size == 4 && b->serial && b->serial == assignmentCounter.load();
}
void Command::deferCluster(VkBuffer arguments) {
    if (!deferred) {
        deferred = std::make_unique<Cluster>();
        deferred->arguments = arguments;
    }
    deferred->pending[deferred->count++] = {compute, csSets};
}

void Command::flushCluster(Device& d) {
    if (!deferred)
        return;
    // Unrecognized sequence or rejected replacement. Replay in order,
    // with each dispatch's dynamic offsets, then restore the caller.
    for (u32 j = 0; j < deferred->count; ++j) {
        auto& pending = deferred->pending[j];
        std::swap(compute, pending.pipeline);
        std::swap(csSets, pending.sets);
        restoreCompute(d, *this);
        d.vk.CmdDispatchIndirect(handle, deferred->arguments, j * sizeof(VkDispatchIndirectCommand));
        ++stats.stock;
        std::swap(compute, pending.pipeline);
        std::swap(csSets, pending.sets);
    }
    restoreCompute(d, *this);
    deferred.reset();
}

bool Renderer::dispatch(Command& c, bool indirect, VkDeviceSize offset, VkBuffer arguments,
                        VkExtent3D counts) {
    if (c.deferred && (!indirect || c.program != Program::Cluster || !c.deferred->accepts(arguments, offset)))
        c.flushCluster(d);
    if (failed.load())
        return false;
    if (c.program == Program::ExposureMeter && !indirect && counts.width == 64 && counts.height == 64 &&
        counts.depth == 1 && enabled.load() && mode.load() >= 6 && mode.load() <= 8) {
        std::lock_guard lock(guideMutex);
        c.retain(active);
        return active && active->restir.meter(c);
    }
    if (enabled.load() && c.program == Program::ClusterAssignment && !indirect) {
        std::lock_guard lock(guideMutex);
        c.retain(active);
        bool ok = active && active->restir.assign(c);
        if (ok) {
            ++c.stats.emitterLists;
            // The replacement emitter list has deterministic offsets and
            // never appends via the host's four-byte allocation counter.
            std::shared_lock tracker(d.mutex);
            auto counter = c.csSets.read(d, 1, 2).buffer;
            auto b = lookup(d.buffers, counter.buffer);
            assignmentCounter.store(b && !counter.offset && counter.range == 4 ? b->serial : 0);
        } else
            assignmentCounter.store(0);
        return ok;
    }
    if (enabled.load() && c.program == Program::CloudLight && !indirect) {
        std::lock_guard lock(guideMutex);
        c.retain(active);
        if (active && active->restir.cloud(c, geo, mode.load())) {
            ++c.stats.cloud;
            return true;
        }
        if (c.trace)
            log("unsupported cloud inputs");
    }
    if (c.program == Program::FogLight && c.replaced && mode.load() >= 6) {
        std::lock_guard lock(guideMutex);
        c.retain(active);
        if (active && active->restir.fog(c, geo)) {
            ++replacedVolume;
            ++c.stats.volume;
            return true;
        }
        if (c.trace)
            log("unsupported volumetric signature");
    }
    // The replacement skydome, cloud and volume paths all integrate
    // scattering themselves. Avoid regenerating BG3's transmittance,
    // irradiance and inscatter tables once replacement is active.
    if (enabled.load() && mode.load() >= 6 && c.program == Program::Atmosphere) {
        ++removedCompute;
        if (c.trace)
            c.events.push_back({~0u, "elide-atmosphere", {}});
        return true;
    }
    if (enabled.load() && (c.program == Program::Classify || c.program == Program::ClusterClear ||
                           c.program == Program::SSR || c.program == Program::ShadowDownsample)) {
        ++removedCompute;
        if (c.trace)
            c.events.push_back({~0u, "elide-compute", std::to_string(int(c.program))});
        return true;
    }
    if (!indirect || c.program != Program::Cluster)
        return false;
    if (offset == 0 || c.deferred) {
        c.replaced = false;
        if (!mode.load() || (!raw && !geo.ready.load()))
            return false;
        // The three consecutive variants supply the target views, strand
        // attachment and material table respectively. Keep the original
        // bindings for replay until we can replace all three together.
        if (!raw && arguments && c.compute &&
            (!c.deferred || c.deferred->count < c.deferred->pending.size())) {
            c.deferCluster(arguments);
            return true;
        }
        Inputs v{};
        if (c.deferred && c.deferred->count != c.deferred->pending.size())
            return false;
        bool complete =
            c.deferred ? v.resolve(d, c.deferred->pending[0].sets, &c.deferred->pending[1].sets, &c.csSets)
                       : v.resolve(d, c.csSets);
        if (raw && complete && !matches(v.width, v.height)) {
            log("diagnostic input %ux%u without reconstruction", v.width, v.height);
            resolution(v.width, v.height, false);
            return false; // first unmodified frame discovers the extent
        }
        if (!geo.ready.load())
            return false;
        if (!complete || !matches(v.width, v.height)) {
            if (shouldReportInputs(c) || d.frame.load() % 240 == 0)
                log("unsupported input signature %ux%u frame=%llu complete=%u images=%d%d%d%d%d%d%d "
                    "uniforms=%llu/%llu/%llu/%llu buffers=%d/%d/%d/%d/%d",
                    v.width, v.height, id(d.frame.load()), u32(complete), !!v.normal.image.imageView,
                    !!v.base.image.imageView, !!v.material.image.imageView, !!v.fiber.image.imageView,
                    !!v.depth.image.imageView, !!v.diffuse.image.imageView, !!v.specular.image.imageView,
                    id(v.lighting.buffer.range), id(v.camera.buffer.range), id(v.viewport.buffer.range),
                    id(v.params.buffer.range), int(v.scale.type), int(v.clusters.type), int(v.indices.type),
                    int(v.lights.type), int(v.projectors.type));
            return false;
        }
        if (!recordGuides(c, v))
            return false;
        if (mode.load() < 6)
            render(c, v);
        else {
            diffuseSerial.store(v.diffuseSerial);
            specularSerial.store(v.specularSerial);
        }
        if (c.deferred) {
            drops += c.deferred->count;
            c.stats.skips += c.deferred->count;
            c.deferred.reset();
        }
        c.replaced = true;
        c.stats.mode = mode.load();
        ++c.stats.replacements;
        lightingFrame.store(d.frame.load() + 1);
        auto count = ++replacements;
        if (count == 1 || c.trace || count % 600 == 0)
            log("replace lighting frame=%llu size=%ux%u mode=%d", id(d.frame.load()), v.width, v.height,
                mode.load());
    }
    if (!c.replaced || offset > 13 * 12 || offset % 12 != 0)
        return false;
    ++drops;
    ++c.stats.skips;
    return true;
}
void Renderer::pace() {
    if (!frameLimit && !pacer.activeRate)
        return;
    const auto now = Clock::now();
    const auto due = pacer.advance(now, enabled.load() ? frameLimit : 0);
    if (due > now) {
        std::this_thread::sleep_until(due);
        pacer.waitUs = u32(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - now).count());
    }
}
void Renderer::present() {
    auto frame = d.frame.load();
#ifdef __linux__
    if (frame == 120 && d.gameBuild == 7854485)
        setupGameThreads();
#endif
#ifdef _WIN32
    if (!useRR && frame % 8 == 1)
        ngx::connectWindows();
#endif
    if (frame % 240 == 0) {
        log("forward ReSTIR draws=%u unavailable=%u", forward.draws.exchange(0), forward.missed.exchange(0));
        log("suppression active=%u shadow passes=%u shadow draws=%u dispatches=%u volume replacements=%u "
            "total draws and clustered=%u",
            enabled.load(), removedPasses.exchange(0), shadowDraws.exchange(0), removedCompute.exchange(0),
            replacedVolume.exchange(0), drops.exchange(0));
    }
    if (d.frame.load() % 8 == 0) {
        std::ifstream config(dataDir() / "mode");
        int value;
        if (config >> value && value >= 0 && value <= 14 && value != mode.load()) {
            log("switching view to %d", value);
            mode.store(value);
        }
        // A live limit is optional. Reading it outside a timed run keeps
        // a measurement from spanning multiple pacing configurations.
        if (frame % 32 == 0 && !d.trace.sampling.load()) {
            std::ifstream limit(dataDir() / "limit");
            if (limit >> value && value >= 0 && value <= 1000 && u32(value) != frameLimit) {
                frameLimit = u32(value);
                log("present limit=%u fps", frameLimit);
            }
            if (d.trace.detail) {
                auto option = [&](const char* name, bool Restir::* field) {
                    std::ifstream control(dataDir() / name);
                    if (control >> value && (value == 0 || value == 1)) {
                        std::lock_guard lock(guideMutex);
                        if (active && active->restir.*field != bool(value)) {
                            active->restir.*field = value != 0;
                            active->restir.previous = {};
                            log("lighting setting %s=%d", name, value);
                        }
                    }
                };
                std::ifstream budgets(dataDir() / "refit_budgets");
                u32 opaque, masked, refresh;
                if (budgets >> opaque >> masked >> refresh && refresh >= 1 && refresh <= 180) {
                    std::lock_guard lock(mutex);
                    if (opaque <= geo.maxNewOpaque && masked <= geo.maxTransient &&
                        (geo.splitLimit != opaque || geo.transientLimit != masked ||
                         geo.refreshLimit != refresh)) {
                        geo.splitLimit = opaque;
                        geo.transientLimit = masked;
                        geo.refreshLimit = refresh;
                        log("refit budgets opaque=%u masked=%u refresh=%u", opaque, masked, refresh);
                    }
                }
                std::ifstream change(dataDir() / "refit_permille");
                if (change >> value && value >= -1 && value <= 250) {
                    std::lock_guard lock(mutex);
                    if (geo.layout.changeLimit != value) {
                        geo.layout.changeLimit = value;
                        if (value < 0)
                            log("adaptive refit change limit");
                        else
                            log("refit change limit=%d per thousand", value);
                    }
                }
                std::ifstream reuse(dataDir() / "gi_reuse");
                if (reuse >> value && value >= 0 && value <= 3) {
                    std::lock_guard lock(guideMutex);
                    if (active && active->restir.giReuse != value) {
                        active->restir.giReuse = value;
                        active->restir.previous = {};
                        log("GI reuse=%d", value);
                    }
                }
                std::ifstream metering(dataDir() / "meter");
                if (metering >> value && value >= 0 && value <= 3) {
                    std::lock_guard lock(guideMutex);
                    if (active && active->restir.meterLevel != u32(value)) {
                        active->restir.meterLevel = u32(value);
                        log("exposure neighbourhood level=%d", value);
                    }
                }
                std::ifstream haze(dataDir() / "haze_percent");
                if (haze >> value && value >= 0 && value <= 50) {
                    std::lock_guard lock(guideMutex);
                    if (active && active->restir.hazePercent != value) {
                        active->restir.hazePercent = value;
                        active->restir.previous = {};
                        log("solar scattering=%d percent", value);
                    }
                }
                auto sources = [&](const char* name, u32 Restir::* field) {
                    std::ifstream input(dataDir() / name);
                    u32 a, b, c, e;
                    if (!(input >> a >> b >> c >> e) || (a | b | c | e) >= 32)
                        return;
                    const u32 rig = a | (b << 5) | (c << 10) | (e << 15);
                    std::lock_guard lock(guideMutex);
                    if (active && active->restir.*field != rig) {
                        active->restir.*field = rig;
                        active->restir.previous = {};
                        log("%s %u %u %u %u", name, a, b, c, e);
                    }
                };
                sources("menu_lights", &Restir::menuLights);
                sources("forge_lights", &Restir::forgeLights);
                sources("colony_lights", &Restir::colonyLights);
                option("bounce_grid", &Restir::bounceGrid);
                option("roulette", &Restir::roulette);
                option("edge_reuse", &Restir::edgeReuse);
                option("sample_glossy", &Restir::sampleGlossy);
                option("glossy_roulette", &Restir::glossyRoulette);
                option("compact", &Restir::compact);
                option("queue_gi", &Restir::queueGI);
                option("authored_clouds", &Restir::authoredClouds);
                std::ifstream stride(dataDir() / "gi_stride");
                u32 x, y;
                if (stride >> x >> y && x >= 1 && x <= 3 && y >= 1 && y <= 3) {
                    std::lock_guard lock(guideMutex);
                    if (active) {
                        auto& r = active->restir;
                        auto w = groups(r.width, x), h = groups(r.height, y);
                        // Only the active prefix of each history buffer changes.
                        // An old pilot index is meaningless in the new grid.
                        if ((r.strideX != x || r.strideY != y) &&
                            u64(w) * h * 32 <= r.history[0].indirect.size) {
                            r.strideX = x;
                            r.strideY = y;
                            r.tilesX = w;
                            r.tilesY = h;
                            r.previous = {};
                            log("GI stride=%ux%u tiles=%ux%u", x, y, w, h);
                        }
                    }
                }
                option("multi_sky", &Restir::multipleSky);
                std::ifstream medium(dataDir() / "volume_mode");
                if (medium >> value && value >= 6 && value <= 8) {
                    std::lock_guard lock(guideMutex);
                    if (active && active->restir.volumeMode != value) {
                        active->restir.volumeMode = value;
                        active->restir.previous = {};
                        log("volume mode=%d", value);
                    }
                }
                std::ifstream radius(dataDir() / "volume_scatter_radius");
                if (radius >> value && value >= 0 && value <= 32) {
                    std::lock_guard lock(guideMutex);
                    if (active && active->restir.scatterRadius != u32(value)) {
                        active->restir.scatterRadius = u32(value);
                        active->restir.previous = {};
                        log("volume scatter radius=%d", value);
                    }
                }
                option("volume_light", &Restir::volumeLighting);
                option("volume_interleave", &Restir::interleave);
                option("volume_split", &Restir::split);
                option("aerial_light", &Restir::aerialLighting);
            }
        }
    }
    enabled.store(cull && !failed.load() && mode.load() >= 6 && lightingFrame.load() + 1 >= frame &&
                  geo.ready.load() + 1 >= frame && frame > 1);
    if (!enabled.load()) {
        diffuseSerial.store(0);
        specularSerial.store(0);
        assignmentCounter.store(0);
    }
}
} // namespace pt
