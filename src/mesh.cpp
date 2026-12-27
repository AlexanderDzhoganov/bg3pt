#include "render.hpp"
#include "upload.hpp"
#include <cmath>
#include <utility>

namespace pt {
namespace {
constexpr u32 triangleStride = 48;
constexpr auto asStage = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
constexpr auto writeAS = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
constexpr auto readAS = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
constexpr auto deviceAddress = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

// Verified rigid variants on 7854485. Include both camera and caster streams.
// A heightfield needs its own expansion from the actual source textures.
// Deforming meshes cannot be inferred from the vertex layout alone.
VertexLayout::Source source(Hash hash, u32& param) {
    switch (hash) {
    // These use a model matrix at set 1, binding 0, plus per-vertex
    // displacements. Only the origin is usable before deformation.
    case 0xbecdc841cfd765b0ull:
    case 0xe51face876745eb8ull:
    case 0x3e54034ae387c1beull:
    case 0x86b9c014b70c9933ull:
    case 0x708b43b8c34a0052ull:
    case 0x6b4269b7cdfb7a97ull:
        return VertexLayout::Deformed;
    case 0x3d5ace3c83edef98ull:
    case 0x487f8519d5bacc24ull:
        return VertexLayout::Heightfield;
    // The corresponding Last Light draw uses a position at location 0,
    // a per-instance 3x4 transform at 1..3 and a UV at 4. Culling can
    // change the entire instance list without changing the triangle count.
    case 0xe223421de8f3782eull:
    case 0x78e96a7fd7d168eaull:
    case 0xc7ad2ab8b9094cbaull:
    case 0x488ce6c59a1d5d21ull:
    case 0x7ae3c74d121a9aadull:
    case 0x2285e12bbe434fd2ull:
    case 0x72cdf3494e529e56ull:
    case 0xd243be1870c9851dull:
    case 0x488f76b04f9c272aull:
    case 0x99ec1fc85d14e593ull:
    case 0xb614eb2334cf553aull:
    case 0x26011c7954402b19ull:
    case paintedCasterVertex:
    case 0x13adfb47500e8b05ull:
    case 0x8f0668e2f8ef19d1ull:
        return VertexLayout::Instances;
    case 0xce60e6d2b3982244ull:
    case 0x500b8bd6b842740dull:
    case 0x4491627d386310f6ull:
    case 0x68fdcc694d13c6d8ull:
    case 0x6d2d80f3bc5058b9ull:
    case 0x9f1e4b3d7c1e04e0ull:
        param = 32;
        return VertexLayout::Translated;
    case 0xc608b6ff56876c6dull:
    case 0x58902218db5bef9full:
    case 0x67aec1d23effdb4dull:
        param = 0;
        return VertexLayout::Translated;
    case 0x398b6a4d5b7cf62bull:
    case 0x8044841f04d01e8cull: // depth variant has UV at location 1
    case 0x48c0323ce1a0241aull:
    case 0x5b76d061f4ce7633ull:
    case 0x4cc5556fb7b129eaull:
    case 0xb6c57d335834095cull:
    case 0x3f7d92c24e5d38f9ull:
    case 0xc6c210c02a9bc06eull:
        param = 64;
        return VertexLayout::Uniform;
    // The two Rivington models can share vertex and index buffers across
    // different placements. This variant stores the posed stream index
    // immediately after the first vec3 following its model matrix.
    case 0xb6ebea9480b60052ull:
        param = 76;
        return VertexLayout::Uniform;
    // The park's rigid and skinned variants share the model matrix
    // and two vec4s before the index into the posed vertex stream.
    case 0xbf0b6a66c1eb5996ull:
    case 0xb9828e8c8eb37760ull:
    case 0xcd724503d926c0bcull:
    case 0xd58f7ae6d35ec673ull:
    case 0xf65d1285216ec899ull:
    case 0x89ba4cc775045f65ull:
    case 0xec6cbdb9ee198a7bull:
    case 0xa811a331984103ddull:
        param = 96;
        return VertexLayout::Uniform;
    default:
        return VertexLayout::Dynamic;
    }
}
// The canopy variants apply wind after instancing. Only use their
// undisplaced shape outside the camera set, with the original UV mask.
// Locations differ between permutations even for the same base mesh.
struct WindInput {
    u32 position{}, rows{}, uv{};
    bool translated{};
};
WindInput windInput(Hash hash) {
    switch (hash) {
    // Two control attributes precede the per-instance transform.
    // The final UV sits one location beyond the other wind layouts.
    case 0xad3771861f557175ull:
        return {5, 2, 6};
    case 0x76a60d2af7639975ull:
    case 0x2f91b4ee50d8dd13ull:
    case 0x00113d0ded4d4846ull:
    case 0xd2bca007e448fd15ull:
    case 0xf3c7fc8a8509c18bull:
    case 0x5f34bc72c4d5e3e2ull:
        return {4, 0, 5};
    case 0x30814b14e2ea52ccull:
    case 0x5baf143898c38983ull:
    case 0xbfa2a4ed38fbb5dcull:
        return {4, 1, 5};
    case 0xdeaaf31a7763ea34ull:
        return {3, 0, 4, true};
    case 0xe7104c216b25cf7full:
    case 0x52594ba5b4d0dc8dull:
        return {3, 0, 4};
    case 0x458232c0d48f6238ull:
    case 0xd88329a434535551ull:
    case 0xd94e0511dec7a414ull:
    case 0xac2a7657ea925ae7ull:
        return {0, 1, 5};
    case 0xc9e08d36ad4f47c7ull:
    case 0x197944778e748b70ull:
    case 0xca9b042801992b90ull:
    case 0x84566665cfb73089ull:
    case 0x11b8a7e5d76e8320ull:
        return {0, 1, 4};
    case 0x1d7caf4565dfaed4ull:
    case 0xf2e0f2988eb81111ull:
    case 0xeb475ec69ad93357ull:
    case 0x6e4277b96fa0b8f1ull:
        return {0, 1, 4, true};
    default:
        return {};
    }
}
u32 instanceMesh(const Shape& s) {
    // Material descriptors and UV maps can differ between draw variants.
    // Match the source mesh, index range and unmodified instance rows.
    u64 key = placementKey(s, {});
    return u32(key ^ (key >> 32));
}
// Match mixRow in instances.hlsl when only one pass maps its transform
// buffer to the host. A precomputed key needs no second copy of the rows.
u32 hostKey(const Shape& shape, const VkTransformMatrixKHR& transform) {
    auto h = instanceMesh(shape);
    for (auto& row : transform.matrix) {
        for (int i = 0; i < 4; ++i) {
            auto q = std::nearbyint(row[i] * (i == 3 ? 64.f : 512.f));
            h = (h ^ u32(int(q))) * 16777619u;
        }
    }
    return h;
}
InstanceMatrices::Job instanceJob(const Placement& placement, u32 base, u32 dst,
                                  const VkTransformMatrixKHR& t) {
    return {base + placement.matrix - 1,
            dst,
            instanceMesh(placement.shape),
            u32(placement.panelBend),
            {t.matrix[0][3], t.matrix[1][3], t.matrix[2][3]},
            0};
}
bool valid(const VkTransformMatrixKHR& t) {
    auto& a = t.matrix;
    for (auto& row : a)
        for (float x : row)
            if (!std::isfinite(x) || std::abs(x) > 1e6f)
                return false;
    float det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
                a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    return std::abs(det) > 1.e-14f;
}
VkDeviceSize roundUp(VkDeviceSize n, u32 a = 256) {
    return (n + a - 1) & ~(VkDeviceSize(a) - 1);
}
} // namespace
VertexLayout rigidLayout(const VkGraphicsPipelineCreateInfo& ci, Hash hash) {
    auto vi = ci.pVertexInputState;
    VertexLayout r{};
    auto wind = windInput(hash);
    r.kind = source(hash, r.parameter);
    if (wind.uv) {
        r.wind = true;
        r.kind = wind.translated ? VertexLayout::Translated : VertexLayout::Instances;
        r.parameter = wind.translated ? 32 : 0;
    }
    if (!vi || r.kind == VertexLayout::Dynamic || !ci.pInputAssemblyState ||
        ci.pInputAssemblyState->topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST ||
        ci.pInputAssemblyState->primitiveRestartEnable)
        return {};
    std::array<const VkVertexInputAttributeDescription*, 7> input{};
    for (u32 j = 0; j < vi->vertexAttributeDescriptionCount; ++j) {
        auto& a = vi->pVertexAttributeDescriptions[j];
        if (a.location < input.size())
            input[a.location] = &a;
    }
    auto stride = [&](u32 binding, VkVertexInputRate rate) {
        for (u32 j = 0; j < vi->vertexBindingDescriptionCount; ++j) {
            auto& desc = vi->pVertexBindingDescriptions[j];
            if (desc.binding == binding && desc.inputRate == rate)
                return desc.stride;
        }
        return 0u;
    };
    if (r.kind == VertexLayout::Heightfield) {
        if (!input[0] || input[0]->binding >= 16)
            return {};
        r.position = input[0]->binding;
        r.offset = input[0]->offset;
        r.stride = stride(r.position, VK_VERTEX_INPUT_RATE_VERTEX);
        switch (input[0]->format) {
        case VK_FORMAT_R8G8_UINT:
            r.parameter = 1;
            break;
        case VK_FORMAT_R16G16_UINT:
            r.parameter = 2;
            break;
        case VK_FORMAT_R32G32_UINT:
            r.parameter = 4;
            break;
        default:
            return {};
        }
        if (r.stride < r.parameter * 2 || r.offset % r.parameter || r.stride % r.parameter)
            return {};
        return r;
    }
    const auto positionLocation = hash == 0x3e54034ae387c1beull   ? 1u
                                  : hash == 0x6b4269b7cdfb7a97ull ? 2u
                                                                  : wind.position;
    auto position = input[positionLocation];
    if (!position || position->format != VK_FORMAT_R32G32B32_SFLOAT || position->binding >= 16)
        return {};
    r.position = position->binding;
    r.offset = position->offset;
    r.stride = stride(r.position, VK_VERTEX_INPUT_RATE_VERTEX);
    if (r.stride < 12 || r.stride % 4 || r.offset % 4)
        return {};
    if (r.kind == VertexLayout::Deformed)
        return r;
    const auto modelUV = hash == 0xd58f7ae6d35ec673ull ? 2u : 1u;
    if (auto uv = input[r.wind                            ? wind.uv
                        : r.kind == VertexLayout::Uniform ? modelUV
                                                          : 4u];
        uv && uv->binding < 16 && !(uv->offset % 4)) {
        r.uv = uv->binding;
        r.uvOffset = uv->offset;
        r.uvStride = stride(uv->binding, VK_VERTEX_INPUT_RATE_VERTEX);
        if (r.uvStride && r.uvStride % 4 == 0) {
            switch (uv->format) {
            case VK_FORMAT_R16G16_SFLOAT:
            case VK_FORMAT_R16G16B16A16_SFLOAT:
                r.uvFormat = 1;
                break;
            case VK_FORMAT_R32G32_SFLOAT:
            case VK_FORMAT_R32G32B32A32_SFLOAT:
                r.uvFormat = 2;
                break;
            case VK_FORMAT_R16G16_UNORM:
                r.uvFormat = 3;
                break;
            case VK_FORMAT_R16G16_SNORM:
                r.uvFormat = 4;
                break;
            default:
                break;
            }
        }
    }
    if (r.kind == VertexLayout::Uniform)
        return r;
    auto rows = r.wind ? wind.rows : 1;
    if (!input[rows] || input[rows]->binding >= 16)
        return {};
    r.matrices = input[rows]->binding;
    r.matrixOffset = input[rows]->offset;
    r.matrixStride = stride(r.matrices, VK_VERTEX_INPUT_RATE_INSTANCE);
    if (r.matrixStride < 48)
        return {};
    for (u32 j = 0; j < 3; ++j) {
        auto a = input[rows + j];
        if (!a || a->binding != r.matrices || a->format != VK_FORMAT_R32G32B32A32_SFLOAT ||
            a->offset != r.matrixOffset + 16u * j)
            return {};
    }
    return r;
}
u64 placementKey(const Shape& shape, const VkTransformMatrixKHR& transform) {
    u64 key = (shape.vertex * 1099511628211ull + shape.index) ^ shape.terrain;
    for (auto& row : transform.matrix) {
        for (int k = 0; k < 4; ++k) {
            // Avoid twelve llround calls per placement. Scaling these floats
            // by powers of two in double keeps ties exact. Round half steps
            // away from zero, including negative translations.
            const double x = row[k] * (k == 3 ? 256.0 : 1024.0);
            auto q =
                std::abs(x) < 0x1p52 ? static_cast<long long>(x + std::copysign(.5, x)) : std::llround(x);
            key = (key ^ u64(q)) * 1099511628211ull;
        }
    }
    return key ^ (shape.first + u64(shape.count) * 37 + u64(shape.start) * 19 + u64(u32(shape.base)) * 149);
}

void PlacementSet::grow() {
    auto old = std::move(buckets);
    buckets.assign(std::max<size_t>(64, 2 * old.size()), 0);
    count = 0;
    for (auto key : old)
        if (key)
            insert(key);
}
void PlacementSet::clear() {
    std::fill(buckets.begin(), buckets.end(), 0);
    count = 0;
    zero = false;
}
bool PlacementSet::insert(u64 key) {
    // Zero is the empty bucket marker and is itself a valid key.
    if (!key)
        return !std::exchange(zero, true);
    if (count * 2 >= buckets.size())
        grow();
    // The upper bits distinguish translations on a regular grid.
    size_t mask = buckets.size() - 1;
    size_t i = size_t(key ^ (key >> 32)) & mask;
    while (buckets[i]) {
        if (buckets[i] == key)
            return false;
        i = (i + 1) & mask;
    }
    buckets[i] = key;
    ++count;
    return true;
}

u64 Shape::key() const {
    // Independent resource generations often advance by the same small
    // steps. Fold them in separately to preserve their order.
    u64 h = vertex * 1099511628211ull;
    auto mix = [&](u64 x) { h = (h ^ x) * 1099511628211ull; };
    mix(index);
    mix((u64(start) << 32) | stride);
    mix((u64(first) << 32) | indexSize);
    mix((u64(count) << 32) | u32(base));
    mix(cutout | (u32(unlitBlack) << 1) | (u32(cameraCopy) << 2) | (u32(cutaway) << 3));
    mix((u64(tile) << 32) | uvStart);
    mix(uv);
    mix(terrain);
    if (paint) {
        mix(paint);
        mix((u64(paintStart) << 32) | paintStride);
        mix(paintFormat);
    }
    mix(gridBytes);
    mix((u64(uvStride) << 32) | uvFormat);
    return h;
}
u64 TerrainSource::key() const {
    static_assert(sizeof(params) == 32);
    u64 key = hashBytes(&params, sizeof(params));
    key = (key ^ heightId) * 1099511628211ull;
    key = (key ^ holesId) * 1099511628211ull;
    return key ? key : 1;
}
namespace {
u64 textureId(Device& d, VkDescriptorImageInfo info) {
    auto v = lookup(d.views, info.imageView);
    auto img = v ? lookup(d.images, v->image) : nullptr;
    if (!img || v->type != VK_IMAGE_VIEW_TYPE_2D || v->range.baseMipLevel || v->range.baseArrayLayer ||
        !(img->usage & VK_IMAGE_USAGE_SAMPLED_BIT))
        return 0;
    return img->serial;
}
// Terrain vertices address staggered grid locations. The source pair and
// patch origin distinguish instances sharing the same small index mesh.
bool terrainPlacements(Device& d, Command& c, Placement item, u32 copies, u32 firstInstance) {
    auto& batch = *c.raster.rigid;
    if (firstInstance >= 128 || copies > 128 - firstInstance)
        return false;
    auto model = d.mapped(c.gfxSets.read(d, 1, 0).buffer, 64);
    auto map = d.mapped(c.gfxSets.read(d, 4, 0).buffer, 64);
    auto origins = d.mapped(c.gfxSets.read(d, 4, 1).buffer, (firstInstance + copies) * 16);
    auto surface = c.gfxSets.read(d, 4, 2);
    auto mask = c.gfxSets.read(d, 4, 3);
    if (!model || !map || !origins || surface.type != ReadImage || mask.type != ReadImage)
        return false;
    TerrainSource src{};
    src.height = surface.image;
    src.holes = mask.image;
    src.heightId = textureId(d, src.height);
    src.holesId = textureId(d, src.holes);
    if (!src.heightId || !src.holesId)
        return false;
    auto& p = src.params;
    std::memcpy(p.invSize, map, 8);
    std::memcpy(&p.scale, map + 48, 4);
    std::memcpy(&p.bias, map + 52, 4);
    std::memcpy(p.bounds, map + 56, 8);
    if (!std::isfinite(p.scale) || !std::isfinite(p.bias))
        return false;
    for (int j = 0; j < 2; ++j)
        if (!(p.invSize[j] > 0 && p.invSize[j] <= 1 && p.bounds[j] > 0 && p.bounds[j] < 1.e6f))
            return false;
    float mat[4][4];
    std::memcpy(mat, model, sizeof(mat));
    for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 4; ++k)
            item.transform.matrix[j][k] = mat[k][j];
        if (c.raster.casterPass)
            item.transform.matrix[j][3] += batch.origin[j];
    }
    if (!valid(item.transform))
        return false;
    item.shape.cutout = false;
    item.shape.gridBytes = c.raster.vertexLayout.parameter;
    const auto count = batch.entries.size(), fields = batch.fields.size();
    for (u32 j = 0; j < copies; ++j) {
        auto origin = origins + (j + firstInstance) * 16;
        std::memcpy(&p.origin[0], origin, 4);
        std::memcpy(&p.origin[1], origin + 8, 4);
        if (!std::isfinite(p.origin[0]) || !std::isfinite(p.origin[1])) {
            batch.entries.resize(count);
            batch.fields.resize(fields);
            return false;
        }
        item.shape.terrain = src.key();
        item.field = u32(batch.fields.size());
        batch.fields.push_back(src);
        batch.entries.push_back(item);
    }
    return true;
}
} // namespace
bool RigidPool::collect(Geometry& g, Command& c, u32 vertices, u32 copies, u32 firstIndex, int base,
                        u32 firstInstance) {
    auto& r = c.raster;
    auto& batch = *r.rigid;
    auto& layout = r.vertexLayout;
    const bool field = layout.kind == VertexLayout::Heightfield;
    Placement item{};
    if (r.panel && vertices == 6 && deviceTransforms && layout.kind == VertexLayout::Instances) {
        // The flat sun cards use a bend weight based on the position
        // divided by the mesh extent. A nonzero height with zero span
        // puts every corner at the clamp limit when wind is active.
        std::shared_lock tracker(d.mutex);
        auto bounds = d.mapped(c.gfxSets.read(d, 1, 0).buffer, 32);
        auto material = d.mapped(c.gfxSets.read(d, 1, 1).buffer, 8);
        auto world = d.mapped(c.gfxSets.read(d, 0, 1).buffer, 48);
        if (bounds && material && world) {
            float box[8], params[2], wind;
            std::memcpy(box, bounds, sizeof(box));
            std::memcpy(params, material, sizeof(params));
            std::memcpy(&wind, world + 44, sizeof(wind));
            item.panelBend = box[1] == box[5] && box[1] != 0 && box[4] > box[0] && box[6] > box[2] &&
                             params[0] > 0 && params[1] == 0 && wind > 0;
        }
    }
    // Four bent corners need two distinct affine transforms. Keep the
    // original UVs and cache each half once, even across shadow cascades.
    const u32 pageSize = item.panelBend ? 1 : pageTriangles;
    const u32 pages = groups(vertices / 3, pageSize);
    const u64 requested = u64(copies) * pages;
    if ((field && (!useTerrain || !layout.parameter)) || !vertices || vertices % 3 || copies == 0 ||
        firstInstance == ~0u || !c.indices ||
        (c.indexType != VK_INDEX_TYPE_UINT16 && c.indexType != VK_INDEX_TYPE_UINT32) ||
        layout.kind == VertexLayout::Dynamic || copies > maxInstances ||
        batch.entries.size() + requested >= maxInstances) {
        ++batch.unsupported;
        return false;
    }
    item.wind = layout.wind;
    item.treeCaster = r.treeCaster;
    item.vertices = c.vertices[layout.position];
    item.indices = c.indices;
    auto& s = item.shape;
    s.indexSize = c.indexType == VK_INDEX_TYPE_UINT16 ? 2 : 4;
    s.stride = layout.stride;
    s.base = base;
    s.count = vertices / 3;
    s.cutout = r.masked;
    const auto count = batch.entries.size(), fields = batch.fields.size();
    // A cold 80k mesh should not require a single 80k idle region. Divide
    // only at triangle boundaries and use the exact same ranges for camera
    // and caster placements, including GPU-only instance markers.
    auto slice = [&](Placement part, u32 page) {
        const auto start = page * pageSize;
        part.shape.first += start * 3 * part.shape.indexSize;
        part.shape.count = std::min(part.shape.count - start, pageSize);
        return part;
    };
    {
        std::shared_lock tracker(d.mutex);
        auto vb = lookup(d.buffers, item.vertices);
        auto ib = lookup(d.buffers, item.indices);
        auto firstPos = c.vertexOffsets[layout.position] + layout.offset;
        auto firstByte = c.indexOffset + u64(firstIndex) * s.indexSize;
        if (!vb || !ib || (vb->usage & ib->usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) == 0 ||
            firstPos % (field ? layout.parameter : 4) ||
            firstPos + (field ? layout.parameter * 2 : 12) > vb->size || (field && vb->size % 4) ||
            firstByte % s.indexSize || firstByte + u64(s.indexSize) * vertices > ib->size ||
            firstByte + u64(s.indexSize) * vertices > (1ull << 32) || ib->size % 4) {
            ++batch.invalid;
            return false;
        }
        s.vertex = vb->serial;
        s.index = ib->serial;
        s.start = u32(firstPos);
        s.first = u32(firstByte);
        if (!r.casterPass && !s.cutout && !r.tile && layout.kind == VertexLayout::Translated) {
            // Opaque black light blockers have no texture. Their G-buffer
            // material is explicitly unlit with zero emission and albedo.
            auto pipeline = lookup(d.pipelines, c.graphics);
            s.unlitBlack = pipeline && pipeline->vertex() == 0x67aec1d23effdb4dull &&
                           pipeline->fragment() == 0xb4f79607f359be2dull;
        }
        if (r.tile && layout.uvFormat) {
            auto uv = c.vertices[layout.uv];
            auto desc = lookup(d.buffers, uv);
            auto firstUV = c.vertexOffsets[layout.uv] + layout.uvOffset;
            if (desc && (desc->usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) && firstUV % 4 == 0 &&
                firstUV + (layout.uvFormat == 2 ? 8u : 4u) <= desc->size) {
                item.uv = uv;
                s.uv = desc->serial;
                s.uvStart = u32(firstUV);
                s.uvStride = layout.uvStride;
                s.uvFormat = layout.uvFormat;
                s.tile = r.tile;
            }
        }
        if (auto alpha = r.alphaInput;
            r.tile && !s.tile && alpha && alpha->uv && alpha->uvFormat && alpha->uvStride) {
            auto uv = lookup(d.buffers, alpha->uv);
            if (uv && uv->serial == alpha->uvSerial &&
                u64(alpha->uvOffset) + (alpha->uvFormat == 2 ? 8u : 4u) <= uv->size) {
                item.uv = alpha->uv;
                s.uv = alpha->uvSerial;
                s.uvStart = alpha->uvOffset;
                s.uvStride = alpha->uvStride;
                s.uvFormat = alpha->uvFormat;
                s.tile = r.tile;
            }
        }
        // With a missing map or an unknown fragment variant this mesh
        // could seal a window or an entire archway in the shadow view.
        if (r.vertexHash == paintedCasterVertex && !(r.casterPass && r.stone == 3 && s.cutout && s.tile)) {
            ++batch.missingAlpha;
            return false;
        }
        if (r.stone >= 3 && s.tile) {
            auto& a = r.erosion;
            auto fmt = a.format;
            if (a.binding >= c.vertices.size() || a.rate != VK_VERTEX_INPUT_RATE_VERTEX || !a.stride ||
                a.stride % 4 ||
                (fmt != VK_FORMAT_R8G8B8A8_UNORM && fmt != VK_FORMAT_B8G8R8A8_UNORM &&
                 fmt != VK_FORMAT_R32G32B32A32_SFLOAT && fmt != VK_FORMAT_R16G16B16A16_SFLOAT))
                return false;
            item.paint = c.vertices[a.binding];
            auto data = lookup(d.buffers, item.paint);
            auto first = c.vertexOffsets[a.binding] + a.offset;
            const auto need = fmt == VK_FORMAT_R32G32B32A32_SFLOAT   ? 16u
                              : fmt == VK_FORMAT_R16G16B16A16_SFLOAT ? 8u
                                                                     : 4u;
            if (!data || !(data->usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) || first % 4 ||
                first > UINT32_MAX || first + need > data->size || !data->serial)
                return false;
            s.paint = data->serial;
            s.paintStart = u32(first);
            s.paintStride = a.stride;
            s.paintFormat = fmt == VK_FORMAT_R8G8B8A8_UNORM        ? 1
                            : fmt == VK_FORMAT_B8G8R8A8_UNORM      ? 2
                            : fmt == VK_FORMAT_R32G32B32A32_SFLOAT ? 3
                                                                   : 4;
            // Low bits describe the stream, high bits select the paint packing.
            s.paintFormat |= (r.stone - 3) << 3;
        }
        // A wind-displaced mesh with no material is often a large fan of
        // almost transparent quads. Reject a proxy without its alpha mask.
        if (item.wind && r.casterPass && (!r.masked || !s.tile)) {
            ++batch.missingAlpha;
            return false;
        }
        // Never turn a missing alpha source into a solid overhead plane.
        if (r.panel &&
            (s.tile <= TextureCache::limit || s.tile > TextureCache::limit + TextureCache::large)) {
            ++batch.unsupported;
            return false;
        }
        if (!batch.cameraRead) {
            auto camera = c.gfxSets.read(d, 0, 2).buffer;
            auto p = d.mapped(camera, 220);
            if (!p) {
                ++batch.notMapped;
                return false;
            }
            std::memcpy(batch.origin.data(), p + 208, 12);
            batch.cameraRead = true;
        }
        if (field) {
            if (!terrainPlacements(d, c, item, copies, firstInstance)) {
                ++batch.unsupported;
                return false;
            }
            g.textures.terrain(c, count, copies);
        } else {
            std::array<float, 3> bias{};
            MappedRange upload{};
            if (layout.kind != VertexLayout::Instances) {
                auto uniform = c.gfxSets.read(d, 1, 0).buffer;
                const bool deformed = layout.kind == VertexLayout::Deformed;
                const bool model = layout.kind == VertexLayout::Uniform;
                size_t bytes = deformed ? 64 : size_t(layout.parameter) + (model ? 4 : 12);
                auto p = d.mapped(uniform, model ? std::max<size_t>(64, bytes) : bytes, &upload);
                if (!p) {
                    ++batch.notMapped;
                    return false;
                }
                if (model || deformed) {
                    u32 skin{};
                    if (!deformed)
                        std::memcpy(&skin, p + layout.parameter, 4);
                    if (deformed || copies != 1 || skin) {
                        // Different actors can share a skinned mesh and an index
                        // range. Draw order and the skin buffer offset both vary
                        // with visibility. Preserve ownership around the actor's
                        // world position, while still capturing the current pose.
                        if (copies == 1 && g.stablePoses && !r.casterPass) {
                            float origin[3];
                            std::memcpy(origin, p + 48, sizeof(origin));
                            u64 key = placementKey(s, {});
                            bool finite = true;
                            for (u32 j = 0; j < 3; j++) {
                                double x = double(origin[j]) + batch.origin[j];
                                if (!(std::abs(x) < 1.e7)) {
                                    finite = false;
                                    break;
                                }
                                key = (key ^ u64(std::llround(x * .5))) * 1099511628211ull;
                            }
                            if (finite)
                                batch.instanceBlock = key | 1ull;
                        }
                        ++batch.unsupported;
                        return false;
                    }
                    float mat[4][4];
                    readTransform(mat, p, upload.uncached);
                    for (int j = 0; j < 3; ++j)
                        for (int col = 0; col < 4; ++col)
                            item.transform.matrix[j][col] = mat[col][j];
                } else
                    readTranslation(bias.data(), p + layout.parameter, upload.available - layout.parameter,
                                    upload.uncached);
            }
            const std::byte* ptr = nullptr;
            if (layout.kind != VertexLayout::Uniform) {
                VkDescriptorBufferInfo desc{c.vertices[layout.matrices],
                                            c.vertexOffsets[layout.matrices] + layout.matrixOffset +
                                                u64(firstInstance) * layout.matrixStride,
                                            VK_WHOLE_SIZE};
                u64 bytes = u64(copies - 1) * layout.matrixStride + 48;
                ptr = d.mapped(desc, bytes, &upload);
                if (!ptr) {
                    auto b = lookup(d.buffers, desc.buffer);
                    auto& stream = batch.stream;
                    if (!deviceTransforms || !b || !(b->usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) ||
                        desc.offset % 4 || layout.matrixStride % 4 || desc.offset > b->size ||
                        bytes > b->size - desc.offset || bytes > matrices.bytes - stream.size ||
                        (r.casterPass && !r.elide) ||
                        (!r.casterPass && batch.markers.size() + requested > maxInstances)) {
                        if (!r.casterPass)
                            batch.unknownPose.insert(s.vertex);
                        ++batch.missingMatrices;
                        ++batch.notMapped;
                        return false;
                    }
                    if (g.stableWind && !r.casterPass) {
                        // Deformed and rigid grass both have GPU-only
                        // instance blocks. Their draw order changes with
                        // visibility even when index counts coincide.
                        batch.instanceBlock =
                            (placementKey(s, {}) ^ (b->serial * 0x9e3779b97f4a7c15ull) ^ desc.offset) | 1ull;
                    }
                    // The camera still registers every instance to reject duplicate
                    // offscreen casters, even when its last wind deformation can be used.
                    if (g.wind.period && !r.casterPass && item.wind && s.tile &&
                        r.vertexHash == 0xeb475ec69ad93357ull && layout.kind == VertexLayout::Translated &&
                        (s.count == 329 || s.count == 443) && s.count * copies >= 12000 && pages == 1) {
                        auto uv = lookup(d.buffers, item.uv);
                        auto& w = batch.wind;
                        WindSource source{s, b->serial, desc.offset, layout.matrixStride};
                        const Buffer* inputs[] = {vb, ib, uv, b};
                        bool valid = uv && uv->serial == s.uv;
                        for (u32 j = 0; valid && j < 4; ++j) {
                            const auto& input = *inputs[j];
                            auto memory = lookup(d.memories, input.memory);
                            valid = memory && !memory->ptr && !input.writable;
                            if (valid)
                                source.versions[j] = input.writes + memory->mappings;
                        }
                        if (valid) {
                            w.source = source;
                            for (u32 i = 0; i < 3; i++)
                                w.anchor[i] = bias[i] + batch.origin[i];
                        }
                    }
                    batch.deviceVertices.insert(s.vertex);
                    stream.copies.push_back({desc.buffer, b->serial, {desc.offset, stream.size, bytes}});
                    item.matrix = stream.size + 1;
                    stream.size += u32(bytes);
                    for (int axis = 0; axis < 3; ++axis)
                        item.transform.matrix[axis][3] =
                            bias[axis] + (r.casterPass ? batch.origin[axis] : 0.f);
                    for (u32 page = 0; page < pages; ++page) {
                        auto part = slice(item, page);
                        for (u32 j = 0; j < copies; ++j) {
                            if (r.casterPass)
                                batch.entries.push_back(part);
                            else
                                batch.markers.push_back(instanceJob(part, 0, ~0u, part.transform));
                            part.matrix += layout.matrixStride;
                        }
                    }
                    if (item.wind)
                        batch.windTris += copies * s.count;
                    if (r.casterPass)
                        batch.staticTris += copies * s.count;
                    // Camera draws use their exact transform feedback stream.
                    return r.casterPass;
                }
            }
            for (u32 j = 0; j < copies; ++j) {
                if (ptr)
                    readTransform(item.transform, ptr + u64(j) * layout.matrixStride, upload.uncached);
                for (int axis = 0; axis < 3; ++axis)
                    item.transform.matrix[axis][3] += bias[axis] + (r.casterPass ? batch.origin[axis] : 0);
                if (!valid(item.transform)) {
                    batch.entries.resize(count);
                    ++batch.invalid;
                    return false;
                }
                batch.entries.push_back(item);
            }
        }
    }
    if (r.cutaway && !r.casterPass && !r.tile && !s.cutout && !s.unlitBlack &&
        layout.kind == VertexLayout::Instances)
        g.textures.applyCutaway(c, count, copies, firstInstance);
    if (pages > 1) {
        for (u32 page = 1; page < pages; ++page)
            for (u32 j = 0; j < copies; ++j)
                batch.entries.push_back(slice(batch.entries[count + j], page));
        for (u32 j = 0; j < copies; ++j)
            batch.entries[count + j].shape.count = pageSize;
    }
    auto markFeedback = [&] {
        for (size_t i = count; i < batch.entries.size(); ++i) {
            auto& e = batch.entries[i];
            batch.animated.push_back(placementKey(e.shape, e.transform));
            if (deviceTransforms && !field)
                batch.hostMarkers.push_back(hostKey(e.shape, e.transform));
        }
    };
    if (item.wind) {
        batch.windTris += copies * s.count;
        if (!r.casterPass) {
            if (g.stableWind) {
                // Visible trees are compacted into a new matrix stream on
                // every cull. Use absolute transforms instead of ring offsets.
                batch.windPlacements.reserve(copies);
                for (u32 j = 0; j < copies; ++j) {
                    auto& e = batch.entries[count + j];
                    u64 key = placementKey(e.shape, {});
                    for (u32 k = 0; k < 3; k++) {
                        auto& row = e.transform.matrix[k];
                        for (u32 m = 0; m < 3; m++)
                            key = (key ^ u64(std::llround(row[m] * 64))) * 1099511628211ull;
                        key = (key ^ u64(std::llround((row[3] + batch.origin[k]) * 8))) * 1099511628211ull;
                    }
                    batch.windPlacements.push_back(key | 1ull);
                }
            }
            markFeedback();
            batch.entries.resize(count);
            // Capture the deformed vertices in the primary view.
            return false;
        }
    }
    if (!r.casterPass) {
        std::lock_guard lock(mutex);
        auto frame = d.frame.load();
        // The clipped and solid copies in a single draw use different
        // BLAS opacity flags. Acquire both before emitting any instances.
        const u32 group = field || r.cutaway ? 1 : copies;
        for (size_t i = count; i < batch.entries.size(); i += group) {
            auto& shape = batch.entries[i].shape;
            auto slot = acquire(g, shape, frame);
            if (slot && slot->usable > frame && shape.paint) {
                // A shadow command buffer may already be building the
                // same painted mesh. Feedback lacks its colour stream and
                // the shadow build cannot be used until the next frame.
                // Keep a separate camera slot for this first encounter.
                // Both copies still describe the same placement.
                for (u32 j = 0; j < group; ++j)
                    batch.entries[i + j].shape.cameraCopy = true;
                slot = acquire(g, shape, frame);
            }
            if (!slot || slot->usable > frame) {
                markFeedback();
                batch.entries.resize(count);
                batch.fields.resize(fields);
                ++batch.uncached;
                return false;
            }
        }
    }
    batch.staticTris += copies * s.count;
    return true;
}

namespace {
struct StaticBuild {
    VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    VkAccelerationStructureBuildGeometryInfoKHR info{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    VkAccelerationStructureBuildRangeInfoKHR range{};
    StaticBuild(const Geometry& g, u32 start, u32 count, bool masked) {
        auto& desc = geometry.geometry.triangles;
        geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geometry.flags = masked ? 0 : VK_GEOMETRY_OPAQUE_BIT_KHR;
        desc.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        desc.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        desc.vertexData.deviceAddress = g.stream.address + u64(start) * triangleStride;
        desc.vertexStride = 16;
        desc.maxVertex = 3 * count - 1;
        desc.indexType = VK_INDEX_TYPE_NONE_KHR;
        info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        info.geometryCount = 1;
        info.pGeometries = &geometry;
        range.primitiveCount = count;
    }
};
} // namespace
RigidPool::~RigidPool() {
    for (auto& slot : slots)
        if (slot->blas)
            d.vk.DestroyAccelerationStructureKHR(d.handle, slot->blas, nullptr);
}
RigidPool::Block* RigidPool::grow(VkDeviceSize bytes) {
    auto block = std::make_unique<Block>(d);
    constexpr auto usage = deviceAddress | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    if (!block->create(bytes, usage))
        return nullptr;
    committed += bytes;
    return storage.emplace_back(std::move(block)).get();
}
RigidPool::Block* RigidPool::spaceFor(VkDeviceSize bytes) {
    // When a large page does not fit, smaller meshes can still use
    // the end of the block. The number of blocks is bounded by the
    // original budget, at most seven for a 24M triangle pool.
    for (auto& block : storage)
        if (bytes <= block->size - block->next)
            return block.get();
    if (bytes > budget - committed)
        return nullptr;
    constexpr VkDeviceSize step = 256ull << 20;
    auto* block = grow(std::min(budget - committed, std::max(bytes, step)));
    if (!block) {
        // Other applications may have claimed the headroom. Fall back
        // to recycling idle pages without retrying for every draw.
        budget = committed;
        log("rigid arena limited to %llu MiB after allocation failure", id(budget >> 20));
    }
    return block;
}
bool RigidPool::init(u32 start, u32 count, u32 instanceCount) {
    if (start % blockSize || start > addressLimit || count > addressLimit - start)
        return false;
    first = start;
    maxInstances = instanceCount;
    if (!count)
        return true;
    if (deviceTransforms && !matrices.init(maxInstances)) {
        deviceTransforms = false;
        log("device instance snapshots unavailable");
    }
    if (!gather.create("gather", {SSBO, SSBO, SSBO, SSBO, SSBO}, 64) ||
        (useTerrain && !terrain.create("terrain", {SSBO, SSBO, SSBO, ReadImage, ReadImage}, 64)))
        return false;
    // Leave room for smaller locations. Keep the original triangle
    // and memory limits for dense scenes, committing more on demand.
    constexpr u32 firstBlock = 8 * 1024 * 1024;
    if (!grow(u64(std::min(count, firstBlock)) * 88)) {
        if (count <= smallBudget || !grow(u64(smallBudget) * 88))
            return false;
        log("reducing rigid mesh budget after allocation failure");
        count = smallBudget;
    }
    limit = count;
    budget = u64(count) * 88;
    log("rigid mesh pool triangles=%u instances=%u BLAS arena=%llu MiB initial=%llu MiB", limit, maxInstances,
        id(budget >> 20), id(committed >> 20));
    return true;
}
RigidPool::Slot* RigidPool::find(const Shape& s) {
    auto it = table.find(s);
    return it != table.end() ? it->second : nullptr;
}
RigidPool::Slot* RigidPool::acquire(Geometry& g, const Shape& s, u64 frame, bool caster) {
    if (auto slot = find(s)) {
        slot->seen = frame;
        return slot;
    }
    if (!s.count || s.count > limit)
        return nullptr;
    // The gather range starts at offset * 48. A 64-triangle block keeps
    // this aligned even on devices with 256 byte storage buffer alignment.
    // Avoid wasting a 256-triangle slot on each small prop or foliage card.
    const u32 count = u32(roundUp(s.count, blockSize));
    Slot* reuse = nullptr;
    auto select = [&](bool pressure) {
        // Rebuild in the same BLAS object. No GPU handle is destroyed while
        // earlier command buffers may still reference its device address.
        // The title, cave and level have little overlap. Reuse similarly
        // sized slots before the arena fills, without scanning the entire
        // pool every frame on a streaming level.
        if (idleFrame > frame || frame - idleFrame >= (pressure ? 1u : 12u)) {
            for (auto& bin : idle)
                bin.clear();
            for (auto& bin : standby)
                bin.clear();
            for (auto& e : slots) {
                if (e->seen + 12 >= frame)
                    continue;
                auto size = e->capacity / 64;
                if (size >= idle.size()) {
                    idle.resize(size + 1);
                    standby.resize(size + 1);
                }
                auto& bin = e->requested + 12 < frame ? idle[size] : standby[size];
                bin.push_back({e.get(), std::max(e->seen, e->requested)});
            }
            for (auto& bin : idle)
                std::make_heap(bin.begin(), bin.end());
            for (auto& bin : standby)
                std::make_heap(bin.begin(), bin.end());
            idleFrame = frame;
        }
        // A caster may be submitted every frame but disappear when
        // coalesced with the camera or another cascade. Evict genuinely
        // idle geometry first. Keep duplicates available under pressure.
        auto take = [&](Buckets& buckets, bool spare) {
            for (u32 size = count / 64; size < buckets.size(); ++size) {
                // After a level change most idle pages can be much larger than
                // the new props. Under pressure use the smallest available
                // fit, including a large retired page for a small caster.
                if (!pressure && size * 64 > count + count / 8)
                    return;
                auto& bin = buckets[size];
                while (!bin.empty()) {
                    std::pop_heap(bin.begin(), bin.end());
                    auto slot = bin.back().slot;
                    bin.pop_back();
                    // A visible draw could already have reclaimed this slot.
                    if (slot->seen + 12 >= frame)
                        continue;
                    if (!spare && slot->requested + 12 >= frame) {
                        auto& next = standby[size];
                        next.push_back({slot, slot->requested});
                        std::push_heap(next.begin(), next.end());
                        continue;
                    }
                    reuse = slot;
                    return;
                }
            }
        };
        take(idle, false);
        if (!reuse && pressure)
            take(standby, true);
    };
    // Preserve the last eighth of fresh storage for camera geometry.
    // Once that threshold is reached hidden casters may still recycle
    // retired meshes from an earlier room or the main menu.
    u32 available = caster ? limit * 7 / 8 : limit;
    bool canGrow = cursor <= available && count <= available - cursor;
    bool pressure = !canGrow || tail > budget * 7 / 8;
    // On larger heaps, keep mesh pages seen earlier in the orbit. A
    // visible horizon can change in a few frames and return a second
    // later. Once the reserve is reached the normal LRU still applies.
    if (pressure || (limit < 16 * 1024 * 1024 && cursor >= limit / 4))
        select(pressure);
    if (!reuse && canGrow) {
        // A size query only covers matching geometry flags. Query both
        // layouts so retired opaque terrain can hold foliage and vice versa.
        VkAccelerationStructureBuildSizesInfoKHR size{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        for (bool masked : {false, true}) {
            StaticBuild build(g, first + cursor, count, masked);
            VkAccelerationStructureBuildSizesInfoKHR required{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            d.vk.GetAccelerationStructureBuildSizesKHR(
                d.handle, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build.info, &count, &required);
            size.accelerationStructureSize =
                std::max(size.accelerationStructureSize, required.accelerationStructureSize);
            size.buildScratchSize = std::max(size.buildScratchSize, required.buildScratchSize);
        }
        if (size.buildScratchSize + d.scratchAlignment > g.scratch.size)
            return nullptr;
        const auto bytes = roundUp(size.accelerationStructureSize);
        if (auto* block = spaceFor(bytes)) {
            VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            ci.buffer = block->buffer;
            ci.offset = block->next;
            ci.size = size.accelerationStructureSize;
            ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            auto entry = std::make_unique<Slot>();
            if (d.vk.CreateAccelerationStructureKHR(d.handle, &ci, nullptr, &entry->blas) != VK_SUCCESS)
                return nullptr;
            VkAccelerationStructureDeviceAddressInfoKHR query{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            query.accelerationStructure = entry->blas;
            entry->address = d.vk.GetAccelerationStructureDeviceAddressKHR(d.handle, &query);
            if (!entry->address) {
                d.vk.DestroyAccelerationStructureKHR(d.handle, entry->blas, nullptr);
                return nullptr;
            }
            entry->capacity = count;
            entry->offset = first + cursor;
            entry->scratch = size.buildScratchSize;
            block->next += bytes;
            tail += bytes;
            cursor += count;
            reuse = slots.emplace_back(std::move(entry)).get();
        } else
            select(true);
    }
    if (!reuse) {
        casterMiss += u32(caster);
        return nullptr;
    }
    if (reuse->shape.count) {
        ++recycled;
        table.erase(reuse->shape);
    }
    reuse->shape = s;
    reuse->seen = reuse->requested = frame;
    reuse->usable = 0;
    reuse->ready = false;
    table.emplace(s, reuse);
    return reuse;
}

namespace {
Shape withoutUV(Shape s) {
    s.uv = 0;
    s.unlitBlack = false;
    s.tile = s.uvFormat = s.uvStride = s.uvStart = 0;
    return s;
}
} // namespace
void RigidPool::rememberMaterial(const TextureCache& cache, Slot& slot, u64 frame) {
    auto& s = slot.shape;
    if (!slot.ready || s.cutout || s.terrain || s.paint)
        return;
    u64 keyTexture = 0;
    if (!s.unlitBlack) {
        if (!s.uv || s.tile >= cache.slots.size() || s.tile <= TextureCache::reserved)
            return;
        const auto& texture = cache.slots[s.tile];
        if (!texture.ready || !texture.key || texture.seen != frame)
            return;
        keyTexture = texture.key;
    }
    const auto key = withoutUV(s).key();
    auto& ref = materials[key];
    // Multiple material variants may use identical indices and positions.
    // A shadow-only placement gives us no way to choose between them.
    const auto identity = s.key();
    if (ref.frame == frame && ref.slot &&
        (ref.ambiguous || ref.shape != identity || ref.texture != keyTexture)) {
        ref.ambiguous = true;
        return;
    }
    ref = {&slot, frame, identity, keyTexture, frame, false};
}
RigidPool::Slot* RigidPool::materialFor(TextureCache& cache, const Shape& shape, u64 frame) {
    if (shape.tile || shape.terrain || shape.cutout || materials.empty())
        return nullptr;
    auto it = materials.find(shape.key());
    auto ref = it == materials.end() ? nullptr : &it->second;
    if (!ref || ref->ambiguous || frame - ref->used > TextureCache::coverageLifetime)
        return nullptr;
    auto slot = ref->slot;
    auto& s = slot->shape;
    if (!slot->ready || slot->usable > frame || s.key() != ref->shape || withoutUV(s) != shape)
        return nullptr;
    if (s.unlitBlack) {
        ref->used = frame;
        return slot;
    }
    if (!s.tile || s.tile >= cache.slots.size())
        return nullptr;
    auto& texture = cache.slots[s.tile];
    if (!texture.ready || texture.key != ref->texture)
        return nullptr;
    texture.seen = frame;
    ref->used = frame;
    return slot;
}
void RigidPool::measureRequests(u64 frame, const MeshBatch& batch, bool caster) {
    // Diagnostic only. The far shadow cascades are spread across frames.
    // Count their complete working set, including pages that did not fit,
    // separately from the geometry actually built or used for rays.
    if (!d.trace.sampling.load()) {
        demand.reset();
        return;
    }
    if (demand && frame >= demand->start + 300) {
        const auto& w = *demand;
        log("static requests first=%llu frames=%llu pages=%u triangles=%u camera=%u "
            "terrain=%u alpha=%u distinctPositions=%u capped=%u",
            id(w.start), id(frame - w.start), u32(w.pages.size()), w.triangles, w.camera, w.terrain, w.alpha,
            w.distinct, u32(w.capped));
        demand.reset();
    }
    if (!demand) {
        demand = std::make_unique<Demand>();
        demand->start = frame;
    }
    auto& w = *demand;
    for (auto& item : batch.entries) {
        if (w.pages.size() >= 65536) {
            w.capped = true;
            break;
        }
        auto& s = item.shape;
        auto [it, fresh] = w.pages.try_emplace(s.key(), false);
        u32 count = u32(roundUp(s.count, 64));
        if (!caster && !it->second) {
            it->second = true;
            w.camera += count;
        }
        if (!fresh)
            continue;
        w.triangles += count;
        if (s.terrain)
            w.terrain += count;
        if (s.cutout)
            w.alpha += count;
        auto key = (s.cutout || s.paint ? s : withoutUV(s)).key();
        if (w.positions.insert(key).second)
            w.distinct += count;
    }
}
void RigidPool::upload(Geometry& g, Command& c, bool castersOnly) {
    auto cb = c.handle;
    auto& batch = *c.raster.rigid;
    auto frame = d.frame.load();
    struct Job {
        Slot* slot;
        VkDescriptorBufferInfo vb, ib, uv, paint;
        const TerrainSource* field{};
    };
    std::vector<Job> jobs;
    if (g.monitor.traceSlots)
        measureRequests(frame, batch, castersOnly);
    for (auto& item : batch.entries) {
        auto& s = item.shape;
        auto slot = find(s);
        if (slot && (slot->ready || (castersOnly && slot->seen == frame))) {
            if (castersOnly)
                slot->requested = frame;
            continue;
        }
        if (castersOnly) {
            slot = acquire(g, s, frame, true);
            c.stats.casterDeclined += u32(!slot);
        }
        if (!slot)
            continue;
        std::shared_lock tracker(d.mutex);
        auto vb = lookup(d.buffers, item.vertices), ib = lookup(d.buffers, item.indices);
        if (!vb || vb->serial != s.vertex || !ib || ib->serial != s.index)
            continue;
        auto uv = lookup(d.buffers, item.uv);
        if (s.tile && !s.terrain && (!uv || uv->serial != s.uv))
            continue;
        VkDescriptorBufferInfo source{item.vertices, 0, vb->size};
        if (s.tile && !s.terrain)
            source = {item.uv, 0, uv->size};
        auto field = s.terrain ? &batch.fields[item.field] : nullptr;
        if (field &&
            (textureId(d, field->height) != field->heightId || textureId(d, field->holes) != field->holesId))
            continue;
        auto paint = lookup(d.buffers, item.paint);
        if (s.paint && (!paint || paint->serial != s.paint))
            continue;
        auto layers = s.paint ? VkDescriptorBufferInfo{item.paint, 0, paint->size} : source;
        jobs.push_back(
            {slot, {item.vertices, 0, vb->size}, {item.indices, 0, ib->size}, source, layers, field});
        slot->ready = true;
        slot->usable = frame + u64(castersOnly);
    }
    if (jobs.empty())
        return;
    if (c.trace || (g.monitor.traceSlots && (frame % 8 == 0 || jobs.size() >= 16))) {
        u32 total{}, terrainJobs{}, terrainTris{}, alphaJobs{}, alphaTris{}, diffuseJobs{}, diffuseTris{};
        const Shape* largest = &jobs.front().slot->shape;
        for (auto& job : jobs) {
            const auto& s = job.slot->shape;
            total += s.count;
            if (s.count > largest->count)
                largest = &s;
            if (s.terrain) {
                ++terrainJobs;
                terrainTris += s.count;
            } else if (s.cutout) {
                ++alphaJobs;
                alphaTris += s.count;
            } else if (s.tile || s.unlitBlack) {
                ++diffuseJobs;
                diffuseTris += s.count;
            }
        }
        log("mesh upload frame=%llu source=%s jobs=%u/%u terrain=%u/%u alpha=%u/%u diffuse=%u/%u "
            "largest=%u vertex=%llu index=%llu tile=%u key=%016llx",
            id(frame), castersOnly ? "caster" : "view", u32(jobs.size()), total, terrainJobs, terrainTris,
            alphaJobs, alphaTris, diffuseJobs, diffuseTris, largest->count, id(largest->vertex),
            id(largest->index), largest->tile, id(largest->key()));
    }
    if (c.trace)
        d.trace.begin(d, c, castersOnly ? "pt-caster-cache" : "pt-mesh-cache", std::to_string(jobs.size()));
    barrier(d, cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, compute,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    (castersOnly ? c.stats.casterJobs : c.stats.viewJobs) += u32(jobs.size());
    auto& submittedTris = castersOnly ? c.stats.casterBuildTris : c.stats.viewBuildTris;
    // Each dispatch binds only the disjoint destination subrange it owns.
    for (auto& job : jobs) {
        auto& s = job.slot->shape;
        submittedTris += s.count;
        if (job.field)
            c.stats.terrainBuildTris += s.count;
        u32 maxVertices = 1 + u32((job.vb.range - s.start - (job.field ? s.gridBytes * 2 : 12)) / s.stride);
        u32 maxUV = s.tile && !s.terrain
                        ? 1 + u32((job.uv.range - s.uvStart - (s.uvFormat == 2 ? 8 : 4)) / s.uvStride)
                        : 0;
        const auto paintBytes = (s.paintFormat & 7) == 3 ? 16u : (s.paintFormat & 7) == 4 ? 8u : 4u;
        auto maxPaint = s.paint ? 1 + u32((job.paint.range - s.paintStart - paintBytes) / s.paintStride) : 0;
        u32 push[] = {s.start,      s.stride,      s.first,
                      s.indexSize,  u32(s.base),   s.unlitBlack ? ~0u : s.cutaway ? ~1u : s.tile,
                      s.count,      maxVertices,   s.uvStart,
                      s.uvStride,   s.uvFormat,    maxUV,
                      s.paintStart, s.paintStride, s.paintFormat,
                      maxPaint};
        u32 n = groups(s.count, 128);
        VkDescriptorBufferInfo dst{g.stream.buffer, VkDeviceSize(job.slot->offset) * triangleStride,
                                   VkDeviceSize(s.count) * triangleStride};
        if (auto field = job.field) {
            struct Patch {
                u32 header[8];
                TerrainSource::Params params;
            };
            static_assert(sizeof(Patch) == 64);
            Patch config{{s.start, s.stride, s.first, s.indexSize, u32(s.base), s.gridBytes | (s.tile << 8),
                          s.count, maxVertices},
                         field->params};
            terrain.run(cb, std::min(n, 32768u), groups(n, 32768),
                        {job.vb, job.ib, dst, field->height, field->holes}, &config);
        } else
            gather.run(cb, std::min(n, 32768u), groups(n, 32768), {job.vb, job.ib, dst, job.uv, job.paint},
                       push);
    }
    barrier(d, cb, compute | asStage, VK_ACCESS_SHADER_WRITE_BIT | writeAS, asStage,
            readAS | writeAS | VK_ACCESS_SHADER_READ_BIT);
    // Combine independent BLAS builds up to the scratch allocation limit.
    std::vector<StaticBuild> builds;
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
    builds.reserve(jobs.size());
    auto base = roundUp(g.scratch.address, d.scratchAlignment);
    auto scratch = base;
    auto submit = [&]() {
        if (infos.empty())
            return;
        d.vk.CmdBuildAccelerationStructuresKHR(cb, u32(infos.size()), infos.data(), ranges.data());
        barrier(d, cb, asStage, writeAS, asStage, readAS | writeAS | VK_ACCESS_SHADER_READ_BIT);
        infos.clear();
        ranges.clear();
        scratch = base;
    };
    for (auto& job : jobs) {
        auto& slot = *job.slot;
        auto& build = builds.emplace_back(g, slot.offset, slot.shape.count, slot.shape.cutout);
        if (scratch + slot.scratch > g.scratch.address + g.scratch.size)
            submit();
        build.info.scratchData.deviceAddress = scratch;
        build.info.dstAccelerationStructure = slot.blas;
        infos.push_back(build.info);
        ranges.push_back(&build.range);
        scratch = roundUp(scratch + slot.scratch, d.scratchAlignment);
    }
    submit();
    if (c.trace)
        d.trace.end(d, c);
    if (castersOnly)
        restoreCompute(d, c);
    added += u32(jobs.size());
}

void RigidPool::observe(Geometry& g, Command& c) {
    auto batch = c.raster.rigid;
    if (c.trace && batch) {
        log("caster pass %ux%u origin=%.4f,%.4f,%.4f placements=%u triangles=%u unsupported=%u unmapped=%u "
            "invalid=%u missingMatrices=%u missingAlpha=%u windTris=%u",
            c.raster.width, c.raster.height, batch->origin[0], batch->origin[1], batch->origin[2],
            u32(batch->entries.size()), batch->staticTris, batch->unsupported, batch->notMapped,
            batch->invalid, batch->missingMatrices, batch->missingAlpha, batch->windTris);
    }
    if (!batch || batch->entries.empty() || !limit)
        return;
    std::lock_guard lock(mutex);
    // Acquire the source only in its original command buffer, while BG3
    // guarantees the vertex and index buffers still exist. Future frames
    // reference only the layer's immutable copy, never stale game handles.
    if (c.raster.elide) {
        matrices.acquire(c, batch->stream, d.frame.load());
        upload(g, c, true);
    }
    if (casters.size() < 64)
        casters.push_back({d.frame.load(), std::move(batch)});
}
void RigidPool::assemble(Geometry& g, Command& c, u32 transientBase, std::optional<u32> opaqueBase) {
    std::lock_guard lock(mutex);
    auto cb = c.handle;
    auto frame = d.frame.load();
    instances.clear();
    matrices.jobs.clear();
    matrices.visible = 0;
    auto& dynamic = instances.emplace_back();
    for (int j = 0; j < 3; ++j)
        dynamic.transform.matrix[j][j] = 1;
    dynamic.mask = 1;
    dynamic.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    dynamic.accelerationStructureReference = g.bottom.address;
    // Reserve indices for every camera stream before assigning matrix jobs.
    auto append = [&](u32 offset, VkDeviceAddress address) {
        auto tail = instances.front();
        tail.instanceCustomIndex = offset;
        tail.accelerationStructureReference = address;
        instances.push_back(tail);
    };
    if (transientBase)
        append(transientBase, g.transient.address);
    if (opaqueBase)
        append(*opaqueBase, g.newOpaque.address);
    if (c.raster.rigid)
        for (const auto& job : c.raster.rigid->wind.jobs) {
            append(job.base, g.wind.slots[job.slot].tree->address);
            for (u32 i = 0; i < 3; ++i)
                instances.back().transform.matrix[i][3] = job.translation[i];
        }
    const auto instanceCapacity = maxInstances + u32(instances.size()) - 1;
    offscreen = offscreenTris = firstMiss = 0;
    auto& r = c.raster;
    if (limit && r.rigid && r.rigid->cameraRead) {
        upload(g, c, false);
        auto& current = *r.rigid;
        u32 terrainVisible{}, terrainHidden{}, panels{}, bent{}, windHidden{}, windTris{};
        seen.clear();
        for (auto key : current.animated)
            seen.insert(key);
        std::unordered_set<u64> deviceCasters;
        for (auto& pass : casters) {
            if (pass.frame >= frame || frame - pass.frame > 2 || !pass.batch->stream.acquired)
                continue;
            const auto& vertices = pass.batch->deviceVertices;
            deviceCasters.insert(vertices.begin(), vertices.end());
        }
        bool hasMarkers = current.markers.empty() || matrices.acquire(c, current.stream, frame);
        if (hasMarkers) {
            matrices.jobs = current.markers;
            for (auto& marker : matrices.jobs)
                marker.source += current.stream.base;
            if (!deviceCasters.empty()) {
                for (auto key : current.hostMarkers)
                    matrices.jobs.push_back({~0u, ~0u, key});
                for (auto& e : current.entries)
                    if (deviceCasters.contains(e.shape.vertex))
                        matrices.jobs.push_back({~0u, ~0u, hostKey(e.shape, e.transform)});
            }
            // Work storage is bounded by one full view and one set of
            // additional placements. Defer ambiguous GPU placements if
            // we cannot mark the entire view.
            if (matrices.jobs.size() > maxInstances) {
                hasMarkers = false;
                matrices.jobs.clear();
            }
            matrices.visible = u32(matrices.jobs.size());
        }
        u32 sharedMaterials{};
        if (frame % 120 == 0)
            std::erase_if(materials,
                          [&](auto& p) { return frame - p.second.used > TextureCache::coverageLifetime; });
        auto place = [&](const Placement& item, const MatrixBatch* snapshot) {
            const bool caster = snapshot != nullptr;
            auto& shape = item.shape;
            auto slot = find(shape);
            if (caster) {
                if (auto textured = materialFor(g.textures, shape, frame)) {
                    slot = textured;
                    ++sharedMaterials;
                }
            }
            if (!slot || !slot->ready || slot->usable > frame || instances.size() >= instanceCapacity) {
                if (!caster)
                    ++firstMiss;
                return;
            }
            if (!caster)
                rememberMaterial(g.textures, *slot, frame);
            auto transform = item.transform;
            // Coalesce the same placement submitted by more than one cascade.
            if (caster && current.unknownPose.contains(shape.vertex))
                return;
            if (caster)
                for (int j = 0; j < 3; ++j)
                    transform.matrix[j][3] -= current.origin[j];
            if (item.matrix) {
                if (!hasMarkers || !snapshot || !snapshot->acquired)
                    return;
                matrices.jobs.push_back(instanceJob(item, snapshot->base, u32(instances.size()), transform));
            } else {
                if (!seen.insert(placementKey(shape, transform)) && caster)
                    return;
                if (caster && (item.panelBend || current.deviceVertices.contains(shape.vertex) ||
                               (hasMarkers && deviceCasters.contains(shape.vertex)))) {
                    if (!hasMarkers && current.deviceVertices.contains(shape.vertex))
                        return;
                    matrices.jobs.push_back(
                        {~0u, u32(instances.size()), hostKey(shape, transform), u32(item.panelBend)});
                }
            }
            if (item.wind) {
                ++windHidden;
                windTris += shape.count;
            }
            auto& entry = instances.emplace_back();
            entry.transform = transform;
            const bool panel =
                shape.tile > TextureCache::limit && shape.tile <= TextureCache::limit + TextureCache::large;
            if (panel)
                ++panels;
            bent += item.panelBend;
            entry.mask = panel ? 8 : caster ? 4 : 2;
            entry.instanceShaderBindingTableRecordOffset = caster ? 1u : 0u;
            // The camera sometimes cuts away a tree but keeps its shadow
            // mesh intact. Only indirect rays from camera surfaces request
            // back-face culling. Direct shadows remain two-sided.
            entry.flags = caster && item.treeCaster
                              ? 0u
                              : u32(VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR);
            entry.instanceCustomIndex = blockIndex(slot->offset);
            if (shape.terrain)
                ++(caster ? terrainHidden : terrainVisible);
            entry.accelerationStructureReference = slot->address;
            slot->seen = frame;
            if (caster) {
                ++offscreen;
                offscreenTris += shape.count;
            }
        };
        {
            std::lock_guard cache(g.textures.mutex);
            for (auto& item : current.entries)
                place(item, nullptr);
            for (auto& pass : casters) {
                if (pass.frame >= frame || frame - pass.frame > 2)
                    continue;
                for (auto& item : pass.batch->entries)
                    place(item, &pass.batch->stream);
            }
        }
        if (frame % 240 == 0 || c.trace || firstMiss || !g.ready.load()) {
            log("rigid draws=%u triangles=%u queued=%u missing=%u unsupported=%u unmapped=%u "
                "invalid=%u full=%u hidden=%u/%u resident=%u/%u terrain=%u+%u panels=%u bent=%u wind=%u/%u "
                "animated=%u missingMatrices=%u sharedMaterials=%u",
                u32(current.entries.size()), current.staticTris, added, firstMiss, current.unsupported,
                current.notMapped, current.invalid, current.uncached, offscreen, offscreenTris, cursor, limit,
                terrainVisible, terrainHidden, panels, bent, windHidden, windTris,
                u32(current.animated.size()), current.missingMatrices, sharedMaterials);
            if (c.trace) {
                u32 padding = 0, cold = 0, largest = 0;
                for (auto& s : slots) {
                    padding += s->capacity - s->shape.count;
                    if (s->seen + 12 < frame) {
                        cold += s->capacity;
                        largest = std::max(largest, s->capacity);
                    }
                }
                log("rigid arena slots=%u padding=%u idle=%u largest=%u usedMiB=%llu recycled=%u "
                    "casterMiss=%u hostPlacements=%zu committedMiB=%llu blocks=%zu",
                    u32(slots.size()), padding, cold, largest, id(tail >> 20), recycled, casterMiss,
                    seen.size(), id(committed >> 20), storage.size());
            }
            added = recycled = casterMiss = 0;
        }
    }
    std::erase_if(casters, [&](auto& p) { return p.frame < frame; });
    barrier(d, cb, asStage | compute | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    // Inline ray queries have no hit table. Use its 24-bit offset for
    // diagnostics so a later draw worker cannot change the TLAS ranges.
    // The first instance always belongs to the camera. Any hidden tail
    // ends in a nonzero marker carrying its first index.
    instances.front().instanceShaderBindingTableRecordOffset = u32(instances.size());
    if (offscreen)
        instances.back().instanceShaderBindingTableRecordOffset = u32(instances.size()) - offscreen;
    constexpr size_t chunk = 65536 / sizeof(VkAccelerationStructureInstanceKHR);
    for (size_t i = 0; i < instances.size(); i += chunk)
        d.vk.CmdUpdateBuffer(cb, g.instance.buffer, i * sizeof(instances[0]),
                             std::min(chunk, instances.size() - i) * sizeof(instances[0]),
                             instances.data() + i);
    barrier(d, cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, asStage,
            VK_ACCESS_SHADER_READ_BIT | readAS);
    matrices.run(c, g.instance, g.stream);
}
} // namespace pt
