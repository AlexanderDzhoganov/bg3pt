#include "spirv.hpp"
#include <unordered_map>

namespace pt {
namespace {
using Word = uint32_t;
using Words = std::span<const Word>;
// SPIR-V unified grammar. Only use the small subset needed for stream-out.
enum : Word {
    Magic = 0x07230203,
    EntryPoint = 15,
    ExecutionMode = 16,
    Capability = 17,
    Variable = 59,
    Decorate = 71,
    Vertex = 0,
    Output = 3,
    TransformFeedback = 53,
    Xfb = 11,
    BuiltIn = 11,
    Position = 0,
    Offset = 35,
    XfbBuffer = 36,
    XfbStride = 37,
};

constexpr Word op(Word code, Word length) {
    return (length << 16) | code;
}

template <class F> bool visit(Words m, F inspect) {
    if (m.size() < 5 || m[0] != Magic || m[4] != 0)
        return false;
    for (size_t i = 5; i < m.size();) {
        auto n = m[i] >> 16;
        if (!n || n > m.size() - i)
            return false;
        if (!inspect(i, m[i] & 65535, m.subspan(i, n)))
            return false;
        i += n;
    }
    return true;
}
} // namespace

bool samplesCutout(Words m) {
    // Depth permutations with virtual-texture alpha use explicit gradients.
    // Animated texture sheets use implicit derivatives. A camera fade
    // discards fragments too, but has no sampled material textures.
    bool discard = false, gradients = false;
    unsigned implicit = 0;
    bool valid = visit(m, [&](size_t, Word op, Words w) {
        if (op == EntryPoint && (w.size() < 3 || w[1] != 4))
            return false;
        if (op == 252 || op == 4416 || op == 5380)
            discard = true;
        if (op == 87 && w.size() >= 5)
            ++implicit;
        if (op == 88 && w.size() >= 6 && (w[5] & 4u))
            gradients = true;
        return true;
    });
    return valid && (gradients || implicit >= 2) && discard;
}
bool isVertexShader(Words m) {
    bool found = false;
    visit(m, [&](size_t, Word code, Words w) {
        if (code != EntryPoint)
            return true;
        found = w.size() >= 4 && w[1] == Vertex;
        return false;
    });
    return found;
}

std::vector<Word> positionFeedback(Words m, bool* uv, FeedbackAttributes attributes) {
    if (uv)
        *uv = false;
    Word f32 = 0, coord = 0, location = ~0u;
    Word vector[5]{}, outputType[5]{}, control = 0, normal = 0;
    const bool extra = attributes != FeedbackAttributes::UV;
    const bool uvControlNormal = attributes == FeedbackAttributes::UVControlNormal;
    const bool painted = attributes == FeedbackAttributes::Painted;
    const bool projected = attributes == FeedbackAttributes::Projected;
    const Word coordLoc = projected || uvControlNormal ? 0u : painted ? 1u : 3u;
    const Word controlLoc = painted ? 0u : uvControlNormal ? 1u : 2u;
    const Word normalLoc = projected ? 1u : painted || uvControlNormal ? 2u : 4u;
    std::unordered_map<Word, Word> locations;
    Word entry = 0, position = 0;
    size_t modeAt = 0, decorationAt = 0;
    bool output = false;
    if (!visit(m,
               [&](size_t i, Word code, Words w) {
                   if (code == Decorate && w.size() == 4 && w[2] == 30)
                       locations[w[1]] = w[3];
                   if (code == 22 && w.size() == 3 && w[2] == 32)
                       f32 = w[1];
                   if (code == 23 && w.size() == 4 && w[2] == f32 && w[3] >= 2 && w[3] <= 4)
                       vector[w[3]] = w[1];
                   if (code == 32 && w.size() == 4 && w[2] == Output)
                       for (Word n = 2; n <= 4; n++)
                           if (w[3] == vector[n])
                               outputType[n] = w[1];
                   if (code == Variable && w.size() >= 4 && w[3] == Output && locations.contains(w[2])) {
                       auto loc = locations.at(w[2]);
                       if (w[1] == outputType[2] && loc < location) {
                           location = loc;
                           coord = w[2];
                       }
                       if (w[1] == outputType[projected ? 3 : 4] && loc == controlLoc)
                           control = w[2];
                       if (w[1] == outputType[3] && loc == normalLoc)
                           normal = w[2];
                   }
                   if (code == EntryPoint) {
                       if (entry || w.size() < 4 || w[1] != Vertex)
                           return false;
                       entry = w[2];
                       modeAt = i + w.size();
                   } else if (code == Capability && w.size() == 2 && w[1] == TransformFeedback) {
                       return false;
                   } else if (code == Decorate && w.size() == 4 && w[2] == BuiltIn && w[3] == Position) {
                       if (position)
                           return false;
                       position = w[1];
                       decorationAt = i;
                   } else if (code == Variable && w.size() >= 4 && w[2] == position && w[3] == Output) {
                       output = true;
                   }
                   return true;
               }) ||
        !entry || !position || !output || modeAt > decorationAt)
        return {};
    if (extra && (!control || !normal || !coord || location != coordLoc))
        return {};
    std::vector<Word> result;
    result.reserve(m.size() + (extra ? 53 : 29));
    result.insert(result.end(), m.begin(), m.begin() + 5);
    result.insert(result.end(), {op(Capability, 2), TransformFeedback});
    result.insert(result.end(), m.begin() + 5, m.begin() + modeAt);
    result.insert(result.end(), {op(ExecutionMode, 3), entry, Xfb});
    result.insert(result.end(), m.begin() + modeAt, m.begin() + decorationAt);
    result.insert(result.end(), {op(Decorate, 4), position, XfbBuffer, 0, op(Decorate, 4), position,
                                 XfbStride, 16, op(Decorate, 4), position, Offset, 0});
    if (coord) {
        result.insert(result.end(), {op(Decorate, 4), coord, XfbBuffer, 1, op(Decorate, 4), coord, XfbStride,
                                     extra ? 36u : 8u, op(Decorate, 4), coord, Offset, 0});
        if (extra) {
            for (auto variable : {control, normal})
                result.insert(result.end(),
                              {op(Decorate, 4), variable, XfbBuffer, 1, op(Decorate, 4), variable, XfbStride,
                               36, op(Decorate, 4), variable, Offset, variable == control ? 8u : 24u});
        }
        if (uv)
            *uv = true;
    }
    result.insert(result.end(), m.begin() + decorationAt, m.end());
    return result;
}

// Follow the dynamic index of the virtual texture metadata buffer back
// to the material uniform. Variants with an extra transform or translation
// have different field numbers. Only accept a vec4[2] rect and a scalar
// selector from the same material block.
TextureLayout textureLayout(Words m) {
    if (m.size() < 80 || m[3] > 500000)
        return {};
    std::unordered_map<Word, Word> sets, bindings;
    Word meta = 0, material = 0;
    visit(m, [&](size_t, Word code, Words w) {
        if (code == EntryPoint && (w.size() < 4 || w[1] != 4))
            return false;
        if (code == Decorate && w.size() == 4) {
            if (w[2] == 34)
                sets[w[1]] = w[3];
            if (w[2] == 33)
                bindings[w[1]] = w[3];
        }
        return code != 54;
    });
    for (auto [id, b] : bindings) {
        if (!sets.contains(id))
            continue;
        if (sets[id] == 0 && b == 12)
            meta = id;
        if (sets[id] == 1 && b == 0)
            material = id;
    }
    if (!meta || !material)
        return {};
    std::vector<Words> defs(m[3]);
    std::unordered_map<uint64_t, Word> offsets;
    auto get = [&](Word id, Word code, size_t i) -> Word {
        if (id >= defs.size() || i >= defs[id].size() || (defs[id][0] & 65535) != code)
            return 0;
        return defs[id][i];
    };
    Word member = ~0u;
    visit(m, [&](size_t, Word code, Words w) {
        if (code == 72 && w.size() == 5 && w[3] == Offset)
            offsets[(uint64_t(w[1]) << 32) | w[2]] = w[4];
        bool type = code >= 19 && code <= 33;
        if (type || code == 43 || code == Variable || code == 61 || code == 65) {
            unsigned i = type ? 1 : 2;
            if (w.size() <= i || w[i] >= defs.size())
                return false;
            defs[w[i]] = w;
        }
        if (code == 65 && w.size() >= 6 && w[3] == meta) {
            Word access = get(w[5], 61, 3);
            if (get(access, 65, 3) != material)
                return true;
            auto id = get(access, 65, 4);
            if (get(id, 43, 2) != id || !id)
                return true;
            member = get(id, 43, 3);
            return false;
        }
        return true;
    });
    if (member == ~0u || member >= 64)
        return {};
    TextureLayout result{};
    Word block = get(get(material, Variable, 1), 32, 3);
    auto field = [&](Word i) { return (uint64_t(block) << 32) | i; };
    if (!offsets.contains(field(member)))
        return {};
    result.table = offsets[field(member)];
    if (!result.table || result.table > 16380)
        return {};
    bool found = false;
    for (Word i = 0; i < member; ++i) {
        auto array = get(block, 30, i + 2);
        auto vec = get(array, 28, 2);
        if (get(vec, 23, 3) != 4 || get(get(vec, 23, 2), 22, 2) != 32 || get(get(array, 28, 3), 43, 3) != 2 ||
            !offsets.contains(field(i)))
            continue;
        result.rect = offsets[field(i)];
        found = true;
        break;
    }
    if (!found || result.rect > result.table || result.table - result.rect < 32)
        return {};
    Word page = ~0u, pool = ~0u;
    for (auto [id, b] : bindings) {
        if (!sets.contains(id) || sets[id] != 1)
            continue;
        auto image = get(get(id, Variable, 1), 32, 3);
        if (get(image, 25, 3) != 1 || get(image, 25, 7) != 1)
            continue; // sampled image, 2D
        if (get(image, 25, 5))
            pool = std::min(b, pool);
    }
    if (pool == ~0u || !pool)
        return {};
    for (auto [id, b] : bindings) {
        if (!sets.contains(id) || sets[id] != 1 || b + 1 != pool)
            continue;
        auto image = get(get(id, Variable, 1), 32, 3);
        if (get(image, 25, 3) == 1 && get(image, 25, 5) == 0)
            page = b;
    }
    if (page == ~0u)
        return {};
    result.pool = pool;
    result.page = page;
    return result;
}
} // namespace pt
