#include "material.hpp"
#include <algorithm>
#include <array>
#include <spirv-tools/linker.hpp>
#include <spirv-tools/optimizer.hpp>
#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>
#include <unordered_map>
#include <unordered_set>

namespace pt {
namespace {
using namespace spv;
using Id = uint32_t;
using Code = std::vector<Id>;
using View = std::span<const Id>;
using Ids = std::unordered_set<Id>;
constexpr auto target = SPV_ENV_VULKAN_1_2;

struct Inst {
    View words;
    Id result{}, type{};
    Op code() const { return Op(words.front() & 65535); }
    Id operator[](size_t i) const { return i < words.size() ? words[i] : 0; }
    bool ext(Id k) const { return code() == OpExtInst && (*this)[4] == k; }
};

struct Module {
    std::vector<Inst> ops;
    std::unordered_map<Id, size_t> defs;
    std::unordered_map<Id, Id> sets, bindings, locations;
    View raw;
    bool read(View data, const spvtools::Context& context) {
        if (data.size() < 6 || data[0] != MagicNumber || data[1] != 0x10300 || data[3] > 500000)
            return false;
        raw = data;
        auto consume = [](void* state, const spv_parsed_instruction_t* item) {
            auto& m = *static_cast<Module*>(state);
            Inst op{{item->words, item->num_words}, item->result_id, item->type_id};
            if (op.result)
                m.defs.emplace(op.result, m.ops.size());
            if (op.code() == OpDecorate) {
                switch (op[2]) {
                case DecorationDescriptorSet:
                    m.sets[op[1]] = op[3];
                    break;
                case DecorationBinding:
                    m.bindings[op[1]] = op[3];
                    break;
                case DecorationLocation:
                    m.locations[op[1]] = op[3];
                    break;
                default:
                    break;
                }
            }
            m.ops.push_back(op);
            return SPV_SUCCESS;
        };
        return spvBinaryParse(context.CContext(), this, raw.data(), raw.size(), nullptr, consume, nullptr) ==
               SPV_SUCCESS;
    }
    Code header() const {
        Code out(raw.begin(), raw.begin() + 5);
        out.reserve(raw.size() + 64);
        out.insert(out.end(), {(2 << 16) | OpCapability, CapabilityLinkage});
        return out;
    }
};
void emit(Code& out, Op op, std::initializer_list<Id> args) {
    out.push_back((Id(args.size() + 1) << 16) | op);
    out.insert(out.end(), args);
}
void copy(Code& out, const Inst& op) {
    out.insert(out.end(), op.words.begin(), op.words.end());
}
void linkName(Code& out, Id fn, LinkageType type) {
    // SPIR-V literal string "pt".
    emit(out, OpDecorate, {fn, DecorationLinkageAttributes, 0x7470u, type});
}
void signature(Code& out, Id sig, Id v, Id f, ForwardKind kind = ForwardKind::Surface) {
    if (kind == ForwardKind::Particle)
        emit(out, OpTypeFunction, {sig, v, v, f});
    else
        emit(out, OpTypeFunction, {sig, v, v, v, v, v, f});
}

// Convert the separately validated PS entry point to an exported function.
// Keeping DXC's ordinary PS interface makes the lighting source testable
// without BG3, and avoids emitting SPIR-V arithmetic by hand.
Code exportLighting(Module& m, Id set, ForwardKind kind) {
    Id fn = 0, output = 0, returned = 0, vec = 0, scalar = 0;
    std::vector<Id> params(kind == ForwardKind::Particle ? 2 : 5);
    Ids io;
    struct Component {
        Id input, index;
    };
    std::unordered_map<Id, Component> components;
    for (const auto& op : m.ops) {
        if (op.code() == OpEntryPoint) {
            if (fn || op[1] != ExecutionModelFragment)
                return {};
            fn = op[2];
        }
        if (op.code() == OpVariable && (op[3] == StorageClassInput || op[3] == StorageClassOutput)) {
            io.insert(op.result);
            if (op[3] == StorageClassOutput)
                output = op.result;
        }
        if (op.code() == OpLoad && io.contains(op[3])) {
            auto loc = m.locations.find(op[3]);
            if (loc == m.locations.end() || loc->second >= params.size())
                return {};
            if (!params[loc->second])
                params[loc->second] = op.result;
            if (loc->second == params.size() - 1)
                scalar = op.type;
            else if (vec && vec != op.type)
                return {};
            else
                vec = op.type;
        }
        // DXC sometimes folds position.y into a component pointer instead
        // of extracting the scalar from a full vector load. Function
        // arguments are values. Never leave a pointer into a removed input.
        if ((op.code() == OpAccessChain || op.code() == OpInBoundsAccessChain) && io.contains(op[3])) {
            auto loc = m.locations.find(op[3]);
            if (op.words.size() != 5 || loc == m.locations.end() || loc->second >= params.size() - 1)
                return {};
            components.emplace(op.result, Component{loc->second, op[4]});
        }
        if (op.code() == OpStore && op[1] == output)
            returned = op[2];
    }
    if (!fn || !output || !returned || !vec || !scalar || io.size() != params.size() + 1 ||
        std::find(params.begin(), params.end(), Id{0}) != params.end())
        return {};
    Code out = m.header();
    Id sig = out[3]++;
    bool annotated = false;
    for (const auto& op : m.ops) {
        if (!annotated && (op.code() == OpDecorate || op.code() == OpMemberDecorate)) {
            linkName(out, fn, LinkageTypeExport);
            annotated = true;
        }
        if (op.code() == OpEntryPoint || op.code() == OpExecutionMode)
            continue;
        if ((op.code() == OpName || op.code() == OpDecorate) &&
            (io.contains(op[1]) || components.contains(op[1])))
            continue;
        if (op.code() == OpVariable && io.contains(op.result))
            continue;
        if (components.contains(op.result))
            continue;
        if (op.code() == OpLoad && io.contains(op[3])) {
            auto value = params[m.locations.at(op[3])];
            if (value != op.result)
                emit(out, OpCopyObject, {op.type, op.result, value});
            continue;
        }
        if (op.code() == OpLoad && components.contains(op[3])) {
            auto part = components.at(op[3]);
            if (op.type != scalar)
                return {};
            emit(out, OpVectorExtractDynamic, {scalar, op.result, params[part.input], part.index});
            continue;
        }
        if (op.code() == OpStore && op[1] == output)
            continue;
        if (op.code() == OpDecorate && (op[2] == DecorationBinding || op[2] == DecorationDescriptorSet)) {
            auto id = op[1];
            // Reuse the game's live camera, light list and linear depth at
            // their forward bindings. The only new set is layer-owned.
            Id b = m.bindings.at(id), s = m.sets.at(id);
            if (s == 7)
                s = set;
            else if (s == 0) {
                switch (b) {
                case 0:
                case 1:
                case 2:
                    b = std::array<Id, 3>{1, 2, 4}[b];
                    break;
                case 3:
                case 4:
                case 5:
                case 6:
                case 7:
                case 8:
                    s = 2;
                    b = std::array<Id, 6>{26, 0, 10, 11, 12, 16}[b - 3];
                    break;
                case 12:
                    s = 2;
                    b = 5;
                    break;
                case 14:
                case 15:
                    s = set;
                    b -= 13;
                    break;
                default:
                    return {};
                }
            } else
                return {};
            emit(out, OpDecorate, {id, op[2], op[2] == DecorationBinding ? b : s});
        } else if (op.code() == OpFunction) {
            if (op.result != fn)
                return {};
            signature(out, sig, vec, scalar, kind);
            emit(out, OpFunction, {vec, fn, FunctionControlMaskNone, sig});
            for (size_t j = 0; j < params.size(); ++j)
                emit(out, OpFunctionParameter, {j == params.size() - 1 ? scalar : vec, params[j]});
        } else if (op.code() == OpReturn) {
            emit(out, OpReturnValue, {returned});
        } else
            copy(out, op);
    }
    return out;
}

// Replace the selected lighting region while preserving subsequent
// integrated media, transmission, authored emission and blend operations.
Code replaceSurface(Module& m, size_t begin, size_t finish, Id vec, Id scalar, Id position, Id normal,
                    Id albedo, Id f0, Id rough) {
    auto& a = m.ops;
    Code out = m.header();
    Id fn = out[3]++, sig = out[3]++;
    bool annotated = false, declared = false;
    // The final merge block of the deleted light loops can be a
    // predecessor of another material branch. Splice its outgoing Phi
    // edges onto the block containing the new call.
    Id entryLabel = 0, exitLabel = 0;
    for (size_t i = begin; i > 0; --i)
        if (a[i - 1].code() == OpLabel) {
            entryLabel = a[i - 1].result;
            break;
        }
    Ids removed;
    std::vector<Inst> shared;
    for (size_t i = begin; i < finish; ++i) {
        auto& op = a[i];
        if (op.code() == OpLabel)
            exitLabel = op.result;
        // A refractive variant converts its relative position to world
        // space in the light block and reuses it for later transmission.
        // Preserve the camera load and sum together. DCE will discard
        // them in the variants with no later use.
        if (op.code() == OpAccessChain && op.words.size() == 5 && i + 2 < finish && m.sets.contains(op[3]) &&
            m.sets.at(op[3]) == 0 && m.bindings.contains(op[3]) && m.bindings.at(op[3]) == 2 &&
            m.defs.contains(op[4]) && m.defs.at(op[4]) < begin) {
            auto& load = a[i + 1];
            auto& sum = a[i + 2];
            if (load.code() == OpLoad && load[3] == op.result && load.type == vec && sum.code() == OpFAdd &&
                sum[3] == position && sum[4] == load.result) {
                shared.insert(shared.end(), {op, load, sum});
                i += 2;
                continue;
            }
        }
        // Some sampler loads are shared with the volume integration.
        if (op.code() == OpLoad && m.bindings.contains(op[3]) && m.sets.at(op[3]) == 2 &&
            (m.bindings.at(op[3]) == 19 || m.bindings.at(op[3]) == 3))
            shared.push_back(op);
        else if (op.result)
            removed.insert(op.result);
    }
    for (size_t i = 0; i < a.size(); ++i) {
        auto& op = a[i];
        if (!annotated && (op.code() == OpDecorate || op.code() == OpMemberDecorate)) {
            linkName(out, fn, LinkageTypeImport);
            annotated = true;
        }
        if ((op.code() == OpName || op.code() == OpDecorate) && removed.contains(op[1]))
            continue;
        if (!declared && op.code() == OpFunction) {
            signature(out, sig, vec, scalar);
            emit(out, OpFunction, {vec, fn, FunctionControlMaskNone, sig});
            for (int j = 0; j < 5; ++j)
                emit(out, OpFunctionParameter, {j == 4 ? scalar : vec, out[3]++});
            emit(out, OpFunctionEnd, {});
            declared = true;
        }
        if (i == begin) {
            for (auto& load : shared)
                copy(out, load);
            emit(out, OpFunctionCall, {vec, a[finish].result, fn, position, normal, albedo, f0, rough});
            i = finish;
        } else if (op.code() == OpPhi && i > finish && entryLabel && exitLabel) {
            size_t start = out.size();
            copy(out, op);
            for (size_t j = 4; j < op.words.size(); j += 2)
                if (op[j] == exitLabel)
                    out[start + j] = entryLabel;
        } else
            copy(out, op);
    }
    return out;
}

// Recognize the clustered forward lighting section by its data flow. Material
// animation before it, emissive terms, integrated media, transmission and
// alpha after it remain host code. No shader IDs or instruction offsets are
// assumed. A failed match returns the unmodified host pipeline to the caller.
Code importLighting(Module& m) {
    auto& a = m.ops;
    size_t last = 0, first = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].ext(GLSLstd450Reflect)) {
            first = last;
            last = i;
        }
    if (!first || last - first < 200 || last + 32 >= a.size())
        return {};
    Id vec = a[last].type, normal = a[last][6], f0 = 0, albedo = 0, rough = 0, scalar = 0, position = 0;
    if (!normal || normal != a[first][6])
        return {};
    // The environment lookup expands F0 to RGB before applying the LUT.
    for (size_t i = first; i < first + 16; ++i) {
        auto& op = a[i];
        if (op.code() == OpVectorShuffle && op.type == vec && op.words.size() == 8 && op[5] == 3 &&
            op[6] == 4 && op[7] == 5)
            f0 = op[4];
    }
    // Locate the sun BRDF and its final atmospheric composite. The diffuse
    // multiplier precedes roughness squared and refers to a material value
    // computed before all light loops.
    size_t finish = 0;
    for (size_t i = last; i < a.size() && i < last + 192; ++i) {
        const auto& op = a[i];
        if (!rough && op.code() == OpFMul && op[3] == op[4]) {
            rough = op[3];
            scalar = op.type;
        }
        if (op.type == vec && op.ext(GLSLstd450Fma) && a[i - 2].code() == OpFAdd &&
            a[i - 1].code() == OpVectorTimesScalar && op[5] == a[i - 2].result && op[7] == a[i - 1].result) {
            finish = i - 2;
            break;
        }
    }
    if (!finish || !rough || !f0 || a[finish].type != vec)
        return {};
    // Replace the atmospheric FMA along with the light loops. Its addend
    // and multiplier read BG3's 3D inscatter table. The forward library
    // now supplies the whole surface-to-camera radiance. Keep the later
    // material emission, volume lookup and blend operations intact.
    auto fog = m.defs.find(a[finish + 2][6]);
    if (fog == m.defs.end() || fog->second >= first || a[fog->second].code() != OpPhi)
        return {};
    size_t begin = fog->second;
    while (begin < first && a[begin].code() == OpPhi)
        ++begin;
    if (begin >= first)
        return {};
    auto before = [&](Id id, Id type) {
        auto it = m.defs.find(id);
        return it != m.defs.end() && it->second < begin && a[it->second].type == type;
    };
    for (size_t i = last; i < finish; ++i) {
        const auto& op = a[i];
        if (op.code() == OpVectorTimesScalar && op.type == vec && before(op[3], vec)) {
            albedo = op[3];
            break;
        }
    }
    // Point and spot loops subtract the camera-relative position then take
    // the squared distance. Their source position must agree.
    for (size_t i = begin; i < first; ++i) {
        auto& op = a[i];
        auto& next = a[i + 1];
        if (op.code() == OpFSub && op.type == vec && next.code() == OpDot && next[3] == op.result &&
            next[4] == op.result && before(op[4], vec)) {
            if (position && position != op[4])
                return {};
            position = op[4];
        }
    }
    if (!before(albedo, vec) || !before(f0, vec) || !before(normal, vec) || !before(rough, scalar) ||
        !position)
        return {};
    return replaceSurface(m, begin, finish + 2, vec, scalar, position, normal, albedo, f0, rough);
}
// A second family of refractive materials uses local environment cubes,
// a directional lobe and atmospheric tables without clustered light loops.
// Follow the two reflection operations back to their shared world normal.
// The original refraction and opacity code lives after the atmospheric FMA.
Code importProbeSurface(Module& m) {
    auto& a = m.ops;
    auto def = [&](Id id) -> const Inst* {
        auto i = m.defs.find(id);
        return i == m.defs.end() ? nullptr : &a[i->second];
    };
    size_t begin = 0, first = 0, last = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        auto& op = a[i];
        if (!begin && op.code() == OpLoad && m.sets.contains(op[3]) && m.sets.at(op[3]) == 3 &&
            m.bindings.contains(op[3]) && m.bindings.at(op[3]) == 1)
            begin = i;
        if (op.ext(GLSLstd450Reflect)) {
            first = last;
            last = i;
        }
    }
    if (!begin || first <= begin || last <= first || !a[first][6] || a[first][6] != a[last][6])
        return {};
    Id vec = a[last].type, normal = a[last][6];
    auto eye = def(a[last][5]);
    if (!eye || !eye->ext(GLSLstd450Normalize))
        return {};
    auto negative = def((*eye)[5]);
    if (!negative || negative->code() != OpFNegate)
        return {};
    Id position = (*negative)[3];
    auto before = [&](Id id, Id type) {
        auto i = m.defs.find(id);
        return i != m.defs.end() && i->second < begin && a[i->second].type == type;
    };
    if (!before(position, vec) || !before(normal, vec))
        return {};
    Id albedo = 0, f0 = 0, rough = 0, scalar = 0;
    // The cube's BRDF lookup consumes (N dot V, perceptual roughness).
    // Both material coefficients are defined before the first cube read.
    for (size_t i = begin; i <= first; ++i) {
        auto& op = a[i];
        if (op.code() != OpCompositeConstruct || op.words.size() != 5)
            continue;
        auto r = def(op[4]), v = def(op[3]);
        if (r && v && r->ext(GLSLstd450NMax) && v->ext(GLSLstd450NMax) && before(op[4], r->type)) {
            rough = r->result;
            scalar = r->type;
        }
    }
    for (size_t i = first; i < last; ++i) {
        auto& op = a[i];
        if (op.code() == OpVectorTimesScalar && op.type == vec && before(op[3], vec)) {
            // The first BRDF LUT component multiplies F0. It can be a
            // constant, a replicated scalar or a metalness interpolation.
            auto term = def(op[4]);
            auto lut = term ? def((*term)[3]) : nullptr;
            if (term && term->code() == OpCompositeExtract && (*term)[4] == 0 && lut &&
                lut->code() == OpImageSampleExplicitLod)
                f0 = op[3];
        }
        if (op.ext(GLSLstd450Fma) && op.type == vec && before(op[5], vec)) {
            albedo = op[5];
            // If F0 is exactly zero the compiler drops the first
            // coefficient. Require a direct multiply by the replicated
            // second LUT channel, with no preceding sum.
            auto product = def(op[7]);
            auto term = product && product->code() == OpFMul ? def((*product)[4]) : nullptr;
            auto sample = term && term->code() == OpCompositeConstruct ? def((*term)[3]) : nullptr;
            auto lut = sample ? def((*sample)[3]) : nullptr;
            if (!f0 && sample && (*term)[3] == (*term)[4] && (*term)[3] == (*term)[5] &&
                sample->code() == OpCompositeExtract && (*sample)[4] == 1 && lut &&
                lut->code() == OpImageSampleExplicitLod) {
                for (size_t j = 0; j < begin; ++j)
                    if (a[j].code() == OpConstantNull && a[j].type == vec)
                        f0 = a[j].result;
            }
            break;
        }
    }
    if (!albedo || !f0 || !rough)
        return {};
    for (size_t i = last; i + 2 < a.size(); ++i) {
        auto& op = a[i];
        if (!op.ext(GLSLstd450Fma) || op.type != vec)
            continue;
        auto sum = def(op[5]), t = def(op[6]), light = def(op[7]);
        if (sum && t && light && sum->code() == OpFAdd && t->code() == OpPhi &&
            light->code() == OpVectorTimesScalar)
            return replaceSurface(m, begin, i, vec, scalar, position, normal, albedo, f0, rough);
    }
    return {};
}
// The normal path reads the current ReSTIR scattering texture at set 2,
// binding 18. Only particles beyond its last slice enter this fallback.
// Locate its sum of the clamped ambient term and directional scattering
// by the source descriptors and operands. DCE then removes both inputs.
Code importParticle(Module& m) {
    auto def = [&](Id id) -> const Inst* {
        auto i = m.defs.find(id);
        return i == m.defs.end() ? nullptr : &m.ops[i->second];
    };
    auto member = [&](Id value, Id set, Id binding, Id field) {
        auto load = def(value);
        if (!load || load->code() != OpLoad)
            return false;
        auto p = def((*load)[3]);
        if (!p || p->code() != OpAccessChain || p->words.size() != 5)
            return false;
        auto id = (*p)[3];
        auto index = def((*p)[4]);
        return m.sets.contains(id) && m.sets.at(id) == set && m.bindings.contains(id) &&
               m.bindings.at(id) == binding && index && index->code() == OpConstant && (*index)[3] == field;
    };
    Id vec = 0, scalar = 0, position = 0, phase = 0, result = 0;
    for (auto& op : m.ops) {
        if (op.code() == OpLabel) {
            if (result)
                break;
            position = phase = 0;
        }
        if (op.code() == OpLoad && member(op.result, 2, 26, 13)) {
            phase = op.result;
            scalar = op.type;
        }
        if (op.code() == OpDot && member(op[3], 0, 1, 0)) {
            auto axis = def(op[4]);
            if (!axis || !axis->ext(GLSLstd450Normalize))
                continue;
            auto negate = def((*axis)[5]);
            if (!negate || negate->code() != OpFNegate)
                continue;
            auto p = def((*negate)[3]);
            if (p && p->code() == OpLoad && p->type == axis->type && m.locations.contains((*p)[3])) {
                position = p->result;
                vec = p->type;
            }
        }
        if (op.code() != OpFAdd || !position || !phase || op.type != vec)
            continue;
        auto ambient = def(op[3]), sun = def(op[4]);
        if (ambient && ambient->ext(GLSLstd450NMax) && sun && sun->code() == OpVectorTimesScalar &&
            member((*sun)[3], 0, 1, 2))
            result = op.result;
    }
    if (!result || !position || !phase)
        return {};
    Code out = m.header();
    Id fn = out[3]++, sig = out[3]++;
    bool annotated = false, declared = false;
    for (auto& op : m.ops) {
        if (!annotated && (op.code() == OpDecorate || op.code() == OpMemberDecorate)) {
            linkName(out, fn, LinkageTypeImport);
            annotated = true;
        }
        if (!declared && op.code() == OpFunction) {
            signature(out, sig, vec, scalar, ForwardKind::Particle);
            emit(out, OpFunction, {vec, fn, FunctionControlMaskNone, sig});
            emit(out, OpFunctionParameter, {vec, out[3]++});
            emit(out, OpFunctionParameter, {scalar, out[3]++});
            emit(out, OpFunctionEnd, {});
            declared = true;
        }
        if (op.result == result)
            emit(out, OpFunctionCall, {vec, result, fn, position, phase});
        else
            copy(out, op);
    }
    return out;
}
// Reuse a depth-only discard function for small procedural materials.
// The material stays inside the running game. Its only result here is
// whether a single barycentric sample survives the opacity test.
struct CoverageTypes {
    Id scalar{}, vector{}, components[5]{};
    explicit CoverageTypes(const Module& m) {
        for (auto& op : m.ops) {
            if (op.code() == OpTypeFloat && op[2] == 32)
                scalar = op.result;
            if (op.code() == OpTypeVector && op[2] == scalar && op[3] >= 2 && op[3] <= 4)
                components[op[3]] = op.result;
        }
        vector = components[4];
    }
    void declare(Code& out, Id signature) const {
        emit(out, OpTypeFunction, {signature, scalar, vector, vector, vector, vector, vector});
    }
};
// Reduce a known opaque G-buffer shader to the base-colour output before
// changing execution stages. Camera data, light maps, normals and motion
// can only disappear here through ordinary dead-code elimination. A live
// reference to any of them makes the interface check below fail.
Code isolateAlbedo(const Module& m) {
    Code source(m.raw.begin(), m.raw.begin() + 5);
    Ids omitted;
    Id colour = 0;
    for (auto& op : m.ops) {
        if (op.code() == OpVariable && op[3] == StorageClassOutput) {
            if (!m.locations.contains(op.result))
                return {};
            if (m.locations.at(op.result) == 1)
                colour = op.result;
            else
                omitted.insert(op.result);
        }
        if (op.code() == OpStore && omitted.contains(op[1]))
            continue;
        copy(source, op);
    }
    if (!colour)
        return {};
    spvtools::Optimizer opt(target);
    opt.RegisterPass(spvtools::CreateAggressiveDCEPass(false));
    opt.RegisterPass(spvtools::CreateRemoveUnusedInterfaceVariablesPass());
    opt.RegisterPass(spvtools::CreateDeadVariableEliminationPass());
    opt.RegisterPass(spvtools::CreateEliminateDeadConstantPass());
    spvtools::OptimizerOptions options;
    options.set_run_validator(false);
    Code result;
    if (!opt.Run(source.data(), source.size(), &result, options))
        return {};
    return result;
}
Code exportAlbedo(const Module& m) {
    CoverageTypes types(m);
    if (!types.vector || !types.components[2])
        return {};
    Id fn = 0, coord = 0, colour = 0, output = 0;
    std::unordered_map<Id, Id> resources;
    for (auto& op : m.ops) {
        if (op.code() == OpEntryPoint) {
            if (fn || op[1] != ExecutionModelFragment)
                return {};
            fn = op[2];
        }
        if (op.code() != OpVariable)
            continue;
        if (op[3] == StorageClassInput) {
            if (coord || !m.locations.contains(op.result) || m.locations.at(op.result) != 0)
                return {};
            coord = op.result;
        } else if (op[3] == StorageClassOutput) {
            if (colour || !m.locations.contains(op.result) || m.locations.at(op.result) != 1)
                return {};
            colour = op.result;
        } else if (op[3] == StorageClassUniform || op[3] == StorageClassUniformConstant) {
            if (!m.sets.contains(op.result) || !m.bindings.contains(op.result))
                return {};
            auto set = m.sets.at(op.result), binding = m.bindings.at(op.result);
            if (set == 1 && binding >= 1 && binding <= 17 && (op[3] == StorageClassUniform) == (binding == 1))
                resources[op.result] = binding;
            else if (set == 0 && (binding == 7 || binding == 8) && op[3] == StorageClassUniformConstant)
                resources[op.result] = binding + 11;
            else
                return {};
        } else if (op[3] != StorageClassFunction && op[3] != StorageClassPrivate)
            return {};
    }
    if (!fn || !coord || !colour)
        return {};
    Code out = m.header();
    Id sig = out[3]++, uv = out[3]++, zero = out[3]++;
    bool annotated = false, returned = false;
    for (auto& op : m.ops) {
        if (!annotated && (op.code() == OpDecorate || op.code() == OpMemberDecorate)) {
            linkName(out, fn, LinkageTypeExport);
            annotated = true;
        }
        if (op.code() == OpEntryPoint || op.code() == OpExecutionMode)
            continue;
        if ((op.code() == OpName || op.code() == OpDecorate) && (op[1] == coord || op[1] == colour))
            continue;
        if (op.code() == OpVariable && (op.result == coord || op.result == colour))
            continue;
        if (op.code() == OpDecorate && resources.contains(op[1]) &&
            (op[2] == DecorationBinding || op[2] == DecorationDescriptorSet)) {
            emit(out, OpDecorate, {op[1], op[2], op[2] == DecorationBinding ? resources.at(op[1]) : 0u});
        } else if (op.code() == OpFunction) {
            if (op.result != fn)
                return {};
            emit(out, OpTypeFunction, {sig, types.vector, types.components[2]});
            emit(out, OpConstant, {types.scalar, zero, 0});
            emit(out, OpFunction, {types.vector, fn, FunctionControlMaskNone, sig});
            emit(out, OpFunctionParameter, {types.components[2], uv});
        } else if (op.code() == OpLoad && op[3] == coord) {
            if (op.type != types.components[2])
                return {};
            emit(out, OpCopyObject, {op.type, op.result, uv});
        } else if (op.code() == OpImageSampleImplicitLod) {
            if (op.words.size() > 6 || op[5])
                return {};
            emit(out, OpImageSampleExplicitLod,
                 {op.type, op.result, op[3], op[4], ImageOperandsLodMask, zero});
        } else if (op.code() == OpStore && op[1] == colour) {
            if (output)
                return {};
            output = op[2];
        } else if (op.code() == OpReturn) {
            if (!output || returned)
                return {};
            returned = true;
            emit(out, OpReturnValue, {output});
        } else
            copy(out, op);
    }
    return returned ? out : Code{};
}
Code importAlbedo(const Module& m) {
    CoverageTypes types(m);
    if (!types.vector || !types.components[2])
        return {};
    Code out = m.header();
    Id fn = out[3]++, sig = out[3]++;
    bool annotated = false, declared = false, called = false;
    for (auto& op : m.ops) {
        if (!annotated && (op.code() == OpDecorate || op.code() == OpMemberDecorate)) {
            linkName(out, fn, LinkageTypeImport);
            annotated = true;
        }
        if (op.code() == OpFunction && !declared) {
            emit(out, OpTypeFunction, {sig, types.vector, types.components[2]});
            emit(out, OpFunction, {types.vector, fn, FunctionControlMaskNone, sig});
            emit(out, OpFunctionParameter, {types.components[2], out[3]++});
            emit(out, OpFunctionEnd, {});
            declared = true;
        }
        if (op.code() == OpImageSampleExplicitLod) {
            if (called || op.type != types.vector)
                return {};
            called = true;
            emit(out, OpFunctionCall, {op.type, op.result, fn, op[4]});
        } else
            copy(out, op);
    }
    return called ? out : Code{};
}
Code exportCoverage(const Module& m) {
    CoverageTypes types(m);
    if (!types.vector || !types.scalar)
        return {};
    Id fn = 0, coord = 0;
    std::unordered_map<Id, Id> arguments, resources;
    for (auto& op : m.ops) {
        if (op.code() == OpEntryPoint) {
            if (fn || op[1] != ExecutionModelFragment)
                return {};
            fn = op[2];
        }
        if (op.code() == OpDecorate && op[2] == DecorationBuiltIn && op[3] == BuiltInFragCoord)
            coord = op[1];
        if (op.code() == OpVariable && op[3] == StorageClassInput) {
            if (op.result == coord)
                arguments[coord] = 4;
            else if (m.locations.contains(op.result) && m.locations.at(op.result) < 4)
                arguments[op.result] = m.locations.at(op.result);
            else
                return {};
        }
        if (op.code() == OpVariable && op[3] == StorageClassOutput)
            return {};
    }
    const bool scroll = !coord && arguments.size() == 2 && resources.empty() && m.locations.size() == 2 &&
                        m.bindings.size() == 5;
    if (!fn || (!scroll && (!coord || arguments.size() != 5)))
        return {};
    for (auto [id, b] : m.bindings) {
        if (!m.sets.contains(id) || b >= 32)
            return {};
        auto set = m.sets.at(id);
        if (set > 1)
            return {};
        if (scroll && set == 1) {
            if (b < 1 || b > 3)
                return {};
            resources[id] = b == 1 ? 4u : b == 2 ? 5u : 10u;
            continue;
        }
        switch (set * 32 + b) {
        case 0:
            resources[id] = 2;
            break; // global frame
        case 2:
            resources[id] = 3;
            break; // camera
        case 7:
            resources[id] = 6;
            break; // sampler
        case 32:
            resources[id] = 4;
            break; // depth controls
        case 33:
            resources[id] = 5;
            break; // noise
        default:
            return {};
        }
    }
    Code out = m.header();
    Id sig = out[3]++, zero = out[3]++, one = out[3]++;
    std::array<Id, 5> params{};
    for (auto& p : params)
        p = out[3]++;
    bool annotated = false, kills = false, returns = false;
    for (auto& op : m.ops) {
        if (!annotated && (op.code() == OpDecorate || op.code() == OpMemberDecorate)) {
            linkName(out, fn, LinkageTypeExport);
            annotated = true;
        }
        if (op.code() == OpEntryPoint || op.code() == OpExecutionMode)
            continue;
        if ((op.code() == OpName || op.code() == OpDecorate) && arguments.contains(op[1]))
            continue;
        if (op.code() == OpVariable && arguments.contains(op.result))
            continue;
        if (op.code() == OpDecorate && resources.contains(op[1]) &&
            (op[2] == DecorationBinding || op[2] == DecorationDescriptorSet)) {
            emit(out, OpDecorate, {op[1], op[2], op[2] == DecorationBinding ? resources.at(op[1]) : 0u});
        } else if (op.code() == OpFunction) {
            if (op.result != fn)
                return {};
            types.declare(out, sig);
            emit(out, OpConstant, {types.scalar, zero, 0});
            emit(out, OpConstant, {types.scalar, one, 0x3f800000u});
            emit(out, OpFunction, {types.scalar, fn, FunctionControlMaskNone, sig});
            for (auto p : params)
                emit(out, OpFunctionParameter, {types.vector, p});
        } else if (op.code() == OpLoad && arguments.contains(op[3])) {
            Id p = params[arguments.at(op[3])];
            if (op.type == types.vector)
                emit(out, OpCopyObject, {op.type, op.result, p});
            else if (op.type == types.components[2])
                emit(out, OpVectorShuffle, {op.type, op.result, p, p, 0, 1});
            else if (op.type == types.components[3])
                emit(out, OpVectorShuffle, {op.type, op.result, p, p, 0, 1, 2});
            else
                return {};
        } else if (op.code() == OpImageSampleImplicitLod) {
            // Texture coordinates come from triangle samples, not a 2x2
            // raster quad. Supply an explicit base mip in the compute stage.
            if (op.words.size() > 6 || op[5])
                return {};
            emit(out, OpImageSampleExplicitLod,
                 {op.type, op.result, op[3], op[4], ImageOperandsLodMask, zero});
        } else if (op.code() == OpKill) {
            kills = true;
            emit(out, OpReturnValue, {zero});
        } else if (op.code() == OpReturn) {
            returns = true;
            emit(out, OpReturnValue, {one});
        } else
            copy(out, op);
    }
    if (!kills || !returns)
        return {};
    return out;
}
Code importCoverage(const Module& m) {
    CoverageTypes types(m);
    if (!types.vector || !types.scalar)
        return {};
    Id stub = 0;
    for (auto [id, b] : m.bindings)
        if (b == 15 && m.sets.contains(id) && m.sets.at(id) == 0)
            stub = id;
    if (!stub)
        return {};
    std::unordered_map<Id, Id> address;
    for (auto& op : m.ops) {
        if ((op.code() == OpAccessChain || op.code() == OpInBoundsAccessChain) && op[3] == stub) {
            if (!m.defs.contains(op[5]))
                return {};
            auto idx = m.ops[m.defs.at(op[5])];
            if (idx.code() != OpConstant || idx[3] > 5)
                return {};
            address.emplace(op.result, idx[3]);
        }
    }
    Code out = m.header();
    Id sig = out[3]++, fn = out[3]++;
    std::array<Id, 5> args{};
    bool annotated = false, declared = false, called = false;
    for (auto& op : m.ops) {
        if (!annotated && (op.code() == OpDecorate || op.code() == OpMemberDecorate)) {
            linkName(out, fn, LinkageTypeImport);
            annotated = true;
        }
        if (!declared && op.code() == OpFunction) {
            types.declare(out, sig);
            emit(out, OpFunction, {types.scalar, fn, FunctionControlMaskNone, sig});
            for (size_t j = 0; j < args.size(); j++)
                emit(out, OpFunctionParameter, {types.vector, out[3]++});
            emit(out, OpFunctionEnd, {});
            declared = true;
        }
        if ((op.code() == OpName || op.code() == OpDecorate) && (op[1] == stub || address.contains(op[1])))
            continue;
        if (op.result == stub || address.contains(op.result))
            continue;
        if (op.code() == OpStore && address.contains(op[1])) {
            auto j = address.at(op[1]);
            if (j >= args.size() || args[j])
                return {};
            args[j] = op[2];
        } else if (op.code() == OpLoad && address.contains(op[3])) {
            if (called || address.at(op[3]) != 5 || op.type != types.scalar ||
                std::find(args.begin(), args.end(), 0u) != args.end())
                return {};
            emit(out, OpFunctionCall,
                 {types.scalar, op.result, fn, args[0], args[1], args[2], args[3], args[4]});
            called = true;
        } else
            copy(out, op);
    }
    if (!called)
        return {};
    return out;
}
} // namespace

bool validateForwardLibrary(View words, std::string& why, ForwardKind kind) {
    // Validate the exported function even when no captured game shader is
    // available. Linkage is legal in the universal module before linking.
    constexpr auto env = SPV_ENV_UNIVERSAL_1_3;
    spvtools::Context context(env);
    auto error = [&](spv_message_level_t, const char*, const spv_position_t& pos, const char* msg) {
        why = "instruction " + std::to_string(pos.index) + " " + std::string(msg).substr(0, 320);
    };
    context.SetMessageConsumer(error);
    Module lib;
    if (!lib.read(words, context))
        return false;
    auto out = exportLighting(lib, 6, kind);
    if (out.empty()) {
        why = "unsupported forward shader interface";
        return false;
    }
    spvtools::SpirvTools check(env);
    check.SetMessageConsumer(error);
    return check.Validate(out);
}

ForwardKind forwardKind(View m) {
    // Cheap declaration scan on shader creation. Only a small fraction of
    // the game's many thousands of stages need full parsing.
    if (m.size() < 1800 || m[0] != MagicNumber || m[1] != 0x10300)
        return ForwardKind::None;
    bool fragment = false;
    std::unordered_set<Id> lights, local;
    Id mask = 0, probeMask = 0;
    for (size_t i = 5; i < m.size();) {
        auto n = m[i] >> 16;
        if (!n || i + n > m.size())
            return ForwardKind::None;
        auto code = Op(m[i] & 65535);
        if (code == OpEntryPoint) {
            if (n < 4 || m[i + 1] != ExecutionModelFragment)
                return ForwardKind::None;
            fragment = true;
        }
        if (code == OpDecorate && n == 4) {
            if (m[i + 2] == DecorationDescriptorSet && m[i + 3] == 2)
                lights.insert(m[i + 1]);
            if (m[i + 2] == DecorationBinding && lights.contains(m[i + 1]) && m[i + 3] < 32)
                mask |= 1u << m[i + 3];
            if (m[i + 2] == DecorationDescriptorSet && m[i + 3] == 3)
                local.insert(m[i + 1]);
            if (m[i + 2] == DecorationBinding && local.contains(m[i + 1]) && m[i + 3] < 32)
                probeMask |= 1u << m[i + 3];
        }
        if (code == OpFunction)
            break;
        i += n;
    }
    constexpr Id needed =
        (1u << 10) | (1u << 11) | (1u << 12) | (1u << 16) | (1u << 21) | (1u << 22) | (1u << 26);
    if (!fragment)
        return ForwardKind::None;
    if ((mask & needed) == needed)
        return ForwardKind::Surface;
    constexpr Id probe = (1u << 0) | (1u << 5) | (1u << 26);
    if ((mask & probe) == probe && (probeMask & 31) == 31)
        return ForwardKind::ProbeSurface;
    constexpr Id particle = (1u << 5) | (1u << 17) | (1u << 18) | (1u << 19) | (1u << 26);
    if ((mask & particle) == particle)
        return ForwardKind::Particle;
    return ForwardKind::None;
}

enum class Adaptation { Forward, Coverage, Albedo };
static Code linkMaterial(View material, View lighting, Id set, std::string& why, Adaptation mode) {
    const bool coverage = mode == Adaptation::Coverage, albedo = mode == Adaptation::Albedo;
    why.clear();
    auto error = [&](spv_message_level_t, const char*, const spv_position_t& pos, const char* msg) {
        if (why.empty())
            why = "instruction " + std::to_string(pos.index) + " " + std::string(msg).substr(0, 320);
    };
    auto fail = [&](const char* reason) {
        if (why.empty())
            why = reason;
        return Code{};
    };
    auto kind = coverage || albedo ? ForwardKind::None : forwardKind(material);
    if (!coverage && !albedo && kind == ForwardKind::None)
        return fail("not a forward material");
    spvtools::Context context(target);
    context.SetMessageConsumer(error);
    Module host, lib;
    if (!host.read(material, context) || !lib.read(lighting, context))
        return fail("module parse failed");
    Code diffuse;
    Module reduced;
    if (albedo) {
        diffuse = isolateAlbedo(host);
        if (!reduced.read(diffuse, context))
            return fail("could not isolate base colour");
    }
    auto imports = albedo                              ? importAlbedo(lib)
                   : coverage                          ? importCoverage(lib)
                   : kind == ForwardKind::Particle     ? importParticle(host)
                   : kind == ForwardKind::ProbeSurface ? importProbeSurface(host)
                                                       : importLighting(host);
    if (imports.empty())
        return fail(albedo     ? "unsupported albedo interface"
                    : coverage ? "unsupported coverage interface"
                               : "unsupported material lighting block");
    auto exports = albedo     ? exportAlbedo(reduced)
                   : coverage ? exportCoverage(host)
                              : exportLighting(lib, set, kind);
    if (exports.empty())
        return fail(albedo     ? "unsupported base colour dependencies"
                    : coverage ? "unsupported discard shader"
                               : "unsupported forward shader interface");
    Code linked;
    const Id* modules[] = {imports.data(), exports.data()};
    size_t sizes[] = {imports.size(), exports.size()};
    if (spvtools::Link(context, modules, sizes, 2, &linked) != SPV_SUCCESS)
        return fail("material link failed");
    spvtools::ValidatorOptions opts;
    opts.SetScalarBlockLayout(true);
    spvtools::SpirvTools check(target);
    check.SetMessageConsumer(error);
    if (!check.Validate(linked.data(), linked.size(), opts))
        return fail("invalid link");
    // Discard the unused light buffers, probe samplers and their types.
    spvtools::Optimizer opt(target);
    opt.SetMessageConsumer(error);
    opt.RegisterPass(spvtools::CreateAggressiveDCEPass(true));
    opt.RegisterPass(spvtools::CreateDeadVariableEliminationPass());
    opt.RegisterPass(spvtools::CreateEliminateDeadConstantPass());
    spvtools::OptimizerOptions options;
    options.set_run_validator(false);
    Code result;
    if (!opt.Run(linked.data(), linked.size(), &result, options) ||
        !check.Validate(result.data(), result.size(), opts))
        return fail("material validation failed");
    return result;
}
bool validateLinkedMaterial(std::span<const uint32_t> code) {
    spvtools::ValidatorOptions opts;
    opts.SetScalarBlockLayout(true);
    spvtools::SpirvTools check(target);
    return check.Validate(code.data(), code.size(), opts);
}
Code lightMaterial(View material, View lighting, Id set, std::string& why) {
    return linkMaterial(material, lighting, set, why, Adaptation::Forward);
}
Code coverageKernel(View depth, View compute, std::string& why) {
    return linkMaterial(depth, compute, 0, why, Adaptation::Coverage);
}
Code albedoKernel(View material, View compute, std::string& why, uint32_t* active) {
    if (active)
        *active = 0;
    auto code = linkMaterial(material, compute, 0, why, Adaptation::Albedo);
    if (code.empty())
        return {};
    spvtools::Context context(target);
    Module linked;
    if (!linked.read(code, context)) {
        why = "could not read final colour kernel";
        return {};
    }
    Id mask = 0;
    for (auto [id, b] : linked.bindings) {
        if (b > 19 || !linked.sets.contains(id) || linked.sets.at(id) != 0) {
            why = "unexpected descriptor in colour kernel";
            return {};
        }
        mask |= 1u << b;
    }
    if ((mask & 3u) != 3u || !(mask & 0x3fffcu)) {
        why = "missing texture or material constants";
        return {};
    }
    if (active)
        *active = mask;
    return code;
}
} // namespace pt
