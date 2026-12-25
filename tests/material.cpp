#include "material.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <spirv/unified1/spirv.hpp>
#include <stdexcept>
using namespace pt;
namespace fs = std::filesystem;
using Code = std::vector<uint32_t>;

Code read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    auto bytes = in.tellg();
    if (bytes < 0 || bytes > 4 * 1024 * 1024 || bytes % 4)
        throw std::runtime_error("bad input");
    in.seekg(0);
    Code data(size_t(bytes) / 4);
    if (!in.read(reinterpret_cast<char*>(data.data()), bytes))
        throw std::runtime_error("read failed");
    return data;
}
std::set<std::pair<uint32_t, uint32_t>> reads(const Code& words, ForwardKind kind) {
    using namespace spv;
    std::map<uint32_t, uint32_t> sets, bindings, constants;
    std::set<std::pair<uint32_t, uint32_t>> result;
    for (size_t j = 5; j < words.size();) {
        auto op = Op(words[j] & 65535);
        auto n = words[j] >> 16;
        if (!n || j + n > words.size())
            throw std::runtime_error("invalid linked shader");
        if (op == OpDecorate && n == 4) {
            if (words[j + 2] == DecorationBinding)
                bindings[words[j + 1]] = words[j + 3];
            if (words[j + 2] == DecorationDescriptorSet)
                sets[words[j + 1]] = words[j + 3];
        } else if (op == OpConstant && n == 4) {
            constants[words[j + 2]] = words[j + 3];
        } else if ((op == OpLoad || op == OpAccessChain || op == OpInBoundsAccessChain) && n >= 4) {
            auto id = words[j + 3];
            if (sets.contains(id) && bindings.contains(id)) {
                auto s = sets.at(id), b = bindings.at(id);
                result.emplace(s, b);
                // The original sun and SH coefficients have distinct
                // members. The linked library uses array member zero.
                if (kind == ForwardKind::Particle && op != OpLoad && n >= 5 &&
                    constants.contains(words[j + 4])) {
                    auto member = constants.at(words[j + 4]);
                    if ((s == 0 && b == 1 && member == 2) || (s == 2 && b == 26 && member == 20))
                        throw std::runtime_error("distant particles retained the original light calculation");
                }
            }
        }
        j += n;
    }
    return result;
}
int main(int argc, char** argv) try {
    if (argc == 4 && std::string_view(argv[1]) == "--albedo") {
        std::string why;
        auto fragment = read(argv[3]), compute = read(argv[2]);
        uint32_t mask = 0;
        auto code = albedoKernel(fragment, compute, why, &mask);
        if (code.empty())
            throw std::runtime_error("invalid albedo link " + why);
        // A live view input or reference to a nonmaterial set must
        // reject the link. Moving the UV or UBO simulates each case
        // without relying on fixed IDs assigned by the HLSL compiler.
        for (bool camera : {false, true}) {
            using namespace spv;
            auto modified = fragment;
            std::set<uint32_t> targets;
            for (size_t j = 5; j < modified.size(); j += modified[j] >> 16) {
                auto op = Op(modified[j] & 65535);
                if (op == OpVariable && modified[j + 3] == (camera ? StorageClassUniform : StorageClassInput))
                    targets.insert(modified[j + 2]);
            }
            for (size_t j = 5; j < modified.size(); j += modified[j] >> 16) {
                if (Op(modified[j] & 65535) != OpDecorate || !targets.contains(modified[j + 1]))
                    continue;
                if (camera && modified[j + 2] == DecorationDescriptorSet)
                    modified[j + 3] = 0;
                if (!camera && modified[j + 2] == DecorationLocation && modified[j + 3] == 0)
                    modified[j + 3] = 7;
            }
            uint32_t rejected = ~0u;
            if (!albedoKernel(modified, compute, why, &rejected).empty() || rejected != 0)
                throw std::runtime_error("albedo accepted a nonmaterial input");
        }
        std::cout << "albedo bindings";
        for (auto [s, b] : reads(code, ForwardKind::None)) {
            if (s || b > 19 || !(mask & (1u << b)))
                throw std::runtime_error("unexpected descriptor after linking");
            std::cout << " " << b;
        }
        std::cout << " validated " << code.size() << " words\n";
        return 0;
    }
    if (argc == 4 && std::string_view(argv[1]) == "--coverage") {
        std::string why;
        auto code = coverageKernel(read(argv[3]), read(argv[2]), why);
        if (code.empty())
            throw std::runtime_error("invalid coverage link " + why);
        for (auto [s, b] : reads(code, ForwardKind::None))
            if (s || b > 10)
                throw std::runtime_error("unexpected descriptor after linking");
        std::cout << "procedural coverage link validated " << code.size() << " words\n";
        return 0;
    }
    if (argc != 2 && argc != 3) {
        std::cerr << "test_material forward.spv [directory]\n";
        return 1;
    }
    auto library = read(argv[1]);
    auto particle = read(fs::path(argv[1]).parent_path() / "particle.spv");
    std::string error;
    if (!validateForwardLibrary(library, error) ||
        !validateForwardLibrary(particle, error, ForwardKind::Particle))
        throw std::runtime_error("invalid forward library " + error);
    if (argc == 2)
        return 0;
    unsigned matched = 0, passed = 0;
    for (const auto& item : fs::directory_iterator(argv[2])) {
        if (item.path().extension() != ".spv")
            continue;
        auto code = read(item.path());
        auto kind = forwardKind(code);
        if (kind == ForwardKind::None)
            continue;
        ++matched;
        std::string err;
        auto linked = lightMaterial(code, kind == ForwardKind::Particle ? particle : library, 6, err);
        std::cout << item.path().filename() << " " << code.size() << " -> " << linked.size() << " words "
                  << err << "\n";
        if (!linked.empty()) {
            auto descriptors = reads(linked, kind);
            if (kind == ForwardKind::Particle && !descriptors.contains({2, 18}))
                throw std::runtime_error("particle lost near scattering field");
            for (auto [s, b] : descriptors)
                if (s == 5 || (s == 2 && (b == 21 || b == 22)) ||
                    (kind == ForwardKind::ProbeSurface && (s == 3 || (s == 2 && (b == 29 || b == 30)))))
                    throw std::runtime_error("stock atmosphere or environment probe still used");
            for (unsigned binding = 0; binding < 10; ++binding)
                if ((kind != ForwardKind::Particle || binding == 0 || binding == 1 || binding == 2 ||
                     binding == 5 || binding == 6 || binding == 7) &&
                    !descriptors.contains({6, binding}))
                    throw std::runtime_error("missing BG3PT forward input");
            ++passed;
        }
    }
    std::cout << passed << " of " << matched << " forward materials linked and validated\n";
    return matched == passed && matched ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
