#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace pt {
std::vector<uint32_t> albedoKernel(std::span<const uint32_t> material, std::span<const uint32_t> compute,
                                   std::string& why, uint32_t* active = nullptr);
std::vector<uint32_t> coverageKernel(std::span<const uint32_t> depth, std::span<const uint32_t> compute,
                                     std::string& why);
bool validateLinkedMaterial(std::span<const uint32_t> code);
enum class ForwardKind { None, Surface, Particle, ProbeSurface };
ForwardKind forwardKind(std::span<const uint32_t>);
bool validateForwardLibrary(std::span<const uint32_t>, std::string& why,
                            ForwardKind kind = ForwardKind::Surface);
std::vector<uint32_t> lightMaterial(std::span<const uint32_t> material, std::span<const uint32_t> lighting,
                                    uint32_t extraSet, std::string& why);
} // namespace pt
