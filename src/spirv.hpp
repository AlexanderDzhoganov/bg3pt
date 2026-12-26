#pragma once
#include <cstdint>
#include <span>
#include <vector>

namespace pt {
// Capture the post-skinning clip position of an existing vertex shader.
// Returns an empty vector for unsupported layouts, including interface blocks.
enum class FeedbackAttributes : uint8_t { UV, Procedural, UVControlNormal, Painted, Projected };
std::vector<uint32_t> positionFeedback(std::span<const uint32_t> module, bool* uv = nullptr,
                                       FeedbackAttributes attributes = FeedbackAttributes::UV);
// Offsets in set 1 binding 0. A zero table offset means that we do not
// recognize the material, so the geometry uses depth-derived coverage.
struct TextureLayout {
    uint32_t rect{}, table{}, page{}, pool{};
};
TextureLayout textureLayout(std::span<const uint32_t> module);
bool samplesCutout(std::span<const uint32_t> module);
bool isVertexShader(std::span<const uint32_t> module);
} // namespace pt
