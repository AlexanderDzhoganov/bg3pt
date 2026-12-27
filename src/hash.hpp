#pragma once
#include <cstddef>
#include <cstdint>

namespace pt {
inline uint64_t hashBytes(const void* ptr, size_t size) {
    uint64_t h = 14695981039346656037ull;
    const auto* p = static_cast<const unsigned char*>(ptr);
    for (size_t i = 0; i < size; ++i)
        h = (h ^ p[i]) * 1099511628211ull;
    return h;
}
} // namespace pt
