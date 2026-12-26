#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__x86_64__) || defined(_M_X64)
#include <smmintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif

namespace pt {
#if defined(__x86_64__) || defined(_M_X64)
inline bool streamingLoads() {
#ifdef _MSC_VER
    static const bool supported = [] {
        int regs[4];
        __cpuid(regs, 1);
        return (regs[2] & (1 << 19)) != 0;
    }();
    return supported;
#else
    return __builtin_cpu_supports("sse4.1");
#endif
}

// MOVNTDQA can fetch adjacent vectors from a write-combining buffer.
// Fence both sides of the read. The upload ring belongs to the game
// and other workers may write it before handing off the draw.
template <size_t N>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("sse4.1")))
#endif
inline void readStreaming(std::byte* dst, const std::byte* src) {
    static_assert(N == 48 || N == 64);
    _mm_mfence();
    for (size_t i = 0; i < N; i += 16) {
        auto row = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<std::byte*>(src + i)));
        std::memcpy(dst + i, &row, sizeof(row));
    }
    _mm_mfence();
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("sse4.1")))
#endif
inline void readStreamingFields(float (&rect)[4], uint32_t& table, const std::byte* a, const std::byte* b,
                                size_t offset) {
    _mm_mfence();
    auto r = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<std::byte*>(a)));
    auto t = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<std::byte*>(b)));
    _mm_mfence();
    std::memcpy(rect, &r, sizeof(rect));
    std::memcpy(&table, reinterpret_cast<const std::byte*>(&t) + offset, sizeof(table));
}
#endif

// The caller checks both fields. The vector containing the table index
// must also fit in the descriptor, the backing buffer and its mapping.
inline void readTextureFields(float (&rect)[4], uint32_t& table, const std::byte* src, size_t rectOffset,
                              size_t tableOffset, [[maybe_unused]] uint64_t available,
                              [[maybe_unused]] bool uncached) {
#if defined(__x86_64__) || defined(_M_X64)
    size_t block = tableOffset & ~size_t(15);
    size_t offset = tableOffset - block;
    if (uncached && !(reinterpret_cast<uintptr_t>(src) & 15) && !(rectOffset & 15) &&
        offset <= 16 - sizeof(table) && block <= available && available - block >= 16 && streamingLoads())
        return readStreamingFields(rect, table, src + rectOffset, src + block, offset);
#endif
    std::memcpy(rect, src + rectOffset, sizeof(rect));
    std::memcpy(&table, src + tableOffset, sizeof(table));
}

// A translation uses three components of a uniform slot. One ordinary
// vector load avoids two round trips on uncached mappings. Only read
// the padding if the entire slot is available.
inline void readTranslation(float* xyz, const std::byte* src, [[maybe_unused]] uint64_t available,
                            [[maybe_unused]] bool uncached) {
#if defined(__x86_64__) || defined(_M_X64)
    if (uncached && available >= 16 && !(reinterpret_cast<uintptr_t>(src) & 15)) {
        auto slot = _mm_load_si128(reinterpret_cast<const __m128i*>(src));
        std::memcpy(xyz, &slot, 12);
        return;
    }
#endif
    std::memcpy(xyz, src, 12);
}

template <class T> void readTransform(T& value, const std::byte* src, [[maybe_unused]] bool uncached) {
    static_assert(std::is_trivially_copyable_v<T> && (sizeof(T) == 48 || sizeof(T) == 64));
#if defined(__x86_64__) || defined(_M_X64)
    if (uncached && !(reinterpret_cast<uintptr_t>(src) & 15) && streamingLoads())
        return readStreaming<sizeof(T)>(reinterpret_cast<std::byte*>(&value), src);
#endif
    std::memcpy(&value, src, sizeof(value));
}
} // namespace pt
