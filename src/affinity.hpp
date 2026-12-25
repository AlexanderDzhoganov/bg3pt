#pragma once
#ifdef __linux__
#include <bitset>
#include <charconv>
#include <sched.h>
#include <span>
#include <string_view>

namespace pt {
namespace affinity {
using Mask = std::bitset<CPU_SETSIZE>;

inline Mask parse(std::string_view text) {
    Mask result;
    auto read = [&](unsigned& n) {
        if (text.empty())
            return false;
        auto [p, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
        if (ec != std::errc{} || n >= CPU_SETSIZE)
            return false;
        text.remove_prefix(p - text.data());
        return true;
    };
    while (!text.empty()) {
        unsigned first;
        if (!read(first))
            return {};
        auto last = first;
        if (text.starts_with('-')) {
            text.remove_prefix(1);
            if (!read(last) || last < first)
                return {};
        }
        for (unsigned j = first; j <= last; j++)
            result[j] = true;
        if (text.empty())
            break;
        if (text.front() != ',' || text.size() == 1)
            return {};
        text.remove_prefix(1);
    }
    return result;
}
struct L3 {
    unsigned kib{};
    Mask cpus;
};
// Target a distinct large L3 only when it is entirely available.
// Respect the parent process's CPU restrictions, including taskset.
inline Mask preferred(const Mask& inherited, std::span<const L3> groups) {
    L3 best{};
    unsigned runnerUp = 0;
    for (auto& cache : groups) {
        if (cache.cpus.none() || (cache.cpus & inherited).none())
            continue;
        if (cache.kib > best.kib) {
            runnerUp = best.kib;
            best = cache;
        } else if (cache.kib > runnerUp && cache.cpus != best.cpus)
            runnerUp = cache.kib;
    }
    if (!runnerUp || best.kib < 65536 || runnerUp > best.kib / 2 || best.cpus.count() < 8 ||
        (best.cpus & inherited) != best.cpus)
        return {};
    return best.cpus;
}
} // namespace affinity
void setupGameThreads();
} // namespace pt
#endif
