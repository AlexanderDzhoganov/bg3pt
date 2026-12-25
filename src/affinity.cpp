#ifdef __linux__
#include "affinity.hpp"
#include "state.hpp"
#include <cstdlib>
#include <fstream>

namespace pt {
namespace {
using namespace affinity;
std::vector<L3> caches(const Mask& allowed) {
    std::vector<L3> result;
    Mask checked;
    for (unsigned cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!allowed[cpu] || checked[cpu])
            continue;
        fs::path path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index3";
        unsigned level = 0, kib = 0;
        char unit = 0;
        std::string list;
        if (!(std::ifstream(path / "level") >> level) || level != 3 ||
            !(std::ifstream(path / "size") >> kib >> unit) || unit != 'K' ||
            !(std::ifstream(path / "shared_cpu_list") >> list))
            return {};
        Mask group = parse(list);
        if (!group[cpu] || (checked & group).any())
            return {};
        checked |= group;
        result.push_back({kib, group});
    }
    return result;
}
} // namespace

// Native BG3 assigns its main workers individual cores at startup. When
// another process is using those cores the kernel cannot migrate a worker.
// Apply once after startup, only to the current process's existing threads.
void setupGameThreads() {
    auto parent = std::getenv("BG3PT_PARENT_CPUS");
    auto policy = std::getenv("BG3PT_CPU_AFFINITY");
    if (!parent || !policy || envInt("BG3PT_SELFTEST"))
        return;
    std::string_view choice = policy;
    if (choice != "cache" && choice != "inherit")
        return;
    auto allowed = affinity::parse(parent);
    if (allowed.count() < 2)
        return;
    auto selected = choice == "cache" ? affinity::preferred(allowed, caches(allowed)) : allowed;
    if (selected.none()) {
        log("CPU affinity unchanged, no eligible L3 group");
        return;
    }
    cpu_set_t target;
    CPU_ZERO(&target);
    std::string list;
    for (unsigned cpu = 0; cpu < CPU_SETSIZE; cpu++)
        if (selected[cpu]) {
            CPU_SET(cpu, &target);
            if (!list.empty())
                list += ',';
            list += std::to_string(cpu);
        }
    std::error_code ec;
    unsigned updated = 0, failed = 0;
    for (fs::directory_iterator it("/proc/self/task", ec), end; !ec && it != end; it.increment(ec)) {
        auto name = it->path().filename().string();
        int tid = 0;
        auto [p, err] = std::from_chars(name.data(), name.data() + name.size(), tid);
        if (err != std::errc{} || p != name.data() + name.size() || tid <= 0)
            continue;
        if (sched_setaffinity(tid, sizeof(target), &target) == 0)
            ++updated;
        else
            ++failed;
    }
    log("CPU affinity policy=%s threads=%u skipped=%u cpus=%s", policy, updated, failed, list.c_str());
}
} // namespace pt
#endif
