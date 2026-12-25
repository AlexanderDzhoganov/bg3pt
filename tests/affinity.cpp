#include "affinity.hpp"
#include <iostream>

int main() {
    using namespace pt::affinity;
    auto cache = parse("0-7,16-23");
    auto frequency = parse("8-15,24-31");
    auto all = parse("0-31");
    if (cache.count() != 16 || !cache[0] || !cache[23] || cache[8] || (cache | frequency) != all)
        return 1;
    for (auto invalid : {"", ",", "0,,1", "8-0", "-1", "1-", "0-999999", "1,", "a", "6 .", "4--6", "0004-5x"})
        if (parse(invalid).any())
            return 2;
    L3 groups[] = {{32768, frequency}, {98304, cache}};
    if (preferred(all, groups) != cache || preferred(frequency, groups).any() ||
        preferred(parse("4-31"), groups).any() || preferred(all, {}).any())
        return 3;
    groups[0].kib = 98304;
    if (preferred(all, groups).any())
        return 4;
    groups[1].kib = 32768;
    if (preferred(all, groups) != frequency)
        return 5;
    std::cout << "Linux CPU list, inherited affinity and cache group selection passed\n";
}
