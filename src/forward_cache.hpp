#pragma once
#include "hash.hpp"
#include "material.hpp"
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace pt {
// Each linked fragment module contains part of a game material. Keep
// these local to the selected state directory. A cache miss or IO error
// must always leave the ordinary link path available.
class ForwardCacheEntry {
    using Path = std::filesystem::path;
    using Words = std::span<const uint32_t>;
    // Bump when importLighting, exportLighting or the linker ABI changes.
    static constexpr uint64_t version = 0x4247335054465701ull;
    static constexpr size_t slotBytes = 768 * 1024;
    struct Header {
        uint64_t abi, material, light, set, length, checksum;
    };
    Path file;
    Header key{};

  public:
    // The full identities are checked on load. The low bits only pick a
    // bucket. Twelve probes bound the cost and 256 slots bound disk space.
    ForwardCacheEntry(const Path& dir, Words material, Words light, uint32_t set) {
        if (dir.empty())
            return;
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::create_directory(dir, ec);
        if (ec || !fs::is_directory(fs::symlink_status(dir, ec)))
            return;
        key = {version,
               hashBytes(material.data(), material.size_bytes()),
               hashBytes(light.data(), light.size_bytes()),
               set,
               0,
               0};
        uint64_t start = (key.material ^ (key.material >> 32)) + set * 157;
        for (size_t i = 0; i < 12; ++i) {
            auto slot = dir / (std::to_string((start + i * 53) % 256) + ".bin");
            auto status = fs::symlink_status(slot, ec);
            if (status.type() == fs::file_type::not_found) {
                if (file.empty())
                    file = slot;
            } else if (fs::is_regular_file(status)) {
                std::ifstream in(slot, std::ios::binary);
                Header other{};
                if (in.read(reinterpret_cast<char*>(&other), sizeof(other)) && other.abi == version &&
                    other.material == key.material && other.set == set) {
                    file = slot;
                    return;
                }
            }
        }
    }

    std::vector<uint32_t> read() const {
        if (file.empty())
            return {};
        std::ifstream in(file, std::ios::binary | std::ios::ate);
        auto size = in.tellg();
        if (size < std::streamoff(sizeof(Header) + 5 * 4) || size > std::streamoff(slotBytes))
            return {};
        Header header{};
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(&header), sizeof(header)) || header.abi != key.abi ||
            header.material != key.material || header.light != key.light || header.set != key.set ||
            header.length != size_t(size) - sizeof(Header) || header.length % 4)
            return {};
        std::vector<uint32_t> code(header.length / 4);
        if (!in.read(reinterpret_cast<char*>(code.data()), header.length) ||
            hashBytes(code.data(), header.length) != header.checksum || !validateLinkedMaterial(code))
            return {};
        return code;
    }

    // Only store output that passed final validation and shader creation.
    void write(Words code) const {
        if (file.empty() || code.size() < 5 || code.size_bytes() > slotBytes - sizeof(Header))
            return;
        // Never expose a partial entry. Another process can keep using
        // the previous file while one writer owns the temporary file.
        auto temp = file;
        temp += ".tmp";
#ifdef _WIN32
        auto* out = _wfopen(temp.c_str(), L"wbx");
#else
        auto* out = std::fopen(temp.c_str(), "wbx");
#endif
        if (!out)
            return;
        auto header = key;
        header.length = code.size_bytes();
        header.checksum = hashBytes(code.data(), code.size_bytes());
        bool ok = std::fwrite(&header, sizeof(header), 1, out) == 1 &&
                  std::fwrite(code.data(), code.size_bytes(), 1, out) == 1;
        std::error_code ec;
        if (std::fclose(out) == 0 && ok) {
            std::filesystem::rename(temp, file, ec);
            if (!ec)
                return;
        }
        std::filesystem::remove(temp, ec);
    }
};
} // namespace pt
