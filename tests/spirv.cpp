#include "spirv.hpp"
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    using namespace pt;
    if (argc > 1) {
        std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
        if (!file || file.tellg() <= 0 || file.tellg() % 4)
            return 2;
        std::vector<uint32_t> code(size_t(file.tellg()) / 4);
        file.seekg(0);
        file.read((char*)code.data(), code.size() * 4);
        if (!isVertexShader(code)) {
            auto t = textureLayout(code);
            if (t.table)
                std::cout << "VT " << t.rect << " " << t.table << " " << t.page << " " << t.pool << "\n";
            return t.table ? 0 : 3;
        }
        bool uv = false;
        auto attributes = argc <= 3                                ? FeedbackAttributes::UV
                          : std::string_view(argv[3]) == "project" ? FeedbackAttributes::Projected
                          : std::string_view(argv[3]) == "paint"   ? FeedbackAttributes::Painted
                          : std::string_view(argv[3]) == "scroll"  ? FeedbackAttributes::UVControlNormal
                                                                   : FeedbackAttributes::Procedural;
        auto patched = positionFeedback(code, &uv, attributes);
        std::cout << "VS UV " << uv << "\n";
        if (patched.empty() || !positionFeedback(patched).empty())
            return 4;
        if (argc > 2)
            std::ofstream(argv[2], std::ios::binary).write((char*)patched.data(), patched.size() * 4);
        return 0;
    }
    const std::vector<uint32_t> vertex = {0x07230203, 0x00010300, 0,          9, 0, 0x00020011, 1,
                                          0x0005000f, 0,          2,          0, 6, 0x00040047, 6,
                                          11,         0,          0x0004003b, 5, 6, 3};
    if (!isVertexShader(vertex))
        return 5;
    auto stream = positionFeedback(vertex);
    if (stream.size() != vertex.size() + 17 || !positionFeedback(stream).empty())
        return 6;
    for (size_t n = 0; n < vertex.size(); ++n)
        if (!positionFeedback(std::span(vertex).first(n)).empty())
            return 7;
    auto bad = vertex;
    bad[7] = 0;
    if (!positionFeedback(bad).empty())
        return 8;
    bad = vertex;
    bad[8] = 4;
    if (isVertexShader(bad) || !positionFeedback(bad).empty())
        return 9;
    std::vector<uint32_t> sheet = {0x07230203, 0x00010300, 0, 10, 0, 0x0004000f, 4, 1, 0, 0x000100fc};
    if (samplesCutout(sheet))
        return 10;
    for (unsigned i = 0; i < 2; ++i)
        sheet.insert(sheet.end(), {0x00050057, 2, 3 + i, 5, 6});
    if (!samplesCutout(sheet))
        return 11;
    sheet[9] = 0x000100fd;
    if (samplesCutout(sheet))
        return 12;
    return 0;
}
