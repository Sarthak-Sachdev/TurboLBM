#include <random>

#include "base/error.hpp"
#include "sim/bench/internal.hpp"

namespace turbolbm::sim::bench {

namespace {

std::vector<CaseSpec> build_cases() {
    std::vector<CaseSpec> v;
    auto add = [&](const std::string& name, const std::string& baseline, const std::string& storage, const std::string& wall, const std::string& flavour, const std::string& walls,
                   bool fast_math, bool fold, bool software) {
        CaseSpec c;
        c.name = name; c.baseline = baseline; c.storage = storage; c.wall = wall; c.flavour = flavour; c.walls = walls;
        c.fast_math = fast_math; c.fold = fold; c.f16s_software = software;
        v.push_back(c);
    };
    const char* st[] = {"f32", "f16s"};
    for (const char* s : st) add(std::string("parity_") + s, std::string("parity_") + s, s, "one_step", "lean", "none", false, false, false);
    for (const char* s : st) add(std::string("fastmath_") + s, std::string("parity_") + s, s, "one_step", "lean", "none", true, false, false);
    for (const char* s : st) add(std::string("folded_") + s, std::string("parity_") + s, s, "one_step", "lean", "none", false, true, false);
    for (const char* s : st) add(std::string("implicit_") + s, std::string("parity_") + s, s, "implicit", "lean", "none", false, false, false);
    for (const char* s : st) add(std::string("writing_") + s, std::string("parity_") + s, s, "one_step", "writing", "none", false, false, false);
    for (const char* kind : {"lined", "porous"})
        for (const char* s : st)
            for (const char* w : {"one_step", "implicit"}) add(std::string(kind) + "_" + s + "_" + w, std::string("parity_") + s, s, w, "lean", kind, false, false, false);
    add("f16s_software", "parity_f16s", "f16s", "one_step", "lean", "none", false, false, true);
    return v;
}

}

std::span<const CaseSpec> case_list() {
    static const std::vector<CaseSpec> cases = build_cases();
    return cases;
}

namespace detail {

std::pair<std::vector<std::uint8_t>, std::uint64_t> wall_flags(std::string_view walls, std::uint32_t size) { return wall_flags(walls, std::array<std::uint32_t, 3>{size, size, size}); }

std::pair<std::vector<std::uint8_t>, std::uint64_t> wall_flags(std::string_view walls, std::array<std::uint32_t, 3> box) {
    const std::uint64_t n = static_cast<std::uint64_t>(box[0]) * box[1] * box[2];
    std::pair<std::vector<std::uint8_t>, std::uint64_t> out{std::vector<std::uint8_t>(walls == "none" ? 0 : static_cast<std::size_t>(n), 0), 0};
    if (walls == "none") return out;
    if (walls != "lined" && walls != "porous") throw Error(ErrorKind::InvalidArgument, "unknown wall geometry '" + std::string(walls) + "'");
    std::mt19937 g(20261117);
    const bool porous = walls == "porous";
    std::uint64_t i = 0;
    for (std::uint32_t z = 0; z < box[2]; ++z)
        for (std::uint32_t y = 0; y < box[1]; ++y)
            for (std::uint32_t x = 0; x < box[0]; ++x, ++i) {
                bool wall = x == 0 || y == 0 || z == 0 || x == box[0] - 1 || y == box[1] - 1 || z == box[2] - 1;
                if (porous) wall = (static_cast<double>(g()) * (1.0 / 4294967296.0) < 0.30) || wall;
                if (wall) {
                    out.first[static_cast<std::size_t>(i)] = 1;
                    ++out.second;
                }
            }
    return out;
}

}
}
