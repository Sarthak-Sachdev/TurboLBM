#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "m17b_support.hpp"

using namespace turbolbm_m17b;

namespace {

const char* kDimText = "const int m17b_dim = DIM;\n";
const char* kWaText = "const bool m17b_wa = f_wall_adjacent(celltype);\n";

std::size_t line_starting(const std::vector<std::string>& lines, const std::string& prefix) {
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (trim(lines[i]).rfind(prefix, 0) == 0) return i;
    return lines.size();
}

}

TEST_CASE("DIM: #define DIM <dim> after #define Q, only when a fragment uses the token") {
    const ParsedModule pm(observe_toml("test.dim", ""), {{"frag.clh", kDimText}});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    for (const Lat* lat : {&kD2Q9, &kD3Q19, &kD3Q27})
        for (const char* gen : {"streaming.inplace", "streaming.two_array"}) {
            INFO(lat->module << " " << gen);
            const md::ProgramSource base = md::assemble(reg, config(*lat, gen, md::WallMode::one_step));
            const md::ProgramSource with = md::assemble(reg, config(*lat, gen, md::WallMode::one_step, {"test.dim"}));
            CHECK_FALSE(has(base.text, "#define DIM"));
            CHECK(count_of(with.text, "#define DIM") == 1u);
            const std::vector<std::string> lines = split_lines(with.text);
            const std::size_t q = find_line(lines, "#define Q " + std::to_string(lat->q));
            const std::size_t d = find_line(lines, "#define DIM " + std::to_string(lat->dim));
            REQUIRE(q < lines.size());
            REQUIRE_MESSAGE(d < lines.size(), "no line '#define DIM " << lat->dim << "'");
            CHECK(d > q);
        }
}

TEST_CASE("DIM: the token, not a substring; not for a module that is not enabled") {
    const ParsedModule longer(observe_toml("test.dims", ""), {{"frag.clh", "const int DIMS = 1;\nconst int m17b_xDIM = DIMS;\n"}});
    const ParsedModule used(observe_toml("test.dim", ""), {{"frag.clh", kDimText}});
    const md::ModuleRegistry reg = registry_with({&longer.module, &used.module});
    CHECK_FALSE(has(md::assemble(reg, config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"test.dims"})).text, "#define DIM"));
    CHECK_FALSE(has(md::assemble(reg, config(kD3Q19, "streaming.inplace", md::WallMode::one_step)).text, "#define DIM"));
}

TEST_CASE("wall_adjacent helper: the bit for streaming.inplace, true for streaming.two_array, after the predicates, only when used") {
    const ParsedModule pm(observe_toml("test.wa", "\"celltype\""), {{"frag.clh", kWaText}});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    const std::string bit = "#define f_wall_adjacent(ct) CELL_HAS(ct, wall_adjacent)";
    const std::string always = "#define f_wall_adjacent(ct) ((void)(ct), true)";
    for (const Lat* lat : {&kD2Q9, &kD3Q19})
        for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit})
            for (const char* gen : {"streaming.inplace", "streaming.two_array"}) {
                INFO(lat->module << " " << gen << " " << wall_name(wall));
                const bool inplace = std::string(gen) == "streaming.inplace";
                const md::ProgramSource base = md::assemble(reg, config(*lat, gen, wall));
                const md::ProgramSource with = md::assemble(reg, config(*lat, gen, wall, {"test.wa"}));
                CHECK_FALSE(has(base.text, "f_wall_adjacent"));
                CHECK(count_of(with.text, "#define f_wall_adjacent(") == 1u);
                const std::vector<std::string> lines = split_lines(with.text);
                const std::size_t at = find_line(lines, inplace ? bit : always);
                REQUIRE_MESSAGE(at < lines.size(), "no line '" << (inplace ? bit : always) << "'");
                CHECK(find_line(lines, inplace ? always : bit) == lines.size());
                const std::size_t pred = line_starting(lines, "static inline bool f_is_updated(");
                REQUIRE(pred < lines.size());
                CHECK(at > pred);
            }
}
