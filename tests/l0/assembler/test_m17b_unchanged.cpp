#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include "../../common/service_kernels_cut.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "m17b_support.hpp"

using namespace turbolbm_m17b;

namespace {

struct Case {
    const Lat* lat;
    const char* streaming;
    md::WallMode wall;
    std::uint64_t hash;
};

const std::vector<Case>& cases() {
    static const std::vector<Case> c = {
        {&kD2Q9, "streaming.inplace", md::WallMode::one_step, 7360406082305454655ull},
        {&kD2Q9, "streaming.inplace", md::WallMode::implicit, 4933204518000210065ull},
        {&kD3Q19, "streaming.inplace", md::WallMode::one_step, 11835967373440111038ull},
        {&kD3Q19, "streaming.inplace", md::WallMode::implicit, 17207566485834408424ull},
        {&kD3Q27, "streaming.inplace", md::WallMode::one_step, 11454617546026137949ull},
        {&kD3Q27, "streaming.inplace", md::WallMode::implicit, 15213360384435788427ull},
        {&kD2Q9, "streaming.two_array", md::WallMode::one_step, 15827358001072096190ull},
        {&kD2Q9, "streaming.two_array", md::WallMode::implicit, 3652134152702142429ull},
        {&kD3Q19, "streaming.two_array", md::WallMode::one_step, 16383168899437085043ull},
        {&kD3Q19, "streaming.two_array", md::WallMode::implicit, 18261519293557482553ull},
        {&kD3Q27, "streaming.two_array", md::WallMode::one_step, 3371627829525469333ull},
        {&kD3Q27, "streaming.two_array", md::WallMode::implicit, 5780592207597115333ull},
    };
    return c;
}

}

TEST_CASE("programs without nb, DIM, wall_adjacent, a prescribed writer or one_step:<s> keep their text: 12 FNV-1a 64 hashes") {
    const md::ModuleRegistry reg = registry_with();
    for (const Case& c : cases()) {
        INFO(c.lat->module << " " << c.streaming << " " << wall_name(c.wall));
        const std::string text = md::assemble(reg, config(*c.lat, c.streaming, c.wall)).text;
        CHECK(turbolbm_test::has_view_outgoing(text));
        CHECK(fnv1a64(turbolbm_test::before_service_kernels(text)) == c.hash);
    }
}

TEST_CASE("the preparation marker line exists once with force.uniform and not without") {
    const md::ModuleRegistry reg = registry_with();
    const std::string marker = "/* ==== kernel prepare_f ==== */";
    for (const Case& c : cases()) {
        INFO(c.lat->module << " " << c.streaming << " " << wall_name(c.wall));
        const std::string text = md::assemble(reg, config(*c.lat, c.streaming, c.wall)).text;
        CHECK(count_of(text, marker) == 1);
        CHECK(turbolbm_test::before_service_kernels(text).size() < text.size());
        md::ModelConfig no_force = config(*c.lat, c.streaming, c.wall);
        no_force.modules.erase(std::find(no_force.modules.begin(), no_force.modules.end(), "force.uniform"));
        const std::string plain = md::assemble(reg, no_force).text;
        CHECK(plain.find(marker) == std::string::npos);
    }
}
