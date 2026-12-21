#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <vector>

#include "base/error.hpp"
#include "blocks/blocks_rig.hpp"

using namespace turbolbm_m24;

namespace {

Case conversion_case(md::WallMode mode) {
    Case c;
    c.lattice = "d2q9";
    c.global = {13, 11, 1};
    c.cuts = {std::vector<std::uint32_t>{7}, std::vector<std::uint32_t>{5}, {}};
    c.mode = mode;
    c.seed = 31;
    return c;
}

std::vector<std::uint64_t> pick(const Pair& p, std::uint8_t want, unsigned period, const std::vector<std::uint64_t>& skip) {
    std::vector<std::uint64_t> all, out;
    for (std::uint32_t z = 0; z < p.c.global[2]; ++z)
        for (std::uint32_t y = 0; y < p.c.global[1]; ++y)
            for (std::uint32_t x = 0; x < p.c.global[0]; ++x) {
                const std::size_t n = p.c.index(x, y, z);
                if (p.g.wall[n] == want && p.c.in_cut_layer(x, y, z) && !std::binary_search(skip.begin(), skip.end(), n)) all.push_back(n);
            }
    for (std::size_t i = 0; i < all.size(); i += period) out.push_back(all[i]);
    return out;
}

std::size_t run_conversions(const Case& c, const Options& o, bool expect_equal) {
    Pair p(c, o);
    p.start();
    std::size_t total = 0;
    const auto compare = [&](const char* when) {
        const Diffs d = p.diff();
        total += d.total();
        if (expect_equal) {
            INFO(c.label() << ", " << when << ", t = " << p.t);
            CHECK(d.in == 0);
            CHECK(d.out == 0);
            CHECK(d.raw == 0);
        }
    };
    compare("start");
    std::vector<std::uint64_t> to_wall;
    for (int s = 1; s <= 40; ++s) {
        p.advance(1);
        compare("step");
        if (p.t == 12) {
            to_wall = pick(p, 0, 5, {});
            REQUIRE(to_wall.size() > 3);
            std::vector<std::uint8_t> after = p.g.wall;
            for (std::uint64_t n : to_wall) after[n] = 1;
            p.change(after, {});
            compare("after the conversion to wall");
        }
        if (p.t == 30) {
            std::vector<std::uint64_t> to_fluid = pick(p, 1, 3, to_wall);
            REQUIRE(to_fluid.size() > 3);
            to_fluid.insert(to_fluid.end(), to_wall.begin(), to_wall.end());
            std::sort(to_fluid.begin(), to_fluid.end());
            std::vector<std::uint8_t> after = p.g.wall;
            for (std::uint64_t n : to_fluid) after[n] = 0;
            p.change(after, to_fluid);
            compare("after the conversion to fluid");
        }
    }
    return total;
}

}

TEST_CASE("conversions on cut layers: 2 x 2 unequal blocks, both wall modes, equal to the single block at every step") {
    for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO((mode == md::WallMode::one_step ? "one_step" : "implicit"));
        CHECK(run_conversions(conversion_case(mode), Options{}, true) == 0);
    }
}

TEST_CASE("negative control: re-filing over the owned cells only (refile_owned_only) differs from the single block in one_step") {
    Options o;
    o.geometry_fault = sm::GeometryFault::refile_owned_only;
    CHECK(run_conversions(conversion_case(md::WallMode::one_step), o, false) > 0);
}

TEST_CASE("change_cells refuses a cell-type array of the wrong size") {
    const Case c = conversion_case(md::WallMode::one_step);
    Pair p(c);
    p.start();
    const std::vector<std::byte> too_short(7, std::byte{0});
    CHECK_THROWS_AS(p.group->change_cells(too_short, {}), turbolbm::Error);
}
