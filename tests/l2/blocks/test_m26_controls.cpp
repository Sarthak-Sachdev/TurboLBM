#include <ostream>

#include <doctest/doctest.h>

#include <cstdio>
#include <vector>

#include "blocks_rig.hpp"

using namespace turbolbm_m26;

namespace {

constexpr md::WallMode kModes[2] = {md::WallMode::one_step, md::WallMode::implicit};

Case row1_setting(md::WallMode mode) {
    Case c;
    c.lattice = "d2q9";
    c.global = {12, 10, 1};
    c.cuts = {std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{6}, {}};
    c.mode = mode;
    c.layer_pct = 30;
    c.seed = 201;
    return c;
}

Case conversion_setting() {
    Case c;
    c.lattice = "d2q9";
    c.global = {12, 10, 1};
    c.cuts = {std::vector<std::uint32_t>{5}, std::vector<std::uint32_t>{6}, {}};
    c.mode = md::WallMode::one_step;
    c.seed = 108;
    c.layer_pct = 45;
    c.edge_pct = 55;
    return c;
}

}

TEST_CASE("control (i): population exchange restricted to face neighbours differs from the single block on D2Q9 2 x 2, both wall modes") {
    const std::vector<std::uint64_t> times = {0, 1, 2, 40};
    for (const md::WallMode mode : kModes) {
        const Case c = row1_setting(mode);
        INFO(c.label());
        CHECK(total_diff(c, times, {}) == 0);
        Faults f;
        f.exchange = sm::ExchangeFault::faces_only;
        const std::size_t diff = total_diff(c, times, f);
        std::printf("[m26 control i] %s: %zu differing values with faces_only\n", c.label().c_str(), diff);
        CHECK(diff > 0);
    }
}

TEST_CASE("control (ii): re-filing over the owned cells only differs from the single block (D2Q9 2 x 2, one_step, conversions on the cut layers)") {
    const Case c = conversion_setting();
    INFO(c.label());
    CHECK(run_conversions(c, {}, false) == 0);
    Faults f;
    f.geometry = sm::GeometryFault::refile_owned_only;
    const std::size_t diff = run_conversions(c, f, false);
    std::printf("[m26 control ii] %s: %zu differing values with refile_owned_only\n", c.label().c_str(), diff);
    CHECK(diff > 0);
}

TEST_CASE("control (iii): no exchange of the prepared moments differs from the single block at t = 0 (row 9 setting, both wall modes)") {
    for (const md::WallMode mode : kModes) {
        const Case c = init_case({24, 20, 1}, mode, 133);
        INFO(c.label());
        CHECK(total_diff(c, {0}, {}) == 0);
        Faults f;
        f.exchange = sm::ExchangeFault::no_prepared_moments;
        const std::size_t diff = total_diff(c, {0}, f);
        std::printf("[m26 control iii] %s: %zu differing values with no_prepared_moments\n", c.label().c_str(), diff);
        CHECK(diff > 0);
    }
}

TEST_CASE("control (iv): implicit initialisation without the second-generation write (no_second_generation) differs from the single block") {
    const Case c = row1_setting(md::WallMode::implicit);
    INFO(c.label());
    Faults f;
    f.exchange = sm::ExchangeFault::no_second_generation;
    const std::size_t diff = total_diff(c, {0, 1, 2, 40}, f);
    std::printf("[m26 control iv] %s: %zu differing values with no_second_generation\n", c.label().c_str(), diff);
    CHECK(diff > 0);
}
