#include <doctest/doctest.h>

#include "bodies_front_rig.hpp"

namespace {

using namespace m311b;

constexpr std::uint64_t kSteps = 60;

void compare_series(const std::vector<Snap>& ref, const std::vector<Snap>& got, const std::string& what) {
    REQUIRE(ref.size() == got.size());
    for (std::size_t i = 0; i < ref.size(); ++i) compare_snaps(ref[i], got[i], what);
}

std::size_t series_diff(const std::vector<Snap>& ref, const std::vector<Snap>& got) {
    std::size_t d = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) d += compare_snaps(ref[i], got[i], "", false);
    return d;
}

void check_not_vacuous(const Scenario& sc, const std::vector<Snap>& s) {
    REQUIRE(s.size() == 3);
    CHECK(s.front().body != s.back().body);
    const std::size_t nx = sc.shape[0];
    std::size_t left = 0, right = 0, first_cells = 0;
    for (std::size_t n = 0; n < s.back().body.size(); ++n) {
        if (s.back().body[n] == 0) continue;
        (n % nx < 24 ? left : right) += 1;
    }
    for (const std::uint8_t b : s.front().body) first_cells += b;
    CHECK_MESSAGE(left > 0, "no body cell left of the cut x = 24 at the end");
    CHECK_MESSAGE(right > 0, "no body cell right of the cut x = 24 at the end");
    CHECK(first_cells > 10);
    const std::vector<std::uint64_t> rv = revox_steps(sc, kSteps);
    CHECK_MESSAGE(rv.size() >= 8, "the host model re-voxelised only " << rv.size() << " times in " << kSteps << " steps");
}

}

TEST_CASE("front end equals driver: translating disc, one block, three chunks") {
    const Scenario sc = disc_scenario();
    const std::vector<std::uint64_t> at = read_times(sc, 20, kSteps);
    const std::vector<Snap> hand = run_hand(sc, at);
    const std::vector<Snap> api = run_api(sc, {1, 1, 1}, at);
    compare_series(hand, api, sc.name + ", 1 block");
    check_not_vacuous(sc, api);
    const fs::path ref = out_dir("m311b_disc_ref");
    const Snap& last = api.back();
    std::ofstream(ref / ("rho_" + std::to_string(last.step) + ".bin"), std::ios::binary).write(reinterpret_cast<const char*>(last.rho.data()), static_cast<std::streamsize>(last.rho.size()));
    std::ofstream(ref / ("body_" + std::to_string(last.step) + ".bin"), std::ios::binary).write(reinterpret_cast<const char*>(last.body.data()), static_cast<std::streamsize>(last.body.size()));
    std::ofstream(ref / ("u_" + std::to_string(last.step) + ".bin"), std::ios::binary).write(reinterpret_cast<const char*>(last.u.data()), static_cast<std::streamsize>(last.u.size()));
}

TEST_CASE("front end equals driver: rotating and translating bar, one block, three chunks") {
    const Scenario sc = bar_scenario();
    const std::vector<std::uint64_t> at = read_times(sc, 20, kSteps);
    const std::vector<Snap> hand = run_hand(sc, at);
    const std::vector<Snap> api = run_api(sc, {1, 1, 1}, at);
    compare_series(hand, api, sc.name + ", 1 block");
    check_not_vacuous(sc, api);
}

TEST_CASE("front end equals driver on 2 x 1 blocks: the body crosses the cut x = 24") {
    for (const Scenario& sc : {disc_scenario(), bar_scenario()}) {
        INFO(sc.name);
        const std::vector<std::uint64_t> at = read_times(sc, 20, kSteps);
        const std::vector<Snap> hand = run_hand(sc, at);
        const std::vector<Snap> one = run_api(sc, {1, 1, 1}, at);
        const std::vector<Snap> two = run_api(sc, {2, 1, 1}, at);
        compare_series(hand, two, sc.name + ", 2 x 1 blocks against the hand-driven block");
        compare_series(one, two, sc.name + ", 2 x 1 blocks against 1 block");
        check_not_vacuous(sc, two);
    }
}

TEST_CASE("front end equals driver: negative control, the hand sequence with every move one step late differs") {
    for (const Scenario& sc : {disc_scenario(), bar_scenario()}) {
        INFO(sc.name);
        const std::vector<std::uint64_t> at = read_times(sc, 20, kSteps);
        const std::vector<Snap> api = run_api(sc, {1, 1, 1}, at);
        const std::vector<Snap> hand = run_hand(sc, at);
        const std::vector<Snap> late = run_hand(sc, at, true);
        CHECK(series_diff(hand, api) == 0);
        const std::size_t d = series_diff(late, api);
        CHECK_MESSAGE(d > 0, "moving every cell set one step late gives the same fields: the comparison cannot fail");
    }
}
