#include <doctest/doctest.h>

#include "bodies_front_rig.hpp"

namespace {

using namespace m311b;

Scenario slit_scenario(std::vector<std::uint8_t>& stat) {
    Scenario s;
    s.name = "rod in a closed slit";
    s.shape = {48, 16, 1};
    s.spec = box({9.57, 7.6, -1.0}, {13.43, 8.4, 1.0});
    s.declared = [](double x, double y) { return x >= 9.57 && x <= 13.43 && y >= 7.6 && y <= 8.4; };
    s.motion.times = {0.0, 100.0};
    s.motion.position = {{0.0, 0.0, 0.0}, {15.0, 0.0, 0.0}};
    s.motion.point = {11.5, 8.0, 0.0};
    stat.assign(cells_of(s.shape), 0);
    for (std::uint32_t x = 9; x <= 30; ++x) {
        stat[lin(s.shape, x, 7, 0)] = 1;
        stat[lin(s.shape, x, 9, 0)] = 1;
    }
    stat[lin(s.shape, 9, 8, 0)] = 1;
    return s;
}

ol::Simulation make_slit(const Scenario& sc, const fs::path& out) {
    ol::Simulation sim(opts_b(sc.shape, {1, 1, 1}, "D2Q9", 0.1));
    sim.geometry_add(box({8.6, 6.6, -1.0}, {30.4, 7.4, 1.0}), "wall");
    sim.geometry_add(box({8.6, 8.6, -1.0}, {30.4, 9.4, 1.0}), "wall");
    sim.geometry_add(box({8.6, 7.6, -1.0}, {9.4, 8.4, 1.0}), "wall");
    sim.geometry_add_moving(sc.spec, sc.motion.to_api());
    sim.output_fields(out.string(), {"rho"}, 1000000);
    return sim;
}

struct EmptyCount {
    std::size_t total = 0, events = 0, revoxelisations = 0;
};
EmptyCount expected_empty(const Scenario& sc, const std::vector<std::uint8_t>& stat, std::uint64_t steps) {
    HandFront front(sc);
    const turbolbm::Lattice& lat = turbolbm::lattice("d2q9");
    const Codes codes{0, 1, 4};
    EmptyCount e;
    for (std::uint64_t t = 1; t <= steps; ++t) {
        const std::vector<std::uint8_t> before = front.mask();
        Conversion cv;
        if (!front.update(t, cv, codes)) continue;
        const std::vector<std::uint8_t>& after = front.mask();
        std::size_t here = 0;
        for (std::size_t j = 0; j < cv.unc.size(); ++j) {
            const std::size_t n = static_cast<std::size_t>(cv.cells[cv.unc[j]]);
            bool any = false;
            for (int k = 1; k < lat.q; ++k) {
                const std::size_t m = neighbour_of(front.grid(), lat, n, k);
                if (before[m] == 0 && after[m] == 0 && stat[m] == 0) any = true;
            }
            here += any ? 0u : 1u;
        }
        ++e.revoxelisations;
        e.total += here;
        e.events += here > 0 ? 1u : 0u;
    }
    return e;
}

std::size_t log_entries_about_empty(ol::Simulation& sim) {
    std::size_t n = 0;
    for (const std::string& w : sim.warnings()) n += (has(w, "empty") || has(w, "Empty")) ? 1u : 0u;
    return n;
}

}

TEST_CASE("empty Q(c) is counted, written to the run log once per re-voxelisation that has one, and to [run] empty_activation_count") {
    std::vector<std::uint8_t> stat;
    const Scenario sc = slit_scenario(stat);
    constexpr std::uint64_t kSteps = 12;
    const EmptyCount want = expected_empty(sc, stat, kSteps);
    REQUIRE_MESSAGE(want.total >= 1, "the slit case has no empty Q(c): the case is vacuous");
    REQUIRE(want.revoxelisations >= 2);
    const fs::path d = out_dir("m311b_empty_q");
    ol::Simulation sim = make_slit(sc, d);
    sim.run(kSteps);
    CHECK_MESSAGE(log_entries_about_empty(sim) == want.events, "run log entries about empty activations: " << log_entries_about_empty(sim) << ", expected " << want.events << " (one per re-voxelisation that adds to the count)");
    const toml::table m = read_toml(d / "run_manifest.toml");
    CHECK_MESSAGE(int_of(m, "run.empty_activation_count", -1) == static_cast<std::int64_t>(want.total), "[run] empty_activation_count = " << int_of(m, "run.empty_activation_count", -1) << ", expected " << want.total);
    CHECK(str_of(m, "run.status") == "completed");
}

TEST_CASE("a run without empty Q(c) writes empty_activation_count = 0 and no log entry") {
    const Scenario sc = disc_scenario();
    const fs::path d = out_dir("m311b_empty_q_none");
    ol::Simulation sim(opts_b(sc.shape, {1, 1, 1}, "D2Q9", 0.1));
    sim.geometry_add_moving(sc.spec, sc.motion.to_api());
    sim.output_fields(d.string(), {"rho"}, 1000000);
    sim.run(40);
    CHECK(log_entries_about_empty(sim) == 0);
    const toml::table m = read_toml(d / "run_manifest.toml");
    CHECK_MESSAGE(int_of(m, "run.empty_activation_count", -1) == 0, "[run] empty_activation_count = " << int_of(m, "run.empty_activation_count", -1));
}

TEST_CASE("the periodic flags come from the declared faces (walls or moving walls on x: no minimum image; periodic x: minimum image)") {
    const std::array<std::uint32_t, 3> shape{24, 20, 1};
    MotionModel mm;
    mm.times = {0.0, 1000.0};
    mm.position = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    mm.angle = {0.0, 1.0};
    mm.point = {2.0, 10.0, 0.0};
    struct Variant {
        const char* name;
        std::optional<ol::FaceCondition> face;
        double expect_uy_at_21;
    };
    const std::vector<Variant> variants = {{"walls on x", fc_wall(), 0.001 * 19.0},
                                           {"moving walls (velocity 0) on x", fc_vel("MovingWall", {0.0, 0.0, 0.0}), 0.001 * 19.0},
                                           {"periodic x (control: the minimum image applies)", std::nullopt, 0.001 * (19.0 - 24.0)}};
    for (const Variant& v : variants) {
        INFO(v.name);
        ol::Simulation sim(opts_b(shape, {1, 1, 1}, "D2Q9", 0.1));
        if (v.face) {
            sim.boundary("x-", *v.face);
            sim.boundary("x+", *v.face);
        }
        sim.geometry_add_moving(box({2.7, 8.7, -1.0}, {21.3, 11.3, 1.0}), mm.to_api());
        sim.run(2);
        const std::vector<float> u = floats(sim.field_host("u").bytes);
        const std::size_t N = cells_of(shape);
        REQUIRE(u.size() == 2 * N);
        for (std::uint32_t y = 9; y <= 11; ++y) {
            const std::size_t n = lin(shape, 21, y, 0);
            const double want_x = -0.001 * (static_cast<double>(y) - 10.0);
            CHECK_MESSAGE(std::fabs(static_cast<double>(u[n]) - want_x) < 1e-6, "u_x at (21, " << y << ") = " << u[n] << ", expected " << want_x);
            CHECK_MESSAGE(std::fabs(static_cast<double>(u[N + n]) - v.expect_uy_at_21) < 1e-6, "u_y at (21, " << y << ") = " << u[N + n] << ", expected " << v.expect_uy_at_21);
        }
    }
}
