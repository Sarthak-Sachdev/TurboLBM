#include <doctest/doctest.h>

#include <algorithm>
#include <stdexcept>

#include "bodies_multi_rig.hpp"

namespace {

using namespace m311b;

ol::Motion callable_motion(const std::string& pos_name, const std::string& angle_name = "") {
    ol::Motion m = osc_scenario(true).motion.to_api();
    m.position_name = pos_name;
    if (!angle_name.empty()) {
        m.angle_fn = [](double t) { return 0.001 * t; };
        m.angle_name = angle_name;
    }
    return m;
}

void compare_series(const std::vector<Snap>& ref, const std::vector<Snap>& got, const std::string& what) {
    REQUIRE(ref.size() == got.size());
    for (std::size_t i = 0; i < ref.size(); ++i) compare_snaps(ref[i], got[i], what);
}

[[maybe_unused]] std::size_t body_cells(const ol::FieldArray& ct) {
    std::size_t n = 0;
    for (const std::uint8_t b : nonzero_mask(ct.bytes, ct.bytes.size() / 4)) n += b;
    return n;
}
std::size_t body_cells_at_finalise(const Scenario& sc, const Part& blocks = {1, 1, 1}) {
    ol::Simulation sim = make_sim(sc, blocks);
    sim.finalize();
    const ol::FieldArray ct = sim.field_host("celltype");
    const std::size_t cells = cells_of(sc.shape);
    std::size_t n = 0;
    for (const std::uint8_t b : nonzero_mask(ct.bytes, cells)) n += b;
    return n;
}

}

TEST_CASE("a callable name is unique over bodies and roles; the second declaration with the same name is InvalidArgument naming its requirement code") {
    const Scenario sc = osc_scenario(true);
    const auto declare = [&](const std::vector<ol::Motion>& motions) {
        ol::Simulation sim(opts_b({48, 40, 1}, {1, 1, 1}, "D2Q9", 0.1));
        for (std::size_t k = 0; k < motions.size(); ++k) {
            const double cy = 8.0 + 14.0 * static_cast<double>(k);
            sim.geometry_add_moving(sphere({24.0, cy, 0.0}, 3.3), motions[k]);
        }
        sim.finalize();
    };
    const auto refused = [&](const std::vector<ol::Motion>& motions, const char* what) {
        const Thrown t = catch_error([&] { declare(motions); });
        CHECK_MESSAGE(t.thrown, what << ": accepted");
        CHECK_MESSAGE(t.kind == turbolbm::ErrorKind::InvalidArgument, what << ": kind " << static_cast<int>(t.kind));
        CHECK_MESSAGE(has(t.message, "IO-19"), what << ": " << t.message);
    };
    refused({callable_motion("same"), callable_motion("same")}, "two bodies, the same position name");
    refused({callable_motion("<lambda>"), callable_motion("<lambda>")}, "two bodies, the name <lambda>");
    refused({callable_motion("same", "same")}, "a position and an angle callable of one body with one name");
    CHECK_MESSAGE(!catch_error([&] { declare({callable_motion("only_one")}); }).thrown, "a single callable must stay legal");
    CHECK_MESSAGE(!catch_error([&] { declare({callable_motion("first"), callable_motion("second", "third")}); }).thrown, "distinct names must stay legal");
    (void)sc;
}

TEST_CASE("a disc centred on a periodic face has all its cells at step 0 and runs bit for bit like the hand-driven driver (1 block and 2 x 1)") {
    const Scenario seam = disc_at_scenario("disc on the seam", 0.0, 16.0, 4.2, 0.0), mid = disc_at_scenario("disc in the middle", 24.0, 16.0, 4.2, 0.0);
    const std::size_t a = body_cells_at_finalise(seam), b = body_cells_at_finalise(mid);
    CHECK_MESSAGE(b > 20, "the disc in the middle has " << b << " cells");
    CHECK_MESSAGE(a == b, "the disc on the seam has " << a << " cells at step 0, the same disc in the middle " << b);
    const std::vector<std::uint64_t> at = read_times(seam, 20, 60);
    const MultiOut hand = run_hand_multi({seam}, at);
    compare_series(hand.snaps, run_api(seam, {1, 1, 1}, at), "seam disc, 1 block");
    compare_series(hand.snaps, run_api(seam, {2, 1, 1}, at), "seam disc, 2 x 1 blocks (the seam is a block boundary)");
    CHECK(hand.moves >= 5);
}

TEST_CASE("(a): the force series of a moving body equals the hand-driven driver bit for bit, the torque is about R(t) = the driver's torque about R0 shifted in double") {
    const Scenario sc = bar_at_scenario("bar translating and turning", 24.0, 1.8, 1.8, 0.6);
    const std::vector<std::uint64_t> at = read_times(sc, 20, 60);
    const MultiOut hand = run_hand_multi({sc}, at, 10);
    REQUIRE_MESSAGE(hand.rows.size() >= 5, "the hand rig took " << hand.rows.size() << " force samples");
    ol::Simulation sim = make_multi_sim({sc}, {1, 1, 1}, true);
    const ol::Body body{1};
    sim.diagnostic_force("f", body, 10);
    std::uint64_t t = 0;
    for (const std::uint64_t a : at) {
        sim.run(a - t);
        t = a;
    }
    const std::vector<std::array<double, 7>> rows = sim.diagnostic_values("f");
    REQUIRE(rows.size() == hand.rows.size());
    double peak_shift = 0.0, worst = 0.0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        INFO("row " << i << ", step " << hand.rows[i].step);
        CHECK(bits(rows[i][0]) == bits(static_cast<double>(hand.rows[i].step)));
        const std::array<double, 3> want = shifted_torque(sc, hand.R0, hand.rows[i]);
        for (std::size_t a = 0; a < 3; ++a) {
            CHECK_MESSAGE(bits(rows[i][1 + a]) == bits(hand.rows[i].force[a]), "force component " << a << ": " << rows[i][1 + a] << " against " << hand.rows[i].force[a]);
            const double shift = want[a] - hand.rows[i].torque[a];
            const double scale = std::max({std::fabs(hand.rows[i].torque[a]), std::fabs(shift), 1e-30});
            const double rel = std::fabs(rows[i][4 + a] - want[a]) / scale;
            worst = std::max(worst, rel);
            peak_shift = std::max(peak_shift, std::fabs(shift));
            CHECK_MESSAGE(rel <= 1e-6, "torque component " << a << ": " << rows[i][4 + a] << " against " << want[a] << " (relative to the largest term " << rel << ")");
        }
    }
    MESSAGE("worst torque difference relative to the largest term: " << worst);
    CHECK_MESSAGE(peak_shift > 1e-8, "the shift term is zero everywhere: the torque case is vacuous");
    const ol::Simulation::ForceValue v = sim.forces(body);
    CHECK(v.step == at.back());
    CHECK(v.step == hand.last.step);
    CHECK(v.links == hand.last.links);
    const std::array<double, 3> want = shifted_torque(sc, hand.R0, hand.last);
    for (std::size_t a = 0; a < 3; ++a) {
        CHECK(bits(v.force[a]) == bits(hand.last.force[a]));
        const double scale = std::max({std::fabs(hand.last.torque[a]), std::fabs(want[a] - hand.last.torque[a]), 1e-30});
        CHECK_MESSAGE(std::fabs(v.torque[a] - want[a]) / scale <= 1e-6, "on request, torque component " << a << ": " << v.torque[a] << " against " << want[a]);
    }
}

TEST_CASE("(b): translation invariance in a periodic box, the body that crosses the periodic face gives the same force and torque histories (2e-5 of the peak)") {
    const Scenario a = bar_at_scenario("bar at x0", 14.0, 7.2, 1.5, 0.6), b = bar_at_scenario("bar at x0 + L/2", 38.0, 7.2, 1.5, 0.6);
    const auto history = [&](const Scenario& sc) {
        ol::Simulation sim = make_multi_sim({sc}, {1, 1, 1}, true);
        sim.diagnostic_force("f", ol::Body{1}, 5);
        sim.run(60);
        return sim.diagnostic_values("f");
    };
    const auto ha = history(a), hb = history(b);
    REQUIRE(ha.size() == hb.size());
    REQUIRE(ha.size() >= 10);
    double worst = 0.0;
    for (std::size_t q = 1; q < 7; ++q) {
        double peak = 0.0, diff = 0.0;
        for (std::size_t i = 0; i < ha.size(); ++i) {
            peak = std::max(peak, std::fabs(ha[i][q]));
            diff = std::max(diff, std::fabs(ha[i][q] - hb[i][q]));
        }
        if (peak < 1e-12) continue;
        worst = std::max(worst, diff / peak);
        CHECK_MESSAGE(diff / peak <= 2e-5, "column " << q << " (1 to 3 force, 4 to 6 torque): largest difference " << diff << " is " << diff / peak << " of the peak " << peak);
    }
    MESSAGE("largest difference of the two histories relative to the peak: " << worst);
    double fpeak = 0.0;
    for (const auto& r : ha) fpeak = std::max({fpeak, std::fabs(r[1]), std::fabs(r[2])});
    CHECK(fpeak > 1e-6);
}

TEST_CASE("r_max is measured from P + X(0) and includes half a cell diagonal (the bar starts displaced by 6 cells)") {
    const auto outcome = [&](double w, std::uint64_t steps) {
        Scenario sc = bar_scenario();
        sc.motion.times = {0.0, 20.0};
        sc.motion.position = {{6.0, 0.0, 0.0}, {6.0, 0.0, 0.0}};
        sc.motion.angle = {0.0, 20.0 * w};
        ol::Simulation sim = make_sim(sc);
        struct R {
            Thrown err;
            std::size_t warnings = 0;
        } r;
        r.err = catch_error([&] { sim.run(steps); });
        for (const std::string& m : sim.warnings()) r.warnings += has(m, "IO-6") ? 1u : 0u;
        return r;
    };
    const auto above = outcome(0.1295, 1);
    REQUIRE_MESSAGE(above.err.thrown, "a tip speed of 0.752 cell per step was accepted");
    CHECK(above.err.kind == turbolbm::ErrorKind::Numerical);
    CHECK_MESSAGE(has(above.err.message, "IO-6"), above.err.message);
    const auto below = outcome(0.0340, 1);
    CHECK_MESSAGE(!below.err.thrown, below.err.message);
    CHECK_MESSAGE(below.warnings == 0, "a tip speed of 0.197 cell per step gave " << below.warnings << " IO-6 warnings");
    const auto warn = outcome(0.0345, 1);
    CHECK_MESSAGE(!warn.err.thrown, warn.err.message);
    CHECK_MESSAGE(warn.warnings == 1, "a tip speed of 0.2003 cell per step gave " << warn.warnings << " IO-6 warnings");
}

TEST_CASE("two moving bodies closer than 2 cells (Chebyshev, periodic images included) are refused at finalisation, 3 cells apart are accepted") {
    const auto finalise = [&](const Scenario& a, const Scenario& b) {
        ol::Simulation sim(opts_b(a.shape, {1, 1, 1}, "D2Q9", 0.1));
        sim.geometry_add_moving(a.spec, a.motion.to_api());
        sim.geometry_add_moving(b.spec, b.motion.to_api());
        sim.finalize();
    };
    const auto refused = [&](const Scenario& a, const Scenario& b, const char* what) {
        const Thrown t = catch_error([&] { finalise(a, b); });
        CHECK_MESSAGE(t.thrown, what << ": accepted");
        CHECK_MESSAGE(t.kind == turbolbm::ErrorKind::InvalidArgument, what << ": kind " << static_cast<int>(t.kind));
        CHECK_MESSAGE(has(t.message, "IO-6"), what << ": " << t.message);
    };
    const Scenario A = disc_at_scenario("A", 14.0, 12.0, 0.0, 0.0);
    refused(A, disc_at_scenario("B adjacent", 21.0, 12.0, 0.0, 0.0), "distance 1");
    CHECK_MESSAGE(!catch_error([&] { finalise(A, disc_at_scenario("B 2", 22.0, 12.0, 0.0, 0.0)); }).thrown, "distance 2 is allowed (one cell between)");
    CHECK_MESSAGE(!catch_error([&] { finalise(A, disc_at_scenario("B 3", 23.0, 12.0, 0.0, 0.0)); }).thrown, "distance 3 is allowed");
    refused(disc_at_scenario("A seam", 1.0, 12.0, 0.0, 0.0), disc_at_scenario("B before the seam", 42.0, 12.0, 0.0, 0.0), "distance 1 through the periodic face");
}

TEST_CASE("two bodies that approach each other are refused with a Numerical error naming its requirement code and the step at the re-voxelisation that brings them closer than 2 cells") {
    ol::Simulation sim(opts_b({48, 24, 1}, {1, 1, 1}, "D2Q9", 0.1));
    const Scenario a = disc_at_scenario("A", 14.0, 12.0, 7.2, 0.0), b = disc_at_scenario("B", 26.0, 12.0, -7.2, 0.0);
    sim.geometry_add_moving(a.spec, a.motion.to_api());
    sim.geometry_add_moving(b.spec, b.motion.to_api());
    const Thrown t = catch_error([&] { sim.run(60); });
    REQUIRE_MESSAGE(t.thrown, "the bodies came closer than 2 cells");
    CHECK(t.kind == turbolbm::ErrorKind::Numerical);
    CHECK_MESSAGE(has(t.message, "IO-6"), t.message);
    CHECK_MESSAGE(has(t.message, "step"), t.message);
    CHECK_MESSAGE(sim.time() < 40, "refused only at step " << sim.time());
}

TEST_CASE("two bodies 3 cells apart that re-voxelise at the same step equal the hand-driven sequence") {
    const std::vector<Scenario> scs = {disc_at_scenario("A", 16.0, 10.0, 4.2, 0.0), disc_at_scenario("B", 16.0, 19.0, 4.2, 0.0)};
    const std::vector<std::uint64_t> at = read_times_multi(scs, 20, 60);
    const MultiOut hand = run_hand_multi(scs, at);
    CHECK_MESSAGE(hand.moves >= 8, "only " << hand.moves << " moves in the hand sequence");
    compare_series(hand.snaps, run_api_multi(scs, {1, 1, 1}, at), "two discs, 1 block");
}

TEST_CASE("a callable that throws inside a run propagates as it is, and the force rows sampled before the failing chunk are still returned") {
    Scenario sc = disc_scenario();
    sc.motion.times.clear();
    sc.motion.position.clear();
    sc.motion.position_fn = [](double t) -> std::array<double, 3> {
        if (t >= 30.0) throw std::runtime_error("boom in the callable");
        return {0.07 * t, 0.0, 0.0};
    };
    sc.motion.position_name = "raiser";
    ol::Simulation sim = make_multi_sim({sc}, {1, 1, 1}, true);
    sim.diagnostic_force("f", ol::Body{1}, 5, 1000);
    bool plain = false;
    std::string what;
    try {
        sim.run(60);
    } catch (const turbolbm::Error& e) {
        what = std::string("turbolbm::Error: ") + e.what();
    } catch (const std::runtime_error& e) {
        plain = true;
        what = e.what();
    }
    CHECK_MESSAGE(plain, "the exception of the callable was wrapped or replaced: " << what);
    CHECK(what == "boom in the callable");
    const std::vector<std::array<double, 7>> rows = sim.diagnostic_values("f");
    CHECK_MESSAGE(rows.size() >= 4, "only " << rows.size() << " force rows survived (samples at 5, 10, 15, 20, 25 were taken before the failing chunk)");
    for (const auto& r : rows) CHECK(r[0] <= 29.0);
}

TEST_CASE("the manifest has [run] body_moves (the count of re-voxelisations that changed cells) and body_move_seconds") {
    for (const Scenario& sc : {disc_scenario(), bar_scenario()}) {
        INFO(sc.name);
        const fs::path d = out_dir("m311b_body_moves");
        ol::Simulation sim = make_sim(sc);
        sim.output_fields(d.string(), {"rho"}, 1000000);
        sim.run(40);
        const toml::table m = read_toml(d / "run_manifest.toml");
        REQUIRE_MESSAGE(m.at_path("run.body_moves").is_integer(), "[run] body_moves is missing or not an integer");
        REQUIRE_MESSAGE(m.at_path("run.body_move_seconds").is_number(), "[run] body_move_seconds is missing or not a number");
        CHECK(int_of(m, "run.body_moves", -1) == static_cast<std::int64_t>(revox_steps(sc, 40).size()));
        CHECK(m.at_path("run.body_move_seconds").value_or(-1.0) >= 0.0);
    }
}

TEST_CASE("the torque about R(t) of a body that crosses 0.8 of a periodic box is right all the way; a fixed start point is wrong beyond half a box") {
    Scenario sc = bar_at_scenario("bar crossing 0.8 box", 24.0, 38.4, 2.0, 0.78);
    sc.motion.times = {0.0, 256.0};
    constexpr std::uint64_t kTotal = 260;
    const MultiOut near_pt = run_hand_multi({sc}, {kTotal}, 10, true);
    const MultiOut fixed_pt = run_hand_multi({sc}, {kTotal}, 10, false);
    REQUIRE(near_pt.rows.size() == kTotal / 10);
    ol::Simulation sim = make_multi_sim({sc}, {1, 1, 1}, true);
    sim.diagnostic_force("f", ol::Body{1}, 10);
    sim.run(kTotal);
    const std::vector<std::array<double, 7>> rows = sim.diagnostic_values("f");
    REQUIRE(rows.size() == near_pt.rows.size());
    double worst = 0.0, peak_t = 0.0, worst_fixed = 0.0, max_x = 0.0;
    std::size_t far_rows = 0, fixed_wrong = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const sm::ForceResult& r = near_pt.rows[i];
        std::array<double, 3> want{};
        {
            const std::array<double, 3> d{near_pt.Rk[i][0] - near_pt.Rw[i][0], near_pt.Rk[i][1] - near_pt.Rw[i][1], near_pt.Rk[i][2] - near_pt.Rw[i][2]};
            want = {r.torque[0] + (d[1] * r.force[2] - d[2] * r.force[1]), r.torque[1] + (d[2] * r.force[0] - d[0] * r.force[2]), r.torque[2] + (d[0] * r.force[1] - d[1] * r.force[0])};
        }
        const std::array<double, 3> bad = shifted_torque(sc, fixed_pt.R0, fixed_pt.rows[i]);
        const double x = std::fabs(sc.motion.X(static_cast<double>(r.step - 1))[0]);
        max_x = std::max(max_x, x);
        INFO("row " << i << ", step " << r.step << ", travelled " << x << " cells");
        for (std::size_t a = 0; a < 3; ++a) {
            CHECK(bits(rows[i][1 + a]) == bits(r.force[a]));
            const double shift = want[a] - r.torque[a];
            const double scale = std::max({std::fabs(r.torque[a]), std::fabs(shift), 1e-30});
            const double rel = std::fabs(rows[i][4 + a] - want[a]) / scale;
            worst = std::max(worst, rel);
            peak_t = std::max(peak_t, std::fabs(want[a]));
            CHECK_MESSAGE(rel <= 1e-6, "torque component " << a << ": API " << rows[i][4 + a] << " against the hand rig " << want[a] << " (relative to the largest term " << rel << ")");
            if (x > 24.0) {
                worst_fixed = std::max(worst_fixed, std::fabs(bad[a] - want[a]));
                fixed_wrong += std::fabs(bad[a] - want[a]) > 1e-3 * std::max(peak_t, 1e-30) ? 1u : 0u;
            }
        }
        far_rows += x > 24.0 ? 1u : 0u;
    }
    MESSAGE("worst torque difference relative to the largest term: " << worst << "; the fixed start point is off by up to " << worst_fixed << " beyond half a box (peak torque " << peak_t << ")");
    CHECK_MESSAGE(max_x > 0.75 * 48.0, "the body travelled only " << max_x << " cells");
    CHECK(far_rows >= 5);
    CHECK_MESSAGE(fixed_wrong >= 1, "the fixed start point gives the same torque as the right one beyond half a box: the control cannot fail");
}
