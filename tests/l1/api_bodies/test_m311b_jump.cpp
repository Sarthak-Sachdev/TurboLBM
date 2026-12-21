#include <doctest/doctest.h>

#include "bodies_front_rig.hpp"

namespace {

using namespace m311b;

Scenario translating(double v, double threshold = 0.25) {
    Scenario s = disc_scenario();
    s.motion.times = {0.0, 20.0};
    s.motion.position = {{0.0, 0.0, 0.0}, {20.0 * v, 0.0, 0.0}};
    s.motion.threshold = threshold;
    return s;
}
Scenario rotating(double w) {
    Scenario s = bar_scenario();
    s.motion.times = {0.0, 20.0};
    s.motion.position = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    s.motion.angle = {0.0, 20.0 * w};
    return s;
}

std::size_t io6_warnings(ol::Simulation& sim) {
    std::size_t n = 0;
    for (const std::string& w : sim.warnings()) n += has(w, "IO-6") ? 1u : 0u;
    return n;
}

struct Outcome {
    Thrown err;
    std::size_t warnings = 0;
    std::uint64_t time = 0;
};
Outcome try_run(const Scenario& sc, std::uint64_t steps, const char* policy = "auto") {
    ol::Options o = opts_b(sc.shape, {1, 1, 1}, "D2Q9", 0.1);
    o.policy = policy;
    ol::Simulation sim(o);
    sim.geometry_add_moving(sc.spec, sc.motion.to_api());
    Outcome r;
    r.err = catch_error([&] { sim.run(steps); });
    r.warnings = io6_warnings(sim);
    r.time = sim.time();
    return r;
}

}

TEST_CASE("jump bound: translation at 0.8 cell per step is a Numerical error at step 0, nothing has run") {
    const Outcome o = try_run(translating(0.8), 10);
    REQUIRE_MESSAGE(o.err.thrown, "0.8 cell per step (above 1 - 0.25) was accepted");
    CHECK(o.err.kind == turbolbm::ErrorKind::Numerical);
    CHECK_MESSAGE(has(o.err.message, "IO-6"), o.err.message);
    CHECK_MESSAGE(has(o.err.message, "step 0"), o.err.message);
    CHECK_MESSAGE(o.time == 0, "the chunk was enqueued before the check: time " << o.time);
}

TEST_CASE("jump bound: 0.7 cell per step (below 0.75) and 0.3 give exactly one warning and no jump error; 0.1 and 0.19 give none") {
    for (const auto& [v, steps] : {std::pair<double, std::uint64_t>{0.7, 1}, std::pair<double, std::uint64_t>{0.3, 2}}) {
        INFO("speed " << v);
        const Outcome o = try_run(translating(v), steps);
        CHECK_MESSAGE(!o.err.thrown, o.err.message);
        CHECK(o.time == steps);
        CHECK(o.warnings == 1);
    }
    for (const double v : {0.1, 0.19}) {
        INFO("speed " << v);
        const Outcome o = try_run(translating(v), 6);
        CHECK_MESSAGE(!o.err.thrown, o.err.message);
        CHECK(o.time == 6);
        CHECK(o.warnings == 0);
    }
}

TEST_CASE("jump bound: the error limit is 1 - threshold (0.6 cell per step: warning only at 0.25, error at 0.5)") {
    const Outcome a = try_run(translating(0.6, 0.25), 1);
    CHECK_MESSAGE(!a.err.thrown, a.err.message);
    CHECK(a.warnings == 1);
    const Outcome b = try_run(translating(0.6, 0.5), 1);
    REQUIRE_MESSAGE(b.err.thrown, "0.6 cell per step above 1 - 0.5 was accepted");
    CHECK(b.err.kind == turbolbm::ErrorKind::Numerical);
    CHECK_MESSAGE(has(b.err.message, "IO-6"), b.err.message);
}

TEST_CASE("jump bound: strict policy makes the warning an error (Configuration)") {
    const Outcome o = try_run(translating(0.3), 6, "strict");
    REQUIRE_MESSAGE(o.err.thrown, "0.3 cell per step under the strict policy ran");
    CHECK(o.err.kind == turbolbm::ErrorKind::Configuration);
    CHECK_MESSAGE(has(o.err.message, "IO-6"), o.err.message);
    const Outcome ok = try_run(translating(0.1), 6, "strict");
    CHECK_MESSAGE(!ok.err.thrown, ok.err.message);
}

TEST_CASE("jump bound counts the rotation: the tip of the bar (r_max 5.1 cells) at 0.2 rad per step is an error, at 0.04 a warning, at 0.03 nothing") {
    const Outcome big = try_run(rotating(0.2), 6);
    REQUIRE_MESSAGE(big.err.thrown, "a tip speed of 1.02 cells per step was accepted");
    CHECK(big.err.kind == turbolbm::ErrorKind::Numerical);
    CHECK_MESSAGE(has(big.err.message, "IO-6"), big.err.message);
    const Outcome mid = try_run(rotating(0.04), 6);
    CHECK_MESSAGE(!mid.err.thrown, mid.err.message);
    CHECK(mid.warnings == 1);
    const Outcome low = try_run(rotating(0.03), 6);
    CHECK_MESSAGE(!low.err.thrown, low.err.message);
    CHECK(low.warnings == 0);
}

TEST_CASE("jump bound is evaluated for a callable motion at every step of the chunk before it is enqueued") {
    Scenario sc = disc_scenario();
    sc.motion.times.clear();
    sc.motion.position.clear();
    sc.motion.position_fn = [](double t) { return std::array<double, 3>{t <= 3.0 ? 0.05 * t : 0.15 + 0.9 * (t - 3.0), 0.0, 0.0}; };
    sc.motion.position_name = "jump_disc";
    ol::Simulation sim(opts_b(sc.shape, {1, 1, 1}, "D2Q9", 0.1));
    sim.geometry_add_moving(sc.spec, sc.motion.to_api());
    const Thrown t = catch_error([&] { sim.run(10); });
    REQUIRE_MESSAGE(t.thrown, "a jump of 0.9 cell at step 3 of a callable motion was accepted");
    CHECK(t.kind == turbolbm::ErrorKind::Numerical);
    CHECK_MESSAGE(has(t.message, "IO-6"), t.message);
    CHECK_MESSAGE((has(t.message, "3") || has(t.message, "4")), "the step is not named: " << t.message);
    CHECK_MESSAGE(sim.time() == 0, "a chunk that holds the jump was enqueued: time " << sim.time());
}
