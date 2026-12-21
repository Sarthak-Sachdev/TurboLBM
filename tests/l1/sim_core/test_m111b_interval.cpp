#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "sim_core/m111b_rig.hpp"

using namespace turbolbm_m111b;

namespace {

struct Scenario {
    const char* label;
    bool computed = false;
    std::uint32_t max_ahead = 256, event_stride = 64;
    std::uint64_t steps = 17;
    sm::CheckPolicy checks = sm::CheckPolicy::warn;
    bool must_throw_in_run = false;
    std::uint64_t max_late = 0;
};

void nan_scenario(Prog& prog, const HostState& hs, const std::vector<std::size_t>& upd, const Scenario& sc) {
    INFO("scenario " << std::string(sc.label));
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    const std::size_t c = upd[upd.size() / 3];
    sm::DriverOptions opt = options(10);
    opt.max_ahead = sc.max_ahead;
    opt.event_stride = sc.event_stride;
    opt.checks = sc.checks;
    std::unique_ptr<sm::Driver> drv = prog.driver(opt, sc.computed);
    prog.load(*drv, hs);
    drv->setup();
    CHECK_FALSE(drv->health_failure().has_value());
    const sm::RawState st0 = drv->raw_state();

    drv->run(3, "lean");
    std::vector<float> inc = drv->incoming("f");
    inc[3 * N + c] = std::numeric_limits<float>::quiet_NaN();
    drv->write_incoming("f", inc);

    bool in_run = false;
    Thrown t = catch_error([&] {
        if (sc.computed) drv->run(sc.steps);
        else drv->run(sc.steps, "lean");
    });
    in_run = t.thrown;
    if (!t.thrown) t = catch_error([&] { (void)drv->finish(); });
    REQUIRE(t.thrown);
    CHECK((t.kind == turbolbm::ErrorKind::Numerical));
    if (sc.must_throw_in_run) CHECK(in_run);
    const std::optional<sm::HealthReport> f = drv->health_failure();
    REQUIRE(f.has_value());
    CHECK(f->step == 10u);
    CHECK(f->invalid >= 1u);
    CHECK(f->block == 0u);
    const std::uint64_t S = drv->step();
    CHECK(S >= 10u);
    CHECK(S <= 3u + sc.steps);
    if (sc.max_late != 0) CHECK(S <= 10u + sc.max_late);
    CHECK(t.what.rfind("[ARCH-30] health check at step 10 failed on block 0: ", 0) == 0);
    const std::string tail = "the driver is at step " + std::to_string(S);
    CHECK(t.what.size() > tail.size());
    CHECK(t.what.substr(t.what.size() - tail.size()) == tail);
    CHECK(t.what == failure_text(*f, kDefaultLimit, S));
    MESSAGE("m111b NaN scenario '" << std::string(sc.label) << "': thrown in " << std::string(in_run ? "run" : "finish") << ", failing check at step " << f->step << ", driver at step " << S << " (" << (S - f->step) << " steps after the checked step)");

    CHECK_NOTHROW((void)drv->read_field("rho"));
    CHECK(drv->step() == S);
    CHECK_NOTHROW(drv->restore(st0));
    CHECK_FALSE(drv->health_failure().has_value());
    CHECK(drv->step() == 0u);
    CHECK_NOTHROW(drv->run(20, "lean"));
    CHECK_NOTHROW((void)drv->finish());
    CHECK(drv->step() == 20u);
    CHECK_FALSE(drv->health_failure().has_value());
}

}

TEST_CASE("host traffic of the checks: 40 bytes per check, none with interval 0, exactly at T % interval == 0") {
    Prog prog(flow_config(programs()[0]));
    const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec("d2q9"));
    struct Plan {
        std::uint32_t interval;
        std::uint64_t steps, bytes;
    };
    const Plan rows[] = {{1000, 2500, 80}, {0, 2500, 0}, {7, 20, 80}, {1000, 1000, 40}, {1000, 999, 0}, {1000, 1, 0}, {1, 5, 200}, {5, 5, 40}};
    for (const Plan& r : rows) {
        INFO("interval " << r.interval << ", run(" << r.steps << ")");
        std::unique_ptr<sm::Driver> drv = prog.driver(options(r.interval));
        prog.load(*drv, hs);
        drv->setup();
        const std::uint64_t before = to_host_bytes();
        REQUIRE_NOTHROW(drv->run(r.steps, "lean"));
        REQUIRE_NOTHROW((void)drv->finish());
        const std::uint64_t after = to_host_bytes();
        CHECK(after - before == r.bytes);
        CHECK(drv->step() == r.steps);
        CHECK_FALSE(drv->health_failure().has_value());
        const std::uint64_t again = to_host_bytes();
        REQUIRE_NOTHROW((void)drv->finish());
        CHECK(to_host_bytes() == again);
        const std::uint64_t pre = to_host_bytes();
        const sm::HealthReport rep = drv->check_health();
        CHECK(to_host_bytes() - pre == 40u);
        CHECK(rep.ok());
        CHECK(rep.step == r.steps);
    }
}

TEST_CASE("the checks do not change the state: raw_state() after 50 steps with interval 1 equals that with interval 0, byte for byte") {
    const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec("d2q9"));
    for (const std::size_t pi : {std::size_t{0}, std::size_t{2}}) {
        const Program& p = programs()[pi];
        INFO("program " << p.label);
        Prog prog(flow_config(p));
        sm::RawState with, without;
        {
            std::unique_ptr<sm::Driver> drv = prog.driver(options(1));
            prog.load(*drv, hs);
            drv->setup();
            drv->run(50, "lean");
            with = drv->raw_state();
        }
        {
            std::unique_ptr<sm::Driver> drv = prog.driver(options(0));
            prog.load(*drv, hs);
            drv->setup();
            drv->run(50, "lean");
            without = drv->raw_state();
        }
        REQUIRE(with.step == 50u);
        CHECK(turbolbm_m18::raw_state_diff(with, without) == 0u);
        {
            std::unique_ptr<sm::Driver> drv = prog.driver(options(0));
            prog.load(*drv, hs);
            drv->setup();
            drv->run(20, "lean");
            (void)drv->check_health();
            drv->run(30, "lean");
            CHECK(turbolbm_m18::raw_state_diff(drv->raw_state(), without) == 0u);
        }
    }
}

TEST_CASE("a NaN stops the run with ErrorKind::Numerical at the first poll that sees the check; the driver stays usable") {
    Prog prog(flow_config(programs()[0]));
    const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec("d2q9"));
    const std::vector<std::size_t> upd = updated_cells(hs);
    REQUIRE(upd.size() > 100);

    nan_scenario(prog, hs, upd, Scenario{"run(n, class), default look-ahead"});
    {
        Scenario s{"run(n) of the computed schedule"};
        s.computed = true;
        nan_scenario(prog, hs, upd, s);
    }
    {
        Scenario s{"strict policy"};
        s.checks = sm::CheckPolicy::strict;
        nan_scenario(prog, hs, upd, s);
    }
    {
        Scenario s{"look-ahead bound: max_ahead 8, event_stride 4, run of 200 steps"};
        s.max_ahead = 8;
        s.event_stride = 4;
        s.steps = 200;
        s.must_throw_in_run = true;
        s.max_late = 8 + 4 + 2;
        nan_scenario(prog, hs, upd, s);
    }
}

TEST_CASE("a NaN at a step that is not checked is found at the next check, and never in a run without checks") {
    Prog prog(flow_config(programs()[0]));
    const HostState hs = turbolbm_m13b::make_state(turbolbm_m13b::lat_spec("d2q9"));
    const std::vector<std::size_t> upd = updated_cells(hs);
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    for (const std::uint32_t interval : {std::uint32_t{0}, std::uint32_t{4}}) {
        INFO("interval " << interval);
        std::unique_ptr<sm::Driver> drv = prog.driver(options(interval));
        prog.load(*drv, hs);
        drv->setup();
        drv->run(1, "lean");
        std::vector<float> inc = drv->incoming("f");
        inc[2 * N + upd[upd.size() / 2]] = std::numeric_limits<float>::infinity();
        drv->write_incoming("f", inc);
        const Thrown t = run_and_finish(*drv, 11);
        if (interval == 0) {
            CHECK_FALSE(t.thrown);
            CHECK_FALSE(drv->health_failure().has_value());
            CHECK_FALSE(drv->check_health().ok());
        } else {
            REQUIRE(t.thrown);
            CHECK((t.kind == turbolbm::ErrorKind::Numerical));
            REQUIRE(drv->health_failure().has_value());
            CHECK(drv->health_failure()->step == 4u);
        }
    }
}
