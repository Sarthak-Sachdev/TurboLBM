#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "sim_rig.hpp"

using namespace turbolbm_m09b;

namespace {

State random_state(const sm::BuiltModel& built, std::size_t cells) {
    State s(cells);
    std::mt19937 g(20261117);
    const std::uint32_t wall = wall_code(built);
    for (std::size_t n = 0; n < cells; ++n) {
        const bool is_wall = uniform(g) < 0.1;
        const double rho = 1.0 + 0.01 * (2.0 * uniform(g) - 1.0);
        double u[3];
        for (double& c : u) c = 0.05 * (2.0 * uniform(g) - 1.0);
        s.celltype[n] = is_wall ? wall : 0u;
        s.rho[n] = is_wall ? 1.0f : static_cast<float>(rho);
        for (std::size_t a = 0; a < 3; ++a) s.u[a * cells + n] = is_wall ? 0.0f : static_cast<float>(u[a]);
    }
    return s;
}

md::ModelConfig forced(std::array<std::uint32_t, 3> n) {
    md::ModelConfig cfg = core_config(n, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, true);
    cfg.params["body_force"] = md::ParamValue{{1e-3, -2e-4, 0.0}, false};
    return cfg;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](float x, float y) { return bits_of(x) == bits_of(y); });
}

template <class F>
turbolbm::ErrorKind kind_of(F&& f) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        return e.kind();
    }
    FAIL("no turbolbm::Error was thrown");
    return turbolbm::ErrorKind::Internal;
}

}

TEST_CASE("setup() after an odd number of steps restarts at time 0") {
    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = forced({8, 6, 4});

    std::vector<std::byte> f_second;
    {
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        sm::Driver drv(dev, built, sm::prototype_schedule(built.source, built.active, built.config));
        load_state(drv, built, random_state(built, 192));
        drv.setup();
        const std::vector<float> first = drv.incoming("f");
        drv.run(3, "lean");
        CHECK(drv.step() == 3);
        load_state(drv, built, random_state(built, 192));
        drv.setup();
        CHECK(drv.step() == 0);
        const std::vector<float> again = drv.incoming("f");
        CHECK(same_bits(first, again));
        drv.run(30, "lean");
        CHECK(drv.step() == 30);
        f_second = drv.read_field("f");
    }
    sm::BuiltModel built = sm::build_model(dev, reg, cfg);
    sm::Driver drv(dev, built, sm::prototype_schedule(built.source, built.active, built.config));
    load_state(drv, built, random_state(built, 192));
    drv.setup();
    drv.run(30, "lean");
    const std::vector<std::byte> f_fresh = drv.read_field("f");
    CHECK(f_fresh == f_second);
}

TEST_CASE("other work groups give the bits of work group 64: 7x5x3 and 8x6x4") {
    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const std::array<std::uint32_t, 3> blocks[] = {{7, 5, 3}, {8, 6, 4}};
    for (const auto& b : blocks) {
        const std::size_t cells = static_cast<std::size_t>(b[0]) * b[1] * b[2];
        const md::ModelConfig cfg = forced(b);
        struct Result { std::vector<std::byte> f; std::vector<float> rho, u, view; };
        const auto run_with = [&](std::uint32_t wg) {
            sm::BuiltModel built = sm::build_model(dev, reg, cfg);
            sm::Driver drv(dev, built, sm::prototype_schedule(built.source, built.active, built.config), sm::DriverOptions{.work_group = wg, .periodic = {}});
            load_state(drv, built, random_state(built, cells));
            drv.setup();
            drv.run(20, "lean");
            drv.run(1, "writing");
            Result r;
            r.f = drv.read_field("f");
            r.rho = floats_of(drv.read_field("rho"));
            r.u = floats_of(drv.read_field("u"));
            r.view = drv.incoming("f");
            return r;
        };
        const Result base = run_with(64);
        for (const std::uint32_t wg : {32u, 128u}) {
            INFO("block " << b[0] << "x" << b[1] << "x" << b[2] << ", work group " << wg);
            const Result r = run_with(wg);
            CHECK(r.f == base.f);
            CHECK(same_bits(r.rho, base.rho));
            CHECK(same_bits(r.u, base.u));
            CHECK(same_bits(r.view, base.view));
        }
    }
}

TEST_CASE("argument errors throw InvalidArgument and leave the driver usable") {
    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = forced({8, 6, 4});
    sm::BuiltModel built = sm::build_model(dev, reg, cfg);
    sm::Driver drv(dev, built, sm::prototype_schedule(built.source, built.active, built.config));
    load_state(drv, built, random_state(built, 192));

    CHECK(kind_of([&] { drv.write_field("rho", std::vector<std::byte>(192u * 4u - 4u)); }) == turbolbm::ErrorKind::InvalidArgument);
    CHECK(kind_of([&] { drv.write_field("rho", std::vector<std::byte>(192u * 4u + 4u)); }) == turbolbm::ErrorKind::InvalidArgument);
    CHECK(kind_of([&] { drv.write_field("no_such_field", std::vector<std::byte>(4)); }) == turbolbm::ErrorKind::InvalidArgument);
    CHECK(kind_of([&] { (void)drv.read_field("no_such_field"); }) == turbolbm::ErrorKind::InvalidArgument);
    CHECK(kind_of([&] { (void)drv.incoming("no_such_set"); }) == turbolbm::ErrorKind::InvalidArgument);

    CHECK(kind_of([&] { drv.run(1, "no_such_class"); }) == turbolbm::ErrorKind::InvalidArgument);
    CHECK(drv.step() == 0);

    CHECK_NOTHROW(drv.write_field("rho", bytes_of(std::vector<float>(192, 1.0f))));
    CHECK_NOTHROW(drv.setup());
    CHECK_NOTHROW(drv.run(2, "lean"));
    CHECK(drv.step() == 2);
    CHECK(drv.read_field("f").size() == 19u * 192u * 4u);
    CHECK(drv.incoming("f").size() == 19u * 192u);
}

TEST_CASE("back-pressure accounting on a GPU: 128^3 lean, run returns without a wait per step") {
    be::Device& dev = be::test_device();
    if (dev.info().is_cpu) {
        MESSAGE("skipped on a CPU device: " << dev.info().name);
        return;
    }
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = core_config({128, 128, 128}, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, false);
    sm::BuiltModel built = sm::build_model(dev, reg, cfg);
    sm::Driver drv(dev, built, sm::prototype_schedule(built.source, built.active, built.config));
    load_state(drv, built, State(128u * 128u * 128u));
    drv.setup();
    drv.run(5, "lean");
    (void)drv.finish();

    using Clock = std::chrono::steady_clock;
    {
        const Clock::time_point t0 = Clock::now();
        drv.run(50, "lean");
        const Clock::time_point t1 = Clock::now();
        (void)drv.finish();
        const Clock::time_point t2 = Clock::now();
        const double call = std::chrono::duration<double>(t1 - t0).count(), total = std::chrono::duration<double>(t2 - t0).count();
        INFO("run(50) returned after " << call << " s, finish() after " << total << " s");
        MESSAGE("run(50) returned after " << (100.0 * call / total) << " % of the time to finish");
    }
    {
        (void)drv.finish();
        drv.run(2000, "lean");
        const sm::RunStats st = drv.finish();
        INFO("host " << st.host_seconds << " s, wait " << st.wait_seconds << " s, wall " << st.wall_seconds << " s, " << st.mlups() << " MLUPs");
        CHECK(st.steps == 2000);
        CHECK(st.host_seconds + st.wait_seconds <= st.wall_seconds * 1.001);
        MESSAGE("host fraction " << st.host_fraction() << " (limit 0.10 of ARCH-24)");
        Csv17 csv({"steps", "cells", "host_seconds", "wait_seconds", "wall_seconds", "host_fraction", "mlups"});
        csv.row({static_cast<double>(st.steps), static_cast<double>(st.cells), st.host_seconds, st.wait_seconds, st.wall_seconds, st.host_fraction(), st.mlups()});
        csv.write(turbolbm_m08::output_dir("sim_loop") / "loop_gpu.csv");
    }
}

TEST_CASE("max_ahead and event_stride do not change the results: 32^3, 200 steps") {
    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = forced({32, 32, 32});
    const auto run_with = [&](const sm::DriverOptions& o) {
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        sm::Driver drv(dev, built, sm::prototype_schedule(built.source, built.active, built.config), o);
        load_state(drv, built, random_state(built, 32u * 32u * 32u));
        drv.setup();
        drv.run(200, "lean");
        return drv.read_field("f");
    };
    sm::DriverOptions tight;
    tight.max_ahead = 8;
    tight.event_stride = 4;
    const std::vector<std::byte> a = run_with(sm::DriverOptions{}), b = run_with(tight);
    REQUIRE(a.size() == 19u * 32768u * 4u);
    CHECK(std::any_of(a.begin(), a.end(), [](std::byte x) { return x != std::byte{0}; }));
    CHECK(a == b);
}
