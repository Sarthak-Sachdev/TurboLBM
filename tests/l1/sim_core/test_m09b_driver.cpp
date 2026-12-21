#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/gen_storage/selftest.hpp"
#include "sim_rig.hpp"

using namespace turbolbm_m09b;

namespace {

State random_walled_16(const sm::BuiltModel& built) {
    constexpr std::size_t n_cells = 16u * 16u * 16u;
    State s(n_cells);
    std::mt19937 g(20261117);
    const std::uint32_t wall = wall_code(built);
    for (std::size_t n = 0; n < n_cells; ++n) {
        const bool is_wall = uniform(g) < 0.1;
        const double rho = 1.0 + 0.01 * (2.0 * uniform(g) - 1.0);
        double u[3];
        for (double& c : u) c = 0.05 * (2.0 * uniform(g) - 1.0);
        s.celltype[n] = is_wall ? wall : 0u;
        s.rho[n] = is_wall ? 1.0f : static_cast<float>(rho);
        for (std::size_t a = 0; a < 3; ++a) s.u[a * n_cells + n] = is_wall ? 0.0f : static_cast<float>(u[a]);
    }
    return s;
}

std::vector<std::byte> run_flavour(const md::ModuleRegistry& reg, const md::ModelConfig& cfg, const char* step_class) {
    be::Device& dev = be::test_device();
    sm::BuiltModel built = sm::build_model(dev, reg, cfg);
    sm::Driver drv(dev, built, sm::prototype_schedule(built.source, built.active, built.config));
    load_state(drv, built, random_walled_16(built));
    drv.setup();
    drv.run(20, step_class);
    return drv.read_field("f");
}

}

TEST_CASE("lean equals writing in populations: 16^3 with random walls, f32 and f16s software, one_step and implicit") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());

    struct Case { md::Elem storage; md::WallMode wall; };
    const Case cases[] = {{md::Elem::f32, md::WallMode::one_step}, {md::Elem::f32, md::WallMode::implicit},
                          {md::Elem::f16s, md::WallMode::one_step}, {md::Elem::f16s, md::WallMode::implicit}};
    for (const Case& c : cases) {
        INFO("storage " << (c.storage == md::Elem::f32 ? "f32" : "f16s software") << ", wall mode " << (c.wall == md::WallMode::one_step ? "one_step" : "implicit"));
        md::ModelConfig cfg = core_config({16, 16, 16}, c.storage, c.wall, md::F16sVariant::software, true);
        cfg.params["body_force"] = md::ParamValue{{1e-3, -2e-4, 0.0}, false};

        const std::vector<std::byte> a = run_flavour(reg, cfg, "lean");
        const std::vector<std::byte> b = run_flavour(reg, cfg, "writing");
        const std::size_t elem = c.storage == md::Elem::f32 ? 4 : 2;
        REQUIRE(a.size() == 19u * 4096u * elem);
        REQUIRE(a.size() == b.size());
        std::size_t differing = 0, nonzero = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            differing += a[i] != b[i] ? 1u : 0u;
            nonzero += a[i] != std::byte{0} ? 1u : 0u;
        }
        CHECK(nonzero > 0);
        CHECK(differing == 0);
    }
}

TEST_CASE("loop enqueues without blocking: 2000 lean steps move no data, count steps and cells") {
    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    md::ModelConfig cfg = core_config({32, 32, 32}, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, false);
    sm::BuiltModel built = sm::build_model(dev, reg, cfg);
    sm::Driver drv(dev, built, sm::prototype_schedule(built.source, built.active, built.config));
    State s(32u * 32u * 32u);
    load_state(drv, built, s);

    drv.setup();
    (void)drv.finish();
    const be::TransferStats before = dev.transfer_stats();

    drv.run(2000, "lean");
    const sm::RunStats st = drv.finish();
    const be::TransferStats after = dev.transfer_stats();

    CHECK(after.to_device_bytes == before.to_device_bytes);
    CHECK(after.to_host_bytes == before.to_host_bytes);
    CHECK(after.copies_bytes == before.copies_bytes);
    CHECK(after.maps == before.maps);
    CHECK(after.map_bytes == before.map_bytes);
    CHECK(st.steps == 2000);
    CHECK(st.step == 2000);
    CHECK(st.cells == 32768);
    CHECK(st.wall_seconds > 0.0);
    CHECK(st.mlups() > 0.0);
    CHECK(st.host_seconds >= 0.0);
    CHECK(drv.step() == 2000);

    Csv17 csv({"steps", "cells", "wall_seconds", "host_seconds", "host_seconds_per_step", "host_fraction", "mlups"});
    csv.row({static_cast<double>(st.steps), static_cast<double>(st.cells), st.wall_seconds, st.host_seconds,
             st.host_seconds / static_cast<double>(st.steps), st.host_fraction(), st.mlups()});
    csv.write(turbolbm_m08::output_dir("sim_loop") / "loop.csv");
}

TEST_CASE("the driver runs only the record: an empty schedule leaves the zero fill, an unknown kernel is refused by name") {
    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = core_config({8, 6, 4}, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, true);

    {
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        sm::Driver drv(dev, built, sm::Schedule{});
        drv.setup();
        const std::vector<std::byte> f = drv.read_field("f");
        REQUIRE(f.size() == 19u * 192u * 4u);
        CHECK(std::all_of(f.begin(), f.end(), [](std::byte b) { return b == std::byte{0}; }));
        CHECK(drv.step() == 0);
        CHECK_THROWS_AS(drv.run(1, "lean"), turbolbm::Error);
    }
    {
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        sm::Schedule sch;
        sch.setup.push_back(sm::ScheduledPass{"ghost_pass", "nope", "cells", {}, {}});
        try {
            sm::Driver drv(dev, built, sch);
            FAIL("the driver accepted a pass naming the kernel nope");
        } catch (const turbolbm::Error& e) {
            CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
            const std::string what = e.what();
            CHECK(what.find("nope") != std::string::npos);
            CHECK(what.find("ghost_pass") != std::string::npos);
        }
    }
    {
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        sm::Schedule sch = sm::prototype_schedule(built.source, built.active, built.config);
        sch.steps[0].passes.push_back(sm::ScheduledPass{"ghost_step", "nope_too", "cells", {}, {}});
        try {
            sm::Driver drv(dev, built, sch);
            FAIL("the driver accepted a step pass naming the kernel nope_too");
        } catch (const turbolbm::Error& e) {
            CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
            CHECK(std::string(e.what()).find("nope_too") != std::string::npos);
        }
    }
}
