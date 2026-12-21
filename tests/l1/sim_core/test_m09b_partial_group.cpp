#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "sim_rig.hpp"

using namespace turbolbm_m09b;

namespace {

constexpr std::size_t kCells = 7u * 5u * 3u;

State random_state(const sm::BuiltModel& built) {
    State s(kCells);
    std::mt19937 g(20261117);
    const std::uint32_t wall = wall_code(built);
    for (std::size_t n = 0; n < kCells; ++n) {
        const bool is_wall = uniform(g) < 0.1;
        const double rho = 1.0 + 0.01 * (2.0 * uniform(g) - 1.0);
        double u[3];
        for (double& c : u) c = 0.05 * (2.0 * uniform(g) - 1.0);
        s.celltype[n] = is_wall ? wall : 0u;
        s.rho[n] = is_wall ? 1.0f : static_cast<float>(rho);
        for (std::size_t a = 0; a < 3; ++a) s.u[a * kCells + n] = is_wall ? 0.0f : static_cast<float>(u[a]);
    }
    return s;
}

}

TEST_CASE("block of 105 cells with work group 64: lean equals writing, mass conserved, view sized N' with zeros at walls") {
    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());

    {
        md::ModelConfig cfg = core_config({7, 5, 3}, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, true);
        cfg.params["body_force"] = md::ParamValue{{1e-3, -2e-4, 0.0}, false};
        std::vector<std::byte> raw[2];
        std::vector<float> view;
        State state(kCells);
        for (int run = 0; run < 2; ++run) {
            sm::BuiltModel built = sm::build_model(dev, reg, cfg);
            sm::Driver drv(dev, built, sm::prototype_schedule(built.source, built.active, built.config), sm::DriverOptions{.work_group = 64, .periodic = {}});
            state = random_state(built);
            load_state(drv, built, state);
            drv.setup();
            drv.run(20, run == 0 ? "lean" : "writing");
            drv.run(1, "writing");
            raw[run] = drv.read_field("f");
            view = drv.incoming("f");
        }
        REQUIRE(raw[0].size() == 19u * kCells * 4u);
        REQUIRE(raw[0].size() == raw[1].size());
        std::size_t differing = 0;
        for (std::size_t i = 0; i < raw[0].size(); ++i) differing += raw[0][i] != raw[1][i] ? 1u : 0u;
        CHECK(differing == 0);

        REQUIRE(view.size() == 19u * kCells);
        std::size_t wall_nonzero = 0, fluid_nonzero = 0;
        for (std::size_t k = 0; k < 19; ++k)
            for (std::size_t n = 0; n < kCells; ++n) {
                const std::uint32_t b = bits_of(view[k * kCells + n]);
                const bool zero = (b & 0x7fffffffu) == 0u;
                if (state.celltype[n] != 0u) wall_nonzero += zero ? 0u : 1u;
                else fluid_nonzero += zero ? 0u : 1u;
            }
        CHECK(wall_nonzero == 0);
        CHECK(fluid_nonzero > 0);
    }

    {
        md::ModelConfig cfg = core_config({7, 5, 3}, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, false);
        cfg.params["omega"] = md::ParamValue{{1.0 / 0.6}, false};
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        sm::Driver drv(dev, built, sm::prototype_schedule(built.source, built.active, built.config), sm::DriverOptions{.work_group = 64, .periodic = {}});
        const State state = random_state(built);
        load_state(drv, built, state);
        drv.setup();
        const FluidSum s0 = fluid_sum(drv.incoming("f"), state);
        double nfluid = 0.0;
        for (const std::uint32_t c : state.celltype) nfluid += c == 0u ? 1.0 : 0.0;
        REQUIRE(nfluid > 0.0);
        const double m0 = nfluid + exact_value(s0);
        double worst = 0.0;
        for (int i = 0; i < 4; ++i) {
            drv.run(50, "lean");
            worst = std::max(worst, std::fabs(exact_minus(fluid_sum(drv.incoming("f"), state), s0) / m0));
        }
        INFO("max drift " << worst);
        CHECK(worst < 2.0e-6);
    }
}
