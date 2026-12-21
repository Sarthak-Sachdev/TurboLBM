#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "sim_rig.hpp"

using namespace turbolbm_m09b;

namespace {

constexpr std::uint32_t kN = 32;
constexpr std::size_t kCells = static_cast<std::size_t>(kN) * kN * kN;
constexpr double kBound = 2.0e-6;
constexpr double kOmega = 1.0 / 0.6;

State mass_state(const sm::BuiltModel& built, int seed) {
    std::mt19937 g(20261117u + static_cast<std::uint32_t>(seed));
    State s(kCells);
    const std::uint32_t wall = wall_code(built);
    const auto index = [](std::uint32_t x, std::uint32_t y, std::uint32_t z) { return static_cast<std::size_t>(x) + kN * (static_cast<std::size_t>(y) + kN * z); };

    std::vector<std::size_t> inner;
    for (std::uint32_t z = 0; z < kN; ++z)
        for (std::uint32_t y = 0; y < kN; ++y)
            for (std::uint32_t x = 0; x < kN; ++x) {
                const bool face = y == 0 || y == kN - 1 || z == 0 || z == kN - 1;
                if (face) s.celltype[index(x, y, z)] = wall;
                else inner.push_back(index(x, y, z));
            }
    const std::size_t k = static_cast<std::size_t>(std::llround(0.05 * static_cast<double>(inner.size())));
    shuffle(g, inner);
    for (std::size_t i = 0; i < k; ++i) s.celltype[inner[i]] = wall;

    for (std::size_t n = 0; n < kCells; ++n) {
        const double rho = 1.0 + 0.01 * (2.0 * uniform(g) - 1.0);
        const double r1 = uniform(g);
        double v[3] = {normal(g), normal(g), normal(g)};
        const double len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (s.celltype[n] != 0u) continue;
        s.rho[n] = static_cast<float>(rho);
        for (std::size_t a = 0; a < 3; ++a) s.u[a * kCells + n] = static_cast<float>(0.05 * r1 * v[a] / len);
    }
    return s;
}

double rounding_term(const std::vector<float>& incoming, const State& state) {
    const std::size_t n_cells = state.celltype.size();
    double total = 0.0;
    for (std::size_t n = 0; n < n_cells; ++n) {
        if (state.celltype[n] != 0u) continue;
        volatile float s = incoming[n];
        for (std::size_t k = 1; k < 19; ++k) {
            const float g = incoming[k * n_cells + n];
            s = s + g;
        }
        const float sf = s;
        volatile float rho = 1.0f + sf;
        const float rf = rho;
        total += (static_cast<double>(rf) - 1.0) - static_cast<double>(sf);
    }
    return total;
}

}

TEST_CASE("mass drift f32 32^3: |M(t) - M(0)| / M(0) below 2.0e-6 (SRT, relaxation time 0.6, 5 % random walls)") {
    const bool long_form = env_is_one("TURBOLBM_TEST_LONG");
    const int seeds = long_form ? 4 : 1;
    const std::uint64_t t_end = long_form ? 10000 : 2000, dt = long_form ? 1000 : 500;

    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    md::ModelConfig cfg = core_config({kN, kN, kN}, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, false);
    cfg.params["omega"] = md::ParamValue{{kOmega}, false};
    cfg.modules.push_back("observe.sums");

    Csv17 csv({"seed", "t", "M", "rel_drift", "bound"});
    Csv17 csv_balance({"seed", "t", "residual_rel"});
    constexpr double kBalanceBound = 2.0e-10;
    const std::vector<std::uint64_t> balance_times = long_form ? std::vector<std::uint64_t>{0, 100, 500, 1000, 1500, 1999, 5000, 9999}
                                                               : std::vector<std::uint64_t>{0, 100, 500, 1000, 1999};
    double worst = 0.0, worst_balance = 0.0;
    for (int seed = 0; seed < seeds; ++seed) {
        INFO("seed " << seed << (long_form ? " (long form)" : ""));
        sm::BuiltModel built = sm::build_model(dev, reg, cfg);
        sm::Driver drv(dev, built, sm::prototype_schedule(built.source, built.active, built.config));
        const State state = mass_state(built, seed);
        const std::size_t fluid = static_cast<std::size_t>(std::count(state.celltype.begin(), state.celltype.end(), 0u));
        if (seed == 0) CHECK(fluid == 27360);
        load_state(drv, built, state);
        drv.setup();

        const sm::IncomingSums d0 = drv.sum_incoming("f");
        CHECK(d0.cells == fluid);
        const FluidSum s0 = d0.mass_raw;
        const FluidSum host0 = fluid_sum(drv.incoming("f"), state);
        CHECK(s0 == host0);
        const double m0 = static_cast<double>(fluid) + exact_value(s0);
        CHECK(m0 > 0.99 * static_cast<double>(fluid));
        CHECK(m0 < 1.01 * static_cast<double>(fluid));
        csv.row({static_cast<double>(seed), 0.0, m0, 0.0, kBound});

        std::vector<std::uint64_t> times = balance_times;
        for (std::uint64_t t = dt; t <= t_end; t += dt) times.push_back(t);
        std::sort(times.begin(), times.end());
        times.erase(std::unique(times.begin(), times.end()), times.end());
        for (const std::uint64_t t : times) {
            if (drv.step() < t) drv.run(t - drv.step(), "lean");
            REQUIRE(drv.step() == t);
            if (t > 0 && t % dt == 0) {
                const FluidSum st = drv.sum_incoming("f").mass_raw;
                const double drift = exact_minus(st, s0) / m0;
                const double mt = static_cast<double>(fluid) + exact_value(st);
                csv.row({static_cast<double>(seed), static_cast<double>(t), mt, drift, kBound});
                worst = std::max(worst, std::fabs(drift));
                INFO("t " << t << ", drift " << drift);
                CHECK(std::isfinite(drift));
            }
            if (std::find(balance_times.begin(), balance_times.end(), t) != balance_times.end()) {
                const std::vector<float> before = drv.incoming("f");
                const FluidSum sum_before = drv.sum_incoming("f").mass_raw;
                drv.run(1, "lean");
                const FluidSum sum_after = drv.sum_incoming("f").mass_raw;
                const double dS = exact_minus(sum_after, sum_before);
                const double residual = std::fabs(dS - kOmega * rounding_term(before, state)) / m0;
                csv_balance.row({static_cast<double>(seed), static_cast<double>(t), residual});
                worst_balance = std::max(worst_balance, residual);
                INFO("balance at t " << t << ": residual " << residual);
                CHECK(residual <= kBalanceBound);
            }
        }
    }
    csv.write(turbolbm_m08::output_dir("sim_mass_drift") / "mass.csv");
    csv_balance.write(turbolbm_m08::output_dir("sim_mass_drift") / "mass_balance.csv");
    INFO("max |drift| over " << seeds << " seed(s): " << worst << ", max balance residual " << worst_balance);
    CHECK(worst < kBound);
}
