#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "boundary_rig.hpp"
#include "../modules_core/m08_output.hpp"

using namespace turbolbm_m17c;

namespace {

struct Case {
    const char* option;
    bool local;
    float rho0;
    const char* rho_name;
    double lo, hi;
};

}

TEST_CASE("Couette flow with a moving wall, mean density 1.05: local recovers the profile, reference misses it by (1 - 1/rho0) 8.5/9, reference at rho0 = 1 is exact") {
    const std::vector<Case> cases = {{"local", true, 1.05f, "1.05", 0.0, 2e-5}, {"reference", false, 1.05f, "1.05", 0.040, 0.050}, {"reference", false, 1.0f, "1.00", 0.0, 2e-5}};
    const std::vector<m13::LatSpec> lats = {{"d2q9", {3, 11, 1}}, {"d3q19", {3, 11, 3}}};
    const std::filesystem::path dir = turbolbm_m08::output_dir("m17c_couette");

    for (const m13::LatSpec& lat : lats)
        for (const Case& c : cases) {
            const m13::Row row = boundary_row(lat, md::WallMode::one_step, c.local, false);
            INFO("lattice " << lat.name << ", option " << c.option << ", rho0 " << c.rho_name);

            m13::HostState hs = blank_state(lat, c.rho0);
            const std::size_t N = static_cast<std::size_t>(hs.n_cells);
            for (std::uint32_t z = 0; z < lat.box[2]; ++z)
                for (std::uint32_t x = 0; x < lat.box[0]; ++x) {
                    const std::size_t bottom = static_cast<std::size_t>(hs.block.owned_index(x, 0, z)), top = static_cast<std::size_t>(hs.block.owned_index(x, 10, z));
                    hs.kind[bottom] = m13::Kind::wall;
                    hs.rho[bottom] = 1.0f;
                    hs.kind[top] = m13::Kind::moving_wall;
                    hs.rho[top] = 1.0f;
                    hs.u[top] = 0.1f;
                    if (hs.L->dim == 3) hs.u[2 * N + top] = 0.05f;
                }

            md::ModelConfig cfg = without_force(m13::config_of(row, "streaming.inplace"));
            cfg.params["omega"] = md::ParamValue{{1.0 / 0.9}, false};
            m13::Side side(std::move(cfg));
            side.load(hs);
            side.drv->setup();
            side.drv->run(5999, "lean");
            side.drv->run(1, "writing");
            const std::vector<float> u = turbolbm_m09b::floats_of(side.drv->read_field("u"));
            REQUIRE(u.size() == static_cast<std::size_t>(hs.L->dim) * N);

            const std::uint32_t z = lat.box[2] > 1 ? 1u : 0u;
            turbolbm_m09b::Csv17 csv({"y", "u", "u_exact", "w", "w_exact"});
            double worst = 0.0, worst_z = 0.0;
            for (std::uint32_t y = 1; y <= 9; ++y) {
                const std::size_t n = static_cast<std::size_t>(hs.block.owned_index(0, y, z));
                const double exact = 0.1 * (static_cast<double>(y) - 0.5) / 9.0;
                const double got = static_cast<double>(u[n]);
                const double exact_z = hs.L->dim == 3 ? 0.05 * (static_cast<double>(y) - 0.5) / 9.0 : 0.0;
                const double got_z = hs.L->dim == 3 ? static_cast<double>(u[2 * N + n]) : 0.0;
                csv.row({static_cast<double>(y), got, exact, got_z, exact_z});
                const double err = std::fabs(got - exact) / 0.1;
                worst = std::isnan(err) ? 1e300 : std::max(worst, err);
                const double err_z = hs.L->dim == 3 ? std::fabs(got_z - exact_z) / 0.05 : 0.0;
                worst_z = std::isnan(err_z) ? 1e300 : std::max(worst_z, err_z);
            }
            csv.write(dir / (std::string(lat.name) + "_" + c.option + "_" + c.rho_name + ".csv"));
            MESSAGE(std::string(lat.name) << " " << std::string(c.option) << " rho0 " << std::string(c.rho_name) << ": max error / 0.1 = " << worst << ", u_z max error / 0.05 = " << worst_z);
            CHECK(worst >= c.lo);
            CHECK(worst <= c.hi);
            if (hs.L->dim == 3) {
                CHECK(worst_z >= c.lo);
                CHECK(worst_z <= c.hi);
            }
        }
}
