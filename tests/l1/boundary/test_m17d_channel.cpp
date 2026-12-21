#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "../modules_core/m08_output.hpp"
#include "pressure_rig.hpp"

using namespace turbolbm_m17d;

TEST_CASE("pressure-driven channel against Poiseuille: centre velocity, profile shape and the end effect of the anti-bounce-back boundary") {
    const m13::LatSpec lat = {"d2q9", {66, 18, 1}};
    const m13::Row row = pressure_row(lat, false, false, false, md::Elem::f32, m13::Coll::trt);
    INFO("row: " << m13::label(row));
    const m13::HostState hs = channel_state(lat, 1.0f + 5e-4f, 1.0f - 5e-4f);
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);

    md::ModelConfig cfg = m17c::without_force(m13::config_of(row, "streaming.inplace"));
    cfg.params["omega"] = md::ParamValue{{1.25}, false};
    cfg.params["trt_lambda"] = md::ParamValue{{0.1875}, false};
    m13::Side side(std::move(cfg));
    side.load(hs);
    side.drv->setup();
    CHECK(side.drv->warnings().empty());
    side.drv->run(29999, "lean");
    side.drv->run(1, "writing");
    const std::vector<float> rho = turbolbm_m09b::floats_of(side.drv->read_field("rho")), u = turbolbm_m09b::floats_of(side.drv->read_field("u"));
    REQUIRE(rho.size() == N);
    REQUIRE(u.size() == 2 * N);

    auto at = [&](std::uint32_t x, std::uint32_t y) { return static_cast<std::size_t>(hs.block.owned_index(x, y, 0)); };

    const double uc = static_cast<double>(u[at(33, 8)]);
    const double centre = uc / 1.703880e-3 - 1.0;
    MESSAGE("u_x at (33, 8) = " << uc << ", relative to 1.703880e-3: " << centre);
    CHECK(std::fabs(centre) <= 1e-4);

    auto p_mean = [&](std::uint32_t x) {
        double s = 0.0;
        for (std::uint32_t y = 1; y <= 16; ++y) s += static_cast<double>(rho[at(x, y)]) / 3.0;
        return s / 16.0;
    };
    const double G = (p_mean(16) - p_mean(49)) / 33.0;
    const double nu = 0.1;
    std::vector<double> got, want;
    turbolbm_m09b::Csv17 csv({"y", "u", "u_poiseuille"});
    double umax = 0.0;
    for (std::uint32_t y = 1; y <= 16; ++y) {
        const double yy = static_cast<double>(y);
        const double exact = G / (2.0 * nu) * (yy - 0.5) * (16.5 - yy);
        got.push_back(static_cast<double>(u[at(33, y)]));
        want.push_back(exact);
        umax = std::max(umax, exact);
        csv.row({yy, got.back(), exact});
    }
    double worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double err = std::fabs(got[i] - want[i]) / umax;
        worst = std::isnan(err) ? 1e300 : std::max(worst, err);
    }
    MESSAGE("G = " << G << ", profile at x = 33: max error / max profile = " << worst);
    CHECK(worst <= 1e-3);

    const double excess = G / (2.0 * 5e-4 / 3.0 / 64.0) - 1.0;
    MESSAGE("interior gradient / nominal - 1 = " << excess);
    CHECK(excess >= 0.024);
    CHECK(excess <= 0.029);

    const std::vector<std::uint64_t> list = outlet_list(hs);
    CHECK(list.size() == 32u);
    CHECK(payload_vs_u(hs, list, turbolbm_m09b::floats_of(side.drv->read_field("outlet_u_prev")), u) == 0);

    const std::filesystem::path dir = turbolbm_m08::output_dir("m17d_channel");
    csv.write(dir / "d2q9.csv");
    turbolbm_m09b::Csv17 pcsv({"x", "p"});
    for (std::uint32_t x = 1; x <= 64; ++x) pcsv.row({static_cast<double>(x), p_mean(x)});
    pcsv.write(dir / "d2q9_pressure.csv");
}
