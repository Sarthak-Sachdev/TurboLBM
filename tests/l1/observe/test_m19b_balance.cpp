#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "force_rig.hpp"

using namespace turbolbm_m19b;

namespace {

Geometry couette_geometry() {
    const m13::LatSpec lat{"d2q9", {3, 18, 1}};
    Geometry g;
    g.hs = m17c::blank_state(lat, 1.0f);
    g.body.assign(g.cells(), 0u);
    g.user.assign(g.cells(), 0u);
    for (std::uint32_t x = 0; x < 3; ++x) {
        set_cell(g, g.index(x, 0), m13::Kind::wall, 0u, 1u);
        set_cell(g, g.index(x, 17), m13::Kind::moving_wall, 0u, 2u, {0.01f, 0.0f, 0.0f});
    }
    return g;
}

}

TEST_CASE("Couette momentum balance in exact integers") {
    m13::Row row{m13::LatSpec{"d2q9", {3, 18, 1}}, m13::Coll::srt, md::Elem::f32, md::WallMode::one_step};
    row.moving = true;
    md::ModelConfig cfg = m17c::without_force(m13::config_of(row, "streaming.inplace"));
    cfg.params["omega"] = md::ParamValue{{1.0 / 0.8}, false};
    cfg.modules.push_back("observe.force");
    cfg.modules.push_back("observe.sums");
    const Geometry g = couette_geometry();
    ForceSide side(std::move(cfg));
    side.load(g, false);
    side.drv->setup();
    sm::ForceBody bottom, lid;
    bottom.user = 1;
    lid.user = 2;
    bottom.R = lid.R = std::array<double, 3>{1.0, 8.5, 0.0};
    const std::vector<sm::ForceBody> bodies = {bottom, lid};
    sm::ExactScale es;
    es.s = 60;
    const std::size_t N = g.cells();
    const turbolbm::Lattice& lat = *g.hs.L;
    const double u = std::ldexp(1.0, -24);

    side.drv->run(20000, "lean");
    REQUIRE(side.drv->step() == 20000);
    const int steps = 100;
    std::vector<turbolbm::Fixed128> P(steps + 1), F(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        if (i > 0) side.drv->run(1, "lean");
        const std::vector<float> in = side.drv->incoming("f"), out = side.drv->outgoing("f");
        P[i] = side.drv->sum_incoming("f", es).momentum_raw[0];
        const std::vector<sm::ForceResult> r = side.drv->forces("f", bodies);
        REQUIRE(r.size() == 2);
        F[i] = r[0].raw[0];
        F[i] += r[1].raw[0];
        if (i == 0 || i == 10 || i == 50 || i == 99) {
            INFO("step " << i << " of the stretch (T = " << 20000 + i << ")");
            turbolbm::Fixed128 exact_bottom, exact_lid;
            double max_out = 0.0, corr = 0.0;
            std::size_t n_lid = 0;
            for (std::size_t n = 0; n < N; ++n) {
                if (g.hs.kind[n] != m13::Kind::fluid) continue;
                for (int k = 1; k < lat.q; ++k) {
                    const std::uint64_t nb = md::neighbour_index(g.hs.block, lat, n, k);
                    const m13::Kind kd = g.hs.kind[nb];
                    if (kd != m13::Kind::wall && kd != m13::Kind::moving_wall) continue;
                    const int cx = lat.c[static_cast<std::size_t>(k)][0];
                    const float fo = out[static_cast<std::size_t>(k) * N + n], fi = in[static_cast<std::size_t>(lat.opp[static_cast<std::size_t>(k)]) * N + n];
                    max_out = std::max(max_out, std::fabs(static_cast<double>(fo)));
                    CHECK(fi == fo);
                    const std::int64_t a = *turbolbm::to_fixed(static_cast<double>(fo), 60), b = *turbolbm::to_fixed(static_cast<double>(fi), 60);
                    if (cx == 0) {
                        if (kd == m13::Kind::moving_wall) ++n_lid;
                        continue;
                    }
                    turbolbm::Fixed128& acc = kd == m13::Kind::wall ? exact_bottom : exact_lid;
                    acc.add(cx > 0 ? a : -a);
                    acc.add(cx > 0 ? b : -b);
                    if (kd == m13::Kind::moving_wall) {
                        ++n_lid;
                        const double ux = g.hs.u[0 * N + static_cast<std::size_t>(nb)];
                        const double cu = static_cast<double>(cx) * ux, w = m17c::wf(lat, k);
                        corr += -6.0 * w * cu * (static_cast<double>(cx) + ux);
                    }
                }
            }
            CHECK(r[0].raw[0] == exact_bottom);
            const double want = exact_lid.to_double(60) + corr, got = r[1].raw[0].to_double(60);
            const double bound = static_cast<double>(n_lid) * (6.0 * u * (2.0 * max_out + 0.01) + std::ldexp(1.0, -61)) + 1e-15 * std::fabs(want);
            MESSAGE("step " << i << ": bottom " << r[0].raw[0].to_double(60) << " against " << exact_bottom.to_double(60) << "; lid " << got << " against " << want << " (difference " << got - want << ", bound " << bound << ")");
            CHECK(std::fabs(got - want) <= bound);
        }
    }
    std::size_t period4 = 0;
    for (int i = 4; i <= steps; ++i) period4 += P[i] == P[i - 4] ? 0u : 1u;
    {
        std::vector<double> distinct;
        double biggest = 0.0;
        for (int i = 0; i <= steps; ++i) {
            const double v = P[i].to_double(60);
            if (std::find(distinct.begin(), distinct.end(), v) == distinct.end()) distinct.push_back(v);
            if (i > 0) biggest = std::max(biggest, std::fabs(v - P[i - 1].to_double(60)));
        }
        MESSAGE("incoming momentum P_x: " << distinct.size() << " different values over " << steps + 1 << " steps, largest change per step " << biggest << ", steps that differ from the step four earlier: " << period4 << ", first against last equal: " << (P[steps] == P[0]));
    }
    CHECK(period4 == 0);
    CHECK(P[steps] == P[0]);
    const double fluid_cells = 3.0 * 16.0;
    double worst = 0.0;
    for (int i = 0; i < steps; ++i) {
        turbolbm::Fixed128 imb = P[i + 1];
        imb += -P[i];
        imb += F[i + 1];
        worst = std::max(worst, std::fabs(imb.to_double(60)) / fluid_cells);
    }
    MESSAGE("imbalance per fluid cell and step, largest over " << steps << " steps: " << worst << " (observed 4.3e-10; tripwire 3e-9)");
    CHECK(worst < 3e-9);
}
