#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "force_rig.hpp"

using namespace turbolbm_m19b;

namespace {

std::array<turbolbm::Fixed128, 3> momentum_balance(const Geometry& g, const std::vector<float>& out, const std::vector<float>& inc, std::size_t& min_exp_violations) {
    const std::size_t N = g.cells();
    const turbolbm::Lattice& lat = *g.hs.L;
    std::array<turbolbm::Fixed128, 3> sum;
    const double floor_mag = std::ldexp(1.0, -36);
    for (std::size_t n = 0; n < N; ++n) {
        if (g.hs.kind[n] != m13::Kind::fluid) continue;
        for (int k = 1; k < lat.q; ++k) {
            const float o = out[static_cast<std::size_t>(k) * N + n], i = inc[static_cast<std::size_t>(k) * N + n];
            for (const float v : {o, i})
                if (v != 0.0f && std::fabs(static_cast<double>(v)) < floor_mag) ++min_exp_violations;
            const std::int64_t fo = *turbolbm::to_fixed(static_cast<double>(o), 60), fi = *turbolbm::to_fixed(static_cast<double>(i), 60);
            for (std::size_t a = 0; a < 3; ++a) {
                const int c = lat.c[static_cast<std::size_t>(k)][a];
                if (c == 0) continue;
                sum[a].add(c > 0 ? fo : -fo);
                sum[a].add(c > 0 ? -fi : fi);
            }
        }
    }
    return sum;
}

void run_row(const char* lat, const char* streaming) {
    INFO("lattice " << lat << ", streaming " << streaming);
    m13::Row row{m13::lat_spec(lat), m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
    const Geometry g = walled_geometry(row.lat);
    REQUIRE(g.count(m13::Kind::wall) > 0);
    ForceSide side(force_config(row, streaming, false));
    side.load(g, false);
    side.drv->setup();
    const std::array<std::uint32_t, 3> box = row.lat.box;
    sm::ForceBody b;
    b.user = 1;
    b.R = std::array<double, 3>{(box[0] - 1) / 2.0, (box[1] - 1) / 2.0, g.hs.L->dim == 3 ? (box[2] - 1) / 2.0 : 0.0};
    const std::vector<sm::ForceBody> bodies = {b};

    std::vector<std::vector<float>> out, inc;
    std::vector<std::array<turbolbm::Fixed128, 3>> raw;
    std::size_t violations = 0, links = 0;
    for (std::uint64_t T = 0; T <= 11; ++T) {
        if (T > 0) side.drv->run(1, "lean");
        REQUIRE(side.drv->step() == T);
        out.push_back(side.drv->outgoing("f"));
        inc.push_back(side.drv->incoming("f"));
        if (T <= 10) {
            const std::vector<sm::ForceResult> r = side.drv->forces("f", bodies);
            REQUIRE(r.size() == 1);
            raw.push_back({r[0].raw[0], r[0].raw[1], r[0].raw[2]});
            links = static_cast<std::size_t>(r[0].links);
            CHECK(r[0].links > 0);
        }
    }
    MESSAGE(lat << " " << streaming << ": " << links << " links, " << g.count(m13::Kind::wall) << " wall cells");
    std::size_t control_differs = 0;
    for (std::size_t T = 0; T <= 10; ++T) {
        INFO("T = " << T);
        const std::array<turbolbm::Fixed128, 3> want = momentum_balance(g, out[T], inc[T], violations);
        for (std::size_t a = 0; a < 3; ++a) {
            INFO("axis " << a);
            CHECK(raw[T][a] == want[a]);
        }
        if (T <= 9) {
            std::size_t unused = 0;
            const std::array<turbolbm::Fixed128, 3> other = momentum_balance(g, out[T], inc[T + 1], unused);
            bool same_sum = true;
            for (std::size_t a = 0; a < 3; ++a) same_sum = same_sum && raw[T][a] == other[a];
            control_differs += same_sum ? 0u : 1u;
        }
    }
    CHECK(violations == 0);
    CHECK(control_differs > 0);
    MESSAGE("control (incoming of T + 1) differs at " << control_differs << " of 10 times");
}

}

TEST_CASE("exact momentum balance") {
    for (const char* lat : {"d2q9", "d3q19"})
        for (const char* streaming : {"streaming.inplace", "streaming.two_array"}) run_row(lat, streaming);
}
