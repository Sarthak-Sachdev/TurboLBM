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

sm::ForceBody by_id_at(std::uint32_t id, const std::array<double, 3>& R) {
    sm::ForceBody b;
    b.id = id;
    b.R = R;
    return b;
}

std::array<double, 3> cross(const std::array<double, 3>& a, const std::array<double, 3>& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }

void run_row(const char* lat, const char* streaming, bool local) {
    INFO("lattice " << lat << ", streaming " << streaming << ", local " << local);
    m13::Row row{m13::lat_spec(lat), m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
    row.moving = true;
    row.local = local;
    row.pressure = true;
    const Geometry g = box_geometry(row.lat, true);
    const bool d3 = g.hs.L->dim == 3;
    ForceSide side(force_config(row, streaming));
    side.load(g);
    side.drv->setup();
    const std::array<double, 3> RA = {3.25, 4.5, d3 ? 2.75 : 0.0}, RB = {10.5, 7.25, d3 ? 5.5 : 0.0};
    const std::vector<sm::ForceBody> bodies = {by_id_at(1, RA), by_id_at(1, RB), by_id_at(2, RA), by_id_at(2, RB)};
    const std::array<std::uint32_t, 3> box = row.lat.box;
    const double u = std::ldexp(1.0, -24);
    double worst_ratio = 0.0;
    for (std::uint64_t T = 0; T <= 3; ++T) {
        INFO("T = " << T);
        if (T > 0) side.drv->run(1, "lean");
        const std::vector<float> out = side.drv->outgoing("f");
        double max_out = 0.0;
        for (const float f : out) max_out = std::max(max_out, std::fabs(static_cast<double>(f)));
        const std::vector<sm::ForceResult> r = side.drv->forces("f", bodies);
        REQUIRE(r.size() == 4);
        for (std::size_t b = 0; b < 2; ++b) {
            const sm::ForceResult& A = r[2 * b];
            const sm::ForceResult& B = r[2 * b + 1];
            INFO("body " << b + 1);
            REQUIRE(A.links > 0);
            CHECK(A.links == B.links);
            for (std::size_t k : {0u, 1u, 2u, 6u, 7u, 8u}) CHECK(A.raw[k] == B.raw[k]);
            for (const bool total : {true, false}) {
                const std::array<double, 3>& FA = total ? A.force : A.force_rel;
                const std::array<double, 3> d = {RB[0] - RA[0], RB[1] - RA[1], RB[2] - RA[2]};
                const std::array<double, 3> E = cross(d, FA);
                const double L = std::max({box[0] + 1.0 + std::max(RA[0], RB[0]), box[1] + 1.0 + std::max(RA[1], RB[1]), box[2] + 1.0 + std::max(RA[2], RB[2])});
                const double P = 2.0 * max_out + 0.05 + (total ? 0.25 : 0.0);
                const double st_min = std::min(A.s_torque, B.s_torque);
                const double N = static_cast<double>(A.links);
                for (std::size_t a = 0; a < 3; ++a) {
                    const double TA = total ? A.torque[a] : A.torque_rel[a], TB = total ? B.torque[a] : B.torque_rel[a];
                    const double bound = 2.0 * N * (4.0 * u * L * P + std::ldexp(1.0, -static_cast<int>(st_min))) + 1e-15 * (std::fabs(TA) + std::fabs(TB) + std::fabs(E[a]));
                    const double err = std::fabs((TA - TB) - E[a]);
                    CHECK(err <= bound);
                    worst_ratio = std::max(worst_ratio, err / bound);
                }
            }
        }
    }
    MESSAGE("largest error / bound of (T(R_A) - T(R_B)) - (R_B - R_A) x F: " << worst_ratio);
}

}

TEST_CASE("torque about two reference points differs by the force times the offset, within the derived rounding bound") {
    run_row("d2q9", "streaming.inplace", true);
    run_row("d3q19", "streaming.two_array", false);
}

TEST_CASE("torque of a mirror-symmetric body in a mirror-symmetric state is exactly 0 about its centre") {
    const m13::LatSpec lat{"d2q9", {16, 16, 1}};
    Geometry g;
    g.hs = m17c::blank_state(lat, 1.0f);
    g.body.assign(g.cells(), 0u);
    g.user.assign(g.cells(), 0u);
    const std::size_t N = g.cells();
    std::mt19937 gen(20261125);
    for (std::uint32_t y = 0; y < 16; ++y)
        for (std::uint32_t x = 0; x < 8; ++x) {
            const float rho = static_cast<float>(1.0 + 0.02 * (2.0 * turbolbm_m09b::uniform(gen) - 1.0));
            const float ux = static_cast<float>(0.03 * (2.0 * turbolbm_m09b::uniform(gen) - 1.0)), uy = static_cast<float>(0.03 * (2.0 * turbolbm_m09b::uniform(gen) - 1.0));
            const std::size_t a = g.index(x, y), b = g.index(15 - x, y);
            g.hs.rho[a] = g.hs.rho[b] = rho;
            g.hs.u[0 * N + a] = ux;
            g.hs.u[0 * N + b] = -ux;
            g.hs.u[1 * N + a] = g.hs.u[1 * N + b] = uy;
        }
    for (std::uint32_t y = 6; y <= 9; ++y)
        for (std::uint32_t x = 6; x <= 9; ++x) set_cell(g, g.index(x, y), m13::Kind::wall, 0u, 1u);
    m13::Row row{lat, m13::Coll::srt, md::Elem::f32, md::WallMode::one_step};
    md::ModelConfig cfg = m17c::without_force(m13::config_of(row, "streaming.inplace"));
    cfg.modules.push_back("observe.force");
    ForceSide side(std::move(cfg));
    side.load(g, false);
    side.drv->setup();
    sm::ForceBody centre, off;
    centre.user = off.user = 1;
    centre.R = std::array<double, 3>{7.5, 7.5, 0.0};
    off.R = std::array<double, 3>{6.5, 7.5, 0.0};
    const std::vector<sm::ForceResult> r = side.drv->forces("f", std::vector<sm::ForceBody>{centre, off});
    REQUIRE(r.size() == 2);
    CHECK(r[0].links > 0);
    MESSAGE("links " << r[0].links << ", F = (" << r[0].force[0] << ", " << r[0].force[1] << "), T_z about the centre " << r[0].torque[2] << ", about (6.5, 7.5) " << r[1].torque[2]);
    for (const std::size_t k : {0u, 3u, 4u, 5u, 6u, 9u, 10u, 11u}) {
        INFO("component " << k);
        CHECK(r[0].raw[k] == turbolbm::Fixed128{});
    }
    CHECK(!(r[0].raw[1] == turbolbm::Fixed128{}));
    CHECK(!(r[1].raw[5] == turbolbm::Fixed128{}));
}
