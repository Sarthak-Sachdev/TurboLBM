#include <doctest/doctest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "pressure_rig.hpp"

using namespace turbolbm_m17d;

namespace {

struct Shape {
    const char* lat;
    bool moving;
};

}

TEST_CASE("rule and outlet state against the host mirror: every lattice, f32, one_step, with and without boundary.moving_wall; payload and two steps; the mirror with +g differs") {
    const std::vector<Shape> rows = {{"d2q9", true}, {"d2q9", false}, {"d3q19", true}, {"d3q19", false}, {"d3q15", true}, {"d3q27", false}};
    CHECK(rows.size() == 6u);
    for (const Shape& sh : rows) {
        const m13::LatSpec& lat = m13::lat_spec(sh.lat);
        const m13::Row row = pressure_row(lat, sh.moving, sh.moving, false);
        INFO("row: " << m13::label(row));

        m13::HostState hs = m13::make_state(lat, sh.moving ? m13::Fractions{0.15, 0.05, 0.05, 0.0, true} : m13::Fractions{0.15, 0.0, 0.05, 0.0, false});
        pressure_densities(hs);
        const std::size_t N = static_cast<std::size_t>(hs.n_cells);
        const std::vector<std::uint64_t> list = outlet_list(hs);
        const std::size_t E = list.size();
        REQUIRE(E > 0);
        std::size_t pressure_cells = 0;
        for (const m13::Kind k : hs.kind) pressure_cells += k == m13::Kind::pressure ? 1u : 0u;
        REQUIRE(pressure_cells > 0);

        m13::Side side(m13::config_of(row, "streaming.inplace"));
        side.load(hs);
        side.drv->setup();
        CHECK(side.drv->warnings() == inert_warnings(hs));

        const std::vector<float> start = turbolbm_m09b::floats_of(side.drv->read_field("outlet_u_prev"));
        REQUIRE(start.size() == 3 * E);
        const std::vector<float> u0 = initial_payload(hs, list);
        CHECK(m13::differing(start, u0) == 0);

        const std::array<float, 3> F = m17c::force_floats(*hs.L);

        const std::vector<float> incoming0 = side.drv->incoming("f");
        REQUIRE(incoming0.size() == static_cast<std::size_t>(hs.L->q) * N);
        side.drv->run(1, "writing");
        const std::vector<float> rho1 = turbolbm_m09b::floats_of(side.drv->read_field("rho")), u1 = turbolbm_m09b::floats_of(side.drv->read_field("u"));
        REQUIRE(rho1.size() == N);
        REQUIRE(u1.size() == static_cast<std::size_t>(hs.L->dim) * N);
        const Expected step0 = mirror_step(hs, list, u0, incoming0, sh.moving, sh.moving, F, false);
        std::size_t linked = 0;
        for (const std::uint8_t l : step0.linked) linked += l;
        CHECK(linked > 0);
        CHECK(differing_cells(hs, rho1, u1, step0) == 0);
        const std::vector<float> payload1 = turbolbm_m09b::floats_of(side.drv->read_field("outlet_u_prev"));
        REQUIRE(payload1.size() == 3 * E);
        CHECK(payload_vs_u(hs, list, payload1, u1) == 0);

        const Expected flipped = mirror_step(hs, list, u0, incoming0, sh.moving, sh.moving, F, true);
        const std::size_t control = differing_cells(hs, rho1, u1, flipped);
        const std::size_t control_linked = differing_cells(hs, rho1, u1, flipped, true);
        MESSAGE(m13::label(row) << ": " << pressure_cells << " pressure cells, " << E << " listed cells, " << linked << " with a pressure link; negative control (+g): " << control << " cells differ, " << control_linked << " of them with a link");
        CHECK(control >= 1);
        CHECK(control_linked >= 1);

        const std::vector<float> incoming1 = side.drv->incoming("f");
        REQUIRE(incoming1.size() == static_cast<std::size_t>(hs.L->q) * N);
        side.drv->run(1, "writing");
        const std::vector<float> rho2 = turbolbm_m09b::floats_of(side.drv->read_field("rho")), u2 = turbolbm_m09b::floats_of(side.drv->read_field("u"));
        const Expected step1 = mirror_step(hs, list, payload1, incoming1, sh.moving, sh.moving, F, false);
        CHECK(differing_cells(hs, rho2, u2, step1) == 0);
        const std::vector<float> payload2 = turbolbm_m09b::floats_of(side.drv->read_field("outlet_u_prev"));
        REQUIRE(payload2.size() == 3 * E);
        CHECK(payload_vs_u(hs, list, payload2, u2) == 0);
        std::size_t moved = 0;
        for (std::size_t i = 0; i < payload2.size(); ++i) moved += m17c::bits(payload2[i]) != m17c::bits(payload1[i]) ? 1u : 0u;
        CHECK(moved > 0);
    }
}
