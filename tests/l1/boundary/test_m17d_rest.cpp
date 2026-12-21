#include <doctest/doctest.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "pressure_rig.hpp"

using namespace turbolbm_m17d;

namespace {

m13::HostState rest_state(const m13::LatSpec& lat) {
    m13::HostState hs = m17c::blank_state(lat, 1.0f);
    std::mt19937 g(20261118);
    for (std::size_t n = 0; n < static_cast<std::size_t>(hs.n_cells); ++n) {
        const double r = turbolbm_m09b::uniform(g);
        hs.kind[n] = r < 0.1 ? m13::Kind::wall : (r < 0.2 ? m13::Kind::moving_wall : (r < 0.3 ? m13::Kind::equilibrium : (r < 0.4 ? m13::Kind::pressure : m13::Kind::fluid)));
    }
    return hs;
}

struct Result {
    std::size_t nonzero_pops = 0, bad_cells = 0, pops = 0, nonzero_payload = 0, payload = 0;
};

Result run_rest(const m13::Row& row, const m13::HostState& hs) {
    m13::Side side(m17c::without_force(m13::config_of(row, "streaming.inplace")));
    side.load(hs);
    side.drv->setup();
    Result r;
    auto count_payload = [&]() {
        const std::vector<float> p = turbolbm_m09b::floats_of(side.drv->read_field("outlet_u_prev"));
        r.payload = p.size();
        r.nonzero_payload = 0;
        for (const float v : p) r.nonzero_payload += v != 0.0f ? 1u : 0u;
    };
    count_payload();
    const std::size_t after_setup = r.nonzero_payload;
    CHECK(after_setup == 0u);
    side.drv->run(1, "writing");
    const std::vector<float> f = turbolbm_m09b::floats_of(side.drv->read_field("f"));
    r.pops = f.size();
    for (const float v : f) r.nonzero_pops += v != 0.0f ? 1u : 0u;
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    const std::vector<float> rho = turbolbm_m09b::floats_of(side.drv->read_field("rho")), u = turbolbm_m09b::floats_of(side.drv->read_field("u"));
    REQUIRE(rho.size() == N);
    REQUIRE(u.size() == static_cast<std::size_t>(hs.L->dim) * N);
    for (std::size_t n = 0; n < N; ++n) {
        if (!hs.updated(n)) continue;
        bool bad = rho[n] != 1.0f;
        for (int a = 0; a < hs.L->dim; ++a) bad = bad || u[static_cast<std::size_t>(a) * N + n] != 0.0f;
        r.bad_cells += bad ? 1u : 0u;
    }
    count_payload();
    return r;
}

}

TEST_CASE("anti-bounce-back rest state: every population stays 0.0f, rho 1, u 0 and the payload 0 with pressure cells at rho 1; a pressure cell at rho_w = 1.001 breaks it") {
    struct R {
        const char* lat;
        bool local;
    };
    const std::vector<R> list = {{"d2q9", false}, {"d3q15", true}, {"d3q19", false}, {"d3q27", true}};
    for (const R& rw : list) {
        const m13::LatSpec& lat = m13::lat_spec(rw.lat);
        const m13::Row row = pressure_row(lat, true, rw.local, true);
        INFO("row: " << m13::label(row));
        const m13::HostState rest = rest_state(lat);
        const std::vector<std::uint64_t> members = outlet_list(rest);
        REQUIRE(!members.empty());
        const Result r = run_rest(row, rest);
        MESSAGE(m13::label(row) << ": " << r.nonzero_pops << " of " << r.pops << " populations non-zero, " << r.bad_cells << " updated cells with rho != 1 or u != 0, " << r.nonzero_payload << " of " << r.payload
                                << " payload values non-zero, " << members.size() << " listed cells");
        CHECK(r.pops == static_cast<std::size_t>(rest.L->q) * static_cast<std::size_t>(rest.n_cells));
        CHECK(r.nonzero_pops == 0);
        CHECK(r.bad_cells == 0);
        CHECK(r.payload == 3 * members.size());
        CHECK(r.nonzero_payload == 0);

        m13::HostState raised = rest;
        std::size_t chosen = static_cast<std::size_t>(raised.n_cells);
        for (std::size_t n = 0; n < static_cast<std::size_t>(raised.n_cells) && chosen == static_cast<std::size_t>(raised.n_cells); ++n) {
            if (raised.kind[n] != m13::Kind::pressure) continue;
            for (const std::uint64_t m : neighbours_of(raised, n))
                if (raised.kind[m] == m13::Kind::fluid) {
                    chosen = n;
                    break;
                }
        }
        REQUIRE(chosen < static_cast<std::size_t>(raised.n_cells));
        raised.rho[chosen] = 1.001f;
        const Result c = run_rest(row, raised);
        MESSAGE(m13::label(row) << ": negative control, " << c.nonzero_pops << " populations non-zero");
        CHECK(c.nonzero_pops >= 1);
    }
}
