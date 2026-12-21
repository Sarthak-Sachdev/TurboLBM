#include <doctest/doctest.h>

#include <cstddef>
#include <random>
#include <string>
#include <vector>

#include "boundary_rig.hpp"

using namespace turbolbm_m17c;

namespace {

m13::HostState rest_state(const m13::LatSpec& lat) {
    m13::HostState hs = blank_state(lat, 1.0f);
    std::mt19937 g(20261118);
    for (std::size_t n = 0; n < static_cast<std::size_t>(hs.n_cells); ++n) {
        const double r = turbolbm_m09b::uniform(g);
        hs.kind[n] = r < 0.1 ? m13::Kind::wall : (r < 0.2 ? m13::Kind::moving_wall : (r < 0.3 ? m13::Kind::equilibrium : m13::Kind::fluid));
    }
    return hs;
}

struct Result {
    std::size_t nonzero_pops = 0, bad_cells = 0, pops = 0;
};

Result run_rest(const m13::Row& row, const m13::HostState& hs) {
    m13::Side side(without_force(m13::config_of(row, "streaming.inplace")));
    side.load(hs);
    side.drv->setup();
    side.drv->run(1, "writing");
    Result r;
    const std::vector<std::byte> raw = side.drv->read_field("f");
    REQUIRE(raw.size() % sizeof(float) == 0u);
    const std::vector<float> f = turbolbm_m09b::floats_of(raw);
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
    return r;
}

}

TEST_CASE("rest state (stationary, moving, equilibrium): every population stays 0.0f, rho 1 and u 0 at the updated cells; a moving wall at u_x = 1e-3 breaks it") {
    struct R {
        const char* lat;
        md::WallMode mode;
        bool local;
    };
    const std::vector<R> list = {{"d2q9", md::WallMode::one_step, false}, {"d3q15", md::WallMode::implicit, true}, {"d3q19", md::WallMode::one_step, true}, {"d3q27", md::WallMode::implicit, false}};
    for (const R& rw : list)
        {
            const m13::LatSpec& lat = m13::lat_spec(rw.lat);
            const md::WallMode mode = rw.mode;
            const Option opt = {rw.local ? "local" : "reference", rw.local};
            {
                const m13::Row row = boundary_row(lat, mode, opt.local, true);
                INFO("row: " << m13::label(row));
                const m13::HostState rest = rest_state(lat);
                const Result r = run_rest(row, rest);
                MESSAGE(m13::label(row) << ": " << r.nonzero_pops << " of " << r.pops << " populations non-zero, " << r.bad_cells << " updated cells with rho != 1 or u != 0");
                CHECK(r.pops == static_cast<std::size_t>(rest.L->q) * static_cast<std::size_t>(rest.n_cells));
                CHECK(r.nonzero_pops == 0);
                CHECK(r.bad_cells == 0);

                m13::HostState moved = rest;
                std::size_t chosen = static_cast<std::size_t>(moved.n_cells);
                for (std::size_t m = 0; m < static_cast<std::size_t>(moved.n_cells) && chosen == static_cast<std::size_t>(moved.n_cells); ++m) {
                    if (moved.kind[m] != m13::Kind::moving_wall) continue;
                    for (int k = 1; k < moved.L->q; ++k) {
                        const std::uint64_t nbr = md::neighbour_index(moved.block, *moved.L, m, k);
                        if (nbr != m && moved.kind[nbr] == m13::Kind::fluid && cvel(*moved.L, k, 0) != 0) {
                            chosen = m;
                            break;
                        }
                    }
                }
                REQUIRE(chosen < static_cast<std::size_t>(moved.n_cells));
                moved.u[chosen] = 1e-3f;
                const Result c = run_rest(row, moved);
                MESSAGE(m13::label(row) << ": negative control, " << c.nonzero_pops << " populations non-zero");
                CHECK(c.nonzero_pops >= 1);
            }
        }
}
