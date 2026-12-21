#include <doctest/doctest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "boundary_rig.hpp"

using namespace turbolbm_m17c;

namespace {

struct Expected {
    std::vector<float> rho, u, d_term, e_term;
};

Expected mirror(const m13::HostState& hs, const std::vector<float>& incoming, bool local, bool with_c, const std::array<float, 3>& F) {
    const turbolbm::Lattice& lat = *hs.L;
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    const std::vector<std::uint8_t> adjacent = moving_adjacent_brute(hs);
    Expected e;
    e.rho.assign(N, 0.0f);
    e.u.assign(3 * N, 0.0f);
    e.d_term.assign(3 * N, 0.0f);
    e.e_term.assign(3 * N, 0.0f);
    for (std::uint64_t n = 0; n < hs.n_cells; ++n) {
        if (hs.kind[n] != m13::Kind::fluid) continue;
        float pop[27];
        for (int k = 0; k < lat.q; ++k) pop[k] = incoming[static_cast<std::size_t>(k) * N + static_cast<std::size_t>(n)];
        if (adjacent[n] != 0 && with_c) {
            const float rho_w = local ? wall_density(lat, pop) : 1.0f;
            bool moving[27] = {};
            float uw[27][3] = {};
            for (int k = 1; k < lat.q; ++k) {
                const std::uint64_t y = md::neighbour_index(hs.block, lat, n, opp(lat, k));
                moving[k] = hs.kind[y] == m13::Kind::moving_wall;
                for (int a = 0; a < 3; ++a) uw[k][a] = hs.u[static_cast<std::size_t>(a) * N + static_cast<std::size_t>(y)];
            }
            moving_wall(lat, local, rho_w, moving, uw, pop);
        }
        float rho, j[3], u[3], dt[3], et[3];
        moments(lat, pop, rho, j);
        velocity(j, rho, F.data(), u, dt, et);
        e.rho[static_cast<std::size_t>(n)] = rho;
        for (int a = 0; a < 3; ++a) {
            const std::size_t at = static_cast<std::size_t>(a) * N + static_cast<std::size_t>(n);
            e.u[at] = u[a];
            e.d_term[at] = dt[a];
            e.e_term[at] = et[a];
        }
    }
    return e;
}

std::size_t differing_cells(const m13::HostState& hs, const std::vector<float>& rho, const std::vector<float>& u, const Expected& e) {
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    std::size_t bad = 0;
    for (std::size_t n = 0; n < N; ++n) {
        if (hs.kind[n] != m13::Kind::fluid) continue;
        bool differs = bits(rho[n]) != bits(e.rho[n]);
        for (int a = 0; a < hs.L->dim; ++a) differs = differs || !same_velocity(u[static_cast<std::size_t>(a) * N + n], e.u[static_cast<std::size_t>(a) * N + n], e.d_term[static_cast<std::size_t>(a) * N + n], e.e_term[static_cast<std::size_t>(a) * N + n]);
        bad += differs ? 1u : 0u;
    }
    return bad;
}

}

TEST_CASE("moving-wall rule against the host mirror: every lattice, f32, one_step and implicit, both options; the moving_adjacent bits equal the rule; the mirror without (c) differs") {
    struct R {
        const char* lat;
        md::WallMode mode;
        bool local;
    };
    std::vector<R> list;
    for (const char* n : {"d2q9", "d3q19"}) list.insert(list.end(), {{n, md::WallMode::one_step, false}, {n, md::WallMode::implicit, true}});
    for (const char* n : {"d3q15", "d3q27"}) list.insert(list.end(), {{n, md::WallMode::one_step, true}, {n, md::WallMode::implicit, false}});
    CHECK(list.size() == 8u);
    for (const R& r : list)
        {
            const m13::LatSpec& lat = m13::lat_spec(r.lat);
            const md::WallMode mode = r.mode;
            const Option opt = {r.local ? "local" : "reference", r.local};
            {
                const m13::Row row = boundary_row(lat, mode, opt.local, false);
                INFO("row: " << m13::label(row));
                const m13::HostState hs = m13::make_state(lat, m13::Fractions{0.15, 0.05, 0.0, 0.0, true});
                const std::size_t N = static_cast<std::size_t>(hs.n_cells);

                m13::Side side(m13::config_of(row, "streaming.inplace"));
                side.load(hs);
                side.drv->setup();

                const std::vector<std::uint32_t> words = read_words(side);
                REQUIRE(words.size() == N);
                const md::BitGroup* tag = side.built->registry.celltypes.find("moving_adjacent");
                const md::BitGroup* kind = side.built->registry.celltypes.find("kind");
                REQUIRE(tag != nullptr);
                REQUIRE(kind != nullptr);
                const std::vector<std::uint8_t> brute = moving_adjacent_brute(hs);
                std::size_t tag_bad = 0, kind_bad = 0, tagged = 0;
                for (std::size_t n = 0; n < N; ++n) {
                    const bool bit = (words[n] & tag->mask()) != 0u;
                    tag_bad += bit != (brute[n] != 0u) ? 1u : 0u;
                    tagged += brute[n] != 0u ? 1u : 0u;
                    kind_bad += (words[n] & kind->mask()) != kind->code(m13::kind_name(hs.kind[n])) ? 1u : 0u;
                }
                CHECK(tag_bad == 0);
                CHECK(kind_bad == 0);
                CHECK(tagged > 0);

                const std::vector<float> incoming = side.drv->incoming("f");
                REQUIRE(incoming.size() == static_cast<std::size_t>(hs.L->q) * N);
                side.drv->run(1, "writing");
                const std::vector<float> rho = turbolbm_m09b::floats_of(side.drv->read_field("rho")), u = turbolbm_m09b::floats_of(side.drv->read_field("u"));
                REQUIRE(rho.size() == N);
                REQUIRE(u.size() == static_cast<std::size_t>(hs.L->dim) * N);

                const std::array<float, 3> F = force_floats(*hs.L);
                const Expected with_c = mirror(hs, incoming, opt.local, true, F);
                const std::size_t bad = differing_cells(hs, rho, u, with_c);
                CHECK(bad == 0);

                const Expected without_c = mirror(hs, incoming, opt.local, false, F);
                const std::size_t control = differing_cells(hs, rho, u, without_c);
                MESSAGE(m13::label(row) << ": " << tagged << " cells carry moving_adjacent; negative control (mirror without (c)): " << control << " cells differ");
                CHECK(control >= 1);
            }
        }
}
