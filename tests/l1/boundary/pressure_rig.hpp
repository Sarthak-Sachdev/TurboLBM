#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "boundary_rig.hpp"
#include "pressure_mirror.hpp"

namespace turbolbm_m17d {

namespace m13 = turbolbm_m13b;
namespace md = turbolbm::model;
namespace m17c = turbolbm_m17c;

inline m13::Row pressure_row(const m13::LatSpec& lat, bool moving, bool local, bool eq, md::Elem storage = md::Elem::f32, m13::Coll coll = m13::Coll::srt) {
    m13::Row r{lat, coll, storage, md::WallMode::one_step};
    r.moving = moving;
    r.local = local;
    r.eq = eq;
    r.pressure = true;
    return r;
}

inline void pressure_densities(m13::HostState& hs) {
    std::mt19937 g(20261122);
    for (std::size_t n = 0; n < static_cast<std::size_t>(hs.n_cells); ++n)
        if (hs.kind[n] == m13::Kind::pressure) hs.rho[n] = static_cast<float>(1.0 + 0.01 * (2.0 * turbolbm_m09b::uniform(g) - 1.0));
}

inline std::vector<std::uint64_t> neighbours_of(const m13::HostState& hs, std::uint64_t n) {
    std::vector<std::uint64_t> v;
    for (int k = 1; k < hs.L->q; ++k) {
        const std::uint64_t m = md::neighbour_index(hs.block, *hs.L, n, k);
        if (m != n) v.push_back(m);
    }
    return v;
}

inline std::vector<std::uint64_t> outlet_list(const m13::HostState& hs) {
    std::vector<std::uint64_t> list;
    for (std::uint64_t n = 0; n < hs.n_cells; ++n) {
        if (hs.kind[n] != m13::Kind::fluid) continue;
        for (const std::uint64_t m : neighbours_of(hs, n))
            if (hs.kind[m] == m13::Kind::pressure) {
                list.push_back(n);
                break;
            }
    }
    return list;
}

inline std::vector<std::string> inert_warnings(const m13::HostState& hs) {
    std::size_t count = 0;
    std::uint64_t first = 0;
    for (std::uint64_t n = 0; n < hs.n_cells; ++n) {
        if (hs.kind[n] != m13::Kind::pressure) continue;
        bool fluid = false;
        for (const std::uint64_t m : neighbours_of(hs, n)) fluid = fluid || hs.kind[m] == m13::Kind::fluid;
        if (fluid) continue;
        if (count++ == 0) first = n;
    }
    if (count == 0) return {};
    const std::uint64_t nx = hs.block.owned[0], ny = hs.block.owned[1];
    return {"[CORE-31] " + std::to_string(count) + " pressure cell(s) without a fluid neighbour (inert), first at (" + std::to_string(first % nx) + ", " + std::to_string((first / nx) % ny) + ", " +
            std::to_string(first / (nx * ny)) + ")"};
}

inline std::vector<float> initial_payload(const m13::HostState& hs, const std::vector<std::uint64_t>& list) {
    const std::size_t E = list.size(), N = static_cast<std::size_t>(hs.n_cells);
    std::vector<float> p(3 * E, 0.0f);
    for (std::size_t e = 0; e < E; ++e)
        for (int a = 0; a < hs.L->dim; ++a) p[static_cast<std::size_t>(a) * E + e] = hs.u[static_cast<std::size_t>(a) * N + static_cast<std::size_t>(list[e])];
    return p;
}

struct Expected {
    std::vector<float> rho, u, d_term, e_term;
    std::vector<std::uint8_t> linked;
};

inline Expected mirror_step(const m13::HostState& hs, const std::vector<std::uint64_t>& list, const std::vector<float>& payload, const std::vector<float>& incoming, bool moving, bool local,
                            const std::array<float, 3>& F, bool flip_sign) {
    const turbolbm::Lattice& lat = *hs.L;
    const std::size_t N = static_cast<std::size_t>(hs.n_cells), E = list.size();
    const std::vector<std::uint8_t> adjacent = m17c::moving_adjacent_brute(hs);
    Expected e;
    e.rho.assign(N, 0.0f);
    e.u.assign(3 * N, 0.0f);
    e.d_term.assign(3 * N, 0.0f);
    e.e_term.assign(3 * N, 0.0f);
    e.linked.assign(N, 0u);
    for (std::uint64_t n = 0; n < hs.n_cells; ++n) {
        if (hs.kind[n] != m13::Kind::fluid) continue;
        float pop[27];
        for (int k = 0; k < lat.q; ++k) pop[k] = incoming[static_cast<std::size_t>(k) * N + static_cast<std::size_t>(n)];
        bool link[27] = {};
        float rho_w[27] = {};
        bool any = false;
        for (int k = 1; k < lat.q; ++k) {
            const std::uint64_t y = md::neighbour_index(hs.block, lat, n, m17c::opp(lat, k));
            link[k] = hs.kind[y] == m13::Kind::pressure;
            rho_w[k] = hs.rho[static_cast<std::size_t>(y)];
            any = any || link[k];
        }
        if (any) {
            const auto it = std::lower_bound(list.begin(), list.end(), n);
            REQUIRE((it != list.end() && *it == n));
            const std::size_t entry = static_cast<std::size_t>(it - list.begin());
            const float uw[3] = {payload[entry], payload[E + entry], payload[2 * E + entry]};
            pressure_incoming(lat, link, rho_w, uw, flip_sign, pop);
            e.linked[static_cast<std::size_t>(n)] = 1u;
        }
        if (moving && adjacent[n] != 0) {
            const float rho_wall = local ? m17c::wall_density(lat, pop) : 1.0f;
            bool mv[27] = {};
            float uwall[27][3] = {};
            for (int k = 1; k < lat.q; ++k) {
                const std::uint64_t y = md::neighbour_index(hs.block, lat, n, m17c::opp(lat, k));
                mv[k] = hs.kind[y] == m13::Kind::moving_wall;
                for (int a = 0; a < 3; ++a) uwall[k][a] = hs.u[static_cast<std::size_t>(a) * N + static_cast<std::size_t>(y)];
            }
            m17c::moving_wall(lat, local, rho_wall, mv, uwall, pop);
        }
        float rho, j[3], u[3], dt[3], et[3];
        m17c::moments(lat, pop, rho, j);
        m17c::velocity(j, rho, F.data(), u, dt, et);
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

inline std::size_t differing_cells(const m13::HostState& hs, const std::vector<float>& rho, const std::vector<float>& u, const Expected& e, bool only_linked = false) {
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    std::size_t bad = 0;
    for (std::size_t n = 0; n < N; ++n) {
        if (hs.kind[n] != m13::Kind::fluid) continue;
        if (only_linked && e.linked[n] == 0u) continue;
        bool differs = m17c::bits(rho[n]) != m17c::bits(e.rho[n]);
        for (int a = 0; a < hs.L->dim; ++a) {
            const std::size_t at = static_cast<std::size_t>(a) * N + n;
            differs = differs || !m17c::same_velocity(u[at], e.u[at], e.d_term[at], e.e_term[at]);
        }
        bad += differs ? 1u : 0u;
    }
    return bad;
}

inline std::size_t payload_vs_u(const m13::HostState& hs, const std::vector<std::uint64_t>& list, const std::vector<float>& payload, const std::vector<float>& u) {
    const std::size_t E = list.size(), N = static_cast<std::size_t>(hs.n_cells);
    std::size_t bad = 0;
    for (std::size_t e = 0; e < E; ++e) {
        for (int a = 0; a < hs.L->dim; ++a) bad += m17c::bits(payload[static_cast<std::size_t>(a) * E + e]) != m17c::bits(u[static_cast<std::size_t>(a) * N + static_cast<std::size_t>(list[e])]) ? 1u : 0u;
        for (int a = hs.L->dim; a < 3; ++a) bad += payload[static_cast<std::size_t>(a) * E + e] != 0.0f ? 1u : 0u;
    }
    return bad;
}

inline m13::HostState channel_state(const m13::LatSpec& lat, float rho_in, float rho_out) {
    m13::HostState hs = m17c::blank_state(lat, 1.0f);
    const std::uint32_t nx = lat.box[0], ny = lat.box[1], nz = lat.box[2];
    for (std::uint32_t z = 0; z < nz; ++z)
        for (std::uint32_t y = 0; y < ny; ++y)
            for (std::uint32_t x = 0; x < nx; ++x) {
                const std::size_t n = static_cast<std::size_t>(hs.block.owned_index(x, y, z));
                const bool wall = y == 0 || y == ny - 1 || (nz > 1 && (z == 0 || z == nz - 1));
                if (wall) {
                    hs.kind[n] = m13::Kind::wall;
                } else if (x == 0 || x == nx - 1) {
                    hs.kind[n] = m13::Kind::pressure;
                    hs.rho[n] = x == 0 ? rho_in : rho_out;
                }
            }
    return hs;
}

inline void stir(m13::HostState& hs) {
    std::mt19937 g(20261118);
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    for (std::size_t n = 0; n < N; ++n) {
        const double r = 1.0 + 0.004 * (2.0 * turbolbm_m09b::uniform(g) - 1.0);
        double u[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < hs.L->dim; ++a) u[a] = 0.02 * (2.0 * turbolbm_m09b::uniform(g) - 1.0);
        if (hs.kind[n] != m13::Kind::fluid) continue;
        hs.rho[n] = static_cast<float>(r);
        for (std::size_t a = 0; a < 3; ++a) hs.u[a * N + n] = static_cast<float>(u[a]);
    }
}

inline std::size_t payload_diff(m13::Pair& p) {
    return m13::differing(turbolbm_m09b::floats_of(p.prod().drv->read_field("outlet_u_prev")), turbolbm_m09b::floats_of(p.ref().drv->read_field("outlet_u_prev")));
}

inline void check_pair_with_payload(const m13::Row& row, const m13::HostState& hs) {
    INFO("row: " << m13::label(row));
    const std::vector<std::uint64_t> list = outlet_list(hs);
    REQUIRE(!list.empty());
    m13::Pair p(row, hs);
    p.setup();
    {
        INFO("t = 0");
        CHECK(p.incoming_diff() == 0);
        CHECK(payload_diff(p) == 0);
        const std::vector<float> got = turbolbm_m09b::floats_of(p.prod().drv->read_field("outlet_u_prev"));
        REQUIRE(got.size() == 3 * list.size());
        CHECK(m13::differing(got, initial_payload(hs, list)) == 0);
    }
    for (const std::uint64_t t : {1u, 2u, 3u, 100u}) {
        INFO("t = " << t);
        p.run_to(t);
        CHECK(p.incoming_diff() == 0);
        CHECK(p.outgoing_diff() == 0);
        CHECK(payload_diff(p) == 0);
        if (t == 3) {
            INFO("writing step at t = 3");
            CHECK(p.writing_diff() == 0);
            CHECK(payload_diff(p) == 0);
        }
    }
    {
        INFO("writing step at t = 100 (the steps after t = 3 are counted by the pair)");
        CHECK(p.writing_diff() == 0);
        CHECK(payload_diff(p) == 0);
    }
}

}
