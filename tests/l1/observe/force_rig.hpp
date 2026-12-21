#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../boundary/pressure_rig.hpp"
#include "force_mirror.hpp"
#include "reference/pair_rig.hpp"

namespace turbolbm_m19b {

struct Geometry {
    m13::HostState hs;
    std::vector<std::uint32_t> body, user;
    bool has_pressure = false;
    std::size_t cells() const { return static_cast<std::size_t>(hs.n_cells); }
    std::size_t index(std::uint32_t x, std::uint32_t y, std::uint32_t z = 0) const { return static_cast<std::size_t>(hs.block.owned_index(x, y, z)); }
    std::array<std::uint32_t, 3> coord(std::size_t n) const {
        const std::uint32_t nx = hs.lat.box[0], ny = hs.lat.box[1];
        return {static_cast<std::uint32_t>(n % nx), static_cast<std::uint32_t>((n / nx) % ny), static_cast<std::uint32_t>(n / (static_cast<std::size_t>(nx) * ny))};
    }
    std::vector<std::uint64_t> body_cells() const {
        std::vector<std::uint64_t> v;
        for (std::size_t n = 0; n < body.size(); ++n)
            if (body[n] != 0) v.push_back(n);
        return v;
    }
    std::size_t count(m13::Kind k) const { return static_cast<std::size_t>(std::count(hs.kind.begin(), hs.kind.end(), k)); }
};

inline Geometry blank_geometry(const m13::LatSpec& lat) {
    Geometry g;
    g.hs = m13::make_state(lat, m13::Fractions{0.0, 0.0, 0.0});
    g.body.assign(g.cells(), 0u);
    g.user.assign(g.cells(), 0u);
    return g;
}

inline std::array<float, 3> wall_velocity(int dim, const std::array<double, 3>& U, const std::array<double, 3>& Omega, const std::array<double, 3>& r) {
    std::array<double, 3> v = {U[0] + Omega[1] * r[2] - Omega[2] * r[1], U[1] + Omega[2] * r[0] - Omega[0] * r[2], U[2] + Omega[0] * r[1] - Omega[1] * r[0]};
    if (dim == 2) v[2] = 0.0;
    return {static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])};
}

inline void set_cell(Geometry& g, std::size_t n, m13::Kind k, std::uint32_t body, std::uint32_t user, const std::array<float, 3>& u = {0.0f, 0.0f, 0.0f}) {
    const std::size_t N = g.cells();
    g.hs.kind[n] = k;
    g.body[n] = body;
    g.user[n] = user;
    g.hs.rho[n] = 1.0f;
    for (std::size_t a = 0; a < 3; ++a) g.hs.u[a * N + n] = u[a];
}

inline void put_ball(Geometry& g, const std::array<double, 3>& c, double radius, std::uint32_t x_split, const std::array<double, 3>& U, const std::array<double, 3>& Omega, bool strict) {
    const std::array<std::uint32_t, 3> box = g.hs.lat.box;
    for (std::uint32_t z = 0; z < box[2]; ++z)
        for (std::uint32_t y = 0; y < box[1]; ++y)
            for (std::uint32_t x = 0; x < box[0]; ++x) {
                const double d2 = (x - c[0]) * (x - c[0]) + (y - c[1]) * (y - c[1]) + (g.hs.L->dim == 3 ? (z - c[2]) * (z - c[2]) : 0.0);
                if (strict ? !(d2 < radius * radius) : !(d2 <= radius * radius)) continue;
                const std::size_t n = g.index(x, y, z);
                if (x >= x_split) set_cell(g, n, m13::Kind::moving_wall, 1u, 0u, wall_velocity(g.hs.L->dim, U, Omega, {x - c[0], y - c[1], z - c[2]}));
                else set_cell(g, n, m13::Kind::wall, 1u, 0u);
            }
}

inline void put_block(Geometry& g, std::array<std::uint32_t, 3> lo, std::array<std::uint32_t, 3> hi, std::uint32_t id, std::uint32_t user, const std::array<float, 3>& u) {
    for (std::uint32_t z = lo[2]; z <= hi[2]; ++z)
        for (std::uint32_t y = lo[1]; y <= hi[1]; ++y)
            for (std::uint32_t x = lo[0]; x <= hi[0]; ++x) set_cell(g, g.index(x, y, z), m13::Kind::moving_wall, id, user, u);
}

inline Geometry box_geometry(const m13::LatSpec& lat, bool pressure) {
    Geometry g = blank_geometry(lat);
    const bool d3 = g.hs.L->dim == 3;
    const std::array<std::uint32_t, 3> box = lat.box;
    std::array<double, 3> c{}, U{0.01, -0.006, d3 ? 0.004 : 0.0}, Om{};
    double radius = 0.0;
    std::array<std::uint32_t, 3> b2lo{}, b2hi{};
    if (!d3) {
        c = {9.6, 9.7, 0.0};
        radius = 3.4;
        Om = {0.0, 0.0, 0.004};
        b2lo = {17, 14, 0};
        b2hi = {18, 15, 0};
    } else {
        c = {3.6, 4.6, 3.7};
        radius = 2.4;
        Om = {0.002, -0.003, 0.004};
        b2lo = {8, 6, 4};
        b2hi = {9, 7, 5};
    }
    (void)box;
    put_ball(g, c, radius, static_cast<std::uint32_t>(std::ceil(c[0])), U, Om, false);
    put_block(g, b2lo, b2hi, 2u, 1u, {-0.02f, 0.015f, d3 ? 0.01f : 0.0f});
    std::mt19937 gen(20261124);
    for (std::size_t n = 0; n < g.cells(); ++n)
        if (g.hs.kind[n] == m13::Kind::fluid && turbolbm_m09b::uniform(gen) < 0.10) set_cell(g, n, m13::Kind::wall, 0u, 1u);
    if (pressure) {
        std::vector<std::size_t> cand;
        for (std::size_t n = 0; n < g.cells(); ++n) {
            if (g.hs.kind[n] != m13::Kind::fluid) continue;
            const std::array<std::uint32_t, 3> p = g.coord(n);
            const double d = std::sqrt((p[0] - c[0]) * (p[0] - c[0]) + (p[1] - c[1]) * (p[1] - c[1]) + (d3 ? (p[2] - c[2]) * (p[2] - c[2]) : 0.0));
            if (d > radius && d <= radius + 2.0) cand.push_back(n);
        }
        turbolbm_m09b::shuffle(gen, cand);
        const std::size_t want = static_cast<std::size_t>(std::llround(0.03 * static_cast<double>(g.cells())));
        REQUIRE(cand.size() >= want);
        for (std::size_t i = 0; i < want; ++i) {
            set_cell(g, cand[i], m13::Kind::pressure, 0u, 0u);
            g.hs.rho[cand[i]] = static_cast<float>(1.0 + 0.004 * (turbolbm_m09b::uniform(gen) - 0.5));
        }
        g.has_pressure = true;
    }
    return g;
}

inline Geometry x2_geometry(const m13::LatSpec& lat, std::uint32_t seed) {
    Geometry g = blank_geometry(lat);
    const bool d3 = g.hs.L->dim == 3;
    std::mt19937 gen(seed);
    std::array<double, 3> c{}, U{0.01, -0.006, d3 ? 0.004 : 0.0}, Om{};
    double radius = 0.0, ring = 0.0;
    std::uint32_t split = 0;
    if (!d3) {
        c = {6.6, 5.7, 0.0};
        radius = 2.9;
        ring = 4.4;
        split = 7;
        Om = {0.0, 0.0, 0.004};
    } else {
        c = {5.3, 4.5, 3.6};
        radius = 2.4;
        ring = 3.4;
        split = 6;
        Om = {0.002, -0.003, 0.004};
    }
    put_ball(g, c, radius, split, U, Om, true);
    if (!d3) put_block(g, {6, 11, 0}, {7, 12, 0}, 2u, 0u, {-0.02f, 0.015f, 0.0f});
    else put_block(g, {8, 6, 4}, {9, 7, 5}, 2u, 0u, {-0.02f, 0.015f, 0.01f});
    const std::array<std::uint32_t, 3> box = lat.box;
    for (std::uint32_t z = 0; z < box[2]; ++z)
        for (std::uint32_t y = 0; y < box[1]; ++y)
            for (std::uint32_t x = 0; x < box[0]; ++x) {
                const bool w = !d3 ? (x == 12 && y >= 2 && y <= 4) : (x == 10 && y >= 2 && y <= 4 && z >= 2 && z <= 4);
                if (w && g.hs.kind[g.index(x, y, z)] == m13::Kind::fluid) set_cell(g, g.index(x, y, z), m13::Kind::wall, 0u, 0u);
            }
    for (std::size_t n = 0; n < g.cells(); ++n) {
        const std::array<std::uint32_t, 3> p = g.coord(n);
        const double d = std::sqrt((p[0] - c[0]) * (p[0] - c[0]) + (p[1] - c[1]) * (p[1] - c[1]) + (d3 ? (p[2] - c[2]) * (p[2] - c[2]) : 0.0));
        const bool in_ring = std::fabs(d - ring) < 0.5 && turbolbm_m09b::uniform(gen) < 0.35;
        const bool on_line = !d3 ? (p[1] == 9 && p[0] >= 8 && p[0] <= 10) : (p[1] == 8 && p[2] == 1 && p[0] >= 6 && p[0] <= 9);
        if ((in_ring || on_line) && g.hs.kind[n] == m13::Kind::fluid) {
            set_cell(g, n, m13::Kind::pressure, 0u, 0u);
            g.hs.rho[n] = static_cast<float>(1.0 + 0.004 * (turbolbm_m09b::uniform(gen) - 0.5));
            g.has_pressure = true;
        }
    }
    return g;
}

inline Geometry walled_geometry(const m13::LatSpec& lat) {
    Geometry g;
    g.hs = m13::make_state(lat, m13::Fractions{0.15, 0.0, 0.0});
    g.body.assign(g.cells(), 0u);
    g.user.assign(g.cells(), 0u);
    for (std::size_t n = 0; n < g.cells(); ++n)
        if (g.hs.kind[n] == m13::Kind::wall) g.user[n] = 1u;
    return g;
}

inline md::ModelConfig force_config(const m13::Row& row, const char* streaming, bool body_ids = true) {
    md::ModelConfig cfg = m13::config_of(row, streaming);
    cfg.modules.push_back("observe.force");
    if (body_ids) cfg.modules.push_back("observe.body_ids");
    return cfg;
}

class ForceSide {
public:
    explicit ForceSide(md::ModelConfig cfg, sm::DriverOptions options = {}) : options_(options) {
        be::Device& dev = be::test_device();
        built = std::make_unique<sm::BuiltModel>(sm::build_model(dev, m13::modules(), std::move(cfg)));
        new_driver();
    }
    void new_driver() {
        drv.reset();
        drv = std::make_unique<sm::Driver>(be::test_device(), *built, sm::prototype_schedule(built->source, built->active, built->config), options_);
    }
    bool has_module(const std::string& m) const { return std::find(built->config.modules.begin(), built->config.modules.end(), m) != built->config.modules.end(); }

    void load(const Geometry& g, bool with_list = true) {
        const md::BitGroup* kind = built->registry.celltypes.find("kind");
        const md::BitGroup* user = built->registry.celltypes.find("user");
        REQUIRE(kind != nullptr);
        REQUIRE(user != nullptr);
        turbolbm_m09b::State s(g.cells());
        for (std::size_t n = 0; n < g.cells(); ++n) {
            s.celltype[n] = kind->code(m13::kind_name(g.hs.kind[n]));
            if (g.user[n] != 0u) s.celltype[n] |= user->code("u" + std::to_string(g.user[n]));
        }
        s.rho = g.hs.rho;
        s.u.assign(g.hs.u.begin(), g.hs.u.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(g.hs.L->dim) * g.cells()));
        turbolbm_m09b::load_state(*drv, *built, s);
        if (with_list) set_ids(g);
    }
    void set_ids(const Geometry& g) {
        const std::vector<std::uint64_t> cells = g.body_cells();
        std::vector<std::uint32_t> ids;
        for (const std::uint64_t n : cells) ids.push_back(g.body[static_cast<std::size_t>(n)]);
        std::vector<std::byte> payload(ids.size() * sizeof(std::uint32_t));
        if (!ids.empty()) std::memcpy(payload.data(), ids.data(), payload.size());
        drv->set_sparse_list("body_id", cells, payload);
    }

    MirrorInput gather(const Geometry& g) {
        MirrorInput in;
        in.hs = &g.hs;
        in.body = &g.body;
        in.user = &g.user;
        in.outgoing = drv->outgoing("f");
        in.incoming = drv->incoming("f");
        in.rho = turbolbm_m09b::floats_of(drv->read_field("rho"));
        in.u = turbolbm_m09b::floats_of(drv->read_field("u"));
        if (g.has_pressure) {
            in.outlet = turbolbm_m09b::floats_of(drv->read_field("outlet_u_prev"));
            in.outlet_list = m17d::outlet_list(g.hs);
        }
        return in;
    }

    std::unique_ptr<sm::BuiltModel> built;
    std::unique_ptr<sm::Driver> drv;

private:
    sm::DriverOptions options_;
};

inline std::array<double, 3> effective_R(const Geometry& g, const sm::ForceBody& b) {
    if (b.R) return *b.R;
    const std::optional<std::array<double, 3>> c = centroid_of(g.hs, g.body, b.id);
    REQUIRE(c.has_value());
    return *c;
}

struct Check {
    bool equal = false;
    MirrorResult want;
    int s_t = 0;
};
inline Check check_body(const sm::ForceResult& got, const MirrorInput& in, const Geometry& g, const sm::ForceBody& b, const MirrorOptions& opt, std::uint64_t T) {
    Check c;
    const std::array<double, 3> Rd = effective_R(g, b);
    const std::array<float, 3> Rf = {static_cast<float>(Rd[0]), static_cast<float>(Rd[1]), static_cast<float>(Rd[2])};
    c.s_t = torque_scale(g.hs.block.owned, Rd);
    c.want = mirror_force(in, b, Rf, c.s_t, opt);
    c.equal = same(got, c.want) && got.step == T && got.s_torque == c.s_t && got.R == Rf && derived_consistent(got);
    return c;
}

}
