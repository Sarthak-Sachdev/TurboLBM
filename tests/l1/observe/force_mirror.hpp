#pragma once

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "../boundary/boundary_rig.hpp"
#include "../boundary/pressure_mirror.hpp"
#include "base/exact_sum.hpp"
#include "sim/core/driver.hpp"

namespace turbolbm_m19b {

namespace be = turbolbm::backend;
namespace m13 = turbolbm_m13b;
namespace m17c = turbolbm_m17c;
namespace m17d = turbolbm_m17d;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

struct MirrorInput {
    const m13::HostState* hs = nullptr;
    const std::vector<std::uint32_t>* body = nullptr;
    const std::vector<std::uint32_t>* user = nullptr;
    std::vector<float> outgoing, incoming;
    std::vector<float> rho, u;
    std::vector<float> outlet;
    std::vector<std::uint64_t> outlet_list;
};

struct MirrorOptions {
    bool moving_module = true;
    bool local = false;
    bool pressure = false;
    bool ctl_conventional = false;
    bool ctl_rw_one = false;
};

struct MirrorResult {
    std::array<turbolbm::Fixed128, 12> raw{};
    std::uint64_t links = 0;
    std::uint64_t bad = 0;
};

inline bool same(const sm::ForceResult& got, const MirrorResult& want) {
    if (got.links != want.links || want.bad != 0) return false;
    for (std::size_t c = 0; c < 12; ++c)
        if (!(got.raw[c] == want.raw[c])) return false;
    return true;
}

inline int torque_scale(const std::array<std::uint32_t, 3>& owned, const std::array<double, 3>& R) {
    double L = 0.0;
    for (std::size_t a = 0; a < 3; ++a) L = std::max(L, static_cast<double>(owned[a]) + 1.0 + std::ceil(std::fabs(R[a])));
    return turbolbm::exact_scale(8.0 * L);
}

inline std::optional<std::array<double, 3>> centroid_of(const m13::HostState& hs, const std::vector<std::uint32_t>& body, std::uint32_t id) {
    std::array<std::int64_t, 3> sum{0, 0, 0};
    std::int64_t count = 0;
    const std::uint64_t nx = hs.lat.box[0], ny = hs.lat.box[1];
    for (std::uint64_t n = 0; n < hs.n_cells; ++n) {
        if (body[n] != id) continue;
        sum[0] += static_cast<std::int64_t>(n % nx);
        sum[1] += static_cast<std::int64_t>((n / nx) % ny);
        sum[2] += static_cast<std::int64_t>(n / (nx * ny));
        ++count;
    }
    if (count == 0) return std::nullopt;
    return std::array<double, 3>{static_cast<double>(sum[0]) / static_cast<double>(count), static_cast<double>(sum[1]) / static_cast<double>(count), static_cast<double>(sum[2]) / static_cast<double>(count)};
}

namespace detail {

inline float cf(const turbolbm::Lattice& lat, int k, int a) { return static_cast<float>(lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]); }

inline void add_fx(turbolbm::Fixed128& acc, std::uint64_t& bad, float v, int s) {
    const std::optional<std::int64_t> f = turbolbm::to_fixed(static_cast<double>(v), s);
    if (!f) {
        ++bad;
        return;
    }
    acc.add(*f);
}

}

inline MirrorResult mirror_force(const MirrorInput& in, const sm::ForceBody& sel, const std::array<float, 3>& R, int s_t, const MirrorOptions& opt) {
    const m13::HostState& hs = *in.hs;
    const turbolbm::Lattice& lat = *hs.L;
    const std::size_t N = static_cast<std::size_t>(hs.n_cells);
    const std::uint64_t nx = hs.lat.box[0], ny = hs.lat.box[1];
    const int s_f = 60;
    const std::vector<std::uint8_t> adjacent = m17c::moving_adjacent_brute(hs);
    MirrorResult res;
    for (std::uint64_t n = 0; n < hs.n_cells; ++n) {
        if (hs.kind[n] != m13::Kind::fluid) continue;
        std::uint64_t nbr[27] = {};
        bool b[27] = {};
        bool any = false;
        for (int i = 1; i < lat.q; ++i) {
            nbr[i] = md::neighbour_index(hs.block, lat, n, i);
            const m13::Kind kd = hs.kind[nbr[i]];
            const bool wall = kd == m13::Kind::wall || kd == m13::Kind::moving_wall;
            const bool selected = sel.user != 0 ? (*in.user)[nbr[i]] == sel.user : (*in.body)[nbr[i]] == sel.id;
            b[i] = wall && selected;
            any = any || b[i];
        }
        if (!any) continue;

        float po[27];
        for (int k = 0; k < lat.q; ++k) po[k] = in.outgoing[static_cast<std::size_t>(k) * N + static_cast<std::size_t>(n)];
        float rw = 1.0f;
        if (opt.local && !opt.ctl_rw_one) {
            float pop[27];
            for (int k = 0; k < lat.q; ++k) pop[k] = in.incoming[static_cast<std::size_t>(k) * N + static_cast<std::size_t>(n)];
            if (opt.pressure) {
                bool link[27] = {};
                float rho_w[27] = {};
                bool anyp = false;
                for (int k = 1; k < lat.q; ++k) {
                    const std::uint64_t y = md::neighbour_index(hs.block, lat, n, m17c::opp(lat, k));
                    link[k] = hs.kind[y] == m13::Kind::pressure;
                    rho_w[k] = in.rho[static_cast<std::size_t>(y)];
                    anyp = anyp || link[k];
                }
                if (anyp) {
                    const auto it = std::lower_bound(in.outlet_list.begin(), in.outlet_list.end(), n);
                    const std::size_t E = in.outlet_list.size();
                    const std::size_t e = static_cast<std::size_t>(it - in.outlet_list.begin());
                    const bool listed = it != in.outlet_list.end() && *it == n && in.outlet.size() == 3 * E;
                    float uw[3] = {0.0f, 0.0f, 0.0f};
                    if (listed)
                        for (std::size_t a = 0; a < 3; ++a) uw[a] = in.outlet[a * E + e];
                    m17d::pressure_incoming(lat, link, rho_w, uw, false, pop);
                }
            }
            if (adjacent[n] != 0) rw = m17c::wall_density(lat, pop);
        }

        const float rx0 = static_cast<float>(n % nx), ry0 = static_cast<float>((n / nx) % ny), rz0 = static_cast<float>(n / (nx * ny));
        const float x0[3] = {rx0, ry0, rz0};
        for (int i = 1; i < lat.q; ++i) {
            if (!b[i]) continue;
            const float cx = detail::cf(lat, i, 0), cy = detail::cf(lat, i, 1), cz = detail::cf(lat, i, 2);
            float ux = 0.0f, uy = 0.0f, uz = 0.0f;
            if (opt.moving_module && hs.kind[nbr[i]] == m13::Kind::moving_wall) {
                ux = in.u[0 * N + static_cast<std::size_t>(nbr[i])];
                uy = in.u[1 * N + static_cast<std::size_t>(nbr[i])];
                if (lat.dim == 3) uz = in.u[2 * N + static_cast<std::size_t>(nbr[i])];
            }
            const float fo = po[i];
            const float cp0 = cx * ux;
            const float cp1 = cy * uy;
            const float cp01 = cp0 + cp1;
            const float cp2 = cz * uz;
            const float cu = cp01 + cp2;
            const float w = m17c::wf(lat, i);
            const float a6 = 6.0f * w;
            const float a6r = a6 * rw;
            const float bb = a6r * cu;
            const float fb = fo - bb;
            const float sp = fo + fb;
            const float dm = fo - fb;
            const float sx = sp * cx, sy = sp * cy, sz = sp * cz;
            const float dx = dm * ux, dy = dm * uy, dz = dm * uz;
            const float px = opt.ctl_conventional ? sx : sx - dx;
            const float py = opt.ctl_conventional ? sy : sy - dy;
            const float pz = opt.ctl_conventional ? sz : sz - dz;
            const float hx = 0.5f * cx, hy = 0.5f * cy, hz = 0.5f * cz;
            const float gx = x0[0] + hx, gy = x0[1] + hy, gz = x0[2] + hz;
            const float rx = gx - R[0];
            const float ry = gy - R[1];
            const float rz = gz - R[2];
            const float t1 = ry * pz, t2 = rz * py;
            const float tx = t1 - t2;
            const float t3 = rz * px, t4 = rx * pz;
            const float ty = t3 - t4;
            const float t5 = rx * py, t6 = ry * px;
            const float tz = t5 - t6;
            const float w2 = 2.0f * w;
            const float wx = w2 * cx, wy = w2 * cy, wz = w2 * cz;
            const float u1 = ry * wz, u2 = rz * wy;
            const float tw_x = u1 - u2;
            const float u3 = rz * wx, u4 = rx * wz;
            const float tw_y = u3 - u4;
            const float u5 = rx * wy, u6 = ry * wx;
            const float tw_z = u5 - u6;
            detail::add_fx(res.raw[0], res.bad, px, s_f);
            detail::add_fx(res.raw[1], res.bad, py, s_f);
            detail::add_fx(res.raw[2], res.bad, pz, s_f);
            detail::add_fx(res.raw[3], res.bad, tx, s_t);
            detail::add_fx(res.raw[4], res.bad, ty, s_t);
            detail::add_fx(res.raw[5], res.bad, tz, s_t);
            detail::add_fx(res.raw[6], res.bad, wx, s_f);
            detail::add_fx(res.raw[7], res.bad, wy, s_f);
            detail::add_fx(res.raw[8], res.bad, wz, s_f);
            detail::add_fx(res.raw[9], res.bad, tw_x, s_t);
            detail::add_fx(res.raw[10], res.bad, tw_y, s_t);
            detail::add_fx(res.raw[11], res.bad, tw_z, s_t);
            ++res.links;
        }
    }
    return res;
}

inline bool derived_consistent(const sm::ForceResult& r) {
    for (std::size_t a = 0; a < 3; ++a) {
        turbolbm::Fixed128 f = r.raw[a];
        f += r.raw[6 + a];
        turbolbm::Fixed128 t = r.raw[3 + a];
        t += r.raw[9 + a];
        if (r.force[a] != f.to_double(60) || r.torque[a] != t.to_double(r.s_torque)) return false;
        if (r.force_rel[a] != r.raw[a].to_double(60) || r.torque_rel[a] != r.raw[3 + a].to_double(r.s_torque)) return false;
    }
    return r.s_force == 60;
}

}
