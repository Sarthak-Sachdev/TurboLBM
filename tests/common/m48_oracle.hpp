#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "m47_oracle.hpp"
#include "sim/lagrangian/particle_set.hpp"
#include "sim/lagrangian/spread_gather.hpp"

namespace turbolbm::test::m48 {

using namespace turbolbm::test::m47;
using turbolbm::sim::lagrangian::ParticleRecord;

struct HP {
    std::uint64_t id = 0;
    std::array<int, 3> i{};
    std::array<float, 3> s{};
    std::array<float, 3> F{};
    bool force_carrying = true;
    bool active = true;
};

inline ParticleRecord make_record(const HP& p) {
    ParticleRecord r{};
    r.id = p.id;
    r.index = {p.i[0], p.i[1], p.i[2]};
    r.offset = p.s;
    r.active = p.active ? 1 : 0;
    r.kind = p.force_carrying ? turbolbm::sim::lagrangian::kKindForceCarrying : turbolbm::sim::lagrangian::kKindTracer;
    r.force = p.F;
    return r;
}

inline HP make_hp(const ParticleRecord& r) {
    HP p;
    p.id = r.id;
    p.i = {r.index[0], r.index[1], r.index[2]};
    p.s = r.offset;
    p.F = r.force;
    p.force_carrying = r.kind == turbolbm::sim::lagrangian::kKindForceCarrying;
    p.active = r.active != 0;
    return p;
}

inline std::vector<int> offset_set(InterpKernel k) { return k == InterpKernel::phi2 ? std::vector<int>{0, 1} : std::vector<int>{-1, 0, 1, 2}; }

inline bool node_weight(const Domain& d, InterpKernel k, const HP& p, const std::array<int, 3>& j, float& w) {
    float wa[3] = {0, 0, 0};
    for (int a = 0; a < 3; ++a) {
        const AxisNodes ax = axis_nodes(k, p.i[a], p.s[a]);
        bool found = false;
        for (int m = 0; m < ax.count && !found; ++m) {
            const int nd = ax.node[m];
            const bool same = d.periodic[a] ? ((((nd - j[a]) % d.L[a]) + d.L[a]) % d.L[a]) == 0 : nd == j[a];
            if (same) {
                wa[a] = ax.wf[m];
                found = true;
            }
        }
        if (!found) return false;
    }
    w = (wa[0] * wa[1]) * wa[2];
    return w != 0.0f;
}

inline int bin_key(const Domain& d, int a, int i) {
    if (d.periodic[a]) return ((i % d.L[a]) + d.L[a]) % d.L[a];
    return std::min(std::max(i, 0), d.L[a] - 1);
}

inline std::vector<std::vector<int>> host_bins(const CellField& f, const std::vector<HP>& ps) {
    std::vector<int> order(ps.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ps[a].id < ps[b].id; });
    std::vector<std::vector<int>> bins(f.n());
    for (const int q : order) {
        const HP& p = ps[q];
        if (!p.active || !p.force_carrying) continue;
        bins[f.at(bin_key(f.dom, 0, p.i[0]), bin_key(f.dom, 1, p.i[1]), bin_key(f.dom, 2, p.i[2]))].push_back(q);
    }
    return bins;
}

inline std::vector<float> gather_ref_f32(const CellField& f, InterpKernel k, const std::vector<HP>& ps, std::vector<int> O = {}) {
    if (O.empty()) O = offset_set(k);
    const std::vector<std::vector<int>> bins = host_bins(f, ps);
    const std::size_t n = f.n();
    std::vector<float> out(3 * n, 0.0f);
    for (int z = 0; z < f.dom.L[2]; ++z)
        for (int y = 0; y < f.dom.L[1]; ++y)
            for (int x = 0; x < f.dom.L[0]; ++x) {
                if (f.cls_at(x, y, z) != CellClass::fluid) continue;
                const std::array<int, 3> j{x, y, z};
                float acc[3] = {0.0f, 0.0f, 0.0f};
                for (const int oz : O)
                    for (const int oy : O)
                        for (const int ox : O) {
                            const int o[3] = {ox, oy, oz};
                            int b[3];
                            bool inside = true;
                            for (int a = 0; a < 3; ++a) {
                                b[a] = j[a] - o[a];
                                if (f.dom.periodic[a]) b[a] = ((b[a] % f.dom.L[a]) + f.dom.L[a]) % f.dom.L[a];
                                else if (b[a] < 0 || b[a] >= f.dom.L[a]) inside = false;
                            }
                            if (!inside) continue;
                            for (const int q : bins[f.at(b[0], b[1], b[2])]) {
                                float w;
                                if (!node_weight(f.dom, k, ps[q], j, w)) continue;
                                for (int a = 0; a < 3; ++a) {
                                    const float c = w * ps[q].F[a];
                                    acc[a] = acc[a] + c;
                                }
                            }
                        }
                for (int a = 0; a < 3; ++a) out[a * n + f.at(x, y, z)] = acc[a];
            }
    return out;
}

inline std::vector<double> scatter_ref_d(const CellField& f, InterpKernel k, const std::vector<HP>& ps) {
    const std::size_t n = f.n();
    std::vector<double> out(3 * n, 0.0);
    for (const HP& p : ps) {
        if (!p.active || !p.force_carrying) continue;
        for (const Scatter& sc : scatter_nodes(f, k, p.i, p.s))
            for (int a = 0; a < 3; ++a) out[a * n + f.at(sc.cell[0], sc.cell[1], sc.cell[2])] += sc.w * static_cast<double>(p.F[a]);
    }
    return out;
}

inline std::vector<float> scatter_f32_in_order(const CellField& f, InterpKernel k, const std::vector<HP>& ps, const std::vector<int>& order) {
    const std::size_t n = f.n();
    std::vector<float> out(3 * n, 0.0f);
    for (const int q : order) {
        const HP& p = ps[q];
        if (!p.active || !p.force_carrying) continue;
        const AxisNodes ax[3] = {axis_nodes(k, p.i[0], p.s[0]), axis_nodes(k, p.i[1], p.s[1]), axis_nodes(k, p.i[2], p.s[2])};
        for (int jz = 0; jz < ax[2].count; ++jz)
            for (int jy = 0; jy < ax[1].count; ++jy)
                for (int jx = 0; jx < ax[0].count; ++jx) {
                    const float w = (ax[0].wf[jx] * ax[1].wf[jy]) * ax[2].wf[jz];
                    const NodeInfo ni = resolve_node(f.dom, {ax[0].node[jx], ax[1].node[jy], ax[2].node[jz]});
                    if (ni.outside || f.cls_at(ni.cell[0], ni.cell[1], ni.cell[2]) != CellClass::fluid) continue;
                    for (int a = 0; a < 3; ++a) {
                        const float c = w * p.F[a];
                        out[a * n + f.at(ni.cell[0], ni.cell[1], ni.cell[2])] += c;
                    }
                }
    }
    return out;
}

inline std::array<double, 3> lost_force_d(const CellField& f, InterpKernel k, const std::vector<HP>& ps) {
    std::array<double, 3> t{0, 0, 0};
    for (const HP& p : ps) {
        if (!p.active || !p.force_carrying) continue;
        const double share = lost_share_d(f, k, p.i, p.s);
        for (int a = 0; a < 3; ++a) t[a] += share * static_cast<double>(p.F[a]);
    }
    return t;
}

inline std::array<double, 3> force_sum(const std::vector<HP>& ps) {
    std::array<double, 3> t{0, 0, 0};
    for (const HP& p : ps)
        if (p.active && p.force_carrying)
            for (int a = 0; a < 3; ++a) t[a] += static_cast<double>(p.F[a]);
    return t;
}
inline std::array<double, 3> force_abs_sum(const std::vector<HP>& ps) {
    std::array<double, 3> t{0, 0, 0};
    for (const HP& p : ps)
        if (p.active && p.force_carrying)
            for (int a = 0; a < 3; ++a) t[a] += std::fabs(static_cast<double>(p.F[a]));
    return t;
}

template <class T>
inline std::array<double, 3> field_sum(const std::vector<T>& v) {
    const std::size_t n = v.size() / 3;
    std::array<double, 3> t{0, 0, 0};
    for (int a = 0; a < 3; ++a)
        for (std::size_t c = 0; c < n; ++c) t[a] += static_cast<double>(v[a * n + c]);
    return t;
}

inline double max_abs(const std::array<double, 3>& v) { return std::max({std::fabs(v[0]), std::fabs(v[1]), std::fabs(v[2])}); }

template <class A, class B>
inline double max_abs_diff(const std::vector<A>& a, const std::vector<B>& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    return m;
}

inline std::size_t differing_bits(const std::vector<float>& a, const std::vector<float>& b) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += bits_equal(a[i], b[i]) ? 0u : 1u;
    return n;
}

inline std::vector<HP> random_set(std::uint64_t seed, int n, const std::array<double, 3>& lo, const std::array<double, 3>& hi, double fscale = 1.0, int tracer_every = 0, int inactive_every = 0) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<HP> v;
    for (int q = 0; q < n; ++q) {
        HP p;
        p.id = static_cast<std::uint64_t>(q);
        for (int a = 0; a < 3; ++a) {
            const double xi = lo[a] + (hi[a] - lo[a]) * u01(g);
            p.i[a] = static_cast<int>(std::floor(xi));
            float s = static_cast<float>(xi - p.i[a]);
            if (s >= 1.0f) s = std::nextafter(1.0f, 0.0f);
            p.s[a] = s;
        }
        for (int a = 0; a < 3; ++a) p.F[a] = static_cast<float>(fscale * nd(g));
        p.force_carrying = !(tracer_every > 0 && q % tracer_every == tracer_every - 1);
        p.active = !(inactive_every > 0 && q % inactive_every == inactive_every - 1);
        v.push_back(p);
    }
    return v;
}

inline void fill_random_u(CellField& f, std::uint64_t seed, float amp) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<float> uf(-amp, amp);
    f.fill_u([&](int, int, int) { return std::array<float, 3>{uf(g), uf(g), uf(g)}; });
}

template <class T>
inline double dot_field(const CellField& f, const std::vector<T>& F) {
    const std::size_t n = f.n();
    double s = 0.0;
    for (std::size_t c = 0; c < n; ++c)
        for (int a = 0; a < 3; ++a) s += static_cast<double>(F[a * n + c]) * static_cast<double>(f.u[a * n + c]);
    return s;
}

inline double dot_particles(const CellField& f, InterpKernel k, const std::vector<HP>& ps) {
    double s = 0.0;
    for (const HP& p : ps) {
        if (!p.active || !p.force_carrying) continue;
        const std::array<double, 3> u = interp_d(f, k, p.i, p.s);
        for (int a = 0; a < 3; ++a) s += static_cast<double>(p.F[a]) * u[a];
    }
    return s;
}

inline std::array<float, 9> p6_offsets() {
    return {0.0f, std::numeric_limits<float>::denorm_min(), 5.9604645e-08f, 0.25f, std::nextafter(0.5f, 0.0f), 0.5f, std::nextafter(0.5f, 1.0f), 0.75f, std::nextafter(1.0f, 0.0f)};
}

inline std::vector<HP> p6_set(InterpKernel k, std::uint64_t seed) {
    const std::array<float, 9> L = p6_offsets();
    const std::vector<int> O = offset_set(k);
    std::mt19937_64 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<HP> v;
    std::uint64_t id = 0;
    for (const int oz : O)
        for (const int oy : O)
            for (const int ox : O)
                for (int a = 0; a < 5; ++a)
                    for (int b = 0; b < 4; ++b)
                        for (int c = 0; c < 3; ++c) {
                            HP p;
                            p.id = id++;
                            p.i = {6 - ox, 6 - oy, 6 - oz};
                            p.s = {L[3 * c], L[2 * b + 1], L[2 * a]};
                            p.F = {nd(g), nd(g), nd(g)};
                            v.push_back(p);
                        }
    return v;
}

}
