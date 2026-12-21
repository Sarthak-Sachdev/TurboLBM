#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "model/lattice/lattice.hpp"
#include "model/model.hpp"

namespace turbolbm_m22a {

namespace md = turbolbm::model;

using Off = std::array<int, 3>;

inline int code_of(const Off& o) { return (o[0] + 1) + 3 * (o[1] + 1) + 9 * (o[2] + 1); }
inline Off neg(const Off& o) { return {-o[0], -o[1], -o[2]}; }

inline int order_of(const Off& o) { return (o[0] != 0) + (o[1] != 0) + (o[2] != 0); }

inline bool in_shape(int shape, const Off& o) { return order_of(o) >= 1 && order_of(o) <= shape + 1; }
inline int shape_index(md::HaloShape s) { return s == md::HaloShape::faces ? 0 : (s == md::HaloShape::faces_edges ? 1 : 2); }

inline std::vector<int> pairs_of(const turbolbm::Lattice& lat, const Off& o) {
    std::vector<int> r;
    for (int i = 1; i < lat.q; i += 2) {
        bool ok = true;
        for (int a = 0; a < 3; ++a)
            if (o[a] != 0 && lat.c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)] != o[a]) ok = false;
        if (ok) r.push_back(i);
    }
    return r;
}

inline void slots_ab(int i, unsigned Pn, int& a, int& b) {
    a = Pn == 0 ? i : i + 1;
    b = Pn == 0 ? i + 1 : i;
}

struct Layout {
    const turbolbm::Lattice* lat = nullptr;
    int h = 1;
    std::array<int, 3> nb{1, 1, 1};
    std::array<std::vector<int>, 3> ext;
    std::array<int, 3> G{};
    std::array<bool, 3> split{};
    struct Blk {
        std::array<int, 3> bc{}, N{}, org{}, pad{}, dim{};
        std::uint64_t cells = 0;
    };
    std::vector<Blk> blk;

    Layout(const turbolbm::Lattice& l, std::array<std::vector<int>, 3> extents, int halo) : lat(&l), h(halo), ext(std::move(extents)) {
        for (int a = 0; a < 3; ++a) {
            nb[a] = static_cast<int>(ext[a].size());
            split[a] = nb[a] > 1;
            G[a] = 0;
            for (int e : ext[a]) G[a] += e;
        }
        for (int z = 0; z < nb[2]; ++z)
            for (int y = 0; y < nb[1]; ++y)
                for (int x = 0; x < nb[0]; ++x) {
                    Blk b;
                    b.bc = {x, y, z};
                    for (int a = 0; a < 3; ++a) {
                        b.N[a] = ext[a][static_cast<std::size_t>(b.bc[a])];
                        b.org[a] = 0;
                        for (int k = 0; k < b.bc[a]; ++k) b.org[a] += ext[a][static_cast<std::size_t>(k)];
                        b.pad[a] = split[a] ? h : 0;
                        b.dim[a] = b.N[a] + 2 * b.pad[a];
                    }
                    b.cells = static_cast<std::uint64_t>(b.dim[0]) * static_cast<std::uint64_t>(b.dim[1]) * static_cast<std::uint64_t>(b.dim[2]);
                    blk.push_back(b);
                }
    }
    int count() const { return static_cast<int>(blk.size()); }
    int index_of(const std::array<int, 3>& bc) const { return bc[0] + nb[0] * (bc[1] + nb[1] * bc[2]); }
    md::BlockGeometry geometry(int b) const {
        const Blk& k = blk[static_cast<std::size_t>(b)];
        md::BlockGeometry g;
        g.owned = {static_cast<std::uint32_t>(k.N[0]), static_cast<std::uint32_t>(k.N[1]), static_cast<std::uint32_t>(k.N[2])};
        g.split = split;
        g.halo = static_cast<std::uint32_t>(h);
        return g;
    }
    std::uint64_t pidx(const Blk& k, std::array<int, 3> p) const {
        for (int a = 0; a < 3; ++a)
            if (!split[a]) p[a] = ((p[a] % k.dim[a]) + k.dim[a]) % k.dim[a];
        return static_cast<std::uint64_t>(p[0]) + static_cast<std::uint64_t>(k.dim[0]) * (static_cast<std::uint64_t>(p[1]) + static_cast<std::uint64_t>(k.dim[1]) * static_cast<std::uint64_t>(p[2]));
    }
    std::array<int, 3> global_of(const Blk& k, const std::array<int, 3>& p) const {
        std::array<int, 3> g{};
        for (int a = 0; a < 3; ++a) g[a] = (((k.org[a] + p[a] - k.pad[a]) % G[a]) + G[a]) % G[a];
        return g;
    }
    int owner_of(const std::array<int, 3>& g) const {
        std::array<int, 3> bc{};
        for (int a = 0; a < 3; ++a) {
            int lo = 0;
            for (int k = 0; k < nb[a]; ++k) {
                if (g[a] < lo + ext[a][static_cast<std::size_t>(k)]) {
                    bc[a] = k;
                    break;
                }
                lo += ext[a][static_cast<std::size_t>(k)];
            }
        }
        return index_of(bc);
    }
    std::array<int, 3> owned_pos(const Blk& k, const std::array<int, 3>& g) const {
        std::array<int, 3> p{};
        for (int a = 0; a < 3; ++a) p[a] = g[a] - k.org[a] + k.pad[a];
        return p;
    }
    int neighbour(int b, const Off& o) const {
        std::array<int, 3> bc = blk[static_cast<std::size_t>(b)].bc;
        for (int a = 0; a < 3; ++a) bc[a] = ((bc[a] + o[a]) % nb[a] + nb[a]) % nb[a];
        return index_of(bc);
    }
    std::vector<Off> offsets() const {
        std::vector<Off> r;
        for (int oz = -1; oz <= 1; ++oz)
            for (int oy = -1; oy <= 1; ++oy)
                for (int ox = -1; ox <= 1; ++ox) {
                    const Off o{ox, oy, oz};
                    if (order_of(o) == 0) continue;
                    bool ok = true;
                    for (int a = 0; a < 3; ++a)
                        if (o[a] != 0 && !split[a]) ok = false;
                    if (ok) r.push_back(o);
                }
        return r;
    }
    Off category(const Blk& k, const std::array<int, 3>& p) const {
        Off c{0, 0, 0};
        for (int a = 0; a < 3; ++a)
            if (split[a]) c[a] = p[a] < k.pad[a] ? -1 : (p[a] >= k.pad[a] + k.N[a] ? 1 : 0);
        return c;
    }
    template <class F>
    void each_padded(const Blk& k, F f) const {
        for (int z = 0; z < k.dim[2]; ++z)
            for (int y = 0; y < k.dim[1]; ++y)
                for (int x = 0; x < k.dim[0]; ++x) f(std::array<int, 3>{x, y, z});
    }
    std::vector<std::array<int, 3>> receive_cells(const Blk& k, const Off& o) const {
        std::vector<std::array<int, 3>> r;
        each_padded(k, [&](const std::array<int, 3>& p) {
            if (category(k, p) == o) r.push_back(p);
        });
        return r;
    }
    std::vector<std::array<int, 3>> send_cells(const Blk& k, const Off& o) const {
        std::vector<std::array<int, 3>> r;
        each_padded(k, [&](const std::array<int, 3>& p) {
            if (category(k, p) != Off{0, 0, 0}) return;
            for (int a = 0; a < 3; ++a) {
                if (o[a] == 1 && p[a] != k.pad[a] + k.N[a] - 1) return;
                if (o[a] == -1 && p[a] != k.pad[a]) return;
            }
            r.push_back(p);
        });
        return r;
    }
    bool owned_range(const Blk& k, const std::array<int, 3>& p) const {
        for (int a = 0; a < 3; ++a)
            if (split[a] && (p[a] < k.pad[a] || p[a] >= k.pad[a] + k.N[a])) return false;
        return true;
    }
};

inline std::uint32_t random_element(std::mt19937_64& rng, bool is16) {
    const std::uint32_t r = static_cast<std::uint32_t>(rng());
    if (is16) return r & 0xFFFFu;
    const std::uint32_t e = 1u + ((r >> 23) & 0xFFu) % 254u;
    return (r & 0x807FFFFFu) | (e << 23);
}

struct State {
    std::vector<std::vector<std::uint32_t>> slot;
    std::vector<std::vector<std::uint8_t>> wall;
};

struct CutLink {
    int bm = 0, bp = 0, i = 0;
    std::uint64_t nm = 0, g = 0, pl = 0;
};

inline std::vector<CutLink> cut_links(const Layout& L) {
    std::vector<CutLink> r;
    for (int b = 0; b < L.count(); ++b) {
        const Layout::Blk& k = L.blk[static_cast<std::size_t>(b)];
        for (int z = k.pad[2]; z < k.pad[2] + k.N[2]; ++z)
            for (int y = k.pad[1]; y < k.pad[1] + k.N[1]; ++y)
                for (int x = k.pad[0]; x < k.pad[0] + k.N[0]; ++x)
                    for (int i = 1; i < L.lat->q; i += 2) {
                        const std::array<int, 3> n{x, y, z};
                        std::array<int, 3> g = n;
                        std::array<int, 3> gl = L.global_of(k, n);
                        for (int a = 0; a < 3; ++a) {
                            g[a] += L.lat->c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)];
                            gl[a] = ((gl[a] + L.lat->c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)]) % L.G[a] + L.G[a]) % L.G[a];
                        }
                        const int bp = L.owner_of(gl);
                        if (bp == b) continue;
                        const Layout::Blk& kp = L.blk[static_cast<std::size_t>(bp)];
                        r.push_back(CutLink{b, bp, i, L.pidx(k, n), L.pidx(k, g), L.pidx(kp, L.owned_pos(kp, gl))});
                    }
    }
    return r;
}

inline State apply_transfers(const Layout& L, const State& s, const std::vector<CutLink>& links, bool one_step, unsigned Pn) {
    State out = s;
    for (const CutLink& c : links) {
        int a = 0, b = 0;
        slots_ab(c.i, Pn, a, b);
        const std::uint64_t Nm = L.blk[static_cast<std::size_t>(c.bm)].cells, Np = L.blk[static_cast<std::size_t>(c.bp)].cells;
        const auto& sm = s.slot[static_cast<std::size_t>(c.bm)];
        const auto& sp = s.slot[static_cast<std::size_t>(c.bp)];
        auto& om = out.slot[static_cast<std::size_t>(c.bm)];
        auto& op = out.slot[static_cast<std::size_t>(c.bp)];
        const std::uint64_t ia = static_cast<std::uint64_t>(a), ib = static_cast<std::uint64_t>(b);
        if (!one_step) {
            op[ib * Np + c.pl] = sm[ib * Nm + c.g];
            om[ia * Nm + c.g] = sp[ia * Np + c.pl];
        } else {
            const bool Wn = s.wall[static_cast<std::size_t>(c.bm)][c.nm] != 0;
            const bool Wg = s.wall[static_cast<std::size_t>(c.bm)][c.g] != 0;
            if (!Wn) {
                if (Wg) op[ia * Np + c.pl] = sm[ia * Nm + c.g];
                else op[ib * Np + c.pl] = sm[ib * Nm + c.g];
            }
            if (!Wg) om[ia * Nm + c.g] = sp[ia * Np + c.pl];
        }
    }
    return out;
}

inline std::vector<std::uint32_t> ref_message(const Layout& L, int b, const Off& o, const State& s, bool one_step, unsigned Pn) {
    const Layout::Blk& k = L.blk[static_cast<std::size_t>(b)];
    const auto& A = s.slot[static_cast<std::size_t>(b)];
    const auto& W = s.wall[static_cast<std::size_t>(b)];
    std::vector<std::uint32_t> m;
    for (int i : pairs_of(*L.lat, o))
        for (const auto& g : L.receive_cells(k, o)) {
            std::array<int, 3> n = g;
            for (int a = 0; a < 3; ++a) n[a] -= L.lat->c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)];
            if (!L.owned_range(k, n)) {
                m.push_back(0u);
                continue;
            }
            int a = 0, bb = 0;
            slots_ab(i, Pn, a, bb);
            const std::uint64_t gi = L.pidx(k, g), ni = L.pidx(k, n);
            std::uint32_t v;
            if (!one_step) v = A[static_cast<std::uint64_t>(bb) * k.cells + gi];
            else if (W[ni] != 0) v = 0u;
            else if (W[gi] != 0) v = A[static_cast<std::uint64_t>(a) * k.cells + gi];
            else v = A[static_cast<std::uint64_t>(bb) * k.cells + gi];
            m.push_back(v);
        }
    for (int i : pairs_of(*L.lat, neg(o)))
        for (const auto& P : L.send_cells(k, o)) {
            std::array<int, 3> mm = P;
            for (int a = 0; a < 3; ++a) mm[a] -= L.lat->c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)];
            bool valid = true;
            for (int a = 0; a < 3; ++a)
                if (L.split[a] && o[a] == 0 && (mm[a] < k.pad[a] || mm[a] >= k.pad[a] + k.N[a])) valid = false;
            if (!valid) {
                m.push_back(0u);
                continue;
            }
            int a = 0, bb = 0;
            slots_ab(i, Pn, a, bb);
            const std::uint64_t pi = L.pidx(k, P);
            m.push_back(one_step && W[pi] != 0 ? 0u : A[static_cast<std::uint64_t>(a) * k.cells + pi]);
        }
    return m;
}

}
