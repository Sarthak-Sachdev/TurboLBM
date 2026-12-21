#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "model/free_surface/init.hpp"
#include "model/lattice/lattice.hpp"
#include "npz.hpp"

namespace turbolbm::test::m54 {

using turbolbm::model::fs::FsInitGrid;
using turbolbm::model::fs::FsInitReport;
using turbolbm::model::fs::FsKind;
using turbolbm::model::fs::fs_initialise;

constexpr std::uint8_t PN = 0, PF = 1, PI = 2, PG = 3;

using Dims = std::array<std::uint32_t, 3>;

inline std::size_t cells_of(const Dims& d) { return static_cast<std::size_t>(d[0]) * d[1] * d[2]; }
inline std::size_t index_of(const Dims& d, std::uint32_t x, std::uint32_t y, std::uint32_t z) { return x + static_cast<std::size_t>(d[0]) * (y + static_cast<std::size_t>(d[1]) * z); }
inline std::array<std::uint32_t, 3> coords_of(const Dims& d, std::size_t n) {
    return {static_cast<std::uint32_t>(n % d[0]), static_cast<std::uint32_t>((n / d[0]) % d[1]), static_cast<std::uint32_t>(n / (static_cast<std::size_t>(d[0]) * d[1]))};
}
inline std::string cell_text(const Dims& d, std::size_t n) {
    const auto c = coords_of(d, n);
    return "(" + std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " + std::to_string(c[2]) + ")";
}

inline FsInitGrid make_grid(const Dims& dims, std::array<bool, 3> periodic, const char* lattice, std::vector<float> phi_in, std::vector<FsKind> kind = {}) {
    const std::size_t N = cells_of(dims);
    FsInitGrid g;
    g.dims = dims;
    g.periodic = periodic;
    g.lattice = lattice;
    g.fill_level = std::move(phi_in);
    g.kind = kind.empty() ? std::vector<FsKind>(N, FsKind::managed) : std::move(kind);
    g.rho.assign(N, 1.0f);
    g.u.assign(3 * N, 0.0f);
    g.sigma = 0.0;
    g.phase.assign(N, 0xEE);
    g.mass.assign(N, -7.0f);
    g.excess_mass.assign(N, 5.0f);
    return g;
}

inline std::vector<FsKind> closed_box_kind(const Dims& d) {
    std::vector<FsKind> k(cells_of(d), FsKind::managed);
    for (std::uint32_t z = 0; z < d[2]; ++z)
        for (std::uint32_t y = 0; y < d[1]; ++y)
            for (std::uint32_t x = 0; x < d[0]; ++x)
                if (x == 0 || y == 0 || z == 0 || x + 1 == d[0] || y + 1 == d[1] || z + 1 == d[2]) k[index_of(d, x, y, z)] = FsKind::wall;
    return k;
}

template <class F>
inline void for_neighbours(const Dims& d, const std::array<bool, 3>& periodic, const turbolbm::Lattice& lat, std::size_t n, F&& f) {
    const auto c = coords_of(d, n);
    for (int k = 1; k < lat.q; ++k) {
        std::int64_t p[3];
        bool ok = true;
        for (int a = 0; a < 3; ++a) {
            p[a] = static_cast<std::int64_t>(c[static_cast<std::size_t>(a)]) + lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)];
            const std::int64_t L = d[static_cast<std::size_t>(a)];
            if (p[a] < 0 || p[a] >= L) {
                if (periodic[static_cast<std::size_t>(a)]) p[a] = (p[a] % L + L) % L;
                else ok = false;
            }
        }
        if (ok) f(k, index_of(d, static_cast<std::uint32_t>(p[0]), static_cast<std::uint32_t>(p[1]), static_cast<std::uint32_t>(p[2])));
    }
}

struct Ref {
    std::vector<std::uint8_t> phase;
    std::vector<float> phi, mass, excess_mass, rho;
    std::vector<float> u;
    std::uint64_t nF = 0, nI = 0, nG = 0, repaired = 0, clamped = 0, snapped = 0, no_fluid = 0;
    std::array<std::int64_t, 3> lo{-1, -1, -1}, hi{-1, -1, -1};
    double snapped_signed = 0.0, snapped_abs = 0.0, sum_phi = 0.0, m_tot = 0.0;
};

inline Ref ref_init(const FsInitGrid& g, bool skip_repair = false) {
    const turbolbm::Lattice& lat = turbolbm::lattice(g.lattice);
    const std::size_t N = cells_of(g.dims);
    Ref r;
    r.phase.assign(N, PN);
    r.phi.assign(N, 0.0f);
    r.mass.assign(N, 0.0f);
    r.excess_mass.assign(N, 0.0f);
    r.rho = g.rho;
    r.u = g.u;
    for (std::size_t n = 0; n < N; ++n) {
        if (g.kind[n] != FsKind::managed) continue;
        double v = static_cast<double>(g.fill_level[n]);
        if (v < 0.0 || v > 1.0) { ++r.clamped; v = std::min(std::max(v, 0.0), 1.0); }
        if (v >= 1.0 - 1e-6) { r.phase[n] = PF; r.phi[n] = 1.0f; }
        else if (v <= 1e-6) { r.phase[n] = PG; r.phi[n] = 0.0f; }
        else { r.phase[n] = PI; r.phi[n] = static_cast<float>(v); }
        if (v > 0.0 && v < 1.0 && r.phase[n] != PI) {
            ++r.snapped;
            r.snapped_signed += static_cast<double>(r.phi[n]) - v;
            r.snapped_abs += std::fabs(static_cast<double>(r.phi[n]) - v);
        }
    }
    if (!skip_repair) {
        const std::vector<std::uint8_t> before = r.phase;
        for (std::size_t n = 0; n < N; ++n) {
            if (before[n] != PF) continue;
            bool gas = false;
            for_neighbours(g.dims, g.periodic, lat, n, [&](int, std::size_t m) { gas = gas || before[m] == PG; });
            if (gas) { r.phase[n] = PI; ++r.repaired; }
        }
    }
    for (std::size_t n = 0; n < N; ++n) {
        if (r.phase[n] == PI) {
            bool fluid = false;
            for_neighbours(g.dims, g.periodic, lat, n, [&](int, std::size_t m) { fluid = fluid || r.phase[m] == PF || g.kind[m] == FsKind::prescribed; });
            if (!fluid) {
                ++r.no_fluid;
                const auto c = coords_of(g.dims, n);
                for (std::size_t a = 0; a < 3; ++a) {
                    r.lo[a] = r.no_fluid == 1 ? c[a] : std::min<std::int64_t>(r.lo[a], c[a]);
                    r.hi[a] = r.no_fluid == 1 ? c[a] : std::max<std::int64_t>(r.hi[a], c[a]);
                }
            }
        }
        if (r.phase[n] == PF) ++r.nF;
        if (r.phase[n] == PI) ++r.nI;
        if (r.phase[n] == PG) {
            ++r.nG;
            r.rho[n] = 1.0f;
            for (std::size_t a = 0; a < 3; ++a) r.u[a * N + n] = 0.0f;
        }
        if (r.phase[n] == PF || r.phase[n] == PI) {
            r.mass[n] = g.rho[n] * r.phi[n];
            r.sum_phi += static_cast<double>(r.phi[n]) * static_cast<double>(g.rho[n]);
        }
        r.m_tot += static_cast<double>(r.mass[n]);
    }
    return r;
}

inline std::size_t inv1_violations(const Dims& d, const std::array<bool, 3>& periodic, const char* lattice, const std::vector<std::uint8_t>& phase) {
    const turbolbm::Lattice& lat = turbolbm::lattice(lattice);
    std::size_t bad = 0;
    for (std::size_t n = 0; n < phase.size(); ++n) {
        if (phase[n] != PF) continue;
        bool gas = false;
        for_neighbours(d, periodic, lat, n, [&](int, std::size_t m) { gas = gas || phase[m] == PG; });
        bad += gas ? 1u : 0u;
    }
    return bad;
}

inline std::string oracle_path() { return std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/m5_4_init.npz"; }

struct Frozen {
    std::vector<float> phi_in, phi, mass;
    std::vector<std::uint8_t> kind, phase;
    std::vector<std::int64_t> counts;
    double sum_phi_rho = 0.0, sum_mass = 0.0;
};

inline Frozen load_frozen(const Npz& z, const std::string& name) {
    Frozen f;
    f.phi_in = z.at(name + "_phi_in").as<float>();
    f.phi = z.at(name + "_phi").as<float>();
    f.mass = z.at(name + "_mass").as<float>();
    f.kind = z.at(name + "_kind").as<std::uint8_t>();
    f.phase = z.at(name + "_phase").as<std::uint8_t>();
    f.counts = z.at(name + "_counts").as<std::int64_t>();
    const auto s = z.at(name + "_sums_bits").as<std::int64_t>();
    f.sum_phi_rho = std::bit_cast<double>(s.at(0));
    f.sum_mass = std::bit_cast<double>(s.at(1));
    return f;
}

inline FsInitGrid grid_of(const Frozen& f, const char* lattice = "d3q19") {
    const Dims d{8, 8, 8};
    std::vector<FsKind> kind(f.kind.size());
    for (std::size_t n = 0; n < kind.size(); ++n) kind[n] = f.kind[n] == 0 ? FsKind::managed : FsKind::wall;
    return make_grid(d, {true, true, true}, lattice, f.phi_in, kind);
}

struct Lcg {
    std::uint64_t s;
    explicit Lcg(std::uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
    std::uint32_t next() { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return static_cast<std::uint32_t>(s >> 33); }
    double unif() { return (static_cast<double>(next()) + 0.5) / 2147483648.0; }
};

}
