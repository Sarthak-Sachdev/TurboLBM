#include "model/free_surface/init.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <thread>

#include "base/error.hpp"
#include "model/lattice/lattice.hpp"

namespace turbolbm::model::fs {

namespace {

constexpr std::uint8_t kNone = 0, kF = 1, kI = 2, kG = 3;
constexpr std::size_t kChunk = 1u << 16;

[[noreturn]] void refuse(const std::string& text) { throw Error(ErrorKind::Configuration, text); }

std::string cell_text(const std::array<std::uint32_t, 3>& d, std::size_t n) {
    const std::size_t nx = d[0], ny = d[1];
    return "(" + std::to_string(n % nx) + ", " + std::to_string((n / nx) % ny) + ", " + std::to_string(n / (nx * ny)) + ")";
}

template <class F>
void parallel_chunks(std::size_t chunks, F&& f) {
    const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
    const std::size_t nt = std::min(hw, chunks);
    if (nt <= 1) {
        for (std::size_t c = 0; c < chunks; ++c) f(c);
        return;
    }
    std::atomic<std::size_t> next{0};
    std::exception_ptr failure;
    std::atomic<bool> failed{false};
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (std::size_t t = 0; t < nt; ++t)
        pool.emplace_back([&] {
            try {
                for (std::size_t c = next.fetch_add(1); c < chunks && !failed.load(); c = next.fetch_add(1)) f(c);
            } catch (...) {
                if (!failed.exchange(true)) failure = std::current_exception();
            }
        });
    for (std::thread& th : pool) th.join();
    if (failure) std::rethrow_exception(failure);
}

struct Topo {
    std::array<std::int64_t, 3> d;
    std::array<bool, 3> per;
    std::vector<std::array<int, 3>> off;
    std::size_t cells;

    template <class F>
    void each(std::int64_t x, std::int64_t y, std::int64_t z, F&& f) const {
        for (const std::array<int, 3>& o : off) {
            std::int64_t p[3] = {x + o[0], y + o[1], z + o[2]};
            bool ok = true;
            for (int a = 0; a < 3; ++a) {
                if (p[a] < 0 || p[a] >= d[static_cast<std::size_t>(a)]) {
                    if (per[static_cast<std::size_t>(a)]) p[a] = (p[a] + d[static_cast<std::size_t>(a)]) % d[static_cast<std::size_t>(a)];
                    else ok = false;
                }
            }
            if (ok) f(static_cast<std::size_t>(p[0] + d[0] * (p[1] + d[1] * p[2])));
        }
    }

    template <class F>
    void cells_of(std::size_t lo, std::size_t hi, F&& f) const {
        std::int64_t x = static_cast<std::int64_t>(lo % static_cast<std::size_t>(d[0]));
        std::int64_t y = static_cast<std::int64_t>((lo / static_cast<std::size_t>(d[0])) % static_cast<std::size_t>(d[1]));
        std::int64_t z = static_cast<std::int64_t>(lo / (static_cast<std::size_t>(d[0]) * static_cast<std::size_t>(d[1])));
        for (std::size_t n = lo; n < hi; ++n) {
            f(n, x, y, z);
            if (++x == d[0]) {
                x = 0;
                if (++y == d[1]) {
                    y = 0;
                    ++z;
                }
            }
        }
    }
};

struct StageA {
    std::uint64_t clamped = 0, snapped = 0;
    double volume = 0.0;
    std::size_t first_bad = std::numeric_limits<std::size_t>::max();
};

struct StageC {
    std::uint64_t nF = 0, nI = 0, nG = 0, no_fluid = 0;
    std::array<std::int64_t, 3> lo{}, hi{};
    double sum_phi = 0.0, m_tot = 0.0;
};

struct StageD {
    std::size_t inv1 = std::numeric_limits<std::size_t>::max(), inv5 = inv1, outer = inv1;
};

}

FsInitReport fs_initialise(FsInitGrid& g) {
    const turbolbm::Lattice& lat = turbolbm::lattice(g.lattice);
    if (lat.dim != 3)
        refuse("FS-1: the free-surface module needs a three-dimensional lattice, got '" + g.lattice + "'");
    if (g.dims[0] == 0 || g.dims[1] == 0 || g.dims[2] == 0) throw Error(ErrorKind::InvalidArgument, "fs_initialise: an empty grid");
    const std::size_t N = static_cast<std::size_t>(g.dims[0]) * g.dims[1] * g.dims[2];
    if (g.kind.size() != N || g.fill_level.size() != N || g.rho.size() != N || g.u.size() != 3 * N)
        throw Error(ErrorKind::InvalidArgument, "fs_initialise: an input array does not have the size of the grid (" + std::to_string(N) + " cells)");
    if (!(g.sigma >= 0.0 && g.sigma < 1.0 / 6.0))
        refuse("FS-45: surface tension sigma = " + std::to_string(g.sigma) + " is outside [0, 1/6)");
    const bool path_b = !g.phase_in.empty();
    if (path_b) {
        if (g.phase_in.size() != N) throw Error(ErrorKind::InvalidArgument, "FS-4 S1 path B: the types given by the user do not have the size of the grid (" + std::to_string(N) + " cells)");
        for (std::size_t n = 0; n < N; ++n)
            if (g.phase_in[n] > kG)
                throw Error(ErrorKind::InvalidArgument, "FS-4 S1 path B: the type of cell " + cell_text(g.dims, n) + " is " + std::to_string(g.phase_in[n]) + "; the types are 0 (unset, gas), 1 (F), 2 (I), 3 (G)");
    }

    Topo topo{{g.dims[0], g.dims[1], g.dims[2]}, g.periodic, {}, N};
    for (int k = 1; k < lat.q; ++k) topo.off.push_back(lat.c[static_cast<std::size_t>(k)]);
    const std::size_t chunks = (N + kChunk - 1) / kChunk;
    const auto range = [&](std::size_t c) { return std::pair<std::size_t, std::size_t>{c * kChunk, std::min(N, (c + 1) * kChunk)}; };

    FsInitReport rep;
    g.phase.assign(N, kNone);
    g.mass.assign(N, 0.0f);
    g.excess_mass.assign(N, 0.0f);

    std::vector<StageA> a(chunks);
    parallel_chunks(chunks, [&](std::size_t c) {
        const auto [lo, hi] = range(c);
        StageA& s = a[c];
        for (std::size_t n = lo; n < hi; ++n) {
            if (g.kind[n] != FsKind::managed) {
                g.phase[n] = kNone;
                g.fill_level[n] = 0.0f;
                continue;
            }
            if (path_b) {
                const std::uint8_t t = g.phase_in[n];
                const float v = g.fill_level[n];
                g.phase[n] = t == kF || t == kI ? t : kG;
                g.fill_level[n] = t == kF ? 1.0f : (t == kI ? (v > 0.0f && v < 1.0f ? v : 0.5f) : 0.0f);
                continue;
            }
            double v = static_cast<double>(g.fill_level[n]);
            if (std::isnan(v)) {
                s.first_bad = std::min(s.first_bad, n);
                continue;
            }
            if (v < 0.0 || v > 1.0) {
                ++s.clamped;
                v = std::min(std::max(v, 0.0), 1.0);
            }
            if (v >= 1.0 - 1e-6) {
                g.phase[n] = kF;
                g.fill_level[n] = 1.0f;
            } else if (v <= 1e-6) {
                g.phase[n] = kG;
                g.fill_level[n] = 0.0f;
            } else {
                g.phase[n] = kI;
                g.fill_level[n] = static_cast<float>(v);
            }
            if (v > 0.0 && v < 1.0 && g.phase[n] != kI) {
                ++s.snapped;
                s.volume += static_cast<double>(g.fill_level[n]) - v;
            }
        }
    });
    std::size_t first_bad = std::numeric_limits<std::size_t>::max();
    for (const StageA& s : a) {
        rep.clamped_input += s.clamped;
        rep.snapped_cells += s.snapped;
        rep.snapped_volume += s.volume;
        first_bad = std::min(first_bad, s.first_bad);
    }
    if (first_bad != std::numeric_limits<std::size_t>::max())
        refuse("FS-4 S1: the fill level of cell " + cell_text(g.dims, first_bad) + " is not a number");

    if (!g.skip_repair_for_test && g.repair == FsRepair::demote) {
        const std::vector<std::uint8_t> before = g.phase;
        std::vector<std::uint64_t> demoted(chunks, 0);
        parallel_chunks(chunks, [&](std::size_t c) {
            const auto [lo, hi] = range(c);
            topo.cells_of(lo, hi, [&](std::size_t n, std::int64_t x, std::int64_t y, std::int64_t z) {
                if (before[n] != kF) return;
                bool gas = false;
                topo.each(x, y, z, [&](std::size_t m) { gas = gas || before[m] == kG; });
                if (gas) {
                    g.phase[n] = kI;
                    ++demoted[c];
                }
            });
        });
        for (const std::uint64_t d : demoted) rep.repaired += d;
    }
    if (!g.skip_repair_for_test && g.repair == FsRepair::promote) {
        const std::vector<std::uint8_t> before = g.phase;
        std::vector<std::uint64_t> promoted(chunks, 0);
        std::vector<double> added(chunks, 0.0);
        parallel_chunks(chunks, [&](std::size_t c) {
            const auto [lo, hi] = range(c);
            topo.cells_of(lo, hi, [&](std::size_t n, std::int64_t x, std::int64_t y, std::int64_t z) {
                if (before[n] != kG) return;
                std::size_t k = 0;
                double rho = 0.0, u[3] = {0.0, 0.0, 0.0};
                topo.each(x, y, z, [&](std::size_t m) {
                    if (before[m] != kF) return;
                    ++k;
                    rho += static_cast<double>(g.rho[m]);
                    for (std::size_t a = 0; a < 3; ++a) u[a] += static_cast<double>(g.u[a * N + m]);
                });
                if (k == 0) return;
                g.phase[n] = kI;
                g.fill_level[n] = 0.5f;
                g.rho[n] = static_cast<float>(rho / static_cast<double>(k));
                for (std::size_t a = 0; a < 3; ++a) g.u[a * N + n] = static_cast<float>(u[a] / static_cast<double>(k));
                ++promoted[c];
                added[c] += 0.5 * static_cast<double>(g.rho[n]);
            });
        });
        for (std::size_t c = 0; c < chunks; ++c) {
            rep.promoted += promoted[c];
            rep.added_mass += added[c];
        }
    }

    std::vector<StageC> cs(chunks);
    parallel_chunks(chunks, [&](std::size_t c) {
        const auto [lo, hi] = range(c);
        StageC& s = cs[c];
        topo.cells_of(lo, hi, [&](std::size_t n, std::int64_t x, std::int64_t y, std::int64_t z) {
            const std::uint8_t p = g.phase[n];
            if (p == kNone) return;
            if (p == kI) {
                bool fluid = false;
                topo.each(x, y, z, [&](std::size_t m) { fluid = fluid || g.phase[m] == kF || g.kind[m] == FsKind::prescribed; });
                if (!fluid) {
                    const std::array<std::int64_t, 3> at{x, y, z};
                    for (std::size_t k = 0; k < 3; ++k) {
                        s.lo[k] = s.no_fluid == 0 ? at[k] : std::min(s.lo[k], at[k]);
                        s.hi[k] = s.no_fluid == 0 ? at[k] : std::max(s.hi[k], at[k]);
                    }
                    ++s.no_fluid;
                }
            }
            if (p == kF) ++s.nF;
            if (p == kI) ++s.nI;
            if (p == kG) {
                ++s.nG;
                g.rho[n] = 1.0f;
                for (std::size_t k = 0; k < 3; ++k) g.u[k * N + n] = 0.0f;
            } else {
                g.mass[n] = g.rho[n] * g.fill_level[n];
                s.sum_phi += static_cast<double>(g.fill_level[n]) * static_cast<double>(g.rho[n]);
            }
            s.m_tot += static_cast<double>(g.mass[n]);
        });
    });
    for (const StageC& s : cs) {
        rep.n_fluid += s.nF;
        rep.n_interface += s.nI;
        rep.n_gas += s.nG;
        rep.sum_phi += s.sum_phi;
        rep.m_tot += s.m_tot;
        if (s.no_fluid == 0) continue;
        for (std::size_t k = 0; k < 3; ++k) {
            rep.warn_lo[k] = rep.no_fluid_neighbour == 0 ? s.lo[k] : std::min(rep.warn_lo[k], s.lo[k]);
            rep.warn_hi[k] = rep.no_fluid_neighbour == 0 ? s.hi[k] : std::max(rep.warn_hi[k], s.hi[k]);
        }
        rep.no_fluid_neighbour += s.no_fluid;
    }

    if (!g.skip_checks_for_test) {
        std::vector<StageD> ds(chunks);
        parallel_chunks(chunks, [&](std::size_t c) {
            const auto [lo, hi] = range(c);
            StageD& s = ds[c];
            topo.cells_of(lo, hi, [&](std::size_t n, std::int64_t x, std::int64_t y, std::int64_t z) {
                if (g.kind[n] == FsKind::managed) {
                    const std::int64_t at[3] = {x, y, z};
                    for (std::size_t k = 0; k < 3; ++k)
                        if (!g.periodic[k] && (at[k] == 0 || at[k] == topo.d[k] - 1)) {
                            s.outer = std::min(s.outer, n);
                            break;
                        }
                }
                const std::uint8_t p = g.phase[n];
                if (p == kF && s.inv1 > n) topo.each(x, y, z, [&](std::size_t m) { if (g.phase[m] == kG) s.inv1 = std::min(s.inv1, n); });
                if (p == kG && s.inv5 > n) topo.each(x, y, z, [&](std::size_t m) { if (g.kind[m] == FsKind::prescribed) s.inv5 = std::min(s.inv5, n); });
            });
        });
        StageD first;
        for (const StageD& s : ds) {
            first.inv1 = std::min(first.inv1, s.inv1);
            first.inv5 = std::min(first.inv5, s.inv5);
            first.outer = std::min(first.outer, s.outer);
        }
        const std::size_t none = std::numeric_limits<std::size_t>::max();
        if (first.inv1 != none) refuse("INV-1 (S5, FS-4): the fluid cell " + cell_text(g.dims, first.inv1) + " has a gas cell in its velocity-set neighbourhood");
        if (first.inv5 != none) refuse("INV-5 and FS-52 (S5): the gas cell " + cell_text(g.dims, first.inv5) + " has a prescribed-equilibrium cell in its velocity-set neighbourhood");
        if (first.outer != none)
            refuse("FS-40 (S5): the managed cell " + cell_text(g.dims, first.outer) + " lies in the outermost layer of a non-periodic face, which must consist of wall or prescribed-equilibrium cells");
    }
    return rep;
}

std::string fs_init_warning(const FsInitReport& r) {
    const std::string clamp = r.clamped_input == 0 ? std::string() : "[FS-4] " + std::to_string(r.clamped_input) + " fill level(s) outside [0, 1] were clamped (S1)";
    if (r.no_fluid_neighbour == 0) return clamp;
    const auto box = [&](const std::array<std::int64_t, 3>& v) { return "(" + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ", " + std::to_string(v[2]) + ")"; };
    return clamp + (clamp.empty() ? "" : "; ") + "[FS-4] " + std::to_string(r.no_fluid_neighbour) + " interface cell(s) have no fluid neighbour after the initialisation repair (bounding box " + box(r.warn_lo) + " to " + box(r.warn_hi) +
           ", inclusive); they are removed in the first step unless their mass exceeds their density";
}

std::string fs_init_notice(const FsInitReport& r) {
    if (r.promoted == 0) return {};
    return "[FS-4] init_repair = promote: " + std::to_string(r.promoted) + " gas cell(s) became interface cells with fill level 1/2 (S2), added mass " + std::to_string(r.added_mass);
}

}
