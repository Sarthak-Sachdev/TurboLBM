#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "base/exact_sum.hpp"
#include "sim/lagrangian/particle_set.hpp"

namespace turbolbm::test::m46 {

using namespace turbolbm::sim::lagrangian;

inline bool bits_equal(float a, float b) { return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); }

inline bool bits_equal(const std::array<float, 3>& a, const std::array<float, 3>& b) { return bits_equal(a[0], b[0]) && bits_equal(a[1], b[1]) && bits_equal(a[2], b[2]); }

inline bool same(const ParticleRecord& a, const ParticleRecord& b) {
    return a.id == b.id && a.index == b.index && bits_equal(a.offset, b.offset) && a.active == b.active && a.kind == b.kind && bits_equal(a.force, b.force) &&
           bits_equal(a.u_prev, b.u_prev) && a.u_prev_valid == b.u_prev_valid;
}

inline bool same(const GhostRecord& a, const GhostRecord& b) { return a.id == b.id && a.index == b.index && bits_equal(a.offset, b.offset) && bits_equal(a.force, b.force); }

template <class T>
inline bool same_lists(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!same(a[i], b[i])) return false;
    return true;
}

inline bool same(const ParticleState& a, const ParticleState& b) { return a.next_id == b.next_id && a.lost_count == b.lost_count && a.lost_force == b.lost_force; }

inline bool same(const ParticleImage& a, const ParticleImage& b) { return same_lists(a.owned, b.owned) && same(a.state, b.state); }

inline float unit_float(std::mt19937_64& g) { return static_cast<float>(g() >> 40) * (1.0f / 16777216.0f); }

inline ParticleRecord random_record(std::mt19937_64& g, std::uint64_t id, const std::array<std::int32_t, 3>& lo, const std::array<std::uint32_t, 3>& extent) {
    ParticleRecord r{};
    r.id = id;
    for (int a = 0; a < 3; ++a) {
        r.index[a] = lo[a] + static_cast<std::int32_t>(g() % extent[a]);
        r.offset[a] = unit_float(g);
        r.force[a] = 2.0f * unit_float(g) - 1.0f;
        r.u_prev[a] = 2.0f * unit_float(g) - 1.0f;
    }
    if (id % 7 == 0) r.force[0] = -0.0f;
    r.active = 1;
    r.kind = static_cast<std::uint8_t>(id % 2);
    r.u_prev_valid = static_cast<std::uint8_t>(id % 3 == 0 ? 1 : 0);
    return r;
}

inline std::vector<ParticleRecord> random_records(std::mt19937_64& g, std::size_t n, std::uint64_t first_id, const std::array<std::int32_t, 3>& lo, const std::array<std::uint32_t, 3>& extent) {
    std::vector<ParticleRecord> v;
    v.reserve(n);
    for (std::size_t i = 0; i < n; ++i) v.push_back(random_record(g, first_id + i, lo, extent));
    return v;
}

inline GhostRecord ghost_of(const ParticleRecord& r) { return GhostRecord{r.id, r.index, r.offset, r.force}; }

inline std::vector<std::uint64_t> ids_of(const std::vector<ParticleRecord>& v) {
    std::vector<std::uint64_t> ids;
    ids.reserve(v.size());
    for (const ParticleRecord& r : v) ids.push_back(r.id);
    return ids;
}

inline bool ascending_ids(const std::vector<ParticleRecord>& v) {
    for (std::size_t i = 1; i < v.size(); ++i)
        if (!(v[i - 1].id < v[i].id)) return false;
    return true;
}

struct TestGrid {
    std::array<std::int32_t, 3> lo;
    std::array<std::uint32_t, 3> extent;
    std::array<std::int32_t, 3> domain;
    std::array<bool, 3> periodic;
    template <class G = BinGrid>
    G to_service() const {
        G g{};
        g.lo = lo;
        g.extent = extent;
        if constexpr (requires { g.domain; g.periodic; }) {
            g.domain = domain;
            g.periodic = periodic;
        }
        return g;
    }
};

inline std::int64_t bin_key(std::int64_t i, std::int64_t L, bool periodic) {
    if (periodic) return ((i % L) + L) % L;
    return std::min<std::int64_t>(std::max<std::int64_t>(i, 0), L - 1);
}

inline Bins reference_bins(const TestGrid& grid, const std::vector<ParticleRecord>& owned, const std::vector<GhostRecord>& ghosts) {
    const std::size_t cells = static_cast<std::size_t>(grid.extent[0]) * grid.extent[1] * grid.extent[2];
    std::vector<std::vector<std::uint64_t>> lists(cells);
    auto put = [&](std::uint64_t id, const std::array<std::int32_t, 3>& idx) {
        std::array<std::int64_t, 3> c{};
        for (int a = 0; a < 3; ++a) {
            c[a] = bin_key(idx[a], grid.domain[a], grid.periodic[a]) - grid.lo[a];
            if (c[a] < 0 || c[a] >= static_cast<std::int64_t>(grid.extent[a])) return;
        }
        lists[static_cast<std::size_t>(c[0] + grid.extent[0] * (c[1] + static_cast<std::int64_t>(grid.extent[1]) * c[2]))].push_back(id);
    };
    for (const ParticleRecord& r : owned)
        if (r.active) put(r.id, r.index);
    for (const GhostRecord& r : ghosts) put(r.id, r.index);
    Bins b;
    b.start.assign(cells + 1, 0);
    for (std::size_t c = 0; c < cells; ++c) {
        std::sort(lists[c].begin(), lists[c].end());
        b.start[c + 1] = b.start[c] + static_cast<std::uint32_t>(lists[c].size());
        b.ids.insert(b.ids.end(), lists[c].begin(), lists[c].end());
    }
    return b;
}

inline bool same(const Bins& a, const Bins& b) { return a.start == b.start && a.ids == b.ids; }

inline std::vector<std::size_t> permutation(std::mt19937_64& g, std::size_t n) {
    std::vector<std::size_t> p(n);
    std::iota(p.begin(), p.end(), std::size_t{0});
    for (std::size_t i = n; i > 1; --i) std::swap(p[i - 1], p[static_cast<std::size_t>(g() % i)]);
    return p;
}

template <class F>
inline std::string error_text(F&& f, turbolbm::ErrorKind* kind = nullptr) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        if (kind != nullptr) *kind = e.kind();
        return e.what();
    }
    return {};
}

inline bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

}
