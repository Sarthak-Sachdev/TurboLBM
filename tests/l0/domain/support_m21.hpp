#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "domain/partition.hpp"

namespace m21 {

using U3 = std::array<std::uint32_t, 3>;

inline turbolbm::domain::PartitionSpec make_spec(U3 global, std::array<std::vector<std::uint32_t>, 3> cuts,
                                             std::array<bool, 3> periodic = {true, true, true}, std::uint32_t halo = 1,
                                             std::uint32_t devices = 1, std::vector<std::uint32_t> device_of_block = {}) {
    turbolbm::domain::PartitionSpec s;
    s.global = global;
    s.cuts = std::move(cuts);
    s.periodic = periodic;
    s.halo = halo;
    s.devices = devices;
    s.device_of_block = std::move(device_of_block);
    return s;
}

template <class F>
bool throws_kind(F&& f, turbolbm::ErrorKind kind, std::string& msg) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        msg = e.what();
        return e.kind() == kind;
    } catch (...) {
        msg = "<not a turbolbm::Error>";
        return false;
    }
    msg = "<no exception>";
    return false;
}

inline bool names_requirement(const std::string& m) {
    for (const char* r : {"DEV-1", "DEV-3", "DEV-4", "DEV-15", "MEM-22"}) {
        if (m.find(r) != std::string::npos) return true;
    }
    return false;
}

inline U3 local_coords(std::uint64_t n, const U3& p) {
    U3 c{};
    c[0] = static_cast<std::uint32_t>(n % p[0]);
    c[1] = static_cast<std::uint32_t>((n / p[0]) % p[1]);
    c[2] = static_cast<std::uint32_t>(n / (static_cast<std::uint64_t>(p[0]) * p[1]));
    return c;
}

struct Oracle {
    U3 global{}, nb{};
    std::uint32_t halo = 1;
    std::array<bool, 3> periodic{};
    std::array<std::vector<std::uint32_t>, 3> starts, extents;
    explicit Oracle(const turbolbm::domain::PartitionSpec& s) : global(s.global), halo(s.halo), periodic(s.periodic) {
        for (int a = 0; a < 3; ++a) {
            starts[a].push_back(0);
            for (auto c : s.cuts[a]) starts[a].push_back(c);
            nb[a] = static_cast<std::uint32_t>(starts[a].size());
            for (std::size_t i = 0; i < starts[a].size(); ++i) {
                const std::uint32_t end = i + 1 < starts[a].size() ? starts[a][i + 1] : s.global[a];
                extents[a].push_back(end - starts[a][i]);
            }
        }
    }
    std::uint32_t count() const { return nb[0] * nb[1] * nb[2]; }
    U3 coord(std::uint32_t index) const { return {index % nb[0], (index / nb[0]) % nb[1], index / (nb[0] * nb[1])}; }
    std::uint32_t index(const U3& c) const { return c[0] + nb[0] * (c[1] + nb[1] * c[2]); }
    U3 pad() const { return {nb[0] > 1 ? halo : 0u, nb[1] > 1 ? halo : 0u, nb[2] > 1 ? halo : 0u}; }
    U3 owned(std::uint32_t index) const { const U3 c = coord(index); return {extents[0][c[0]], extents[1][c[1]], extents[2][c[2]]}; }
    U3 origin(std::uint32_t index) const { const U3 c = coord(index); return {starts[0][c[0]], starts[1][c[1]], starts[2][c[2]]}; }
    U3 padded(std::uint32_t index) const { const U3 o = owned(index), p = pad(); return {o[0] + 2 * p[0], o[1] + 2 * p[1], o[2] + 2 * p[2]}; }
    std::uint64_t cells(std::uint32_t index) const { const U3 q = padded(index); return std::uint64_t(q[0]) * q[1] * q[2]; }
    std::optional<U3> global_cell(std::uint32_t index, std::uint64_t n) const {
        const U3 lc = local_coords(n, padded(index)), o = origin(index), p = pad();
        U3 g{};
        for (int a = 0; a < 3; ++a) {
            long long v = static_cast<long long>(o[a]) + static_cast<long long>(lc[a]) - static_cast<long long>(p[a]);
            const long long G = global[a];
            if (!periodic[a] && (v < 0 || v >= G)) return std::nullopt;
            while (v < 0) v += G;
            while (v >= G) v -= G;
            g[a] = static_cast<std::uint32_t>(v);
        }
        return g;
    }
    std::uint32_t owner_of(const U3& g) const {
        U3 c{};
        for (int a = 0; a < 3; ++a) {
            std::uint32_t k = 0;
            while (k + 1 < nb[a] && starts[a][k + 1] <= g[a]) ++k;
            c[a] = k;
        }
        return index(c);
    }
};

}
