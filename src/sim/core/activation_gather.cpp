#include "sim/core/activation_gather.hpp"

#include <algorithm>

#include "base/error.hpp"

namespace turbolbm::sim {

ActivationGather::ActivationGather(const turbolbm::Lattice& lat, const std::array<std::uint32_t, 3>& g, const std::array<bool, 3>& periodic, std::span<const std::uint64_t> cells,
                                   const std::function<bool(std::uint64_t)>& fluid_before, const std::function<bool(std::uint64_t)>& fluid_after)
    : unc_(cells.size(), 0), q_(cells.size()) {
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const std::uint64_t n = cells[i];
        if (fluid_before(n) || !fluid_after(n)) continue;
        unc_[i] = 1;
        const std::array<std::int64_t, 3> c{static_cast<std::int64_t>(n % g[0]), static_cast<std::int64_t>((n / g[0]) % g[1]), static_cast<std::int64_t>(n / (static_cast<std::uint64_t>(g[0]) * g[1]))};
        for (int k = 1; k < lat.q; ++k) {
            std::int64_t p[3];
            bool inside = true;
            for (std::size_t a = 0; a < 3; ++a) {
                const std::int64_t len = g[a];
                std::int64_t v = c[a] + lat.c[static_cast<std::size_t>(k)][a];
                if (periodic[a]) v = ((v % len) + len) % len;
                else if (v < 0 || v >= len) inside = false;
                p[a] = v;
            }
            if (!inside) continue;
            const std::uint64_t j = static_cast<std::uint64_t>(p[0]) + static_cast<std::uint64_t>(g[0]) * (static_cast<std::uint64_t>(p[1]) + static_cast<std::uint64_t>(g[1]) * static_cast<std::uint64_t>(p[2]));
            if (fluid_before(j) && fluid_after(j)) q_[i].push_back(j);
        }
        if (q_[i].empty()) ++empty_;
        needed_.insert(needed_.end(), q_[i].begin(), q_[i].end());
    }
    std::sort(needed_.begin(), needed_.end());
    needed_.erase(std::unique(needed_.begin(), needed_.end()), needed_.end());
}

ActivationGather::ActivationGather(const turbolbm::Lattice& lat, const turbolbm::Lattice& thermal_lat, const std::array<std::uint32_t, 3>& g, const std::array<bool, 3>& periodic, std::span<const std::uint64_t> cells,
                                   const std::function<bool(std::uint64_t)>& fluid_before, const std::function<bool(std::uint64_t)>& fluid_after, const std::function<bool(std::uint64_t)>& equilibrium_before,
                                   const std::function<bool(std::uint64_t)>& equilibrium_after)
    : ActivationGather(lat, g, periodic, cells, fluid_before, fluid_after) {
    qt_.assign(cells.size(), {});
    for (std::size_t i = 0; i < cells.size(); ++i) {
        if (unc_[i] == 0) continue;
        const std::uint64_t n = cells[i];
        const std::array<std::int64_t, 3> c{static_cast<std::int64_t>(n % g[0]), static_cast<std::int64_t>((n / g[0]) % g[1]), static_cast<std::int64_t>(n / (static_cast<std::uint64_t>(g[0]) * g[1]))};
        for (int k = 1; k < thermal_lat.q; ++k) {
            std::int64_t p[3];
            bool inside = true;
            for (std::size_t a = 0; a < 3; ++a) {
                const std::int64_t len = g[a];
                std::int64_t v = c[a] + thermal_lat.c[static_cast<std::size_t>(k)][a];
                if (periodic[a]) v = ((v % len) + len) % len;
                else if (v < 0 || v >= len) inside = false;
                p[a] = v;
            }
            if (!inside) continue;
            const std::uint64_t j = static_cast<std::uint64_t>(p[0]) + static_cast<std::uint64_t>(g[0]) * (static_cast<std::uint64_t>(p[1]) + static_cast<std::uint64_t>(g[1]) * static_cast<std::uint64_t>(p[2]));
            const bool eq = equilibrium_before(j) && equilibrium_after(j);
            if (eq || (fluid_before(j) && fluid_after(j))) {
                qt_[i].push_back(j);
                if (eq) prescribed_.push_back(j);
            }
        }
        needed_T_.insert(needed_T_.end(), qt_[i].begin(), qt_[i].end());
        if (qt_[i].empty()) needed_T_.insert(needed_T_.end(), q_[i].begin(), q_[i].end());
    }
    std::sort(needed_T_.begin(), needed_T_.end());
    needed_T_.erase(std::unique(needed_T_.begin(), needed_T_.end()), needed_T_.end());
    std::sort(prescribed_.begin(), prescribed_.end());
    prescribed_.erase(std::unique(prescribed_.begin(), prescribed_.end()), prescribed_.end());
}

std::vector<float> ActivationGather::T_a(std::span<const float> T, std::span<const float> T_in, float T_ref) const {
    if (T.size() != needed_T_.size() || T_in.size() != needed_T_.size())
        throw Error(ErrorKind::InvalidArgument, "EXT-50: " + std::to_string(T.size()) + " temperatures and " + std::to_string(T_in.size()) + " input temperatures for " + std::to_string(needed_T_.size()) + " needed cells");
    const auto at = [&](std::uint64_t j) { return static_cast<std::size_t>(std::lower_bound(needed_T_.begin(), needed_T_.end(), j) - needed_T_.begin()); };
    return T_a([&](std::uint64_t j, std::size_t) { return T[at(j)]; }, [&](std::uint64_t j) { return T_in[at(j)]; }, T_ref);
}

std::vector<float> ActivationGather::T_a(const std::function<float(std::uint64_t, std::size_t)>& temperature, const std::function<float(std::uint64_t)>& input, float T_ref) const {
    if (qt_.size() != q_.size()) throw Error(ErrorKind::Internal, "EXT-50: T_a of a gather built without the thermal stencil");
    std::vector<float> out(q_.size(), 0.0f);
    for (std::size_t i = 0; i < q_.size(); ++i) {
        if (unc_[i] == 0) continue;
        float s = 0.0f;
        if (!qt_[i].empty()) {
            for (const std::uint64_t j : qt_[i]) s += prescribed(j) ? input(j) : temperature(j, i);
            out[i] = s / static_cast<float>(qt_[i].size());
        } else if (!q_[i].empty()) {
            for (const std::uint64_t j : q_[i]) s += temperature(j, i);
            out[i] = s / static_cast<float>(q_[i].size());
        } else {
            out[i] = T_ref;
        }
    }
    return out;
}

std::vector<float> ActivationGather::rho_a(const std::function<float(std::uint64_t, std::size_t)>& density) const {
    std::vector<float> out(q_.size(), 1.0f);
    for (std::size_t i = 0; i < q_.size(); ++i) {
        if (unc_[i] == 0 || q_[i].empty()) continue;
        float s = 0.0f;
        for (const std::uint64_t j : q_[i]) s += density(j, i);
        out[i] = s / static_cast<float>(q_[i].size());
    }
    return out;
}

std::vector<float> ActivationGather::rho_a(std::span<const float> d) const {
    if (d.size() != needed_.size()) throw Error(ErrorKind::InvalidArgument, "IO-6 (b): " + std::to_string(d.size()) + " densities for " + std::to_string(needed_.size()) + " needed cells");
    return rho_a([&](std::uint64_t j, std::size_t) { return d[static_cast<std::size_t>(std::lower_bound(needed_.begin(), needed_.end(), j) - needed_.begin())]; });
}

}
