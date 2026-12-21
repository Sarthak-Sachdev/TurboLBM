#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "model/lattice/lattice.hpp"

namespace turbolbm::sim {

class ActivationGather {
public:
    ActivationGather(const turbolbm::Lattice& lat, const std::array<std::uint32_t, 3>& global, const std::array<bool, 3>& periodic, std::span<const std::uint64_t> cells,
                     const std::function<bool(std::uint64_t)>& fluid_before, const std::function<bool(std::uint64_t)>& fluid_after);
    ActivationGather(const turbolbm::Lattice& lat, const turbolbm::Lattice& thermal_lat, const std::array<std::uint32_t, 3>& global, const std::array<bool, 3>& periodic, std::span<const std::uint64_t> cells,
                     const std::function<bool(std::uint64_t)>& fluid_before, const std::function<bool(std::uint64_t)>& fluid_after, const std::function<bool(std::uint64_t)>& equilibrium_before,
                     const std::function<bool(std::uint64_t)>& equilibrium_after);
    const std::vector<std::uint64_t>& needed() const { return needed_; }
    bool uncovered(std::size_t i) const { return unc_[i] != 0; }
    const std::vector<std::uint64_t>& q(std::size_t i) const { return q_[i]; }
    std::uint64_t empty_count() const { return empty_; }
    std::vector<float> rho_a(const std::function<float(std::uint64_t, std::size_t)>& density) const;
    std::vector<float> rho_a(std::span<const float> densities_of_needed) const;
    const std::vector<std::uint64_t>& needed_T() const { return needed_T_; }
    const std::vector<std::uint64_t>& q_T(std::size_t i) const { return qt_[i]; }
    bool prescribed(std::uint64_t cell) const { return std::binary_search(prescribed_.begin(), prescribed_.end(), cell); }
    std::vector<float> T_a(std::span<const float> T_of_needed, std::span<const float> T_in_of_needed, float T_ref) const;
    std::vector<float> T_a(const std::function<float(std::uint64_t, std::size_t)>& temperature, const std::function<float(std::uint64_t)>& input, float T_ref) const;

private:
    std::vector<std::uint8_t> unc_;
    std::vector<std::vector<std::uint64_t>> q_;
    std::vector<std::uint64_t> needed_;
    std::uint64_t empty_ = 0;
    std::vector<std::vector<std::uint64_t>> qt_;
    std::vector<std::uint64_t> needed_T_, prescribed_;
};

}
