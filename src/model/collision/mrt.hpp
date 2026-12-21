#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "model/lattice/lattice.hpp"

namespace turbolbm::model {

enum class MrtMoment : std::uint8_t { conserved, e, epsilon, q, stress, pi, m };
enum class MrtPreset : std::uint8_t { trt, unity, kr_d3q19_shearwave, kr_d3q15_cavity };

MrtPreset mrt_preset(std::string_view name);

struct MrtRates {
    double omega = 0.0;
    double lambda = 3.0 / 16.0;
    MrtPreset preset = MrtPreset::trt;
    std::optional<double> nu_bulk, nu_bulk_ratio;
};

std::span<const std::int8_t> mrt_matrix(const turbolbm::Lattice&);
std::span<const MrtMoment> mrt_moments(const turbolbm::Lattice&);

std::vector<double> mrt_rates(const turbolbm::Lattice&, const MrtRates&);

std::vector<double> mrt_collision_matrix(const turbolbm::Lattice&, const MrtRates&);

double mrt_bulk_ratio(const turbolbm::Lattice&, const MrtRates&);

}
