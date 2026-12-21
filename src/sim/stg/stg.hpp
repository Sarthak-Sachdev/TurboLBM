#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "turbolbm/turbolbm.hpp"
#include "sim/refine/multilevel.hpp"

namespace turbolbm::sim::stg {

inline constexpr std::uint32_t kMaxModes = 128;
inline constexpr std::size_t kMetaLen = 16;
inline constexpr std::size_t kModesLen = kMaxModes * 8;

struct PreparedStg {
    std::vector<double> meta;
    std::vector<double> uc;
    std::vector<double> modes;
    bool is_force = true;
    double amp_root = 0.0;
    double u_rms = 0.0;
    std::uint32_t n_modes = 0;
};

PreparedStg build_stg_params(
    const turbolbm::SyntheticTurbulence& spec,
    int dim,
    std::array<std::uint32_t, 3> root_shape,
    std::array<bool, 3> periodic,
    double dx_eff = 1.0);

std::vector<double> scale_stg_meta(
    const std::vector<double>& root_meta,
    const refine::PatchGeometry& pg,
    int dim,
    bool is_force_mode);

}
