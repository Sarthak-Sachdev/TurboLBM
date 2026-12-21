#pragma once

#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

std::string spread_gather_harness_source(int kernel);
std::vector<backend::KernelSignature> spread_gather_harness_signatures();

std::string spread_gather_production_source(int kernel, const BlockGeometry&);

std::string spread_scatter_production_source(bool plain_add = false);

inline int spread_gather_offset_lo(int kernel) { return kernel == 0 ? 0 : -1; }
inline int spread_gather_offset_hi(int kernel) { return kernel == 0 ? 1 : 2; }

}
