#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include "model/program/host_finalise.hpp"

namespace turbolbm::model {

using FieldCache = std::function<const std::vector<std::byte>&(std::string_view field)>;

void boundary_checks(const FinaliseInput& in, std::span<const std::byte> celltype, const FieldCache& field, std::vector<HostWarning>& warnings, double* u_max_out = nullptr);

}
