#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "model/model.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/consumers.hpp"
#include "sim/core/schedule.hpp"

namespace turbolbm::sim {

struct SparseBuilt {
    std::string field;
    std::uint64_t entries = 0;
};
struct DescribeContext {
    std::uint32_t work_group = 64;
    std::span<const Consumer> consumers;
    std::vector<SparseBuilt> sparse;
    std::optional<double> reg_sigma;
    std::optional<double> cum_omega_bulk;
    std::string reductions;
};
std::string describe(const Schedule&, const model::ModelRegistry&, const model::ModelConfig&, const DescribeContext& = {});
std::uint64_t traffic_bytes_per_cell(const ScheduledPass&, const model::ModelRegistry&);

}
