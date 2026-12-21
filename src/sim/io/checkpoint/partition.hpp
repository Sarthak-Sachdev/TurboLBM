#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "domain/partition.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "sim/io/checkpoint/checkpoint.hpp"

namespace turbolbm::sim::ckpt {

enum class RepartitionFault : std::uint8_t { none, particles_stored_order };

std::vector<RawState> repartition(const Loaded& loaded, const domain::Partition& target, std::span<const model::FieldRegistry* const> target_registries, const model::ModuleRegistry* modules, RepartitionFault fault = RepartitionFault::none);

}
