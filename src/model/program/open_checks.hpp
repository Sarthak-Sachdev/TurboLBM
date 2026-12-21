#pragma once

#include <cstddef>
#include <span>

#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/host_finalise.hpp"

namespace turbolbm::model {

void check_open_model(const ModelConfig&);
void check_open_model(const ModuleRegistry&, const ModelConfig&);

void check_open_geometry(const FinaliseInput&, std::span<const std::byte> celltype);

}
