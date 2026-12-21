#pragma once

#include "model/model.hpp"
#include "model/modules/registry.hpp"

namespace turbolbm::model {

void check_particle_refusals(const ActiveSet&, const ModelConfig&);

}
