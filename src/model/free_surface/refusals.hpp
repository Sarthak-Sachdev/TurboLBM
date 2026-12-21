#pragma once

#include "model/model.hpp"
#include "model/modules/registry.hpp"

namespace turbolbm::model {

void check_free_surface_refusals(const ActiveSet&, const ModelConfig&);

}
