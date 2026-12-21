#pragma once

#include "model/model.hpp"
#include "model/modules/registry.hpp"

namespace turbolbm::model {

void check_wale_model(const ModelConfig&);
void check_wale_model(const ModuleRegistry&, const ModelConfig&);

}
