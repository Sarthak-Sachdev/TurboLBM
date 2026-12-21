#pragma once

#include <string>

#include "model/model.hpp"

namespace turbolbm::model {

std::string pf_module(const ModelConfig&);

void check_pf_model(const ModelConfig&);

}
