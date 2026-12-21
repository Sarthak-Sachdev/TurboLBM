#pragma once

#include <string_view>

#include "model/assembler/interfaces.hpp"
#include "model/model.hpp"
#include "model/modules/manifest.hpp"

namespace turbolbm::model {

Module output_fields_module(const ModelConfig&, std::string_view set);

const FragmentGenerator& field_write_generator();

}
