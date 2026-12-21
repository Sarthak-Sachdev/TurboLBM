#pragma once

#include <memory>
#include <string>

#include "model/assembler/interfaces.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

std::unique_ptr<KernelFrontEnd> make_front_end(const ModelConfig&);

std::string kernel_arg_text(const KernelArg&);

}
