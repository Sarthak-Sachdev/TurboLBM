#pragma once

#include <string>

#include "model/assembler/assembler.hpp"
#include "model/registry/registry.hpp"

namespace turbolbm::render {

model::KernelArg sim_arg(const model::FieldSpec&);
model::KernelArg particle_arg(const model::FieldSpec& lagrangian_field, bool read_only = true, model::Elem view = model::Elem::u8);
model::KernelArg own_arg(const std::string& name, model::Elem elem, bool read_only = false);
std::string arg_decl(const model::KernelArg&);

}
