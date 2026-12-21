#pragma once

#include <string>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/plan.hpp"

namespace turbolbm::model {

std::vector<PlacedFragment> prepare_fragments(const ProgramPlan&, const std::string& set);

bool has_prepare(const ProgramPlan&, const std::string& set);

KernelInfo emit_prepare_kernel(Emitter&, const ProgramPlan&, const KernelFrontEnd&, const std::string& set);

}
