#pragma once

#include <string>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/plan.hpp"

namespace turbolbm::model {

bool has_force(const ProgramPlan&, const std::string& set);

std::vector<PlacedFragment> rho_w_fragments(const ProgramPlan&, const std::string& set);

KernelInfo emit_force_kernel(Emitter&, const ProgramPlan&, const KernelFrontEnd&, const std::string& set);

bool has_fwall(const ProgramPlan&, const std::string& set);

KernelInfo emit_fwall_kernel(Emitter&, const ProgramPlan&, const KernelFrontEnd&, const std::string& set);

}
