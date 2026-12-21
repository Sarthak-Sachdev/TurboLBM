#pragma once

#include "model/assembler/interfaces.hpp"
#include "model/assembler/plan.hpp"

namespace turbolbm::model {

FlavourRule flavour_rule(Flavour, const ProgramPlan&);

}
