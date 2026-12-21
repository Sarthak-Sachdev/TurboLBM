#pragma once

#include <string>

#include "model/assembler/internal.hpp"

namespace turbolbm::model {

const char* stage_label(Stage);
bool is_streaming_module(const Module&);
bool is_stream_stage(Stage);
bool provides_velocity(const Module&, const std::string& set);

void check_exclusive(const ProgramPlan&, const PlanExtra&);
void check_providers(const ProgramPlan&, const KernelPlan&, const PlanExtra&);

}
