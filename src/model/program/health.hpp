#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/plan.hpp"

namespace turbolbm::model {

inline constexpr std::uint32_t kHealthComponents = 5;

bool has_health(const ProgramPlan&);

std::string health_set(const ProgramPlan&);

void emit_health_helpers(Emitter&);

KernelInfo emit_health_kernel(Emitter&, const SetContext&, std::string_view generator, bool phase_field = false);
KernelInfo emit_health_combine_kernel(Emitter&);

KernelInfo emit_health_scalar_kernel(Emitter&, const SetContext&, std::string_view generator, const SetContext& flow, std::string_view flow_generator);
KernelInfo emit_health_scalar_combine_kernel(Emitter&, const std::string& set);

}
