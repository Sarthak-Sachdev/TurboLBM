#pragma once

#include <cstdint>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/plan.hpp"

namespace turbolbm::model {

inline constexpr std::uint32_t diag_slots(std::uint32_t components) { return 2u + 2u * components; }

bool has_reduce_module(const ProgramPlan&);
bool has_probe_module(const ProgramPlan&);

bool diag_field(const FieldSpec&);

void emit_diag_kernels(Emitter&, const ProgramPlan&, const IndexEmitter& linear, std::vector<KernelInfo>& infos);

}
