#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/plan.hpp"

namespace turbolbm::model {

inline constexpr std::uint32_t kSumComponents = 6;
inline constexpr std::uint32_t kForceComponents = 14;

bool has_reductions(const ProgramPlan&);

void emit_reduce_helpers(Emitter&, const ProgramPlan&);

KernelInfo emit_sum_incoming_kernel(Emitter&, const SetContext&, std::string_view generator);
KernelInfo emit_exact_combine_kernel(Emitter&);

KernelInfo reduce_view_info(std::string name);
std::vector<std::string> reduce_cell_lines(const SetContext&);

}
