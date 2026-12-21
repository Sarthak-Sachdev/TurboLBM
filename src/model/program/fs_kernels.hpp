#pragma once

#include <cstdint>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/plan.hpp"
#include "model/program/reduce.hpp"

namespace turbolbm::model {

inline constexpr std::uint32_t kFsCurvatureComponents = 4;
static_assert(kFsCurvatureComponents <= kSumComponents, "fs_curvature shares the partial-sum buffers sized for sum_incoming");

inline constexpr std::uint32_t kFsMassComponents = 7;

bool has_fs_curvature(const ProgramPlan&);

void emit_fs_kernels(Emitter&, const ProgramPlan&, const IndexEmitter& linear, bool helpers, std::vector<KernelInfo>& infos);

const PassGenerator& fs_kappa_pass_generator();

}
