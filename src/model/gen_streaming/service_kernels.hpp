#pragma once

#include <string>
#include <string_view>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/plan.hpp"
#include "model/gen_streaming/calls.hpp"

namespace turbolbm::model {

KernelInfo emit_view_kernel(Emitter&, const SetContext&, std::string_view generator, Primitive primitive, const std::string& name);
KernelInfo emit_view_outgoing_kernel(Emitter&, const SetContext&, std::string_view generator);
KernelInfo emit_write_incoming_kernel(Emitter&, const SetContext&, std::string_view generator);
KernelInfo emit_refile_kernel(Emitter&, const SetContext&, std::string_view generator);
KernelInfo emit_activate_kernel(Emitter&, const SetContext&, std::string_view generator);

KernelInfo emit_activation_density_kernel(Emitter&, const SetContext&, std::string_view generator);
KernelInfo emit_activation_store_kernel(Emitter&, const SetContext&, std::string_view generator, const ProgramPlan&, const KernelFrontEnd&);
KernelInfo emit_activation_cover_kernel(Emitter&, const SetContext&, const ProgramPlan&);
KernelInfo emit_activation_input_kernel(Emitter&, const SetContext&, const ProgramPlan&);
bool has_body_moving(const ProgramPlan&);
KernelInfo emit_scatter_celltype_kernel(Emitter&, const ProgramPlan&);
KernelInfo emit_body_velocity_kernel(Emitter&, const ProgramPlan&, const std::string& velocity_set);

}
