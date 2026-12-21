#pragma once

#include <set>
#include <string>
#include <vector>

#include "model/assembler/access.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/plan.hpp"

namespace turbolbm::model {

struct TextPass {
    const Module* module = nullptr;
    const PassDecl* decl = nullptr;
};
bool pass_has_text(const Module&, const PassDecl&);
std::vector<TextPass> text_passes(const ActiveSet&);
std::string module_text(const Module&, const std::string& file);
std::string module_pass_kernel_name(const Module&, const PassDecl&);

std::set<std::string> module_text_tokens(const ActiveSet&);

std::vector<std::string> pass_sets(const ProgramPlan&, const PassDecl&);

void check_libraries(const ProgramPlan&, const std::set<std::string>& sets);

void emit_module_macros(Emitter&, const ProgramPlan&, const PlanExtra&, const KernelFrontEnd&, const std::set<std::string>& tokens);
void emit_libraries(Emitter&, const ProgramPlan&);
void emit_module_pass_kernels(Emitter&, const ProgramPlan&, const PlanExtra&, const KernelFrontEnd&, const std::vector<PassAccess>& accesses, std::vector<KernelInfo>&);

}
