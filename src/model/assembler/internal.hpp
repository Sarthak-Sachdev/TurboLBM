#pragma once

#include <map>
#include <set>
#include <string>
#include <vector>

#include "model/assembler/plan.hpp"

namespace turbolbm::model {

struct PlanExtra {
    std::map<const FragmentDecl*, const Module*> owner;
    std::map<std::string, const Module*> loader;
    std::map<std::string, std::vector<std::string>> scalar_moments;
    std::vector<std::string> used_sets;
};

using KernelTexts = std::map<const FragmentDecl*, std::string>;

std::string normalise_fragment_text(std::string text);

std::string hex_float_literal(float);

void build_plan(const ModuleRegistry&, const AssemblerHooks&, ProgramPlan&, PlanExtra&);
void fill_usage(ProgramPlan&, PlanExtra&);

KernelTexts build_texts(const ProgramPlan&, const KernelPlan&, const AssemblerHooks&);
void emit_text_fragment(Emitter&, const PlacedFragment&, const std::string& text);
void emit_kernel(Emitter&, const ProgramPlan&, const KernelPlan&, const KernelInfo&, const KernelTexts&,
                 const KernelFrontEnd&);
std::string emit_nb_function(Emitter&, const std::vector<std::string>& exprs);
std::string substitute_nb(const std::string& text, const std::string& name, const std::string& module, const std::string& file);

std::string scalar_moment_field(const ProgramPlan&, const std::string& set);
bool is_scalar_moment_field(const ProgramPlan&, const std::string& name);

void emit_portability(Emitter&, const ProgramPlan&);
void emit_constants(Emitter&, const ProgramPlan&, const std::set<std::string>& tokens);
void emit_streaming_sets(Emitter&, const ProgramPlan&, const PlanExtra&, const KernelFrontEnd&);
void emit_locals(Emitter&, const ProgramPlan&, const PlanExtra&, const std::vector<KernelInfo>&, const KernelFrontEnd&);
void emit_feq_functions(Emitter&, const ProgramPlan&, const PlanExtra&, const std::vector<KernelTexts>&);

}
