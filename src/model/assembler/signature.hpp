#pragma once

#include <map>
#include <string>
#include <vector>

#include "model/assembler/plan.hpp"

namespace turbolbm::model {

struct ParamState {
    std::string module;
    ParamDecl decl;
    bool folded = false;
    std::vector<double> value;
};
using ParamCache = std::map<std::string, ParamState>;

ParamCache resolve_params(const ProgramPlan&);

void check_fields(const ProgramPlan&);

KernelInfo make_signature(const KernelPlan&, const ProgramPlan&, const IndexEmitter&, const ParamCache&);

std::string folded_literal(const ParamState&, std::size_t component);

void emit_accessor_section(Emitter&, const ProgramPlan&);

}
