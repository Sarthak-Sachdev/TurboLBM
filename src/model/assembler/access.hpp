#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "model/assembler/classes.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/plan.hpp"

namespace turbolbm::model {

struct Occurrence {
    Access::Kind kind = Access::Kind::local;
    std::string set, name, part;
    bool read = false, write = false;
    std::uint32_t line = 0;
    std::string cell;
    bool lookup = false;
};
struct FormViolation { std::string detail; std::uint32_t line = 0; };
struct LexedAccess { std::vector<Occurrence> occurrences; std::vector<FormViolation> form; };
LexedAccess lex_access(std::string_view normalised_text, const std::set<std::string>& sets, bool hand_written = true, bool pass_text = false, bool library = false, bool load_out_admitted = false);

struct DeclRef { std::string module, owner, text; SrcPos pos; };
struct FieldUse { std::string field, part; bool write = false; Stencil where; CellClass classes; DeclRef decl; };
struct PassAccess {
    std::string name;
    const Module* module = nullptr;
    bool fused = false, order_independent = false;
    CellClass domain;
    std::optional<CellClass> write_in_from;
    std::vector<FieldUse> uses;
    std::vector<std::string> after, before;
    std::vector<PassPhase> phases{};
    std::string generator;
    bool driver_launched = false;
    std::optional<PassDecl> synthetic;
};

struct KernelUsage { std::string instance; Flavour flavour = Flavour::lean; std::vector<std::string> sets, fields_written; };
struct ProgramAccess { std::vector<PassAccess> passes; std::vector<KernelUsage> kernels; };
ProgramAccess program_access(const ModuleRegistry&, const ModelConfig&, const AssemblerHooks&);

struct CheckedProgram {
    CheckedProgram(const ModuleRegistry&, const ModelConfig&, const AssemblerHooks&);
    CheckedProgram(const CheckedProgram&) = delete;
    CheckedProgram& operator=(const CheckedProgram&) = delete;
    std::deque<Module> narrowed;
    ActiveSet active;
    ModelRegistry mreg;
    ProgramPlan plan;
    PlanExtra extra;
    std::vector<PassAccess> passes;
};

void check_declared_access(const ModuleRegistry&, const ProgramPlan&, const PlanExtra&, const AssemblerHooks&);
void check_host_rules(const ModuleRegistry&, const ProgramPlan&);
std::vector<PassAccess> pass_accesses(const ModuleRegistry&, const ProgramPlan&, const PlanExtra&);
void check_ownership(const std::vector<PassAccess>&, const ProgramPlan&);
void check_races(const std::vector<PassAccess>&, const ProgramPlan&);

}
