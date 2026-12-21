#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "model/assembler/plan.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/celltype.hpp"

namespace turbolbm::model {

struct CellClass {
    enum class Op : std::uint8_t { all, none, atom, not_, and_, or_ } op = Op::all;
    std::string group, value;
    std::vector<CellClass> args;
};

struct ClassScope {
    const ModuleRegistry& modules;
    const CelltypeLayout& layout;
    const std::vector<SetKinds>& kinds;
};

CellClass parse_class(std::string_view, const ClassScope&, const std::string& module, const SrcPos&);
CellClass parse_domain(std::string_view domain, const ClassScope&, const std::string& module, const SrcPos&);
bool matches(const CellClass&, const CelltypeLayout&, std::uint32_t word);
std::optional<std::string> overlap(const CellClass&, const CellClass&, const CelltypeLayout&);
std::string to_text(const CellClass&);

struct Stencil {
    bool neighbours = false;
    std::vector<std::array<std::int32_t, 3>> offsets;
    std::string text;
};
Stencil parse_stencil(const UseDecl&, const ProgramPlan&, const std::string& module);

}
