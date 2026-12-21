#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"

namespace turbolbm_m15a {

using namespace turbolbm::model;

struct Built {
    ModuleRegistry reg;
    ModelConfig cfg;
    ProgramSource ps;
};

inline ModelConfig make_config(const std::vector<std::string>& ops, bool force, const std::map<std::string, double>& params = {}) {
    ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall"};
    for (const std::string& m : ops) cfg.modules.push_back(m);
    if (force) cfg.modules.push_back("force.uniform");
    cfg.modules.push_back("output.fields");
    cfg.storage["f"] = Elem::f32;
    cfg.flavours = {Flavour::lean, Flavour::writing};
    cfg.block = BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = ParamValue{{1.7}, false};
    for (const auto& [k, v] : params) cfg.params[k] = ParamValue{{v}, false};
    return cfg;
}

inline ProgramSource assemble_config(const ModuleRegistry& reg, const ModelConfig& cfg) {
    const auto fe = make_front_end(cfg);
    AssemblerHooks hooks;
    hooks.streaming = [](std::string_view n) -> const StreamingGenerator* { return n == "streaming.inplace" ? &inplace_streaming() : nullptr; };
    hooks.fragments = [](std::string_view n) -> const FragmentGenerator* { return n == "field_write" ? &field_write_generator() : nullptr; };
    hooks.front = fe.get();
    return assemble_with(reg, cfg, hooks);
}

inline std::unique_ptr<Built> build(const std::vector<std::string>& ops, bool force, const std::map<std::string, double>& params = {}) {
    auto b = std::make_unique<Built>();
    b->reg.load_tree(turbolbm_m08::modules_root());
    b->cfg = make_config(ops, force, params);
    b->ps = assemble_config(b->reg, b->cfg);
    return b;
}

struct Outcome {
    bool threw = false;
    bool assembly_error = false;
    ErrorCode code = ErrorCode::E_MANIFEST;
    std::string requirement, module, what;
};

inline Outcome attempt(const std::vector<std::string>& ops, bool force, const std::map<std::string, double>& params = {}) {
    Outcome o;
    try {
        ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        const ModelConfig cfg = make_config(ops, force, params);
        static_cast<void>(assemble_config(reg, cfg));
    } catch (const AssemblyError& e) {
        o.threw = o.assembly_error = true;
        o.code = e.code();
        o.requirement = e.requirement();
        o.module = e.module();
        o.what = e.what();
    } catch (const std::exception& e) {
        o.threw = true;
        o.what = e.what();
    }
    return o;
}

}
