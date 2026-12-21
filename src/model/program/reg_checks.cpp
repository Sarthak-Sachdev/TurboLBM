#include "model/program/reg_checks.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "base/error.hpp"

namespace turbolbm::model {

namespace {

bool starts_with(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

const char* reg_module(const ModelConfig& cfg) {
    if (std::find(cfg.modules.begin(), cfg.modules.end(), "collision.hrr") != cfg.modules.end()) return "collision.hrr";
    if (std::find(cfg.modules.begin(), cfg.modules.end(), "collision.rr") != cfg.modules.end()) return "collision.rr";
    return nullptr;
}

}

void check_reg_model(const ModelConfig& cfg) {
    const char* self = reg_module(cfg);
    if (!self) return;
    const auto refuse = [&](const std::string& what) { throw turbolbm::Error(turbolbm::ErrorKind::Configuration, std::string("REG-13: the regularised collision (module ") + self + ") cannot be used with " + what + " (version 1)"); };
    for (const std::string& m : cfg.modules) {
        if (m == "lattice.d3q15" || m == "lattice.d3q27") refuse("the lattice " + m.substr(8) + " (D3Q19 and D2Q9 only)");
        if (starts_with(m, "thermal.")) refuse("the thermal module ('" + m + "')");
        if (m == "free_surface" || starts_with(m, "free_surface.")) refuse("free surface ('" + m + "')");
        if (m == "particles" || starts_with(m, "particles.")) refuse("particles ('" + m + "')");
        if (m == "body.moving") refuse("moving bodies ('" + m + "')");
    }
    for (const auto& [set, elem] : cfg.storage)
        if ((elem == Elem::f16s || elem == Elem::f16c) && !cfg.stochastic_rounding) refuse(std::string("the 16-bit population storage ") + (elem == Elem::f16s ? "f16s" : "f16c") + " of set '" + set + "' (round-to-nearest 16-bit storage freezes regularised collisions, use f32, or stochastic rounding)");
    if (const auto it = cfg.params.find("reg_sigma"); it != cfg.params.end() && !(it->second.v.size() == 1 && std::isfinite(it->second.v[0]) && it->second.v[0] > 0.0 && it->second.v[0] <= 1.0))
        throw turbolbm::Error(turbolbm::ErrorKind::Configuration, "REG-6: the run parameter reg_sigma must be one number with 0 < sigma <= 1");
}

void check_reg_model(const ModuleRegistry& reg, const ModelConfig& cfg) {
    check_reg_model(cfg);
    const char* self = reg_module(cfg);
    if (!self) return;
    std::size_t sets = 0;
    for (const Module* m : resolve(reg, cfg).modules) sets += m->sets.size();
    if (sets > 1)
        throw turbolbm::Error(turbolbm::ErrorKind::Configuration, std::string("REG-13: the regularised collision (module ") + self + ") cannot be used with a second population set (the model has " + std::to_string(sets) + " population sets; version 1)");
}

}
