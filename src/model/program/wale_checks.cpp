#include "model/program/wale_checks.hpp"

#include <algorithm>
#include <string>

#include "base/error.hpp"

namespace turbolbm::model {

namespace {

bool starts_with(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

}

void check_wale_model(const ModelConfig& cfg) {
    if (std::find(cfg.modules.begin(), cfg.modules.end(), "subgrid.wale") == cfg.modules.end()) return;
    const auto refuse = [](const std::string& what) { throw turbolbm::Error(turbolbm::ErrorKind::Configuration, "WALE-12: the WALE subgrid model (module subgrid.wale) cannot be used with " + what + " (version 1)"); };
    for (const std::string& m : cfg.modules) {
        if (starts_with(m, "collision.mrt")) refuse("the MRT collision ('" + m + "')");
        if (m == "subgrid.smagorinsky") refuse("the Smagorinsky model ('" + m + "'; one subgrid model per configuration)");
        if (starts_with(m, "thermal.")) refuse("the thermal module ('" + m + "')");
        if (m == "free_surface" || starts_with(m, "free_surface.")) refuse("free surface ('" + m + "')");
        if (m == "particles" || starts_with(m, "particles.")) refuse("particles ('" + m + "')");
        if (m == "body.moving") refuse("moving bodies ('" + m + "')");
    }
}

void check_wale_model(const ModuleRegistry& reg, const ModelConfig& cfg) {
    check_wale_model(cfg);
    if (std::find(cfg.modules.begin(), cfg.modules.end(), "subgrid.wale") == cfg.modules.end()) return;
    std::size_t sets = 0;
    for (const Module* m : resolve(reg, cfg).modules) sets += m->sets.size();
    if (sets > 1)
        throw turbolbm::Error(turbolbm::ErrorKind::Configuration, "WALE-12: the WALE model (module subgrid.wale) cannot be used with a second population set (the model has " + std::to_string(sets) + " population sets; version 1)");
}

}
