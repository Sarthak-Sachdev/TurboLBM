#include "model/program/pf_checks.hpp"

#include <cmath>
#include <cstdio>
#include <string>

#include "base/error.hpp"

namespace turbolbm::model {

namespace {

bool starts_with(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

std::string g6(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return buf;
}

double param_or(const ModelConfig& cfg, const std::string& name, double def, std::size_t component = 0) {
    const auto it = cfg.params.find(name);
    if (it == cfg.params.end() || it->second.v.size() <= component) return def;
    return it->second.v[component];
}

struct Values {
    double rho_l, rho_h, nu_l, nu_h, sigma, xi, mobility, gz;
};

Values values_of(const ModelConfig& cfg) {
    return Values{param_or(cfg, "rho_light", 1.0), param_or(cfg, "rho_heavy", 1.0), param_or(cfg, "nu_light", 0.1), param_or(cfg, "nu_heavy", 0.1),
                  param_or(cfg, "sigma", 0.0),     param_or(cfg, "xi", 4.0),        param_or(cfg, "mobility", 0.02), param_or(cfg, "gravity", 0.0, 2)};
}

}

std::string pf_module(const ModelConfig& cfg) {
    for (const std::string& m : cfg.modules)
        if (starts_with(m, "phasefield.")) return m;
    return "";
}

void check_pf_model(const ModelConfig& cfg) {
    const std::string self = pf_module(cfg);
    if (self.empty()) return;
    const auto refuse = [&](const std::string& what) { throw turbolbm::Error(turbolbm::ErrorKind::Configuration, "PF-13: the phase-field module " + self + " " + what + " (version 1)"); };
    for (const std::string& m : cfg.modules) {
        if (m == self || m == "streaming.inplace" || m == "streaming.two_array" || m == "boundary.wall" || m == "output.fields" || m == "observe.health") continue;
        if (m == "boundary.pf_equilibrium" || m == "boundary.pf_outflow") continue;
        if (starts_with(m, "phasefield.")) refuse("cannot be used with a second phase-field module ('" + m + "')");
        refuse("cannot be used with the module '" + m + "'");
    }
    for (const char* set : {"h", "f"}) {
        const auto st = cfg.storage.find(set);
        if (st != cfg.storage.end() && st->second != Elem::f32) refuse(std::string("stores both population sets in f32; set '") + set + "' asks for another storage");
    }
    if (cfg.wall == WallMode::implicit) refuse("needs the wall mode one_step (implicit is proven for one set only)");
    const Values v = values_of(cfg);
    const auto finite = [](double x) { return std::isfinite(x); };
    if (!(finite(v.rho_l) && v.rho_l > 0.0)) refuse("needs rho_light > 0, got " + g6(v.rho_l));
    if (!(finite(v.rho_h) && v.rho_h >= v.rho_l)) refuse("needs rho_heavy >= rho_light, got rho_heavy " + g6(v.rho_h) + ", rho_light " + g6(v.rho_l));
    if (!(finite(v.nu_l) && v.nu_l > 0.0) || !(finite(v.nu_h) && v.nu_h > 0.0)) refuse("needs nu_light > 0 and nu_heavy > 0 (omega < 2 for every phi in [0, 1]), got " + g6(v.nu_l) + ", " + g6(v.nu_h));
    if (!(finite(v.sigma) && v.sigma >= 0.0)) refuse("needs sigma >= 0, got " + g6(v.sigma));
    if (!(finite(v.xi) && v.xi > 0.0)) refuse("needs xi > 0, got " + g6(v.xi));
    if (!(finite(v.mobility) && v.mobility > 0.0)) refuse("needs mobility > 0 (omega_phi < 2), got " + g6(v.mobility));
    if (self == "phasefield.d2q9" && v.gz != 0.0) refuse("on D2Q9 needs a gravity without a z component, got " + g6(v.gz));
}

}
