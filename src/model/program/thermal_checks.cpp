#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "model/lattice/lattice.hpp"
#include "model/program/host_finalise.hpp"

namespace turbolbm::model {

namespace {

float load_f32(const std::vector<std::byte>& bytes, std::uint64_t i) {
    float v;
    std::memcpy(&v, bytes.data() + i * sizeof(float), sizeof(float));
    return v;
}

double param_value(const FinaliseInput& in, const Module& m, const std::string& name) {
    const auto it = in.config.params.find(name);
    if (it != in.config.params.end() && !it->second.v.empty()) return it->second.v[0];
    for (const ParamDecl& p : m.params)
        if (p.name == name && !p.def.empty()) return p.def[0];
    return 0.0;
}

std::string g6(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", v);
    return buf;
}

}

void thermal_checks(const FinaliseInput& in, const std::function<const std::vector<std::byte>&(std::string_view)>& field_cache, std::vector<HostWarning>& warnings) {
    const Module* thermal = nullptr;
    const SetDecl* scalar = nullptr;
    const SetDecl* hydro = nullptr;
    for (const Module* m : in.active.modules)
        for (const SetDecl& s : m->sets) {
            if (!in.active.provides("velocity:" + s.name)) {
                if (scalar == nullptr) {
                    scalar = &s;
                    thermal = m;
                }
            } else if (hydro == nullptr) {
                hydro = &s;
            }
        }
    if (scalar == nullptr || hydro == nullptr || in.registry.fields.find("T") == nullptr || in.registry.fields.find("u") == nullptr) return;

    const BlockGeometry& block = in.registry.fields.block();
    const std::uint64_t padded = block.cells_padded();
    const std::size_t dim = static_cast<std::size_t>(turbolbm::lattice(hydro->lattice).dim);
    const double cs2 = turbolbm::lattice(scalar->lattice).cs2;
    const double T0 = param_value(in, *thermal, "T0"), beta = param_value(in, *thermal, "beta");

    const std::vector<std::byte>& u = field_cache("u");
    const std::vector<std::byte>& T = field_cache("T");
    if (u.size() < dim * padded * sizeof(float) || T.size() < padded * sizeof(float)) return;

    double u2 = 0.0, dT = 0.0;
    std::uint64_t first_u = 0, first_T = 0, flat = 0;
    for (std::uint32_t z = 0; z < block.owned[2]; ++z)
        for (std::uint32_t y = 0; y < block.owned[1]; ++y)
            for (std::uint32_t x = 0; x < block.owned[0]; ++x, ++flat) {
                const std::uint64_t i = block.owned_index(x, y, z);
                double s = 0.0;
                for (std::size_t a = 0; a < dim; ++a) {
                    const double c = load_f32(u, a * padded + i);
                    s += c * c;
                }
                if (s > u2) {
                    u2 = s;
                    first_u = flat;
                }
                const double d = std::fabs(static_cast<double>(load_f32(T, i)) - T0);
                if (d > dT) {
                    dT = d;
                    first_T = flat;
                }
            }
    const auto at = [&](std::uint64_t f) {
        const std::uint64_t nx = block.owned[0], ny = block.owned[1];
        return "(" + std::to_string(f % nx) + ", " + std::to_string((f / nx) % ny) + ", " + std::to_string(f / (nx * ny)) + ")";
    };
    if (u2 / cs2 > 0.04)
        warnings.push_back(HostWarning{"EXT-22", "[EXT-22] thermal module '" + thermal->name + "': max|u|^2 / c_sT^2 = " + g6(u2 / cs2) + " > 0.04 (|u| = " + g6(std::sqrt(u2)) + " at " + at(first_u) +
                                                     "): the linear equilibrium of " + scalar->lattice + " has more than 4 % diffusivity error along the flow", "velocity"});
    if (std::fabs(beta) * dT > 0.1)
        warnings.push_back(HostWarning{"EXT-22", "[EXT-22] thermal module '" + thermal->name + "': beta max|T - T0| = " + g6(std::fabs(beta) * dT) + " > 0.1 (at " + at(first_T) +
                                                     "): the Boussinesq approximation is not valid", "boussinesq"});
}

}
