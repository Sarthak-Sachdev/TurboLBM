#include "model/lattice/module_text.hpp"

#include <array>
#include <string>

#include "base/error.hpp"

namespace turbolbm::model {

namespace {

constexpr std::string_view kManifest = R"toml([module]
name     = "lattice.d3q19"
provides = ["moments:f", "velocity:f", "equilibrium:f"]

[[population_set]]
name      = "f"
lattice   = "d3q19"
element   = "f32"
reference = 1.0

[[fragment]]
stage  = "moments"
set    = "f"
file   = "moments.clh"
reads  = ["f.pop"]
writes = ["f.rho", "f.j"]

[[fragment]]
stage  = "velocity"
set    = "f"
file   = "velocity.clh"
when   = "force:f"
reads  = ["f.j", "f.rho", "F", "f.prescribed"]
writes = ["f.u"]

[[fragment]]
stage  = "velocity"
set    = "f"
file   = "velocity_noforce.clh"
when   = "!force:f"
reads  = ["f.j", "f.rho", "f.prescribed"]
writes = ["f.u"]

[[fragment]]
stage  = "equilibrium"
set    = "f"
file   = "equilibrium.clh"
reads  = ["f.rho", "f.u"]
writes = ["f.feq"]
)toml";

constexpr std::string_view kEquilibrium = R"clh(const float uu = f.u[0] * f.u[0] + f.u[1] * f.u[1] + f.u[2] * f.u[2];
const float C = -3.0f * uu;
const float D0 = f.rho - 1.0f;
for (int k = 0; k < Q; k++) {
    const float B = 3.0f * (CX[k] * f.u[0] + CY[k] * f.u[1] + CZ[k] * f.u[2]);
    const float A = W[k] * f.rho;
    f.feq[k] = A * (0.5f * (B * B + C) + B) + W[k] * D0;
}
)clh";

constexpr std::array<std::string_view, 5> kFiles = {"module.toml", "moments.clh", "velocity.clh", "velocity_noforce.clh", "equilibrium.clh"};

void replace_all(std::string& s, std::string_view from, std::string_view to) {
    for (std::size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size())) s.replace(p, from.size(), to);
}

std::string moments_text(const Lattice& lat) {
    std::string t = "float s = f.pop[0];\n"
                    "for (int k = 1; k < Q; k++) s = s + f.pop[k];\n"
                    "f.rho = s + 1.0f;\n";
    for (int a = 0; a < lat.dim; ++a) {
        std::string line = "f.j[" + std::to_string(a) + "] = ";
        bool first = true;
        for (int i = 1; i < lat.q; i += 2) {
            const int ci = lat.c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)];
            if (ci == 0) continue;
            const int p = ci > 0 ? i : lat.opp[static_cast<std::size_t>(i)];
            const int m = lat.opp[static_cast<std::size_t>(p)];
            if (!first) line += " + ";
            first = false;
            line += "f.pop[" + std::to_string(p) + "] - f.pop[" + std::to_string(m) + "]";
        }
        t += line + ";\n";
    }
    if (lat.dim == 2) t += "f.j[2] = 0.0f;\n";
    return t;
}

std::string velocity_text(const Lattice& lat, bool force) {
    std::string t;
    if (lat.dim == 2) t += "f.u[2] = 0.0f;\n";
    t += "if (!f.prescribed) {\n";
    for (int a = 0; a < lat.dim; ++a) {
        const std::string n = std::to_string(a);
        t += "    f.u[" + n + "] = f.j[" + n + "] / f.rho";
        if (force) t += " + F[" + n + "] / (2.0f * f.rho)";
        t += ";\n";
    }
    t += "}\n";
    return t;
}

}

std::span<const std::string_view> lattice_module_files() { return kFiles; }

std::string lattice_module_text(const turbolbm::Lattice& lat, std::string_view file) {
    if (lattice_kind(lat) != LatticeKind::hydrodynamic)
        throw Error(ErrorKind::InvalidArgument, "lattice module: " + std::string(lat.name) + " is a scalar lattice, it has no module");
    if (lat.cs2 != 1.0 / 3.0)
        throw Error(ErrorKind::InvalidArgument, "lattice module: the equilibrium text holds the literals of cs2 = 1/3, lattice " + std::string(lat.name) + " differs");
    if (file == "module.toml") {
        std::string t(kManifest);
        replace_all(t, "d3q19", lat.name);
        return t;
    }
    if (file == "moments.clh") return moments_text(lat);
    if (file == "velocity.clh") return velocity_text(lat, true);
    if (file == "velocity_noforce.clh") return velocity_text(lat, false);
    if (file == "equilibrium.clh") return std::string(kEquilibrium);
    throw Error(ErrorKind::InvalidArgument, "lattice module: unknown file " + std::string(file));
}

}
