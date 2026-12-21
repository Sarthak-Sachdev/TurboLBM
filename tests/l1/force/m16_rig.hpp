#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "../../common/m17a_support.hpp"
#include "model/collision/mrt.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/schedule.hpp"
#include "sim_core/m12b_rig.hpp"
#include "sim_core/sim_rig.hpp"

namespace turbolbm_m16 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

inline const char* prescribed_text() {
    return "if (CELL_KIND(celltype) == KIND_EQUILIBRIUM) {\n"
           "    f.rho = FIELD_READ(rho, n);\n"
           "    f.u[0] = FIELD_READ_C(u, n, 0);\n"
           "    f.u[1] = FIELD_READ_C(u, n, 1);\n"
           "    f.u[2] = (DIM == 3) ? FIELD_READ_C(u, n, 2) : 0.0f;\n"
           "    f.prescribed = true;\n"
           "}\n";
}
inline const char* prescribed_toml() {
    return "[module]\nname = \"test.prescribed\"\nrequires = [\"boundary.wall\", \"velocity:f\"]\n\n[[fragment]]\nstage = \"moments\"\nset = \"f\"\nfile = \"equilibrium_moments.clh\"\n"
           "after = [\"lattice.d2q9\", \"lattice.d3q15\", \"lattice.d3q19\", \"lattice.d3q27\"]\nreads = [\"celltype\", \"rho\", \"u\"]\nwrites = [\"f.rho\", \"f.u\", \"f.prescribed\"]\n";
}

struct RegistryHolder {
    turbolbm_m17a::TempTree tmp{"m16"};
    md::ModuleRegistry reg;
    RegistryHolder() {
        reg.load_tree(turbolbm_m08::modules_root());
        reg.add(turbolbm_m17a::write_and_parse(tmp, "prescribed", prescribed_toml(), {{"equilibrium_moments.clh", prescribed_text()}}));
    }
};
inline const md::ModuleRegistry& registry() {
    static RegistryHolder h;
    return h.reg;
}

struct Spec {
    std::string lattice = "d3q19";
    std::array<std::uint32_t, 3> box{12, 10, 8};
    std::string collision = "collision.srt";
    bool uniform = true, stat = true, prescribed = false;
    std::vector<std::string> extra;
    const char* streaming = "streaming.inplace";
    md::Elem storage = md::Elem::f32;
    md::WallMode mode = md::WallMode::one_step;
    std::array<double, 3> body_force{1e-5, -2e-5, 1.5e-5};
    double omega = 1.6;
    std::optional<double> trt_lambda;
    std::vector<double> mrt_q;
    std::vector<std::string> derived{"rho", "u"};
};

inline md::ModelConfig make_config(const Spec& s) {
    const turbolbm::Lattice& lat = turbolbm::lattice(s.lattice);
    md::ModelConfig cfg;
    cfg.modules = {"lattice." + s.lattice, s.streaming, "boundary.wall", s.collision};
    if (s.uniform) cfg.modules.push_back("force.uniform");
    if (s.stat) cfg.modules.push_back("force.static");
    if (s.prescribed) cfg.modules.push_back("test.prescribed");
    for (const std::string& m : s.extra) cfg.modules.push_back(m);
    cfg.modules.push_back("output.fields");
    cfg.storage["f"] = s.storage;
    cfg.wall = s.mode;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{s.box, {false, false, false}, 0};
    cfg.derived_outputs = s.derived;
    if (!s.mrt_q.empty()) cfg.params["mrt_q"] = md::ParamValue{s.mrt_q, false};
    else cfg.params["omega"] = md::ParamValue{{s.omega}, false};
    if (s.trt_lambda) cfg.params["trt_lambda"] = md::ParamValue{{*s.trt_lambda}, false};
    if (s.uniform) cfg.params["body_force"] = md::ParamValue{{s.body_force[0], s.body_force[1], lat.dim == 3 ? s.body_force[2] : 0.0}, false};
    return cfg;
}

class Rig {
public:
    explicit Rig(const Spec& s, bool prototype = false, sm::DriverOptions opts = {})
        : spec(s),
          built(sm::build_model(be::test_device(), registry(), make_config(s))),
          drv(be::test_device(), built,
              prototype ? sm::prototype_schedule(built.source, built.active, built.config) : turbolbm_m12b::computed_schedule(registry(), built), opts) {}

    Spec spec;
    sm::BuiltModel built;
    sm::Driver drv;

    std::uint32_t kind_code(const char* name) const { return built.registry.celltypes.find("kind")->code(name); }
    std::size_t cells() const { return static_cast<std::size_t>(spec.box[0]) * spec.box[1] * spec.box[2]; }
    int dim() const { return turbolbm::lattice(spec.lattice).dim; }
};

enum class K : std::uint8_t { fluid = 0, wall = 1, equilibrium = 2 };

struct State {
    std::string lattice;
    std::array<std::uint32_t, 3> box{};
    int dim = 3;
    std::size_t N = 0;
    std::vector<K> kind;
    std::vector<float> rho, u, field;

    bool updated(std::size_t n) const { return kind[n] != K::wall; }
    std::size_t shifted(std::size_t n, const std::array<int, 3>& c) const {
        const long x = static_cast<long>(n % box[0]), y = static_cast<long>((n / box[0]) % box[1]), z = static_cast<long>(n / (static_cast<std::size_t>(box[0]) * box[1]));
        const auto wrap = [](long v, long e) { return ((v % e) + e) % e; };
        const long xx = wrap(x + c[0], box[0]), yy = wrap(y + c[1], box[1]), zz = wrap(z + c[2], box[2]);
        return static_cast<std::size_t>(xx + static_cast<long>(box[0]) * (yy + static_cast<long>(box[1]) * zz));
    }
    std::array<float, 3> field_at(std::size_t n) const { return {field[n], field[N + n], field[2 * N + n]}; }
};

inline State make_state(const std::string& lattice, std::array<std::uint32_t, 3> box, double wall = 0.15, double eq = 0.03) {
    State s;
    s.lattice = lattice;
    s.box = box;
    s.dim = turbolbm::lattice(lattice).dim;
    s.N = static_cast<std::size_t>(box[0]) * box[1] * box[2];
    s.kind.assign(s.N, K::fluid);
    s.rho.assign(s.N, 1.0f);
    s.u.assign(static_cast<std::size_t>(s.dim) * s.N, 0.0f);
    s.field.assign(3 * s.N, 0.0f);
    std::mt19937 g(20261118);
    const auto sym = [&]() { return 2.0 * turbolbm_m09b::uniform(g) - 1.0; };
    for (std::size_t n = 0; n < s.N; ++n) {
        const double r = turbolbm_m09b::uniform(g);
        K k = K::fluid;
        if (r < wall) k = K::wall;
        else if (r < wall + eq) k = K::equilibrium;
        const double rho = 1.0 + (k == K::equilibrium ? 0.01 : 0.02) * sym();
        double u[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < s.dim; ++a) u[a] = 0.03 * sym();
        double f[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < s.dim; ++a) f[a] = 1e-4 * sym();
        s.kind[n] = k;
        if (k != K::wall) {
            s.rho[n] = static_cast<float>(rho);
            for (int a = 0; a < s.dim; ++a) s.u[static_cast<std::size_t>(a) * s.N + n] = static_cast<float>(u[a]);
        }
        for (int a = 0; a < 3; ++a) s.field[static_cast<std::size_t>(a) * s.N + n] = static_cast<float>(f[a]);
    }
    return s;
}

inline void load(Rig& r, const State& s) {
    turbolbm_m09b::State st(s.N);
    for (std::size_t n = 0; n < s.N; ++n) st.celltype[n] = s.kind[n] == K::wall ? r.kind_code("wall") : (s.kind[n] == K::equilibrium ? r.kind_code("equilibrium") : 0u);
    st.rho = s.rho;
    st.u.assign(3 * s.N, 0.0f);
    std::copy(s.u.begin(), s.u.end(), st.u.begin());
    st.u.resize(static_cast<std::size_t>(s.dim) * s.N);
    turbolbm_m09b::load_state(r.drv, r.built, st);
    if (r.built.registry.fields.find("force_static") != nullptr) r.drv.write_field("force_static", turbolbm_m09b::bytes_of(s.field));
}

inline std::vector<float> floats(const std::vector<std::byte>& b) { return turbolbm_m09b::floats_of(b); }

}
