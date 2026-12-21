#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "../sim_core/m12b_rig.hpp"
#include "sim/core/fields.hpp"

namespace turbolbm_m32 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

inline constexpr std::array<std::uint32_t, 3> kBox{12, 10, 8};
inline constexpr std::size_t kCells = 12u * 10u * 8u;

inline const md::ModuleRegistry& registry() {
    struct Holder {
        md::ModuleRegistry reg;
        Holder() { reg.load_tree(turbolbm_m08::modules_root()); }
    };
    static Holder h;
    return h.reg;
}

inline md::ModelConfig config(bool equilibrium = false) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "boundary.moving_wall", "collision.trt", "force.static", "output.fields"};
    if (equilibrium) cfg.modules.push_back("boundary.equilibrium");
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{kBox, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.6}, false};
    return cfg;
}

inline std::size_t cell(std::uint32_t i, std::uint32_t j, std::uint32_t k) { return i + 12u * (j + 10u * static_cast<std::size_t>(k)); }

inline turbolbm_m09b::State state(const sm::BuiltModel& built, bool lid_layer, float lid) {
    turbolbm_m09b::State s(kCells);
    const md::BitGroup* kind = built.registry.celltypes.find("kind");
    REQUIRE(kind != nullptr);
    for (std::uint32_t k = 0; k < kBox[2]; ++k)
        for (std::uint32_t i = 0; i < kBox[0]; ++i) {
            s.celltype[cell(i, 0, k)] = kind->code("wall");
            s.celltype[cell(i, 9, k)] = kind->code(lid_layer ? "moving_wall" : "wall");
            if (lid_layer) s.u[0 * kCells + cell(i, 9, k)] = lid;
        }
    return s;
}

struct Rig {
    sm::BuiltModel built;
    sm::Driver drv;
    explicit Rig(float lid = 0.05f, sm::ReadPolicy policy = sm::ReadPolicy::automatic, bool equilibrium = false)
        : built(sm::build_model(be::test_device(), registry(), config(equilibrium))),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(registry(), built), options(policy)) {
        turbolbm_m09b::load_state(drv, built, state(built, true, lid));
    }
    static sm::DriverOptions options(sm::ReadPolicy policy) {
        sm::DriverOptions o;
        o.read_policy = policy;
        return o;
    }
};

inline std::vector<float> random_force() {
    std::mt19937 g(20261119);
    std::vector<float> v(3 * kCells);
    for (float& x : v) x = static_cast<float>(1e-5 * (2.0 * turbolbm_m09b::uniform(g) - 1.0));
    return v;
}

inline float float_at(const std::vector<std::byte>& b, std::size_t index) {
    float f;
    std::memcpy(&f, b.data() + index * sizeof(float), sizeof(float));
    return f;
}
inline void set_float(std::vector<std::byte>& b, std::size_t index, float f) { std::memcpy(b.data() + index * sizeof(float), &f, sizeof(float)); }

}
