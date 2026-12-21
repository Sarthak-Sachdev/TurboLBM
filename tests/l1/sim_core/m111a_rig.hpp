#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "force/m16_rig.hpp"
#include "modules_core/modules_root.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/stability.hpp"
#include "sim_core/m12b_rig.hpp"
#include "sim_core/sim_rig.hpp"
#include "sim/scheduler/params.hpp"

namespace turbolbm_m111a {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

constexpr std::uint32_t kEdge = 16;
constexpr std::size_t kCells = static_cast<std::size_t>(kEdge) * kEdge;

inline const md::ModuleRegistry& registry() {
    static const md::ModuleRegistry reg = [] {
        md::ModuleRegistry r;
        r.load_tree(turbolbm_m08::modules_root());
        return r;
    }();
    return reg;
}

inline md::ModelConfig flow_config(double omega, bool les = false, double les_cs = 0.1, md::Elem storage = md::Elem::f32, md::F16sVariant variant = md::F16sVariant::software) {
    turbolbm_m16::Spec s;
    s.lattice = "d2q9";
    s.box = {kEdge, kEdge, 1};
    s.stat = false;
    s.omega = omega;
    s.storage = storage;
    if (les) s.extra = {"subgrid.smagorinsky"};
    md::ModelConfig cfg = turbolbm_m16::make_config(s);
    if (les) cfg.params["les_cs"] = md::ParamValue{{les_cs}, false};
    cfg.f16s = variant;
    return cfg;
}

inline turbolbm_m09b::State peak_state(float peak) {
    turbolbm_m09b::State s(kCells);
    s.u.assign(2 * kCells, 0.0f);
    s.u[5 + kEdge * 7] = peak;
    return s;
}

inline turbolbm_m09b::State smooth_state() {
    turbolbm_m09b::State s(kCells);
    s.u.assign(2 * kCells, 0.0f);
    for (std::uint32_t y = 0; y < kEdge; ++y)
        for (std::uint32_t x = 0; x < kEdge; ++x) {
            const std::size_t n = x + static_cast<std::size_t>(kEdge) * y;
            s.rho[n] = 1.0f + 0.01f * static_cast<float>(std::sin(2.0 * 3.14159265358979 * x / kEdge));
            s.u[n] = 0.05f * static_cast<float>(std::sin(2.0 * 3.14159265358979 * y / kEdge));
            s.u[kCells + n] = 0.02f * static_cast<float>(std::cos(2.0 * 3.14159265358979 * x / kEdge));
        }
    return s;
}

struct Rig {
    sm::BuiltModel built;
    std::unique_ptr<sm::Driver> drv;
    Rig(const md::ModelConfig& cfg, const sm::DriverOptions& opt, const turbolbm_m09b::State& state, sm::StorageFaults faults = {}, const md::ModuleRegistry& reg = registry())
        : built(sm::build_model(be::test_device(), reg, cfg, faults)),
          drv(std::make_unique<sm::Driver>(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), opt)) {
        turbolbm_m09b::load_state(*drv, built, state);
    }
};

inline sm::DriverOptions strict_options() {
    sm::DriverOptions o;
    o.checks = sm::CheckPolicy::strict;
    return o;
}

struct Thrown {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string what;
};
template <class F>
Thrown catch_error(F&& f) {
    Thrown t;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        t.thrown = true;
        t.kind = e.kind();
        t.what = e.what();
    } catch (...) {
        FAIL("threw something other than turbolbm::Error");
    }
    return t;
}

inline std::vector<std::string> texts_of(const std::vector<sm::Warning>& records) {
    std::vector<std::string> v;
    for (const sm::Warning& w : records) v.push_back(w.text);
    return v;
}

inline md::ModelConfig restore_config(double omega, bool les = true, double les_cs = 0.1) {
    md::ModelConfig cfg = flow_config(omega, les, les_cs);
    cfg.params["body_force"] = md::ParamValue{{0.0, 0.0, 0.0}, false};
    return cfg;
}

inline std::string dump(const std::vector<sm::Warning>& v) {
    std::string s;
    for (const sm::Warning& w : v) s += w.requirement + " | " + w.subject + " | " + w.text + " | step " + std::to_string(w.step) + '\n';
    return s;
}

inline std::vector<sm::Warning> core29_records(float omega, float peak, std::uint64_t step) {
    std::vector<sm::Warning> v = sm::core29_warnings(omega, static_cast<double>(peak));
    for (sm::Warning& w : v) w.step = step;
    return v;
}

inline const std::string& suggest() {
    static const std::string s = "; consider TRT or MRT with Lambda = 1/4";
    return s;
}

}
