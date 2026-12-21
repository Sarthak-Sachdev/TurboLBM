#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "m12b_rig.hpp"
#include "model/modules/manifest.hpp"
#include "sim/scheduler/params.hpp"

namespace turbolbm_m12c {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
using turbolbm_m09b::State;
using turbolbm_m12b::contains;
using turbolbm_m12b::differing;
using turbolbm_m12b::Rig;
using turbolbm_m12b::Sched;
using turbolbm_m12b::vtime;

inline md::ModuleRegistry probe_registry() {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    reg.add(md::parse_manifest(std::filesystem::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "m12c" / "probe" / "module.toml"));
    return reg;
}

inline md::ModelConfig probe_config() {
    md::ModelConfig cfg = turbolbm_m12b::config16(md::Elem::f32, md::WallMode::one_step);
    cfg.modules.insert(cfg.modules.end() - 1, "test.probe");
    cfg.params["probe_arr"] = md::ParamValue{{1.0, 2.0, 3.0, 4.0}, false};
    return cfg;
}

struct ProbeRig {
    md::ModuleRegistry reg = probe_registry();
    Rig r;
    explicit ProbeRig(const md::ModelConfig& cfg = probe_config()) : r(reg, cfg, Sched::computed, false) {}
};

inline std::vector<float> floats_of(const std::vector<std::byte>& b) { return turbolbm_m09b::floats_of(b); }

inline float uniform_value(const std::vector<std::byte>& bytes) {
    const std::vector<float> v = floats_of(bytes);
    REQUIRE_FALSE(v.empty());
    for (const float x : v)
        if (turbolbm_m09b::bits_of(x) != turbolbm_m09b::bits_of(v[0])) FAIL("the field is not uniform: " << x << " against " << v[0]);
    return v[0];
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

inline sm::ParamTable make_table(std::vector<double> times, std::vector<std::vector<double>> values) {
    sm::ParamTable t;
    t.times = std::move(times);
    t.values = std::move(values);
    return t;
}

}
