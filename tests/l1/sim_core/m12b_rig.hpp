#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "sim/core/driver.hpp"
#include "sim/scheduler/graph.hpp"
#include "sim_rig.hpp"

namespace turbolbm_m12b {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
using turbolbm_m09b::State;

inline State random_walled_16(const sm::BuiltModel& built) {
    constexpr std::size_t n_cells = 16u * 16u * 16u;
    State s(n_cells);
    std::mt19937 g(20261117);
    const std::uint32_t wall = turbolbm_m09b::wall_code(built);
    for (std::size_t n = 0; n < n_cells; ++n) {
        const bool is_wall = turbolbm_m09b::uniform(g) < 0.1;
        const double rho = 1.0 + 0.01 * (2.0 * turbolbm_m09b::uniform(g) - 1.0);
        double u[3];
        for (double& c : u) c = 0.05 * (2.0 * turbolbm_m09b::uniform(g) - 1.0);
        s.celltype[n] = is_wall ? wall : 0u;
        s.rho[n] = is_wall ? 1.0f : static_cast<float>(rho);
        for (std::size_t a = 0; a < 3; ++a) s.u[a * n_cells + n] = is_wall ? 0.0f : static_cast<float>(u[a]);
    }
    return s;
}

inline md::ModelConfig config16(md::Elem storage = md::Elem::f32, md::WallMode wall = md::WallMode::one_step) {
    md::ModelConfig cfg = turbolbm_m09b::core_config({16, 16, 16}, storage, wall, md::F16sVariant::software, true);
    cfg.params["body_force"] = md::ParamValue{{1e-3, -2e-4, 0.0}, false};
    return cfg;
}

enum class Sched { computed, prototype };

inline sm::Schedule computed_schedule(const md::ModuleRegistry& reg, const sm::BuiltModel& built, const std::vector<std::string>& halo_fields = {},
                                      std::uint8_t phase = 0) {
    sm::Schedule s = sm::make_schedule(sm::program_graph(reg, built.config), sm::ScheduleOptions{halo_fields});
    sm::bind_kernels(s, built.source);
    if (phase != 0)
        for (sm::SetParity& p : s.sets) p.phase = phase;
    return s;
}

struct Rig {
    sm::BuiltModel built;
    sm::Driver drv;
    Rig(const md::ModuleRegistry& reg, const md::ModelConfig& cfg, Sched kind = Sched::computed, bool walls = true,
        sm::ReadPolicy policy = sm::ReadPolicy::automatic, std::uint8_t phase = 0, const std::vector<std::string>& halo_fields = {})
        : built(sm::build_model(be::test_device(), reg, cfg)),
          drv(be::test_device(), built,
              kind == Sched::computed ? computed_schedule(reg, built, halo_fields, phase) : sm::prototype_schedule(built.source, built.active, built.config),
              options(policy)) {
        const std::size_t cells = static_cast<std::size_t>(cfg.block.owned[0]) * cfg.block.owned[1] * cfg.block.owned[2];
        turbolbm_m09b::load_state(drv, built, walls ? random_walled_16(built) : State(cells));
    }
    static sm::DriverOptions options(sm::ReadPolicy policy) {
        sm::DriverOptions o;
        o.read_policy = policy;
        return o;
    }
};

inline std::size_t differing(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    REQUIRE(a.size() == b.size());
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += a[i] != b[i] ? 1u : 0u;
    return n;
}
inline std::size_t differing(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += turbolbm_m09b::bits_of(a[i]) != turbolbm_m09b::bits_of(b[i]) ? 1u : 0u;
    return n;
}
inline std::size_t nonzero(const std::vector<std::byte>& a) {
    std::size_t n = 0;
    for (const std::byte b : a) n += b != std::byte{0} ? 1u : 0u;
    return n;
}

inline long long vtime(const sm::Driver& d, const std::string& field) {
    const std::optional<std::uint64_t> v = d.valid_time(field);
    return v ? static_cast<long long>(*v) : -1;
}

inline bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

}
