#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "base/error.hpp"
#include "model/program/health.hpp"
#include "reference/pair_rig.hpp"
#include "restart/restart_rig.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/stability.hpp"
#include "sim_core/m111a_rig.hpp"
#include "sim_core/m12b_rig.hpp"

namespace turbolbm_m111b {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
using turbolbm_m13b::Coll;
using turbolbm_m13b::HostState;
using turbolbm_m13b::Row;

inline constexpr float kPopBound = 0x1.ffep0f;
inline constexpr double kDefaultLimit = 0.57735026918962576;

struct Program {
    const char* label;
    const char* lattice;
    md::Elem storage;
    const char* streaming;
};
inline const std::vector<Program>& programs() {
    static const std::vector<Program> v = {{"d2q9 inplace f32", "d2q9", md::Elem::f32, "streaming.inplace"},
                                           {"d2q9 inplace f16s", "d2q9", md::Elem::f16s, "streaming.inplace"},
                                           {"d2q9 inplace f16c", "d2q9", md::Elem::f16c, "streaming.inplace"},
                                           {"d3q19 two_array f32", "d3q19", md::Elem::f32, "streaming.two_array"},
                                           {"d3q19 inplace f16c", "d3q19", md::Elem::f16c, "streaming.inplace"}};
    return v;
}
inline Row row_of(const Program& p) { return Row{turbolbm_m13b::lat_spec(p.lattice), Coll::srt, p.storage, md::WallMode::one_step}; }

inline md::ModelConfig flow_config(const Program& p, bool health = true) {
    md::ModelConfig cfg = turbolbm_m13b::config_of(row_of(p), p.streaming);
    if (health) cfg.modules.push_back("observe.health");
    return cfg;
}

class Prog {
public:
    explicit Prog(md::ModelConfig cfg) : built_(std::make_unique<sm::BuiltModel>(sm::build_model(be::test_device(), turbolbm_m13b::modules(), std::move(cfg)))) {}

    std::unique_ptr<sm::Driver> driver(sm::DriverOptions opt, bool computed = false) {
        return std::make_unique<sm::Driver>(be::test_device(), *built_,
                                            computed ? turbolbm_m12b::computed_schedule(turbolbm_m13b::modules(), *built_) : sm::prototype_schedule(built_->source, built_->active, built_->config), opt);
    }
    std::unique_ptr<sm::Driver> driver_phase(sm::DriverOptions opt, std::uint8_t phase) {
        return std::make_unique<sm::Driver>(be::test_device(), *built_, turbolbm_m12b::computed_schedule(turbolbm_m13b::modules(), *built_, {}, phase), opt);
    }
    sm::BuiltModel& built() { return *built_; }

    void load(sm::Driver& d, const HostState& hs) {
        const md::BitGroup* kind = built_->registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        turbolbm_m09b::State s(static_cast<std::size_t>(hs.n_cells));
        for (std::size_t n = 0; n < s.celltype.size(); ++n) s.celltype[n] = kind->code(turbolbm_m13b::kind_name(hs.kind[n]));
        s.rho = hs.rho;
        s.u.assign(hs.u.begin(), hs.u.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(hs.L->dim) * s.celltype.size()));
        turbolbm_m09b::load_state(d, *built_, s);
    }
    void load_fluid(sm::Driver& d, const std::vector<float>& rho, const std::vector<float>& u) {
        turbolbm_m09b::State s(rho.size());
        s.rho = rho;
        s.u = u;
        turbolbm_m09b::load_state(d, *built_, s);
    }

private:
    std::unique_ptr<sm::BuiltModel> built_;
};

inline sm::DriverOptions options(std::uint32_t interval, double velocity = kDefaultLimit, std::uint32_t reduce_work_group = 256) {
    sm::DriverOptions o;
    o.health_interval = interval;
    o.health_velocity = velocity;
    o.reduce_work_group = reduce_work_group;
    return o;
}

struct Mirror {
    std::uint64_t invalid = 0, fast = 0;
    std::optional<std::array<std::uint32_t, 3>> first_invalid, first_fast;
    double max_speed = 0.0;
};

inline std::array<std::uint32_t, 3> coords_of(const HostState& hs, std::uint64_t n) {
    const std::uint64_t nx = hs.lat.box[0], ny = hs.lat.box[1];
    return {static_cast<std::uint32_t>(n % nx), static_cast<std::uint32_t>((n / nx) % ny), static_cast<std::uint32_t>(n / (nx * ny))};
}

inline Mirror mirror_of(const HostState& hs, const std::vector<float>& incoming, double limit) {
    const std::size_t q = static_cast<std::size_t>(hs.L->q), N = static_cast<std::size_t>(hs.n_cells);
    REQUIRE(incoming.size() == q * N);
    const float lim2 = static_cast<float>(limit * limit);
    Mirror m;
    float best = 0.0f;
    for (std::size_t n = 0; n < N; ++n) {
        if (!hs.updated(n)) continue;
        std::vector<float> pop(q);
        for (std::size_t k = 0; k < q; ++k) pop[k] = incoming[k * N + n];
        bool inv = false;
        for (std::size_t k = 0; k < q; ++k)
            if (!(std::fabs(pop[k]) < kPopBound)) inv = true;
        float s = pop[0];
        for (std::size_t k = 1; k < q; ++k) s = s + pop[k];
        const float rho = s + 1.0f;
        if (!(rho > 0.0f)) inv = true;
        float j[3] = {0.0f, 0.0f, 0.0f};
        for (std::size_t k = 1; k < q; ++k)
            for (int a = 0; a < hs.L->dim; ++a) {
                const int c = hs.L->c[k][static_cast<std::size_t>(a)];
                if (c > 0) j[a] = j[a] + pop[k];
                else if (c < 0) j[a] = j[a] - pop[k];
            }
        if (inv) {
            ++m.invalid;
            if (!m.first_invalid) m.first_invalid = coords_of(hs, n);
        } else {
            float jj = j[0] * j[0] + j[1] * j[1];
            if (hs.L->dim == 3) jj = jj + j[2] * j[2];
            const float rr = rho * rho;
            if (jj > lim2 * rr) {
                ++m.fast;
                if (!m.first_fast) m.first_fast = coords_of(hs, n);
            }
            const float u2 = jj / rr;
            if (u2 > best) best = u2;
        }
    }
    m.max_speed = std::sqrt(static_cast<double>(best));
    return m;
}

inline bool correctly_rounded_division() { return be::test_device().info().cr_div_sqrt; }

inline bool same_speed(double got, double want) {
    if (correctly_rounded_division()) return std::bit_cast<std::uint64_t>(got) == std::bit_cast<std::uint64_t>(want);
    return std::fabs(got - want) <= 2e-6 * std::fabs(want);
}

inline void expect_report(const sm::HealthReport& r, const Mirror& m, std::uint64_t step) {
    CHECK(r.step == step);
    CHECK(r.block == 0u);
    CHECK(r.invalid == m.invalid);
    CHECK(r.fast == m.fast);
    CHECK(r.first_invalid == m.first_invalid);
    CHECK(r.first_fast == m.first_fast);
    CHECK_MESSAGE(same_speed(r.max_speed, m.max_speed), "max_speed " << r.max_speed << " against the mirror " << m.max_speed);
    CHECK(r.ok() == (m.invalid == 0 && m.fast == 0));
}

using turbolbm_m111a::catch_error;
using turbolbm_m111a::Thrown;

inline Thrown run_and_finish(sm::Driver& d, std::uint64_t n, bool* thrown_in_run = nullptr) {
    Thrown t = catch_error([&] { d.run(n, "lean"); });
    if (thrown_in_run != nullptr) *thrown_in_run = t.thrown;
    if (t.thrown) return t;
    return catch_error([&] { (void)d.finish(); });
}

inline std::string coords_text(const std::array<std::uint32_t, 3>& c) { return "(" + std::to_string(c[0]) + ", " + std::to_string(c[1]) + ", " + std::to_string(c[2]) + ")"; }

inline std::string failure_text(const sm::HealthReport& r, double limit, std::uint64_t at) {
    std::string s = "[ARCH-30] health check at step " + std::to_string(r.step) + " failed on block 0: ";
    std::vector<std::string> clauses;
    if (r.invalid > 0) clauses.push_back(std::to_string(r.invalid) + " cell(s) with a population out of range or a density not above 0, first at " + coords_text(*r.first_invalid));
    if (r.fast > 0) clauses.push_back(std::to_string(r.fast) + " cell(s) with |u| > " + sm::g6(limit) + ", first at " + coords_text(*r.first_fast));
    for (std::size_t i = 0; i < clauses.size(); ++i) s += (i == 0 ? "" : "; ") + clauses[i];
    return s + "; max |u| " + sm::g6(r.max_speed) + "; the driver is at step " + std::to_string(at);
}

inline std::vector<std::size_t> updated_cells(const HostState& hs) {
    std::vector<std::size_t> v;
    for (std::size_t n = 0; n < static_cast<std::size_t>(hs.n_cells); ++n)
        if (hs.updated(n)) v.push_back(n);
    return v;
}

inline std::size_t diagonal_direction(const turbolbm::Lattice& lat) {
    for (int k = 1; k < lat.q; ++k) {
        int nonzero = 0;
        for (int a = 0; a < lat.dim; ++a) nonzero += lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)] != 0 ? 1 : 0;
        if (nonzero == 2) return static_cast<std::size_t>(k);
    }
    FAIL("no diagonal direction");
    return 0;
}

inline void rest_cell(std::vector<float>& v, const HostState& hs, std::size_t n) {
    for (std::size_t k = 0; k < static_cast<std::size_t>(hs.L->q); ++k) v[k * static_cast<std::size_t>(hs.n_cells) + n] = 0.0f;
}

inline std::uint64_t to_host_bytes() { return be::test_device().transfer_stats().to_host_bytes; }

}
