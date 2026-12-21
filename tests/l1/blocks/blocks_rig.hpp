#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend.hpp"
#include "domain/partition.hpp"
#include "l1_device.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/registry/registry.hpp"
#include "reference/pair_rig.hpp"
#include "sim/core/blocks.hpp"
#include "sim/core/driver.hpp"
#include "sim_core/m12b_rig.hpp"
#include "sim_core/sim_rig.hpp"

namespace turbolbm_m24 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace dm = turbolbm::domain;

using U3 = std::array<std::uint32_t, 3>;

struct Case {
    const char* lattice = "d2q9";
    U3 global{12, 9, 1};
    std::array<std::vector<std::uint32_t>, 3> cuts{};
    md::WallMode mode = md::WallMode::one_step;
    std::array<bool, 3> periodic{true, true, true};
    bool force_static = false;
    bool plane = false;
    std::uint32_t seed = 1;
    unsigned layer_pct = 30, edge_pct = 45, body_pct = 20;

    int dim() const { return turbolbm::lattice(lattice).dim; }
    std::string label() const {
        std::string s = std::string(lattice) + (mode == md::WallMode::one_step ? " one_step " : " implicit ");
        s += std::to_string(global[0]) + "x" + std::to_string(global[1]) + "x" + std::to_string(global[2]) + " cuts";
        for (int a = 0; a < 3; ++a) {
            s += " [";
            for (std::uint32_t k : cuts[static_cast<std::size_t>(a)]) s += std::to_string(k) + " ";
            s += "]";
        }
        return s;
    }
    std::size_t cells() const { return static_cast<std::size_t>(global[0]) * global[1] * global[2]; }
    std::size_t index(std::uint32_t x, std::uint32_t y, std::uint32_t z) const { return x + static_cast<std::size_t>(global[0]) * (y + static_cast<std::size_t>(global[1]) * z); }
    dm::PartitionSpec partition(std::uint32_t devices = 1, std::vector<std::uint32_t> device_of_block = {}) const {
        dm::PartitionSpec p;
        p.global = global;
        p.cuts = cuts;
        p.periodic = periodic;
        p.halo = 1;
        p.devices = devices;
        p.device_of_block = std::move(device_of_block);
        return p;
    }
    int layers_hit(std::uint32_t x, std::uint32_t y, std::uint32_t z) const {
        const std::uint32_t c[3] = {x, y, z};
        int n = 0;
        for (std::size_t a = 0; a < 3; ++a) {
            if (global[a] < 2) continue;
            bool hit = periodic[a] && (c[a] == 0 || c[a] + 1 == global[a]);
            for (std::uint32_t k : cuts[a]) hit = hit || c[a] + 1 == k || c[a] == k;
            n += hit ? 1 : 0;
        }
        return n;
    }
    bool in_cut_layer(std::uint32_t x, std::uint32_t y, std::uint32_t z) const {
        const std::uint32_t c[3] = {x, y, z};
        for (std::size_t a = 0; a < 3; ++a)
            for (std::uint32_t k : cuts[a])
                if (c[a] + 1 == k || c[a] == k) return true;
        return false;
    }
};

inline md::ModelConfig model_config(const Case& c) {
    const turbolbm_m13b::Row row{turbolbm_m13b::LatSpec{c.lattice, c.global}, turbolbm_m13b::Coll::srt, md::Elem::f32, c.mode};
    md::ModelConfig cfg = turbolbm_m13b::config_of(row, "streaming.inplace");
    if (c.force_static) {
        const auto at = std::find(cfg.modules.begin(), cfg.modules.end(), "output.fields");
        REQUIRE(at != cfg.modules.end());
        cfg.modules.insert(at, "force.static");
    }
    return cfg;
}

struct Global {
    std::vector<std::uint8_t> wall;
    std::vector<float> rho, u, force;
};

inline double unif(std::mt19937& g) { return (static_cast<double>(g() >> 8) + 0.5) / 16777216.0; }

inline Global make_global(const Case& c) {
    const std::size_t N = c.cells();
    const int dim = c.dim();
    Global s;
    s.wall.assign(N, 0);
    s.rho.assign(N, 1.0f);
    s.u.assign(static_cast<std::size_t>(dim) * N, 0.0f);
    s.force.assign(3 * N, 0.0f);
    std::mt19937 wg(c.seed), vg(c.seed + 1000u);
    for (std::uint32_t z = 0; z < c.global[2]; ++z)
        for (std::uint32_t y = 0; y < c.global[1]; ++y)
            for (std::uint32_t x = 0; x < c.global[0]; ++x) {
                const std::size_t n = c.index(x, y, z);
                const int hit = c.layers_hit(x, y, z);
                const unsigned pct = hit >= 2 ? c.edge_pct : (hit == 1 ? c.layer_pct : c.body_pct);
                bool wall = wg() % 100u < pct;
                if (c.plane && !c.cuts[0].empty()) {
                    const std::uint32_t k = c.cuts[0][0];
                    if (y == c.global[1] / 2 && (dim == 2 || z == c.global[2] / 2) && x + 2 >= k && x <= k + 1) wall = true;
                }
                const std::uint32_t xyz[3] = {x, y, z};
                for (std::size_t a = 0; a < 3; ++a)
                    if (!c.periodic[a] && c.global[a] > 1 && (xyz[a] == 0 || xyz[a] + 1 == c.global[a])) wall = true;
                s.wall[n] = wall ? 1 : 0;
                const double rho = 1.0 + 0.02 * (2.0 * unif(vg) - 1.0);
                double u[3] = {0.0, 0.0, 0.0}, f[3] = {0.0, 0.0, 0.0};
                for (int a = 0; a < dim; ++a) u[a] = 0.03 * (2.0 * unif(vg) - 1.0);
                for (int a = 0; a < dim; ++a) f[a] = 5e-4 * (2.0 * unif(vg) - 1.0);
                if (!wall) {
                    s.rho[n] = static_cast<float>(rho);
                    for (int a = 0; a < dim; ++a) s.u[static_cast<std::size_t>(a) * N + n] = static_cast<float>(u[a]);
                }
                for (std::size_t a = 0; a < 3; ++a) s.force[a * N + n] = static_cast<float>(f[a]);
            }
    return s;
}

inline std::vector<std::byte> words_of(const md::ModelRegistry& reg, const std::vector<std::uint8_t>& wall) {
    const md::BitGroup* kind = reg.celltypes.find("kind");
    REQUIRE(kind != nullptr);
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    const std::uint32_t code[2] = {kind->code("fluid"), kind->code("wall")};
    std::vector<std::byte> out(wall.size() * w);
    for (std::size_t n = 0; n < wall.size(); ++n) std::memcpy(&out[n * w], &code[wall[n] != 0 ? 1 : 0], w);
    return out;
}

struct Single {
    sm::BuiltModel built;
    sm::Driver drv;
    explicit Single(const md::ModelConfig& cfg)
        : built(sm::build_model(be::test_device(), turbolbm_m13b::modules(), cfg)),
          drv(be::test_device(), built, turbolbm_m12b::computed_schedule(turbolbm_m13b::modules(), built)) {}
};

struct Views {
    std::vector<float> in, out;
    std::vector<std::byte> raw;
};
struct Diffs {
    std::size_t in = 0, out = 0, raw = 0;
    std::size_t total() const { return in + out + raw; }
};

inline Views views_of(Single& s) {
    Views v;
    v.in = s.drv.incoming("f");
    v.out = s.drv.outgoing("f");
    const sm::RawState st = s.drv.raw_state();
    for (const auto& f : st.fields)
        if (f.first == "f") v.raw = f.second;
    return v;
}
inline Views views_of(sm::BlockGroup& g, bool with_raw) {
    Views v;
    v.in = g.incoming("f");
    v.out = g.outgoing("f");
    if (with_raw) v.raw = g.raw_owned("f");
    return v;
}

inline std::size_t count_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], sizeof(float)) != 0 ? 1u : 0u;
    return d;
}
inline std::size_t count_diff(const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i] ? 1u : 0u;
    return d;
}
inline Diffs diff_of(const Views& expected, const Views& got, bool with_raw) {
    Diffs d;
    d.in = count_diff(expected.in, got.in);
    d.out = count_diff(expected.out, got.out);
    d.raw = with_raw ? count_diff(expected.raw, got.raw) : 0u;
    return d;
}

inline std::vector<std::uint8_t> excluded_slots(const Case& c) {
    if (c.mode != md::WallMode::implicit) return {};
    bool any = false;
    for (std::size_t a = 0; a < 3; ++a) any = any || (!c.periodic[a] && !c.cuts[a].empty());
    if (!any) return {};
    const turbolbm::Lattice& lat = turbolbm::lattice(c.lattice);
    const std::size_t N = c.cells();
    std::vector<std::uint8_t> mask(static_cast<std::size_t>(lat.q) * N, 0);
    for (int k = 1; k < lat.q; ++k) {
        const int i = (k % 2 != 0) ? k : k - 1;
        const std::array<int, 3>& ci = lat.c[static_cast<std::size_t>(i)];
        for (std::uint32_t z = 0; z < c.global[2]; ++z)
            for (std::uint32_t y = 0; y < c.global[1]; ++y)
                for (std::uint32_t x = 0; x < c.global[0]; ++x) {
                    const std::int64_t m[3] = {x, y, z};
                    bool crosses = false;
                    for (std::size_t a = 0; a < 3; ++a) {
                        const std::int64_t q = m[a] - ci[a];
                        if ((q < 0 || q >= static_cast<std::int64_t>(c.global[a])) && !c.periodic[a] && !c.cuts[a].empty()) crosses = true;
                    }
                    if (crosses) mask[static_cast<std::size_t>(k) * N + c.index(x, y, z)] = 1;
                }
    }
    return mask;
}

inline std::size_t raw_diff(const std::vector<std::byte>& a, const std::vector<std::byte>& b, const std::vector<std::uint8_t>& skip) {
    if (skip.empty()) return count_diff(a, b);
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    REQUIRE(a.size() == skip.size() * sizeof(float));
    std::size_t d = 0;
    for (std::size_t i = 0; i < skip.size(); ++i)
        if (skip[i] == 0 && std::memcmp(&a[i * sizeof(float)], &b[i * sizeof(float)], sizeof(float)) != 0) ++d;
    return d;
}

struct Options {
    sm::ExchangeFault fault = sm::ExchangeFault::none;
    sm::GeometryFault geometry_fault = sm::GeometryFault::none;
    std::vector<be::Device*> devices;
    std::vector<std::uint32_t> device_of_block;
};

inline std::unique_ptr<sm::BlockGroup> make_group(const Case& c, const Options& o = {}) {
    std::vector<be::Device*> devs = o.devices;
    if (devs.empty()) devs.push_back(&be::test_device());
    sm::BlockGroupConfig bc;
    bc.model = model_config(c);
    bc.partition = c.partition(static_cast<std::uint32_t>(devs.size()), o.device_of_block);
    bc.driver.geometry_fault = o.geometry_fault;
    bc.fault = o.fault;
    return std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devs.data(), devs.size()), turbolbm_m13b::modules(), bc);
}

inline std::vector<float> activation_values(const turbolbm::Lattice& lat, std::size_t cells) {
    std::vector<float> v;
    v.reserve(cells * static_cast<std::size_t>(lat.q));
    const double rho = 1.01, u[3] = {0.02, -0.01, 0.0};
    const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    for (std::size_t i = 0; i < cells; ++i)
        for (int k = 0; k < lat.q; ++k) {
            const auto& c = lat.c[static_cast<std::size_t>(k)];
            const double cu = c[0] * u[0] + c[1] * u[1] + c[2] * u[2];
            const double w = lat.w[static_cast<std::size_t>(k)];
            v.push_back(static_cast<float>(w * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu) - w));
        }
    return v;
}

class Pair {
public:
    Case c;
    md::ModelConfig cfg;
    Global g;
    std::unique_ptr<Single> single;
    std::unique_ptr<sm::BlockGroup> group;
    std::uint64_t t = 0;

    explicit Pair(const Case& cs, const Options& o = {}) : c(cs), cfg(model_config(cs)), g(make_global(cs)), single(std::make_unique<Single>(cfg)), group(make_group(cs, o)) {}

    void start() {
        const std::vector<std::byte> ct = words_of(single->built.registry, g.wall);
        const std::vector<std::byte> rho = turbolbm_m09b::bytes_of(g.rho), u = turbolbm_m09b::bytes_of(g.u);
        const auto both = [&](const char* name, const std::vector<std::byte>& bytes) {
            single->drv.write_field(name, bytes);
            group->write_field(name, bytes);
        };
        both("celltype", ct);
        both("rho", rho);
        both("u", u);
        if (c.force_static) {
            const std::vector<std::byte> f = turbolbm_m09b::bytes_of(g.force);
            single->drv.write_field("force_static", f);
            group->write_field("force_static", f);
        }
        CHECK(group->read_field("rho") == rho);
        CHECK(group->read_field("u") == u);
        CHECK(group->read_field("celltype") == ct);
        single->drv.setup();
        group->setup();
        t = 0;
        std::size_t walls = 0;
        for (std::uint8_t w : g.wall) walls += w;
        REQUIRE(walls > 0);
        REQUIRE(walls < g.wall.size());
    }
    void advance(std::uint64_t n) {
        if (n == 0) return;
        single->drv.run(n, "lean");
        group->run(n, "lean");
        t += n;
        REQUIRE(single->drv.step() == t);
        REQUIRE(group->step() == t);
    }
    void advance_to(std::uint64_t target) {
        REQUIRE(target >= t);
        advance(target - t);
    }
    Diffs diff() {
        const Views a = views_of(*single), b = views_of(*group, true);
        Diffs d;
        d.in = count_diff(a.in, b.in);
        d.out = count_diff(a.out, b.out);
        d.raw = raw_diff(a.raw, b.raw, excluded_slots(c));
        return d;
    }
    void change(const std::vector<std::uint8_t>& wall_after, const std::vector<std::uint64_t>& to_fluid) {
        const std::vector<std::byte> words = words_of(single->built.registry, wall_after);
        sm::Activation act;
        act.set = "f";
        act.cells = to_fluid;
        act.values = activation_values(turbolbm::lattice(c.lattice), to_fluid.size());
        std::vector<sm::Activation> acts;
        if (!to_fluid.empty()) acts.push_back(act);
        single->drv.change_cells(words, acts);
        group->change_cells(words, acts);
        g.wall = wall_after;
    }
};

inline void check_equal(Pair& p, const std::vector<std::uint64_t>& times) {
    for (const std::uint64_t t : times) {
        p.advance_to(t);
        const Diffs d = p.diff();
        INFO(p.c.label() << ", t = " << t);
        CHECK(d.in == 0);
        CHECK(d.out == 0);
        CHECK(d.raw == 0);
    }
}

inline void run_case(const Case& c, const std::vector<std::uint64_t>& times, const Options& o = {}) {
    INFO(c.label());
    Pair p(c, o);
    p.start();
    check_equal(p, times);
}

}
