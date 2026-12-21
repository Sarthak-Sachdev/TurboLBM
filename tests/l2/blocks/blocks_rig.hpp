#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../l1/blocks/blocks_rig.hpp"
#include "base/exact_sum.hpp"

namespace turbolbm_m26 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
namespace dm = turbolbm::domain;
namespace m13 = turbolbm_m13b;
namespace m24 = turbolbm_m24;

using U3 = std::array<std::uint32_t, 3>;

enum class Kind : std::uint8_t { fluid = 0, wall = 1, moving = 2, pressure = 3 };
inline const char* kind_name(Kind k) {
    switch (k) {
        case Kind::fluid: return "fluid";
        case Kind::wall: return "wall";
        case Kind::moving: return "moving_wall";
        case Kind::pressure: return "pressure";
    }
    return "";
}
inline bool wall_like(std::uint8_t k) { return k != static_cast<std::uint8_t>(Kind::fluid); }

struct Case {
    const char* lattice = "d2q9";
    U3 global{12, 10, 1};
    std::array<std::vector<std::uint32_t>, 3> cuts{};
    md::WallMode mode = md::WallMode::one_step;
    std::array<bool, 3> periodic{true, true, true};
    md::Elem storage = md::Elem::f32;
    m13::Coll coll = m13::Coll::srt;
    bool moving = false, pressure = false, local = false;
    bool force_field = false;
    bool les = false;
    bool quiet = false;
    bool sums = false;
    bool pin_cut = false;
    bool bodies = false;
    std::array<std::uint32_t, 3> body_lo{0, 0, 0}, body_hi{0, 0, 0};
    std::array<double, 3> body_force{1e-5, -2e-5, 1.5e-5};
    double omega = 1.6;
    std::uint32_t seed = 1;
    unsigned layer_pct = 25, edge_pct = 45, body_pct = 12, moving_pct = 25, pressure_pct = 20;

    int dim() const { return turbolbm::lattice(lattice).dim; }
    std::size_t cells() const { return static_cast<std::size_t>(global[0]) * global[1] * global[2]; }
    std::size_t index(std::uint32_t x, std::uint32_t y, std::uint32_t z) const { return x + static_cast<std::size_t>(global[0]) * (y + static_cast<std::size_t>(global[1]) * z); }
    std::string label() const {
        std::string s = std::string(lattice) + (mode == md::WallMode::one_step ? " one_step " : " implicit ") + m13::storage_name(storage) + " " + std::to_string(global[0]) + "x" + std::to_string(global[1]) + "x" +
                        std::to_string(global[2]) + " cuts";
        for (std::size_t a = 0; a < 3; ++a) {
            s += " [";
            for (std::uint32_t k : cuts[a]) s += std::to_string(k) + " ";
            s += "]";
        }
        s += " periodic ";
        for (std::size_t a = 0; a < 3; ++a) s += periodic[a] ? "p" : "w";
        return s;
    }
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
    bool on_lined_face(std::uint32_t x, std::uint32_t y, std::uint32_t z) const {
        const std::uint32_t c[3] = {x, y, z};
        for (std::size_t a = 0; a < 3; ++a)
            if (!periodic[a] && global[a] > 1 && (c[a] == 0 || c[a] + 1 == global[a])) return true;
        return false;
    }
};

inline md::ModelConfig model_config(const Case& c) {
    m13::Row row{m13::LatSpec{c.lattice, c.global}, c.coll, c.storage, c.mode};
    row.moving = c.moving;
    row.local = c.local;
    row.pressure = c.pressure;
    md::ModelConfig cfg = m13::config_of(row, "streaming.inplace");
    const auto at = std::find(cfg.modules.begin(), cfg.modules.end(), "output.fields");
    REQUIRE(at != cfg.modules.end());
    std::vector<std::string> extra;
    if (c.force_field) extra.push_back("force.static");
    if (c.les) {
        extra.push_back("subgrid.smagorinsky");
        extra.push_back("subgrid.nu_t");
        cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    }
    cfg.modules.insert(at, extra.begin(), extra.end());
    const bool d3 = turbolbm::lattice(c.lattice).dim == 3;
    cfg.params["body_force"] = md::ParamValue{{c.body_force[0], c.body_force[1], d3 ? c.body_force[2] : 0.0}, false};
    cfg.params["omega"] = md::ParamValue{{c.omega}, false};
    if (c.coll == m13::Coll::trt) cfg.params["trt_lambda"] = md::ParamValue{{3.0 / 16.0}, false};
    if (c.sums) cfg.modules.push_back("observe.sums");
    if (c.bodies) {
        cfg.modules.push_back("observe.force");
        cfg.modules.push_back("observe.body_ids");
    }
    cfg.block = md::BlockGeometry{c.global, {false, false, false}, 0};
    return cfg;
}

struct State {
    std::vector<std::uint8_t> kind;
    std::vector<float> rho, u, force;
    std::vector<std::uint64_t> body_cells;
    std::vector<std::uint32_t> body_ids;
};

inline void set_cell(const Case& c, State& s, std::uint32_t x, std::uint32_t y, std::uint32_t z, Kind k, float rho, float u0, float u1, float u2) {
    const std::size_t N = c.cells(), n = c.index(x, y, z);
    const float u[3] = {u0, u1, u2};
    s.kind[n] = static_cast<std::uint8_t>(k);
    s.rho[n] = rho;
    for (int a = 0; a < c.dim(); ++a) s.u[static_cast<std::size_t>(a) * N + n] = u[a];
}

inline void pin_cut_cells(const Case& c, State& s) {
    for (std::size_t a = 0; a < 3; ++a)
        for (const std::uint32_t k : c.cuts[a]) {
            const std::size_t b = (a + 1) % 3, d = (a + 2) % 3, lat = c.global[b] > 1 ? b : d;
            for (int pass = 0; pass < 2; ++pass) {
                std::uint32_t pos[3] = {0, 0, 0};
                pos[b] = c.global[b] > 1 ? (pass == 0 ? c.global[b] / 3 : 2 * c.global[b] / 3) : 0;
                pos[d] = c.global[d] > 1 ? (pass == 0 ? c.global[d] / 3 : 2 * c.global[d] / 3) : 0;
                for (int side = 0; side < 2; ++side) {
                    std::uint32_t at[3] = {pos[0], pos[1], pos[2]};
                    at[a] = side == 0 ? k - 1 : k;
                    const bool pressure_here = (side == 0) == (pass == 0);
                    for (const int dl : {-1, 1}) {
                        std::uint32_t nb[3] = {at[0], at[1], at[2]};
                        nb[lat] = static_cast<std::uint32_t>(static_cast<std::int64_t>(nb[lat]) + dl);
                        if (nb[lat] < c.global[lat]) set_cell(c, s, nb[0], nb[1], nb[2], Kind::fluid, 1.0f, 0.01f, 0.0f, 0.0f);
                    }
                    if (pressure_here) set_cell(c, s, at[0], at[1], at[2], c.pressure ? Kind::pressure : Kind::wall, c.pressure ? 1.005f : 1.0f, 0.0f, 0.0f, 0.0f);
                    else set_cell(c, s, at[0], at[1], at[2], c.moving ? Kind::moving : Kind::wall, 1.0f, c.moving ? 0.04f : 0.0f, c.moving ? -0.02f : 0.0f, c.moving ? 0.01f : 0.0f);
                }
            }
        }
}

inline State make_state(const Case& c) {
    const std::size_t N = c.cells();
    const int dim = c.dim();
    State s;
    s.kind.assign(N, 0);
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
                const bool is_wall = wg() % 100u < pct;
                const unsigned pick = wg() % 100u;
                Kind k = Kind::fluid;
                if (is_wall) {
                    k = Kind::wall;
                    if (c.moving && pick < c.moving_pct) k = Kind::moving;
                    else if (c.pressure && pick >= 100u - c.pressure_pct) k = Kind::pressure;
                }
                if (c.on_lined_face(x, y, z)) k = Kind::wall;
                s.kind[n] = static_cast<std::uint8_t>(k);
                const double rho = 1.0 + 0.02 * (2.0 * m24::unif(vg) - 1.0);
                const double rho_p = 1.0 + 0.01 * (2.0 * m24::unif(vg) - 1.0);
                double u[3] = {0.0, 0.0, 0.0}, um[3] = {0.0, 0.0, 0.0}, f[3] = {0.0, 0.0, 0.0};
                for (int a = 0; a < dim; ++a) u[a] = 0.03 * (2.0 * m24::unif(vg) - 1.0);
                for (int a = 0; a < dim; ++a) um[a] = 0.05 * (2.0 * m24::unif(vg) - 1.0);
                for (int a = 0; a < dim; ++a) f[a] = 1e-4 * (2.0 * m24::unif(vg) - 1.0);
                if (k == Kind::fluid && !c.quiet) {
                    s.rho[n] = static_cast<float>(rho);
                    for (int a = 0; a < dim; ++a) s.u[static_cast<std::size_t>(a) * N + n] = static_cast<float>(u[a]);
                } else if (k == Kind::moving) {
                    for (int a = 0; a < dim; ++a) s.u[static_cast<std::size_t>(a) * N + n] = static_cast<float>(um[a]);
                } else if (k == Kind::pressure) {
                    s.rho[n] = static_cast<float>(rho_p);
                }
                for (std::size_t a = 0; a < 3; ++a) s.force[a * N + n] = static_cast<float>(f[a]);
            }
    if (c.pin_cut) pin_cut_cells(c, s);
    if (c.bodies) {
        std::fill(s.kind.begin(), s.kind.end(), static_cast<std::uint8_t>(Kind::fluid));
        for (std::uint32_t z = c.body_lo[2]; z < c.body_hi[2]; ++z)
            for (std::uint32_t y = c.body_lo[1]; y < c.body_hi[1]; ++y)
                for (std::uint32_t x = c.body_lo[0]; x < c.body_hi[0]; ++x) {
                    s.kind[c.index(x, y, z)] = static_cast<std::uint8_t>(Kind::wall);
                    s.body_cells.push_back(c.index(x, y, z));
                    s.body_ids.push_back(1u);
                }
    }
    return s;
}

inline std::vector<std::byte> words_of(const md::ModelRegistry& reg, const std::vector<std::uint8_t>& kind) {
    const md::BitGroup* g = reg.celltypes.find("kind");
    REQUIRE(g != nullptr);
    const std::size_t w = md::elem_bytes(reg.celltypes.elem());
    std::uint32_t code[4] = {g->code("fluid"), g->code("wall"), 0, 0};
    if (std::find(kind.begin(), kind.end(), static_cast<std::uint8_t>(Kind::moving)) != kind.end()) code[2] = g->code("moving_wall");
    if (std::find(kind.begin(), kind.end(), static_cast<std::uint8_t>(Kind::pressure)) != kind.end()) code[3] = g->code("pressure");
    std::vector<std::byte> out(kind.size() * w);
    for (std::size_t n = 0; n < kind.size(); ++n) std::memcpy(&out[n * w], &code[kind[n]], w);
    return out;
}

inline std::size_t cut_links_wall_like(const Case& c, const State& s, const dm::Partition& part) {
    const turbolbm::Lattice& lat = turbolbm::lattice(c.lattice);
    std::size_t count = 0;
    for (std::uint32_t z = 0; z < c.global[2]; ++z)
        for (std::uint32_t y = 0; y < c.global[1]; ++y)
            for (std::uint32_t x = 0; x < c.global[0]; ++x) {
                const std::size_t n = c.index(x, y, z);
                const std::uint32_t me = part.owner({x, y, z});
                for (int k = 1; k < lat.q; k += 2) {
                    std::int64_t p[3] = {x + static_cast<std::int64_t>(lat.c[static_cast<std::size_t>(k)][0]), y + static_cast<std::int64_t>(lat.c[static_cast<std::size_t>(k)][1]),
                                         z + static_cast<std::int64_t>(lat.c[static_cast<std::size_t>(k)][2])};
                    bool ok = true;
                    for (std::size_t a = 0; a < 3; ++a) {
                        const std::int64_t extent = static_cast<std::int64_t>(c.global[a]);
                        if (p[a] >= 0 && p[a] < extent) continue;
                        if (c.periodic[a] || c.cuts[a].empty()) p[a] = (p[a] + extent) % extent;
                        else ok = false;
                    }
                    if (!ok) continue;
                    const std::size_t m = c.index(static_cast<std::uint32_t>(p[0]), static_cast<std::uint32_t>(p[1]), static_cast<std::uint32_t>(p[2]));
                    const std::uint32_t other = part.owner({static_cast<std::uint32_t>(p[0]), static_cast<std::uint32_t>(p[1]), static_cast<std::uint32_t>(p[2])});
                    if (other != me && (wall_like(s.kind[n]) || wall_like(s.kind[m]))) ++count;
                }
            }
    return count;
}

inline std::vector<std::uint8_t> excluded_slots(const Case& c, std::size_t& count) {
    count = 0;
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
                        const std::int64_t p = m[a] - ci[a];
                        if ((p < 0 || p >= static_cast<std::int64_t>(c.global[a])) && !c.periodic[a] && !c.cuts[a].empty()) crosses = true;
                    }
                    if (crosses) {
                        mask[static_cast<std::size_t>(k) * N + c.index(x, y, z)] = 1;
                        ++count;
                    }
                }
    }
    return mask;
}

inline std::size_t raw_diff(const std::vector<std::byte>& a, const std::vector<std::byte>& b, std::size_t eb, const std::vector<std::uint8_t>& skip) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    if (skip.empty()) return m24::count_diff(a, b);
    const std::size_t slots = a.size() / eb;
    REQUIRE(slots == skip.size());
    std::size_t d = 0;
    for (std::size_t i = 0; i < slots; ++i)
        if (skip[i] == 0 && std::memcmp(&a[i * eb], &b[i * eb], eb) != 0) ++d;
    return d;
}

struct Ref {
    sm::BuiltModel built;
    sm::Driver drv;
    Ref(be::Device& dev, const md::ModelConfig& cfg)
        : built(sm::build_model(dev, m13::modules(), cfg)), drv(dev, built, turbolbm_m12b::computed_schedule(m13::modules(), built)) {}
};

struct Faults {
    sm::ExchangeFault exchange = sm::ExchangeFault::none;
    sm::GeometryFault geometry = sm::GeometryFault::none;
};

struct Diffs {
    std::size_t in = 0, out = 0, raw = 0;
    std::size_t total() const { return in + out + raw; }
};

class Pair {
public:
    Case c;
    md::ModelConfig cfg;
    State s;
    std::unique_ptr<Ref> ref;
    std::unique_ptr<sm::BlockGroup> group;
    std::vector<std::uint8_t> skip;
    std::size_t skipped = 0;
    std::uint64_t t = 0;

    explicit Pair(const Case& cs, Faults faults = {}, std::vector<be::Device*> devices = {}, std::vector<std::uint32_t> device_of_block = {}, be::Device* ref_device = nullptr)
        : c(cs), cfg(model_config(cs)), s(make_state(cs)) {
        const turbolbm::Lattice& lat = turbolbm::lattice(c.lattice);
        for (int k = 1; k < lat.q; ++k) REQUIRE(lat.opp[static_cast<std::size_t>(k)] == ((k % 2 != 0) ? k + 1 : k - 1));
        ref = std::make_unique<Ref>(ref_device != nullptr ? *ref_device : be::test_device(), cfg);
        if (devices.empty()) devices.push_back(&be::test_device());
        sm::BlockGroupConfig bc;
        bc.model = cfg;
        bc.partition = c.partition(static_cast<std::uint32_t>(devices.size()), std::move(device_of_block));
        bc.driver.geometry_fault = faults.geometry;
        bc.fault = faults.exchange;
        group = std::make_unique<sm::BlockGroup>(std::span<be::Device* const>(devices.data(), devices.size()), m13::modules(), bc);
        skip = excluded_slots(c, skipped);
    }

    void start() {
        const std::vector<std::byte> ct = words_of(ref->built.registry, s.kind);
        const std::vector<std::byte> rho = turbolbm_m09b::bytes_of(s.rho), u = turbolbm_m09b::bytes_of(s.u);
        const auto both = [&](const char* name, const std::vector<std::byte>& bytes) {
            ref->drv.write_field(name, bytes);
            group->write_field(name, bytes);
        };
        both("celltype", ct);
        both("rho", rho);
        both("u", u);
        if (c.force_field) both("force_static", turbolbm_m09b::bytes_of(s.force));
        if (c.bodies) {
            std::vector<std::byte> payload(s.body_ids.size() * sizeof(std::uint32_t));
            std::memcpy(payload.data(), s.body_ids.data(), payload.size());
            ref->drv.set_sparse_list("body_id", s.body_cells, payload);
            group->set_sparse_list("body_id", s.body_cells, payload);
        }
        CHECK(group->read_field("celltype") == ct);
        CHECK(group->read_field("rho") == rho);
        CHECK(group->read_field("u") == u);
        ref->drv.setup();
        group->setup();
        t = 0;
        std::size_t count[4] = {0, 0, 0, 0};
        for (std::uint8_t k : s.kind) ++count[k];
        REQUIRE(count[0] > 0);
        REQUIRE(count[1] + count[2] + count[3] > 0);
        if (c.moving) REQUIRE(count[2] > 0);
        if (c.pressure) REQUIRE(count[3] > 0);
        REQUIRE(cut_links_wall_like(c, s, group->partition()) > 0);
        if (!skip.empty()) REQUIRE(skipped > 0);
    }
    void advance(std::uint64_t n) {
        if (n == 0) return;
        ref->drv.run(n, "lean");
        group->run(n, "lean");
        t += n;
        REQUIRE(ref->drv.step() == t);
        REQUIRE(group->step() == t);
    }
    void advance_to(std::uint64_t target) {
        REQUIRE(target >= t);
        advance(target - t);
    }
    void writing_step() {
        ref->drv.run(1, "writing");
        group->run(1, "writing");
        ++t;
        REQUIRE(ref->drv.step() == t);
        REQUIRE(group->step() == t);
    }
    Diffs diff() {
        Diffs d;
        d.in = m24::count_diff(ref->drv.incoming("f"), group->incoming("f"));
        d.out = m24::count_diff(ref->drv.outgoing("f"), group->outgoing("f"));
        const sm::RawState st = ref->drv.raw_state();
        std::vector<std::byte> expected;
        for (const auto& f : st.fields)
            if (f.first == "f") expected = f.second;
        d.raw = raw_diff(expected, group->raw_owned("f"), m13::storage_bytes(c.storage), skip);
        return d;
    }
    std::size_t field_diff() {
        return m24::count_diff(ref->drv.read_field("rho"), group->read_field("rho")) + m24::count_diff(ref->drv.read_field("u"), group->read_field("u"));
    }
    void change(const std::vector<std::uint8_t>& kind_after, const std::vector<std::uint64_t>& to_fluid) {
        const std::vector<std::byte> words = words_of(ref->built.registry, kind_after);
        sm::Activation act;
        act.set = "f";
        act.cells = to_fluid;
        act.values = m24::activation_values(turbolbm::lattice(c.lattice), to_fluid.size());
        std::vector<sm::Activation> acts;
        if (!to_fluid.empty()) acts.push_back(act);
        ref->drv.change_cells(words, acts);
        group->change_cells(words, acts);
        s.kind = kind_after;
    }
};

inline void check_equal(Pair& p, const std::vector<std::uint64_t>& times, bool writing = true) {
    const auto compare = [&](const char* what, bool fields) {
        const Diffs d = p.diff();
        INFO(p.c.label() << ", " << what << ", t = " << p.t);
        CHECK(d.in == 0);
        CHECK(d.out == 0);
        CHECK(d.raw == 0);
        if (fields) CHECK(p.field_diff() == 0);
    };
    for (const std::uint64_t t : times) {
        p.advance_to(t);
        compare("views", false);
    }
    if (writing) {
        p.writing_step();
        compare("views and fields after a writing step", true);
    }
}

inline void run_case(const Case& c, const std::vector<std::uint64_t>& times, bool writing = true, Faults faults = {}) {
    INFO(c.label());
    Pair p(c, faults);
    p.start();
    check_equal(p, times, writing);
}

inline std::size_t total_diff(const Case& c, const std::vector<std::uint64_t>& times, Faults faults) {
    Pair p(c, faults);
    p.start();
    std::size_t total = 0;
    for (const std::uint64_t t : times) {
        p.advance_to(t);
        total += p.diff().total();
    }
    return total;
}

inline std::vector<std::uint64_t> pick_cells(const Pair& p, std::uint8_t want, unsigned period, const std::vector<std::uint64_t>& skip) {
    std::vector<std::uint64_t> all, out;
    for (std::uint32_t z = 0; z < p.c.global[2]; ++z)
        for (std::uint32_t y = 0; y < p.c.global[1]; ++y)
            for (std::uint32_t x = 0; x < p.c.global[0]; ++x) {
                const std::size_t n = p.c.index(x, y, z);
                if (p.s.kind[n] == want && p.c.in_cut_layer(x, y, z) && !p.c.on_lined_face(x, y, z) && !std::binary_search(skip.begin(), skip.end(), static_cast<std::uint64_t>(n))) all.push_back(n);
            }
    for (std::size_t i = 0; i < all.size(); i += period) out.push_back(all[i]);
    return out;
}

inline std::size_t run_conversions(const Case& c, Faults faults, bool expect_equal) {
    Pair p(c, faults);
    p.start();
    std::size_t total = 0;
    const auto compare = [&](const char* when) {
        const Diffs d = p.diff();
        total += d.total();
        if (expect_equal) {
            INFO(c.label() << ", " << when << ", t = " << p.t);
            CHECK(d.in == 0);
            CHECK(d.out == 0);
            CHECK(d.raw == 0);
        }
    };
    compare("start");
    std::vector<std::uint64_t> to_wall;
    for (int step = 1; step <= 40; ++step) {
        p.advance(1);
        compare("step");
        if (p.t == 12) {
            to_wall = pick_cells(p, static_cast<std::uint8_t>(Kind::fluid), 5, {});
            REQUIRE(to_wall.size() > 3);
            std::vector<std::uint8_t> after = p.s.kind;
            for (std::uint64_t n : to_wall) after[n] = static_cast<std::uint8_t>(Kind::wall);
            p.change(after, {});
            compare("after the conversion to wall");
        }
        if (p.t == 30) {
            std::vector<std::uint64_t> to_fluid = pick_cells(p, static_cast<std::uint8_t>(Kind::wall), 3, to_wall);
            REQUIRE(to_fluid.size() > 3);
            to_fluid.insert(to_fluid.end(), to_wall.begin(), to_wall.end());
            std::sort(to_fluid.begin(), to_fluid.end());
            std::vector<std::uint8_t> after = p.s.kind;
            for (std::uint64_t n : to_fluid) after[n] = static_cast<std::uint8_t>(Kind::fluid);
            p.change(after, to_fluid);
            compare("after the conversion to fluid");
        }
    }
    return total;
}

inline std::string env_string(const char* name) {
    std::string v;
#ifdef _MSC_VER
    char* env = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&env, &len, name) == 0 && env != nullptr) {
        v = env;
        std::free(env);
    }
#else
    if (const char* env = std::getenv(name)) v = env;
#endif
    return v;
}

struct DeviceSet {
    std::vector<std::unique_ptr<be::Device>> owned;
    std::vector<be::Device*> ptrs;
    std::string reason;
    bool ok() const { return ptrs.size() >= 2; }
};

inline DeviceSet select_devices() {
    DeviceSet ds;
    const std::string spec = env_string("TURBOLBM_TEST_DEVICES");
    if (spec.empty()) {
        ds.reason = "TURBOLBM_TEST_DEVICES is not set";
        return ds;
    }
    std::vector<std::string> tokens;
    std::string cur;
    for (const char ch : spec + ",") {
        if (ch == ',' || ch == ';') {
            const std::size_t b = cur.find_first_not_of(" \t");
            const std::size_t e = cur.find_last_not_of(" \t");
            if (b != std::string::npos) tokens.push_back(cur.substr(b, e - b + 1));
            cur.clear();
        } else {
            cur += ch;
        }
    }
    be::test_cache_root();
    be::OpenWatchdog watchdog;
    const std::vector<be::DeviceInfo> all = be::enumerate();
    std::vector<be::DeviceInfo> picks;
    for (const std::string& tok : tokens) {
        std::string low = tok;
        std::transform(low.begin(), low.end(), low.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        const be::DeviceInfo* found = nullptr;
        for (const be::DeviceInfo& d : all)
            if (low == "cpu" ? d.is_cpu : d.name.find(tok) != std::string::npos) {
                found = &d;
                break;
            }
        if (found == nullptr) {
            ds.reason = "no device matches '" + tok + "'";
            return ds;
        }
        const bool dup = std::any_of(picks.begin(), picks.end(), [&](const be::DeviceInfo& p) { return p.platform_index == found->platform_index && p.device_index == found->device_index; });
        if (!dup) picks.push_back(*found);
    }
    if (picks.size() < 2) {
        ds.reason = "fewer than two distinct devices named in TURBOLBM_TEST_DEVICES";
        return ds;
    }
    try {
        for (const be::DeviceInfo& d : picks) {
            ds.owned.push_back(be::Device::open(d));
            ds.ptrs.push_back(ds.owned.back().get());
        }
    } catch (const std::exception& e) {
        ds.owned.clear();
        ds.ptrs.clear();
        ds.reason = std::string("a named device cannot be opened: ") + e.what();
    }
    return ds;
}

struct HostMass {
    std::uint64_t cells = 0;
    turbolbm::Fixed128 sum;
    double value() const { return static_cast<double>(cells) + sum.to_double(62); }
};
inline HostMass host_mass(const State& s, const std::vector<float>& incoming) {
    const std::size_t N = s.kind.size();
    REQUIRE(incoming.size() % N == 0);
    const std::size_t q = incoming.size() / N;
    HostMass m;
    for (std::size_t n = 0; n < N; ++n) {
        if (s.kind[n] != static_cast<std::uint8_t>(Kind::fluid)) continue;
        ++m.cells;
        for (std::size_t k = 0; k < q; ++k) {
            const std::optional<std::int64_t> v = turbolbm::to_fixed(static_cast<double>(incoming[k * N + n]), 62);
            REQUIRE(v.has_value());
            m.sum.add(*v);
        }
    }
    return m;
}

inline Case init_case(U3 global, md::WallMode mode, std::uint32_t seed) {
    Case c;
    c.lattice = "d2q9";
    c.global = global;
    if (global[0] == 24) c.cuts = {std::vector<std::uint32_t>{10}, std::vector<std::uint32_t>{8}, {}};
    else c.cuts = {std::vector<std::uint32_t>{6}, std::vector<std::uint32_t>{9}, {}};
    c.mode = mode;
    c.moving = true;
    c.pressure = mode == md::WallMode::one_step;
    c.force_field = true;
    c.seed = seed;
    return c;
}

}
