#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "backend/backend.hpp"
#include "l1_device.hpp"
#include "model/assembler/front_end.hpp"
#include "model/gen_streaming/addressing.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"
#include "sim/core/driver.hpp"
#include "sim/core/schedule.hpp"
#include "sim_core/sim_rig.hpp"

namespace turbolbm_m13b {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;

struct LatSpec {
    const char* name;
    std::array<std::uint32_t, 3> box;
};
inline const std::vector<LatSpec>& lattices() {
    static const std::vector<LatSpec> v = {{"d2q9", {24, 20, 1}}, {"d3q15", {12, 10, 8}}, {"d3q19", {12, 10, 8}}, {"d3q27", {12, 10, 8}}};
    return v;
}
inline const LatSpec& lat_spec(std::string_view name) {
    for (const LatSpec& l : lattices())
        if (name == l.name) return l;
    FAIL("unknown lattice of the matrix: " << std::string(name));
    return lattices().front();
}

enum class Coll : std::uint8_t { srt, trt, mrt };

struct Row {
    LatSpec lat;
    Coll coll = Coll::srt;
    md::Elem storage = md::Elem::f32;
    md::WallMode mode = md::WallMode::one_step;
    bool moving = false, eq = false, local = false;
    bool pressure = false;
};

inline const char* storage_name(md::Elem e) { return e == md::Elem::f32 ? "f32" : (e == md::Elem::f16s ? "f16s" : "f16c"); }
inline std::size_t storage_bytes(md::Elem e) { return e == md::Elem::f32 ? 4u : 2u; }

inline std::string label(const Row& r) {
    const char* c = r.coll == Coll::srt ? "srt" : (r.coll == Coll::trt ? "trt" : "mrt");
    return std::string(r.lat.name) + " " + c + " " + storage_name(r.storage) + (r.mode == md::WallMode::one_step ? " one_step" : " implicit") +
           (r.moving ? (r.local ? " moving_wall local" : " moving_wall reference") : "") + (r.eq ? " equilibrium" : "") + (r.pressure ? " pressure" : "");
}

inline std::vector<Row> matrix_rows() {
    std::vector<Row> rows;
    const md::WallMode modes[2] = {md::WallMode::one_step, md::WallMode::implicit};
    for (const LatSpec& l : lattices())
        for (const md::Elem s : {md::Elem::f32, md::Elem::f16s})
            for (const md::WallMode m : modes) rows.push_back({l, Coll::srt, s, m});
    for (const LatSpec& l : lattices())
        if (std::string_view(l.name) == "d2q9" || std::string_view(l.name) == "d3q19")
            for (const md::WallMode m : modes) rows.push_back({l, Coll::srt, md::Elem::f16c, m});
    for (const LatSpec& l : lattices())
        for (const md::WallMode m : modes) rows.push_back({l, Coll::trt, md::Elem::f32, m});
    return rows;
}

struct RegistryHolder {
    md::ModuleRegistry reg;
    RegistryHolder() { reg.load_tree(turbolbm_m08::modules_root()); }
};
inline const md::ModuleRegistry& modules() {
    static RegistryHolder h;
    return h.reg;
}

inline bool in_registry(const std::string& module) { return modules().find(module) != nullptr; }

inline std::array<double, 3> body_force(const turbolbm::Lattice& lat) { return {1e-5, -2e-5, lat.dim == 3 ? 1.5e-5 : 0.0}; }

inline md::ModelConfig config_of(const Row& r, const char* streaming_module, const std::vector<double>& mrt_q = {}) {
    const turbolbm::Lattice& lat = turbolbm::lattice(r.lat.name);
    const std::string l = r.lat.name;
    md::ModelConfig cfg;
    const std::string coll = r.coll == Coll::srt ? "collision.srt" : (r.coll == Coll::trt ? "collision.trt" : "collision.mrt." + l);
    cfg.modules = {"lattice." + l, streaming_module, "boundary.wall", coll, "force.uniform", "output.fields"};
    if (r.moving) cfg.modules.push_back("boundary.moving_wall");
    if (r.local) cfg.modules.push_back("boundary.wall_density_local");
    if (r.eq) cfg.modules.push_back("boundary.equilibrium");
    if (r.pressure) cfg.modules.push_back("boundary.pressure");
    cfg.storage["f"] = r.storage;
    cfg.wall = r.mode;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    cfg.block = md::BlockGeometry{r.lat.box, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    if (r.coll == Coll::mrt) {
        REQUIRE(mrt_q.size() == static_cast<std::size_t>(lat.q) * static_cast<std::size_t>(lat.q));
        cfg.params["mrt_q"] = md::ParamValue{mrt_q, false};
    } else {
        cfg.params["omega"] = md::ParamValue{{1.6}, false};
    }
    const std::array<double, 3> f = body_force(lat);
    cfg.params["body_force"] = md::ParamValue{{f[0], f[1], f[2]}, false};
    return cfg;
}

enum class Kind : std::uint8_t { fluid = 0, wall = 1, moving_wall = 2, pressure = 3, equilibrium = 4 };
inline const char* kind_name(Kind k) {
    switch (k) {
        case Kind::fluid: return "fluid";
        case Kind::wall: return "wall";
        case Kind::moving_wall: return "moving_wall";
        case Kind::pressure: return "pressure";
        case Kind::equilibrium: return "equilibrium";
    }
    return "";
}

struct Fractions {
    double wall = 0.15, moving_wall = 0.03, pressure = 0.03;
    double equilibrium = 0.0;
    bool moving_u = false;
};

struct HostState {
    LatSpec lat{};
    const turbolbm::Lattice* L = nullptr;
    md::BlockGeometry block;
    std::uint64_t n_cells = 0;
    std::vector<Kind> kind;
    std::vector<float> rho, u;

    bool wall_like(std::uint64_t n) const { return kind[n] != Kind::fluid && kind[n] != Kind::equilibrium; }
    bool updated(std::uint64_t n) const { return kind[n] == Kind::fluid || kind[n] == Kind::equilibrium; }
    bool wall_link(std::uint64_t n, int k) const { return wall_like(md::neighbour_index(block, *L, n, k)); }
};

inline HostState make_state(const LatSpec& lat, Fractions fr = {}) {
    HostState hs;
    hs.lat = lat;
    hs.L = &turbolbm::lattice(lat.name);
    hs.block = md::BlockGeometry{lat.box, {false, false, false}, 0};
    hs.n_cells = hs.block.cells_padded();
    const std::size_t n_cells = static_cast<std::size_t>(hs.n_cells);
    hs.kind.assign(n_cells, Kind::fluid);
    hs.rho.assign(n_cells, 1.0f);
    hs.u.assign(3 * n_cells, 0.0f);
    std::mt19937 g(20261118);
    for (std::size_t n = 0; n < n_cells; ++n) {
        const double r = turbolbm_m09b::uniform(g);
        Kind k = Kind::fluid;
        if (r < fr.wall) k = Kind::wall;
        else if (r < fr.wall + fr.moving_wall) k = Kind::moving_wall;
        else if (r < fr.wall + fr.moving_wall + fr.pressure) k = Kind::pressure;
        const double rho = 1.0 + 0.02 * (2.0 * turbolbm_m09b::uniform(g) - 1.0);
        double u[3] = {0.0, 0.0, 0.0};
        for (int a = 0; a < hs.L->dim; ++a) u[a] = 0.03 * (2.0 * turbolbm_m09b::uniform(g) - 1.0);
        hs.kind[n] = k;
        if (k != Kind::fluid) continue;
        hs.rho[n] = static_cast<float>(rho);
        for (std::size_t a = 0; a < 3; ++a) hs.u[a * n_cells + n] = static_cast<float>(u[a]);
    }
    if (fr.equilibrium > 0.0 || fr.moving_u) {
        for (std::size_t n = 0; n < n_cells; ++n) {
            if (hs.kind[n] == Kind::moving_wall && fr.moving_u) {
                for (int a = 0; a < hs.L->dim; ++a) hs.u[static_cast<std::size_t>(a) * n_cells + n] = static_cast<float>(0.05 * (2.0 * turbolbm_m09b::uniform(g) - 1.0));
            } else if (hs.kind[n] == Kind::fluid && fr.equilibrium > 0.0 && turbolbm_m09b::uniform(g) < fr.equilibrium) {
                hs.kind[n] = Kind::equilibrium;
                hs.rho[n] = static_cast<float>(1.0 + 0.01 * (2.0 * turbolbm_m09b::uniform(g) - 1.0));
                for (int a = 0; a < hs.L->dim; ++a) hs.u[static_cast<std::size_t>(a) * n_cells + n] = static_cast<float>(0.03 * (2.0 * turbolbm_m09b::uniform(g) - 1.0));
            }
        }
    }
    return hs;
}

inline Fractions fractions_of(const Row& r) { return (r.moving || r.eq) ? Fractions{0.15, 0.03, 0.03, 0.03, true} : Fractions{}; }

inline std::size_t wall_link_count(const HostState& hs) {
    std::size_t count = 0;
    for (std::uint64_t n = 0; n < hs.n_cells; ++n)
        if (hs.updated(n))
            for (int k = 1; k < hs.L->q; ++k) count += hs.wall_link(n, k) ? 1u : 0u;
    return count;
}

inline std::unique_ptr<sm::BuiltModel> build_with_fault(be::Device& dev, const md::ModuleRegistry& reg, md::ModelConfig cfg, md::InitFault fault) {
    if (fault == md::InitFault::none) return std::make_unique<sm::BuiltModel>(sm::build_model(dev, reg, std::move(cfg)));
    for (const md::Flavour f : {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only})
        if (std::find(cfg.flavours.begin(), cfg.flavours.end(), f) == cfg.flavours.end()) cfg.flavours.push_back(f);
    md::ActiveSet active = md::resolve(reg, cfg.modules);
    md::ModelRegistry registry = md::build_registry(active, cfg);
    const std::unique_ptr<md::KernelFrontEnd> fe = md::make_front_end(cfg);
    md::ProgramSource source = md::assemble_with(reg, cfg, md::production_hooks(*fe, fault));
    registry.fields.check_fits(dev.info().mem_bytes, dev.info().max_alloc);
    std::vector<be::KernelSignature> sigs;
    for (const md::KernelInfo& k : source.kernels) {
        be::KernelSignature s;
        s.name = k.name;
        for (const md::KernelArg& a : k.args) s.args.emplace_back(a.name, a.type);
        sigs.push_back(std::move(s));
    }
    be::BuildOptions opt;
    opt.deterministic = cfg.deterministic;
    opt.f16s_variant = cfg.f16s == md::F16sVariant::hardware ? "hardware" : "software";
    std::unique_ptr<be::Program> program = dev.build(source.text, sigs, opt, &source.lines);
    return std::make_unique<sm::BuiltModel>(sm::BuiltModel{std::move(cfg), std::move(active), std::move(registry), std::move(source), std::move(program)});
}

struct Side {
    std::unique_ptr<sm::BuiltModel> built;
    std::unique_ptr<sm::Driver> drv;
    md::Elem storage = md::Elem::f32;

    Side(md::ModelConfig cfg, md::InitFault fault = md::InitFault::none, sm::DriverOptions options = {}) : storage(cfg.storage.at("f")) {
        be::Device& dev = be::test_device();
        built = build_with_fault(dev, modules(), std::move(cfg), fault);
        drv = std::make_unique<sm::Driver>(dev, *built, sm::prototype_schedule(built->source, built->active, built->config), options);
    }

    void load(const HostState& hs) {
        const md::BitGroup* kind = built->registry.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        turbolbm_m09b::State s(static_cast<std::size_t>(hs.n_cells));
        for (std::size_t n = 0; n < s.celltype.size(); ++n) s.celltype[n] = kind->code(kind_name(hs.kind[n]));
        s.rho = hs.rho;
        s.u.assign(hs.u.begin(), hs.u.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(hs.L->dim) * s.celltype.size()));
        turbolbm_m09b::load_state(*drv, *built, s);
    }
};

template <class T>
std::size_t differing(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) {
        MESSAGE("size mismatch: " << a.size() << " against " << b.size());
        return a.size() + b.size() + 1;
    }
    std::size_t d = 0, first = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0 && d++ == 0) first = i;
    if (d != 0) {
        std::uint64_t x = 0, y = 0;
        std::memcpy(&x, &a[first], sizeof(T));
        std::memcpy(&y, &b[first], sizeof(T));
        char buf[96];
        std::snprintf(buf, sizeof buf, "first %llx against %llx", static_cast<unsigned long long>(x), static_cast<unsigned long long>(y));
        MESSAGE(d << " of " << a.size() << " elements differ; first at index " << first << ": " << buf);
    }
    return d;
}

inline std::uint32_t pattern_at(const std::vector<std::byte>& raw, std::uint64_t i, std::size_t eb) {
    std::uint32_t w = 0;
    std::memcpy(&w, raw.data() + i * eb, eb);
    return w;
}

inline std::vector<std::uint32_t> gather_inplace_outgoing(const HostState& hs, md::WallMode mode, const std::vector<std::byte>& raw, std::size_t eb, unsigned parity) {
    const std::uint64_t n_cells = hs.n_cells;
    const int q = hs.L->q;
    REQUIRE(raw.size() == static_cast<std::size_t>(q) * n_cells * eb);
    std::vector<std::uint32_t> out(static_cast<std::size_t>(q) * n_cells, 0u);
    for (std::uint64_t n = 0; n < n_cells; ++n) {
        if (!hs.updated(n)) continue;
        for (int k = 0; k < q; ++k) {
            const bool target_wall = k > 0 && hs.wall_link(n, k);
            out[static_cast<std::size_t>(k) * n_cells + n] = pattern_at(raw, md::outgoing_address(hs.block, *hs.L, mode, n, k, parity, target_wall), eb);
        }
    }
    return out;
}

inline std::vector<std::uint32_t> gather_two_array_outgoing(const HostState& hs, const std::vector<std::byte>& raw, std::size_t eb, unsigned parity) {
    const std::uint64_t n_cells = hs.n_cells;
    const std::uint64_t q = static_cast<std::uint64_t>(hs.L->q);
    REQUIRE(raw.size() == 2u * q * n_cells * eb);
    std::vector<std::uint32_t> out(static_cast<std::size_t>(q * n_cells), 0u);
    for (std::uint64_t n = 0; n < n_cells; ++n) {
        if (!hs.updated(n)) continue;
        for (std::uint64_t k = 0; k < q; ++k) out[k * n_cells + n] = pattern_at(raw, parity * q * n_cells + k * n_cells + n, eb);
    }
    return out;
}

class Pair {
public:
    Pair(const Row& row, const HostState& hs, md::InitFault prod_fault = md::InitFault::none, md::InitFault ref_fault = md::InitFault::none,
         const std::vector<double>& mrt_q = {}, bool ref_plain = false)
        : row_(row), hs_(hs), prod_(config_of(row, "streaming.inplace", mrt_q), prod_fault), ref_(config_of(plain_of(row, ref_plain), "streaming.two_array", mrt_q), ref_fault) {
        prod_.load(hs_);
        ref_.load(hs_);
    }

    void setup() {
        prod_.drv->setup();
        ref_.drv->setup();
        t_ = 0;
    }
    void run_to(std::uint64_t t) {
        REQUIRE(t >= t_);
        if (t > t_) {
            prod_.drv->run(t - t_, "lean");
            ref_.drv->run(t - t_, "lean");
        }
        t_ = t;
    }
    std::uint64_t time() const { return t_; }

    std::size_t incoming_diff() {
        const std::vector<float> a = prod_.drv->incoming("f"), b = ref_.drv->incoming("f");
        REQUIRE(a.size() == static_cast<std::size_t>(hs_.L->q) * static_cast<std::size_t>(hs_.n_cells));
        return differing(a, b);
    }
    std::size_t outgoing_diff() {
        REQUIRE(t_ >= 1);
        const std::size_t eb = storage_bytes(row_.storage);
        const unsigned p = static_cast<unsigned>(t_ % 2);
        const std::vector<std::uint32_t> a = gather_inplace_outgoing(hs_, row_.mode, prod_.drv->read_field("f"), eb, p);
        const std::vector<std::uint32_t> b = gather_two_array_outgoing(hs_, ref_.drv->read_field("f"), eb, p);
        return differing(a, b);
    }
    std::size_t writing_diff() {
        prod_.drv->run(1, "writing");
        ref_.drv->run(1, "writing");
        ++t_;
        std::size_t d = differing(turbolbm_m09b::floats_of(prod_.drv->read_field("rho")), turbolbm_m09b::floats_of(ref_.drv->read_field("rho")));
        d += differing(turbolbm_m09b::floats_of(prod_.drv->read_field("u")), turbolbm_m09b::floats_of(ref_.drv->read_field("u")));
        return d;
    }

    Side& prod() { return prod_; }
    Side& ref() { return ref_; }

private:
    static Row plain_of(Row r, bool plain) {
        if (plain) r.moving = r.eq = r.local = r.pressure = false;
        return r;
    }
    Row row_;
    const HostState& hs_;
    Side prod_, ref_;
    std::uint64_t t_ = 0;
};

inline void check_pair_row(const Row& row, const std::vector<double>& mrt_q = {}) {
    INFO("row: " << label(row));
    const HostState hs = make_state(row.lat, fractions_of(row));
    Pair p(row, hs, md::InitFault::none, md::InitFault::none, mrt_q);
    p.setup();
    {
        INFO("t = 0");
        CHECK(p.incoming_diff() == 0);
    }
    for (const std::uint64_t t : {1u, 2u, 3u, 100u}) {
        INFO("t = " << t);
        p.run_to(t);
        CHECK(p.incoming_diff() == 0);
        CHECK(p.outgoing_diff() == 0);
        if (t == 3) {
            INFO("writing step at t = 3");
            CHECK(p.writing_diff() == 0);
        }
    }
    {
        INFO("writing step at t = 100 (the steps after t = 3 are counted by the pair)");
        CHECK(p.writing_diff() == 0);
    }
}

}
