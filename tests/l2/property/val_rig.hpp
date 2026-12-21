#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "common/draws.hpp"
#include "common/geometry.hpp"
#include "common/l2_rows.hpp"
#include "model/collision/mrt.hpp"
#include "model/lattice/lattice.hpp"
#include "sim/scheduler/graph.hpp"
#include "sim_core/sim_rig.hpp"

namespace turbolbm_l2 {

namespace be = turbolbm::backend;
namespace md = turbolbm::model;
namespace sm = turbolbm::sim;
using turbolbm_m09b::State;

struct PropRow {
    Lat lat;
    Op op;
    Store store;
};
inline std::string row_name(const PropRow& r) { return std::string(name(r.lat)) + " " + name(r.op) + " " + name(r.store); }
inline const turbolbm::Lattice& lattice_of(Lat l) { return turbolbm::lattice(name(l)); }
inline md::Elem elem_of(Store s) { return s == Store::f32 ? md::Elem::f32 : (s == Store::f16s ? md::Elem::f16s : md::Elem::f16c); }

inline std::vector<std::pair<Lat, Op>> lattice_operator_pairs() {
    std::vector<std::pair<Lat, Op>> v;
    for (const Lat l : {Lat::d2q9, Lat::d3q15, Lat::d3q19, Lat::d3q27})
        for (const Op c : {Op::srt, Op::trt, Op::mrt})
            if (!(c == Op::mrt && l == Lat::d3q27)) v.push_back({l, c});
    return v;
}

inline turbolbm_geom::Box box_of(Lat l) { return l == Lat::d2q9 ? turbolbm_geom::Box{64, 64, 1} : turbolbm_geom::Box{32, 32, 32}; }

constexpr double kTau = 0.6;
constexpr double kOmega = 1.0 / kTau;

inline md::ModelConfig prop_config(const PropRow& r, bool force, bool moments_only = false, bool two_array = false) {
    const std::string l = name(r.lat);
    md::ModelConfig cfg;
    const std::string coll = r.op == Op::srt ? "collision.srt" : (r.op == Op::trt ? "collision.trt" : "collision.mrt." + l);
    cfg.modules = {"lattice." + l, two_array ? "streaming.two_array" : "streaming.inplace", "boundary.wall", coll};
    if (force) cfg.modules.push_back("force.uniform");
    cfg.modules.push_back("observe.sums");
    cfg.modules.push_back("output.fields");
    cfg.storage["f"] = elem_of(r.store);
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing};
    if (moments_only) cfg.flavours.push_back(md::Flavour::moments_only);
    const turbolbm_geom::Box b = box_of(r.lat);
    cfg.block = md::BlockGeometry{{b.nx, b.ny, b.nz}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    if (r.op == Op::mrt) {
        md::MrtRates rates;
        rates.omega = kOmega;
        cfg.params["mrt_q"] = md::ParamValue{md::mrt_collision_matrix(turbolbm::lattice(l), rates), false};
    } else {
        cfg.params["omega"] = md::ParamValue{{kOmega}, false};
    }
    if (force) cfg.params["body_force"] = md::ParamValue{{1e-5, 0.0, 0.0}, false};
    return cfg;
}

inline double val7_mass_bound(Store s) { return s == Store::f32 ? 2.0e-6 : (s == Store::f16s ? 3.5e-4 : 8.5e-5); }
inline double val7_momentum_bound(Lat l, Op o, Store s) {
    if (s == Store::f16s) return 2.6e-2;
    if (s == Store::f16c) return 1.0e-2;
    const bool mrt = o == Op::mrt;
    switch (l) {
        case Lat::d2q9: return mrt ? 3.0e-8 : 1.4e-4;
        case Lat::d3q15: return mrt ? 4.8e-8 : 1.7e-4;
        case Lat::d3q19: return mrt ? 1.1e-7 : 2.3e-4;
        case Lat::d3q27: return 2.5e-4;
    }
    return 0.0;
}
inline double val8_u_bound(Lat l, std::uint64_t t) {
    const bool a = t == 100;
    switch (l) {
        case Lat::d2q9: return a ? 1.8e-5 : 7.1e-5;
        case Lat::d3q15: return a ? 4.2e-5 : 1.4e-4;
        case Lat::d3q19: return a ? 5.1e-5 : 1.5e-4;
        case Lat::d3q27: return a ? 5.6e-5 : 1.5e-4;
    }
    return 0.0;
}
inline double val8_rho_bound(Lat l, std::uint64_t t) {
    const bool a = t == 100;
    switch (l) {
        case Lat::d2q9: return a ? 2.8e-5 : 9.8e-4;
        case Lat::d3q15: return a ? 1.2e-4 : 7.8e-4;
        case Lat::d3q19: return a ? 1.6e-4 : 7.1e-4;
        case Lat::d3q27: return a ? 1.9e-4 : 7.1e-4;
    }
    return 0.0;
}

inline const md::ModuleRegistry& modules() {
    struct Holder {
        md::ModuleRegistry reg;
        Holder() { reg.load_tree(turbolbm_m08::modules_root()); }
    };
    static Holder h;
    return h.reg;
}

inline sm::BuiltModel build_row(const PropRow& r, bool force, bool moments_only = false, bool two_array = false) { return sm::build_model(be::test_device(), modules(), prop_config(r, force, moments_only, two_array)); }
inline std::unique_ptr<sm::Driver> make_driver(sm::BuiltModel& built, const sm::DriverOptions& opt = {}) {
    return std::make_unique<sm::Driver>(be::test_device(), built, sm::prototype_schedule(built.source, built.active, built.config), opt);
}
inline std::unique_ptr<sm::Driver> make_driver_computed(sm::BuiltModel& built, const sm::DriverOptions& opt = {}) {
    sm::Schedule s = sm::make_schedule(sm::program_graph(modules(), built.config), sm::ScheduleOptions{});
    sm::bind_kernels(s, built.source);
    return std::make_unique<sm::Driver>(be::test_device(), built, std::move(s), opt);
}

inline State make_state(const sm::BuiltModel& built, const std::vector<std::uint8_t>& wall, const std::vector<float>& rho, const std::vector<float>& u) {
    State s(wall.size());
    const std::uint32_t code = turbolbm_m09b::wall_code(built);
    for (std::size_t n = 0; n < wall.size(); ++n) s.celltype[n] = wall[n] ? code : 0u;
    s.rho = rho;
    s.u = u;
    return s;
}

struct Setup {
    std::vector<std::uint8_t> wall;
    std::vector<float> rho, u;
    std::size_t fluid = 0;
    std::size_t first_fluid = 0;
};

inline Setup mass_setup(const turbolbm::Lattice& lat, turbolbm_geom::Box box, int seed) {
    Setup s;
    std::mt19937 g(20261117u + static_cast<std::uint32_t>(seed));
    s.wall = turbolbm_geom::walled_box(box, 0);
    turbolbm_geom::add_random_walls(s.wall, box, 0.05, g);
    const std::size_t N = box.cells();
    const std::size_t dim = static_cast<std::size_t>(lat.dim);
    s.rho.assign(N, 1.0f);
    s.u.assign(dim * N, 0.0f);
    for (std::size_t n = 0; n < N; ++n) {
        const double rho = 1.0 + 0.01 * (2.0 * turbolbm_draws::uniform(g) - 1.0);
        const double r1 = turbolbm_draws::uniform(g);
        double v[3] = {0.0, 0.0, 0.0};
        double len2 = 0.0;
        for (std::size_t a = 0; a < dim; ++a) {
            v[a] = turbolbm_draws::normal(g);
            len2 += v[a] * v[a];
        }
        if (s.wall[n]) continue;
        s.rho[n] = static_cast<float>(rho);
        for (std::size_t a = 0; a < dim; ++a) s.u[a * N + n] = static_cast<float>(0.05 * r1 * v[a] / std::sqrt(len2));
    }
    for (std::size_t n = 0; n < N; ++n)
        if (!s.wall[n]) {
            if (s.fluid == 0) s.first_fluid = n;
            ++s.fluid;
        }
    return s;
}

inline Setup momentum_setup(const turbolbm::Lattice& lat, turbolbm_geom::Box box, int seed) {
    Setup s;
    std::mt19937 g(20261127u + static_cast<std::uint32_t>(seed));
    const std::size_t N = box.cells();
    const std::size_t dim = static_cast<std::size_t>(lat.dim);
    s.wall.assign(N, 0);
    s.rho.assign(N, 1.0f);
    s.u.assign(dim * N, 0.0f);
    std::vector<double> v(dim * N);
    for (std::size_t n = 0; n < N; ++n) {
        s.rho[n] = static_cast<float>(1.0 + 0.01 * (2.0 * turbolbm_draws::uniform(g) - 1.0));
        for (std::size_t a = 0; a < dim; ++a) v[a * N + n] = 2.0 * turbolbm_draws::uniform(g) - 1.0;
    }
    for (std::size_t a = 0; a < dim; ++a) {
        double mean = 0.0;
        for (std::size_t n = 0; n < N; ++n) mean += v[a * N + n];
        mean /= static_cast<double>(N);
        for (std::size_t n = 0; n < N; ++n) v[a * N + n] -= mean;
    }
    double vmax = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        double l2 = 0.0;
        for (std::size_t a = 0; a < dim; ++a) l2 += v[a * N + n] * v[a * N + n];
        vmax = std::max(vmax, std::sqrt(l2));
    }
    constexpr double mean_u[3] = {0.03, 0.02, 0.01};
    for (std::size_t a = 0; a < dim; ++a)
        for (std::size_t n = 0; n < N; ++n) s.u[a * N + n] = static_cast<float>(mean_u[a] + v[a * N + n] * (0.02 / vmax));
    s.fluid = N;
    s.first_fluid = 0;
    return s;
}

inline double minus(const turbolbm::Fixed128& a, const turbolbm::Fixed128& b) {
    turbolbm::Fixed128 d = a;
    d += -b;
    return d.to_double(62);
}

struct HostSums {
    turbolbm::Fixed128 mass;
    std::array<turbolbm::Fixed128, 3> momentum;
};
inline HostSums host_sums(const turbolbm::Lattice& lat, const std::vector<float>& incoming) {
    HostSums h;
    const std::size_t q = static_cast<std::size_t>(lat.q), N = incoming.size() / q;
    for (std::size_t k = 0; k < q; ++k)
        for (std::size_t n = 0; n < N; ++n) {
            const float x = incoming[k * N + n];
            if (x == 0.0f) continue;
            const std::optional<std::int64_t> v = turbolbm::to_fixed(static_cast<double>(x), 62);
            if (!v) throw turbolbm::Error(turbolbm::ErrorKind::InvalidArgument, "host_sums: a contribution is larger than the bound 1 or not finite");
            h.mass.add(*v);
            for (std::size_t a = 0; a < 3; ++a) {
                const int c = lat.c[k][a];
                if (c > 0) h.momentum[a].add(*v);
                else if (c < 0) h.momentum[a].add(-*v);
            }
        }
    return h;
}

inline double rounding_term(const std::vector<float>& incoming, const std::vector<std::uint8_t>& wall, int q) {
    const std::size_t N = wall.size();
    double total = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        if (wall[n]) continue;
        volatile float s = incoming[n];
        for (int k = 1; k < q; ++k) {
            const float g = incoming[static_cast<std::size_t>(k) * N + n];
            s = s + g;
        }
        const float sf = s;
        volatile float rho = 1.0f + sf;
        const float rf = rho;
        total += (static_cast<double>(rf) - 1.0) - static_cast<double>(sf);
    }
    return total;
}

class TextCsv {
public:
    explicit TextCsv(std::string header) : header_(std::move(header)) {}
    void row(const std::string& label, const std::vector<double>& v) {
        std::string s = label;
        char buf[40];
        for (const double x : v) {
            std::snprintf(buf, sizeof buf, ",%.17g", x);
            s += buf;
        }
        lines_.push_back(std::move(s));
    }
    void write(const std::filesystem::path& path) const {
        std::ofstream out(path);
        out << header_ << "\n";
        for (const std::string& l : lines_) out << l << "\n";
    }

private:
    std::string header_;
    std::vector<std::string> lines_;
};

namespace val8 {

enum class Tf { mirror, rotate };

using Mat = std::array<std::array<int, 3>, 3>;
inline Mat q_of(Tf t, int dim) {
    if (t == Tf::mirror) return {{{1, 0, 0}, {0, -1, 0}, {0, 0, 1}}};
    if (dim == 2) return {{{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}};
    return {{{1, 0, 0}, {0, 0, -1}, {0, 1, 0}}};
}

inline std::size_t image(Tf t, int dim, const turbolbm_geom::Box& b, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    const std::uint32_t n = b.nx;
    if (t == Tf::mirror) return turbolbm_geom::index(b, x, n - 1 - y, z);
    if (dim == 2) return turbolbm_geom::index(b, n - 1 - y, x, 0);
    return turbolbm_geom::index(b, x, n - 1 - z, y);
}

inline Setup smooth_setup(const turbolbm::Lattice& lat, const turbolbm_geom::Box& box) {
    Setup s;
    std::mt19937 g(20261121u);
    s.wall = turbolbm_geom::walled_box(box, 0);
    turbolbm_geom::add_random_walls(s.wall, box, 0.05, g);
    const std::size_t N = box.cells();
    const std::size_t d = static_cast<std::size_t>(lat.dim);
    const double n = static_cast<double>(box.nx);
    std::vector<double> u(d * N, 0.0);
    const std::size_t nk = d == 2 ? 16 : 64;
    for (std::size_t kk = 1; kk < nk; ++kk) {
        const std::array<std::size_t, 3> k = d == 2 ? std::array<std::size_t, 3>{kk / 4, kk % 4, 0} : std::array<std::size_t, 3>{kk / 16, (kk / 4) % 4, kk % 4};
        for (std::size_t a = 0; a < d; ++a) {
            const double A = 2.0 * turbolbm_draws::uniform(g) - 1.0;
            const double phi = 2.0 * std::numbers::pi * turbolbm_draws::uniform(g);
            for (std::uint32_t z = 0; z < box.nz; ++z)
                for (std::uint32_t y = 0; y < box.ny; ++y)
                    for (std::uint32_t x = 0; x < box.nx; ++x) {
                        const double kx = static_cast<double>(k[0] * x + k[1] * y + k[2] * z);
                        u[a * N + turbolbm_geom::index(box, x, y, z)] += A * std::cos(2.0 * std::numbers::pi * kx / n + phi);
                    }
        }
    }
    double umax = 0.0;
    for (std::size_t c = 0; c < N; ++c) {
        double l2 = 0.0;
        for (std::size_t a = 0; a < d; ++a) l2 += u[a * N + c] * u[a * N + c];
        umax = std::max(umax, std::sqrt(l2));
    }
    s.rho.assign(N, 1.0f);
    s.u.assign(d * N, 0.0f);
    for (std::size_t c = 0; c < N; ++c)
        if (!s.wall[c])
            for (std::size_t a = 0; a < d; ++a) s.u[a * N + c] = static_cast<float>(u[a * N + c] * (0.05 / umax));
    return s;
}

inline Setup transformed(const Setup& a, Tf t, const turbolbm::Lattice& lat, const turbolbm_geom::Box& box) {
    const std::size_t N = box.cells();
    const std::size_t d = static_cast<std::size_t>(lat.dim);
    const Mat Q = q_of(t, lat.dim);
    Setup b;
    b.wall.assign(N, 0);
    b.rho.assign(N, 1.0f);
    b.u.assign(d * N, 0.0f);
    for (std::uint32_t z = 0; z < box.nz; ++z)
        for (std::uint32_t y = 0; y < box.ny; ++y)
            for (std::uint32_t x = 0; x < box.nx; ++x) {
                const std::size_t p = turbolbm_geom::index(box, x, y, z), tp = image(t, lat.dim, box, x, y, z);
                b.wall[tp] = a.wall[p];
                b.rho[tp] = a.rho[p];
                for (std::size_t c = 0; c < d; ++c) {
                    double v = 0.0;
                    for (std::size_t c2 = 0; c2 < d; ++c2) v += Q[c][c2] * static_cast<double>(a.u[c2 * N + p]);
                    b.u[c * N + tp] = static_cast<float>(v);
                }
            }
    return b;
}

struct Field {
    std::vector<float> rho, u;
};

inline std::vector<Field> run_setup(sm::BuiltModel& built, const Setup& su, const std::array<double, 3>& force, const std::vector<std::uint64_t>& times) {
    auto drv = make_driver_computed(built);
    turbolbm_m09b::load_state(*drv, built, make_state(built, su.wall, su.rho, su.u));
    drv->set_parameter("body_force", {force[0], force[1], force[2]});
    drv->setup();
    std::vector<Field> out;
    for (const std::uint64_t t : times) {
        drv->run(t - drv->step(), "lean");
        REQUIRE(drv->step() == t);
        Field f;
        f.rho = turbolbm_m09b::floats_of(drv->read("rho"));
        f.u = turbolbm_m09b::floats_of(drv->read("u"));
        out.push_back(std::move(f));
    }
    return out;
}

struct Measure {
    double e_u = 0.0, e_rho = 0.0, e_ctrl = 0.0;
};

inline Measure measure(const Setup& a, const Field& fa, const Field& fb, Tf t, const turbolbm::Lattice& lat, const turbolbm_geom::Box& box, std::vector<float>* mapped_u = nullptr) {
    const std::size_t N = box.cells();
    const std::size_t d = static_cast<std::size_t>(lat.dim);
    const Mat Q = q_of(t, lat.dim);
    REQUIRE(fa.u.size() == d * N);
    REQUIRE(fb.u.size() == d * N);
    REQUIRE(fa.rho.size() == N);
    double du = 0.0, nu = 0.0, dr = 0.0, nr = 0.0, dc = 0.0;
    if (mapped_u) mapped_u->assign(d * N, 0.0f);
    for (std::uint32_t z = 0; z < box.nz; ++z)
        for (std::uint32_t y = 0; y < box.ny; ++y)
            for (std::uint32_t x = 0; x < box.nx; ++x) {
                const std::size_t p = turbolbm_geom::index(box, x, y, z);
                if (a.wall[p]) continue;
                const std::size_t tp = image(t, lat.dim, box, x, y, z);
                for (std::size_t c = 0; c < d; ++c) {
                    double back = 0.0;
                    for (std::size_t c2 = 0; c2 < d; ++c2) back += Q[c2][c] * static_cast<double>(fb.u[c2 * N + tp]);
                    const double ua = static_cast<double>(fa.u[c * N + p]);
                    du += (ua - back) * (ua - back);
                    nu += ua * ua;
                    const double plain = static_cast<double>(fb.u[c * N + tp]);
                    dc += (ua - plain) * (ua - plain);
                    if (mapped_u) (*mapped_u)[c * N + p] = static_cast<float>(back);
                }
                const double ra = static_cast<double>(fa.rho[p]), rb = static_cast<double>(fb.rho[tp]);
                dr += (ra - rb) * (ra - rb);
                nr += (ra - 1.0) * (ra - 1.0);
            }
    Measure m;
    m.e_u = std::sqrt(du / nu);
    m.e_rho = std::sqrt(dr / nr);
    m.e_ctrl = std::sqrt(dc / nu);
    return m;
}

}

}
