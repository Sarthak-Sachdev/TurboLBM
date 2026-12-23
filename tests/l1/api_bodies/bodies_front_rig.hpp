#pragma once

#include <algorithm>
#include <deque>
#include <functional>

#include "api_blocks/m312_rig.hpp"
#include "bodies/bodies_rig.hpp"

namespace m311b {

using namespace turbolbm_api;
using namespace turbolbm_m311a;

using m312::compare_fields;
using m312::Fields;
using m312::opts_b;
using m312::Part;
using m312::snapshot;

constexpr double kTwoPi = 6.283185307179586476925286766559;

inline double lerp_table(const std::vector<double>& t, const std::vector<double>& v, double x) {
    if (v.size() == 1 || x <= t.front()) return v.front();
    if (x >= t.back()) return v.back();
    std::size_t i = 0;
    while (i + 2 < t.size() && x >= t[i + 1]) ++i;
    return v[i] + (v[i + 1] - v[i]) * ((x - t[i]) / (t[i + 1] - t[i]));
}

struct MotionModel {
    std::vector<double> times;
    std::vector<std::array<double, 3>> position;
    std::vector<double> angle;
    std::function<std::array<double, 3>(double)> position_fn;
    std::function<double(double)> angle_fn;
    std::string position_name, angle_name;
    std::array<double, 3> point{};
    double threshold = 0.25;

    std::array<double, 3> X(double t) const {
        if (position_fn) return position_fn(t);
        if (position.empty()) return {0.0, 0.0, 0.0};
        std::array<double, 3> r{};
        for (std::size_t a = 0; a < 3; ++a) {
            std::vector<double> v;
            for (const auto& p : position) v.push_back(p[a]);
            r[a] = lerp_table(times, v, t);
        }
        return r;
    }
    double theta(double t) const {
        if (angle_fn) return angle_fn(t);
        if (angle.empty()) return 0.0;
        return lerp_table(times, angle, t);
    }
    ol::Motion to_api() const {
        ol::Motion m;
        m.times = times;
        m.position = position;
        m.angle = angle;
        m.position_fn = position_fn;
        m.angle_fn = angle_fn;
        m.position_name = position_name;
        m.angle_name = angle_name;
        m.axis = 2;
        m.point = point;
        m.threshold = threshold;
        return m;
    }
};

struct Scenario {
    std::string name;
    std::array<std::uint32_t, 3> shape{48, 32, 1};
    ol::ShapeSpec spec;
    std::function<bool(double, double)> declared;
    MotionModel motion;
};

inline Scenario disc_scenario() {
    Scenario s;
    s.name = "translating disc";
    s.spec = sphere({20.0, 16.0, 0.0}, 3.3);
    s.declared = [](double x, double y) { return (x - 20.0) * (x - 20.0) + (y - 16.0) * (y - 16.0) <= 3.3 * 3.3; };
    s.motion.times = {0.0, 30.0, 60.0};
    s.motion.position = {{0.0, 0.0, 0.0}, {2.4, 0.6, 0.0}, {4.2, 0.6, 0.0}};
    s.motion.point = {20.0, 16.0, 0.0};
    return s;
}

inline Scenario bar_scenario() {
    Scenario s;
    s.name = "rotating bar";
    s.spec = box({18.7, 14.7, -1.0}, {29.3, 17.3, 1.0});
    s.declared = [](double x, double y) { return std::fabs(x - 24.0) <= 5.3 && std::fabs(y - 16.0) <= 1.3; };
    s.motion.times = {0.0, 30.0, 60.0};
    s.motion.position = {{0.0, 0.0, 0.0}, {0.9, 0.0, 0.0}, {1.8, 0.0, 0.0}};
    s.motion.angle = {0.0, 0.3, 0.6};
    s.motion.point = {24.0, 16.0, 0.0};
    return s;
}

inline std::array<double, 3> osc_position(double t) { return {3.0 * std::sin(kTwoPi * t / 250.0), 1.5 * std::sin(kTwoPi * t / 250.0 + 0.3), 0.0}; }
inline Scenario osc_scenario(bool callable) {
    Scenario s;
    s.name = callable ? "oscillating disc, callable" : "oscillating disc, table";
    s.spec = sphere({24.0, 16.0, 0.0}, 3.3);
    s.declared = [](double x, double y) { return (x - 24.0) * (x - 24.0) + (y - 16.0) * (y - 16.0) <= 3.3 * 3.3; };
    s.motion.point = {24.0, 16.0, 0.0};
    if (callable) {
        s.motion.position_fn = osc_position;
        s.motion.position_name = "osc_disc";
    } else {
        for (int t = 0; t <= 400; t += 10) {
            s.motion.times.push_back(static_cast<double>(t));
            s.motion.position.push_back(osc_position(static_cast<double>(t)));
        }
    }
    return s;
}

inline ol::Simulation make_sim(const Scenario& sc, const Part& blocks = {1, 1, 1}) {
    ol::Simulation sim(opts_b(sc.shape, blocks, "D2Q9", 0.1));
    sim.geometry_add_moving(sc.spec, sc.motion.to_api());
    return sim;
}

inline std::vector<std::uint8_t> posed_mask(const Scenario& sc, const m24::Case& c, double t) {
    const std::array<double, 3> X = sc.motion.X(t);
    const double th = sc.motion.theta(t), cs = std::cos(th), sn = std::sin(th);
    const std::array<double, 3>& P = sc.motion.point;
    std::vector<std::uint8_t> m(c.cells(), 0);
    for (std::size_t n = 0; n < m.size(); ++n) {
        const std::array<std::int64_t, 3> p = coords_of(c, n);
        double dx = static_cast<double>(p[0]) - X[0] - P[0], dy = static_cast<double>(p[1]) - X[1] - P[1];
        const double gx = static_cast<double>(c.global[0]), gy = static_cast<double>(c.global[1]);
        dx -= gx * std::round(dx / gx);
        dy -= gy * std::round(dy / gy);
        const double qx = P[0] + cs * dx + sn * dy, qy = P[1] - sn * dx + cs * dy;
        m[n] = sc.declared(qx, qy) ? 1 : 0;
    }
    return m;
}

class HandFront {
public:
    explicit HandFront(const Scenario& sc) : sc_(sc) {
        c_.lattice = "d2q9";
        c_.global = sc.shape;
        c_.periodic = {true, true, true};
        mask_ = posed_mask(sc_, c_, 0.0);
        const std::array<double, 3> X0 = sc_.motion.X(0.0);
        const std::array<double, 3>& P = sc_.motion.point;
        for (std::size_t n = 0; n < mask_.size(); ++n) {
            if (mask_[n] == 0) continue;
            const std::array<std::int64_t, 3> p = coords_of(c_, n);
            double dx = static_cast<double>(p[0]) - P[0] - X0[0], dy = static_cast<double>(p[1]) - P[1] - X0[1];
            dx -= static_cast<double>(c_.global[0]) * std::round(dx / static_cast<double>(c_.global[0]));
            dy -= static_cast<double>(c_.global[1]) * std::round(dy / static_cast<double>(c_.global[1]));
            rmax_ = std::max(rmax_, std::hypot(dx, dy));
        }
        rmax_ += std::sqrt(0.5);
        Xv_ = sc_.motion.X(0.0);
        thv_ = sc_.motion.theta(0.0);
    }
    const m24::Case& grid() const { return c_; }
    const std::vector<std::uint8_t>& mask() const { return mask_; }
    double rmax() const { return rmax_; }

    bool update(std::uint64_t t, Conversion& cv, const Codes& codes) {
        const double tt = static_cast<double>(t);
        const std::array<double, 3> X = sc_.motion.X(tt);
        const double th = sc_.motion.theta(tt);
        const double bound = std::sqrt((X[0] - Xv_[0]) * (X[0] - Xv_[0]) + (X[1] - Xv_[1]) * (X[1] - Xv_[1]) + (X[2] - Xv_[2]) * (X[2] - Xv_[2])) + std::fabs(th - thv_) * rmax_;
        if (bound <= sc_.motion.threshold) return false;
        Xv_ = X;
        thv_ = th;
        const std::vector<std::uint8_t> next = posed_mask(sc_, c_, tt);
        cv = convert(c_, codes, mask_, next);
        mask_ = next;
        ++revoxelisations;
        if (cv.cells.empty()) return false;
        covered += cv.covered;
        uncovered += cv.unc.size();
        empty_q += cv.empty_q;
        steps.push_back(t);
        return true;
    }
    std::size_t revoxelisations = 0, covered = 0, uncovered = 0, empty_q = 0;
    std::vector<std::uint64_t> steps;

private:
    Scenario sc_;
    m24::Case c_;
    std::vector<std::uint8_t> mask_;
    std::array<double, 3> Xv_{};
    double thv_ = 0.0, rmax_ = 0.0;
};

inline std::vector<std::uint64_t> revox_steps(const Scenario& sc, std::uint64_t total) {
    HandFront f(sc);
    const Codes codes{0, 1, 4};
    for (std::uint64_t t = 1; t <= total; ++t) {
        Conversion cv;
        f.update(t, cv, codes);
    }
    return f.steps;
}

inline std::vector<std::uint64_t> read_times(const Scenario& sc, std::uint64_t every, std::uint64_t total) {
    const std::vector<std::uint64_t> rv = revox_steps(sc, total + 1);
    std::vector<std::uint64_t> out;
    for (std::uint64_t t = every; t <= total; t += every) {
        std::uint64_t r = t;
        while (std::find(rv.begin(), rv.end(), r) != rv.end()) ++r;
        out.push_back(r);
    }
    return out;
}

inline double wrap_into(double v, double g) { return v - g * std::floor(v / g); }
inline void wall_tables(const Scenario& sc, std::uint64_t steps, sm::ParamTable& U, sm::ParamTable& Om, sm::ParamTable& R) {
    const MotionModel& m = sc.motion;
    for (std::uint64_t s = 0; s <= steps; ++s) {
        const double t = static_cast<double>(s);
        const double tm = t - 0.5;
        const std::array<double, 3> x1 = m.X(t + 0.5), x0 = m.X(tm), x = m.X(t);
        U.times.push_back(t);
        U.values.push_back({x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]});
        Om.times.push_back(t);
        Om.values.push_back({0.0, 0.0, m.theta(t + 0.5) - m.theta(tm)});
        R.times.push_back(t);
        R.values.push_back({wrap_into(m.point[0] + x[0], sc.shape[0]), wrap_into(m.point[1] + x[1], sc.shape[1]), m.point[2] + x[2]});
    }
}

struct Snap {
    std::uint64_t step = 0;
    std::vector<std::uint8_t> body;
    std::vector<std::byte> rho, u;
};
inline std::vector<std::uint8_t> nonzero_mask(const std::vector<std::byte>& words, std::size_t cells) {
    REQUIRE(cells > 0);
    REQUIRE(words.size() % cells == 0);
    const std::size_t w = words.size() / cells;
    std::vector<std::uint8_t> m(cells, 0);
    for (std::size_t n = 0; n < cells; ++n) m[n] = (std::to_integer<unsigned>(words[n * w]) & 7u) != 0 ? 1 : 0;
    return m;
}
inline Snap api_snap(ol::Simulation& sim, std::size_t cells) {
    Snap s;
    s.step = sim.time();
    s.body = nonzero_mask(sim.field_host("celltype").bytes, cells);
    s.rho = sim.field_host("rho").bytes;
    s.u = sim.field_host("u").bytes;
    return s;
}
inline std::size_t fluid_rho_diff(const std::vector<std::uint8_t>& ba, const std::vector<std::uint8_t>& bb, const std::vector<std::byte>& a, const std::vector<std::byte>& b) {
    if (a.size() != b.size() || a.size() != ba.size() * sizeof(float) || ba.size() != bb.size()) return std::max(a.size(), b.size());
    std::size_t d = 0;
    for (std::size_t n = 0; n < ba.size(); ++n)
        if (ba[n] == 0 && bb[n] == 0) d += std::memcmp(&a[n * sizeof(float)], &b[n * sizeof(float)], sizeof(float)) != 0 ? 1u : 0u;
    return d;
}
inline std::size_t compare_fields_fluid_rho(const Fields& ref, const Fields& got, const std::string& what, bool check = true) {
    std::size_t diff = 0;
    for (const std::string& n : ref.names) {
        const ol::FieldArray& a = ref.by_name.at(n);
        const auto it = got.by_name.find(n);
        if (it == got.by_name.end()) {
            if (check) CHECK_MESSAGE(false, what << ": field " << n << " is missing");
            ++diff;
            continue;
        }
        const ol::FieldArray& b = it->second;
        std::size_t d = 0;
        if (n == "rho") d = fluid_rho_diff(nonzero_mask(ref.by_name.at("celltype").bytes, a.bytes.size() / sizeof(float)), nonzero_mask(got.by_name.at("celltype").bytes, b.bytes.size() / sizeof(float)), a.bytes, b.bytes);
        else d = count_diff(a.bytes, b.bytes);
        diff += d;
        if (check) CHECK_MESSAGE(d == 0, what << ": field " << n << " differs in " << d << " entries");
    }
    return diff;
}
inline std::size_t compare_snaps(const Snap& ref, const Snap& got, const std::string& what, bool check = true) {
    std::size_t db = 0;
    if (ref.body.size() != got.body.size()) db = std::max(ref.body.size(), got.body.size());
    else
        for (std::size_t n = 0; n < ref.body.size(); ++n) db += ref.body[n] != got.body[n];
    const std::size_t dr = fluid_rho_diff(ref.body, got.body, ref.rho, got.rho), du = count_diff(ref.u, got.u);
    if (check) {
        CHECK_MESSAGE(ref.step == got.step, what << ": steps " << ref.step << " and " << got.step);
        CHECK_MESSAGE(db == 0, what << ": the body masks differ in " << db << " cells at step " << ref.step);
        CHECK_MESSAGE(dr == 0, what << ": rho differs in " << dr << " bytes at step " << ref.step);
        CHECK_MESSAGE(du == 0, what << ": u differs in " << du << " bytes at step " << ref.step);
    }
    return db + dr + du;
}

inline std::vector<Snap> run_api(const Scenario& sc, const Part& blocks, const std::vector<std::uint64_t>& at) {
    ol::Simulation sim = make_sim(sc, blocks);
    const std::size_t cells = cells_of(sc.shape);
    std::vector<Snap> out;
    std::uint64_t t = 0;
    for (const std::uint64_t a : at) {
        sim.run(a - t);
        t = a;
        out.push_back(api_snap(sim, cells));
    }
    return out;
}

struct HandBody {
    sm::BuiltModel built;
    std::unique_ptr<sm::Driver> drv;
    explicit HandBody(sm::BuiltModel b) : built(std::move(b)) {}
};
inline std::unique_ptr<HandBody> hand_body_driver(const Scenario& sc, const std::vector<std::uint8_t>& mask0, std::uint64_t total) {
    ModuleFlags mf;
    mf.lattice = "d2q9";
    mf.moving = true;
    std::vector<std::string> mods = module_list(mf);
    mods.insert(std::find(mods.begin(), mods.end(), "boundary.moving_wall") + 1, "body.moving");
    md::ModelConfig cfg;
    cfg.modules = mods;
    cfg.storage["f"] = md::Elem::f32;
    cfg.wall = md::WallMode::one_step;
    cfg.f16s = md::F16sVariant::software;
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    cfg.block = md::BlockGeometry{sc.shape, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{omega_of(0.1)}, false};

    auto h = std::make_unique<HandBody>(sm::build_model(be::test_device(), modules(), cfg));
    sm::Schedule sched = sm::make_schedule(sm::program_graph(modules(), h->built.config), sm::ScheduleOptions{});
    sm::bind_kernels(sched, h->built.source);
    sm::DriverOptions opt;
    opt.periodic = std::array<bool, 3>{true, true, true};
    h->drv = std::make_unique<sm::Driver>(be::test_device(), h->built, std::move(sched), opt);

    m24::Case c;
    c.lattice = "d2q9";
    c.global = sc.shape;
    c.periodic = {true, true, true};
    const Codes codes = codes_of(h->built.registry);
    h->drv->write_field("celltype", celltype_bytes(codes, mask0));
    h->drv->write_field("rho", bytes(std::vector<float>(c.cells(), 1.0f)));
    h->drv->write_field("u", bytes(std::vector<float>(2 * c.cells(), 0.0f)));
    const std::vector<std::uint64_t> list = body_cell_list(c, mask0);
    h->drv->set_sparse_list("body_cells", list, id_payload(list.size()));
    sm::ParamTable U, Om, R;
    wall_tables(sc, total + 1, U, Om, R);
    h->drv->set_parameter("body1_U", U);
    h->drv->set_parameter("body1_Omega", Om);
    h->drv->set_parameter("body1_R", R);
    h->drv->setup();
    return h;
}

inline std::vector<Snap> run_hand(const Scenario& sc, const std::vector<std::uint64_t>& at, bool late = false, std::size_t* revox_out = nullptr) {
    HandFront front(sc);
    const std::uint64_t total = at.back();
    std::unique_ptr<HandBody> h = hand_body_driver(sc, front.mask(), total);
    const Codes codes = codes_of(h->built.registry);
    std::deque<Conversion> pending;
    std::vector<Snap> out;
    const std::size_t cells = front.grid().cells();
    std::size_t next = 0;
    for (std::uint64_t t = 0; t < total;) {
        h->drv->run(1);
        ++t;
        if (late && !pending.empty()) {
            move_single(*h->drv, pending.front());
            pending.pop_front();
        }
        Conversion cv;
        if (front.update(t, cv, codes)) {
            if (late) pending.push_back(cv);
            else move_single(*h->drv, cv);
        }
        if (next < at.size() && t == at[next]) {
            Snap s;
            s.step = t;
            s.body = nonzero_mask(h->drv->read_field("celltype"), cells);
            s.rho = h->drv->read("rho");
            s.u = h->drv->read("u");
            out.push_back(std::move(s));
            ++next;
        }
    }
    if (revox_out != nullptr) *revox_out = front.steps.size();
    return out;
}

struct Pops {
    std::vector<std::byte> bytes;
    std::vector<hsize_t> dims;
    std::uint8_t parity = 255;
};
inline Pops checkpoint_pops(const fs::path& ckdir) {
    Pops r;
    const fs::path file = ckdir / "block_0.h5";
    REQUIRE_MESSAGE(fs::exists(file), "missing " << file.string());
    const H5 h(file);
    r.parity = h.attr<std::uint8_t>("/fields/f", "parity", H5T_NATIVE_UINT8)[0];
    r.dims = h.dims("/fields/f");
    const hid_t d = H5Dopen2(h.file, "/fields/f", H5P_DEFAULT);
    REQUIRE(d >= 0);
    const hid_t ty = H5Dget_type(d);
    const hid_t mem = H5Tget_native_type(ty, H5T_DIR_ASCEND);
    std::size_t n = 1;
    for (const hsize_t x : r.dims) n *= static_cast<std::size_t>(x);
    r.bytes.assign(n * H5Tget_size(ty), std::byte{0});
    REQUIRE(H5Dread(d, mem, H5S_ALL, H5S_ALL, H5P_DEFAULT, r.bytes.data()) >= 0);
    H5Tclose(mem);
    H5Tclose(ty);
    H5Dclose(d);
    return r;
}

}
