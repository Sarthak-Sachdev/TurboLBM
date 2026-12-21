#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "l3_rig.hpp"
#include "property/val_rig.hpp"

using namespace turbolbm_l2;

namespace {

using namespace turbolbm_l2::val8;

struct Level {
    std::string row, measure;
    double worst = 0.0, bound = 0.0, spread = 0.0;
};

double median4(std::array<double, 4> v) {
    std::sort(v.begin(), v.end());
    return 0.5 * (v[1] + v[2]);
}

void val7_row(const PropRow& r, std::vector<Level>& out) {
    const std::string label = row_name(r);
    const turbolbm::Lattice& lat = lattice_of(r.lat);
    const turbolbm_geom::Box box = box_of(r.lat);
    sm::BuiltModel built = build_row(r, false, false, true);
    double mass_worst = 0.0, mom_worst = 0.0;
    std::array<double, 4> mass_seed{}, mom_seed{};
    for (const int seed : {0, 1, 2, 3}) {
        const Setup su = mass_setup(lat, box, seed);
        auto drv = make_driver(built);
        turbolbm_m09b::load_state(*drv, built, make_state(built, su.wall, su.rho, su.u));
        drv->setup();
        const sm::IncomingSums s0 = drv->sum_incoming("f");
        const double m0 = static_cast<double>(s0.cells) + s0.mass_raw.to_double(62);
        for (std::uint64_t t = 1000; t <= 10000; t += 1000) {
            drv->run(t - drv->step(), "lean");
            const sm::IncomingSums st = drv->sum_incoming("f");
            const double d = std::fabs(minus(st.mass_raw, s0.mass_raw) / m0);
            mass_worst = std::max(mass_worst, d);
            mass_seed[static_cast<std::size_t>(seed)] = std::max(mass_seed[static_cast<std::size_t>(seed)], d);
        }
    }
    for (const int seed : {0, 1, 2, 3}) {
        const Setup su = momentum_setup(lat, box, seed);
        auto drv = make_driver(built);
        turbolbm_m09b::load_state(*drv, built, make_state(built, su.wall, su.rho, su.u));
        drv->setup();
        const sm::IncomingSums s0 = drv->sum_incoming("f");
        const double m0 = static_cast<double>(s0.cells) + s0.mass_raw.to_double(62);
        for (std::uint64_t t = 1000; t <= 10000; t += 1000) {
            drv->run(t - drv->step(), "lean");
            const sm::IncomingSums st = drv->sum_incoming("f");
            double norm2 = 0.0;
            for (int a = 0; a < lat.dim; ++a) {
                const double d = minus(st.momentum_raw[static_cast<std::size_t>(a)], s0.momentum_raw[static_cast<std::size_t>(a)]);
                norm2 += d * d;
            }
            const double d = std::sqrt(norm2) / (m0 * 0.05);
            mom_worst = std::max(mom_worst, d);
            mom_seed[static_cast<std::size_t>(seed)] = std::max(mom_seed[static_cast<std::size_t>(seed)], d);
        }
    }
    MESSAGE("[VAL-7 reference variant] " << label << ": mass drift " << mass_worst << " (bound " << val7_mass_bound(r.store) << "), momentum drift " << mom_worst << " (bound " << val7_momentum_bound(r.lat, r.op, r.store) << ")");
    CHECK(std::isfinite(mass_worst));
    CHECK(std::isfinite(mom_worst));
    CHECK(mass_worst < val7_mass_bound(r.store));
    CHECK(mom_worst < val7_momentum_bound(r.lat, r.op, r.store));
    const auto spread = [](const std::array<double, 4>& v, double worst) { return median4(v) > 0.0 ? worst / median4(v) : 0.0; };
    out.push_back({label, "val7_mass", mass_worst, val7_mass_bound(r.store), spread(mass_seed, mass_worst)});
    out.push_back({label, "val7_momentum", mom_worst, val7_momentum_bound(r.lat, r.op, r.store), spread(mom_seed, mom_worst)});
}

void val8_row(const PropRow& r, std::vector<Level>& out) {
    const std::string label = row_name(r);
    const turbolbm::Lattice& lat = lattice_of(r.lat);
    const turbolbm_geom::Box box = box_of(r.lat);
    sm::BuiltModel built = build_row(r, true, true, true);
    const Setup a = smooth_setup(lat, box);
    const std::array<double, 3> fx{1e-5, 0.0, 0.0}, fy{0.0, 1e-5, 0.0};
    const std::vector<std::uint64_t> times = {100, 1000};
    const std::vector<Field> ra = run_setup(built, a, fx, times);
    double eu[2] = {0.0, 0.0}, er[2] = {0.0, 0.0};
    for (const Tf t : {Tf::mirror, Tf::rotate}) {
        const Setup b = transformed(a, t, lat, box);
        const std::vector<Field> rb = run_setup(built, b, (t == Tf::rotate && lat.dim == 2) ? fy : fx, times);
        for (std::size_t i = 0; i < times.size(); ++i) {
            const Measure m = measure(a, ra[i], rb[i], t, lat, box);
            eu[i] = std::max(eu[i], m.e_u);
            er[i] = std::max(er[i], m.e_rho);
        }
    }
    for (std::size_t i = 0; i < times.size(); ++i) {
        MESSAGE("[VAL-8 reference variant] " << label << ", t " << times[i] << ": e_u " << eu[i] << " (bound " << val8_u_bound(r.lat, times[i]) << "), e_rho " << er[i] << " (bound " << val8_rho_bound(r.lat, times[i]) << ")");
        CHECK(std::isfinite(eu[i]));
        CHECK(std::isfinite(er[i]));
        CHECK(eu[i] <= val8_u_bound(r.lat, times[i]));
        CHECK(er[i] <= val8_rho_bound(r.lat, times[i]));
        out.push_back({label, "val8_u_t" + std::to_string(times[i]), eu[i], val8_u_bound(r.lat, times[i])});
        out.push_back({label, "val8_rho_t" + std::to_string(times[i]), er[i], val8_rho_bound(r.lat, times[i])});
    }
}

}

TEST_CASE("conservation and symmetry levels on the reference variant, proposed bounds" * doctest::test_suite("freeze")) {
    turbolbm_l3::require_gpu(be::test_device());
    std::vector<Level> levels;
    for (const auto& [l, c] : lattice_operator_pairs())
        for (const Store s : {Store::f32, Store::f16s, Store::f16c}) val7_row({l, c, s}, levels);
    for (const auto& [l, c] : lattice_operator_pairs()) val8_row({l, c, Store::f32}, levels);
    TextCsv csv("row,measure,worst,bound_now,proposed,ratio_proposed_to_now,spread_max_over_median");
    const auto proposed = [](const Level& v) {
        if (v.measure == "val7_mass" && v.bound == 2.0e-6) return 2.0e-6;
        return turbolbm_l3::ceil2(1.5 * v.worst);
    };
    std::map<std::pair<std::string, std::string>, Level> per_lattice;
    for (const Level& v : levels) {
        csv.row(v.row + "," + v.measure, {v.worst, v.bound, proposed(v), proposed(v) / v.bound, v.spread});
        const std::string lat = v.row.substr(0, v.row.find(' '));
        const std::string store = v.row.substr(v.row.rfind(' ') + 1);
        auto& agg = per_lattice[{lat + " all operators " + store, v.measure}];
        agg.row = lat + " all operators " + store;
        agg.measure = v.measure;
        agg.bound = v.bound;
        agg.worst = std::max(agg.worst, v.worst);
        agg.spread = std::max(agg.spread, v.spread);
    }
    for (const auto& [k, v] : per_lattice) csv.row(v.row + "," + v.measure, {v.worst, v.bound, proposed(v), proposed(v) / v.bound, v.spread});
    csv.write(turbolbm_l3::output_dir("freeze", "freeze") / "val7_val8_levels.csv");
    CHECK(levels.size() == 33u * 2u + 11u * 4u);
}
