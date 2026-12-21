#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

#include "val_rig.hpp"

using namespace turbolbm_l2;

namespace {

using namespace turbolbm_l2::val8;

std::string tf_name(Tf t, int dim) { return t == Tf::mirror ? "mirror y" : (dim == 2 ? "rotation about z" : "rotation about x"); }

struct Tier {
    std::string name;
    std::string suffix;
    std::vector<std::uint64_t> times;
    std::vector<PropRow> rows;
};

double bound_u(Lat l, std::uint64_t t) { return val8_u_bound(l, t); }
double bound_rho(Lat l, std::uint64_t t) { return val8_rho_bound(l, t); }

void run_tier(const Tier& tier) {
    TextCsv csv("row,transform,t,e_u,e_u_bound,e_rho,e_rho_bound,e_u_control,judged");
    for (const PropRow& r : tier.rows) {
        const std::string label = row_name(r);
        INFO("row " << label << " (" << tier.name << ")");
        const turbolbm::Lattice& lat = lattice_of(r.lat);
        const turbolbm_geom::Box box = box_of(r.lat);
        const bool judged = r.store == Store::f32;
        sm::BuiltModel built = build_row(r, true, true);
        const Setup a = smooth_setup(lat, box);
        const std::array<double, 3> fx{1e-5, 0.0, 0.0}, fy{0.0, 1e-5, 0.0};
        const std::vector<Field> ra = run_setup(built, a, fx, tier.times);
        for (const Tf t : {Tf::mirror, Tf::rotate}) {
            const Setup b = transformed(a, t, lat, box);
            const std::vector<Field> rb = run_setup(built, b, (t == Tf::rotate && lat.dim == 2) ? fy : fx, tier.times);
            for (std::size_t i = 0; i < tier.times.size(); ++i) {
                const std::uint64_t tm = tier.times[i];
                std::vector<float> mapped;
                const Measure m = measure(a, ra[i], rb[i], t, lat, box, &mapped);
                INFO(label << ", " << tf_name(t, lat.dim) << ", t " << tm << ": e_u " << m.e_u << " (bound " << bound_u(r.lat, tm) << "), e_rho " << m.e_rho << " (bound " << bound_rho(r.lat, tm) << ")");
                csv.row(label + "," + tf_name(t, lat.dim) + "," + std::to_string(tm), {m.e_u, bound_u(r.lat, tm), m.e_rho, bound_rho(r.lat, tm), m.e_ctrl, judged ? 1.0 : 0.0});
                MESSAGE("[VAL-8 " << tier.name << std::string(judged ? "" : " reported") << "] " << label << ", " << tf_name(t, lat.dim) << ", t " << tm << ": e_u " << m.e_u << " (bound " << bound_u(r.lat, tm) << "), e_rho " << m.e_rho << " (bound "
                                  << bound_rho(r.lat, tm) << "), control e_u " << m.e_ctrl);
                CHECK(std::isfinite(m.e_u));
                CHECK(std::isfinite(m.e_rho));
                if (i == 0) CHECK(m.e_ctrl >= 0.1);
                if (judged) {
                    CHECK(m.e_u <= bound_u(r.lat, tm));
                    CHECK(m.e_rho <= bound_rho(r.lat, tm));
                }
                if (t == Tf::mirror && tm == 100 && r.lat == Lat::d3q19 && r.op == Op::srt && judged) {
                    turbolbm_m08::NpzWriter npz;
                    const std::size_t n = box.nx;
                    std::vector<float> ua(n * n), ub(n * n), df(n * n);
                    const std::size_t N = box.cells();
                    for (std::uint32_t z = 0; z < n; ++z)
                        for (std::uint32_t y = 0; y < n; ++y) {
                            const std::size_t p = turbolbm_geom::index(box, 16, y, z);
                            double sa = 0.0, sb = 0.0;
                            for (std::size_t c = 0; c < 3; ++c) {
                                sa += static_cast<double>(ra[i].u[c * N + p]) * static_cast<double>(ra[i].u[c * N + p]);
                                sb += static_cast<double>(mapped[c * N + p]) * static_cast<double>(mapped[c * N + p]);
                            }
                            ua[z * n + y] = static_cast<float>(std::sqrt(sa));
                            ub[z * n + y] = static_cast<float>(std::sqrt(sb));
                            df[z * n + y] = ub[z * n + y] - ua[z * n + y];
                        }
                    npz.add("speed_a", {n, n}, ua);
                    npz.add("speed_mirror_mapped_back", {n, n}, ub);
                    npz.add("difference", {n, n}, df);
                    npz.write(turbolbm_m08::output_dir("m112_val8") / "fields.npz");
                }
            }
        }
    }
    csv.write(turbolbm_m08::output_dir("m112_val8") / ("measures" + tier.suffix + ".csv"));
}

}

TEST_CASE("mirror and rotation symmetry, f32 on every lattice and operator, short form") {
    Tier tier{"l2", "", {100}, {}};
    for (const auto& [l, c] : lattice_operator_pairs()) tier.rows.push_back({l, c, Store::f32});
    REQUIRE(tier.rows.size() == 11);
    run_tier(tier);
}

TEST_CASE("mirror and rotation symmetry, stated form with the 16-bit rows reported" * doctest::test_suite("long")) {
    Tier tier{"long", "_long", {100, 1000}, {}};
    for (const auto& [l, c] : lattice_operator_pairs()) tier.rows.push_back({l, c, Store::f32});
    for (const Lat l : {Lat::d2q9, Lat::d3q19})
        for (const Store s : {Store::f16s, Store::f16c}) tier.rows.push_back({l, Op::srt, s});
    REQUIRE(tier.rows.size() == 15);
    run_tier(tier);
}
