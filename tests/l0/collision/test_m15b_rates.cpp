#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "../../common/mrt_reference.hpp"
#include "base/error.hpp"
#include "model/collision/mrt.hpp"
#include "model/lattice/lattice.hpp"

namespace ref = turbolbm_mrt_ref;
using namespace turbolbm::model;

namespace {

template <class Fn>
bool refused(Fn&& fn, turbolbm::ErrorKind kind, const char* id) {
    try {
        fn();
    } catch (const turbolbm::Error& e) {
        return e.kind() == kind && (id == nullptr || std::string(e.what()).find(id) != std::string::npos);
    }
    return false;
}

template <class Fn>
bool accepted(Fn&& fn) {
    try {
        fn();
    } catch (const turbolbm::Error&) {
        return false;
    }
    return true;
}

double worst_diff(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double w = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) w = std::max(w, std::fabs(a[i] - b[i]));
    return w;
}

MrtRates rates_of(MrtPreset p, double omega, double lambda = 3.0 / 16.0) {
    MrtRates r;
    r.omega = omega;
    r.lambda = lambda;
    r.preset = p;
    return r;
}

}

TEST_CASE("presets: the documented preset names") {
    CHECK(mrt_preset("trt") == MrtPreset::trt);
    CHECK(mrt_preset("unity") == MrtPreset::unity);
    CHECK(mrt_preset("kr-d3q19-shearwave") == MrtPreset::kr_d3q19_shearwave);
    CHECK(mrt_preset("kr-d3q15-cavity") == MrtPreset::kr_d3q15_cavity);
    for (const char* bad : {"", "TRT", "kr_d3q19_shearwave", "kr-d3q27", "srt", "trt "}) CHECK_MESSAGE(refused([&] { (void)mrt_preset(bad); }, turbolbm::ErrorKind::InvalidArgument, nullptr), "name '" << bad << "'");
    CHECK(MrtRates{}.preset == MrtPreset::trt);
    CHECK(MrtRates{}.lambda == 3.0 / 16.0);
    CHECK_FALSE(MrtRates{}.nu_bulk.has_value());
    CHECK_FALSE(MrtRates{}.nu_bulk_ratio.has_value());
}

TEST_CASE("presets: the rate vectors at omega 1.25, Lambda 3/16 (omega- = 8/9), 1e-15") {
    const double w = 1.25, m = 8.0 / 9.0;
    const auto check = [&](const char* lat, MrtPreset p, const std::vector<double>& want) {
        INFO("lattice " << lat << ", preset " << static_cast<int>(p));
        const std::vector<double> got = mrt_rates(turbolbm::lattice(lat), rates_of(p, w));
        REQUIRE(got.size() == want.size());
        CHECK(worst_diff(got, want) <= 1e-15);
    };
    check("d2q9", MrtPreset::trt, {0, w, w, 0, m, 0, m, w, w});
    check("d2q9", MrtPreset::unity, {0, w, 1, 0, 1, 0, 1, w, w});
    check("d3q15", MrtPreset::trt, {0, w, w, 0, m, 0, m, 0, m, w, w, w, w, w, m});
    check("d3q15", MrtPreset::unity, {0, w, 1, 0, 1, 0, 1, 0, 1, w, w, w, w, w, 1});
    check("d3q19", MrtPreset::trt, {0, w, w, 0, m, 0, m, 0, m, w, w, w, w, w, w, w, m, m, m});
    check("d3q19", MrtPreset::unity, {0, w, 1, 0, 1, 0, 1, 0, 1, w, 1, w, 1, w, w, w, 1, 1, 1});
    check("d3q19", MrtPreset::kr_d3q19_shearwave, {0, 1.19, 1.4, 0, 1.2, 0, 1.2, 0, 1.2, w, 1.4, w, 1.4, w, w, w, 1.98, 1.98, 1.98});
    check("d3q15", MrtPreset::kr_d3q15_cavity, {0, 1.6, 1.2, 0, 1.6, 0, 1.6, 0, 1.6, w, w, w, w, w, 1.2});
}

TEST_CASE("presets: other omega and Lambda against the reference rates, all lattices, 1e-15") {
    for (const char* lat : {"d2q9", "d3q15", "d3q19"}) {
        for (const double omega : {0.3, 1.0, 1.5, 1.9}) {
            for (const double lambda : {1.0 / 12.0, 1.0 / 6.0, 3.0 / 16.0, 0.25}) {
                INFO("lattice " << lat << ", omega " << omega << ", lambda " << lambda);
                CHECK(worst_diff(mrt_rates(turbolbm::lattice(lat), rates_of(MrtPreset::trt, omega, lambda)), ref::rates(lat, ref::Preset::trt, omega, lambda)) <= 1e-15);
                CHECK(worst_diff(mrt_rates(turbolbm::lattice(lat), rates_of(MrtPreset::unity, omega, lambda)), ref::rates(lat, ref::Preset::unity, omega, lambda)) <= 1e-15);
            }
        }
    }
    for (const double omega : {0.3, 1.0, 1.9}) {
        CHECK(worst_diff(mrt_rates(turbolbm::lattice("d3q19"), rates_of(MrtPreset::kr_d3q19_shearwave, omega)), ref::rates("d3q19", ref::Preset::kr_d3q19_shearwave, omega)) <= 1e-15);
        CHECK(worst_diff(mrt_rates(turbolbm::lattice("d3q15"), rates_of(MrtPreset::kr_d3q15_cavity, omega)), ref::rates("d3q15", ref::Preset::kr_d3q15_cavity, omega)) <= 1e-15);
        CHECK(worst_diff(mrt_rates(turbolbm::lattice("d3q19"), rates_of(MrtPreset::kr_d3q19_shearwave, omega, 0.25)), mrt_rates(turbolbm::lattice("d3q19"), rates_of(MrtPreset::kr_d3q19_shearwave, omega, 1.0 / 12.0))) == 0.0);
    }
}

TEST_CASE("presets: a Krueger preset on another lattice is refused") {
    for (const char* lat : {"d2q9", "d3q15"})
        CHECK_MESSAGE(refused([&] { (void)mrt_rates(turbolbm::lattice(lat), rates_of(MrtPreset::kr_d3q19_shearwave, 1.25)); }, turbolbm::ErrorKind::Configuration, "CORE-28"), "kr-d3q19-shearwave on " << lat);
    for (const char* lat : {"d2q9", "d3q19"})
        CHECK_MESSAGE(refused([&] { (void)mrt_rates(turbolbm::lattice(lat), rates_of(MrtPreset::kr_d3q15_cavity, 1.25)); }, turbolbm::ErrorKind::Configuration, "CORE-28"), "kr-d3q15-cavity on " << lat);
    CHECK(refused([&] { (void)mrt_collision_matrix(turbolbm::lattice("d2q9"), rates_of(MrtPreset::kr_d3q19_shearwave, 1.25)); }, turbolbm::ErrorKind::Configuration, "CORE-28"));
}

TEST_CASE("bulk viscosity: default nu_B = 2/3 nu, nu_B = 2 nu sets e, the ratio input, Krueger e, the override, the refusals") {
    const double w = 1.25;
    const double nu = 0.1;
    const std::vector<std::string> lats = {"d2q9", "d3q15", "d3q19"};

    SUBCASE("not set: e = omega and nu_B / nu = 2/3 on every lattice and preset") {
        for (const std::string& lat : lats)
            for (const MrtPreset p : {MrtPreset::trt, MrtPreset::unity}) {
                INFO("lattice " << lat << ", preset " << static_cast<int>(p));
                const turbolbm::Lattice& l = turbolbm::lattice(lat);
                CHECK(std::fabs(mrt_rates(l, rates_of(p, w))[1] - w) <= 1e-15);
                CHECK(std::fabs(mrt_bulk_ratio(l, rates_of(p, w)) - 2.0 / 3.0) <= 1e-14);
            }
    }
    SUBCASE("nu_B = 2 nu at omega 1.25: e = 1/1.2 (D2Q9) and 1/1.4 (3D), ratio 2, by nu_B and by the ratio") {
        for (const std::string& lat : lats) {
            INFO("lattice " << lat);
            const turbolbm::Lattice& l = turbolbm::lattice(lat);
            const double e = lat == "d2q9" ? 1.0 / 1.2 : 1.0 / 1.4;
            MrtRates a = rates_of(MrtPreset::trt, w);
            a.nu_bulk = 2.0 * nu;
            MrtRates b = rates_of(MrtPreset::trt, w);
            b.nu_bulk_ratio = 2.0;
            for (const MrtRates& r : {a, b}) {
                const std::vector<double> s = mrt_rates(l, r);
                CHECK(std::fabs(s[1] - e) <= 1e-14);
                CHECK(std::fabs(mrt_bulk_ratio(l, r) - 2.0) <= 1e-13);
                std::vector<double> want = ref::rates(lat, ref::Preset::trt, w);
                want[1] = e;
                CHECK(worst_diff(s, want) <= 1e-14);
            }
            MrtRates c = rates_of(MrtPreset::unity, w);
            c.nu_bulk_ratio = 2.0;
            CHECK(worst_diff(mrt_rates(l, c), ref::rates(lat, ref::Preset::unity, w, 3.0 / 16.0, std::nullopt, 2.0)) <= 1e-14);
        }
    }
    SUBCASE("Krueger D3Q19 shear-wave set at omega 1.25: nu_B / nu = 0.756302521") {
        CHECK(std::fabs(mrt_bulk_ratio(turbolbm::lattice("d3q19"), rates_of(MrtPreset::kr_d3q19_shearwave, w)) - 0.756302521) <= 1e-9);
    }
    SUBCASE("nu_B overrides the energy rate of a Krueger preset, the other rates stay") {
        MrtRates r = rates_of(MrtPreset::kr_d3q19_shearwave, w);
        r.nu_bulk = 2.0 * nu;
        const std::vector<double> s = mrt_rates(turbolbm::lattice("d3q19"), r);
        std::vector<double> want = ref::rates("d3q19", ref::Preset::kr_d3q19_shearwave, w);
        want[1] = 1.0 / 1.4;
        CHECK(worst_diff(s, want) <= 1e-14);
        CHECK(std::fabs(mrt_bulk_ratio(turbolbm::lattice("d3q19"), r) - 2.0) <= 1e-13);
        MrtRates c = rates_of(MrtPreset::kr_d3q15_cavity, w);
        c.nu_bulk_ratio = 2.0;
        std::vector<double> want15 = ref::rates("d3q15", ref::Preset::kr_d3q15_cavity, w);
        want15[1] = 1.0 / 1.4;
        CHECK(worst_diff(mrt_rates(turbolbm::lattice("d3q15"), c), want15) <= 1e-14);
    }
    SUBCASE("e follows omega when nu changes (recomputed whenever nu changes)") {
        MrtRates r = rates_of(MrtPreset::trt, 1.6);
        r.nu_bulk_ratio = 2.0;
        const double nu2 = (1.0 / 1.6 - 0.5) / 3.0;
        CHECK(std::fabs(mrt_rates(turbolbm::lattice("d3q19"), r)[1] - 1.0 / (0.5 + 4.5 * 2.0 * nu2)) <= 1e-14);
        CHECK(std::fabs(mrt_rates(turbolbm::lattice("d2q9"), r)[1] - 1.0 / (0.5 + 3.0 * 2.0 * nu2 + nu2)) <= 1e-14);
    }
    SUBCASE("e outside (0, 2) is refused: 3D nu_B = 0 (e = 2), D2Q9 nu_B = -nu/3 (e = 2), by value and by ratio") {
        for (const char* lat : {"d3q15", "d3q19"}) {
            MrtRates r = rates_of(MrtPreset::trt, w);
            r.nu_bulk = 0.0;
            CHECK_MESSAGE(refused([&] { (void)mrt_rates(turbolbm::lattice(lat), r); }, turbolbm::ErrorKind::Configuration, "CORE-30"), lat << " nu_B = 0");
            CHECK_MESSAGE(refused([&] { (void)mrt_collision_matrix(turbolbm::lattice(lat), r); }, turbolbm::ErrorKind::Configuration, "CORE-30"), lat << " nu_B = 0, matrix");
            MrtRates neg = rates_of(MrtPreset::trt, w);
            neg.nu_bulk_ratio = -0.5;
            CHECK_MESSAGE(refused([&] { (void)mrt_rates(turbolbm::lattice(lat), neg); }, turbolbm::ErrorKind::Configuration, "CORE-30"), lat << " ratio -0.5");
        }
        MrtRates r = rates_of(MrtPreset::trt, w);
        r.nu_bulk = -nu / 3.0;
        CHECK(refused([&] { (void)mrt_rates(turbolbm::lattice("d2q9"), r); }, turbolbm::ErrorKind::Configuration, "CORE-30"));
        MrtRates rr = rates_of(MrtPreset::trt, w);
        rr.nu_bulk_ratio = -1.0 / 3.0;
        CHECK(refused([&] { (void)mrt_rates(turbolbm::lattice("d2q9"), rr); }, turbolbm::ErrorKind::Configuration, "CORE-30"));
        MrtRates ok = rates_of(MrtPreset::trt, w);
        ok.nu_bulk = -nu / 3.0 + 1e-3;
        CHECK(accepted([&] { (void)mrt_rates(turbolbm::lattice("d2q9"), ok); }));
    }
    SUBCASE("both bulk inputs given: InvalidArgument") {
        for (const std::string& lat : lats) {
            MrtRates r = rates_of(MrtPreset::trt, w);
            r.nu_bulk = 0.2;
            r.nu_bulk_ratio = 2.0;
            CHECK_MESSAGE(refused([&] { (void)mrt_rates(turbolbm::lattice(lat), r); }, turbolbm::ErrorKind::InvalidArgument, nullptr), lat);
            CHECK_MESSAGE(refused([&] { (void)mrt_collision_matrix(turbolbm::lattice(lat), r); }, turbolbm::ErrorKind::InvalidArgument, nullptr), lat);
        }
    }
}

TEST_CASE("refusals: omega outside the open range (0, 2) and Lambda <= 0 are refused on every lattice") {
    for (const char* lat : {"d2q9", "d3q15", "d3q19"}) {
        const turbolbm::Lattice& l = turbolbm::lattice(lat);
        for (const double v : {0.0, 2.0, -1.0, 2.5, std::numeric_limits<double>::quiet_NaN()}) {
            INFO("lattice " << lat << ", omega " << v);
            CHECK(refused([&] { (void)mrt_rates(l, rates_of(MrtPreset::trt, v)); }, turbolbm::ErrorKind::Configuration, "CORE-7"));
            CHECK(refused([&] { (void)mrt_collision_matrix(l, rates_of(MrtPreset::trt, v)); }, turbolbm::ErrorKind::Configuration, "CORE-7"));
            CHECK(refused([&] { (void)mrt_rates(l, rates_of(MrtPreset::unity, v)); }, turbolbm::ErrorKind::Configuration, "CORE-7"));
        }
        for (const double v : {0.0, -0.1}) {
            INFO("lattice " << lat << ", lambda " << v);
            CHECK(refused([&] { (void)mrt_rates(l, rates_of(MrtPreset::trt, 1.25, v)); }, turbolbm::ErrorKind::Configuration, "CORE-8"));
            CHECK(refused([&] { (void)mrt_collision_matrix(l, rates_of(MrtPreset::trt, 1.25, v)); }, turbolbm::ErrorKind::Configuration, "CORE-8"));
        }
        for (const double v : {1e-3, 1.999}) CHECK(accepted([&] { (void)mrt_rates(l, rates_of(MrtPreset::trt, v)); }));
        CHECK(accepted([&] { (void)mrt_rates(l, rates_of(MrtPreset::trt, 1.25, 1e-6)); }));
    }
}

TEST_CASE("refusals: Lambda outside the open range (0, 100), or not finite, is refused on every lattice") {
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    for (const char* lat : {"d2q9", "d3q15", "d3q19"}) {
        const turbolbm::Lattice& l = turbolbm::lattice(lat);
        for (const double v : {0.0, -0.1, 100.0, 150.0, inf, -inf, nan}) {
            INFO("lattice " << lat << ", lambda " << v);
            CHECK(refused([&] { (void)mrt_rates(l, rates_of(MrtPreset::trt, 1.25, v)); }, turbolbm::ErrorKind::Configuration, "CORE-8"));
            CHECK(refused([&] { (void)mrt_collision_matrix(l, rates_of(MrtPreset::trt, 1.25, v)); }, turbolbm::ErrorKind::Configuration, "CORE-8"));
        }
        for (const double v : {1e-6, 99.999}) {
            INFO("lattice " << lat << ", lambda " << v);
            CHECK(accepted([&] { (void)mrt_rates(l, rates_of(MrtPreset::trt, 1.25, v)); }));
            CHECK(accepted([&] { (void)mrt_collision_matrix(l, rates_of(MrtPreset::trt, 1.25, v)); }));
        }
    }
}

TEST_CASE("refusals: a non-finite omega is refused (infinity, both signs)") {
    const double inf = std::numeric_limits<double>::infinity();
    for (const char* lat : {"d2q9", "d3q15", "d3q19"})
        for (const double v : {inf, -inf}) {
            INFO("lattice " << lat << ", omega " << v);
            CHECK(refused([&] { (void)mrt_rates(turbolbm::lattice(lat), rates_of(MrtPreset::trt, v)); }, turbolbm::ErrorKind::Configuration, "CORE-7"));
            CHECK(refused([&] { (void)mrt_collision_matrix(turbolbm::lattice(lat), rates_of(MrtPreset::unity, v)); }, turbolbm::ErrorKind::Configuration, "CORE-7"));
        }
}

TEST_CASE("refusals: a non-finite nu_bulk or nu_bulk_ratio is refused on every lattice") {
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    for (const char* lat : {"d2q9", "d3q15", "d3q19"})
        for (const double v : {inf, -inf, nan}) {
            INFO("lattice " << lat << ", value " << v);
            MrtRates a = rates_of(MrtPreset::trt, 1.25);
            a.nu_bulk = v;
            MrtRates b = rates_of(MrtPreset::trt, 1.25);
            b.nu_bulk_ratio = v;
            for (const MrtRates& r : {a, b}) {
                CHECK(refused([&] { (void)mrt_rates(turbolbm::lattice(lat), r); }, turbolbm::ErrorKind::Configuration, "CORE-30"));
                CHECK(refused([&] { (void)mrt_collision_matrix(turbolbm::lattice(lat), r); }, turbolbm::ErrorKind::Configuration, "CORE-30"));
            }
        }
}
