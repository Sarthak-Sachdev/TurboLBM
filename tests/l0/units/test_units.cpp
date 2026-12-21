#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "sim/units/units.hpp"

namespace {

using turbolbm::sim::Dim;
using turbolbm::sim::Units;

double rel(double a, double b) { return std::abs(a - b) / std::abs(b); }

bool within_ulp(double a, double b, int n) {
    double lo = b, hi = b;
    for (int i = 0; i < n; ++i) {
        lo = std::nextafter(lo, -std::numeric_limits<double>::infinity());
        hi = std::nextafter(hi, std::numeric_limits<double>::infinity());
    }
    return a >= lo && a <= hi;
}

Dim operator+(Dim a, Dim b) { return Dim{a.length + b.length, a.mass + b.mass, a.time + b.time}; }

const std::array<Dim, 10> kAll = {turbolbm::sim::kLength,       turbolbm::sim::kVelocity,     turbolbm::sim::kDensity,  turbolbm::sim::kViscosity,
                                  turbolbm::sim::kTime,         turbolbm::sim::kAcceleration, turbolbm::sim::kSurfaceTension,
                                  turbolbm::sim::kForceDensity, turbolbm::sim::kPressure,     turbolbm::sim::kForce};

}

TEST_CASE("drop of PhD Table 2 (both rows)") {
    {
        Units u({1e-3, 46.4}, {4.50, 0.05}, {1024.8103, 1.0});
        CHECK(rel(u.viscosity(1.0508e-6), 5.417e-4) < 1e-3);
        CHECK(rel(u.acceleration(9.81), 2.610e-8) < 1e-3);
        CHECK(rel(u.surface_tension(7.381e-2), 4.126e-4) < 1e-3);
        CHECK(rel(u.m(), 2.1551724137931036e-05) < 1e-12);
        CHECK(rel(u.s(), 2.394636015325671e-07) < 1e-12);
        CHECK(rel(u.kg(), 1.0258634103425216e-11) < 1e-12);
        CHECK(rel(u.length(1e-3), 46.4) < 1e-12);
        CHECK(rel(u.velocity(4.50), 0.05) < 1e-12);
        CHECK(rel(u.density(1024.8103), 1.0) < 1e-12);
    }
    {
        Units u({7e-3, 46.4}, {9.55, 0.05}, {1024.8103, 1.0});
        CHECK(rel(u.viscosity(1.0508e-6), 3.647e-5) < 1e-3);
        CHECK(rel(u.acceleration(9.81), 4.057e-8) < 1e-3);
        CHECK(rel(u.surface_tension(7.381e-2), 1.309e-5) < 1e-3);
        CHECK(rel(u.m(), 1.5086206896551725e-04) < 1e-12);
        CHECK(rel(u.s(), 7.898537642173679e-07) < 1e-12);
        CHECK(rel(u.kg(), 3.5187114974748486e-09) < 1e-12);
    }
}

TEST_CASE("named conversions follow the documented exponents") {
    Units u({1e-3, 46.4}, {4.50, 0.05}, {1024.8103, 1.0});
    const double m = u.m(), kg = u.kg(), s = u.s();
    CHECK(rel(u.viscosity(1.0508e-6), 1.0508e-6 * s / (m * m)) < 1e-14);
    CHECK(rel(u.acceleration(9.81), 9.81 * s * s / m) < 1e-14);
    CHECK(rel(u.surface_tension(7.381e-2), 7.381e-2 * s * s / kg) < 1e-14);
    CHECK(rel(u.time(2.5), 2.5 / s) < 1e-14);
    CHECK(rel(u.force_density(3.0), 3.0 * s * s * m * m / kg) < 1e-14);
    CHECK(std::abs(u.time(1.5 * u.s()) - 1.5) < 1e-12);
    const Dim pressure = turbolbm::sim::kPressure;
    CHECK(rel(u.factor(pressure), kg / m / (s * s)) < 1e-14);
    CHECK(rel(u.to_lattice(101325.0, pressure), 101325.0 * s * s * m / kg) < 1e-14);
    CHECK(rel(u.to_si(0.25, pressure), 0.25 * kg / m / (s * s)) < 1e-14);
    CHECK(u.factor(Dim{0, 0, 0}) == 1.0);
    CHECK(rel(u.factor(turbolbm::sim::kLength), m) < 1e-14);
    CHECK(rel(u.factor(turbolbm::sim::kVelocity), m / s) < 1e-14);
    CHECK(rel(u.factor(turbolbm::sim::kDensity), kg / (m * m * m)) < 1e-14);
    CHECK(rel(u.factor(turbolbm::sim::kViscosity), m * m / s) < 1e-14);
    CHECK(rel(u.factor(turbolbm::sim::kTime), s) < 1e-14);
    CHECK(rel(u.factor(turbolbm::sim::kAcceleration), m / (s * s)) < 1e-14);
    CHECK(rel(u.factor(turbolbm::sim::kSurfaceTension), kg / (s * s)) < 1e-14);
    CHECK(rel(u.factor(turbolbm::sim::kForceDensity), kg / (m * m * s * s)) < 1e-14);
    CHECK(rel(u.factor(turbolbm::sim::kPressure), kg / (m * s * s)) < 1e-14);
    CHECK(rel(u.factor(turbolbm::sim::kForce), kg * m / (s * s)) < 1e-14);
}

TEST_CASE("lattice density other than 1") {
    Units u({1e-3, 46.4}, {4.50, 0.05}, {1024.8103, 2.0});
    Units u1({1e-3, 46.4}, {4.50, 0.05}, {1024.8103, 1.0});
    CHECK(rel(u.kg(), 5.129317051712608e-12) < 1e-12);
    CHECK(rel(u.density(1024.8103), 2.0) < 1e-12);
    CHECK(rel(u.surface_tension(7.381e-2), 2.0 * u1.surface_tension(7.381e-2)) < 1e-12);
}

TEST_CASE("round trip and factor homomorphism") {
    std::mt19937_64 rng(20261119u);
    auto uni = [&rng]() { return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0); };
    std::vector<Units> sets;
    for (int n = 0; n < 2; ++n) {
        const double L_si = std::pow(10.0, -4.0 + 6.0 * uni()), L_lat = 10.0 + 400.0 * uni();
        const double u_si = std::pow(10.0, -2.0 + 3.0 * uni()), u_lat = 1e-3 + 0.1 * uni();
        const double r_si = std::pow(10.0, 0.0 + 3.0 * uni()), r_lat = 0.5 + uni();
        sets.emplace_back(std::pair<double, double>{L_si, L_lat}, std::pair<double, double>{u_si, u_lat},
                          std::pair<double, double>{r_si, r_lat});
    }
    const std::array<double, 4> values = {1.0, 3.7e-5, 2.5e4, 0.123456789};
    for (const Units& u : sets) {
        for (const Dim d : kAll) {
            for (const double v : values) {
                CHECK(within_ulp(u.to_si(u.to_lattice(v, d), d), v, 4));
                CHECK(within_ulp(u.to_lattice(u.to_si(v, d), d), v, 4));
            }
        }
        for (const Dim a : kAll) {
            for (const Dim b : kAll) {
                const double lhs = u.factor(a + b), rhs = u.factor(a) * u.factor(b);
                CHECK(within_ulp(lhs, rhs, 4));
            }
        }
    }
}

TEST_CASE("groups and solvers") {
    const double u = 0.05, L = 46.4, nu = 5.417e-4, rho = 1.0, sigma = 4.126e-4, g = 2.610e-8;
    CHECK(rel(Units::re(u, L, nu), 4282.813365331364) < 1e-12);
    CHECK(rel(Units::ma(u), 0.08660254037844387) < 1e-12);
    CHECK(rel(Units::we(rho, u, L, sigma), 281.1439650993699) < 1e-12);
    CHECK(rel(Units::fr(u, g, L), 45.43502385299396) < 1e-12);
    CHECK(rel(Units::ca(rho, nu, u, sigma), 0.06564469219583131) < 1e-12);

    for (const double target : {10.0, 100.0, 4282.8}) {
        const double nu_r = Units::viscosity_for_re(target, u, L);
        CHECK(rel(Units::re(u, L, nu_r), target) < 1e-12);
        const double u_r = Units::velocity_for_re(target, L, nu);
        CHECK(rel(Units::re(u_r, L, nu), target) < 1e-12);
    }
    for (const double target : {0.5, 20.0, 281.0}) {
        const double u_w = Units::velocity_for_we(target, rho, L, sigma);
        CHECK(rel(Units::we(rho, u_w, L, sigma), target) < 1e-12);
        const double u_f = Units::velocity_for_fr(target, g, L);
        CHECK(rel(Units::fr(u_f, g, L), target) < 1e-12);
    }
    CHECK(rel(Units::viscosity_for_re(100.0, 0.05, 46.4), 0.05 * 46.4 / 100.0) < 1e-14);
    CHECK(rel(Units::velocity_for_re(100.0, 46.4, 0.0232), 100.0 * 0.0232 / 46.4) < 1e-14);
    CHECK(rel(Units::velocity_for_we(4.0, 2.0, 10.0, 0.5), std::sqrt(4.0 * 0.5 / (2.0 * 10.0))) < 1e-14);
    CHECK(rel(Units::velocity_for_fr(2.0, 0.01, 4.0), 2.0 * std::sqrt(0.01 * 4.0)) < 1e-14);
}

TEST_CASE("unit refusals") {
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    using P = std::pair<double, double>;
    const P ok_l{1e-3, 46.4}, ok_u{4.5, 0.05}, ok_r{1024.8103, 1.0};
    try {
        Units(P{1.0, 1e-320}, ok_u, ok_r);
        FAIL("no exception for an infinite [m]");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        CHECK(std::string(e.what()).rfind("CORE-18", 0) == 0);
    }
    CHECK_NOTHROW(Units(ok_l, ok_u, ok_r));
    for (const double bad : {0.0, -1.0, nan, inf, -inf}) {
        for (int slot = 0; slot < 6; ++slot) {
            std::array<double, 6> v = {ok_l.first, ok_l.second, ok_u.first, ok_u.second, ok_r.first, ok_r.second};
            v[static_cast<std::size_t>(slot)] = bad;
            try {
                Units(P{v[0], v[1]}, P{v[2], v[3]}, P{v[4], v[5]});
                FAIL("no exception for value " << bad << " in slot " << slot);
            } catch (const turbolbm::Error& e) {
                CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
                CHECK(std::string(e.what()).rfind("CORE-18", 0) == 0);
            }
        }
    }
}

TEST_CASE("reference velocity") {
    using P = std::pair<double, double>;
    {
        Units u(P{1.0, 100.0}, P{1.0, 2.9e-4}, P{1.0, 1.0});
        const auto w = turbolbm::sim::reference_velocity_warning(u);
        REQUIRE(w.has_value());
        CHECK(w->requirement == "CORE-19");
        CHECK(w->subject == "reference velocity");
        CHECK(!w->text.empty());
    }
    {
        Units u(P{1.0, 100.0}, P{1.0, 3.0e-4}, P{1.0, 1.0});
        CHECK(!turbolbm::sim::reference_velocity_warning(u).has_value());
    }
    {
        Units u(P{1.0, 100.0}, P{1.0, 0.05}, P{1.0, 1.0});
        CHECK(!turbolbm::sim::reference_velocity_warning(u).has_value());
    }
}
