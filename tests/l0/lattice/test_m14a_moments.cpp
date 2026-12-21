#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <initializer_list>
#include <cstddef>

#include "model/lattice/lattice.hpp"

namespace {

constexpr double kTol = 1e-15;

double delta(int a, int b) { return a == b ? 1.0 : 0.0; }

double moment(const turbolbm::Lattice& L, std::initializer_list<int> axes) {
    double s = 0.0;
    for (std::size_t i = 0; i < L.w.size(); ++i) {
        double p = L.w[i];
        for (const int a : axes) p *= static_cast<double>(L.c[i][static_cast<std::size_t>(a)]);
        s += p;
    }
    return s;
}

}

TEST_CASE("moments, hydrodynamic sets") {
    for (const char* name : {"d2q9", "d3q15", "d3q19", "d3q27"}) {
        const turbolbm::Lattice& L = turbolbm::lattice(name);
        INFO("lattice " << std::string(name));
        REQUIRE(L.w.size() == static_cast<std::size_t>(L.q));
        CHECK(std::fabs(moment(L, {}) - 1.0) <= kTol);
        for (int a = 0; a < 3; ++a) {
            CAPTURE(a);
            const bool za = a >= L.dim;
            CHECK(std::fabs(moment(L, {a})) <= kTol);
            for (int b = 0; b < 3; ++b) {
                CAPTURE(b);
                const bool zb = za || b >= L.dim;
                CHECK(std::fabs(moment(L, {a, b}) - (zb ? 0.0 : delta(a, b) / 3.0)) <= kTol);
                for (int g = 0; g < 3; ++g) {
                    CAPTURE(g);
                    CHECK(std::fabs(moment(L, {a, b, g})) <= kTol);
                    for (int d = 0; d < 3; ++d) {
                        CAPTURE(d);
                        const bool zd = zb || g >= L.dim || d >= L.dim;
                        const double expect = zd ? 0.0 : (1.0 / 9.0) * (delta(a, b) * delta(g, d) + delta(a, g) * delta(b, d) + delta(a, d) * delta(b, g));
                        CHECK(std::fabs(moment(L, {a, b, g, d}) - expect) <= kTol);
                    }
                }
            }
        }
    }
}

TEST_CASE("moments, scalar sets") {
    for (const char* name : {"d2q5", "d3q7"}) {
        const turbolbm::Lattice& L = turbolbm::lattice(name);
        INFO("lattice " << std::string(name));
        CHECK(std::fabs(moment(L, {}) - 1.0) <= kTol);
        for (int a = 0; a < 3; ++a) {
            CAPTURE(a);
            CHECK(std::fabs(moment(L, {a})) <= kTol);
            for (int b = 0; b < 3; ++b) {
                CAPTURE(b);
                const double expect = (a < L.dim && b < L.dim) ? L.cs2 * delta(a, b) : 0.0;
                CHECK(std::fabs(moment(L, {a, b}) - expect) <= kTol);
                for (int g = 0; g < 3; ++g) CHECK(std::fabs(moment(L, {a, b, g})) <= kTol);
            }
        }
        CHECK(std::fabs(moment(L, {0, 0, 0, 0}) - L.cs2) <= kTol);
        CHECK(std::fabs(moment(L, {0, 0, 1, 1})) <= kTol);
    }
    CHECK(turbolbm::lattice("d2q5").cs2 == 1.0 / 3.0);
    CHECK(turbolbm::lattice("d3q7").cs2 == 1.0 / 4.0);
}
