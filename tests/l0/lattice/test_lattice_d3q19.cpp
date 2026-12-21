#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <set>
#include "base/error.hpp"

#include "model/lattice/lattice.hpp"

namespace {

struct Row {
    std::array<int, 3> c;
    int opp;
    int w_num;
    int w_den;
};

const Row kSpec[19] = {
    {{0, 0, 0}, 0, 1, 3},
    {{1, 0, 0}, 2, 1, 18},
    {{-1, 0, 0}, 1, 1, 18},
    {{0, 1, 0}, 4, 1, 18},
    {{0, -1, 0}, 3, 1, 18},
    {{0, 0, 1}, 6, 1, 18},
    {{0, 0, -1}, 5, 1, 18},
    {{1, 1, 0}, 8, 1, 36},
    {{-1, -1, 0}, 7, 1, 36},
    {{1, 0, 1}, 10, 1, 36},
    {{-1, 0, -1}, 9, 1, 36},
    {{0, 1, 1}, 12, 1, 36},
    {{0, -1, -1}, 11, 1, 36},
    {{1, -1, 0}, 14, 1, 36},
    {{-1, 1, 0}, 13, 1, 36},
    {{1, 0, -1}, 16, 1, 36},
    {{-1, 0, 1}, 15, 1, 36},
    {{0, 1, -1}, 18, 1, 36},
    {{0, -1, 1}, 17, 1, 36},
};

constexpr double kTol = 1e-15;

}

TEST_CASE("d3q19: table shape") {
    const turbolbm::Lattice& L = turbolbm::lattice("d3q19");
    CHECK(L.name == "d3q19");
    CHECK(L.q == 19);
    CHECK(L.dim == 3);
    REQUIRE(L.c.size() == 19);
    REQUIRE(L.w.size() == 19);
    REQUIRE(L.opp.size() == 19);
    CHECK(L.c[0] == std::array<int, 3>{0, 0, 0});

    std::set<std::array<int, 3>> distinct;
    int one_nonzero = 0;
    int two_nonzero = 0;
    int three_nonzero = 0;
    for (int i = 0; i < 19; ++i) {
        int nz = 0;
        for (int a = 0; a < 3; ++a) {
            const int v = L.c[i][a];
            CHECK(v >= -1);
            CHECK(v <= 1);
            if (v != 0) ++nz;
        }
        distinct.insert(L.c[i]);
        if (nz == 1) ++one_nonzero;
        if (nz == 2) ++two_nonzero;
        if (nz == 3) ++three_nonzero;
    }
    CHECK(distinct.size() == 19);
    CHECK(three_nonzero == 0);
    CHECK(one_nonzero == 6);
    CHECK(two_nonzero == 12);
}

TEST_CASE("d3q19: opposites") {
    const turbolbm::Lattice& L = turbolbm::lattice("d3q19");
    REQUIRE(L.opp.size() == 19);
    REQUIRE(L.c.size() == 19);
    CHECK(L.opp[0] == 0);
    for (int i = 0; i < 19; ++i) {
        CAPTURE(i);
        const int o = L.opp[i];
        REQUIRE(o >= 0);
        REQUIRE(o < 19);
        CHECK(L.opp[o] == i);
        for (int a = 0; a < 3; ++a) CHECK(L.c[o][a] == -L.c[i][a]);
        if (i > 0 && i % 2 == 1) CHECK(o == i + 1);
        if (i > 0 && i % 2 == 0) CHECK(o == i - 1);
    }
}

TEST_CASE("d3q19: numbering matches the documented table") {
    const turbolbm::Lattice& L = turbolbm::lattice("d3q19");
    REQUIRE(L.c.size() == 19);
    REQUIRE(L.w.size() == 19);
    REQUIRE(L.opp.size() == 19);
    for (int i = 0; i < 19; ++i) {
        CAPTURE(i);
        CHECK(L.c[i] == kSpec[i].c);
        CHECK(L.opp[i] == kSpec[i].opp);
        const double w = static_cast<double>(kSpec[i].w_num) / static_cast<double>(kSpec[i].w_den);
        CHECK(L.w[i] == w);
    }
}

TEST_CASE("d3q19: moments") {
    const turbolbm::Lattice& L = turbolbm::lattice("d3q19");
    REQUIRE(L.c.size() == 19);
    REQUIRE(L.w.size() == 19);
    const double cs2 = L.cs2;
    CHECK(std::fabs(cs2 - 1.0 / 3.0) <= kTol);

    auto delta = [](int a, int b) { return a == b ? 1.0 : 0.0; };
    auto cv = [&](int i, int a) { return static_cast<double>(L.c[i][a]); };

    double s0 = 0.0;
    for (int i = 0; i < 19; ++i) s0 += L.w[i];
    CHECK(std::fabs(s0 - 1.0) <= kTol);

    for (int a = 0; a < 3; ++a) {
        double m1 = 0.0;
        for (int i = 0; i < 19; ++i) m1 += L.w[i] * cv(i, a);
        CHECK(std::fabs(m1) <= kTol);
        for (int b = 0; b < 3; ++b) {
            double m2 = 0.0;
            for (int i = 0; i < 19; ++i) m2 += L.w[i] * cv(i, a) * cv(i, b);
            CHECK(std::fabs(m2 - cs2 * delta(a, b)) <= kTol);
            for (int g = 0; g < 3; ++g) {
                double m3 = 0.0;
                for (int i = 0; i < 19; ++i) m3 += L.w[i] * cv(i, a) * cv(i, b) * cv(i, g);
                CHECK(std::fabs(m3) <= kTol);
                for (int d = 0; d < 3; ++d) {
                    double m4 = 0.0;
                    for (int i = 0; i < 19; ++i) m4 += L.w[i] * cv(i, a) * cv(i, b) * cv(i, g) * cv(i, d);
                    const double expect =
                        cs2 * cs2 * (delta(a, b) * delta(g, d) + delta(a, g) * delta(b, d) + delta(a, d) * delta(b, g));
                    CHECK(std::fabs(m4 - expect) <= kTol);
                }
            }
        }
    }
}

TEST_CASE("lattice: unknown name throws") {
    CHECK_THROWS_AS(turbolbm::lattice("d9q99"), turbolbm::Error);
    CHECK_THROWS_AS(turbolbm::lattice(""), turbolbm::Error);
}
