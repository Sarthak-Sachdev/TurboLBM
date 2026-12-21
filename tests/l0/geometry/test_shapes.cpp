#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "sim/geometry/shapes.hpp"

using namespace turbolbm::sim::geo;

namespace {

constexpr std::uint32_t kN = 16;
const std::array<std::uint32_t, 3> kCube = {kN, kN, kN};

std::size_t at(std::uint32_t i, std::uint32_t j, std::uint32_t k, const std::array<std::uint32_t, 3>& s) {
    return i + static_cast<std::size_t>(s[0]) * (j + static_cast<std::size_t>(s[1]) * k);
}

using Pred = std::function<bool(double, double, double)>;

struct Outcome { std::size_t mismatches = 0, inside = 0, expected_inside = 0, size = 0; };
Outcome compare(const std::vector<std::uint8_t>& mask, const std::array<std::uint32_t, 3>& s, const Pred& pred) {
    Outcome o;
    o.size = mask.size();
    for (std::uint32_t k = 0; k < s[2]; ++k)
        for (std::uint32_t j = 0; j < s[1]; ++j)
            for (std::uint32_t i = 0; i < s[0]; ++i) {
                const bool expect = pred(i, j, k);
                const bool got = mask[at(i, j, k, s)] != 0;
                if (expect != got) ++o.mismatches;
                if (got) ++o.inside;
                if (expect) ++o.expected_inside;
            }
    return o;
}

void check_shape(const ShapePtr& sh, const std::array<std::uint32_t, 3>& s, const Pred& pred, std::size_t expected_count) {
    REQUIRE(sh != nullptr);
    const std::vector<std::uint8_t> mask = rasterise(*sh, s);
    const Outcome o = compare(mask, s, pred);
    CHECK(o.size == static_cast<std::size_t>(s[0]) * s[1] * s[2]);
    CHECK(o.mismatches == 0);
    CHECK(o.inside == expected_count);
    CHECK(o.expected_inside == expected_count);
}

double sq(double a) { return a * a; }

class FnShape : public Shape {
public:
    explicit FnShape(std::function<double(const Vec3&)> f) : f_(std::move(f)) {}
    double sd(const Vec3& p) const override { return f_(p); }
private:
    std::function<double(const Vec3&)> f_;
};

}

TEST_CASE("shapes: sphere, box, cylinder, cone, torus and half space rasterise to the hand predicates, surface cells inside") {
    SUBCASE("sphere (5,5,5) r 2, the cell (7,5,5) lies on the surface and is inside") {
        const ShapePtr sh = sphere({5, 5, 5}, 2);
        REQUIRE(sh != nullptr);
        const std::vector<std::uint8_t> mask = rasterise(*sh, kCube);
        CHECK(mask[at(7, 5, 5, kCube)] == 1);
        CHECK(mask[at(3, 5, 5, kCube)] == 1);
        CHECK(mask[at(5, 5, 7, kCube)] == 1);
        CHECK(mask[at(8, 5, 5, kCube)] == 0);
        CHECK(mask[at(7, 6, 5, kCube)] == 0);
        check_shape(sh, kCube, [](double i, double j, double k) { return sq(i - 5) + sq(j - 5) + sq(k - 5) <= 4; }, 33);
    }
    SUBCASE("sphere with a half-integer centre and radius 3.5") {
        check_shape(sphere({6.5, 7.5, 8}, 3.5), kCube,
                    [](double i, double j, double k) { return sq(i - 6.5) + sq(j - 7.5) + sq(k - 8) <= 12.25; }, 168);
    }
    SUBCASE("box [2,9.5] x [3,8] x [4,11]: lower and upper faces included") {
        const ShapePtr sh = box({2, 3, 4}, {9.5, 8, 11});
        check_shape(sh, kCube, [](double i, double j, double k) { return 2 <= i && i <= 9.5 && 3 <= j && j <= 8 && 4 <= k && k <= 11; }, 384);
        const std::vector<std::uint8_t> mask = rasterise(*sh, kCube);
        CHECK(mask[at(2, 3, 4, kCube)] == 1);
        CHECK(mask[at(9, 8, 11, kCube)] == 1);
        CHECK(mask[at(10, 8, 11, kCube)] == 0);
        CHECK(mask[at(1, 3, 4, kCube)] == 0);
    }
    SUBCASE("cylinder along y without length, then along z with length 6") {
        check_shape(cylinder({8, 8, 8}, 3, 1, std::nullopt), kCube,
                    [](double i, double, double k) { return sq(i - 8) + sq(k - 8) <= 9; }, 464);
        check_shape(cylinder({7, 7, 7}, 2.5, 2, 6.0), kCube,
                    [](double i, double j, double k) { return sq(i - 7) + sq(j - 7) <= 6.25 && std::fabs(k - 7) <= 3; }, 147);
    }
    SUBCASE("cone: apex at base + h e_axis, h positive and negative, axes y and x") {
        const Pred up = [](double i, double j, double k) {
            const double s = j - 4, t = s / 8;
            return t >= 0 && t <= 1 && sq(i - 8) + sq(k - 8) <= sq(4 * (1 - t));
        };
        const ShapePtr c1 = cone({8, 4, 8}, 1, 4, 8);
        check_shape(c1, kCube, up, 165);
        const std::vector<std::uint8_t> m1 = rasterise(*c1, kCube);
        CHECK(m1[at(8, 12, 8, kCube)] == 1);
        CHECK(m1[at(8, 13, 8, kCube)] == 0);
        CHECK(m1[at(8, 3, 8, kCube)] == 0);
        CHECK(m1[at(12, 4, 8, kCube)] == 1);
        check_shape(cone({8, 12, 8}, 1, 4, -8), kCube, [](double i, double j, double k) {
            const double s = j - 12, t = s / -8;
            return t >= 0 && t <= 1 && sq(i - 8) + sq(k - 8) <= sq(4 * (1 - t));
        }, 165);
        check_shape(cone({13, 8, 7}, 0, 3, -6), kCube, [](double i, double j, double k) {
            const double s = i - 13, t = s / -6;
            return t >= 0 && t <= 1 && sq(j - 8) + sq(k - 7) <= sq(3 * (1 - t));
        }, 79);
    }
    SUBCASE("torus about z through (8,8,8): R 4, tube radius 2") {
        const Pred pred = [](double i, double j, double k) {
            const double n = sq(i - 8) + sq(j - 8), dz = k - 8, a = n + 16 + dz * dz - 4;
            return a <= 0 || 4 * 16 * n >= a * a;
        };
        const ShapePtr sh = torus({8, 8, 8}, 2, 4, 2);
        check_shape(sh, kCube, pred, 272);
        const std::vector<std::uint8_t> mask = rasterise(*sh, kCube);
        CHECK(mask[at(12, 8, 10, kCube)] == 1);
        CHECK(mask[at(8, 8, 8, kCube)] == 0);
    }
    SUBCASE("half space through (8,8,8) with the unnormalised normal (1,-1,2): points with (p - point).n <= 0 are inside") {
        const ShapePtr sh = half_space({8, 8, 8}, {1, -1, 2});
        check_shape(sh, kCube, [](double i, double j, double k) { return (i - 8) - (j - 8) + 2 * (k - 8) <= 0; }, 2240);
        const std::vector<std::uint8_t> mask = rasterise(*sh, kCube);
        CHECK(mask[at(8, 8, 8, kCube)] == 1);
        CHECK(mask[at(9, 8, 8, kCube)] == 0);
        CHECK(mask[at(7, 8, 8, kCube)] == 1);
    }
    SUBCASE("a non-cubic grid 7 x 5 x 3: box with distinct extents fixes the index order i + Nx (j + Ny k)") {
        const std::array<std::uint32_t, 3> s = {7, 5, 3};
        const ShapePtr sh = box({1, 2, 0}, {3, 3, 1});
        const std::vector<std::uint8_t> mask = rasterise(*sh, s);
        REQUIRE(mask.size() == 105);
        std::size_t inside = 0;
        for (std::uint8_t v : mask) inside += v;
        CHECK(inside == 12);
        CHECK(mask[1 + 7 * (2 + 5 * 0)] == 1);
        CHECK(mask[3 + 7 * (3 + 5 * 1)] == 1);
        CHECK(mask[4 + 7 * (2 + 5 * 0)] == 0);
        CHECK(mask[1 + 7 * (4 + 5 * 0)] == 0);
        CHECK(mask[1 + 7 * (2 + 5 * 2)] == 0);
    }
}

TEST_CASE("boolean: union, intersection and subtraction of two spheres equal or, and, and-not of their masks") {
    const ShapePtr a = sphere({6, 8, 8}, 4), b = sphere({10, 8, 8}, 4);
    const std::vector<std::uint8_t> ma = rasterise(*a, kCube), mb = rasterise(*b, kCube);
    const std::vector<std::uint8_t> mu = rasterise(*unite(a, b), kCube);
    const std::vector<std::uint8_t> mi = rasterise(*intersect(a, b), kCube);
    const std::vector<std::uint8_t> ms = rasterise(*subtract(a, b), kCube);
    const std::vector<std::uint8_t> mr = rasterise(*subtract(b, a), kCube);
    REQUIRE(ma.size() == mu.size());
    std::size_t bad = 0, nu = 0, ni = 0, ns = 0, na = 0, nb = 0, nr = 0;
    for (std::size_t n = 0; n < ma.size(); ++n) {
        const bool pa = ma[n] != 0, pb = mb[n] != 0;
        bad += (mu[n] != 0) != (pa || pb);
        bad += (mi[n] != 0) != (pa && pb);
        bad += (ms[n] != 0) != (pa && !pb);
        bad += (mr[n] != 0) != (pb && !pa);
        nu += mu[n]; ni += mi[n]; ns += ms[n]; na += ma[n]; nb += mb[n]; nr += mr[n];
    }
    CHECK(bad == 0);
    CHECK(na == 257);
    CHECK(nb == 257);
    CHECK(nu == 433);
    CHECK(ni == 81);
    CHECK(ns == 176);
    CHECK(nr == 176);
    CHECK(nu > na);
    CHECK(ni < na);
    CHECK(ns < na);
    const std::vector<std::uint8_t> mn = rasterise(*unite(subtract(a, b), b), kCube);
    CHECK(mn == mu);
    const ShapePtr bx = box({2, 2, 2}, {5, 5, 5});
    std::size_t left = 0;
    for (std::uint8_t v : rasterise(*subtract(bx, bx), kCube)) left += v;
    CHECK(left == 0);
    CHECK(rasterise(*intersect(bx, bx), kCube) == rasterise(*bx, kCube));
}

TEST_CASE("SI: a sphere in metres with m = 0.01 equals the lattice sphere with the scaled centre and radius") {
    const double m = 0.01;
    const ShapePtr lattice = sphere({6.5, 4.5, 5.5}, 3.1);
    const ShapePtr metres = sphere({0.065, 0.045, 0.055}, 0.031);
    const std::vector<std::uint8_t> ml = rasterise(*lattice, kCube);
    const std::vector<std::uint8_t> ms = rasterise(*metres, kCube, m);
    std::size_t nl = 0, ns = 0;
    for (std::uint8_t v : ml) nl += v;
    for (std::uint8_t v : ms) ns += v;
    CHECK(nl == 136);
    CHECK(ns == 136);
    CHECK(ms == ml);
    const std::vector<std::uint8_t> wrong = rasterise(*metres, kCube);
    CHECK(wrong != ml);
    const std::vector<std::uint8_t> m2 = rasterise(*metres, kCube, 0.02);
    const std::vector<std::uint8_t> l2 = rasterise(*sphere({3.25, 2.25, 2.75}, 1.55), kCube);
    CHECK(m2 == l2);
}

TEST_CASE("rasterise is thread-count independent: 1, 7 and the default give identical bytes") {
    const std::array<std::uint32_t, 3> s = {13, 17, 19};
    const ShapePtr sh = subtract(unite(sphere({6, 8, 9}, 5.5), torus({6, 8, 9}, 2, 7, 1.5)), box({4, 6, 7}, {8, 10, 11}));
    const std::vector<std::uint8_t> m1 = rasterise(*sh, s, std::nullopt, 1);
    const std::vector<std::uint8_t> m7 = rasterise(*sh, s, std::nullopt, 7);
    const std::vector<std::uint8_t> m0 = rasterise(*sh, s);
    REQUIRE(m1.size() == static_cast<std::size_t>(13) * 17 * 19);
    std::size_t inside = 0;
    for (std::uint8_t v : m1) inside += v;
    CHECK(inside > 0);
    CHECK(inside < m1.size());
    CHECK(m7 == m1);
    CHECK(m0 == m1);
    const std::array<std::uint32_t, 3> thin = {9, 7, 3};
    const ShapePtr sp = sphere({4, 3, 1}, 2.5);
    CHECK(rasterise(*sp, thin, std::nullopt, 8) == rasterise(*sp, thin, std::nullopt, 1));
    CHECK(rasterise(*sp, thin, 1.0, 8) == rasterise(*sp, thin, 1.0, 1));
    const ShapePtr si = sphere({0.04, 0.03, 0.01}, 0.025);
    CHECK(rasterise(*si, thin, 0.01, 5) == rasterise(*si, thin, 0.01, 1));
}

TEST_CASE("shapes: a user Shape is rasterised by the sign of sd (<= 0 inside) and sd is evaluated at the cell centre") {
    const FnShape plane([](const Vec3& p) { return p[0] - 2.0; });
    const std::array<std::uint32_t, 3> s = {5, 2, 2};
    const std::vector<std::uint8_t> mask = rasterise(plane, s);
    REQUIRE(mask.size() == 20);
    for (std::uint32_t k = 0; k < 2; ++k)
        for (std::uint32_t j = 0; j < 2; ++j)
            for (std::uint32_t i = 0; i < 5; ++i) CHECK((mask[at(i, j, k, s)] != 0) == (i <= 2));
    const FnShape probe([](const Vec3& p) { return std::fabs(p[0] - 0.03) + std::fabs(p[1] - 0.01) + std::fabs(p[2] - 0.02) - 1e-9; });
    const std::vector<std::uint8_t> mp = rasterise(probe, {5, 3, 4}, 0.01);
    std::size_t inside = 0, where = 0;
    for (std::size_t n = 0; n < mp.size(); ++n) if (mp[n]) { ++inside; where = n; }
    CHECK(inside == 1);
    CHECK(where == 3 + 5 * (1 + 3 * 2));
}
