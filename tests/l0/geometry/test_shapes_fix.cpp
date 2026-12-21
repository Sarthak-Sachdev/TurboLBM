#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "sim/geometry/shapes.hpp"

using namespace turbolbm::sim::geo;

namespace {

const std::array<std::uint32_t, 3> kCube = {16, 16, 16};

std::size_t at(std::uint32_t i, std::uint32_t j, std::uint32_t k, const std::array<std::uint32_t, 3>& s) {
    return i + static_cast<std::size_t>(s[0]) * (j + static_cast<std::size_t>(s[1]) * k);
}

double sq(double a) { return a * a; }

class FnShape : public Shape {
public:
    explicit FnShape(std::function<double(const Vec3&)> f) : f_(std::move(f)) {}
    double sd(const Vec3& p) const override { return f_(p); }

private:
    std::function<double(const Vec3&)> f_;
};

std::size_t count_of(const std::vector<std::uint8_t>& m) {
    std::size_t c = 0;
    for (std::uint8_t v : m) c += v;
    return c;
}

void expect_invalid(const std::function<void()>& f, const std::string& prefix) {
    bool thrown = false;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        thrown = true;
        CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
        CHECK(std::string(e.what()).rfind(prefix, 0) == 0);
    }
    CHECK(thrown);
}

}

TEST_CASE("inside rule: a cell is inside when sd <= 1e-6 cell (SI: 1e-6 m); SI and lattice masks agree cell for cell") {
    SUBCASE("box [0,0.3]^3 with m = 0.1 equals the lattice box [0,3]^3 (3 * 0.1 is 0.30000000000000004)") {
        const std::vector<std::uint8_t> si = rasterise(*box({0, 0, 0}, {0.3, 0.3, 0.3}), kCube, 0.1);
        const std::vector<std::uint8_t> lat = rasterise(*box({0, 0, 0}, {3, 3, 3}), kCube);
        CHECK(count_of(lat) == 64);
        CHECK(si == lat);
    }
    SUBCASE("sphere centre (0.05,0,0), r 0.02 with m = 0.01 equals the lattice sphere (5,0,0), r 2") {
        const std::vector<std::uint8_t> si = rasterise(*sphere({0.05, 0, 0}, 0.02), kCube, 0.01);
        const std::vector<std::uint8_t> lat = rasterise(*sphere({5, 0, 0}, 2), kCube);
        CHECK(count_of(lat) > 0);
        CHECK(si == lat);
    }
    SUBCASE("cylinders of radius 1 to 8 cells at an integer centre with m = 0.01 equal the hand predicate (cells on the surface inside)") {
        const std::array<std::uint32_t, 3> s = {21, 21, 2};
        for (int r = 1; r <= 8; ++r) {
            INFO("radius " << r);
            const std::vector<std::uint8_t> si = rasterise(*cylinder({0.10, 0.10, 0.0}, r * 0.01, 2, std::nullopt), s, 0.01);
            const std::vector<std::uint8_t> lat = rasterise(*cylinder({10, 10, 0}, r, 2, std::nullopt), s);
            std::size_t bad = 0, inside = 0;
            for (std::uint32_t k = 0; k < 2; ++k)
                for (std::uint32_t j = 0; j < 21; ++j)
                    for (std::uint32_t i = 0; i < 21; ++i) {
                        const bool expect = sq(i - 10.0) + sq(j - 10.0) <= static_cast<double>(r * r);
                        bad += (si[at(i, j, k, s)] != 0) != expect;
                        bad += (lat[at(i, j, k, s)] != 0) != expect;
                        inside += expect;
                    }
            CHECK(bad == 0);
            CHECK(inside > 0);
        }
    }
    SUBCASE("the tolerance is 1e-6 in lattice mode and 1e-6 m in SI mode, taken on sd of a user shape; the default inside is sd <= tol") {
        const FnShape in5e7([](const Vec3&) { return 5e-7; });
        const FnShape out15e6([](const Vec3&) { return 1.5e-6; });
        const FnShape in5e9([](const Vec3&) { return 5e-9; });
        const std::array<std::uint32_t, 3> s = {3, 3, 3};
        CHECK(count_of(rasterise(in5e7, s)) == 27);
        CHECK(count_of(rasterise(out15e6, s)) == 0);
        CHECK(count_of(rasterise(in5e7, s, 0.01)) == 0);
        CHECK(count_of(rasterise(in5e9, s, 0.01)) == 27);
        CHECK(in5e7.inside({0, 0, 0}, 1e-6));
        CHECK(!in5e7.inside({0, 0, 0}, 0.0));
    }
}

TEST_CASE("inside rule: union, intersection and difference combine the inside sets of their operands") {
    const ShapePtr big = std::make_shared<FnShape>([](const Vec3&) { return -1.0; });
    const ShapePtr near = std::make_shared<FnShape>([](const Vec3&) { return 5e-7; });
    const ShapePtr far = std::make_shared<FnShape>([](const Vec3&) { return 2e-6; });
    const std::array<std::uint32_t, 3> s = {2, 2, 2};
    const Vec3 p = {0, 0, 0};
    CHECK(count_of(rasterise(*subtract(big, near), s)) == 0);
    CHECK(!subtract(big, near)->inside(p, 1e-6));
    CHECK(count_of(rasterise(*subtract(big, far), s)) == 8);
    CHECK(subtract(big, far)->inside(p, 1e-6));
    CHECK(count_of(rasterise(*subtract(near, far), s)) == 8);
    CHECK(count_of(rasterise(*unite(near, far), s)) == 8);
    CHECK(count_of(rasterise(*unite(far, far), s)) == 0);
    CHECK(count_of(rasterise(*intersect(near, big), s)) == 8);
    CHECK(count_of(rasterise(*intersect(near, far), s)) == 0);
    CHECK(intersect(near, big)->inside(p, 1e-6));
    CHECK(!intersect(near, far)->inside(p, 1e-6));
    CHECK(unite(big, far)->sd(p) == -1.0);
    CHECK(intersect(big, far)->sd(p) == 2e-6);
}

TEST_CASE("parameter validation: non-finite or impossible parameters are InvalidArgument errors starting its requirement code") {
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    const std::vector<std::pair<const char*, std::function<void()>>> bad = {
        {"sphere NaN centre", [&] { sphere({nan, 0, 0}, 1); }},
        {"sphere inf centre", [&] { sphere({0, inf, 0}, 1); }},
        {"sphere r 0", [&] { sphere({0, 0, 0}, 0); }},
        {"sphere r < 0", [&] { sphere({0, 0, 0}, -1); }},
        {"box NaN lo", [&] { box({0, nan, 0}, {1, 1, 1}); }},
        {"box inf hi", [&] { box({0, 0, 0}, {1, 1, inf}); }},
        {"box lo above hi", [&] { box({0, 2, 0}, {1, 1, 1}); }},
        {"cylinder NaN centre", [&] { cylinder({nan, 0, 0}, 1, 2, std::nullopt); }},
        {"cylinder r 0", [&] { cylinder({0, 0, 0}, 0, 2, std::nullopt); }},
        {"cylinder r < 0", [&] { cylinder({0, 0, 0}, -2, 2, 4.0); }},
        {"cylinder axis 3", [&] { cylinder({0, 0, 0}, 1, 3, std::nullopt); }},
        {"cylinder axis -1", [&] { cylinder({0, 0, 0}, 1, -1, std::nullopt); }},
        {"cylinder length 0", [&] { cylinder({0, 0, 0}, 1, 2, 0.0); }},
        {"cylinder length < 0", [&] { cylinder({0, 0, 0}, 1, 2, -3.0); }},
        {"cylinder length NaN", [&] { cylinder({0, 0, 0}, 1, 2, nan); }},
        {"cylinder length inf", [&] { cylinder({0, 0, 0}, 1, 2, inf); }},
        {"cone NaN base", [&] { cone({0, 0, nan}, 1, 1, 1); }},
        {"cone r 0", [&] { cone({0, 0, 0}, 1, 0, 1); }},
        {"cone r < 0", [&] { cone({0, 0, 0}, 1, -1, 1); }},
        {"cone h 0", [&] { cone({0, 0, 0}, 1, 1, 0); }},
        {"cone h NaN", [&] { cone({0, 0, 0}, 1, 1, nan); }},
        {"cone h inf", [&] { cone({0, 0, 0}, 1, 1, inf); }},
        {"cone axis 3", [&] { cone({0, 0, 0}, 3, 1, 1); }},
        {"torus NaN centre", [&] { torus({0, nan, 0}, 2, 2, 1); }},
        {"torus R < 0", [&] { torus({0, 0, 0}, 2, -1, 1); }},
        {"torus r 0", [&] { torus({0, 0, 0}, 2, 2, 0); }},
        {"torus r < 0", [&] { torus({0, 0, 0}, 2, 2, -1); }},
        {"torus axis 5", [&] { torus({0, 0, 0}, 5, 2, 1); }},
        {"half_space NaN point", [&] { half_space({nan, 0, 0}, {1, 0, 0}); }},
        {"half_space NaN normal", [&] { half_space({0, 0, 0}, {1, nan, 0}); }},
        {"half_space inf normal", [&] { half_space({0, 0, 0}, {inf, 0, 0}); }},
        {"half_space zero normal", [&] { half_space({0, 0, 0}, {0, 0, 0}); }},
    };
    for (const auto& entry : bad) {
        INFO(entry.first);
        expect_invalid(entry.second, "IO-1:");
    }
    CHECK_NOTHROW(torus({0, 0, 0}, 2, 0, 1));
    CHECK_NOTHROW(cone({0, 0, 0}, 1, 1, -2));
    CHECK_NOTHROW(box({1, 1, 1}, {1, 1, 1}));
}

TEST_CASE("half_space: a normal of any finite magnitude acts as its unit normal (it is scaled before squaring)") {
    const std::array<std::uint32_t, 3> s = {8, 8, 8};
    const std::vector<std::uint8_t> ref1 = rasterise(*half_space({3, 3, 3}, {1, 1, 0}), s);
    const std::vector<std::uint8_t> big = rasterise(*half_space({3, 3, 3}, {1e200, 1e200, 0}), s);
    const std::vector<std::uint8_t> ref2 = rasterise(*half_space({3, 3, 3}, {1, 0, 0}), s);
    const std::vector<std::uint8_t> tiny = rasterise(*half_space({3, 3, 3}, {1e-200, 0, 0}), s);
    CHECK(count_of(ref1) > 0);
    CHECK(count_of(ref1) < ref1.size());
    CHECK(big == ref1);
    CHECK(count_of(ref2) == 4 * 64);
    CHECK(tiny == ref2);
    CHECK(half_space({0, 0, 0}, {1e200, 1e200, 0})->sd({std::sqrt(2.0), 0, 0}) == doctest::Approx(1.0).epsilon(1e-12));
    CHECK(half_space({0, 0, 0}, {0, 3e-200, 0})->sd({0, -2, 0}) == doctest::Approx(-2.0).epsilon(1e-12));
}

TEST_CASE("rasterise: a non-finite sd of a user shape is InvalidArgument \"signed distance not finite at cell (i, j, k)\" for the lowest linear index, for every thread count") {
    const std::array<std::uint32_t, 3> s = {4, 3, 2};
    const FnShape sh([](const Vec3& p) {
        if (p[0] == 2 && p[1] == 1 && p[2] == 0) return std::numeric_limits<double>::quiet_NaN();
        if (p[0] == 1 && p[1] == 0 && p[2] == 1) return std::numeric_limits<double>::infinity();
        return -1.0;
    });
    for (unsigned threads : {0u, 1u, 2u, 3u, 7u}) {
        INFO("threads " << threads);
        bool thrown = false;
        try {
            rasterise(sh, s, std::nullopt, threads);
        } catch (const turbolbm::Error& e) {
            thrown = true;
            CHECK(e.kind() == turbolbm::ErrorKind::InvalidArgument);
            CHECK(std::string(e.what()) == "IO-1: signed distance not finite at cell (2, 1, 0)");
        }
        CHECK(thrown);
    }
    const FnShape fine([](const Vec3&) { return -1.0; });
    CHECK(count_of(rasterise(fine, s, std::nullopt, 3)) == 24);
}

TEST_CASE("rasterise: a turbolbm::Error thrown by a user shape on a worker thread reaches the caller, the lowest linear index first") {
    const std::array<std::uint32_t, 3> s = {5, 4, 3};
    const FnShape both([](const Vec3& p) -> double {
        if (p[0] == 3 && p[1] == 2 && p[2] == 1) throw turbolbm::Error(turbolbm::ErrorKind::Numerical, "boom 3,2,1");
        if (p[0] == 1 && p[1] == 0 && p[2] == 2) throw turbolbm::Error(turbolbm::ErrorKind::Numerical, "boom 1,0,2");
        return -1.0;
    });
    const FnShape one([](const Vec3& p) -> double {
        if (p[0] == 3 && p[1] == 2 && p[2] == 1) throw turbolbm::Error(turbolbm::ErrorKind::Device, "boom 3,2,1");
        return -1.0;
    });
    for (unsigned threads : {1u, 3u, 7u}) {
        INFO("threads " << threads);
        bool thrown = false;
        try {
            rasterise(one, s, std::nullopt, threads);
        } catch (const turbolbm::Error& e) {
            thrown = true;
            CHECK(e.kind() == turbolbm::ErrorKind::Device);
            CHECK(std::string(e.what()) == "boom 3,2,1");
        }
        CHECK(thrown);
        thrown = false;
        try {
            rasterise(both, s, std::nullopt, threads);
        } catch (const turbolbm::Error& e) {
            thrown = true;
            CHECK(e.kind() == turbolbm::ErrorKind::Numerical);
            CHECK(std::string(e.what()) == "boom 3,2,1");
        }
        CHECK(thrown);
    }
}
