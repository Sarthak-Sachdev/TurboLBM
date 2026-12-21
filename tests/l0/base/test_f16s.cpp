#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "base/f16.hpp"

namespace {

std::uint32_t bits_of(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
}

float float_of(std::uint32_t u) {
    float x;
    std::memcpy(&x, &u, sizeof x);
    return x;
}

struct Vector {
    const char* name;
    std::uint32_t in_bits;
    std::uint16_t stored;
    double decoded;
    bool is_nan;
};

constexpr double kInf = std::numeric_limits<double>::infinity();

const Vector kVectors[] = {
    {"zero", 0x00000000u, 0x0000, 0.0, false},
    {"negative zero", 0x80000000u, 0x8000, -0.0, false},
    {"negative FP32 subnormal", 0x80000001u, 0x8000, -0.0, false},
    {"one", 0x3F800000u, 0x7800, 1.0, false},
    {"1/3", 0x3EAAAAABu, 0x7155, 0.333251953125, false},
    {"1/36", 0x3CE38E39u, 0x631C, 0.02777099609375, false},
    {"-0.7", 0xBF333333u, 0xF59A, -0.7001953125, false},
    {"tie 1+2^-11 (to even)", 0x3F801000u, 0x7800, 1.0, false},
    {"tie 1+3*2^-11 (to even)", 0x3F803000u, 0x7802, 1.001953125, false},
    {"largest value", 0x3FFFE000u, 0x7BFF, 1.9990234375, false},
    {"tie 2-2^-11 (overflows)", 0x3FFFF000u, 0x7C00, kInf, false},
    {"just below 2-2^-11", 0x3FFFEFFFu, 0x7BFF, 1.9990234375, false},
    {"2", 0x40000000u, 0x7C00, kInf, false},
    {"smallest normal 2^-29", 0x31000000u, 0x0400, 1.862645149230957e-09, false},
    {"smallest subnormal 2^-39", 0x2C000000u, 0x0001, 1.8189894035458565e-12, false},
    {"tie 2^-40 (to even, zero)", 0x2B800000u, 0x0000, 0.0, false},
    {"tie 3*2^-40 (to even)", 0x2C400000u, 0x0002, 3.637978807091713e-12, false},
    {"1e-10", 0x2EDBE6FFu, 0x0037, 1.000444171950221e-10, false},
    {"NaN", 0x7FC00000u, 0x7E00, 0.0, true},
};

}

TEST_CASE("f16s: all finite patterns round-trip") {
    int checked = 0;
    int failures = 0;
    for (std::uint32_t p = 0; p < 65536; ++p) {
        const auto h = static_cast<std::uint16_t>(p);
        if (((h >> 10) & 0x1Fu) == 0x1Fu) continue;
        ++checked;
        if (turbolbm::f16s_encode(turbolbm::f16s_decode(h)) != h) ++failures;
    }
    CHECK(checked == 63488);
    CHECK(failures == 0);
}

TEST_CASE("f16s: test vectors") {
    CHECK(sizeof(kVectors) / sizeof(kVectors[0]) == 19);
    for (const Vector& v : kVectors) {
        CAPTURE(v.name);
        const float x = float_of(v.in_bits);
        const std::uint16_t h = turbolbm::f16s_encode(x);
        if (v.is_nan) {
            CHECK(std::isnan(x));
            CHECK(((h >> 10) & 0x1Fu) == 0x1Fu);
            CHECK((h & 0x3FFu) != 0u);
            CHECK(std::isnan(turbolbm::f16s_decode(h)));
            CHECK(std::isnan(turbolbm::f16s_decode(v.stored)));
        } else {
            CHECK(h == v.stored);
            const float d = turbolbm::f16s_decode(v.stored);
            CHECK(bits_of(d) == bits_of(static_cast<float>(v.decoded)));
        }
    }
}

TEST_CASE("f16s: rounding") {
    using turbolbm::f16s_decode;
    using turbolbm::f16s_encode;
    CHECK(f16s_encode(1.0f + std::ldexp(1.0f, -11)) == 0x7800);
    CHECK(f16s_encode(1.0f + 3.0f * std::ldexp(1.0f, -11)) == 0x7802);
    CHECK(f16s_encode(2.0f - std::ldexp(1.0f, -10)) == 0x7BFF);
    CHECK(f16s_encode(-(2.0f - std::ldexp(1.0f, -10))) == 0xFBFF);
    CHECK(f16s_encode(2.0f - std::ldexp(1.0f, -11)) == 0x7C00);
    CHECK(f16s_encode(-(2.0f - std::ldexp(1.0f, -11))) == 0xFC00);
    CHECK(f16s_encode(2.0f) == 0x7C00);
    CHECK(f16s_encode(1.0e30f) == 0x7C00);
    CHECK(f16s_encode(-1.0e30f) == 0xFC00);
    CHECK(f16s_encode(std::numeric_limits<float>::infinity()) == 0x7C00);
    CHECK(f16s_encode(-std::numeric_limits<float>::infinity()) == 0xFC00);
    CHECK(f16s_decode(0x7C00) == std::numeric_limits<float>::infinity());
    CHECK(f16s_decode(0xFC00) == -std::numeric_limits<float>::infinity());
    CHECK(f16s_encode(std::ldexp(1.0f, -39)) == 0x0001);
    CHECK(f16s_encode(-std::ldexp(1.0f, -39)) == 0x8001);
    CHECK(f16s_encode(std::ldexp(1.0f, -40)) == 0x0000);
    CHECK(f16s_encode(-std::ldexp(1.0f, -40)) == 0x8000);
    CHECK(f16s_encode(3.0f * std::ldexp(1.0f, -40)) == 0x0002);
    CHECK(f16s_decode(0x0001) == std::ldexp(1.0f, -39));
    CHECK(f16s_encode(0.0f) == 0x0000);
    CHECK(f16s_encode(-0.0f) == 0x8000);
    CHECK(bits_of(f16s_decode(0x0000)) == 0x00000000u);
    CHECK(bits_of(f16s_decode(0x8000)) == 0x80000000u);
}

TEST_CASE("f16s: monotonic") {
    constexpr int N = 1000000;
    std::mt19937 gen(12345u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> xs(N);
    for (float& x : xs) x = dist(gen);
    std::sort(xs.begin(), xs.end());

    long nonmonotonic = 0;
    long too_far = 0;
    float prev = -std::numeric_limits<float>::infinity();
    for (const float x : xs) {
        const float d = turbolbm::f16s_decode(turbolbm::f16s_encode(x));
        if (d < prev) ++nonmonotonic;
        prev = d;
        if (std::isinf(d)) continue;
        const double ax = std::fabs(static_cast<double>(x));
        int e = 0;
        std::frexp(ax, &e);
        const int exponent = std::max(e - 1, -29);
        const double half_ulp = 0.5 * std::ldexp(1.0, exponent - 10);
        if (std::fabs(static_cast<double>(d) - static_cast<double>(x)) > half_ulp) ++too_far;
    }
    CHECK(nonmonotonic == 0);
    CHECK(too_far == 0);
}
