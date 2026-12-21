#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <thread>
#include <vector>

#include "model/gen_storage/f16c_soft.hpp"
#include "model/gen_storage/selftest.hpp"

using namespace turbolbm::model;

namespace {

struct Row {
    std::uint32_t input;
    std::uint16_t stored;
    float decoded;
};

const std::array<Row, 31> kRows{{
    {0x00000000u, 0x0000, 0.0f},
    {0x80000000u, 0x8000, -0.0f},
    {0x80000001u, 0x8000, -0.0f},
    {0x3F800000u, 0x7800, 1.0f},
    {0xBF800000u, 0xF800, -1.0f},
    {0x3EAAAAABu, 0x6AAB, 0.3333740234375f},
    {0x3DE38E39u, 0x5E39, 0.111114501953125f},
    {0x3CE38E39u, 0x4E39, 0.02777862548828125f},
    {0x3DCCCCCDu, 0x5CCD, 0.100006103515625f},
    {0xBF333333u, 0xF333, -0.699951171875f},
    {0x3F800800u, 0x7801, 1.00048828125f},
    {0x3F801800u, 0x7802, 1.0009765625f},
    {0x3F8007FFu, 0x7800, 1.0f},
    {0x3FFFF000u, 0x7FFF, 1.99951171875f},
    {0x3FFFF800u, 0x7FFF, 1.99951171875f},
    {0x40000000u, 0x7FFF, 1.99951171875f},
    {0xC0400000u, 0xFFFF, -1.99951171875f},
    {0x7149F2CAu, 0x7FFF, 1.99951171875f},
    {0x7F800000u, 0x7FFF, 1.99951171875f},
    {0xFF800000u, 0xFFFF, -1.99951171875f},
    {0x7FC00000u, 0x7FFF, 1.99951171875f},
    {0xFFFFFFFFu, 0xFFFF, -1.99951171875f},
    {0x38800000u, 0x0800, 6.103515625e-05f},
    {0x387FE000u, 0x07FF, 6.1005353927612305e-05f},
    {0x3A83126Fu, 0x2831, 0.0009999275207519531f},
    {0x37FBA882u, 0x03EF, 3.001093864440918e-05f},
    {0xB7FBA882u, 0x83EF, -3.001093864440918e-05f},
    {0x33000000u, 0x0001, 2.9802322387695312e-08f},
    {0x32800000u, 0x0001, 2.9802322387695312e-08f},
    {0x327FFFFFu, 0x0000, 0.0f},
    {0xAEDBE6FFu, 0x8000, -0.0f},
}};

double magnitude(std::uint32_t h) {
    const std::uint32_t e = (h >> 11) & 15u, m = h & 2047u;
    return e == 0 ? std::ldexp(static_cast<double>(m), -25) : std::ldexp(static_cast<double>(2048u + m), static_cast<int>(e) - 26);
}

std::vector<std::uint32_t> midpoint_bits() {
    std::vector<std::uint32_t> mid;
    mid.reserve(32767);
    for (std::uint32_t k = 0; k < 32767u; ++k) {
        const double m = 0.5 * (magnitude(k) + magnitude(k + 1));
        const float f = static_cast<float>(m);
        REQUIRE(static_cast<double>(f) == m);
        mid.push_back(std::bit_cast<std::uint32_t>(f));
    }
    REQUIRE(std::is_sorted(mid.begin(), mid.end()));
    return mid;
}

}

TEST_CASE("f16c: vectors") {
    const std::span<const F16cVector> v = f16c_vectors();
    REQUIRE(v.size() == 31);
    for (std::size_t i = 0; i < 31; ++i) {
        CAPTURE(i);
        const std::uint32_t dec = std::bit_cast<std::uint32_t>(kRows[i].decoded);
        CHECK(!v[i].name.empty());
        CHECK(v[i].input == kRows[i].input);
        CHECK(v[i].stored == kRows[i].stored);
        CHECK(v[i].decoded == dec);
        CHECK(f16c_soft_encode(kRows[i].input) == kRows[i].stored);
        CHECK(f16c_soft_decode(kRows[i].stored) == dec);
    }
    for (std::size_t i = 0; i < 31; ++i)
        for (std::size_t j = i + 1; j < 31; ++j) CHECK(v[i].name != v[j].name);

    CHECK(f16c_soft_encode(0x3F800800u) == 0x7801);
    CHECK(f16c_soft_encode(0x3F801800u) == 0x7802);
    CHECK(f16c_soft_encode(0x32800000u) == 0x0001);
    CHECK(f16c_soft_encode(0x327FFFFFu) == 0x0000);
    CHECK(f16c_soft_encode(0x3FFFF800u) == 0x7FFF);
    CHECK(f16c_soft_encode(0xFFFFFFFFu) == 0xFFFF);
    CHECK(f16c_soft_encode(0x7FC00000u) == 0x7FFF);
    CHECK(f16c_soft_decode(0x0001) == 0x33000000u);
    CHECK(f16c_soft_decode(0x0000) == 0x00000000u);
    CHECK(f16c_soft_decode(0x8000) == 0x80000000u);
}

TEST_CASE("f16c: every one of the 65536 patterns round-trips") {
    std::uint32_t bad = 0, first = 0;
    for (std::uint32_t h = 0; h < 65536u; ++h) {
        const std::uint32_t d = f16c_soft_decode(static_cast<std::uint16_t>(h));
        if (f16c_soft_encode(d) != h && bad++ == 0) first = h;
    }
    CAPTURE(first);
    CHECK(bad == 0u);
}

TEST_CASE("f16c: decode equals the value formula") {
    std::uint32_t bad = 0, first = 0;
    for (std::uint32_t h = 0; h < 65536u; ++h) {
        const double v = magnitude(h & 0x7FFFu);
        float f = static_cast<float>(v);
        REQUIRE(static_cast<double>(f) == v);
        if ((h & 0x8000u) != 0u) f = -f;
        const std::uint32_t expect = std::bit_cast<std::uint32_t>(f);
        if (f16c_soft_decode(static_cast<std::uint16_t>(h)) != expect && bad++ == 0) first = h;
    }
    CAPTURE(first);
    CHECK(bad == 0u);

    CHECK(f16c_soft_decode(0x0000) == 0x00000000u);
    CHECK(f16c_soft_decode(0x8000) == 0x80000000u);
    CHECK(std::bit_cast<float>(f16c_soft_decode(0x7FFF)) == 1.99951171875f);
    CHECK(std::bit_cast<float>(f16c_soft_decode(0x0800)) == std::ldexp(1.0f, -14));
    CHECK(std::bit_cast<float>(f16c_soft_decode(0x0001)) == std::ldexp(1.0f, -25));
    CHECK(std::bit_cast<float>(f16c_soft_decode(0x7800)) == 1.0f);

    bool increasing = true;
    float prev = std::bit_cast<float>(f16c_soft_decode(0x0000));
    for (std::uint32_t h = 1; h < 0x8000u; ++h) {
        const float cur = std::bit_cast<float>(f16c_soft_decode(static_cast<std::uint16_t>(h)));
        if (!(cur > prev)) increasing = false;
        prev = cur;
    }
    CHECK(increasing);
}

TEST_CASE("f16c: midpoints round away from zero") {
    const std::vector<std::uint32_t> mid = midpoint_bits();
    REQUIRE(mid.size() == 32767);
    std::uint32_t bad = 0, first = 0, cases = 0;
    for (std::uint32_t k = 0; k < mid.size(); ++k) {
        for (const std::uint32_t sign : {0u, 0x80000000u}) {
            const std::uint16_t s16 = static_cast<std::uint16_t>(sign >> 16);
            const std::uint16_t want[3] = {static_cast<std::uint16_t>(k | s16), static_cast<std::uint16_t>((k + 1) | s16),
                                           static_cast<std::uint16_t>((k + 1) | s16)};
            const std::uint32_t in[3] = {sign | (mid[k] - 1u), sign | mid[k], sign | (mid[k] + 1u)};
            for (int j = 0; j < 3; ++j) {
                ++cases;
                if (f16c_soft_encode(in[j]) != want[j] && bad++ == 0) first = in[j];
            }
        }
    }
    CHECK(cases == 196602u);
    CAPTURE(first);
    CHECK(bad == 0u);
}

TEST_CASE("f16c: exhaustive encoder") {
    const std::vector<std::uint32_t> mid = midpoint_bits();
    REQUIRE(mid.size() == 32767);

    constexpr std::uint64_t kBelow4 = 0x40800000ull;
    REQUIRE(kBelow4 == 1082130432ull);
    constexpr std::uint64_t kChunk = 1ull << 20;
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::uint64_t> bad(nt, 0), first(nt, ~0ull), bad_sym(nt, 0), first_sym(nt, ~0ull);
    std::atomic<std::uint64_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t) {
        pool.emplace_back([&, t] {
            std::uint64_t nbad = 0, nfirst = ~0ull, nsym = 0, nfirst_sym = ~0ull;
            for (;;) {
                const std::uint64_t lo = next.fetch_add(kChunk);
                if (lo >= kBelow4) break;
                const std::uint64_t hi = std::min(lo + kChunk, kBelow4);
                std::size_t idx = static_cast<std::size_t>(std::upper_bound(mid.begin(), mid.end(), static_cast<std::uint32_t>(lo)) - mid.begin());
                for (std::uint64_t b = lo; b < hi; ++b) {
                    const std::uint32_t bits = static_cast<std::uint32_t>(b);
                    while (idx < mid.size() && mid[idx] <= bits) ++idx;
                    const std::uint16_t e = f16c_soft_encode(bits);
                    if (e != idx) {
                        if (nbad == 0 || b < nfirst) nfirst = b;
                        ++nbad;
                    }
                    if (f16c_soft_encode(bits | 0x80000000u) != static_cast<std::uint16_t>(e | 0x8000u)) {
                        if (nsym == 0 || b < nfirst_sym) nfirst_sym = b;
                        ++nsym;
                    }
                }
            }
            bad[t] = nbad;
            first[t] = nfirst;
            bad_sym[t] = nsym;
            first_sym[t] = nfirst_sym;
        });
    }
    for (auto& th : pool) th.join();
    std::uint64_t nbad = 0, nfirst = ~0ull, nsym = 0, nfirst_sym = ~0ull;
    for (unsigned t = 0; t < nt; ++t) {
        nbad += bad[t];
        nfirst = std::min(nfirst, first[t]);
        nsym += bad_sym[t];
        nfirst_sym = std::min(nfirst_sym, first_sym[t]);
    }
    CAPTURE(nfirst);
    CAPTURE(nfirst_sym);
    CHECK(nbad == 0);
    CHECK(nsym == 0);

    std::uint64_t sbad = 0, sfirst = ~0ull, ssym = 0, ssat = 0;
    for (std::uint64_t b = 0; b < (1ull << 32); b += 251) {
        const std::uint32_t bits = static_cast<std::uint32_t>(b);
        const std::uint32_t a = bits & 0x7FFFFFFFu;
        const std::uint16_t want = static_cast<std::uint16_t>(
            static_cast<std::uint32_t>(std::upper_bound(mid.begin(), mid.end(), a) - mid.begin()) | ((bits >> 16) & 0x8000u));
        const std::uint16_t got = f16c_soft_encode(bits);
        if (got != want && sbad++ == 0) sfirst = b;
        if (f16c_soft_encode(bits | 0x80000000u) != static_cast<std::uint16_t>(f16c_soft_encode(a) | 0x8000u)) ++ssym;
        if (a >= 0x3FFFF000u && (got & 0x7FFFu) != 0x7FFFu) ++ssat;
    }
    CAPTURE(sfirst);
    CHECK(sbad == 0);
    CHECK(ssym == 0);
    CHECK(ssat == 0);

    for (const std::uint32_t b : {0x40800000u - 1u, 0x40800000u, 0x7F7FFFFFu, 0x7F800000u, 0x7F800001u, 0x7FFFFFFFu}) {
        CAPTURE(b);
        CHECK(f16c_soft_encode(b) == 0x7FFF);
        CHECK(f16c_soft_encode(b | 0x80000000u) == 0xFFFF);
    }
}
