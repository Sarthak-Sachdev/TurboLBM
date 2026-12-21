#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <span>
#include <thread>
#include <vector>

#include "base/f16.hpp"
#include "model/gen_storage/f16s_soft.hpp"
#include "model/gen_storage/selftest.hpp"

using namespace turbolbm::model;

namespace {

bool nan32(std::uint32_t b) { return (b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u; }
bool nan16(std::uint32_t h) { return (h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0u; }

struct Row {
    std::uint32_t input;
    std::uint16_t stored;
    float decoded;
    bool nan;
};

constexpr float kInf = std::numeric_limits<float>::infinity();

const std::array<Row, 19> kRows{{
    {0x00000000u, 0x0000, 0.0f, false},
    {0x80000000u, 0x8000, -0.0f, false},
    {0x80000001u, 0x8000, -0.0f, false},
    {0x3F800000u, 0x7800, 1.0f, false},
    {0x3EAAAAABu, 0x7155, 0.333251953125f, false},
    {0x3CE38E39u, 0x631C, 0.02777099609375f, false},
    {0xBF333333u, 0xF59A, -0.7001953125f, false},
    {0x3F801000u, 0x7800, 1.0f, false},
    {0x3F803000u, 0x7802, 1.001953125f, false},
    {0x3FFFE000u, 0x7BFF, 1.9990234375f, false},
    {0x3FFFF000u, 0x7C00, kInf, false},
    {0x3FFFEFFFu, 0x7BFF, 1.9990234375f, false},
    {0x40000000u, 0x7C00, kInf, false},
    {0x31000000u, 0x0400, 1.862645149230957e-09f, false},
    {0x2C000000u, 0x0001, 1.8189894035458565e-12f, false},
    {0x2B800000u, 0x0000, 0.0f, false},
    {0x2C400000u, 0x0002, 3.637978807091713e-12f, false},
    {0x2EDBE6FFu, 0x0037, 1.000444171950221e-10f, false},
    {0x7FC00000u, 0x7E00, 0.0f, true},
}};

}

TEST_CASE("software encode on every 32-bit pattern") {
    const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
    constexpr std::uint64_t total = 1ull << 32;
    std::vector<std::uint64_t> bad(nt, 0), first(nt, ~0ull);
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < nt; ++t) {
        pool.emplace_back([&, t] {
            const std::uint64_t lo = total * t / nt, hi = total * (t + 1) / nt;
            std::uint64_t nbad = 0, nfirst = ~0ull;
            for (std::uint64_t b = lo; b < hi; ++b) {
                const std::uint32_t bits = static_cast<std::uint32_t>(b);
                const std::uint16_t s = f16s_soft_encode(bits);
                const bool ok = nan32(bits) ? nan16(s) : s == turbolbm::f16s_encode(std::bit_cast<float>(bits));
                if (!ok) {
                    if (nbad == 0) nfirst = b;
                    ++nbad;
                }
            }
            bad[t] = nbad;
            first[t] = nfirst;
        });
    }
    for (auto& th : pool) th.join();
    std::uint64_t nbad = 0, nfirst = ~0ull;
    for (unsigned t = 0; t < nt; ++t) {
        nbad += bad[t];
        nfirst = std::min(nfirst, first[t]);
    }
    CAPTURE(nfirst);
    CHECK(nbad == 0);
}

TEST_CASE("software decode on every 16-bit pattern") {
    std::uint32_t nbad = 0, first = 0;
    for (std::uint32_t h = 0; h < 65536u; ++h) {
        const std::uint32_t s = f16s_soft_decode(static_cast<std::uint16_t>(h));
        const bool ok = nan16(h) ? nan32(s)
                                 : s == std::bit_cast<std::uint32_t>(turbolbm::f16s_decode(static_cast<std::uint16_t>(h)));
        if (!ok && nbad++ == 0) first = h;
    }
    CAPTURE(first);
    CHECK(nbad == 0);
}

TEST_CASE("software codec reproduces the FP16S vectors") {
    const std::span<const F16sVector> v = f16s_vectors();
    REQUIRE(v.size() == 19);
    for (std::size_t i = 0; i < 19; ++i) {
        CAPTURE(i);
        CHECK(!v[i].name.empty());
        CHECK(v[i].input == kRows[i].input);
        CHECK(v[i].nan == kRows[i].nan);
        if (kRows[i].nan) {
            CHECK(nan16(v[i].stored));
            CHECK(nan16(f16s_soft_encode(kRows[i].input)));
            CHECK(nan32(f16s_soft_decode(v[i].stored)));
        } else {
            const std::uint32_t dec = std::bit_cast<std::uint32_t>(kRows[i].decoded);
            CHECK(v[i].stored == kRows[i].stored);
            CHECK(v[i].decoded == dec);
            CHECK(f16s_soft_encode(kRows[i].input) == kRows[i].stored);
            CHECK(f16s_soft_decode(kRows[i].stored) == dec);
        }
    }
    for (std::size_t i = 0; i < 19; ++i)
        for (std::size_t j = i + 1; j < 19; ++j) CHECK(v[i].name != v[j].name);

    CHECK(f16s_soft_encode(0x3F800000u) == 0x7800);
    CHECK(f16s_soft_encode(0x3F801000u) == 0x7800);
    CHECK(f16s_soft_encode(0x3F803000u) == 0x7802);
    CHECK(f16s_soft_encode(0x3FFFF000u) == 0x7C00);
    CHECK(f16s_soft_encode(0x31000000u) == 0x0400);
    CHECK(f16s_soft_encode(0x2C000000u) == 0x0001);
    CHECK(f16s_soft_encode(0x2B800000u) == 0x0000);
    CHECK(f16s_soft_encode(0x2C400000u) == 0x0002);
    CHECK(nan16(f16s_soft_encode(0x7FC00000u)));
}

TEST_CASE("round trip of the 63488 finite patterns") {
    std::uint32_t finite = 0, bad = 0;
    for (std::uint32_t h = 0; h < 65536u; ++h) {
        if ((h & 0x7C00u) == 0x7C00u) continue;
        ++finite;
        if (f16s_soft_encode(f16s_soft_decode(static_cast<std::uint16_t>(h))) != h) ++bad;
    }
    CHECK(finite == 63488u);
    CHECK(bad == 0u);
}
