#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "domain/partition.hpp"
#include "domain/scatter.hpp"
#include "support_m21.hpp"

using namespace turbolbm::domain;
using m21::U3;

namespace {

std::vector<std::byte> random_bytes(std::size_t n, std::uint64_t seed) {
    std::vector<std::byte> v(n);
    std::uint64_t s = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (auto& b : v) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        b = static_cast<std::byte>(s >> 56);
    }
    return v;
}

std::uint64_t glin(const U3& g, const U3& c) { return c[0] + std::uint64_t(g[0]) * (c[1] + std::uint64_t(g[1]) * c[2]); }

std::uint64_t check_case(const PartitionSpec& spec, std::uint32_t eb, std::uint32_t comps, std::uint64_t seed) {
    const Partition p(spec);
    const m21::Oracle orc(spec);
    const auto& g = spec.global;
    const std::uint64_t N = std::uint64_t(g[0]) * g[1] * g[2];
    const auto global = random_bytes(std::size_t(N) * comps * eb, seed);
    std::vector<std::byte> beyond(eb);
    for (std::uint32_t k = 0; k < eb; ++k) beyond[k] = static_cast<std::byte>(0xE1 + k);
    std::vector<std::byte> back(global.size(), std::byte{0xAA});
    std::uint64_t n_beyond = 0;
    for (const Block& b : p.blocks()) {
        CAPTURE(b.index);
        const std::uint64_t Np = orc.cells(b.index);
        const auto local = scatter(p, b.index, global, eb, comps, beyond);
        REQUIRE(local.size() == std::size_t(Np) * comps * eb);
        for (std::uint64_t n = 0; n < Np; ++n) {
            const auto gc = orc.global_cell(b.index, n);
            for (std::uint32_t c = 0; c < comps; ++c) {
                const std::byte* got = local.data() + (std::size_t(c) * Np + n) * eb;
                const std::byte* want = gc ? global.data() + (std::size_t(c) * N + glin(g, *gc)) * eb : beyond.data();
                if (std::memcmp(got, want, eb) != 0) {
                    FAIL("block " << b.index << " cell " << n << " component " << c << " differs from the oracle");
                }
            }
            if (!gc) ++n_beyond;
        }
        gather(p, b.index, local, back, eb, comps);
    }
    CHECK(back == global);
    return n_beyond;
}

}

TEST_CASE("scatter and gather") {
    using V = std::vector<std::uint32_t>;
    const V none;
    SUBCASE("periodic, 3 x 2 x 2 blocks, element sizes 1, 2, 4 and components 1, 3, halo 1 and 2") {
        std::uint64_t seed = 1;
        for (std::uint32_t h : {1u, 2u}) {
            const auto spec = m21::make_spec({13, 9, 7}, {V{4, 9}, V{5}, V{3}}, {true, true, true}, h);
            for (std::uint32_t eb : {1u, 2u, 4u}) {
                for (std::uint32_t comps : {1u, 3u}) {
                    CAPTURE(h);
                    CAPTURE(eb);
                    CAPTURE(comps);
                    CHECK(check_case(spec, eb, comps, seed++) == 0);
                }
            }
        }
    }
    SUBCASE("a cell-centred value in each ghost cell: corner ghost of block 0 holds the far corner (periodic wrap on all three axes)") {
        const auto spec = m21::make_spec({6, 5, 4}, {V{3}, V{2}, V{2}});
        const Partition p(spec);
        std::vector<std::uint32_t> gl(6 * 5 * 4);
        for (std::uint32_t z = 0; z < 4; ++z)
            for (std::uint32_t y = 0; y < 5; ++y)
                for (std::uint32_t x = 0; x < 6; ++x) gl[x + 6 * (y + 5 * z)] = x + 10 * y + 100 * z + 1000;
        std::vector<std::byte> gb(gl.size() * 4);
        std::memcpy(gb.data(), gl.data(), gb.size());
        const std::vector<std::byte> beyond(4, std::byte{0});
        const auto loc = scatter(p, 0, gb, 4, 1, beyond);
        REQUIRE(loc.size() == std::size_t(5 * 4 * 4) * 4);
        auto at = [&](std::uint32_t xp, std::uint32_t yp, std::uint32_t zp) {
            std::uint32_t v;
            std::memcpy(&v, loc.data() + std::size_t(xp + 5 * (yp + 4 * zp)) * 4, 4);
            return v;
        };
        CHECK(at(0, 0, 0) == 5 + 40 + 300 + 1000);
        CHECK(at(4, 3, 3) == 3 + 20 + 200 + 1000);
        CHECK(at(0, 3, 3) == 5 + 20 + 200 + 1000);
        CHECK(at(1, 1, 1) == 1000);
        CHECK(at(3, 2, 2) == 2 + 10 + 100 + 1000);
    }
    SUBCASE("x non-periodic: ghost cells beyond the outer faces equal `beyond` in every component, the others are copied") {
        const auto spec = m21::make_spec({8, 6, 4}, {V{3}, V{3}, none}, {false, true, true});
        std::uint64_t seed = 100;
        for (std::uint32_t eb : {1u, 2u, 4u}) {
            for (std::uint32_t comps : {1u, 3u}) {
                CAPTURE(eb);
                CAPTURE(comps);
                CHECK(check_case(spec, eb, comps, seed++) == 4 * 20);
            }
        }
    }
    SUBCASE("all axes non-periodic, halo 2: edges and corners beyond the faces") {
        const auto spec = m21::make_spec({6, 6, 6}, {V{3}, V{3}, V{3}}, {false, false, false}, 2);
        CHECK(check_case(spec, 2, 3, 7) == 8 * 218);
    }
    SUBCASE("unsplit non-periodic axis: no padding there, the axis wraps by index arithmetic, nothing is beyond") {
        const auto spec = m21::make_spec({9, 5, 1}, {V{4}, none, none}, {true, false, false});
        CHECK(check_case(spec, 4, 1, 55) == 0);
    }
    SUBCASE("a single block: scatter is the identity and gather copies it back") {
        const auto spec = m21::make_spec({5, 4, 3}, {});
        CHECK(check_case(spec, 4, 3, 77) == 0);
        const Partition p(spec);
        const auto global = random_bytes(5 * 4 * 3 * 3 * 4, 9);
        const std::vector<std::byte> beyond(4, std::byte{0});
        CHECK(scatter(p, 0, global, 4, 3, beyond) == global);
    }
    SUBCASE("gather writes only the owned cells of its block") {
        const auto spec = m21::make_spec({8, 6, 4}, {V{3}, none, none});
        const Partition p(spec);
        const std::uint32_t eb = 2, comps = 2;
        const std::uint64_t N = 8 * 6 * 4;
        const Block& b = p.blocks()[1];
        const std::uint64_t Np = b.cells_padded();
        std::vector<std::byte> local(std::size_t(Np) * comps * eb, std::byte{0x5C});
        std::vector<std::byte> global(std::size_t(N) * comps * eb, std::byte{0x11});
        gather(p, 1, local, global, eb, comps);
        for (std::uint32_t z = 0; z < 4; ++z)
            for (std::uint32_t y = 0; y < 6; ++y)
                for (std::uint32_t x = 0; x < 8; ++x)
                    for (std::uint32_t c = 0; c < comps; ++c) {
                        const std::size_t off = (std::size_t(c) * N + x + 8 * (y + 6 * z)) * eb;
                        const std::byte want = x >= 3 ? std::byte{0x5C} : std::byte{0x11};
                        REQUIRE((global[off] == want && global[off + 1] == want));
                    }
    }
    SUBCASE("sizes are checked by gather") {
        const auto spec = m21::make_spec({8, 6, 4}, {V{3}, none, none});
        const Partition p(spec);
        const Block& b = p.blocks()[0];
        std::vector<std::byte> global(8 * 6 * 4 * 4);
        std::vector<std::byte> local(std::size_t(b.cells_padded()) * 4);
        CHECK_NOTHROW(gather(p, 0, local, global, 4, 1));
        std::vector<std::byte> short_global(global.size() - 4), long_local(local.size() + 4), short_local(local.size() - 4);
        std::string msg;
        using turbolbm::ErrorKind;
        CHECK(m21::throws_kind([&] { gather(p, 0, local, short_global, 4, 1); }, ErrorKind::InvalidArgument, msg));
        CHECK(m21::throws_kind([&] { gather(p, 0, long_local, global, 4, 1); }, ErrorKind::InvalidArgument, msg));
        CHECK(m21::throws_kind([&] { gather(p, 0, short_local, global, 4, 1); }, ErrorKind::InvalidArgument, msg));
        CHECK(m21::throws_kind([&] { gather(p, 0, local, global, 4, 3); }, ErrorKind::InvalidArgument, msg));
    }
    SUBCASE("sizes are checked by scatter") {
        const auto spec = m21::make_spec({8, 6, 4}, {V{3}, none, none});
        const Partition p(spec);
        using turbolbm::ErrorKind;
        std::string msg;
        const std::vector<std::byte> global(8 * 6 * 4 * 4), beyond(4);
        CHECK_NOTHROW((void)scatter(p, 0, global, 4, 1, beyond));
        const std::vector<std::byte> short_global(global.size() - 4), long_global(global.size() + 4), short_beyond(3), long_beyond(5);
        CHECK(m21::throws_kind([&] { (void)scatter(p, 0, short_global, 4, 1, beyond); }, ErrorKind::InvalidArgument, msg));
        CHECK(m21::throws_kind([&] { (void)scatter(p, 0, long_global, 4, 1, beyond); }, ErrorKind::InvalidArgument, msg));
        CHECK(m21::throws_kind([&] { (void)scatter(p, 0, global, 4, 1, short_beyond); }, ErrorKind::InvalidArgument, msg));
        CHECK(m21::throws_kind([&] { (void)scatter(p, 0, global, 4, 1, long_beyond); }, ErrorKind::InvalidArgument, msg));
        CHECK(m21::throws_kind([&] { (void)scatter(p, 0, global, 4, 2, beyond); }, ErrorKind::InvalidArgument, msg));
    }
}
