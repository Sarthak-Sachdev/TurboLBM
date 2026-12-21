#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "../../common/geometry.hpp"

using namespace turbolbm_geom;

namespace {

std::size_t count(const std::vector<std::uint8_t>& m) { return static_cast<std::size_t>(std::count(m.begin(), m.end(), std::uint8_t{1})); }

std::size_t strict_count(std::uint32_t L, std::uint32_t R) {
    const std::int64_t rr = 4 * static_cast<std::int64_t>(R) * R;
    std::size_t n = 0;
    for (std::uint32_t z = 0; z < L; ++z)
        for (std::uint32_t y = 0; y < L; ++y)
            for (std::uint32_t x = 0; x < L; ++x) {
                const std::int64_t dx = 2 * static_cast<std::int64_t>(x) - static_cast<std::int64_t>(L) + 1;
                const std::int64_t dy = 2 * static_cast<std::int64_t>(y) - static_cast<std::int64_t>(L) + 1;
                const std::int64_t dz = 2 * static_cast<std::int64_t>(z) - static_cast<std::int64_t>(L) + 1;
                if (dx * dx + dy * dy + dz * dz < rr) ++n;
            }
    return n;
}

}

TEST_CASE("geometry helpers") {
    SUBCASE("channel_2d") {
        const std::uint32_t R = 3, nx = 4;
        const Box b{nx, 2 * R + 2, 1};
        const auto m = channel_2d(R, nx);
        REQUIRE(m.size() == 32);
        CHECK(count(m) == 8);
        for (std::uint32_t y = 0; y < b.ny; ++y)
            for (std::uint32_t x = 0; x < nx; ++x) CHECK((m[index(b, x, y, 0)] == 1) == (y == 0 || y == 7));
    }

    SUBCASE("pipe_3d") {
        struct Case { std::uint32_t R; std::size_t fluid; };
        for (const Case c : {Case{2, 12}, Case{3, 32}, Case{15, 716}, Case{63, 12492}}) {
            const std::uint32_t n = 2 * c.R + 2;
            const Box b{2, n, n};
            const auto m = pipe_3d(c.R, 2);
            REQUIRE(m.size() == b.cells());
            CHECK_MESSAGE(b.cells() - count(m) == 2 * c.fluid, "R = " << c.R);
            for (std::uint32_t z = 0; z < n; ++z)
                for (std::uint32_t y = 0; y < n; ++y)
                    for (std::uint32_t x = 0; x < 2; ++x) {
                        if (y == 0 || z == 0 || y == n - 1 || z == n - 1) CHECK(m[index(b, x, y, z)] == 1);
                        CHECK(m[index(b, x, y, z)] == m[index(b, 0, y, z)]);
                    }
        }
    }

    SUBCASE("sphere") {
        CHECK(count(sphere(16, 4)) == 280);
        CHECK(count(sphere(32, 8)) == 2176);
        CHECK(count(sphere(64, 8)) == 2176);

        CHECK(strict_count(16, 4) == 280);
        CHECK(strict_count(32, 8) == 2176);
        CHECK(strict_count(64, 8) == 2176);

        const std::uint32_t L = 16;
        const Box b{L, L, L};
        const auto m = sphere(L, 4);
        for (std::uint32_t z = 0; z < L; ++z)
            for (std::uint32_t y = 0; y < L; ++y)
                for (std::uint32_t x = 0; x < L; ++x) {
                    const auto v = m[index(b, x, y, z)];
                    CHECK(m[index(b, L - 1 - x, y, z)] == v);
                    CHECK(m[index(b, y, x, z)] == v);
                    CHECK(m[index(b, z, y, x)] == v);
                    CHECK(m[index(b, x, z, y)] == v);
                }
    }

    SUBCASE("box_faces") {
        CHECK(count(box_faces({32, 32, 32})) == 5768);
        CHECK(count(box_faces({16, 16, 16})) == 1352);
        CHECK(count(box_faces({8, 6, 1})) == 8 * 6 - 6 * 4);
    }

    SUBCASE("walled_box") {
        const Box b{64, 64, 1};
        const auto m = walled_box(b, 0);
        CHECK(count(m) == 2 * 64);
        for (std::uint32_t y = 0; y < 64; ++y)
            for (std::uint32_t x = 0; x < 64; ++x) CHECK((m[index(b, x, y, 0)] == 1) == (y == 0 || y == 63));
        const Box c{8, 6, 4};
        const auto w = walled_box(c, 0);
        for (std::uint32_t z = 0; z < 4; ++z)
            for (std::uint32_t y = 0; y < 6; ++y)
                for (std::uint32_t x = 0; x < 8; ++x) CHECK((w[index(c, x, y, z)] == 1) == (y == 0 || y == 5 || z == 0 || z == 3));
    }

    SUBCASE("add_random_walls") {
        const Box b{32, 32, 32};
        const auto base = walled_box(b, 0);
        const std::size_t inner = b.cells() - count(base);
        auto a = base, a2 = base, d = base;
        std::mt19937 g1(20261117u), g2(20261117u), g3(20261118u);
        add_random_walls(a, b, 0.05, g1);
        add_random_walls(a2, b, 0.05, g2);
        add_random_walls(d, b, 0.05, g3);
        CHECK(count(a) - count(base) == static_cast<std::size_t>(std::llround(0.05 * static_cast<double>(inner))));
        CHECK(a == a2);

        std::vector<std::uint8_t> ref(b.cells(), 0);
        std::vector<std::size_t> inner_cells;
        for (std::uint32_t z = 0; z < 32; ++z)
            for (std::uint32_t y = 0; y < 32; ++y)
                for (std::uint32_t x = 0; x < 32; ++x) {
                    const std::size_t i = index(b, x, y, z);
                    if (y == 0 || y == 31 || z == 0 || z == 31) ref[i] = 1;
                    else inner_cells.push_back(i);
                }
        std::mt19937 gr(20261117u);
        const std::size_t kk = static_cast<std::size_t>(std::llround(0.05 * static_cast<double>(inner_cells.size())));
        turbolbm_draws::shuffle(gr, inner_cells);
        for (std::size_t i = 0; i < kk; ++i) ref[inner_cells[i]] = 1;
        CHECK(a == ref);
        CHECK(a != d);
        for (std::size_t i = 0; i < base.size(); ++i)
            if (base[i] == 1) CHECK(a[i] == 1);
    }
}
