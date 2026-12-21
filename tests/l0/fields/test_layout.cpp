#include <doctest/doctest.h>

#include <array>
#include <cstdint>

#include "model/model.hpp"
#include "sim/core/fields.hpp"

namespace {

namespace md = turbolbm::model;

std::uint64_t by_hand(const std::array<std::uint32_t, 3>& owned, const std::array<bool, 3>& split, std::uint32_t halo, std::uint32_t i, std::uint32_t j, std::uint32_t k) {
    std::array<std::uint64_t, 3> pad{};
    std::array<std::uint64_t, 3> ext{};
    for (int a = 0; a < 3; ++a) {
        pad[a] = split[a] ? halo : 0u;
        ext[a] = owned[a] + 2 * pad[a];
    }
    return (i + pad[0]) + ext[0] * ((j + pad[1]) + ext[1] * (k + pad[2]));
}

}

TEST_CASE("layout: owned_to_padded equals the hand formula and BlockGeometry::owned_index on every cell") {
    struct Case {
        std::array<bool, 3> split;
        std::uint32_t halo;
    };
    const Case cases[] = {{{true, false, false}, 1}, {{false, true, true}, 1}, {{true, true, true}, 1}, {{false, false, false}, 0}, {{true, false, false}, 2}};
    const std::array<std::uint32_t, 3> owned{5, 4, 3};
    for (const Case& c : cases) {
        INFO("split " << c.split[0] << c.split[1] << c.split[2] << " halo " << c.halo);
        md::BlockGeometry g{owned, c.split, c.halo};
        std::uint64_t seen = 0;
        std::uint64_t lowest = ~std::uint64_t{0}, highest = 0;
        for (std::uint32_t k = 0; k < owned[2]; ++k)
            for (std::uint32_t j = 0; j < owned[1]; ++j)
                for (std::uint32_t i = 0; i < owned[0]; ++i) {
                    const std::uint64_t n = turbolbm::sim::owned_to_padded(g, i, j, k);
                    CHECK(n == g.owned_index(i, j, k));
                    CHECK(n == by_hand(owned, c.split, c.halo, i, j, k));
                    lowest = n < lowest ? n : lowest;
                    highest = n > highest ? n : highest;
                    ++seen;
                }
        CHECK(seen == 60);
        CHECK(highest < g.cells_padded());
    }
    md::BlockGeometry g{owned, {true, false, false}, 1};
    CHECK(turbolbm::sim::owned_to_padded(g, 0, 0, 0) == 1);
    CHECK(turbolbm::sim::owned_to_padded(g, 4, 3, 2) == 82);
    md::BlockGeometry g0{owned, {false, false, false}, 0};
    CHECK(turbolbm::sim::owned_to_padded(g0, 4, 3, 2) == 59);
}
