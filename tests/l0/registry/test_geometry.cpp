#include <doctest/doctest.h>

#include <set>

#include "support.hpp"

using namespace turbolbm::model;
using namespace turbolbm_test;

namespace {

const BlockGeometry kUnsplit{{6, 5, 4}, {false, false, false}, 0};
const BlockGeometry kXSplit{{6, 5, 4}, {true, false, false}, 1};
const BlockGeometry kXYSplit{{6, 5, 4}, {true, true, false}, 2};
const BlockGeometry kSplitNoHalo{{6, 5, 4}, {true, true, true}, 0};

using A3 = std::array<std::uint32_t, 3>;

}

TEST_CASE("padded geometry") {
    CHECK(kUnsplit.padded() == A3{6, 5, 4});
    CHECK(kUnsplit.pad() == A3{0, 0, 0});
    CHECK(kUnsplit.cells_padded() == 120);

    CHECK(kXSplit.pad() == A3{1, 0, 0});
    CHECK(kXSplit.padded() == A3{8, 5, 4});
    CHECK(kXSplit.cells_padded() == 160);

    CHECK(kXYSplit.pad() == A3{2, 2, 0});
    CHECK(kXYSplit.padded() == A3{10, 9, 4});
    CHECK(kXYSplit.cells_padded() == 360);

    CHECK(kSplitNoHalo.pad() == A3{0, 0, 0});
    CHECK(kSplitNoHalo.padded() == A3{6, 5, 4});
    CHECK(kSplitNoHalo.cells_padded() == 120);

    const BlockGeometry halo_unsplit{{6, 5, 4}, {false, false, false}, 2};
    CHECK(halo_unsplit.padded() == A3{6, 5, 4});

    SUBCASE("2D block") {
        const BlockGeometry g2{{16, 8, 1}, {true, false, false}, 1};
        CHECK(g2.padded() == A3{18, 8, 1});
        CHECK(g2.cells_padded() == 144);
    }
    SUBCASE("halo above 2 throws InvalidArgument; a block one cell thick along a split axis 2 is legal") {
        const BlockGeometry h2{{6, 5, 4}, {true, false, false}, 2};
        CHECK(h2.padded() == A3{10, 5, 4});
        const BlockGeometry h3{{6, 5, 4}, {true, false, false}, 3};
        CHECK(expect_error_kind([&] { (void)h3.padded(); }) == turbolbm::ErrorKind::InvalidArgument);
        const BlockGeometry h3u{{6, 5, 4}, {false, false, false}, 3};
        CHECK(expect_error_kind([&] { (void)h3u.cells_padded(); }) == turbolbm::ErrorKind::InvalidArgument);
        const BlockGeometry z2d{{16, 8, 1}, {false, false, true}, 1};
        CHECK(z2d.padded() == A3{16, 8, 3});
    }
    SUBCASE("invalid blocks throw InvalidArgument") {
        const BlockGeometry zero{{6, 0, 4}, {false, false, false}, 0};
        CHECK(expect_error_kind([&] { (void)zero.cells_padded(); }) == turbolbm::ErrorKind::InvalidArgument);
        const BlockGeometry huge{{1u << 22, 1u << 22, 1u << 22}, {false, false, false}, 0};
        CHECK(expect_error_kind([&] { (void)huge.cells_padded(); }) == turbolbm::ErrorKind::InvalidArgument);
    }
}

TEST_CASE("index function") {
    CHECK(kUnsplit.owned_index(0, 0, 0) == 0);
    CHECK(kXSplit.owned_index(0, 0, 0) == 1);
    CHECK(kXYSplit.owned_index(0, 0, 0) == 22);
    CHECK(kUnsplit.owned_index(5, 4, 3) == 119);
    CHECK(kXSplit.owned_index(5, 4, 3) == 158);
    CHECK(kXYSplit.owned_index(5, 4, 3) == 337);

    CHECK(kXSplit.index(6, 4, 3) == 158);
    CHECK(kXYSplit.index(7, 6, 3) == 337);
    CHECK(kXYSplit.index(0, 0, 0) == 0);
    CHECK(kXYSplit.index(9, 8, 3) == 359);

    for (const BlockGeometry* g : {&kUnsplit, &kXSplit, &kXYSplit}) {
        const auto np = g->padded();
        const std::uint64_t cells = g->cells_padded();
        std::set<std::uint64_t> seen;
        for (std::uint32_t z = 0; z < np[2]; ++z)
            for (std::uint32_t y = 0; y < np[1]; ++y)
                for (std::uint32_t x = 0; x < np[0]; ++x) {
                    const std::uint64_t n = g->index(x, y, z);
                    CHECK(n < cells);
                    seen.insert(n);
                    CHECK(g->coords(n) == A3{x, y, z});
                }
        CHECK(seen.size() == cells);

        std::set<std::uint64_t> owned;
        for (std::uint32_t z = 0; z < 4; ++z)
            for (std::uint32_t y = 0; y < 5; ++y)
                for (std::uint32_t x = 0; x < 6; ++x) {
                    const auto p = g->pad();
                    CHECK(g->owned_index(x, y, z) == g->index(x + p[0], y + p[1], z + p[2]));
                    owned.insert(g->owned_index(x, y, z));
                }
        CHECK(owned.size() == 120);
    }

    CHECK(kXSplit.slot_address(158, 18) == 3038);
    CHECK(kXSplit.slot_address(158, 0) == 158);
    CHECK(kUnsplit.slot_address(119, 2) == 2 * 120 + 119);

    SUBCASE("coordinates outside the block throw InvalidArgument") {
        CHECK(expect_error_kind([] { (void)kXSplit.index(8, 0, 0); }) == turbolbm::ErrorKind::InvalidArgument);
        CHECK(expect_error_kind([] { (void)kXSplit.index(0, 5, 0); }) == turbolbm::ErrorKind::InvalidArgument);
        CHECK(expect_error_kind([] { (void)kUnsplit.owned_index(6, 0, 0); }) == turbolbm::ErrorKind::InvalidArgument);
        CHECK(expect_error_kind([] { (void)kUnsplit.owned_index(0, 0, 4); }) == turbolbm::ErrorKind::InvalidArgument);
        CHECK(expect_error_kind([] { (void)kUnsplit.coords(120); }) == turbolbm::ErrorKind::InvalidArgument);
    }
}

TEST_CASE("index width") {
    const BlockGeometry big{{65536, 65536, 1}, {false, false, false}, 0};
    CHECK(big.cells_padded() == (1ull << 32));
    CHECK(big.index64());

    const BlockGeometry below{{65535, 65536, 1}, {false, false, false}, 0};
    CHECK(below.cells_padded() == 65535ull * 65536ull);
    CHECK_FALSE(below.index64());

    const BlockGeometry padded{{65534, 65536, 1}, {true, false, false}, 1};
    CHECK(padded.padded() == A3{65536, 65536, 1});
    CHECK(padded.index64());

    const BlockGeometry edge{{65535, 65537, 1}, {false, false, false}, 0};
    CHECK(edge.cells_padded() == (1ull << 32) - 1);
    CHECK_FALSE(edge.index64());

    const BlockGeometry deep{{65536, 65536, 2}, {false, false, false}, 0};
    CHECK(deep.cells_padded() == (1ull << 33));
    CHECK(deep.index(65535, 65535, 1) == (1ull << 33) - 1);
    CHECK(deep.slot_address(deep.index(65535, 65535, 1), 18) == 19ull * (1ull << 33) - 1);
    CHECK(deep.coords((1ull << 33) - 1) == A3{65535, 65535, 1});
    CHECK(expect_error_kind([&] { (void)deep.slot_address(0, 0xFFFFFFFFu); }) == turbolbm::ErrorKind::InvalidArgument);
}
