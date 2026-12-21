#include <doctest/doctest.h>

#include "model/gen_streaming/addressing.hpp"
#include "model/gen_streaming/slot_tables.hpp"
#include "test_a_support.hpp"

using namespace turbolbm::model;
using namespace turbolbm::test_a;
using turbolbm::ErrorKind;

TEST_CASE("address functions reject bad parity, direction and cell index") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const BlockGeometry g = block({4, 3, 3});
    const SlotTables t = slot_tables(lat);
    const std::uint64_t N = g.cells_padded();
    const auto bad = ErrorKind::InvalidArgument;
    CHECK(throws_kind([&] { (void)store_target(t, WallMode::one_step, 2, 1, true); }, bad));
    CHECK(throws_kind([&] { (void)store_target(t, WallMode::one_step, 0, 19, true); }, bad));
    CHECK(throws_kind([&] { (void)store_target(t, WallMode::one_step, 0, -1, true); }, bad));
    CHECK(throws_kind([&] { (void)load_address(g, lat, 0, 1, 2); }, bad));
    CHECK(throws_kind([&] { (void)load_address(g, lat, 0, 19, 0); }, bad));
    CHECK(throws_kind([&] { (void)load_address(g, lat, 0, -1, 0); }, bad));
    CHECK(throws_kind([&] { (void)load_address(g, lat, N, 1, 0); }, bad));
    CHECK(throws_kind([&] { (void)load_address(g, lat, N, 0, 0); }, bad));
    CHECK(throws_kind([&] { (void)store_address(g, lat, WallMode::one_step, N, 0, 0, false); }, bad));
    CHECK(throws_kind([&] { (void)store_address(g, lat, WallMode::one_step, 0, 1, 3, false); }, bad));
    CHECK(throws_kind([&] { (void)store_address(g, lat, WallMode::implicit, 0, 19, 0, false); }, bad));
    CHECK(throws_kind([&] { (void)outgoing_address(g, lat, WallMode::one_step, N, 0, 0, false); }, bad));
    CHECK(throws_kind([&] { (void)outgoing_address(g, lat, WallMode::one_step, 0, 1, 2, false); }, bad));
    CHECK(throws_kind([&] { (void)outgoing_address(g, lat, WallMode::one_step, 0, 19, 1, false); }, bad));
    CHECK(throws_kind([&] { (void)load_address(g, lat, t, N, 0, 0); }, bad));
    CHECK(throws_kind([&] { (void)store_address(g, lat, t, WallMode::one_step, 0, 1, 2, false); }, bad));
    CHECK(throws_kind([&] { (void)outgoing_address(g, lat, t, WallMode::one_step, 0, 19, 0, false); }, bad));
    CHECK(throws_kind([&] { (void)refile_addresses(g, N, 1, 0, RefileChange::plus_end_to_wall); }, bad));
    CHECK(throws_kind([&] { (void)refile_addresses(g, 0, 1, 2, RefileChange::plus_end_to_wall); }, bad));
    CHECK_NOTHROW((void)load_address(g, lat, N - 1, 18, 1));
}

TEST_CASE("the overloads with prebuilt tables agree with the plain ones") {
    for (const turbolbm::Lattice& lat : six_lattices()) {
        const BlockGeometry g = block({4, 3, lat.dim == 2 ? 1u : 3u});
        const SlotTables t = slot_tables(lat);
        const std::uint64_t N = g.cells_padded();
        int bad = 0;
        for (unsigned p = 0; p < 2; ++p)
            for (std::uint64_t n = 0; n < N; ++n)
                for (int k = 0; k < lat.q; ++k) {
                    if (load_address(g, lat, n, k, p) != load_address(g, lat, t, n, k, p)) ++bad;
                    for (const WallMode mode : {WallMode::one_step, WallMode::implicit})
                        for (const bool w : {false, true}) {
                            if (store_address(g, lat, mode, n, k, p, w) != store_address(g, lat, t, mode, n, k, p, w)) ++bad;
                            if (outgoing_address(g, lat, mode, n, k, p, w) != outgoing_address(g, lat, t, mode, n, k, p, w)) ++bad;
                        }
                }
        CHECK(bad == 0);
    }
}

TEST_CASE("split axis with halo width 0: no wrap, edge neighbours throw") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const BlockGeometry g = block({4, 3, 2}, {true, false, false}, 0);
    CHECK(g.padded()[0] == 4);
    const std::uint64_t n_mid = g.index(1, 1, 1);
    CHECK(neighbour_index(g, lat, n_mid, 1) == g.index(2, 1, 1));
    CHECK(neighbour_index(g, lat, n_mid, 2) == g.index(0, 1, 1));
    CHECK(throws_kind([&] { (void)neighbour_index(g, lat, g.index(3, 1, 1), 1); }, ErrorKind::InvalidArgument));
    CHECK(throws_kind([&] { (void)neighbour_index(g, lat, g.index(0, 1, 1), 2); }, ErrorKind::InvalidArgument));
    CHECK(neighbour_index(g, lat, g.index(3, 2, 1), 3) == g.index(3, 0, 1));
}
