#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "../../common/npz.hpp"
#include "model/gen_streaming/addressing.hpp"
#include "model/gen_streaming/slot_tables.hpp"
#include "test_a_support.hpp"

using namespace turbolbm::model;
using namespace turbolbm::test_a;

TEST_CASE("neighbour index equals the oracle") {
    const turbolbm::test::Npz npz(TURBOLBM_SOURCE_DIR "/tests/oracles/streaming_d3q19_index.npz");
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    for (const std::string name : {"h0", "x_h1", "xy_h2"}) {
        INFO("block " << name);
        const auto split = npz.at(name + "_split").as<std::int32_t>();
        const auto halo = npz.at(name + "_h").as<std::int32_t>();
        const auto dims = npz.at(name + "_dims").as<std::int32_t>();
        const auto owned = npz.at(name + "_owned").as<std::int64_t>();
        const auto nb = npz.at(name + "_nb").as<std::int64_t>();
        REQUIRE(split.size() == 3);
        REQUIRE(halo.size() == 1);
        REQUIRE(dims.size() == 3);
        REQUIRE(nb.size() == 19 * owned.size());

        const BlockGeometry g = block({6, 5, 4}, {split[0] != 0, split[1] != 0, split[2] != 0}, static_cast<std::uint32_t>(halo[0]));
        const auto padded = g.padded();
        for (int a = 0; a < 3; ++a) CHECK(static_cast<std::int32_t>(padded[a]) == dims[a]);

        std::vector<std::int64_t> mine;
        for (std::uint32_t z = 0; z < 4; ++z)
            for (std::uint32_t y = 0; y < 5; ++y)
                for (std::uint32_t x = 0; x < 6; ++x) mine.push_back(static_cast<std::int64_t>(g.owned_index(x, y, z)));
        std::sort(mine.begin(), mine.end());
        CHECK(mine == owned);

        int mismatches = 0;
        const std::size_t m = owned.size();
        for (int k = 0; k < 19; ++k)
            for (std::size_t j = 0; j < m; ++j)
                if (static_cast<std::int64_t>(neighbour_index(g, lat, static_cast<std::uint64_t>(owned[j]), k)) != nb[k * m + j]) ++mismatches;
        CHECK(mismatches == 0);
    }
}

TEST_CASE("neighbour index: a step outside the padding of a split axis throws InvalidArgument") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const BlockGeometry g = block({6, 5, 4}, {true, false, false}, 1);
    const std::uint64_t n = g.index(7, 0, 0);
    CHECK(throws_kind([&] { (void)neighbour_index(g, lat, n, 1); }, turbolbm::ErrorKind::InvalidArgument));
    CHECK(throws_kind([&] { (void)neighbour_index(g, lat, g.index(0, 0, 0), 2); }, turbolbm::ErrorKind::InvalidArgument));
    CHECK(neighbour_index(g, lat, n, 4) == g.index(7, 4, 0));
    CHECK(neighbour_index(g, lat, n, 5) == g.index(7, 0, 1));
    CHECK(neighbour_index(g, lat, n, 0) == n);
}

TEST_CASE("64-bit addresses: a 2^33-cell block, nothing allocated") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const BlockGeometry g = block({65536, 65536, 2});
    REQUIRE(g.index64());
    const std::uint64_t n = g.index(65535, 65535, 1);
    CHECK(n == (std::uint64_t{1} << 33) - 1);
    CHECK(neighbour_index(g, lat, n, 17) == 65535);
    CHECK(load_address(g, lat, n, 18, 1) == 154618888191ull);
}

TEST_CASE("refile addresses: slot copies of the four wall-like changes") {
    const BlockGeometry g = block({6, 5, 4});
    const std::uint64_t m = 7;
    const auto expect = [&](RefileChange c, unsigned parity, std::uint64_t src, std::uint64_t dst) {
        const SlotCopy r = refile_addresses(g, m, 1, parity, c);
        CHECK(r.src == src);
        CHECK(r.dst == dst);
    };
    expect(RefileChange::plus_end_to_wall, 1, 247, 127);
    expect(RefileChange::minus_end_from_wall, 1, 247, 127);
    expect(RefileChange::plus_end_from_wall, 1, 127, 247);
    expect(RefileChange::minus_end_to_wall, 1, 127, 247);
    expect(RefileChange::plus_end_to_wall, 0, 127, 247);
    expect(RefileChange::minus_end_from_wall, 0, 127, 247);
    expect(RefileChange::plus_end_from_wall, 0, 247, 127);
    expect(RefileChange::minus_end_to_wall, 0, 247, 127);

    CHECK(throws_kind([&] { (void)refile_addresses(g, m, 2, 1, RefileChange::plus_end_to_wall); }, turbolbm::ErrorKind::InvalidArgument));
    CHECK(throws_kind([&] { (void)refile_addresses(g, m, 0, 1, RefileChange::plus_end_to_wall); }, turbolbm::ErrorKind::InvalidArgument));
}
