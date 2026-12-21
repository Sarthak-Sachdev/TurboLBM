#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <vector>

#include "../../common/npz.hpp"
#include "model/gen_streaming/addressing.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"
#include "model/gen_streaming/slot_tables.hpp"
#include "test_a_support.hpp"

using namespace turbolbm::model;
using namespace turbolbm::test_a;

TEST_CASE("slot tables equal the oracle") {
    const turbolbm::test::Npz npz(TURBOLBM_SOURCE_DIR "/tests/oracles/streaming_d3q19_tables.npz");
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const SlotTables t = slot_tables(lat);
    REQUIRE(t.q == 19);

    const auto c = npz.at("c").as<std::int32_t>();
    const auto opp = npz.at("opp").as<std::int32_t>();
    const auto load_dir = npz.at("load_dir").as<std::int32_t>();
    const auto load_slot = npz.at("load_slot").as<std::int32_t>();
    const auto store_dir = npz.at("store_dir").as<std::int32_t>();
    const auto store_slot = npz.at("store_slot").as<std::int32_t>();
    const auto redir_slot = npz.at("redir_slot").as<std::int32_t>();
    const auto redir_test = npz.at("redir_test").as<std::int32_t>();
    REQUIRE(c.size() == 19 * 3);
    REQUIRE(opp.size() == 19);
    REQUIRE(load_dir.size() == 2 * 19);
    REQUIRE(redir_test.size() == 19);

    for (int k = 0; k < 19; ++k) {
        for (int a = 0; a < 3; ++a) CHECK(lat.c[k][a] == c[3 * k + a]);
        CHECK(opposite(k) == opp[k]);
        CHECK(t.redirect_test[k] == redir_test[k]);
    }
    for (int p = 0; p < 2; ++p) {
        REQUIRE(t.load[p].size() == 19);
        REQUIRE(t.store[p].size() == 19);
        REQUIRE(t.redirect_slot[p].size() == 19);
        for (int k = 0; k < 19; ++k) {
            const int i = p * 19 + k;
            INFO("parity " << p << " direction " << k);
            CHECK(t.load[p][k].dir == load_dir[i]);
            CHECK(t.load[p][k].slot == load_slot[i]);
            CHECK(t.store[p][k].dir == store_dir[i]);
            CHECK(t.store[p][k].slot == store_slot[i]);
            CHECK(t.redirect_slot[p][k] == redir_slot[i]);
        }
    }
}

TEST_CASE("s_p is the slot index line 129") {
    for (int i = 1; i < 19; i += 2) {
        CHECK(s_p(i, 1) == i);
        CHECK(s_p(i + 1, 1) == i + 1);
        CHECK(s_p(i, 0) == i + 1);
        CHECK(s_p(i + 1, 0) == i);
    }
    CHECK(s_p(0, 0) == 0);
    CHECK(s_p(0, 1) == 0);
}

TEST_CASE("store_target: regular entry unless a wall-like target in one_step; k = 0 never redirects") {
    const SlotTables t = slot_tables(turbolbm::lattice("d3q19"));
    for (unsigned p = 0; p < 2; ++p) {
        for (int k = 0; k < 19; ++k) {
            const SlotRef reg = t.store[p][k];
            for (const WallMode mode : {WallMode::one_step, WallMode::implicit}) {
                const SlotRef plain = store_target(t, mode, p, k, false);
                CHECK(plain.dir == reg.dir);
                CHECK(plain.slot == reg.slot);
            }
            const SlotRef imp = store_target(t, WallMode::implicit, p, k, true);
            CHECK(imp.dir == reg.dir);
            CHECK(imp.slot == reg.slot);
            const SlotRef red = store_target(t, WallMode::one_step, p, k, true);
            if (k == 0) {
                CHECK(red.dir == reg.dir);
                CHECK(red.slot == reg.slot);
            } else {
                CHECK(red.dir == reg.dir);
                CHECK(red.slot == t.redirect_slot[p][k]);
                CHECK(red.slot != reg.slot);
            }
        }
    }
}

TEST_CASE("slot_tables rejects a lattice that fails the pairing check") {
    std::array<V3, 19> c{};
    for (int k = 0; k < 19; ++k) c[k] = kD3Q27[k];
    std::swap(c[2], c[3]);
    const auto bad = make_lattice("d3q19_swapped", 3, c);
    CHECK(throws_kind([&] { (void)slot_tables(bad); }, turbolbm::ErrorKind::Configuration));
}

namespace {

BlockGeometry periodic_block(const turbolbm::Lattice& lat) {
    return block({4, 3, lat.dim == 2 ? 1u : 3u});
}

}

TEST_CASE("slot sets partition: load addresses are a permutation of the buffer") {
    for (const turbolbm::Lattice& lat : six_lattices()) {
        const BlockGeometry g = periodic_block(lat);
        const std::uint64_t N = g.cells_padded();
        const std::uint64_t total = static_cast<std::uint64_t>(lat.q) * N;
        for (unsigned p = 0; p < 2; ++p) {
            std::vector<unsigned char> seen(total, 0);
            bool in_range = true;
            for (std::uint64_t n = 0; n < N; ++n)
                for (int k = 0; k < lat.q; ++k) {
                    const std::uint64_t a = load_address(g, lat, n, k, p);
                    if (a >= total) { in_range = false; continue; }
                    ++seen[a];
                }
            INFO(lat.name << " parity " << p);
            CHECK(in_range);
            CHECK(std::all_of(seen.begin(), seen.end(), [](unsigned char s) { return s == 1; }));
        }
    }
}

TEST_CASE("slot sets partition: the regular store addresses equal the load addresses per cell") {
    for (const turbolbm::Lattice& lat : six_lattices()) {
        const BlockGeometry g = periodic_block(lat);
        const std::uint64_t N = g.cells_padded();
        for (const WallMode mode : {WallMode::one_step, WallMode::implicit})
            for (unsigned p = 0; p < 2; ++p) {
                int mismatching_cells = 0;
                for (std::uint64_t n = 0; n < N; ++n) {
                    std::set<std::uint64_t> loads, stores;
                    for (int k = 0; k < lat.q; ++k) {
                        loads.insert(load_address(g, lat, n, k, p));
                        stores.insert(store_address(g, lat, mode, n, k, p, false));
                    }
                    if (loads != stores || loads.size() != static_cast<std::size_t>(lat.q)) ++mismatching_cells;
                }
                INFO(lat.name << " parity " << p);
                CHECK(mismatching_cells == 0);
            }
    }
}

TEST_CASE("slot sets partition: a store at parity p is the load of the target cell at parity 1 - p") {
    for (const turbolbm::Lattice& lat : six_lattices()) {
        const BlockGeometry g = periodic_block(lat);
        const std::uint64_t N = g.cells_padded();
        for (unsigned p = 0; p < 2; ++p) {
            int bad = 0;
            for (std::uint64_t n = 0; n < N; ++n)
                for (int k = 0; k < lat.q; ++k) {
                    const std::uint64_t target = neighbour_index(g, lat, n, k);
                    if (store_address(g, lat, WallMode::implicit, n, k, p, false) != load_address(g, lat, target, k, 1 - p)) ++bad;
                    if (store_address(g, lat, WallMode::one_step, n, k, p, false) != load_address(g, lat, target, k, 1 - p)) ++bad;
                }
            INFO(lat.name << " parity " << p);
            CHECK(bad == 0);
        }
    }
}

TEST_CASE("slot sets partition: one_step redirection stores the reflected population at the own cell's next load") {
    for (const turbolbm::Lattice& lat : six_lattices()) {
        const BlockGeometry g = periodic_block(lat);
        const std::uint64_t N = g.cells_padded();
        for (unsigned p = 0; p < 2; ++p) {
            int bad = 0, redirected_differs = 0;
            for (std::uint64_t n = 0; n < N; ++n)
                for (int k = 1; k < lat.q; ++k) {
                    const std::uint64_t red = store_address(g, lat, WallMode::one_step, n, k, p, true);
                    if (red != load_address(g, lat, n, opposite(k), 1 - p)) ++bad;
                    if (red != store_address(g, lat, WallMode::one_step, n, k, p, false)) ++redirected_differs;
                    if (store_address(g, lat, WallMode::implicit, n, k, p, true) != store_address(g, lat, WallMode::implicit, n, k, p, false)) ++bad;
                }
            INFO(lat.name << " parity " << p);
            CHECK(bad == 0);
            CHECK(redirected_differs == static_cast<int>(N) * (lat.q - 1));
        }
    }
}

TEST_CASE("outgoing_address is the store rule at parity 1 - p") {
    for (const turbolbm::Lattice& lat : six_lattices()) {
        const BlockGeometry g = periodic_block(lat);
        const std::uint64_t N = g.cells_padded();
        for (const WallMode mode : {WallMode::one_step, WallMode::implicit})
            for (unsigned p = 0; p < 2; ++p) {
                int bad = 0;
                for (std::uint64_t n = 0; n < N; ++n)
                    for (int k = 0; k < lat.q; ++k)
                        for (const bool wall : {false, true})
                            if (outgoing_address(g, lat, mode, n, k, p, wall) != store_address(g, lat, mode, n, k, 1 - p, wall)) ++bad;
                INFO(lat.name << " parity " << p);
                CHECK(bad == 0);
            }
    }
}
