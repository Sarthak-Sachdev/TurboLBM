#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "../../common/npz.hpp"
#include "model/gen_streaming/addressing.hpp"
#include "model/gen_streaming/lattice_pairs.hpp"
#include "model/gen_streaming/slot_tables.hpp"
#include "test_m14b_support.hpp"

using namespace turbolbm::model;
using namespace turbolbm_test_m14b;

TEST_CASE("slot tables equal the oracle, every lattice") {
    for (const LatInfo& L : kLattices) {
        INFO("lattice " << std::string(L.name));
        const turbolbm::test::Npz npz(oracle_path(L));
        const turbolbm::Lattice& lat = turbolbm::lattice(L.name);
        REQUIRE(lat.q == L.q);
        const SlotTables t = slot_tables(lat);
        REQUIRE(t.q == L.q);
        const std::size_t q = static_cast<std::size_t>(L.q);

        const auto c = npz.at("tables__c").as<std::int32_t>();
        const auto opp = npz.at("tables__opp").as<std::int32_t>();
        const auto load_dir = npz.at("tables__load_dir").as<std::int32_t>();
        const auto load_slot = npz.at("tables__load_slot").as<std::int32_t>();
        const auto store_dir = npz.at("tables__store_dir").as<std::int32_t>();
        const auto store_slot = npz.at("tables__store_slot").as<std::int32_t>();
        const auto redir_slot = npz.at("tables__redir_slot").as<std::int32_t>();
        const auto redir_test = npz.at("tables__redir_test").as<std::int32_t>();
        const auto w_num = npz.at("tables__w_num").as<std::int64_t>();
        const auto w_den = npz.at("tables__w_den").as<std::int64_t>();
        REQUIRE(c.size() == q * 3);
        REQUIRE(opp.size() == q);
        REQUIRE(load_dir.size() == 2 * q);
        REQUIRE(load_slot.size() == 2 * q);
        REQUIRE(store_dir.size() == 2 * q);
        REQUIRE(store_slot.size() == 2 * q);
        REQUIRE(redir_slot.size() == 2 * q);
        REQUIRE(redir_test.size() == q);
        REQUIRE(w_num.size() == q);
        REQUIRE(w_den.size() == q);
        REQUIRE(lat.c.size() == q);
        REQUIRE(lat.w.size() == q);

        for (std::size_t k = 0; k < q; ++k) {
            INFO("direction " << k);
            for (std::size_t a = 0; a < 3; ++a) CHECK(lat.c[k][a] == c[3 * k + a]);
            CHECK(opposite(static_cast<int>(k)) == opp[k]);
            CHECK(t.redirect_test[k] == redir_test[k]);
            CHECK(static_cast<double>(w_num[k]) / static_cast<double>(w_den[k]) == lat.w[k]);
        }
        for (std::size_t p = 0; p < 2; ++p) {
            REQUIRE(t.load[p].size() == q);
            REQUIRE(t.store[p].size() == q);
            REQUIRE(t.redirect_slot[p].size() == q);
            for (std::size_t k = 0; k < q; ++k) {
                const std::size_t i = p * q + k;
                INFO("parity " << p << " direction " << k);
                CHECK(t.load[p][k].dir == load_dir[i]);
                CHECK(t.load[p][k].slot == load_slot[i]);
                CHECK(t.store[p][k].dir == store_dir[i]);
                CHECK(t.store[p][k].slot == store_slot[i]);
                CHECK(t.redirect_slot[p][k] == redir_slot[i]);
            }
        }
    }
}

TEST_CASE("neighbour index equals the oracle, every lattice") {
    for (const LatInfo& L : kLattices) {
        INFO("lattice " << std::string(L.name));
        const turbolbm::test::Npz npz(oracle_path(L));
        const turbolbm::Lattice& lat = turbolbm::lattice(L.name);
        const std::vector<std::string> blocks = L.dim == 2 ? std::vector<std::string>{"h0", "x_h1", "xy_h1"}
                                                           : std::vector<std::string>{"h0", "x_h1", "xyz_h1"};
        for (const std::string& name : blocks) {
            INFO("block " << name);
            const std::string pre = "index__" + name + "__";
            const auto split = npz.at(pre + "split").as<std::int32_t>();
            const auto halo = npz.at(pre + "h").as<std::int32_t>();
            const auto dims = npz.at(pre + "dims").as<std::int32_t>();
            const auto owned = npz.at(pre + "owned").as<std::int64_t>();
            const auto nb = npz.at(pre + "nb").as<std::int64_t>();
            REQUIRE(split.size() == 3);
            REQUIRE(halo.size() == 1);
            REQUIRE(dims.size() == 3);
            REQUIRE(nb.size() == static_cast<std::size_t>(L.q) * owned.size());
            if (L.dim == 2) CHECK(split[2] == 0);

            const BlockGeometry g = block(L.owned, {split[0] != 0, split[1] != 0, split[2] != 0}, static_cast<std::uint32_t>(halo[0]));
            const auto padded = g.padded();
            for (int a = 0; a < 3; ++a) CHECK(static_cast<std::int32_t>(padded[static_cast<std::size_t>(a)]) == dims[static_cast<std::size_t>(a)]);

            std::vector<std::int64_t> mine;
            for (std::uint32_t z = 0; z < L.owned[2]; ++z)
                for (std::uint32_t y = 0; y < L.owned[1]; ++y)
                    for (std::uint32_t x = 0; x < L.owned[0]; ++x) mine.push_back(static_cast<std::int64_t>(g.owned_index(x, y, z)));
            std::sort(mine.begin(), mine.end());
            CHECK(mine == owned);

            std::size_t mismatches = 0;
            const std::size_t m = owned.size();
            for (std::size_t k = 0; k < static_cast<std::size_t>(L.q); ++k)
                for (std::size_t j = 0; j < m; ++j)
                    if (static_cast<std::int64_t>(neighbour_index(g, lat, static_cast<std::uint64_t>(owned[j]), static_cast<int>(k))) != nb[k * m + j])
                        ++mismatches;
            CHECK(mismatches == 0);

            if (split[0] != 0) {
                const std::uint64_t edge = g.index(padded[0] - 1, 0, 0);
                CHECK(throws_with([&] { (void)neighbour_index(g, lat, edge, 1); }, turbolbm::ErrorKind::InvalidArgument, ""));
            }
        }
    }
}

namespace {

struct Flow {
    const turbolbm::Lattice& lat;
    int q;
    BlockGeometry g;
    std::uint64_t N = 0;
    WallMode mode = WallMode::one_step;
    std::vector<std::uint8_t> kind;
    std::vector<std::uint8_t> tag;

    Flow(const turbolbm::Lattice& l, const turbolbm::test::Npz& npz, const std::string& group) : lat(l), q(l.q), g(block_of_case(npz, group)) {
        N = g.cells_padded();
        const std::string m = npz.at(group + "__mode").str();
        REQUIRE((m == "one_step" || m == "implicit"));
        mode = m == "one_step" ? WallMode::one_step : WallMode::implicit;
        kind = npz.at(group + "__kind").as<std::uint8_t>();
        REQUIRE(kind.size() == N);
        tag.assign(N, 0);
        for (std::uint64_t n = 0; n < N; ++n) {
            if (kind[n] != 0) continue;
            for (int k = 1; k < q; ++k)
                if (wall(neighbour_index(g, lat, n, k))) tag[n] = 1;
        }
    }

    bool wall(std::uint64_t m) const { return kind[m] != 0; }

    void step(std::vector<float>& A, unsigned p, bool ascending, bool use_tag) const {
        std::vector<float> pop(static_cast<std::size_t>(q));
        for (std::uint64_t i = 0; i < N; ++i) {
            const std::uint64_t n = ascending ? i : N - 1 - i;
            if (kind[n] != 0) continue;
            for (int k = 0; k < q; ++k) pop[static_cast<std::size_t>(k)] = A[load_address(g, lat, n, k, p)];
            for (int k = 0; k < q; ++k) {
                const bool target_wall = k > 0 && use_tag && tag[n] != 0 && wall(neighbour_index(g, lat, n, k));
                A[store_address(g, lat, mode, n, k, p, target_wall)] = pop[static_cast<std::size_t>(k)];
            }
        }
    }

    std::vector<float> incoming(const std::vector<float>& A, unsigned p) const {
        std::vector<float> G(static_cast<std::size_t>(q) * N, 0.0f);
        for (std::uint64_t n = 0; n < N; ++n) {
            if (kind[n] != 0) continue;
            for (int k = 0; k < q; ++k) G[static_cast<std::size_t>(k) * N + n] = A[load_address(g, lat, n, k, p)];
        }
        return G;
    }

    std::vector<float> outgoing(const std::vector<float>& A, unsigned p) const {
        std::vector<float> G(static_cast<std::size_t>(q) * N, 0.0f);
        for (std::uint64_t n = 0; n < N; ++n) {
            if (kind[n] != 0) continue;
            for (int k = 0; k < q; ++k) {
                const bool target_wall = k > 0 && wall(neighbour_index(g, lat, n, k));
                G[static_cast<std::size_t>(k) * N + n] = A[outgoing_address(g, lat, mode, n, k, p, target_wall)];
            }
        }
        return G;
    }
};

void run_case(const LatInfo& L, const turbolbm::test::Npz& npz, const std::string& group) {
    INFO("lattice " << std::string(L.name) << " case " << group);
    const turbolbm::Lattice& lat = turbolbm::lattice(L.name);
    const Flow f(lat, npz, group);
    const std::size_t total = static_cast<std::size_t>(L.q) * f.N;
    const auto arr = [&](const std::string& name) { return npz.at(group + "__" + name).as<float>(); };

    CHECK(npz.at(group + "__wall_adjacent").as<std::uint8_t>() == f.tag);

    for (const bool ascending : {true, false}) {
        INFO("ascending order: " << ascending);
        std::vector<float> A = arr("raw_init");
        REQUIRE(A.size() == total);
        for (unsigned t = 0; t <= 3; ++t) {
            const std::string ts = std::to_string(t);
            CHECK(differing(f.incoming(A, t % 2), arr("incoming_t" + ts)) == 0);
            if (t >= 1) CHECK(differing(f.outgoing(A, t % 2), arr("outgoing_t" + ts)) == 0);
            if (t == 3) break;
            f.step(A, t % 2, ascending, true);
            CHECK(differing(A, arr("raw_init_t" + std::to_string(t + 1))) == 0);
        }
        std::vector<float> F = arr("raw_fill");
        REQUIRE(F.size() == total);
        for (unsigned t = 0; t < 3; ++t) {
            f.step(F, t % 2, ascending, true);
            CHECK(differing(F, arr("raw_fill_t" + std::to_string(t + 1))) == 0);
        }
    }

    {
        const std::vector<float> init = arr("raw_init");
        std::vector<float> B = init;
        for (std::uint64_t n = 0; n < f.N; ++n) {
            if (f.kind[n] != 0) continue;
            for (int k = 0; k < L.q; ++k) {
                const bool target_wall = k > 0 && f.wall(neighbour_index(f.g, lat, n, k));
                B[store_address(f.g, lat, f.mode, n, k, 0, target_wall)] = init[load_address(f.g, lat, n, k, 0)];
            }
        }
        CHECK(differing(B, arr("raw_init_t1")) == 0);
    }

    if (has_walls(group) && is_one_step(group)) {
        REQUIRE(npz.has(group + "__raw_init_t1_notag"));
        const auto expect = npz.at(group + "__notag_diff").as<std::int64_t>();
        REQUIRE(expect.size() == 1);
        CHECK(expect[0] > 0);
        std::vector<float> A = arr("raw_init");
        f.step(A, 0, true, false);
        CHECK(differing(A, arr("raw_init_t1_notag")) == 0);
        CHECK(static_cast<std::int64_t>(differing(A, arr("raw_init_t1"))) == expect[0]);
    }
    if (has_walls(group) && !is_one_step(group)) {
        REQUIRE(npz.has(group + "__raw_init_no2nd"));
        const auto expect = npz.at(group + "__no2nd_diff").as<std::int64_t>();
        REQUIRE(expect.size() == 1);
        CHECK(expect[0] > 0);
        CHECK(static_cast<std::int64_t>(differing(arr("raw_init_no2nd"), arr("raw_init"))) == expect[0]);
    }
}

}

TEST_CASE("host flow equals the oracle, every lattice") {
    for (const LatInfo& L : kLattices) {
        const turbolbm::test::Npz npz(oracle_path(L));
        for (const std::string& group : case_names(L)) run_case(L, npz, group);
    }
}
