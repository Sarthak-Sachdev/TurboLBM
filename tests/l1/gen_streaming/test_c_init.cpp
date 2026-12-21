#include <doctest/doctest.h>

#include <cstdint>
#include <random>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "gen_streaming/init_rig.hpp"

using namespace turbolbm_test_7b;
using turbolbm_test_7c::init_rig;
using turbolbm_test_7c::run_init;

namespace {

enum class Tags { oracle, cleared, everywhere };

std::vector<std::uint32_t> cell_words(const StreamingRig& r, const OracleCase& oc, Tags tags) {
    std::vector<std::uint32_t> w(kOracleCells);
    for (std::size_t n = 0; n < w.size(); ++n) {
        const bool tag = tags == Tags::everywhere || (tags == Tags::oracle && oc.wall_adjacent[n] != 0);
        w[n] = word_of(r, oc.kind[n] != 0, tag);
    }
    return w;
}

std::vector<std::uint32_t> zeros() { return std::vector<std::uint32_t>(kQ * kOracleCells, 0u); }

std::string ts(unsigned t) { return std::to_string(t); }

std::vector<std::uint32_t> init_from_zero(StreamingRig& rig, const std::vector<std::uint32_t>& words) {
    rig.upload_celltype(words);
    rig.upload_pop(zeros());
    run_init(rig);
    return rig.download_pop();
}

}

TEST_CASE("init equals the oracle: one launch of init_f from zero gives raw_init, with the oracle tags, with the tags cleared and with the tags set everywhere") {
    for (const std::string& name : case_names()) {
        const auto oc = load_case(name);
        for (const Storage& s : storage_variants()) {
            INFO("case " << name << ", storage " << s.label);
            StreamingRig& rig = init_rig(oc->mode, s);
            const std::vector<std::uint32_t> expected = raw_array(s, oc->f("raw_init"));
            for (const Tags tags : {Tags::oracle, Tags::cleared, Tags::everywhere}) {
                INFO("tags " << static_cast<int>(tags));
                CHECK(differing(init_from_zero(rig, cell_words(rig, *oc, tags)), expected) == 0);
            }
        }
    }
}

TEST_CASE("negative control without second generation: implicit with walls differs from raw_init in 288 elements and the first step no longer matches") {
    const auto oc = load_case("periodic_walls_implicit");
    REQUIRE(oc->has("raw_init_no2nd"));
    for (const Storage& s : storage_variants()) {
        INFO("storage " << s.label);
        StreamingRig& rig = init_rig(oc->mode, s, turbolbm::model::InitFault::no_second_generation);
        const std::vector<std::uint32_t> raw = init_from_zero(rig, cell_words(rig, *oc, Tags::oracle));
        CHECK(differing(raw, raw_array(s, oc->f("raw_init_no2nd"))) == 0);
        CHECK(differing(raw, raw_array(s, oc->f("raw_init"))) == 288);
        CHECK(differing(rig.gather_in(0), decoded_array(s, oc->f("incoming_t0"))) >= 1);
    }
    const auto nowall = load_case("periodic_nowall_implicit");
    for (const Storage& s : storage_variants()) {
        INFO("no walls, storage " << s.label);
        StreamingRig& rig = init_rig(nowall->mode, s, turbolbm::model::InitFault::no_second_generation);
        CHECK(differing(init_from_zero(rig, cell_words(rig, *nowall, Tags::oracle)), raw_array(s, nowall->f("raw_init"))) == 0);
    }
}

TEST_CASE("init then steps: the loaded values at t = 0 equal incoming_t0 and three fused steps equal raw_init_t1..t3") {
    for (const std::string& name : case_names()) {
        const auto oc = load_case(name);
        for (const Storage& s : storage_variants()) {
            INFO("case " << name << ", storage " << s.label);
            StreamingRig& rig = init_rig(oc->mode, s);
            const std::vector<std::uint32_t> words = cell_words(rig, *oc, Tags::oracle);
            CHECK(differing(init_from_zero(rig, words), raw_array(s, oc->f("raw_init"))) == 0);
            CHECK(differing(rig.gather_in(0), decoded_array(s, oc->f("incoming_t0"))) == 0);
            for (unsigned t = 0; t < 3; ++t) {
                INFO("step " << t << " (parity " << t % 2 << ")");
                rig.run_step(t % 2);
                CHECK(differing(rig.download_pop(), raw_array(s, oc->f("raw_init_t" + ts(t + 1)))) == 0);
                CHECK(differing(rig.gather_in((t + 1) % 2), decoded_array(s, oc->f("incoming_t" + ts(t + 1)))) == 0);
            }
        }
    }
}

TEST_CASE("wall cells store nothing: all cells wall leave the buffer zero; one fluid cell writes exactly its 19 slots (one_step) or 37 slots (implicit)") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const md::BlockGeometry g = oracle_block();
    const md::SlotTables tables = md::slot_tables(lat);
    const std::uint64_t N = kOracleCells;
    const std::uint64_t fluid = 2 + 6 * (2 + 5 * 2);
    REQUIRE(g.coords(fluid)[0] == 2);
    REQUIRE(g.coords(fluid)[1] == 2);
    REQUIRE(g.coords(fluid)[2] == 2);

    for (const std::string& name : case_names()) {
        const auto oc = load_case(name);
        if (oc->walls) continue;
        for (const Storage& s : storage_variants()) {
            INFO("mode " << (oc->mode == md::WallMode::one_step ? "one_step" : "implicit") << ", storage " << s.label);
            StreamingRig& rig = init_rig(oc->mode, s);

            const std::vector<std::uint32_t> all_wall(N, word_of(rig, true, false));
            CHECK(differing(init_from_zero(rig, all_wall), zeros()) == 0);

            std::vector<std::uint32_t> w = all_wall;
            w[fluid] = word_of(rig, false, false);
            const std::vector<std::uint32_t> got = init_from_zero(rig, w);

            std::vector<std::uint32_t> expected = zeros();
            std::set<std::uint64_t> addresses;
            auto put = [&](std::uint64_t address, int k) {
                REQUIRE(address < expected.size());
                expected[address] = s.raw(static_cast<float>(1 + 19 * fluid + static_cast<std::uint64_t>(k)));
                addresses.insert(address);
            };
            if (oc->mode == md::WallMode::one_step) {
                for (int k = 0; k < kQ; ++k) put(md::store_address(g, lat, tables, oc->mode, fluid, k, 1, k > 0), k);
                CHECK(addresses.size() == 19);
            } else {
                put(0 * N + fluid, 0);
                for (int k = 1; k < kQ; ++k) {
                    const std::uint64_t nb = md::neighbour_index(g, lat, fluid, k);
                    if (k % 2 == 1) {
                        put(static_cast<std::uint64_t>(k) * N + nb, k);
                        put(static_cast<std::uint64_t>(k + 1) * N + nb, k);
                    } else {
                        put(static_cast<std::uint64_t>(k - 1) * N + fluid, k);
                        put(static_cast<std::uint64_t>(k) * N + fluid, k);
                    }
                }
                CHECK(addresses.size() == 37);
            }
            CHECK(differing(got, expected) == 0);
            std::size_t nonzero = 0;
            for (const std::uint32_t v : got) nonzero += v != 0u ? 1u : 0u;
            CHECK(nonzero == addresses.size());
        }
    }
}

TEST_CASE("init on a split block: halo 1 on x, N' = 160 against N = 120, init_f equals the host evaluation on the owned cells") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    md::BlockGeometry g;
    g.owned = {6, 5, 4};
    g.split = {true, false, false};
    g.halo = 1;
    const std::uint64_t N = g.cells_padded();
    REQUIRE(N == 160);

    std::mt19937 rng(20261117);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<std::uint8_t> kind(N, 1);
    std::vector<std::uint64_t> owned;
    for (std::uint64_t n = 0; n < N; ++n) {
        const auto c = g.coords(n);
        if (c[0] >= 1 && c[0] <= 6) {
            owned.push_back(n);
            kind[n] = uni(rng) < 0.2 ? 1 : 0;
        }
    }
    REQUIRE(owned.size() == 120);

    const md::SlotTables tables = md::slot_tables(lat);
    const Storage s = storage_variants().front();
    REQUIRE(s.elem == md::Elem::f32);
    for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO("mode " << (mode == md::WallMode::one_step ? "one_step" : "implicit"));
        std::vector<float> A(kQ * N, 0.0f);
        auto E = [](std::uint64_t k, std::uint64_t m) { return static_cast<float>(1 + 19 * m + k); };
        for (const std::uint64_t n : owned) {
            if (kind[n] != 0) continue;
            for (int k = 0; k < kQ; ++k) {
                const std::uint64_t nb = md::neighbour_index(g, lat, n, k);
                const bool wall = k > 0 && kind[nb] != 0;
                A[md::store_address(g, lat, tables, mode, n, k, 1, wall)] = E(static_cast<std::uint64_t>(k), k > 0 && kind[nb] == 0 ? nb : n);
            }
            if (mode == md::WallMode::implicit)
                for (int k = 1; k < kQ; ++k) {
                    const std::uint64_t nb = md::neighbour_index(g, lat, n, k);
                    if (kind[nb] == 0) continue;
                    const std::uint64_t kk = static_cast<std::uint64_t>(k);
                    const std::uint64_t cell = k % 2 == 1 ? nb : n, lo = k % 2 == 1 ? kk : kk - 1;
                    A[lo * N + cell] = E(kk, n);
                    A[(lo + 1) * N + cell] = E(kk, n);
                }
        }
        std::vector<std::uint32_t> expected(A.size());
        for (std::size_t i = 0; i < A.size(); ++i) expected[i] = bits_of(A[i]);
        REQUIRE(differing(expected, std::vector<std::uint32_t>(A.size(), 0u)) > 100);

        StreamingRig& rig = init_rig(mode, s, turbolbm::model::InitFault::none, g);
        std::vector<std::uint32_t> words(N);
        for (std::uint64_t n = 0; n < N; ++n) words[n] = word_of(rig, kind[n] != 0, false);
        rig.upload_celltype(words);
        rig.upload_pop(std::vector<std::uint32_t>(kQ * N, 0u));
        run_init(rig);
        CHECK(differing(rig.download_pop(), expected) == 0);
    }
}
