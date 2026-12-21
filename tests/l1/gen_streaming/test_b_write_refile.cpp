#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "gen_streaming/streaming_rig.hpp"

using namespace turbolbm_test_7b;

TEST_CASE("write_in: the value lands in the load slot of (n, k), for both parities") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    const md::BlockGeometry g = oracle_block();
    const md::SlotTables tables = md::slot_tables(lat);
    const std::uint64_t N = kOracleCells;
    std::vector<float> val(kQ * N);
    for (std::uint64_t n = 0; n < N; ++n)
        for (int k = 0; k < kQ; ++k) val[static_cast<std::size_t>(k) * N + n] = static_cast<float>(1 + ((19 * n + static_cast<std::uint64_t>(k) + 1140) % 2280));

    for (const std::string& name : case_names()) {
        const auto oc = load_case(name);
        for (const Storage& s : storage_variants()) {
            StreamingRig& rig = oracle_rig(oc->mode, s);
            for (unsigned p = 0; p < 2; ++p) {
                INFO("case " << name << ", storage " << s.label << ", parity " << p);
                std::vector<std::uint32_t> w(N);
                for (std::size_t n = 0; n < N; ++n) w[n] = word_of(rig, oc->kind[n] != 0, oc->wall_adjacent[n] != 0);
                rig.upload_celltype(w);
                const std::vector<std::uint32_t> start = raw_array(s, oc->f("raw_fill"));
                rig.upload_pop(start);
                rig.write_in(p, decoded_array(s, val));

                std::vector<std::uint32_t> expected = start;
                for (std::uint64_t n = 0; n < N; ++n)
                    for (int k = 0; k < kQ; ++k) expected[md::load_address(g, lat, tables, n, k, p)] = s.raw(val[static_cast<std::size_t>(k) * N + n]);
                CHECK(differing(rig.download_pop(), expected) == 0);

                std::vector<float> loaded(kQ * N, 0.0f);
                for (std::uint64_t n = 0; n < N; ++n)
                    if (oc->kind[n] == 0)
                        for (int k = 0; k < kQ; ++k) loaded[static_cast<std::size_t>(k) * N + n] = s.decoded(val[static_cast<std::size_t>(k) * N + n]);
                CHECK(differing(rig.gather_in(p), loaded) == 0);
            }
        }
    }
}

TEST_CASE("refile: one_step copies the raw slots of refile_addresses, implicit changes nothing") {
    const md::BlockGeometry g = oracle_block();
    const std::uint64_t N = kOracleCells;
    std::vector<std::uint32_t> list;
    for (std::uint64_t m = 0; m < N; ++m)
        for (std::uint32_t k = 1; k < static_cast<std::uint32_t>(kQ); k += 2) {
            list.push_back(static_cast<std::uint32_t>(m));
            list.push_back(k);
            list.push_back(static_cast<std::uint32_t>((m + k) % 4));
        }
    REQUIRE(list.size() == 3 * N * 9);

    for (const std::string& name : case_names()) {
        const auto oc = load_case(name);
        for (const Storage& s : storage_variants()) {
            StreamingRig& rig = oracle_rig(oc->mode, s);
            for (unsigned p = 0; p < 2; ++p) {
                INFO("case " << name << ", storage " << s.label << ", parity " << p);
                rig.upload_celltype(std::vector<std::uint32_t>(N, word_of(rig, false, false)));
                const std::vector<std::uint32_t> start = raw_array(s, oc->f("raw_fill"));
                rig.upload_pop(start);
                rig.refile(p, list);

                std::vector<std::uint32_t> expected = start;
                if (oc->mode == md::WallMode::one_step) {
                    for (std::size_t i = 0; i < list.size(); i += 3) {
                        const md::SlotCopy c = md::refile_addresses(g, list[i], static_cast<int>(list[i + 1]), p, static_cast<md::RefileChange>(list[i + 2]));
                        expected[c.dst] = start[c.src];
                    }
                    CHECK(differing(expected, start) > 0);
                }
                CHECK(differing(rig.download_pop(), expected) == 0);
            }
        }
    }
}
