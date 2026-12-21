#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "lattice/two_array_rig.hpp"

using namespace turbolbm_test_ta;

TEST_CASE("negative control without second generation, reference: implicit with walls differs in exactly no2nd_diff raw elements and in as many elements of incoming_t0") {
    std::size_t controls = 0;
    for (const RefCase& oc : all_cases()) {
        if (oc.scalar()) continue;
        const Storage s = storage_variants().front();
        INFO("case " << oc.label << ", storage " << s.label);
        TwoArrayRig& good = rig_for(oc, s);
        TwoArrayRig& bad = rig_for(oc, s, md::InitFault::no_second_generation);
        const std::vector<std::uint32_t> words = good.words_for(oc, false);
        const std::vector<std::uint32_t> raw_good = init_from_zero(good, words);
        const std::vector<std::uint32_t> raw_bad = init_from_zero(bad, words);
        const std::vector<float> in0 = decoded_array(s, oc.f("incoming_t0"));

        if (oc.mode != md::WallMode::implicit || !oc.walls) {
            CHECK(differing(raw_bad, raw_good) == 0);
            CHECK(differing(raw_bad, expected_init_raw(oc, s, true)) == 0);
            CHECK(differing(bad.gather_in(0), in0) == 0);
            continue;
        }
        ++controls;
        REQUIRE(oc.has("raw_init_no2nd"));
        const std::int64_t diff = oc.has("no2nd_diff") ? oc.number("no2nd_diff")
                                                       : static_cast<std::int64_t>(count_differing(raw_array(s, oc.f("raw_init")), raw_array(s, oc.f("raw_init_no2nd"))));
        CHECK(diff > 0);
        if (std::string(oc.lat->name) == "d3q19") CHECK(diff == 288);
        if (std::string(oc.lat->name) == "d3q27" && oc.label.find("thin_walls") != std::string::npos) CHECK(diff == 84);
        CHECK(static_cast<std::int64_t>(wall_link_count(oc)) == diff);

        CHECK(differing(raw_good, expected_init_raw(oc, s, true)) == 0);
        CHECK(differing(raw_bad, expected_init_raw(oc, s, false)) == 0);
        CHECK(static_cast<std::int64_t>(count_differing(raw_bad, raw_good)) == diff);
        CHECK(static_cast<std::int64_t>(count_differing(bad.gather_in(0), in0)) == diff);
        CHECK(differing(good.gather_in(0), in0) == 0);
    }
    CHECK(controls == 2 + 2 + 3 + 1);
}

TEST_CASE("reference store_out, load_out, refile: store_out leaves the raw buffer of store, load_out gives the outgoing views, refile changes nothing, an all-wall block stays zero") {
    for (const RefCase& oc : all_cases()) {
        for (const Storage& s : storages_of(oc)) {
            INFO("case " << oc.label << ", storage " << s.label);
            TwoArrayRig& rig = rig_for(oc, s);
            rig.upload_celltype(rig.words_for(oc, false));
            route_b(rig, oc, s);

            for (unsigned t = 0; t < 4; ++t) {
                INFO("state at time " << t << ", parity " << t % 2);
                const std::vector<std::uint32_t> before = rig.download_pop();

                {
                    std::vector<std::uint32_t> list;
                    for (std::uint32_t m = 0; m < std::min<std::uint64_t>(20u, oc.n); ++m)
                        for (std::uint32_t k = 1; k < static_cast<std::uint32_t>(oc.q()); k += 2)
                            for (std::uint32_t change = 0; change < 4; ++change) list.insert(list.end(), {m, k, change});
                    REQUIRE(list.size() == 3u * 4u * 20u * static_cast<std::size_t>((oc.q() - 1) / 2));
                    for (const unsigned parity : {0u, 1u}) {
                        rig.refile(parity, list);
                        CHECK(differing(rig.download_pop(), before) == 0);
                    }
                }

                rig.run_step(t % 2);
                const std::vector<std::uint32_t> stepped = rig.download_pop();
                CHECK(count_differing(stepped, before) > 0);

                rig.upload_pop(before);
                rig.run_store_out(t % 2);
                CHECK(differing(rig.download_pop(), stepped) == 0);
                if (t < 3) CHECK(differing(rig.gather_out((t + 1) % 2), decoded_array(s, oc.f("outgoing_t" + ts(t + 1)))) == 0);
                rig.upload_pop(stepped);
            }
        }
    }

    for (const RefCase& oc : all_cases()) {
        if (oc.scalar()) continue;
        const Storage s = storage_variants().front();
        INFO("all-wall block, case " << oc.label << ", storage " << s.label);
        TwoArrayRig& rig = rig_for(oc, s);
        for (const bool tag : {false, true}) {
            const std::vector<std::uint32_t> raw = init_from_zero(rig, std::vector<std::uint32_t>(oc.n, rig.word_of(true, tag)));
            CHECK(std::count_if(raw.begin(), raw.end(), [](std::uint32_t w) { return w != 0u; }) == 0);
        }
    }
}
