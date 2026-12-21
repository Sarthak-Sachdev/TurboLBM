#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lattice/lattice_rig.hpp"

using namespace turbolbm_test_lat;

TEST_CASE("tag pass, every lattice: the tag bit equals the oracle, other bits unchanged, a second run changes nothing") {
    for_every_case([](const LatInfo& l, const LatCase& oc) {
        for (const Storage& s : storage_variants()) {
            INFO("lattice " << std::string(l.name) << " case " << oc.group << ", storage " << s.label);
            LatticeRig& rig = rig_for(oc, s);
            for (const bool start_tagged : {true, false}) {
                INFO("tag set before the pass: " << start_tagged);
                std::vector<std::uint32_t> in(oc.n), expected(oc.n);
                for (std::size_t n = 0; n < in.size(); ++n) {
                    in[n] = rig.word_of(oc.kind[n] != 0, start_tagged, "u2");
                    expected[n] = rig.word_of(oc.kind[n] != 0, oc.wall_adjacent[n] != 0, "u2");
                }
                rig.upload_celltype(in);
                rig.run_tag();
                const std::vector<std::uint32_t> once = rig.download_celltype();
                CHECK(differing(once, expected) == 0);
                rig.run_tag();
                CHECK(differing(rig.download_celltype(), once) == 0);
            }
            std::size_t tagged = 0;
            for (const std::uint8_t t : oc.wall_adjacent) tagged += t;
            CHECK((tagged > 0) == oc.walls);
        }
    });
}

TEST_CASE("tag permutation, every lattice: three fused steps from raw_init and from raw_fill equal the oracle, f32 and 16-bit tags") {
    for_every_case([](const LatInfo& l, const LatCase& oc) {
        for (const Storage& s : storage_variants()) {
            INFO("lattice " << std::string(l.name) << " case " << oc.group << ", storage " << s.label);
            LatticeRig& rig = rig_for(oc, s);
            for (const char* start : {"raw_init", "raw_fill"}) {
                INFO("start " << start);
                rig.upload_celltype(rig.words_for(oc, true));
                rig.upload_pop(raw_array(s, oc.f(start)));
                for (unsigned t = 0; t < 3; ++t) {
                    rig.run_step(t % 2);
                    const std::vector<std::uint32_t> expected = raw_array(s, oc.f(std::string(start) + "_t" + ts(t + 1)));
                    CHECK_MESSAGE(differing(rig.download_pop(), expected) == 0, "after step " << t << " (parity " << t % 2 << ")");
                }
            }
        }
    });
}

TEST_CASE("views, every lattice: load_in equals incoming_t0..t3 and load_out equals outgoing_t1..t3 along the flow") {
    for_every_case([](const LatInfo& l, const LatCase& oc) {
        for (const Storage& s : storage_variants()) {
            INFO("lattice " << std::string(l.name) << " case " << oc.group << ", storage " << s.label);
            LatticeRig& rig = rig_for(oc, s);
            rig.upload_celltype(rig.words_for(oc, true));
            rig.upload_pop(raw_array(s, oc.f("raw_init")));
            for (unsigned t = 0; t <= 3; ++t) {
                INFO("time " << t);
                CHECK(differing(rig.gather_in(t % 2), decoded_array(s, oc.f("incoming_t" + ts(t)))) == 0);
                if (t >= 1) CHECK(differing(rig.gather_out(t % 2), decoded_array(s, oc.f("outgoing_t" + ts(t)))) == 0);
                if (t < 3) rig.run_step(t % 2);
            }
        }
    });
}

TEST_CASE("negative control, every lattice: one_step with walls and the tags cleared gives raw_init_t1_notag, notag_diff elements away from raw_init_t1") {
    std::size_t controls = 0;
    for_every_case([&](const LatInfo& l, const LatCase& oc) {
        if (!oc.walls || oc.mode != md::WallMode::one_step) return;
        ++controls;
        REQUIRE(oc.has("raw_init_t1_notag"));
        const std::int64_t diff = oc.number("notag_diff");
        CHECK(diff > 0);
        for (const Storage& s : storage_variants()) {
            INFO("lattice " << std::string(l.name) << " case " << oc.group << ", storage " << s.label);
            LatticeRig& rig = rig_for(oc, s);
            rig.upload_celltype(rig.words_for(oc, false));
            rig.upload_pop(raw_array(s, oc.f("raw_init")));
            rig.run_step(0);
            const std::vector<std::uint32_t> got = rig.download_pop();
            CHECK(differing(got, raw_array(s, oc.f("raw_init_t1_notag"))) == 0);
            CHECK(static_cast<std::int64_t>(differing(got, raw_array(s, oc.f("raw_init_t1")))) == diff);

            rig.upload_celltype(rig.words_for(oc, true));
            rig.upload_pop(raw_array(s, oc.f("raw_init")));
            rig.run_step(0);
            CHECK(differing(rig.download_pop(), raw_array(s, oc.f("raw_init_t1"))) == 0);
        }
    });
    CHECK(controls == 11);
}
