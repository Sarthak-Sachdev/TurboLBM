#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lattice/lattice_rig.hpp"

using namespace turbolbm_test_lat;

namespace {

enum class Tags { oracle, cleared, everywhere };

std::vector<std::uint32_t> cell_words(const LatticeRig& r, const LatCase& oc, Tags tags) {
    std::vector<std::uint32_t> w(oc.n);
    for (std::size_t n = 0; n < w.size(); ++n) {
        const bool tag = tags == Tags::everywhere || (tags == Tags::oracle && oc.wall_adjacent[n] != 0);
        w[n] = r.word_of(oc.kind[n] != 0, tag);
    }
    return w;
}

std::vector<std::uint32_t> init_from_zero(LatticeRig& rig, const std::vector<std::uint32_t>& words) {
    rig.upload_celltype(words);
    rig.upload_pop(rig.zeros());
    rig.run_init();
    return rig.download_pop();
}

template <class F>
void for_every_hydrodynamic_case(F&& body) {
    for (const LatInfo& l : turbolbm_test_m14b::kLattices) {
        if (l.scalar) continue;
        for (const std::string& group : turbolbm_test_m14b::case_names(l)) body(l, load_case(l, group));
    }
}

}

TEST_CASE("init, every hydrodynamic lattice: init_f from zero gives raw_init with the oracle tags, with the tags cleared and with the tags set everywhere") {
    for_every_hydrodynamic_case([](const LatInfo& l, const LatCase& oc) {
        for (const Storage& s : storage_variants()) {
            INFO("lattice " << std::string(l.name) << " case " << oc.group << ", storage " << s.label);
            LatticeRig& rig = rig_for(oc, s, true);
            const std::vector<std::uint32_t> expected = raw_array(s, oc.f("raw_init"));
            for (const Tags tags : {Tags::oracle, Tags::cleared, Tags::everywhere}) {
                INFO("tags " << static_cast<int>(tags));
                CHECK(differing(init_from_zero(rig, cell_words(rig, oc, tags)), expected) == 0);
            }
        }
    });
}

TEST_CASE("negative control without second generation, every hydrodynamic lattice: implicit with walls gives raw_init_no2nd, no2nd_diff elements away from raw_init, and the first step no longer matches") {
    std::size_t controls = 0;
    for_every_hydrodynamic_case([&](const LatInfo& l, const LatCase& oc) {
        if (oc.mode != md::WallMode::implicit) return;
        for (const Storage& s : std::vector<Storage>{storage_variants().front()}) {
            INFO("lattice " << std::string(l.name) << " case " << oc.group << ", storage " << s.label);
            LatticeRig& rig = rig_for(oc, s, true, md::InitFault::no_second_generation);
            const std::vector<std::uint32_t> raw = init_from_zero(rig, cell_words(rig, oc, Tags::oracle));
            if (!oc.walls) {
                CHECK(differing(raw, raw_array(s, oc.f("raw_init"))) == 0);
                continue;
            }
            REQUIRE(oc.has("raw_init_no2nd"));
            const std::int64_t diff = oc.number("no2nd_diff");
            CHECK(diff > 0);
            CHECK(differing(raw, raw_array(s, oc.f("raw_init_no2nd"))) == 0);
            CHECK(static_cast<std::int64_t>(differing(raw, raw_array(s, oc.f("raw_init")))) == diff);
            CHECK(differing(rig.gather_in(0), decoded_array(s, oc.f("incoming_t0"))) >= 1);
        }
        if (oc.walls) ++controls;
    });
    CHECK(controls == 3 * 2 + 1);
}

TEST_CASE("init then steps, every hydrodynamic lattice: the loaded values at t = 0 equal incoming_t0 and three fused steps equal raw_init_t1..t3") {
    for_every_hydrodynamic_case([](const LatInfo& l, const LatCase& oc) {
        for (const Storage& s : storage_variants()) {
            INFO("lattice " << std::string(l.name) << " case " << oc.group << ", storage " << s.label);
            LatticeRig& rig = rig_for(oc, s, true);
            CHECK(differing(init_from_zero(rig, cell_words(rig, oc, Tags::oracle)), raw_array(s, oc.f("raw_init"))) == 0);
            CHECK(differing(rig.gather_in(0), decoded_array(s, oc.f("incoming_t0"))) == 0);
            for (unsigned t = 0; t < 3; ++t) {
                INFO("step " << t << " (parity " << t % 2 << ")");
                rig.run_step(t % 2);
                CHECK(differing(rig.download_pop(), raw_array(s, oc.f("raw_init_t" + ts(t + 1)))) == 0);
                CHECK(differing(rig.gather_in((t + 1) % 2), decoded_array(s, oc.f("incoming_t" + ts(t + 1)))) == 0);
            }
        }
    });
}
