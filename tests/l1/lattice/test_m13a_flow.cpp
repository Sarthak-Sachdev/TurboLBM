#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "lattice/two_array_rig.hpp"

using namespace turbolbm_test_ta;

namespace {

void follow_flow(TwoArrayRig& rig, const RefCase& oc, const Storage& s) {
    for (unsigned t = 0; t < 3; ++t) {
        INFO("step " << t << " (parity " << t % 2 << ")");
        rig.run_step(t % 2);
        const unsigned p = (t + 1) % 2;
        CHECK(differing(rig.gather_in(p), decoded_array(s, oc.f("incoming_t" + ts(t + 1)))) == 0);
        CHECK(differing(rig.gather_out(p), decoded_array(s, oc.f("outgoing_t" + ts(t + 1)))) == 0);
    }
}

}

TEST_CASE("reference flow, route A: init_f, load_in at t = 0, three steps, load_in and load_out equal the oracle views, every hydrodynamic lattice") {
    std::size_t cases = 0;
    for (const RefCase& oc : all_cases()) {
        if (oc.scalar()) continue;
        ++cases;
        for (const Storage& s : storages_of(oc)) {
            INFO("case " << oc.label << ", storage " << s.label);
            TwoArrayRig& rig = rig_for(oc, s);
            for (const bool tag_everywhere : {false, true}) {
                INFO("wall_adjacent bit set on every cell: " << tag_everywhere);
                const std::vector<std::uint32_t> raw = init_from_zero(rig, rig.words_for(oc, tag_everywhere));
                CHECK(differing(raw, expected_init_raw(oc, s, true)) == 0);
                CHECK(differing(rig.gather_in(0), decoded_array(s, oc.f("incoming_t0"))) == 0);
                follow_flow(rig, oc, s);
            }
        }
    }
    CHECK(cases == 6 + 6 + 8 + 4);
}

TEST_CASE("reference flow, route B: write_in of incoming_t0 (implicit wall links first at parity 1), then the flow equals the oracle views, all six lattices") {
    std::size_t cases = 0;
    for (const RefCase& oc : all_cases()) {
        ++cases;
        for (const Storage& s : storages_of(oc)) {
            INFO("case " << oc.label << ", storage " << s.label);
            TwoArrayRig& rig = rig_for(oc, s);
            rig.upload_celltype(rig.words_for(oc, false));
            route_b(rig, oc, s);
            CHECK(differing(rig.gather_in(0), decoded_array(s, oc.f("incoming_t0"))) == 0);
            follow_flow(rig, oc, s);
        }
    }
    CHECK(cases == 6 + 6 + 6 + 6 + 8 + 4);
}
