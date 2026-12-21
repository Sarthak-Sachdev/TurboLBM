#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "m17a_rig.hpp"
#include "model/registry/sparse.hpp"

namespace {

using namespace turbolbm_m17a_l1;

struct Shape {
    const char* lat;
    std::array<std::uint32_t, 3> owned;
};

}

TEST_CASE("device lookup agrees with the host") {
    const Shape shapes[] = {{"d2q9", {24, 20, 1}}, {"d3q19", {12, 10, 8}}};
    for (const Shape& sh : shapes) {
        CAPTURE(sh.lat);
        SparseRig rig(sh.lat, sh.owned, false);
        const Initial init = random_initial(rig.cells(), rig.dim(), 20261118);
        const std::vector<Geo> geos = geometries(sh.lat, sh.owned);
        REQUIRE(geos.size() == 5);
        std::size_t nonempty = 0;
        for (const Geo& g : geos) {
            CAPTURE(g.name);
            const std::vector<std::uint64_t> list = member_list(sh.lat, sh.owned, g);
            if (g.name == "none") CHECK(list.empty());
            if (g.name == "single") CHECK(list.size() == 1);
            if (g.name == "first_and_last") {
                REQUIRE(!list.empty());
                CHECK(list.front() == 0);
                CHECK(list.back() == rig.cells() - 1);
            }
            if (g.name == "plane") CHECK(list.size() >= static_cast<std::size_t>(2 * sh.owned[1] * sh.owned[2]));
            nonempty += list.empty() ? 0u : 1u;

            rig.load(g, init);
            rig.driver().setup();
            CHECK(rig.driver().warnings().empty());
            rig.driver().run(1, "writing");
            const std::vector<float> found = floats_of(rig.driver().read_field("found"));
            REQUIRE(found.size() == rig.cells());

            const turbolbm::model::SparseTable table =
                turbolbm::model::build_sparse_table(std::span<const std::uint64_t>(list.data(), list.size()), false);
            std::size_t mismatches = 0, members = 0;
            std::size_t next = 0;
            for (std::size_t n = 0; n < rig.cells(); ++n) {
                float want = -1.0f;
                if (next < list.size() && list[next] == n) want = static_cast<float>(next++);
                const std::int64_t host = turbolbm::model::sparse_lookup(table, n, false);
                if (host != static_cast<std::int64_t>(want)) ++mismatches;
                if (bits_of(found[n]) != bits_of(want)) ++mismatches;
                if (want >= 0.0f) ++members;
            }
            CHECK(mismatches == 0);
            CHECK(members == list.size());
        }
        CHECK(nonempty == 4);
    }
}
