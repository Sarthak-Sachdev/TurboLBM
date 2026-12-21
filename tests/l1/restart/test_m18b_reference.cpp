#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "restart/geometry_rig.hpp"

using namespace turbolbm_m18;

namespace {

constexpr std::uint64_t kEnd = 20;

}

TEST_CASE("geometry changes against the reference, one_step: reduced matrix M (4 rows, 8 programs), t = 4, 7, 8, views to t = 20, negative controls") {
    const std::vector<Row> rows = geometry_rows(md::WallMode::one_step);
    for (const Row& row : rows) {
        INFO("row: " << label(row));
        const HostState hs = make_state(row.lat);
        const std::vector<Event> events = events_one_step(hs);
        {
            GeoRun g(row, hs);
            CHECK(run_geometry_script(g, events, kEnd, false) == 0);
        }
        for (const sm::GeometryFault fault : {sm::GeometryFault::no_refile, sm::GeometryFault::store_before_types}) {
            GeoRun g(row, hs, fault);
            const std::size_t diff = run_geometry_script(g, events, kEnd, true);
            MESSAGE(label(row) << ": " << (fault == sm::GeometryFault::no_refile ? "no_refile" : "store_before_types") << ", " << diff << " differing view and output elements");
            CHECK(diff > 0);
        }
    }
}

TEST_CASE("implicit activation and wall to fluid against the reference: reduced matrix M (4 rows, 8 programs), t = 7 and 8, views to t = 20") {
    const std::vector<Row> rows = geometry_rows(md::WallMode::implicit);
    for (const Row& row : rows) {
        INFO("row: " << label(row));
        const HostState hs = make_state(row.lat);
        const std::vector<Event> events = events_implicit(hs);
        GeoRun g(row, hs);
        CHECK(run_geometry_script(g, events, kEnd, false) == 0);
    }
}
