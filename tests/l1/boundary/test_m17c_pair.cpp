#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "boundary_rig.hpp"

using namespace turbolbm_m17c;

TEST_CASE("(a') moving walls and equilibrium cells: in-place equals two-array, every lattice, SRT f32 and f16s, TRT f32, both wall modes, both options, incoming, outgoing, rho and u") {
    std::vector<m13::Row> rows;
    for (const char* n : {"d2q9", "d3q19"}) {
        m13::Row t = boundary_row(m13::lat_spec(n), md::WallMode::one_step, true, true);
        t.coll = m13::Coll::trt;
        rows.push_back(t);
        rows.push_back(boundary_row(m13::lat_spec(n), md::WallMode::implicit, false, true, md::Elem::f16s));
    }
    for (const char* n : {"d3q15", "d3q27"}) {
        m13::Row t = boundary_row(m13::lat_spec(n), md::WallMode::implicit, true, true);
        t.coll = m13::Coll::trt;
        rows.push_back(t);
        rows.push_back(boundary_row(m13::lat_spec(n), md::WallMode::one_step, false, true, md::Elem::f16s));
    }
    CHECK(rows.size() == 8u);
    for (const m13::Row& row : rows) m13::check_pair_row(row);
}

TEST_CASE("(a') negative control: the production with the boundary modules against the reference without them differs at t = 1") {
    for (const char* name : {"d2q9", "d3q19"}) {
        const m13::Row row = boundary_row(m13::lat_spec(name), md::WallMode::one_step, true, true);
        INFO("row: " << m13::label(row));
        const m13::HostState hs = m13::make_state(row.lat, m13::fractions_of(row));
        m13::Pair p(row, hs, md::InitFault::none, md::InitFault::none, {}, true);
        p.setup();
        p.run_to(1);
        const std::size_t incoming = p.incoming_diff();
        const std::size_t outgoing = p.outgoing_diff();
        MESSAGE(name << ": at t = 1 the incoming views differ in " << incoming << " elements, the outgoing views in " << outgoing);
        CHECK(incoming + outgoing > 0);
    }
}
