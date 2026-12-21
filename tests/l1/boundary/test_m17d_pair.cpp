#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "pressure_rig.hpp"

using namespace turbolbm_m17d;

TEST_CASE("channel, production equals reference: D2Q9 66x18 and D3Q19 34x10x10 with two pressure boundaries, TRT, f32 and software f16s, incoming, outgoing, rho, u and the payload") {
    const std::vector<m13::LatSpec> lats = {{"d2q9", {66, 18, 1}}, {"d3q19", {34, 10, 10}}};
    for (const m13::LatSpec& lat : lats)
        for (const md::Elem storage : {md::Elem::f32, md::Elem::f16s}) {
            const m13::Row row = pressure_row(lat, false, false, false, storage, m13::Coll::trt);
            m13::HostState hs = channel_state(lat, 1.0f + 5e-4f, 1.0f - 5e-4f);
            stir(hs);
            check_pair_with_payload(row, hs);
        }
}

TEST_CASE("negative control: the production with boundary.pressure against the reference without it differs at t = 1") {
    const m13::LatSpec lat = {"d2q9", {66, 18, 1}};
    const m13::Row row = pressure_row(lat, false, false, false, md::Elem::f32, m13::Coll::trt);
    m13::HostState hs = channel_state(lat, 1.0f + 5e-4f, 1.0f - 5e-4f);
    stir(hs);
    INFO("row: " << m13::label(row));
    m13::Pair p(row, hs, md::InitFault::none, md::InitFault::none, {}, true);
    p.setup();
    p.run_to(1);
    const std::size_t incoming = p.incoming_diff();
    const std::size_t outgoing = p.outgoing_diff();
    MESSAGE("at t = 1 the incoming views differ in " << incoming << " elements, the outgoing views in " << outgoing);
    CHECK(incoming + outgoing > 0);
}

TEST_CASE("(a') complete: the one_step rows of the matrix with boundary.pressure, moving walls and equilibrium cells, in-place equals two-array, payload included") {
    std::vector<m13::Row> rows;
    for (const char* n : {"d2q9", "d3q19"}) rows.push_back(pressure_row(m13::lat_spec(n), true, true, true, md::Elem::f32, m13::Coll::trt));
    for (const char* n : {"d3q15", "d3q27"}) rows.push_back(pressure_row(m13::lat_spec(n), true, false, true, md::Elem::f16s, m13::Coll::srt));
    CHECK(rows.size() == 4u);
    for (const m13::Row& row : rows) {
        m13::HostState hs = m13::make_state(row.lat, m13::Fractions{0.15, 0.03, 0.03, 0.03, true});
        pressure_densities(hs);
        check_pair_with_payload(row, hs);
    }
}
