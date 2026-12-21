#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "restart/pressure_restart_rig.hpp"

using namespace turbolbm_m18c;
namespace m13 = turbolbm_m13b;

namespace {

struct Shape {
    const char* lat;
    std::uint64_t t0;
};

m13::HostState pressure_state(const m13::LatSpec& lat, double pressure_fraction) {
    m13::HostState hs = m13::make_state(lat, m13::Fractions{0.15, 0.0, pressure_fraction, 0.0, false});
    turbolbm_m17d::pressure_densities(hs);
    return hs;
}

}

TEST_CASE("restore into a driver set up with another geometry continues bit-equal to the original: pressure boundary, D2Q9 and D3Q19 f32 one_step") {
    for (const Shape& sh : {Shape{"d2q9", 5}, Shape{"d3q19", 6}}) {
        const m13::LatSpec& lat = m13::lat_spec(sh.lat);
        Case c;
        c.row = turbolbm_m17d::pressure_row(lat, false, false, false);
        c.module = kInplace;
        INFO("case: " << c.name() << ", t0 = " << sh.t0);
        const m13::HostState hs = pressure_state(lat, 0.05);
        const m13::HostState other = pressure_state(lat, 0.09);
        const std::vector<std::uint64_t> list = turbolbm_m17d::outlet_list(hs), list_other = turbolbm_m17d::outlet_list(other);
        REQUIRE(!list.empty());
        REQUIRE(!list_other.empty());
        REQUIRE(list != list_other);

        const std::unique_ptr<Side> a = make_side(c);
        a->load(hs);
        a->drv->setup();
        a->drv->run(sh.t0, "lean");
        const sm::RawState s = a->drv->raw_state();
        const Continuation ca = continue_run(*a);

        const std::unique_ptr<Side> t = make_side(c);
        t->load(other);
        t->drv->setup();
        t->drv->run(3, "lean");
        CHECK(payload_of(*t).size() == 3u * list_other.size());
        CHECK_NOTHROW(t->drv->restore(s));
        CHECK(payload_of(*t).size() == 3u * list.size());
        CHECK(raw_state_diff(s, t->drv->raw_state()) == 0);
        check_equal(ca, continue_run(*t));
    }
}

TEST_CASE("warnings at a restore: a state with an inert pressure cell restores into a strict driver, warnings() holds the warning once") {
    const m13::LatSpec& lat = m13::lat_spec("d2q9");
    Case c;
    c.row = turbolbm_m17d::pressure_row(lat, false, false, false);
    c.module = kInplace;

    m13::HostState hs = pressure_state(lat, 0.05);
    const std::uint64_t inert = 5u + 24u * 5u;
    for (const std::uint64_t m : turbolbm_m17d::neighbours_of(hs, inert)) hs.kind[m] = m13::Kind::wall;
    hs.kind[inert] = m13::Kind::pressure;
    hs.rho[inert] = 1.0f;
    const std::vector<std::string> expected = turbolbm_m17d::inert_warnings(hs);
    REQUIRE(expected.size() == 1);
    REQUIRE(!turbolbm_m17d::outlet_list(hs).empty());

    const m13::HostState clean = pressure_state(lat, 0.05);
    REQUIRE(turbolbm_m17d::inert_warnings(clean).empty());

    const std::unique_ptr<Side> a = make_side(c);
    a->load(hs);
    a->drv->setup();
    CHECK(a->drv->warnings() == expected);
    a->drv->run(4, "lean");
    const sm::RawState s = a->drv->raw_state();

    sm::DriverOptions strict;
    strict.checks = sm::CheckPolicy::strict;
    Side t(config_of_case(c), md::InitFault::none, strict);
    t.load(clean);
    REQUIRE_NOTHROW(t.drv->setup());
    CHECK(t.drv->warnings().empty());
    CHECK_NOTHROW(t.drv->restore(s));
    CHECK(t.drv->warnings() == expected);
    CHECK(raw_state_diff(s, t.drv->raw_state()) == 0);
    CHECK_NOTHROW(t.drv->run(2, "lean"));
}
