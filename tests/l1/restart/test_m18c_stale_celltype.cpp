#include <doctest/doctest.h>

#include <functional>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "restart/pressure_restart_rig.hpp"

using namespace turbolbm_m18;
namespace m13 = turbolbm_m13b;

namespace {

const std::string kPrefix = "[ARCH-47] cell types written after setup(); call setup() again";

void expect_refused(const std::string& what, const std::function<void()>& f) {
    INFO("call: " << what);
    try {
        f();
        FAIL_CHECK("expected a turbolbm::Error, none thrown");
    } catch (const turbolbm::Error& e) {
        CHECK((e.kind() == turbolbm::ErrorKind::InvalidArgument));
        CHECK(std::string(e.what()).rfind(kPrefix, 0) == 0);
    }
}

void expect_refused_all(Side& s, const std::vector<std::byte>& words) {
    sm::Driver& d = *s.drv;
    expect_refused("run", [&] { d.run(1, "lean"); });
    expect_refused("incoming", [&] { (void)d.incoming("f"); });
    expect_refused("outgoing", [&] { (void)d.outgoing("f"); });
    expect_refused("raw_state", [&] { (void)d.raw_state(); });
    expect_refused("change_cells", [&] { d.change_cells(words, {}); });
}

void expect_usable(Side& s) {
    sm::Driver& d = *s.drv;
    CHECK_NOTHROW(d.run(1, "lean"));
    CHECK_NOTHROW((void)d.incoming("f"));
    CHECK_NOTHROW((void)d.outgoing("f"));
    CHECK_NOTHROW((void)d.raw_state());
}

void check_model(const Case& c, const m13::HostState& before, const m13::HostState& after, std::size_t entries_after) {
    INFO("case: " << c.name());
    const std::unique_ptr<Side> s = make_side(c);
    s->load(before);
    s->drv->setup();
    s->drv->run(2, "lean");
    const sm::RawState earlier = s->drv->raw_state();
    const std::vector<std::byte> words = s->drv->read_field("celltype");

    CHECK_NOTHROW(s->load(after));
    expect_refused_all(*s, words);

    CHECK_NOTHROW(s->drv->restore(earlier));
    expect_usable(*s);

    CHECK_NOTHROW(s->load(after));
    expect_refused_all(*s, words);
    CHECK_NOTHROW(s->drv->setup());
    expect_usable(*s);
    CHECK_NOTHROW(s->drv->run(2, "lean"));
    if (entries_after != 0) CHECK(s->drv->read_field("outlet_u_prev").size() == 3u * entries_after * sizeof(float));
}

}

TEST_CASE("cell types written after setup(): the pressure model (sparse field) refuses until setup() or restore()") {
    const m13::LatSpec& lat = m13::lat_spec("d2q9");
    Case c;
    c.row = turbolbm_m17d::pressure_row(lat, false, false, false);
    c.module = kInplace;
    m13::HostState a = m13::make_state(lat, m13::Fractions{0.15, 0.0, 0.05, 0.0, false});
    m13::HostState b = m13::make_state(lat, m13::Fractions{0.15, 0.0, 0.09, 0.0, false});
    turbolbm_m17d::pressure_densities(a);
    turbolbm_m17d::pressure_densities(b);
    const std::size_t ea = turbolbm_m17d::outlet_list(a).size(), eb = turbolbm_m17d::outlet_list(b).size();
    REQUIRE(ea > 0);
    REQUIRE(eb > 0);
    REQUIRE(ea != eb);
    check_model(c, a, b, eb);
}

TEST_CASE("cell types written after setup(): the model with boundary.moving_wall (rule group, no sparse field) refuses until setup() or restore()") {
    const m13::LatSpec& lat = m13::lat_spec("d2q9");
    Case c;
    c.row = m13::Row{lat, m13::Coll::srt, md::Elem::f32, md::WallMode::one_step};
    c.row.moving = true;
    c.module = kInplace;
    const m13::HostState a = m13::make_state(lat, m13::Fractions{0.15, 0.05, 0.0, 0.0, true});
    const m13::HostState b = m13::make_state(lat, m13::Fractions{0.25, 0.05, 0.0, 0.0, true});
    check_model(c, a, b, 0);
}

TEST_CASE("cell types written after setup(): a model without sparse fields and rule groups is not affected") {
    const m13::LatSpec& lat = m13::lat_spec("d2q9");
    Case c;
    c.row = m13::Row{lat, m13::Coll::srt, md::Elem::f32, md::WallMode::one_step};
    c.module = kInplace;
    const m13::HostState a = m13::make_state(lat, m13::Fractions{0.15, 0.0, 0.0, 0.0, false});
    const m13::HostState b = m13::make_state(lat, m13::Fractions{0.25, 0.0, 0.0, 0.0, false});
    const std::unique_ptr<Side> s = make_side(c);
    s->load(a);
    s->drv->setup();
    s->drv->run(2, "lean");
    CHECK_NOTHROW(s->load(b));
    expect_usable(*s);
}
