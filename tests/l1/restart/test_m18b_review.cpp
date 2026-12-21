#include <doctest/doctest.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "restart/geometry_rig.hpp"
#include "sim_core/m12b_rig.hpp"
#include "sparse/m17a_rig.hpp"

using namespace turbolbm_m18;

namespace {

struct Thrown {
    bool thrown = false;
    turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
    std::string what;
};

Thrown catch_error(const std::function<void()>& f) {
    Thrown t;
    try {
        f();
    } catch (const turbolbm::Error& e) {
        t.thrown = true;
        t.kind = e.kind();
        t.what = e.what();
    }
    return t;
}

void use_computed_schedule(Side& s, sm::ReadPolicy policy) {
    s.drv.reset();
    sm::DriverOptions o;
    o.read_policy = policy;
    s.drv = std::make_unique<sm::Driver>(be::test_device(), *s.built, turbolbm_m12b::computed_schedule(modules(), *s.built), o);
}

Case d3q19_one_step() {
    Case c;
    c.row = Row{lat_spec("d3q19"), Coll::srt, md::Elem::f32, md::WallMode::one_step};
    return c;
}

}

TEST_CASE("a geometry change invalidates the derived fields of the driver time: the automatic read forms rho again, the strict read refuses") {
    const Case c = d3q19_one_step();
    const HostState h0 = make_state(c.row.lat);
    const HostState h1 = with_kinds(h0, flips_and_isolated(h0, 20261124));
    const std::vector<std::uint64_t> cells = newly_updated(h0, h1);
    REQUIRE(!cells.empty());
    const std::vector<float> values = weight_values(*h0.L, cells.size());
    SUBCASE("automatic read policy: after a writing step the field is valid at the driver time; after the change a read gives the moments of the changed populations") {
        const std::unique_ptr<Side> s = make_side(c);
        use_computed_schedule(*s, sm::ReadPolicy::automatic);
        s->load(h0);
        s->drv->setup();
        s->drv->run(3, "lean");
        s->drv->run(1, "writing");
        const std::vector<float> before = turbolbm_m09b::floats_of(s->drv->read("rho"));
        REQUIRE(s->drv->valid_time("rho").has_value());
        CHECK(*s->drv->valid_time("rho") == s->drv->step());
        change(*s, h1, cells, values);
        const std::vector<float> after = turbolbm_m09b::floats_of(s->drv->read("rho"));
        const std::size_t diff = silent_diff(before, after);
        MESSAGE("rho elements that changed with the geometry: " << diff);
        CHECK(diff > 0);
    }
    SUBCASE("strict read policy: valid after setup() at time 0, not valid after the change") {
        std::unique_ptr<Side> s = make_side(c);
        use_computed_schedule(*s, sm::ReadPolicy::strict);
        s->load(h0);
        s->drv->setup();
        REQUIRE(s->drv->valid_time("rho").has_value());
        CHECK(*s->drv->valid_time("rho") == 0);
        CHECK(!catch_error([&] { (void)s->drv->read("rho"); }).thrown);
        change(*s, h1, cells, values);
        const std::optional<std::uint64_t> v = s->drv->valid_time("rho");
        CHECK((!v.has_value() || *v != s->drv->step()));
        const Thrown t = catch_error([&] { (void)s->drv->read("rho"); });
        REQUIRE(t.thrown);
        CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
    }
}

TEST_CASE("change_cells refuses a model with a cell-type rule group and no sparse field: Configuration") {
    const std::string toml = std::string(R"toml(
[module]
name     = "test.rulegroup"
requires = ["boundary.wall", "velocity:f"]

[[celltype]]
name   = "rg_near"
width  = 1
values = ["clear", "set"]
rule   = )toml") + turbolbm_m17a::kNearWallRule + "\n";
    turbolbm_m17a::TempTree tmp("l1_m18b_rule");
    turbolbm::model::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    reg.add(turbolbm_m17a::write_and_parse(tmp, "rulegroup", toml));
    sm::BuiltModel built = sm::build_model(be::test_device(), reg, turbolbm_m17a::config("d2q9", {8, 6, 1}, {"test.rulegroup"}));
    for (const turbolbm::model::FieldSpec& f : built.registry.fields.fields()) CHECK((f.kind != turbolbm::model::FieldKind::sparse));
    sm::Driver drv(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), sm::DriverOptions{});
    const std::vector<std::byte> words = drv.read_field("celltype");
    const Thrown t = catch_error([&] { drv.change_cells(words, {}); });
    REQUIRE(t.thrown);
    CHECK((t.kind == turbolbm::ErrorKind::Configuration));
}

TEST_CASE("change_cells refuses a cell index out of range, and a change before the first setup() (InvalidArgument naming its requirement code)") {
    const Case c = d3q19_one_step();
    const HostState h0 = make_state(c.row.lat);
    const HostState h1 = with_kinds(h0, flips_and_isolated(h0, 20261124));
    const std::vector<std::uint64_t> cells = newly_updated(h0, h1);
    REQUIRE(cells.size() > 1);
    const std::vector<float> values = weight_values(*h0.L, cells.size());
    SUBCASE("a cell index out of range, in place of a cell of the list: the state is unchanged") {
        const std::unique_ptr<Side> s = make_side(c);
        s->load(h0);
        s->drv->setup();
        s->drv->run(3, "lean");
        const sm::RawState before = s->drv->raw_state();
        for (const std::uint64_t bad : {h0.n_cells, h0.n_cells + 5, std::uint64_t{1} << 40}) {
            INFO("index " << bad);
            std::vector<std::uint64_t> list = cells;
            list.front() = bad;
            const Thrown t = catch_error([&] { change(*s, h1, list, values); });
            REQUIRE(t.thrown);
            CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
        }
        CHECK(raw_state_diff(before, s->drv->raw_state()) == 0);
        change(*s, h1, cells, values);
        CHECK(s->drv->step() == 3);
    }
    SUBCASE("before the first setup(): InvalidArgument, the message names its requirement code; after setup() the same call is accepted") {
        const std::unique_ptr<Side> s = make_side(c);
        s->load(h0);
        const Thrown t = catch_error([&] { change(*s, h1, cells, values); });
        REQUIRE(t.thrown);
        CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
        CHECK(t.what.find("MEM-20") != std::string::npos);
        s->drv->setup();
        change(*s, h1, cells, values);
        CHECK(s->drv->step() == 0);
    }
}

TEST_CASE("a geometry change at step 0, right after setup(), against the reference: D3Q19 f32 one_step, views to t = 6") {
    const Row row = geometry_rows(md::WallMode::one_step)[2];
    const HostState hs = make_state(row.lat);
    std::vector<Event> events;
    events.push_back(Event{0, random_flips(hs, 0.12, 20261123, false), "12 % of the fluid and wall cells flip at time 0"});
    GeoRun g(row, hs);
    CHECK(run_geometry_script(g, events, 6, false) == 0);
}
