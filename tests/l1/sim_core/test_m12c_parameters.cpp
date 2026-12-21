#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "m12c_rig.hpp"

using namespace turbolbm_m12c;
using turbolbm_m12b::config16;

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

float f32(double x) { return static_cast<float>(x); }

std::uint32_t bits(float x) { return turbolbm_m09b::bits_of(x); }

}

TEST_CASE("a table equals stepwise constants") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();
    const sm::ParamTable table = make_table({0.0, 10.0}, {{0.0, 0.0, 0.0}, {1e-4, 0.0, 0.0}});

    Rig a(reg, cfg);
    a.drv.set_parameter("body_force", table);
    a.drv.setup();
    a.drv.run(12);
    const std::vector<std::byte> f_a = a.drv.read_field("f");
    const std::vector<std::byte> u_a = a.drv.read("u");

    Rig b(reg, cfg);
    b.drv.set_parameter("body_force", sm::evaluate(table, 0));
    b.drv.setup();
    for (std::uint64_t t = 0; t < 12; ++t) {
        b.drv.set_parameter("body_force", sm::evaluate(table, t));
        b.drv.run(1);
    }
    b.drv.set_parameter("body_force", sm::evaluate(table, 12));
    const std::vector<std::byte> f_b = b.drv.read_field("f");
    const std::vector<std::byte> u_b = b.drv.read("u");
    CHECK(differing(f_a, f_b) == 0);
    CHECK(differing(u_a, u_b) == 0);
    CHECK(a.drv.step() == 12);
    CHECK(b.drv.step() == 12);

    Rig c(reg, cfg);
    c.drv.setup();
    c.drv.run(12);
    CHECK(differing(f_a, c.drv.read_field("f")) > 0);
}

TEST_CASE("a table survives setup(): the frames restart at 0 and the table is evaluated again from its start") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();
    const sm::ParamTable table = make_table({0.0, 10.0}, {{0.0, 0.0, 0.0}, {1e-4, 0.0, 0.0}});
    Rig a(reg, cfg);
    a.drv.set_parameter("body_force", table);
    a.drv.setup();
    a.drv.run(7);
    turbolbm_m09b::load_state(a.drv, a.built, turbolbm_m12b::random_walled_16(a.built));
    a.drv.setup();
    a.drv.run(12);
    const std::vector<std::byte> f_again = a.drv.read_field("f");
    Rig b(reg, cfg);
    b.drv.set_parameter("body_force", table);
    b.drv.setup();
    b.drv.run(12);
    CHECK(differing(f_again, b.drv.read_field("f")) == 0);
}

TEST_CASE("a second setup() without a new upload does not throw") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    Rig a(reg, config16());
    a.drv.setup();
    a.drv.run(3);
    CHECK_NOTHROW(a.drv.setup());
    CHECK_NOTHROW(a.drv.run(2));
}

TEST_CASE("the value the kernel sees: setup, writing steps and on-demand passes follow the table") {
    ProbeRig p;
    sm::Driver& d = p.r.drv;
    const sm::ParamTable table = make_table({0.0, 10.0, 25.0}, {{0.0}, {4.1}, {1.3}});
    d.set_parameter("probe_p", table);
    turbolbm_m08::Csv csv({"t", "table_value_double", "expected_float", "kernel_value", "frame"});

    d.setup();
    CHECK(vtime(d, "probe_scalar") == 0);
    float seen = uniform_value(d.read_field("probe_scalar"));
    CHECK(bits(seen) == bits(f32(sm::evaluate(table, 0)[0])));
    csv.row({0.0, sm::evaluate(table, 0)[0], f32(sm::evaluate(table, 0)[0]), seen, 0.0});
    CHECK(seen == 0.0f);

    for (std::uint64_t t = 0; t <= 30; ++t) {
        CAPTURE(t);
        d.run(1, "writing");
        REQUIRE(vtime(d, "probe_scalar") == static_cast<long long>(t));
        seen = uniform_value(d.read_field("probe_scalar"));
        const double want = sm::evaluate(table, t)[0];
        CHECK(bits(seen) == bits(f32(want)));
        CHECK(uniform_value(d.read_field("probe_int")) == 3.5f);
        csv.row({static_cast<double>(t), want, f32(want), seen, 1.0});
    }

    d.setup();
    d.run(7, "lean");
    seen = uniform_value(d.read("probe_scalar"));
    CHECK(bits(seen) == bits(f32(sm::evaluate(table, 7)[0])));
    csv.row({7.0, sm::evaluate(table, 7)[0], f32(sm::evaluate(table, 7)[0]), seen, 2.0});
    d.run(33, "lean");
    seen = uniform_value(d.read("probe_scalar"));
    CHECK(bits(seen) == bits(f32(1.3)));
    csv.row({40.0, sm::evaluate(table, 40)[0], f32(sm::evaluate(table, 40)[0]), seen, 2.0});
    csv.write(turbolbm_m08::output_dir("m12c_param_series") / "param_series.csv");
}

TEST_CASE("set_parameter: a constant from the next frame on, replacing a table or a constant") {
    ProbeRig p;
    sm::Driver& d = p.r.drv;
    d.setup();
    CHECK(uniform_value(d.read_field("probe_scalar")) == 0.25f);
    d.run(3, "lean");
    d.run(1, "writing");
    CHECK(uniform_value(d.read_field("probe_scalar")) == 0.25f);
    d.set_parameter("probe_p", {2.5});
    d.run(1, "writing");
    CHECK(uniform_value(d.read_field("probe_scalar")) == 2.5f);
    CHECK(vtime(d, "probe_scalar") == 4);

    d.set_parameter("probe_p", make_table({0.0, 10.0}, {{0.0}, {8.0}}));
    d.run(1, "writing");
    CHECK(uniform_value(d.read_field("probe_scalar")) == f32(4.0));
    d.set_parameter("probe_p", {1.5});
    d.run(1, "writing");
    CHECK(uniform_value(d.read_field("probe_scalar")) == 1.5f);
    d.run(1, "writing");
    CHECK(uniform_value(d.read_field("probe_scalar")) == 1.5f);

    d.set_parameter("probe_q", {2.0});
    d.run(1, "writing");
    CHECK(uniform_value(d.read_field("probe_int")) == 4.0f);
    d.set_parameter("probe_n", {5.0});
    d.run(1, "writing");
    CHECK(uniform_value(d.read_field("probe_int")) == 6.0f);
}

TEST_CASE("set_parameter refusals: the error kind, module and parameter named, nothing changed") {
    md::ModelConfig cfg = probe_config();
    cfg.params["omega"] = md::ParamValue{{1.7}, true};
    ProbeRig p(cfg);
    sm::Driver& d = p.r.drv;
    d.set_parameter("probe_p", {1.5});
    d.setup();
    d.run(1, "writing");
    CHECK(uniform_value(d.read_field("probe_scalar")) == 1.5f);

    using K = turbolbm::ErrorKind;
    const auto expect = [&](const std::string& what, K kind, const std::vector<std::string>& words, const std::function<void()>& f) {
        const Thrown t = catch_error(f);
        INFO(what << " -> " << (t.thrown ? t.what : std::string("nothing thrown")));
        REQUIRE(t.thrown);
        CHECK((t.kind == kind));
        for (const std::string& w : words) CHECK(contains(t.what, w));
    };
    const sm::ParamTable ok_table = make_table({0.0, 10.0}, {{0.0}, {1.0}});

    expect("unknown parameter", K::InvalidArgument, {"no_such"}, [&] { d.set_parameter("no_such", {1.0}); });
    expect("unknown parameter, table", K::InvalidArgument, {"no_such"}, [&] { d.set_parameter("no_such", ok_table); });
    expect("a field is not a parameter", K::InvalidArgument, {"rho"}, [&] { d.set_parameter("rho", {1.0}); });

    expect("folded parameter", K::Configuration, {"omega"}, [&] { d.set_parameter("omega", {1.5}); });
    expect("folded parameter, table", K::Configuration, {"omega"}, [&] { d.set_parameter("omega", make_table({0.0, 10.0}, {{1.5}, {1.6}})); });

    expect("too many components", K::Configuration, {"probe_p"}, [&] { d.set_parameter("probe_p", {1.0, 2.0}); });
    expect("no component", K::Configuration, {"probe_p"}, [&] { d.set_parameter("probe_p", std::vector<double>{}); });
    expect("vec3 with one component", K::Configuration, {"body_force"}, [&] { d.set_parameter("body_force", {1e-4}); });
    expect("table with the wrong component count", K::Configuration, {"body_force"}, [&] { d.set_parameter("body_force", make_table({0.0, 10.0}, {{0.0, 0.0, 0.0}, {1e-4, 0.0}})); });
    expect("array with the wrong length", K::Configuration, {"probe_arr"}, [&] { d.set_parameter("probe_arr", {1.0, 2.0, 3.0}); });

    expect("above the closed range [0, 8]", K::Configuration, {"test.probe", "probe_p"}, [&] { d.set_parameter("probe_p", {8.5}); });
    expect("below the closed range", K::Configuration, {"test.probe", "probe_p"}, [&] { d.set_parameter("probe_p", {-0.5}); });
    expect("on the lower open bound of (0, 4)", K::Configuration, {"test.probe", "probe_q"}, [&] { d.set_parameter("probe_q", {0.0}); });
    expect("on the upper open bound of (0, 4)", K::Configuration, {"test.probe", "probe_q"}, [&] { d.set_parameter("probe_q", {4.0}); });
    expect("a table whose last point is on the open bound", K::Configuration, {"test.probe", "probe_q"}, [&] { d.set_parameter("probe_q", make_table({0.0, 10.0}, {{1.0}, {4.0}})); });
    expect("a table with a point in the middle outside the range", K::Configuration, {"test.probe", "probe_p"}, [&] { d.set_parameter("probe_p", make_table({0.0, 5.0, 10.0}, {{1.0}, {9.0}, {1.0}})); });
    expect("omega of collision.srt outside its range, folded is checked first", K::Configuration, {"omega"}, [&] { d.set_parameter("omega", {2.0}); });

    expect("not finite: NaN", K::Configuration, {"probe_p"}, [&] { d.set_parameter("probe_p", {kNaN}); });
    expect("not finite: infinity", K::Configuration, {"probe_p"}, [&] { d.set_parameter("probe_p", {kInf}); });
    expect("not finite in a table", K::Configuration, {"probe_p"}, [&] { d.set_parameter("probe_p", make_table({0.0, 10.0}, {{1.0}, {kNaN}})); });
    expect("not finite without a declared range", K::Configuration, {"body_force"}, [&] { d.set_parameter("body_force", {kNaN, 0.0, 0.0}); });

    expect("a table for an i32 parameter", K::Configuration, {"test.probe", "probe_n"}, [&] { d.set_parameter("probe_n", make_table({0.0, 10.0}, {{1.0}, {2.0}})); });
    expect("a table of one point for an i32 parameter", K::Configuration, {"test.probe", "probe_n"}, [&] { d.set_parameter("probe_n", make_table({0.0}, {{1.0}})); });

    expect("decreasing times", K::Configuration, {"probe_p"}, [&] { d.set_parameter("probe_p", make_table({10.0, 0.0}, {{1.0}, {2.0}})); });

    d.run(1, "writing");
    CHECK(uniform_value(d.read_field("probe_scalar")) == 1.5f);
    CHECK(uniform_value(d.read_field("probe_int")) == 3.5f);
    CHECK_NOTHROW(d.set_parameter("probe_q", {3.9}));
    CHECK_NOTHROW(d.set_parameter("probe_p", {8.0}));
    d.run(1, "writing");
    CHECK(uniform_value(d.read_field("probe_scalar")) == 8.0f);
    CHECK(uniform_value(d.read_field("probe_int")) == f32(3.0 + 0.5 * 3.9f));
}

TEST_CASE("set_parameter of the omega of collision.srt: the range of the manifest is open at 0 and 2") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    Rig r(reg, config16());
    for (const double bad : {0.0, 2.0, 2.5, -1.0}) {
        CAPTURE(bad);
        const Thrown t = catch_error([&] { r.drv.set_parameter("omega", {bad}); });
        REQUIRE(t.thrown);
        CHECK((t.kind == turbolbm::ErrorKind::Configuration));
        CHECK(contains(t.what, "omega"));
        CHECK(contains(t.what, "collision.srt"));
    }
    CHECK_NOTHROW(r.drv.set_parameter("omega", {1.2}));
    CHECK_NOTHROW(r.drv.set_parameter("omega", make_table({0.0, 100.0}, {{1.0}, {1.9}})));
}

TEST_CASE("an array parameter f32[4] reaches the kernel as the buffer of its values") {
    ProbeRig p;
    sm::Driver& d = p.r.drv;
    d.setup();
    CHECK(vtime(d, "probe_array") == 0);
    CHECK(uniform_value(d.read_field("probe_array")) == 4321.0f);
    d.run(1, "writing");
    CHECK(uniform_value(d.read_field("probe_array")) == 4321.0f);

    SUBCASE("ASSUMPTION: a constant replaces the buffer from the next frame on") {
        d.set_parameter("probe_arr", {5.0, 6.0, 7.0, 8.0});
        d.run(1, "writing");
        CHECK(uniform_value(d.read_field("probe_array")) == 8765.0f);
    }
    SUBCASE("a time table on an array parameter is a configuration error naming it") {
        const Thrown t = catch_error([&] { d.set_parameter("probe_arr", make_table({0.0, 10.0}, {{1.0, 2.0, 3.0, 4.0}, {5.0, 6.0, 7.0, 8.0}})); });
        REQUIRE(t.thrown);
        CHECK((t.kind == turbolbm::ErrorKind::Configuration));
        CHECK(contains(t.what, "probe_arr"));
        d.run(1, "writing");
        CHECK(uniform_value(d.read_field("probe_array")) == 4321.0f);
    }
    SUBCASE("a refused array value leaves the buffer as it was") {
        CHECK(catch_error([&] { d.set_parameter("probe_arr", {1.0, 2.0, 3.0}); }).thrown);
        CHECK(catch_error([&] { d.set_parameter("probe_arr", {1.0, 2.0, 3.0, kNaN}); }).thrown);
        d.run(1, "writing");
        CHECK(uniform_value(d.read_field("probe_array")) == 4321.0f);
    }
}

TEST_CASE("an array parameter without values or with the wrong length is refused when the driver is built") {
    md::ModuleRegistry reg = probe_registry();
    SUBCASE("no values") {
        md::ModelConfig cfg = probe_config();
        cfg.params.erase("probe_arr");
        const Thrown t = catch_error([&] { Rig r(reg, cfg, Sched::computed, false); });
        REQUIRE(t.thrown);
        CHECK(contains(t.what, "probe_arr"));
    }
    SUBCASE("three values for f32[4]") {
        md::ModelConfig cfg = probe_config();
        cfg.params["probe_arr"] = md::ParamValue{{1.0, 2.0, 3.0}, false};
        const Thrown t = catch_error([&] { Rig r(reg, cfg, Sched::computed, false); });
        REQUIRE(t.thrown);
        CHECK(contains(t.what, "probe_arr"));
    }
}
