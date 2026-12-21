#include <doctest/doctest.h>

#include <cstdint>
#include <exception>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "m12c_rig.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm_m12c;
using turbolbm_m12b::config16;

namespace {

using turbolbm::test::lines_of;

}

TEST_CASE("set_parameter refuses non-integral or out-of-range i32 and overflowing f32 values, state unchanged") {
    struct R {
        float probe_int;
        std::vector<std::byte> f;
    };
    const auto drive = [](bool with_refusals) {
        ProbeRig p;
        sm::Driver& d = p.r.drv;
        d.set_parameter("probe_n", {7.0});
        d.set_parameter("body_force", {2e-4, 0.0, 0.0});
        d.setup();
        d.run(2, "lean");
        if (with_refusals) {
            const auto refused = [&](const std::string& what, const std::string& name, const std::function<void()>& f) {
                const Thrown t = catch_error(f);
                INFO(what << " -> " << (t.thrown ? t.what : std::string("nothing thrown")));
                REQUIRE(t.thrown);
                CHECK((t.kind == turbolbm::ErrorKind::Configuration));
                CHECK(contains(t.what, name));
            };
            refused("i32 2.5", "probe_n", [&] { d.set_parameter("probe_n", {2.5}); });
            refused("i32 1e10", "probe_n", [&] { d.set_parameter("probe_n", {1e10}); });
            refused("f32 1e39", "body_force", [&] { d.set_parameter("body_force", {1e39, 0.0, 0.0}); });
            refused("f32 -1e39", "body_force", [&] { d.set_parameter("body_force", {0.0, -1e39, 0.0}); });
            refused("table with a 1e39 point", "body_force", [&] { d.set_parameter("body_force", make_table({0.0, 10.0}, {{0.0, 0.0, 0.0}, {1e39, 0.0, 0.0}})); });
        }
        d.run(1, "writing");
        return R{uniform_value(d.read_field("probe_int")), d.read_field("f")};
    };
    const R a = drive(true);
    const R b = drive(false);
    CHECK(a.probe_int == 7.5f);
    CHECK(a.probe_int == b.probe_int);
    CHECK(differing(a.f, b.f) == 0);
}

TEST_CASE("set_parameter between steps: a different value invalidates the derived fields of the driver time, an equal one does not") {
    md::ModuleRegistry reg = probe_registry();
    SUBCASE("automatic read: a different value forms the field again, equal to a fresh driver with the new value from the start") {
        Rig a(reg, probe_config(), Sched::computed, false);
        a.drv.setup();
        a.drv.run(3, "lean");
        CHECK(uniform_value(a.drv.read("probe_scalar")) == 0.25f);
        CHECK(a.drv.finish().moments_passes == 1);
        CHECK(vtime(a.drv, "probe_scalar") == 3);

        a.drv.set_parameter("probe_p", {2.0});
        CHECK(vtime(a.drv, "probe_scalar") != 3);
        CHECK(vtime(a.drv, "rho") != 3);
        const std::vector<std::byte> ps = a.drv.read("probe_scalar");
        const std::vector<std::byte> rho = a.drv.read("rho");
        const std::vector<std::byte> u = a.drv.read("u");
        CHECK(a.drv.finish().moments_passes == 1);
        CHECK(vtime(a.drv, "probe_scalar") == 3);
        CHECK(uniform_value(ps) == 2.0f);

        md::ModelConfig cfg = probe_config();
        cfg.params["probe_p"] = md::ParamValue{{2.0}, false};
        Rig b(reg, cfg, Sched::computed, false);
        b.drv.setup();
        b.drv.run(3, "lean");
        CHECK(differing(ps, b.drv.read("probe_scalar")) == 0);
        CHECK(differing(rho, b.drv.read("rho")) == 0);
        CHECK(differing(u, b.drv.read("u")) == 0);
    }
    SUBCASE("the table overload: replacing a table invalidates too, and the automatic read equals a fresh driver with that table") {
        const sm::ParamTable table = make_table({0.0, 10.0}, {{0.0}, {4.0}});
        Rig a(reg, probe_config(), Sched::computed, false);
        a.drv.setup();
        a.drv.run(3, "lean");
        CHECK(uniform_value(a.drv.read("probe_scalar")) == 0.25f);
        (void)a.drv.finish();
        a.drv.set_parameter("probe_p", table);
        CHECK(vtime(a.drv, "probe_scalar") != 3);
        const std::vector<std::byte> ps = a.drv.read("probe_scalar");
        const std::vector<std::byte> rho = a.drv.read("rho");
        CHECK(a.drv.finish().moments_passes == 1);
        CHECK(uniform_value(ps) == static_cast<float>(sm::evaluate(table, 3)[0]));

        Rig b(reg, probe_config(), Sched::computed, false);
        b.drv.set_parameter("probe_p", table);
        b.drv.setup();
        b.drv.run(3, "lean");
        CHECK(differing(ps, b.drv.read("probe_scalar")) == 0);
        CHECK(differing(rho, b.drv.read("rho")) == 0);

        Rig c(reg, probe_config(), Sched::computed, false, sm::ReadPolicy::strict);
        c.drv.setup();
        CHECK(vtime(c.drv, "probe_scalar") == 0);
        c.drv.set_parameter("probe_p", table);
        const Thrown t = catch_error([&] { (void)c.drv.read("probe_scalar"); });
        REQUIRE(t.thrown);
        CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
    }
    SUBCASE("the same value: the field stays valid and no pass is launched") {
        Rig a(reg, probe_config(), Sched::computed, false);
        a.drv.setup();
        a.drv.run(3, "lean");
        const std::vector<std::byte> first = a.drv.read("probe_scalar");
        (void)a.drv.finish();
        a.drv.set_parameter("probe_p", {0.25});
        CHECK(vtime(a.drv, "probe_scalar") == 3);
        const std::vector<std::byte> second = a.drv.read("probe_scalar");
        CHECK(a.drv.finish().moments_passes == 0);
        CHECK(differing(first, second) == 0);
    }
    SUBCASE("strict policy at time 0, valid after setup(): a different value makes the read fail, the same value does not") {
        Rig a(reg, probe_config(), Sched::computed, false, sm::ReadPolicy::strict);
        a.drv.setup();
        CHECK(vtime(a.drv, "probe_scalar") == 0);
        a.drv.set_parameter("probe_p", {0.25});
        CHECK_NOTHROW((void)a.drv.read("probe_scalar"));
        a.drv.set_parameter("probe_p", {3.0});
        const Thrown t = catch_error([&] { (void)a.drv.read("probe_scalar"); });
        REQUIRE(t.thrown);
        CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
        CHECK(contains(t.what, "probe_scalar"));
    }
}

TEST_CASE("set_parameter inside on_sample is an invalid-argument error naming its requirement code") {
    ProbeRig p;
    sm::Driver& d = p.r.drv;
    sm::Consumer c;
    c.name = "setter";
    c.fields = {"rho"};
    c.start = 0;
    c.every = 0;
    c.on_sample = [](sm::Driver& dd, std::uint64_t) { dd.set_parameter("probe_p", {1.0}); };
    d.add_consumer(c);
    d.setup();
    const Thrown t = catch_error([&] { d.run(2); });
    REQUIRE(t.thrown);
    CHECK((t.kind == turbolbm::ErrorKind::InvalidArgument));
    CHECK(contains(t.what, "ARCH-41"));
}

TEST_CASE("describe() after a callback has thrown returns the text of before the run") {
    ProbeRig p;
    sm::Driver& d = p.r.drv;
    sm::Consumer c;
    c.name = "boom";
    c.fields = {"rho"};
    c.start = 0;
    c.every = 0;
    c.on_sample = [](sm::Driver&, std::uint64_t) { throw std::runtime_error("callback failed"); };
    d.add_consumer(c);
    const std::string before = d.describe();
    d.setup();
    bool thrown = false;
    try {
        d.run(2);
    } catch (const std::exception&) {
        thrown = true;
    }
    REQUIRE(thrown);
    std::string after;
    CHECK_NOTHROW(after = d.describe());
    CHECK(after == before);
}

TEST_CASE("Driver::describe() with two consumers and work group 32 differs from the text without them in exactly the consumers line") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    be::Device& dev = be::test_device();
    const md::ModelConfig cfg = config16();
    sm::DriverOptions opt;
    opt.work_group = 32;
    sm::BuiltModel built_a = sm::build_model(dev, reg, cfg);
    sm::Driver a(dev, built_a, turbolbm_m12b::computed_schedule(reg, built_a), opt);
    sm::BuiltModel built_b = sm::build_model(dev, reg, cfg);
    sm::Driver b(dev, built_b, turbolbm_m12b::computed_schedule(reg, built_b), opt);
    sm::Consumer probe;
    probe.name = "probe";
    probe.fields = {"rho"};
    probe.start = 0;
    probe.every = 10;
    sm::Consumer viz;
    viz.name = "viz";
    viz.fields = {"rho", "u"};
    viz.start = 2;
    viz.every = 4;
    (void)b.add_consumer(probe);
    (void)b.add_consumer(viz);

    const std::string ta = a.describe(), tb = b.describe();
    CHECK(contains(ta, ", work group 32\n"));
    CHECK(contains(tb, ", work group 32\n"));
    CHECK(contains(ta, "\nconsumers: none\n"));
    const std::vector<std::string> la = lines_of(ta), lb = lines_of(tb);
    REQUIRE(la.size() == lb.size());
    std::vector<std::string> differing_lines;
    for (std::size_t i = 0; i < la.size(); ++i)
        if (la[i] != lb[i]) differing_lines.push_back(lb[i]);
    REQUIRE(differing_lines.size() == 1);
    const std::string& line = differing_lines[0];
    CHECK(line.rfind("consumers: ", 0) == 0);
    CHECK(contains(line, "probe"));
    CHECK(contains(line, "start 0 every 10"));
    CHECK(contains(line, "viz"));
    CHECK(contains(line, "start 2 every 4"));
    CHECK(contains(line, "rho"));
    CHECK(b.describe() == tb);
}
