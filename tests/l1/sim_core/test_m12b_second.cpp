#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "m12b_rig.hpp"

using namespace turbolbm_m12b;

namespace {

long long vtime_or_refused(const sm::Driver& d, const std::string& field) {
    try {
        return vtime(d, field);
    } catch (const turbolbm::Error& e) {
        return e.kind() == turbolbm::ErrorKind::InvalidArgument ? -2 : -3;
    }
}

}

TEST_CASE("with derived_outputs {rho} rho is valid after a writing step and u never") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    md::ModelConfig cfg = config16();
    cfg.derived_outputs = {"rho"};
    Rig r(reg, cfg);
    for (const md::KernelInfo& k : r.built.source.kernels)
        if (k.role == md::KernelRole::fused)
            for (const md::KernelArg& a : k.args) {
                CAPTURE(k.name);
                CHECK_FALSE((a.src.kind == md::ArgSource::Kind::field && a.src.name == "u"));
            }
    r.drv.setup();
    r.drv.run(3, "lean");
    r.drv.run(1, "writing");
    CHECK(vtime(r.drv, "rho") == 3);
    const long long u = vtime_or_refused(r.drv, "u");
    CHECK(u != 3);
    CHECK(u != 0);
}

TEST_CASE("validity follows ScheduledPass::writes, not the buffer arguments of the kernel") {
    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();
    sm::BuiltModel built = sm::build_model(dev, reg, cfg);
    sm::Schedule s = computed_schedule(reg, built);
    const auto strip = [](std::vector<sm::ScheduledPass>& v) {
        for (sm::ScheduledPass& p : v) p.writes.erase(std::remove(p.writes.begin(), p.writes.end(), "rho"), p.writes.end());
    };
    strip(s.setup);
    strip(s.moments);
    for (sm::StepClass& c : s.steps) strip(c.passes);
    sm::Driver drv(dev, built, s);
    turbolbm_m09b::load_state(drv, built, random_walled_16(built));
    drv.setup();
    drv.run(3, "lean");
    drv.run(1, "writing");
    CHECK(vtime(drv, "u") == 3);
    CHECK(vtime(drv, "rho") != 3);
    CHECK(vtime(drv, "rho") == -1);
}

TEST_CASE("populations inside a callback only at the driver time of the sample") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();

    SUBCASE("sample served before the step (end of run: driver time equals t)") {
        Rig r(reg, cfg);
        std::size_t f_bytes = 0, view_floats = 0;
        std::uint64_t calls = 0;
        sm::Consumer c;
        c.name = "pre";
        c.fields = {"rho"};
        c.start = 5;
        c.every = 0;
        c.on_sample = [&](sm::Driver& d, std::uint64_t t) {
            ++calls;
            CHECK(d.step() == t);
            f_bytes = d.read_field("f").size();
            view_floats = d.incoming("f").size();
        };
        r.drv.add_consumer(c);
        r.drv.setup();
        CHECK_NOTHROW(r.drv.run(5));
        CHECK(calls == 1);
        CHECK(f_bytes > 0);
        CHECK(view_floats == 19u * 4096u);
    }
    SUBCASE("sample served after the step (driver time is t + 1): InvalidArgument naming the field, t and the driver time") {
        Rig r(reg, cfg);
        std::string what_f, what_in;
        turbolbm::ErrorKind kind_f = turbolbm::ErrorKind::Internal, kind_in = turbolbm::ErrorKind::Internal;
        sm::Consumer c;
        c.name = "post";
        c.fields = {"rho"};
        c.start = 17;
        c.every = 0;
        c.on_sample = [&](sm::Driver& d, std::uint64_t) {
            try {
                (void)d.read_field("f");
                kind_f = turbolbm::ErrorKind::Internal;
            } catch (const turbolbm::Error& e) {
                kind_f = e.kind();
                what_f = e.what();
            }
            try {
                (void)d.incoming("f");
                kind_in = turbolbm::ErrorKind::Internal;
            } catch (const turbolbm::Error& e) {
                kind_in = e.kind();
                what_in = e.what();
            }
        };
        r.drv.add_consumer(c);
        r.drv.setup();
        CHECK_NOTHROW(r.drv.run(20));
        CHECK((kind_f == turbolbm::ErrorKind::InvalidArgument));
        CHECK((kind_in == turbolbm::ErrorKind::InvalidArgument));
        for (const std::string* w : {&what_f, &what_in}) {
            CAPTURE(*w);
            CHECK(contains(*w, "f"));
            CHECK(contains(*w, "17"));
            CHECK(contains(*w, "18"));
        }
        CHECK(r.drv.step() == 20);
    }
}
