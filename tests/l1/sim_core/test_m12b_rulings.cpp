#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "m12b_rig.hpp"

using namespace turbolbm_m12b;

TEST_CASE("run(n, class) counts writing_steps for a writing class") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();
    {
        Rig r(reg, cfg);
        r.drv.setup();
        r.drv.run(7, "writing");
        const sm::RunStats st = r.drv.finish();
        CHECK(st.writing_steps == 7);
        CHECK(st.steps == 7);
    }
    {
        Rig r(reg, cfg);
        r.drv.setup();
        r.drv.run(7, "lean");
        const sm::RunStats st = r.drv.finish();
        CHECK(st.writing_steps == 0);
        CHECK(st.steps == 7);
    }
}

TEST_CASE("an exception of on_sample leaves run, the driver stays usable, the consumer counts as served") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();
    Rig r(reg, cfg);

    std::vector<std::uint64_t> calls;
    std::uint64_t step_at_throw = 0;
    sm::Consumer c;
    c.name = "thrower";
    c.fields = {"rho"};
    c.start = 1;
    c.every = 5;
    c.on_sample = [&](sm::Driver& d, std::uint64_t t) {
        calls.push_back(t);
        if (t == 6) {
            step_at_throw = d.step();
            throw std::runtime_error("on_sample failed at 6");
        }
    };
    r.drv.add_consumer(c);
    r.drv.setup();
    CHECK_THROWS_AS(r.drv.run(12), std::runtime_error);
    CHECK(calls == std::vector<std::uint64_t>{1, 6});
    CHECK(step_at_throw > 0);
    CHECK(r.drv.step() == step_at_throw);

    CHECK_NOTHROW(r.drv.run(6));
    CHECK(r.drv.step() == step_at_throw + 6);
    const std::uint64_t now = r.drv.step();
    if (now < 17) CHECK_NOTHROW(r.drv.run(17 - now));
    CHECK(calls == std::vector<std::uint64_t>{1, 6, 11, 16});
    CHECK(nonzero(r.drv.read_field("f")) > 0);
}

namespace {

md::ModuleRegistry registry_without_moments_outputs() {
    md::ModuleRegistry all;
    all.load_tree(turbolbm_m08::modules_root());
    md::ModuleRegistry out;
    for (const std::string& n : all.names()) {
        md::Module m = *all.find(n);
        if (n == "output.fields")
            for (md::FragmentDecl& f : m.fragments) f.flavours = md::FlavourSet{0b010};
        out.add(std::move(m));
    }
    return out;
}

}

TEST_CASE("a read that the moments sequence cannot bring up to date is InvalidArgument naming the field") {
    const md::ModuleRegistry reg = registry_without_moments_outputs();
    Rig r(reg, config16());
    r.drv.setup();
    r.drv.run(3, "lean");
    try {
        (void)r.drv.read("rho");
        FAIL("read(rho) did not throw although no fragment writes rho in moments-only");
    } catch (const turbolbm::Error& e) {
        CHECK((e.kind() == turbolbm::ErrorKind::InvalidArgument));
        CHECK(contains(e.what(), "rho"));
    }
    CHECK(r.drv.step() == 3);
}

TEST_CASE("a read before the end of run serves the due consumer, run(0) adds no pass") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();
    Rig r(reg, cfg);

    std::vector<std::uint64_t> calls;
    sm::Consumer c;
    c.name = "at5";
    c.fields = {"rho"};
    c.start = 5;
    c.every = 5;
    c.on_sample = [&](sm::Driver&, std::uint64_t t) { calls.push_back(t); };
    r.drv.add_consumer(c);
    r.drv.setup();
    (void)r.drv.finish();
    r.drv.run(5);
    const std::vector<std::byte> rho = r.drv.read("rho");
    CHECK(nonzero(rho) > 0);
    const sm::RunStats st = r.drv.finish();
    CHECK(st.moments_passes == 1);
    r.drv.run(0);
    const sm::RunStats st2 = r.drv.finish();
    CHECK(st2.moments_passes == 0);
    CHECK(calls == std::vector<std::uint64_t>{5});
}
