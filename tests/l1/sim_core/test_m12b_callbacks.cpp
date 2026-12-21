#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "m12b_rig.hpp"

using namespace turbolbm_m12b;
using Times = std::vector<std::uint64_t>;

namespace {

sm::Consumer recorder(const std::string& name, std::vector<std::string> fields, std::uint64_t start, std::uint64_t every, Times& times) {
    sm::Consumer c;
    c.name = name;
    c.fields = std::move(fields);
    c.start = start;
    c.every = every;
    c.on_sample = [&times](sm::Driver&, std::uint64_t t) { times.push_back(t); };
    return c;
}

turbolbm::ErrorKind kind_of(const std::function<void()>& f, std::string* what = nullptr) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        if (what) *what = e.what();
        return e.kind();
    } catch (...) {
        FAIL_CHECK("threw something other than turbolbm::Error");
        return turbolbm::ErrorKind::Internal;
    }
    FAIL_CHECK("expected a turbolbm::Error, none thrown");
    return turbolbm::ErrorKind::Internal;
}

}

TEST_CASE("moments at an odd time") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    struct Case { md::Elem storage; md::WallMode wall; };
    const Case cases[] = {{md::Elem::f32, md::WallMode::one_step}, {md::Elem::f32, md::WallMode::implicit},
                          {md::Elem::f16s, md::WallMode::one_step}, {md::Elem::f16s, md::WallMode::implicit}};
    for (const Case& c : cases)
        for (const std::uint64_t T : {1u, 7u}) {
            INFO("storage " << (c.storage == md::Elem::f32 ? "f32" : "f16s software") << ", wall mode " << (c.wall == md::WallMode::one_step ? "one_step" : "implicit") << ", T " << T);
            const md::ModelConfig cfg = config16(c.storage, c.wall);

            Rig ref(reg, cfg);
            ref.drv.setup();
            ref.drv.run(T, "lean");
            ref.drv.run(1, "writing");
            const std::vector<std::byte> rho_ref = ref.drv.read_field("rho");
            const std::vector<std::byte> u_ref = ref.drv.read_field("u");
            CHECK(nonzero(rho_ref) > 0);

            Rig a(reg, cfg);
            a.drv.setup();
            a.drv.run(T);
            const std::vector<std::byte> rho_a = a.drv.read("rho");
            const std::vector<std::byte> u_a = a.drv.read("u");
            CHECK(differing(rho_a, rho_ref) == 0);
            CHECK(differing(u_a, u_ref) == 0);

            Rig b(reg, cfg);
            sm::Consumer cons;
            cons.name = "at_T";
            cons.fields = {"rho", "u"};
            cons.start = T;
            cons.every = 0;
            b.drv.add_consumer(cons);
            b.drv.setup();
            b.drv.run(T);
            CHECK(differing(b.drv.read_field("rho"), rho_ref) == 0);
            CHECK(differing(b.drv.read_field("u"), u_ref) == 0);
        }
}

TEST_CASE("split runs give the same samples") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();

    Times rho_one, u_one, rho_split, u_split;
    Rig one(reg, cfg);
    one.drv.add_consumer(recorder("rho", {"rho"}, 0, 5, rho_one));
    one.drv.add_consumer(recorder("u", {"u"}, 1, 3, u_one));
    one.drv.setup();
    one.drv.run(13);

    Rig split(reg, cfg);
    split.drv.add_consumer(recorder("rho", {"rho"}, 0, 5, rho_split));
    split.drv.add_consumer(recorder("u", {"u"}, 1, 3, u_split));
    split.drv.setup();
    split.drv.run(5);
    split.drv.run(0);
    split.drv.run(4);
    split.drv.run(4);

    CHECK(rho_one == Times{0, 5, 10});
    CHECK(u_one == Times{1, 4, 7, 10, 13});
    CHECK(rho_split == Times{0, 5, 10});
    CHECK(u_split == Times{1, 4, 7, 10, 13});
    CHECK(one.drv.step() == 13);
    CHECK(split.drv.step() == 13);
    const std::vector<std::byte> f_one = one.drv.read_field("f");
    CHECK(nonzero(f_one) > 0);
    CHECK(differing(f_one, split.drv.read_field("f")) == 0);
    CHECK(differing(one.drv.read("rho"), split.drv.read("rho")) == 0);
    CHECK(differing(one.drv.read("u"), split.drv.read("u")) == 0);
}

TEST_CASE("consumer added during a run") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    Rig r(reg, config16());
    r.drv.setup();
    r.drv.run(5);
    Times times;
    r.drv.add_consumer(recorder("late", {"rho"}, 2, 4, times));
    r.drv.run(6);
    CHECK(times == Times{6, 10});
    CHECK(r.drv.step() == 11);
}

TEST_CASE("callback refusals") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    Rig r(reg, config16());

    sm::Consumer bad;
    bad.name = "not_derived";
    bad.fields = {"celltype"};
    std::string what;
    CHECK(kind_of([&] { (void)r.drv.add_consumer(bad); }, &what) == turbolbm::ErrorKind::InvalidArgument);
    CHECK(contains(what, "celltype"));

    sm::Consumer halo;
    halo.name = "halo_reader";
    halo.fields = {"rho"};
    halo.halo = true;
    what.clear();
    CHECK(kind_of([&] { (void)r.drv.add_consumer(halo); }, &what) == turbolbm::ErrorKind::InvalidArgument);
    CHECK((contains(what, "halo") || contains(what, "rho")));

    std::vector<turbolbm::ErrorKind> kinds;
    sm::Consumer inner;
    inner.name = "inner";
    inner.fields = {"rho"};
    inner.start = 1;
    inner.every = 0;
    std::size_t own_id = 0;
    inner.on_sample = [&](sm::Driver& d, std::uint64_t) {
        sm::Consumer extra;
        extra.name = "extra";
        extra.fields = {"rho"};
        kinds.push_back(kind_of([&] { d.run(1); }));
        kinds.push_back(kind_of([&] { d.run(1, "lean"); }));
        kinds.push_back(kind_of([&] { d.setup(); }));
        kinds.push_back(kind_of([&] { (void)d.add_consumer(extra); }));
        kinds.push_back(kind_of([&] { d.remove_consumer(own_id); }));
    };
    own_id = r.drv.add_consumer(inner);
    r.drv.setup();
    CHECK_NOTHROW(r.drv.run(3));
    REQUIRE(kinds.size() == 5);
    for (const turbolbm::ErrorKind k : kinds) CHECK((k == turbolbm::ErrorKind::InvalidArgument));
    CHECK(r.drv.step() == 3);
}

TEST_CASE("reads inside a callback") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = config16();

    Rig ref(reg, cfg);
    ref.drv.setup();
    ref.drv.run(3, "lean");
    ref.drv.run(1, "writing");
    const std::vector<std::byte> rho_ref = ref.drv.read_field("rho");

    for (const sm::ReadPolicy policy : {sm::ReadPolicy::automatic, sm::ReadPolicy::strict}) {
        CAPTURE(static_cast<int>(policy));
        Rig r(reg, cfg, Sched::computed, true, policy);
        std::vector<std::byte> read_in_a;
        long long valid_a = -2, valid_b = -2;
        Times calls_b;
        sm::Consumer a, b;
        a.name = "A";
        a.fields = {"rho"};
        a.start = 3;
        a.every = 0;
        a.on_sample = [&](sm::Driver& d, std::uint64_t) {
            valid_a = vtime(d, "rho");
            read_in_a = d.read("rho");
        };
        b.name = "B";
        b.fields = {"rho"};
        b.start = 3;
        b.every = 0;
        b.on_sample = [&](sm::Driver& d, std::uint64_t t) {
            valid_b = vtime(d, "rho");
            calls_b.push_back(t);
        };
        r.drv.add_consumer(a);
        r.drv.add_consumer(b);
        r.drv.setup();
        (void)r.drv.finish();
        r.drv.run(4);
        const sm::RunStats st = r.drv.finish();
        CHECK(valid_a == 3);
        CHECK(valid_b == 3);
        CHECK(calls_b == Times{3});
        CHECK(st.moments_passes == 0);
        CHECK(nonzero(read_in_a) > 0);
        CHECK(differing(read_in_a, rho_ref) == 0);
    }

    SUBCASE("a field that is not among the valid ones: InvalidArgument naming it") {
        md::ModelConfig only_rho = config16();
        only_rho.derived_outputs = {"rho"};
        Rig r(reg, only_rho);
        turbolbm::ErrorKind kind = turbolbm::ErrorKind::Internal;
        std::string what;
        sm::Consumer a;
        a.name = "A";
        a.fields = {"rho"};
        a.start = 3;
        a.every = 0;
        a.on_sample = [&](sm::Driver& d, std::uint64_t) { kind = kind_of([&] { (void)d.read("u"); }, &what); };
        r.drv.add_consumer(a);
        r.drv.setup();
        r.drv.run(4);
        CHECK((kind == turbolbm::ErrorKind::InvalidArgument));
        CHECK(contains(what, "u"));
    }
}

TEST_CASE("a throwing callback does not starve the others") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    Rig r(reg, config16());
    Times calls_a, calls_b;
    sm::Consumer a, b;
    a.name = "A";
    a.fields = {"rho"};
    a.start = 3;
    a.every = 0;
    a.on_sample = [&](sm::Driver&, std::uint64_t t) {
        calls_a.push_back(t);
        throw std::runtime_error("A failed");
    };
    b = recorder("B", {"rho"}, 3, 0, calls_b);
    r.drv.add_consumer(a);
    r.drv.add_consumer(b);
    r.drv.setup();
    try {
        r.drv.run(4);
        FAIL_CHECK("run did not rethrow the exception of A");
    } catch (const std::runtime_error& e) {
        CHECK(std::string(e.what()) == "A failed");
    }
    CHECK(calls_a == Times{3});
    CHECK(calls_b == Times{3});
    CHECK_NOTHROW(r.drv.run(3));
    CHECK(calls_a == Times{3});
    CHECK(calls_b == Times{3});
}
