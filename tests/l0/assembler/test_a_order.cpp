#include <doctest/doctest.h>

#include "fixture_a.hpp"

using namespace turbolbm_test_a;

namespace {

Module inc(const std::string& name, const std::string& stem, const std::string& text, std::vector<std::string> writes) {
    return one_fragment_module(name, Stage::incoming, "f", stem + ".clh", text, {}, std::move(writes));
}

Module inc_a(std::vector<std::string> after = {}, std::vector<std::string> before = {}) {
    Module m = inc("inc.a", "a", "f.pop[1] += 0.0f;\n", {"f.pop"});
    m.fragments[0].after = std::move(after);
    m.fragments[0].before = std::move(before);
    return m;
}

Module inc_b(std::vector<std::string> after = {}, std::vector<std::string> before = {}) {
    Module m = inc("inc.b", "b", "f.pop[2] += 0.0f;\n", {"f.pop"});
    m.fragments[0].after = std::move(after);
    m.fragments[0].before = std::move(before);
    return m;
}

bool a_before_b(const std::string& program) {
    const auto body = kernel_text(program, "fused_main_lean");
    const auto a = pos_of(body, "/* inc.a: a.clh */");
    const auto b = pos_of(body, "/* inc.b: b.clh */");
    REQUIRE(a != std::string::npos);
    REQUIRE(b != std::string::npos);
    return a < b;
}

}

TEST_CASE("order: unordered fragments writing a common local are ambiguous") {
    World w;
    w.add_enabled(inc_a());
    w.add_enabled(inc_b());
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_ORDER_AMBIGUOUS));
    CHECK(e.requirement() == "ARCH-12");
    CHECK(contains(e.what(), "inc.a/a"));
    CHECK(contains(e.what(), "inc.b/b"));
}

TEST_CASE("order: after and before resolve the ambiguity") {
    SUBCASE("a.after names a module") {
        World w;
        w.add_enabled(inc_a({"inc.b"}));
        w.add_enabled(inc_b());
        CHECK_FALSE(a_before_b(w.run().text));
    }
    SUBCASE("a.after names a fragment id") {
        World w;
        w.add_enabled(inc_a({"inc.b/b"}));
        w.add_enabled(inc_b());
        CHECK_FALSE(a_before_b(w.run().text));
    }
    SUBCASE("b.before names a module") {
        World w;
        w.add_enabled(inc_a());
        w.add_enabled(inc_b({}, {"inc.a"}));
        CHECK_FALSE(a_before_b(w.run().text));
    }
    SUBCASE("b.after names a: enable order kept") {
        World w;
        w.add_enabled(inc_a());
        w.add_enabled(inc_b({"inc.a/a"}));
        CHECK(a_before_b(w.run().text));
    }
    SUBCASE("a.after names b although a is enabled first: b still comes first") {
        World w;
        w.add_enabled(inc_a({"inc.b"}));
        w.add_enabled(inc_b());
        const auto ps = w.run();
        REQUIRE(!w.front.seen.empty());
        const auto& ids = w.front.seen[0].stage_ids[2];
        REQUIRE(ids.size() == 2);
        CHECK(ids[0] == "inc.b/b");
        CHECK(ids[1] == "inc.a/a");
    }
}

TEST_CASE("order: a cycle is E_ORDER_CYCLE listing the fragments") {
    World w;
    w.add_enabled(inc_a({"inc.b"}));
    w.add_enabled(inc_b({"inc.a/a"}));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_ORDER_CYCLE));
    CHECK(contains(e.what(), "inc.a/a"));
    CHECK(contains(e.what(), "inc.b/b"));
}

TEST_CASE("order: a name unknown to the registry is E_UNKNOWN_NAME") {
    SUBCASE("unknown module in after") {
        World w;
        w.add_enabled(inc_a({"no.such"}));
        w.add_enabled(inc_b());
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
        CHECK(e.requirement() == "ARCH-12");
        CHECK(e.module() == "inc.a");
        CHECK(contains(e.what(), "no.such"));
    }
    SUBCASE("unknown fragment id in before") {
        World w;
        w.add_enabled(inc_a());
        w.add_enabled(inc_b({}, {"inc.zz/zz"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
        CHECK(e.module() == "inc.b");
    }
}

TEST_CASE("order: a known module that is not enabled imposes no constraint") {
    World w;
    w.reg.add(inc("inc.c", "c", "f.pop[3] += 0.0f;\n", {"f.pop"}));
    w.add_enabled(inc_a({"inc.b", "inc.c"}));
    w.add_enabled(inc_b());
    CHECK_FALSE(a_before_b(w.run().text));
    CHECK_FALSE(contains(w.run().text, "inc.c"));
}

TEST_CASE("order: a named module without fragment in the group imposes no constraint") {
    World w;
    w.add_enabled(inc_a({"collision.srt"}));
    CHECK_NOTHROW(w.run());
}

TEST_CASE("order: fragments writing different locals are emitted in enable order") {
    const auto make = [](World& w, bool a_first) {
        Module a = inc("inc.a", "a", "f.pop[1] += 0.0f;\n", {"f.pop"});
        Module b = inc("inc.b", "b", "f.rho_w = 1.0f;\n", {"f.rho_w"});
        if (a_first) {
            w.add_enabled(std::move(a));
            w.add_enabled(std::move(b));
        } else {
            w.add_enabled(std::move(b));
            w.add_enabled(std::move(a));
        }
    };
    {
        World w;
        make(w, true);
        CHECK(a_before_b(w.run().text));
    }
    {
        World w;
        make(w, false);
        CHECK_FALSE(a_before_b(w.run().text));
    }
}

TEST_CASE("order: shared fragments come after the sets' groups; sets in instance order") {
    World w;
    const auto ps = w.run();
    const auto body = kernel_text(ps.text, "fused_main_lean");
    REQUIRE(!w.front.seen.empty());
    const auto& k = w.front.seen[0];
    REQUIRE(k.stage_ids[4].size() == 1);
    CHECK(k.stage_ids[4][0] == "force.uniform/uniform_force");
    CHECK(k.stage_sets[4][0] == "");
    CHECK(contains(body, "/* force.uniform: uniform_force.clh */"));
}
