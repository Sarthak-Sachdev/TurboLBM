#include <doctest/doctest.h>

#include <algorithm>

#include "fixture_a.hpp"

using namespace turbolbm_test_a;

TEST_CASE("provider count: no collide provider") {
    World w;
    w.disable("collision.srt");
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_PROVIDER_COUNT));
    CHECK(e.requirement() == "ARCH-12");
    CHECK(e.module() == "lattice.d3q19");
    CHECK(contains(e.what(), "stage collide, set f: 0 providers, need 1"));
    CHECK(w.front.check_calls == 0);
}

TEST_CASE("provider count: a second collide provider") {
    World w;
    w.add_enabled(one_fragment_module("collision.extra", Stage::collide, "f", "extra.clh", "f.pop[0] *= 1.0f;\n",
                                      {"f.pop"}, {"f.pop"}));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_PROVIDER_COUNT));
    CHECK(e.module() == "collision.extra");
    CHECK(contains(e.what(), "stage collide, set f: 2 providers, need 1"));
}

TEST_CASE("provider count: the when-selected variants of one module count once") {
    World w;
    CHECK_NOTHROW(w.run());
    World w2(a1_modules(), false);
    CHECK_NOTHROW(w2.run());
}

TEST_CASE("provider count: other stages need exactly one provider per set") {
    SUBCASE("equilibrium: a second provider") {
        World w;
        w.add_enabled(one_fragment_module("eq.alt", Stage::equilibrium, "f", "eq.clh", "f.feq[0] = 0.0f;\n", {"f.rho"}, {"f.feq"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_PROVIDER_COUNT));
        CHECK(e.module() == "eq.alt");
        CHECK(contains(e.what(), "stage equilibrium, set f: 2 providers, need 1"));
    }
    SUBCASE("load: none") {
        World w;
        w.disable("streaming.inplace");
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_PROVIDER_COUNT));
        CHECK(contains(e.what(), "stage load, set f: 0 providers, need 1"));
    }
}

TEST_CASE("provider count: stage 6 limiter accepted, placed after the velocity provider") {
    SUBCASE("limiter ordered after the provider") {
        World w;
        Module lim = one_fragment_module("limiter.u", Stage::velocity, "f", "limit.clh", "f.u[0] = fmin(f.u[0], 0.5f);\n",
                                         {"f.u"}, {"f.u"});
        lim.fragments[0].after = {"lattice.d3q19"};
        w.add_enabled(std::move(lim));
        const auto ps = w.run();
        const auto body = kernel_text(ps.text, "fused_main_lean");
        const auto v = pos_of(body, "/* lattice.d3q19: velocity.clh */");
        const auto l = pos_of(body, "/* limiter.u: limit.clh */");
        REQUIRE(v != std::string::npos);
        REQUIRE(l != std::string::npos);
        CHECK(v < l);
    }
    SUBCASE("limiter enabled before the provider, no constraint: still after it") {
        World w;
        w.add_enabled_first(one_fragment_module("limiter.u", Stage::velocity, "f", "limit.clh",
                                                "f.u[0] = fmin(f.u[0], 0.5f);\n", {"f.u"}, {"f.u"}));
        const auto ps = w.run();
        const auto body = kernel_text(ps.text, "fused_main_lean");
        const auto v = pos_of(body, "/* lattice.d3q19: velocity.clh */");
        const auto l = pos_of(body, "/* limiter.u: limit.clh */");
        REQUIRE(v != std::string::npos);
        REQUIRE(l != std::string::npos);
        CHECK(v < l);
    }
}

TEST_CASE("provider count: a second velocity:f provider is rejected") {
    World w;
    Module alt = one_fragment_module("velocity.alt", Stage::velocity, "f", "vel.clh", "f.u[0] = 0.0f;\n", {"f.rho"}, {"f.u"});
    alt.provides = {"velocity:f"};
    w.add_enabled(std::move(alt));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_PROVIDER_COUNT));
    CHECK(e.module() == "velocity.alt");
    CHECK(contains(e.what(), "stage velocity, set f: 2 providers, need 1"));
}

TEST_CASE("provider count: a hydrodynamic set without a velocity fragment") {
    Modules m = a1_modules();
    auto& fr = m.lattice.fragments;
    fr.erase(std::remove_if(fr.begin(), fr.end(), [](const FragmentDecl& d) { return d.stage == Stage::velocity; }), fr.end());
    World w(std::move(m));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_PROVIDER_COUNT));
    CHECK(contains(e.what(), "stage velocity, set f: 0 providers, need 1"));
}

TEST_CASE("when: force-dependent variants of collide") {
    SUBCASE("with force.uniform only srt_collide.clh, F declared") {
        World w;
        const auto ps = w.run();
        const auto body = squash(kernel_text(ps.text, "fused_main_lean"));
        CHECK(contains(body, "/* collision.srt: srt_collide.clh */"));
        CHECK_FALSE(contains(body, "srt_collide_noforce"));
        CHECK(contains(body, "float F[3] = { 0.0f, 0.0f, 0.0f };"));
        REQUIRE(!w.front.seen.empty());
        for (const auto& k : w.front.seen) CHECK(k.force);
    }
    SUBCASE("without force.uniform only srt_collide_noforce.clh, no F") {
        World w(a1_modules(), false);
        const auto ps = w.run();
        const auto body = squash(kernel_text(ps.text, "fused_main_lean"));
        CHECK(contains(body, "/* collision.srt: srt_collide_noforce.clh */"));
        CHECK_FALSE(contains(body, "srt_collide.clh"));
        CHECK_FALSE(contains(body, "float F[3]"));
        CHECK_FALSE(contains(body, "F["));
        REQUIRE(!w.front.seen.empty());
        for (const auto& k : w.front.seen) CHECK_FALSE(k.force);
    }
}

TEST_CASE("exclusive stages: a fragment without generator in stage 2") {
    World w;
    w.add_enabled(one_fragment_module("bad.load", Stage::load, "f", "bad.clh", "f.pop[0] = 0.0f;\n", {}, {"f.pop"}));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_STAGE_EXCLUSIVE));
    CHECK(e.requirement() == "ARCH-12");
    CHECK(e.module() == "bad.load");
    CHECK(contains(e.what(), "bad.load"));
}

TEST_CASE("exclusive stages: a fragment without generator in stage 12") {
    World w;
    w.add_enabled(one_fragment_module("bad.store", Stage::store, "f", "bad.clh", "f.pop[0] = 0.0f;\n", {"f.pop"}, {}));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_STAGE_EXCLUSIVE));
    CHECK(e.module() == "bad.store");
}

TEST_CASE("exclusive stages: a generator that is not a streaming generator does not qualify") {
    World w;
    Module m = make_module("bad.gen");
    m.generator = "field_write";
    FragSpec s;
    s.stage = Stage::load;
    s.writes = {"f.pop"};
    add_fragment(m, s);
    w.add_enabled(std::move(m));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_STAGE_EXCLUSIVE));
    CHECK(e.module() == "bad.gen");
}
