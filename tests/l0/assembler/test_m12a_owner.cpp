#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "fixture_m11.hpp"

using namespace turbolbm_test_m11;

namespace {

Module phase_pass(const std::string& name, std::vector<PassPhase> phases, std::vector<std::string> after = {},
                  std::vector<std::string> before = {}, const std::string& domain = "cells") {
    Module m = pass_module(name);
    add_pass(m, "p", domain, {}, {"T"}, std::move(after), std::move(before));
    m.passes[0].phases = std::move(phases);
    return m;
}

Module stage8_writer(const std::string& name) {
    return frag_module(name, Stage::observe, "f", "t.clh", "FIELD_WRITE(T, n, f.rho);\n", {"f.rho"}, {"T"});
}

}

TEST_CASE("finalise before step") {
    SUBCASE("a finalise pass and a stage-8 fragment both write T, unordered: accepted") {
        M11World w;
        w.add_enabled(stage8_writer("own.f"));
        w.add_enabled(phase_pass("own.p", {PassPhase::finalise}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("a pass with the default phases is a finalise pass") {
        M11World w;
        w.add_enabled(stage8_writer("own.f"));
        Module m = pass_module("own.p");
        add_pass(m, "p", "cells", {}, {"T"});
        w.add_enabled(std::move(m));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("a geometry pass is ordered before the fused pass as well") {
        M11World w;
        w.add_enabled(stage8_writer("own.f"));
        w.add_enabled(phase_pass("own.p", {PassPhase::geometry}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("a finalise pass and a step pass, unordered: accepted") {
        M11World w;
        w.add_enabled(phase_pass("own.a", {PassPhase::step}));
        w.add_enabled(phase_pass("own.b", {PassPhase::finalise}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("the same two passes in the other enable order: accepted") {
        M11World w;
        w.add_enabled(phase_pass("own.a", {PassPhase::finalise}));
        w.add_enabled(phase_pass("own.b", {PassPhase::step}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("two step passes with no order: E_TWO_WRITERS") {
        M11World w;
        w.add_enabled(phase_pass("own.a", {PassPhase::step}));
        w.add_enabled(phase_pass("own.b", {PassPhase::step}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.b");
        CHECK(e.requirement() == "ARCH-35");
        CHECK(contains(e.what(), "own.a"));
    }
    SUBCASE("two finalise passes with no order are not ordered by their phase: E_TWO_WRITERS") {
        M11World w;
        w.add_enabled(phase_pass("own.a", {PassPhase::finalise}));
        w.add_enabled(phase_pass("own.b", {PassPhase::finalise}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.b");
    }
    SUBCASE("a pass of the phases finalise and step is a step pass: E_TWO_WRITERS against the fused pass") {
        M11World w;
        w.add_enabled(stage8_writer("own.f"));
        w.add_enabled(phase_pass("own.p", {PassPhase::finalise, PassPhase::step}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.p");
        CHECK(contains(e.what(), "main"));
    }
    SUBCASE("two step passes ordered by after: accepted") {
        M11World w;
        w.add_enabled(phase_pass("own.a", {PassPhase::step}));
        w.add_enabled(phase_pass("own.b", {PassPhase::step}, {"own.a"}));
        CHECK_NOTHROW(w.run());
    }
}

TEST_CASE("token fused") {
    SUBCASE("a step pass after the fused instances: accepted") {
        M11World w;
        w.add_enabled(stage8_writer("own.f"));
        w.add_enabled(phase_pass("own.p", {PassPhase::step}, {"fused"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("a step pass before the fused instances: accepted") {
        M11World w;
        w.add_enabled(stage8_writer("own.f"));
        w.add_enabled(phase_pass("own.p", {PassPhase::step}, {}, {"fused"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("without the token: E_TWO_WRITERS naming main") {
        M11World w;
        w.add_enabled(stage8_writer("own.f"));
        w.add_enabled(phase_pass("own.p", {PassPhase::step}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.p");
        CHECK(e.requirement() == "ARCH-35");
        CHECK(contains(e.what(), "main"));
        CHECK(contains(e.what(), "own.f"));
    }
    SUBCASE("the token names every instance: main {f} and phase {g} both write T") {
        M11World w;
        add_phase_set(w);
        w.cfg.instances = {FusedInstance{"main", {"f"}}, FusedInstance{"phase", {"g"}}};
        w.add_enabled(frag_module("own.f", Stage::observe, "f", "t.clh", "FIELD_WRITE(T, n, f.rho);\n", {"f.rho"}, {"T"}));
        w.add_enabled(frag_module("own.g", Stage::observe, "g", "t2.clh", "FIELD_WRITE(T, n, g.T);\n", {"g.T"}, {"T"}));
        w.add_enabled(phase_pass("own.p", {PassPhase::step}, {"fused"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("the token before names every instance as well") {
        M11World w;
        add_phase_set(w);
        w.cfg.instances = {FusedInstance{"main", {"f"}}, FusedInstance{"phase", {"g"}}};
        w.add_enabled(frag_module("own.f", Stage::observe, "f", "t.clh", "FIELD_WRITE(T, n, f.rho);\n", {"f.rho"}, {"T"}));
        w.add_enabled(frag_module("own.g", Stage::observe, "g", "t2.clh", "FIELD_WRITE(T, n, g.T);\n", {"g.T"}, {"T"}));
        w.add_enabled(phase_pass("own.p", {PassPhase::step}, {}, {"fused"}));
        CHECK_NOTHROW(w.run());
    }
}

TEST_CASE("entries across phases are ignored") {
    SUBCASE("a finalise pass after main: accepted") {
        M11World w;
        w.add_enabled(stage8_writer("own.f"));
        w.add_enabled(phase_pass("own.p", {PassPhase::finalise}, {"main"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("a finalise pass before main: accepted") {
        M11World w;
        w.add_enabled(stage8_writer("own.f"));
        w.add_enabled(phase_pass("own.p", {PassPhase::finalise}, {}, {"main"}));
        CHECK_NOTHROW(w.run());
    }
}

TEST_CASE("ownership per phase") {
    SUBCASE("a) finalise and finalise+step share the phase finalise: E_TWO_WRITERS") {
        M11World w;
        w.add_enabled(phase_pass("own.x", {PassPhase::finalise}));
        w.add_enabled(phase_pass("own.y", {PassPhase::finalise, PassPhase::step}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.y");
    }
    SUBCASE("b) the same with an entry in that phase: accepted") {
        M11World w;
        w.add_enabled(phase_pass("own.x", {PassPhase::finalise}));
        w.add_enabled(phase_pass("own.y", {PassPhase::finalise, PassPhase::step}, {"own.x"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("c) a geometry pass and a finalise pass share no phase: accepted") {
        M11World w;
        w.add_enabled(phase_pass("own.x", {PassPhase::geometry}));
        w.add_enabled(phase_pass("own.y", {PassPhase::finalise}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("d) two finalise passes without entries: E_TWO_WRITERS") {
        M11World w;
        w.add_enabled(phase_pass("own.x", {PassPhase::finalise}));
        w.add_enabled(phase_pass("own.y", {PassPhase::finalise}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.y");
    }
    SUBCASE("e) a finalise+step pass and a fragment of main: E_TWO_WRITERS, accepted after fused") {
        {
            M11World w;
            w.add_enabled(stage8_writer("own.f"));
            w.add_enabled(phase_pass("own.p", {PassPhase::finalise, PassPhase::step}));
            const auto e = expect_assembly_error([&] { w.run(); });
            check_error(e, ErrorCode::E_TWO_WRITERS, "own.p");
            CHECK(contains(e.what(), "main"));
        }
        {
            M11World w;
            w.add_enabled(stage8_writer("own.f"));
            w.add_enabled(phase_pass("own.p", {PassPhase::finalise, PassPhase::step}, {"fused"}));
            CHECK_NOTHROW(w.run());
        }
    }
}

namespace {

Module idle_pass(const std::string& name, std::vector<PassPhase> phases, std::vector<std::string> after = {}) {
    Module m = pass_module(name);
    add_pass(m, "p", "cells", {}, {}, std::move(after));
    m.passes[0].phases = std::move(phases);
    return m;
}

}

TEST_CASE("order is per phase") {
    const std::vector<PassPhase> both = {PassPhase::finalise, PassPhase::step};
    SUBCASE("W2: the chain through a finalise pass does not order a step pair") {
        M11World w;
        w.add_enabled(stage8_writer("own.f"));
        w.add_enabled(idle_pass("own.m", {PassPhase::finalise}, {"fused"}));
        w.add_enabled(phase_pass("own.y", both, {"own.m"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.y");
    }
    SUBCASE("W4: two step passes joined only through a finalise pass") {
        M11World w;
        w.add_enabled(phase_pass("own.x", {PassPhase::step}, {"own.m"}));
        w.add_enabled(phase_pass("own.y", {PassPhase::step}));
        w.add_enabled(idle_pass("own.m", {PassPhase::finalise}, {"own.y"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.y");
    }
    SUBCASE("W5: ordered in finalisation, not in the step") {
        M11World w;
        w.add_enabled(phase_pass("own.x", both, {"fused", "own.m"}));
        w.add_enabled(phase_pass("own.y", both, {"fused"}));
        w.add_enabled(idle_pass("own.m", {PassPhase::finalise}, {"own.y"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.y");
    }
    SUBCASE("control: X after Y directly orders both phases") {
        M11World w;
        w.add_enabled(phase_pass("own.x", both, {"fused", "own.y"}));
        w.add_enabled(phase_pass("own.y", both, {"fused"}));
        CHECK_NOTHROW(w.run());
    }
}
