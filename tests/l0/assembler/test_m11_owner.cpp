#include <doctest/doctest.h>

#include <map>
#include <string>
#include <vector>

#include "fixture_m11.hpp"

using namespace turbolbm_test_m11;

namespace {

Module writer_pass(const std::string& name, const std::string& domain = "cells", std::vector<std::string> after = {},
                   std::vector<std::string> before = {}, std::vector<std::string> writes = {"T"}) {
    Module m = pass_module(name);
    add_pass(m, "p", domain, {}, writes, std::move(after), std::move(before));
    return m;
}

}

TEST_CASE("two writers") {
    SUBCASE("two passes write T in every cell with no order") {
        M11World w;
        w.add_enabled(writer_pass("own.a"));
        w.add_enabled(writer_pass("own.b"));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.b");
        CHECK(e.requirement() == "ARCH-35");
        check_manifest_pos(e, "own.b", 202);
        CHECK(contains(e.what(), "own.a"));
        CHECK(contains(e.what(), "modules/own.a/module.toml:202"));
        CHECK(contains(e.what(), "modules/own.b/module.toml:202"));
        CHECK(witness_of(e.what()) == "every cell");
        CHECK(w.front.check_calls == 0);
    }
    SUBCASE("accepted: after names the other module") {
        M11World w;
        w.add_enabled(writer_pass("own.a"));
        w.add_enabled(writer_pass("own.b", "cells", {"own.a"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("accepted: after names the other pass as <module>/<pass>") {
        M11World w;
        w.add_enabled(writer_pass("own.a"));
        w.add_enabled(writer_pass("own.b", "cells", {"own.a/p"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("accepted: after names a pass by its bare name") {
        M11World w;
        w.add_enabled(writer_pass("own.a"));
        w.add_enabled(writer_pass("own.b", "cells", {"p"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("accepted: before on the first pass") {
        M11World w;
        w.add_enabled(writer_pass("own.a", "cells", {}, {"own.b"}));
        w.add_enabled(writer_pass("own.b"));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("accepted: a chain through a third pass") {
        M11World w;
        w.add_enabled(writer_pass("own.a"));
        w.add_enabled(writer_pass("own.c", "cells", {"own.a"}, {}, {"T2:0"}));
        w.add_enabled(writer_pass("own.b", "cells", {"own.c"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("accepted: the chain runs through before entries as well") {
        M11World w;
        w.add_enabled(writer_pass("own.a", "cells", {}, {"own.c"}));
        w.add_enabled(writer_pass("own.c", "cells", {}, {"own.b"}, {"T2:0"}));
        w.add_enabled(writer_pass("own.b"));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("a name that matches nothing imposes nothing") {
        M11World w;
        w.reg.add(writer_pass("own.c"));
        w.add_enabled(writer_pass("own.a"));
        w.add_enabled(writer_pass("own.b", "cells", {"own.c"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.b");
    }
    SUBCASE("a broken chain does not order the pair") {
        M11World w;
        w.add_enabled(writer_pass("own.a"));
        w.add_enabled(writer_pass("own.c", "cells", {}, {}, {"T2:0"}));
        w.add_enabled(writer_pass("own.b", "cells", {"own.c"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.b");
    }
    SUBCASE("distinct components of a vector field are distinct parts") {
        M11World w;
        w.add_enabled(writer_pass("own.a", "cells", {}, {}, {"T2:0"}));
        w.add_enabled(writer_pass("own.b", "cells", {}, {}, {"T2:1"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("a component and the whole field overlap") {
        M11World w;
        w.add_enabled(writer_pass("own.a", "cells", {}, {}, {"T2:0"}));
        w.add_enabled(writer_pass("own.b", "cells", {}, {}, {"T2"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.b");
    }
}

TEST_CASE("owner classes") {
    SUBCASE("cells(kind:fluid) with cells(kind:equilibrium)") {
        M11World w;
        w.add_enabled(writer_pass("own.a", "cells(kind:fluid)"));
        w.add_enabled(writer_pass("own.b", "cells(kind:equilibrium)"));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("cells(kind:fluid) with cells(!kind:wall)") {
        M11World w;
        w.add_enabled(writer_pass("own.a", "cells(kind:fluid)"));
        w.add_enabled(writer_pass("own.b", "cells(!kind:wall)"));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.b");
        CHECK(witness_of(e.what()) == "kind:fluid");
    }
    SUBCASE("a mask that does not parse") {
        M11World w;
        w.add_enabled(writer_pass("own.a", "cells(fluid)"));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_CLASS, "own.a");
        check_manifest_pos(e, "own.a", 200);
        CHECK(contains(e.what(), "kind:fluid"));
    }
    SUBCASE("T is an input in kind:wall: a pass writing only there does not write T as an owner") {
        const std::map<std::string, ClassUse> wall_input = {{"kind:wall", ClassUse::input}};
        M11World w(wall_input);
        w.add_enabled(writer_pass("own.a", "cells(kind:wall)"));
        w.add_enabled(writer_pass("own.b", "cells(kind:wall)"));
        CHECK_NOTHROW(w.run());
    }
}

TEST_CASE("fused and pass") {
    const auto stage8_writer = [](const std::string& name, const std::string& set, const std::string& text, const std::string& read) {
        return frag_module(name, Stage::observe, set, "t.clh", text, {read}, {"T"});
    };
    SUBCASE("a stage-8 fragment and a pass write T") {
        M11World w;
        w.add_enabled(stage8_writer("own.f", "f", "FIELD_WRITE(T, n, f.rho);\n", "f.rho"));
        {
            Module p = writer_pass("own.p");
            p.passes[0].phases = {PassPhase::step};
            w.add_enabled(std::move(p));
        }
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.p");
        CHECK(contains(e.what(), "main"));
        CHECK(contains(e.what(), "own.f"));
        CHECK(contains(e.what(), "modules/own.f/module.toml:12"));
        CHECK(witness_of(e.what()).size() > 0u);
        CHECK(w.front.check_calls == 0);
    }
    SUBCASE("accepted: the pass is after main") {
        M11World w;
        w.add_enabled(stage8_writer("own.f", "f", "FIELD_WRITE(T, n, f.rho);\n", "f.rho"));
        w.add_enabled(writer_pass("own.p", "cells", {"main"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("accepted: the pass is before main") {
        M11World w;
        w.add_enabled(stage8_writer("own.f", "f", "FIELD_WRITE(T, n, f.rho);\n", "f.rho"));
        w.add_enabled(writer_pass("own.p", "cells", {}, {"main"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("accepted: the pass writes only wall-like cells") {
        M11World w;
        w.add_enabled(stage8_writer("own.f", "f", "FIELD_WRITE(T, n, f.rho);\n", "f.rho"));
        w.add_enabled(writer_pass("own.p", "cells(wall_like(f))"));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("rejected: the pass writes updated cells") {
        M11World w;
        w.add_enabled(stage8_writer("own.f", "f", "FIELD_WRITE(T, n, f.rho);\n", "f.rho"));
        {
            Module p = writer_pass("own.p", "cells(updated(f))");
            p.passes[0].phases = {PassPhase::step};
            w.add_enabled(std::move(p));
        }
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.p");
    }
    SUBCASE("accepted: instances main {f} and phase {g} both write T (configuration order)") {
        M11World w;
        add_phase_set(w);
        w.cfg.instances = {FusedInstance{"main", {"f"}}, FusedInstance{"phase", {"g"}}};
        w.add_enabled(stage8_writer("own.f", "f", "FIELD_WRITE(T, n, f.rho);\n", "f.rho"));
        w.add_enabled(stage8_writer("own.g", "g", "FIELD_WRITE(T, n, g.T);\n", "g.T"));
        CHECK_NOTHROW(w.run());
        CHECK(w.front.check_calls == 1);
    }
    SUBCASE("accepted: two fragments of one fused pass in different sets write different fields") {
        M11World w;
        add_phase_set(w);
        w.add_enabled(frag_module("own.f", Stage::observe, "f", "t.clh", "FIELD_WRITE(T, n, f.rho);\n", {"f.rho"}, {"T"}));
        w.add_enabled(frag_module("own.g", Stage::observe, "g", "t2.clh", "FIELD_WRITE(T2, n, 0.0f);\n", {}, {"T2"}));
        CHECK_NOTHROW(w.run());
    }
}

TEST_CASE("broken module sets") {
    SUBCASE("a read of P.missing") {
        World w;
        w.add_enabled(one_fragment_module("bad.param", Stage::incoming, "f", "reader.clh", "f.rho_w = P.missing;\n", {"P.missing"}, {"f.rho_w"}));
        const auto e = expect_assembly_error([&] { run_real(w); });
        check_error(e, ErrorCode::E_UNKNOWN_NAME, "bad.param");
        CHECK(e.requirement() == "ARCH-4");
    }
    SUBCASE("two unordered fragments writing f.pop in stage 3") {
        World w;
        w.add_enabled(one_fragment_module("inc.a", Stage::incoming, "f", "a.clh", "f.pop[1] += 0.0f;\n", {}, {"f.pop"}));
        w.add_enabled(one_fragment_module("inc.b", Stage::incoming, "f", "b.clh", "f.pop[2] += 0.0f;\n", {}, {"f.pop"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_ORDER_AMBIGUOUS));
        CHECK(e.requirement() == "ARCH-12");
        CHECK((e.module() == "inc.a" || e.module() == "inc.b"));
        CHECK(starts_with(e.what(), "[ARCH-12] " + e.module() + " ("));
    }
    SUBCASE("no lattice") {
        World w;
        w.disable("lattice.d3q19");
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_REQUIRES, "collision.srt");
        CHECK(e.requirement() == "ARCH-28");
    }
    SUBCASE("test 13") {
        M11World w;
        w.enable("output.fields");
        Module r = obs_module("race.rd", "rd.clh", "const float v = FIELD_READ(rho, m);\n", {"rho"}, {});
        add_use(r, "rho", "faces");
        w.add_enabled(std::move(r));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_RACE, "race.rd");
        CHECK(e.requirement() == "ARCH-32");
        CHECK(starts_with(e.what(), "[ARCH-32] race.rd ("));
    }
    SUBCASE("test 18") {
        M11World w;
        w.add_enabled(writer_pass("own.a"));
        w.add_enabled(writer_pass("own.b"));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.b");
        CHECK(e.requirement() == "ARCH-35");
        CHECK(starts_with(e.what(), "[ARCH-35] own.b ("));
    }
}

TEST_CASE("the access checks come after the core checks and before the front end") {
    SUBCASE("a missing requirement wins over an access violation") {
        M11World w;
        w.add_enabled(obs_module("acc.r", "r.clh", "const float r = f.rho;\n", {}, {}));
        w.disable("lattice.d3q19");
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_REQUIRES));
    }
    SUBCASE("a stage-rule violation wins over an access violation") {
        M11World w;
        w.add_enabled(frag_module("acc.l", Stage::observe, "f", "l.clh", "f.rho_w = 1.0f;\n", {}, {"f.rho_w"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_LOCAL_FORBIDDEN));
    }
    SUBCASE("an access violation is reported before the front end runs") {
        M11World w;
        w.add_enabled(obs_module("acc.r", "r.clh", "const float r = f.rho;\n", {}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_ACCESS_UNDECLARED));
        CHECK(w.front.check_calls == 0);
    }
    SUBCASE("no access violation: the front end runs once") {
        M11World w;
        CHECK_NOTHROW(w.run());
        CHECK(w.front.check_calls == 1);
    }
}
