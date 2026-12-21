#include <doctest/doctest.h>

#include "fixture_a.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/lexer.hpp"

using namespace turbolbm_test_a;

namespace {

template <class Edit>
void two_sets(World& w, Edit&& edit) {
    auto mods = scalar_set_modules();
    edit(mods.first);
    w.add_enabled(std::move(mods.first));
    w.add_enabled(std::move(mods.second));
    w.cfg.storage["g"] = Elem::f32;
    w.cfg.instances = {{"main", {"f", "g"}}};
}

}

TEST_CASE("cross-group order: a constraint that agrees with the group order is satisfied") {
    World w;
    two_sets(w, [](Module& g) { find_fragment(g, "phase.g/g_collide").after = {"collision.srt"}; });
    CHECK_NOTHROW(w.run());
}

TEST_CASE("cross-group order: a constraint against the group order is a cycle") {
    SUBCASE("before names a fragment of an earlier group") {
        World w;
        two_sets(w, [](Module& g) { find_fragment(g, "phase.g/g_collide").before = {"collision.srt/srt_collide"}; });
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_ORDER_CYCLE));
        CHECK(contains(e.what(), "phase.g/g_collide"));
        CHECK(contains(e.what(), "collision.srt/srt_collide"));
    }
    SUBCASE("after names a fragment of a later group") {
        World w;
        two_sets(w, [](Module&) {});
        w.add_enabled(one_fragment_module("obs.g", Stage::observe, "g", "og.clh", "int a = 0;\n", {}, {}));
        Module m = one_fragment_module("obs.f", Stage::observe, "f", "of.clh", "int a = 0;\n", {}, {});
        m.fragments[0].after = {"obs.g"};
        w.add_enabled(std::move(m));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_ORDER_CYCLE));
        CHECK(contains(e.what(), "obs.f/of"));
        CHECK(contains(e.what(), "obs.g/og"));
    }
}

TEST_CASE("scope: a fragment writes only its own set's locals; a set-less fragment touches none") {
    SUBCASE("set-less fragment writes f.feq") {
        World w;
        w.add_enabled(one_fragment_module("sl.w", Stage::observe, "", "sl.clh", "f.feq[0] = 0.0f;\n", {}, {"f.feq"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_LOCAL_FORBIDDEN));
        CHECK(e.module() == "sl.w");
    }
    SUBCASE("a g fragment writes f.pop") {
        World w;
        two_sets(w, [](Module&) {});
        w.add_enabled(one_fragment_module("g.bad", Stage::incoming, "g", "gb.clh", "f.pop[0] = 0.0f;\n", {}, {"f.pop"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_LOCAL_FORBIDDEN));
        CHECK(e.module() == "g.bad");
    }
    SUBCASE("set-less fragment reads f.rho") {
        World w;
        w.add_enabled(one_fragment_module("sl.r", Stage::observe, "", "sr.clh", "const float r = f.rho;\n", {"f.rho"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_LOCAL_FORBIDDEN));
        CHECK(e.module() == "sl.r");
    }
    SUBCASE("a fragment of set g may read f locals") {
        World w;
        two_sets(w, [](Module&) {});
        w.add_enabled(one_fragment_module("g.rd", Stage::observe, "g", "gr.clh", "const float r = f.rho;\n", {"f.rho"}, {}));
        CHECK_NOTHROW(w.run());
    }
}

TEST_CASE("one equilibrium fragment: different fragments in two kernels are E_PROVIDER_COUNT") {
    Modules m = a1_modules();
    find_fragment(m.lattice, "lattice.d3q19/equilibrium").flavours = FlavourSet{0b001};
    FragSpec s;
    s.stage = Stage::equilibrium;
    s.file = "equilibrium2.clh";
    s.text = kEquilibriumText;
    s.reads = {"f.rho", "f.u"};
    s.writes = {"f.feq"};
    s.flavours = FlavourSet{0b010};
    add_fragment(m.lattice, s);
    World w(std::move(m));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_PROVIDER_COUNT));
    CHECK(e.requirement() == "ARCH-46");
}

TEST_CASE("exclusive stages: a set-less fragment in stage 2, 7, 10 or 12") {
    const Stage stages[] = {Stage::load, Stage::equilibrium, Stage::collide, Stage::store};
    for (const Stage st : stages) {
        CAPTURE(static_cast<int>(st));
        World w;
        w.add_enabled(one_fragment_module("sl.x", st, "", "x.clh", "int a = 0;\n", {}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_STAGE_EXCLUSIVE));
        CHECK(e.module() == "sl.x");
    }
}

TEST_CASE("readable locals: a local needs a placed writer or an assembler initialisation") {
    SUBCASE("f.rho_w without a writer") {
        World w;
        w.add_enabled(one_fragment_module("r.w", Stage::observe, "f", "rw.clh", "const float r = f.rho_w;\n", {"f.rho_w"}, {}));
        CHECK((expect_assembly_error([&] { w.run(); }).code() == ErrorCode::E_LOCAL_FORBIDDEN));
    }
    SUBCASE("f.rho_w with a writer in an earlier stage") {
        World w;
        w.add_enabled(one_fragment_module("w.w", Stage::incoming, "f", "ww.clh", "f.rho_w = 1.0f;\n", {}, {"f.rho_w"}));
        w.add_enabled(one_fragment_module("r.w", Stage::observe, "f", "rw.clh", "const float r = f.rho_w;\n", {"f.rho_w"}, {}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("f.omega read before its writer stage") {
        World w;
        w.add_enabled(one_fragment_module("r.o", Stage::observe, "f", "ro.clh", "const float r = f.omega;\n", {"f.omega"}, {}));
        CHECK((expect_assembly_error([&] { w.run(); }).code() == ErrorCode::E_LOCAL_FORBIDDEN));
    }
    SUBCASE("f.update and f.prescribed are initialised") {
        World w;
        w.add_enabled(one_fragment_module("r.i", Stage::incoming, "f", "ri.clh", "const bool b = f.update || f.prescribed;\n",
                                          {"f.update", "f.prescribed"}, {}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("f.u is readable only from stage 6 on") {
        World w;
        w.add_enabled(one_fragment_module("r.u", Stage::force, "f", "ru.clh", "const float r = f.u[0];\n", {"f.u"}, {}));
        CHECK((expect_assembly_error([&] { w.run(); }).code() == ErrorCode::E_LOCAL_FORBIDDEN));
    }
    SUBCASE("f.u in stage 4 by its own writer") {
        World w;
        w.add_enabled(one_fragment_module("p.u", Stage::moments, "f", "pu.clh", "f.u[0] = f.u[0];\n", {"f.u"}, {"f.u"}));
        CHECK_NOTHROW(w.run());
    }
}

TEST_CASE("line map: blank lines inside and at the end of a fragment are kept, CRLF gives the same map") {
    const std::string text = "f.omega = 1.0f;\n\nf.omega = P.omega;\n\n";
    const auto run = [](const std::string& t) {
        Modules m = a1_modules();
        m.srt.fragment_text["srt_rate.clh"] = t;
        World w(std::move(m));
        const auto ps = w.run();
        return std::make_pair(ps, origins(ps));
    };
    const auto base = run(text);
    const auto lines = split_lines(base.first.text);
    std::vector<std::pair<std::uint32_t, std::string>> got;
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (base.second[i] && base.second[i]->file == "srt_rate.clh") got.emplace_back(base.second[i]->line, trim(lines[i]));
    REQUIRE(got.size() == 8u);
    for (std::size_t k = 0; k < 2; ++k) {
        CHECK(got[4 * k + 0] == std::make_pair(1u, std::string("f.omega = 1.0f;")));
        CHECK(got[4 * k + 1] == std::make_pair(2u, std::string("")));
        CHECK(got[4 * k + 2] == std::make_pair(3u, std::string("f.omega = P.omega;")));
        CHECK(got[4 * k + 3] == std::make_pair(4u, std::string("")));
    }
    const auto crlf = run(to_crlf(text));
    CHECK(crlf.first.text == base.first.text);
    CHECK(crlf.second == base.second);
    CHECK(crlf.first.text.find('\r') == std::string::npos);
}

TEST_CASE("A.3 hexadecimal float literal: the sign precedes 0x") {
    CHECK(turbolbm::model::hex_float_literal(-0.5f) == "-0x1p-1f");
    CHECK(turbolbm::model::hex_float_literal(0.5f) == "0x1p-1f");
    CHECK(turbolbm::model::hex_float_literal(1.0f / 3.0f) == "0x1.555556p-2f");
}

TEST_CASE("lexer: a // comment continued by backslash-newline is one comment") {
    const auto continued = turbolbm::model::identifier_tokens("// note \\\nOPP[k] = 1;\nint x;\n");
    CHECK(continued.count("OPP") == 0u);
    CHECK(continued.count("x") == 1u);
    const auto plain = turbolbm::model::identifier_tokens("// note\nOPP[k] = 1;\n");
    CHECK(plain.count("OPP") == 1u);
    const auto crlf = turbolbm::model::identifier_tokens("// note \\\r\nOPP[k] = 1;\r\nint x;\r\n");
    CHECK(crlf.count("OPP") == 0u);
}
