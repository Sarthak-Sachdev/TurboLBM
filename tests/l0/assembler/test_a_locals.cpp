#include <doctest/doctest.h>

#include "fixture_a.hpp"

using namespace turbolbm_test_a;

TEST_CASE("local forbidden: collide writes f.rho") {
    Modules m = a1_modules();
    find_fragment(m.srt, "collision.srt/srt_collide").writes.push_back(acc("f.rho", 777));
    World w(std::move(m));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_LOCAL_FORBIDDEN));
    CHECK(e.requirement() == "ARCH-11");
    CHECK(e.module() == "collision.srt");
    CHECK(e.pos().line == 777u);
    CHECK(w.front.check_calls == 0);
}

TEST_CASE("local forbidden: a fragment that is not selected by `when` is not checked") {
    Modules m = a1_modules();
    find_fragment(m.srt, "collision.srt/srt_collide_noforce").writes.push_back(acc("f.rho", 777));
    World w(std::move(m));
    CHECK_NOTHROW(w.run());
}

TEST_CASE("local forbidden: reading before the first writer stage") {
    Module bad = one_fragment_module("force.bad", Stage::force, "f", "bad.clh", "const float zz = f.feq[0];\n", {"f.feq"}, {});
    World w;
    w.add_enabled(std::move(bad));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_LOCAL_FORBIDDEN));
    CHECK(e.module() == "force.bad");
}

TEST_CASE("local forbidden: within a stage a read must follow the writer") {
    const auto early = [](std::vector<std::string> before, std::vector<std::string> after) {
        Module m = one_fragment_module("mom.reader", Stage::moments, "f", "reader.clh",
                                       "if (f.rho < 0.0f) f.prescribed = false;\n", {"f.rho"}, {"f.prescribed"});
        m.fragments[0].before = std::move(before);
        m.fragments[0].after = std::move(after);
        return m;
    };
    SUBCASE("ordered before the writer of f.rho") {
        World w;
        w.add_enabled(early({"lattice.d3q19"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_LOCAL_FORBIDDEN));
        CHECK(e.module() == "mom.reader");
    }
    SUBCASE("ordered after the writer of f.rho") {
        World w;
        w.add_enabled(early({}, {"lattice.d3q19"}));
        const auto ps = w.run();
        const auto body = kernel_text(ps.text, "fused_main_lean");
        CHECK(pos_of(body, "/* lattice.d3q19: moments.clh */") < pos_of(body, "/* mom.reader: reader.clh */"));
    }
}

TEST_CASE("local forbidden: writes the stage does not allow") {
    struct Case {
        const char* what;
        Stage stage;
        const char* write;
    };
    const Case cases[] = {
        {"P is read only", Stage::relaxation, "P.omega"},
        {"celltype is read only", Stage::moments, "celltype"},
        {"a name that is no member of the set's locals", Stage::moments, "f.bogus"},
        {"f.u in the relaxation stage", Stage::relaxation, "f.u"},
        {"f.pop in the moments stage", Stage::moments, "f.pop"},
        {"f.update outside the guard", Stage::collide, "f.update"},
        {"F outside the force stage", Stage::equilibrium, "F"},
    };
    for (const Case& c : cases) {
        CAPTURE(c.what);
        World w;
        w.add_enabled(one_fragment_module("w.bad", c.stage, "f", "bad.clh", "f.omega = 0.0f;\n", {}, {c.write}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_LOCAL_FORBIDDEN));
        CHECK(e.module() == "w.bad");
    }
}

TEST_CASE("local forbidden: the stages' own writes are accepted") {
    World w;
    CHECK_NOTHROW(w.run());
}

TEST_CASE("unknown set: g.pop without a set g") {
    World w;
    w.add_enabled(one_fragment_module("g.user", Stage::incoming, "f", "g.clh", "f.pop[0] = 0.0f;\n", {"g.pop"}, {"f.pop"}));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
    CHECK(e.module() == "g.user");
}

TEST_CASE("deferred: celltype_out passes in stage outgoing and is refused elsewhere") {
    SUBCASE("celltype_out written in stage outgoing, declared: it is accepted; the whole-word write then meets the neighbour read of kind of the streaming text") {
        World w;
        w.add_enabled(one_fragment_module("out.ct", Stage::outgoing, "f", "ct.clh", "celltype_out = celltype;\n", {"celltype"}, {"celltype_out"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_RACE));
        CHECK(e.requirement() == "ARCH-32");
        CHECK(e.module() == "out.ct");
    }
    SUBCASE("celltype_out written in another stage: E_LOCAL_FORBIDDEN") {
        World w;
        w.add_enabled(one_fragment_module("out.ct", Stage::force, "f", "ct.clh", "celltype_out = celltype;\n", {"celltype"}, {"celltype_out"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        CHECK((e.code() == ErrorCode::E_LOCAL_FORBIDDEN));
        CHECK(e.module() == "out.ct");
    }
}

TEST_CASE("locals: struct members of a hydrodynamic set, in order") {
    World w;
    const auto ps = w.run();
    const auto s = locals_struct(ps.text, "f");
    REQUIRE(!s.empty());
    const char* members[] = {"bool update;", "float pop[19];", "float rho_w;", "float rho;", "float j[3];",
                             "float u[3];",  "bool prescribed;", "float feq[19];", "float omega;"};
    std::size_t last = 0;
    for (const char* mem : members) {
        CAPTURE(mem);
        const auto p = s.find(mem, last);
        REQUIRE(p != std::string::npos);
        last = p + 1;
    }
    CHECK(count_of(ps.text, "struct locals_f {") + count_of(ps.text, "struct locals_f{") == 1u);
}

TEST_CASE("locals: struct members of a scalar set") {
    World w;
    add_phase_set(w);
    w.cfg.instances = {{"main", {"f"}}, {"phase", {"g"}}};
    const auto ps = w.run();
    const auto s = locals_struct(ps.text, "g");
    REQUIRE(!s.empty());
    const char* members[] = {"bool update;", "float pop[19];", "float feq[19];", "float omega;", "float T;"};
    std::size_t last = 0;
    for (const char* mem : members) {
        CAPTURE(mem);
        const auto p = s.find(mem, last);
        REQUIRE(p != std::string::npos);
        last = p + 1;
    }
    CHECK_FALSE(contains(s, "rho"));
    CHECK_FALSE(contains(s, "prescribed"));
    CHECK_FALSE(contains(s, "j[3]"));
    CHECK_FALSE(contains(s, "u[3]"));
}

TEST_CASE("locals: update is true and prescribed false at entry; F only when written") {
    SUBCASE("with a force") {
        World w;
        const auto body = squash(kernel_text(w.run().text, "fused_main_lean"));
        CHECK(contains(body, "struct locals_f f;"));
        CHECK(contains(body, "f.update = true;"));
        CHECK(contains(body, "f.prescribed = false;"));
        CHECK(contains(body, "float F[3] = { 0.0f, 0.0f, 0.0f };"));
        CHECK(contains(body, "const celltype_t celltype = FIELD_READ(celltype, n);"));
    }
    SUBCASE("without a force") {
        World w(a1_modules(), false);
        const auto body = squash(kernel_text(w.run().text, "fused_main_lean"));
        CHECK(contains(body, "f.update = true;"));
        CHECK_FALSE(contains(body, "float F[3]"));
    }
}

TEST_CASE("equilibrium function: the stage-7 fragment may read only rho and u") {
    Modules m = a1_modules();
    auto& eq = find_fragment(m.lattice, "lattice.d3q19/equilibrium");
    eq.reads.push_back(acc("f.pop", 555));
    m.lattice.fragment_text["equilibrium.clh"] += "const float zz = f.pop[0];\n";
    World w(std::move(m));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK((e.code() == ErrorCode::E_LOCAL_FORBIDDEN));
    CHECK(e.module() == "lattice.d3q19");
}
