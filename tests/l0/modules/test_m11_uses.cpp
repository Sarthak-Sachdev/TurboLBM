#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../assembler/fixture_m11.hpp"

using namespace turbolbm_test_m11;

namespace {

Module parse_text(const std::string& body) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "turbolbm-m11-uses";
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "module.toml", std::ios::binary);
        out << "[module]\nname = \"use.parse\"\n\n" << body;
    }
    return parse_manifest(dir / "module.toml");
}

Module reader_module() {
    Module m = obs_module("use.m", "u1.clh", "const float v = FIELD_READ(rho, m);\n", {"rho"}, {});
    FragSpec s;
    s.stage = Stage::observe;
    s.set = "f";
    s.file = "u2.clh";
    s.text = "const float v = FIELD_READ(T2, n);\n";
    s.reads = {"T2"};
    add_frag(m, s);
    return m;
}

AssemblyError uses_error(Module m) {
    M11World w;
    w.add_enabled(std::move(m));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK(w.front.check_calls == 0);
    return e;
}

}

TEST_CASE("S0-5 uses: the parser keeps where = lattice(f) and by") {
    const Module m = parse_text(
        "[[uses]]\n"
        "field = \"rho\"\n"
        "where = \"lattice(f)\"\n"
        "classes = [\"kind:fluid\"]\n"
        "by = [\"use.parse/a\", \"p\"]\n"
        "\n"
        "[[uses]]\n"
        "field = \"u\"\n");
    REQUIRE(m.uses.size() == 2);
    CHECK(m.uses[0].field == "rho");
    CHECK(m.uses[0].where == "lattice(f)");
    CHECK(m.uses[0].offsets.empty());
    CHECK(m.uses[0].classes == std::vector<std::string>{"kind:fluid"});
    CHECK(m.uses[0].by == std::vector<std::string>{"use.parse/a", "p"});
    CHECK(m.uses[1].where == "own");
    CHECK(m.uses[1].by.empty());
}

TEST_CASE("S0-5 uses: the parser refuses a malformed where and a by of the wrong type") {
    SUBCASE("lattice() names no set") {
        CHECK_NOTHROW((void)parse_text("[[uses]]\nfield = \"rho\"\nwhere = \"lattice(f)\"\n"));
        const auto e = turbolbm_test_a::expect_assembly_error([] { (void)parse_text("[[uses]]\nfield = \"rho\"\nwhere = \"lattice()\"\n"); });
        CHECK((e.code() == ErrorCode::E_MANIFEST));
        CHECK(e.module() == "use.parse");
        CHECK(e.pos().line == 6);
    }
    SUBCASE("by = 3") {
        CHECK_NOTHROW((void)parse_text("[[uses]]\nfield = \"rho\"\nby = [\"p\"]\n"));
        const auto e = turbolbm_test_a::expect_assembly_error([] { (void)parse_text("[[uses]]\nfield = \"rho\"\nby = 3\n"); });
        CHECK((e.code() == ErrorCode::E_MANIFEST));
        CHECK(e.module() == "use.parse");
        CHECK(e.pos().line == 6);
    }
    SUBCASE("by = [3]") {
        const auto e = turbolbm_test_a::expect_assembly_error([] { (void)parse_text("[[uses]]\nfield = \"rho\"\nby = [3]\n"); });
        CHECK((e.code() == ErrorCode::E_MANIFEST));
    }
}

TEST_CASE("uses: a [[uses]] bound to a reading fragment is accepted") {
    SUBCASE("by names the fragment") {
        M11World w;
        Module m = reader_module();
        add_use(m, "rho", "faces", {}, {"use.m/u1"});
        w.add_enabled(std::move(m));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("by omitted: every fragment of the module that reads the field") {
        M11World w;
        Module m = reader_module();
        add_use(m, "rho", "faces");
        w.add_enabled(std::move(m));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("a part of a vector field: the whole field is read") {
        M11World w;
        Module m = obs_module("use.m", "u2.clh", "const float v = FIELD_READ(T2, n);\n", {"T2"}, {});
        add_use(m, "T2", "own", {}, {}, "2");
        w.add_enabled(std::move(m));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("celltype is a field of the registry, a bit group is its part") {
        M11World w;
        Module m = obs_module("use.m", "u1.clh", "const auto k = CELL_KIND(celltype);\n", {"celltype:kind"}, {});
        add_use(m, "celltype", "lattice(f)", {}, {}, "kind");
        w.add_enabled(std::move(m));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("by names a pass of the same module") {
        M11World w;
        Module m = pass_module("use.m");
        add_pass(m, "p", "cells(kind:fluid)", {"T"}, {"T2:0"});
        add_use(m, "T", "lattice(f)", {"kind:wall"}, {"p"});
        w.add_enabled(std::move(m));
        CHECK_NOTHROW(w.run());
    }
}

TEST_CASE("uses: by names nothing") {
    Module m = reader_module();
    add_use(m, "rho", "faces", {}, {"use.m/nosuch"});
    const auto e = uses_error(std::move(m));
    check_error(e, ErrorCode::E_UNKNOWN_NAME, "use.m");
    check_manifest_pos(e, "use.m", 100);
    CHECK(contains(e.what(), "use.m/nosuch"));
}

TEST_CASE("uses: the target does not read the field") {
    Module m = reader_module();
    add_use(m, "T", "faces", {}, {"use.m/u1"});
    const auto e = uses_error(std::move(m));
    check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "use.m");
    check_manifest_pos(e, "use.m", 100);
    CHECK(contains(e.what(), "use.m/u1"));
}

TEST_CASE("uses: the target reads another part of the field") {
    Module m = obs_module("use.m", "u1.clh", "const float v = FIELD_READ_C(T2, n, 0);\n", {"T2:0"}, {});
    add_use(m, "T2", "own", {}, {"use.m/u1"}, "1");
    const auto e = uses_error(std::move(m));
    check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "use.m");
}

TEST_CASE("uses: no by and no reader") {
    Module m = reader_module();
    add_use(m, "T", "faces");
    const auto e = uses_error(std::move(m));
    check_error(e, ErrorCode::E_ACCESS_UNUSED, "use.m");
    check_manifest_pos(e, "use.m", 100);
}

TEST_CASE("uses: unknown field or part") {
    SUBCASE("a field the registry does not know") {
        Module m = reader_module();
        add_use(m, "nosuch", "faces");
        const auto e = uses_error(std::move(m));
        check_error(e, ErrorCode::E_UNKNOWN_NAME, "use.m");
        check_manifest_pos(e, "use.m", 100);
        CHECK(contains(e.what(), "nosuch"));
    }
    SUBCASE("part 3 of T2, a vector(3) field") {
        Module m = obs_module("use.m", "u2.clh", "const float v = FIELD_READ(T2, n);\n", {"T2"}, {});
        add_use(m, "T2", "own", {}, {}, "3");
        const auto e = uses_error(std::move(m));
        check_error(e, ErrorCode::E_UNKNOWN_NAME, "use.m");
        check_manifest_pos(e, "use.m", 100);
    }
    SUBCASE("a part that is neither a bit group nor a component") {
        Module m = obs_module("use.m", "u1.clh", "const auto k = CELL_KIND(celltype);\n", {"celltype:kind"}, {});
        add_use(m, "celltype", "own", {}, {}, "nosuch");
        const auto e = uses_error(std::move(m));
        check_error(e, ErrorCode::E_UNKNOWN_NAME, "use.m");
    }
}

TEST_CASE("S0-5 uses: classes and stencil of an entry must parse") {
    SUBCASE("a class") {
        Module m = reader_module();
        add_use(m, "rho", "faces", {"fluid"});
        const auto e = uses_error(std::move(m));
        check_error(e, ErrorCode::E_CLASS, "use.m");
        check_manifest_pos(e, "use.m", 100);
        CHECK(contains(e.what(), "kind:fluid"));
    }
    SUBCASE("a stencil over a set that does not exist") {
        Module m = reader_module();
        add_use(m, "rho", "lattice(g)");
        const auto e = uses_error(std::move(m));
        check_error(e, ErrorCode::E_UNKNOWN_NAME, "use.m");
        check_manifest_pos(e, "use.m", 100);
    }
}
