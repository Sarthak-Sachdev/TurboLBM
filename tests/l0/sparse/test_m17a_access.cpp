#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "../../common/m17a_support.hpp"
#include "../modules_core/modules_root.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;
using turbolbm_m17a::TempTree;

namespace {

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

using turbolbm::test::ends_with;

std::string quoted_list(const std::vector<std::string>& v) {
    std::string out = "[";
    for (std::size_t i = 0; i < v.size(); ++i) out += (i ? ", \"" : "\"") + v[i] + "\"";
    return out + "]";
}

struct Acc {
    std::string text;
    std::vector<std::string> reads, writes;
    bool uses_probe_faces = false;
    bool second_field = false;
    bool no_sparse = false;

    std::string toml() const {
        std::string t = R"toml(
[module]
name     = "test.acc"
requires = ["boundary.wall", "velocity:f"]
)toml";
        const auto sparse_field = [](const std::string& name) {
            return std::string("\n[[field]]\nname        = \"") + name + "\"\nelement     = \"f32\"\nkind        = \"sparse(3)\"\npersistence = \"checkpointed\"\nentries     = " +
                   turbolbm_m17a::kNearWallRule + "\ninitial     = \"u\"\n";
        };
        if (!no_sparse) t += sparse_field("probe");
        if (second_field) t += sparse_field("other");
        t += R"toml(

[[field]]
name         = "sink"
element      = "f32"
kind         = "scalar"
mirror       = "mirrored"
persistence  = "derived"
si_exponents = [0, 0, 0, 0]
output       = true

[[fragment]]
stage    = "observe"
set      = "f"
file     = "x.clh"
flavours = ["writing"]
)toml";
        t += "reads    = " + quoted_list(reads) + "\n";
        t += "writes   = " + quoted_list(writes) + "\n";
        if (uses_probe_faces) t += "\n[[uses]]\nfield = \"probe\"\nwhere = \"faces\"\n";
        return t;
    }

    void assemble_it() const {
        TempTree tmp("access");
        ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        reg.add(turbolbm_m17a::write_and_parse(tmp, "acc", toml(), {{"x.clh", text}}));
        (void)assemble(reg, turbolbm_m17a::config("d2q9", {12, 10, 1}, {"test.acc"}));
    }
};

void check_form_error(const AssemblyError& e, std::uint32_t line, const std::string& name) {
    CHECK((e.code() == ErrorCode::E_ACCESS_FORM));
    CHECK(e.module() == "test.acc");
    CHECK(ends_with(e.pos().file, "x.clh"));
    CHECK(e.pos().line == line);
    CHECK(contains(e.what(), name));
}

}

TEST_CASE("entry access: accepted forms") {
    SUBCASE("read and write at e = sparse_find(probe, n), component macros") {
        Acc a;
        a.text =
            "const int e = sparse_find(probe, n);\n"
            "const float a = FIELD_READ_C(probe, e, 0);\n"
            "FIELD_WRITE_C(probe, e, 1, a);\n"
            "FIELD_WRITE(sink, n, a);\n";
        a.writes = {"probe", "sink"};
        CHECK_NOTHROW(a.assemble_it());
    }
    SUBCASE("FIELD_READ and FIELD_WRITE of the first component at the entry") {
        Acc a;
        a.text =
            "const int e = sparse_find(probe, n);\n"
            "const float a = FIELD_READ(probe, e);\n"
            "FIELD_WRITE(probe, e, a);\n"
            "FIELD_WRITE(sink, n, a);\n";
        a.writes = {"probe", "sink"};
        CHECK_NOTHROW(a.assemble_it());
    }
    SUBCASE("a read of the payload alone (declared under reads)") {
        Acc a;
        a.text =
            "const int e = sparse_find(probe, n);\n"
            "FIELD_WRITE(sink, n, FIELD_READ_C(probe, e, 2));\n";
        a.reads = {"probe"};
        a.writes = {"sink"};
        CHECK_NOTHROW(a.assemble_it());
    }
}

TEST_CASE("entry access: payload access without sparse_find(F, n) is a form error") {
    SUBCASE("FIELD_WRITE_C(probe, e, 0, x) without sparse_find(probe, n)") {
        Acc a;
        a.text =
            "const int e = 0;\n"
            "FIELD_WRITE_C(probe, e, 0, 1.0f);\n";
        a.writes = {"probe"};
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        check_form_error(e, 2, "probe");
    }
    SUBCASE("FIELD_READ_C(probe, e, 0) without sparse_find(probe, n)") {
        Acc a;
        a.text =
            "const int e = 0;\n"
            "FIELD_WRITE(sink, n, FIELD_READ_C(probe, e, 0));\n";
        a.reads = {"probe"};
        a.writes = {"sink"};
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        check_form_error(e, 2, "probe");
    }
    SUBCASE("FIELD_WRITE(probe, e, x) without sparse_find(probe, n)") {
        Acc a;
        a.text =
            "const int e = 0;\n"
            "FIELD_WRITE(probe, e, 1.0f);\n";
        a.writes = {"probe"};
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        check_form_error(e, 2, "probe");
    }
    SUBCASE("a sparse_find of another field does not license the access") {
        Acc a;
        a.text =
            "const int e = sparse_find(u, n);\n"
            "FIELD_WRITE_C(probe, e, 0, 1.0f);\n";
        a.reads = {"u"};
        a.writes = {"probe"};
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        CHECK((e.code() == ErrorCode::E_ACCESS_FORM));
        CHECK(ends_with(e.pos().file, "x.clh"));
    }
    SUBCASE("a cell argument that is not one identifier") {
        Acc a;
        a.text =
            "const int e = sparse_find(probe, n);\n"
            "FIELD_WRITE_C(probe, e + 1, 0, 1.0f);\n";
        a.writes = {"probe"};
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        check_form_error(e, 2, "probe");
    }
}

TEST_CASE("entry access: sparse_find of a field that is not sparse") {
    Acc a;
    a.text = "FIELD_WRITE(sink, n, (float)sparse_find(u, n));\n";
    a.reads = {"u"};
    a.writes = {"sink"};
    const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
    check_form_error(e, 1, "u");
    CHECK(e.requirement() == "ARCH-47");
}

TEST_CASE("entry access: sparse_find at another cell is a neighbour read that needs [[uses]]") {
    Acc a;
    a.text =
        "const index_t m = n;\n"
        "const int e = sparse_find(probe, m);\n"
        "FIELD_WRITE(sink, n, (float)e);\n";
    a.reads = {"probe"};
    a.writes = {"sink"};
    const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
    CHECK((e.code() == ErrorCode::E_ACCESS_UNDECLARED));
    CHECK(e.module() == "test.acc");
    CHECK(ends_with(e.pos().file, "x.clh"));
    CHECK(e.pos().line == 2);
    CHECK(contains(e.what(), "probe"));

    a.uses_probe_faces = true;
    CHECK_NOTHROW(a.assemble_it());
}

TEST_CASE("a FIELD_WRITE at a cell other than n keeps its error text (now reported by the access check)") {
    Acc a;
    a.text =
        "const index_t m = n;\n"
        "FIELD_WRITE(sink, m, 1.0f);\n";
    a.writes = {"sink"};
    const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
    CHECK((e.code() == ErrorCode::E_ACCESS_FORM));
    CHECK(e.module() == "test.acc");
    CHECK(e.requirement() == "ARCH-21");
    CHECK(ends_with(e.pos().file, "x.clh"));
    CHECK(e.pos().line == 2);
    CHECK(contains(e.what(), "[ARCH-21]"));
    CHECK(contains(e.what(), "FIELD_WRITE at cell 'm': a fragment writes only its own cell n [ARCH-21]"));

    SUBCASE("at n it is accepted") {
        Acc ok;
        ok.text = "FIELD_WRITE(sink, n, 1.0f);\n";
        ok.writes = {"sink"};
        CHECK_NOTHROW(ok.assemble_it());
    }
}

namespace {

void check_form_error_between(const AssemblyError& e, std::uint32_t lo, std::uint32_t hi) {
    CHECK((e.code() == ErrorCode::E_ACCESS_FORM));
    CHECK(e.module() == "test.acc");
    CHECK(ends_with(e.pos().file, "x.clh"));
    CHECK(e.pos().line >= lo);
    CHECK(e.pos().line <= hi);
    CHECK(contains(e.what(), "probe"));
}

}

TEST_CASE("entry rule: the entry variable is assigned only sparse_find(F, n) or an integer literal") {
    SUBCASE("a write at n is refused although the fragment calls sparse_find(probe, n)") {
        Acc a;
        a.text =
            "const int e = sparse_find(probe, n);\n"
            "FIELD_WRITE_C(probe, n, 0, 1.0f);\n";
        a.writes = {"probe"};
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        check_form_error_between(e, 2, 2);
    }
    SUBCASE("a write at e2 taken from sparse_find(probe, y), with e from sparse_find(probe, n) present") {
        Acc a;
        a.text =
            "const index_t y = n;\n"
            "const int e = sparse_find(probe, n);\n"
            "const int e2 = sparse_find(probe, y);\n"
            "FIELD_WRITE_C(probe, e2, 0, 1.0f);\n"
            "FIELD_WRITE_C(probe, e, 1, 1.0f);\n";
        a.writes = {"probe"};
        a.uses_probe_faces = true;
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        check_form_error_between(e, 3, 4);
    }
    SUBCASE("e assigned an expression") {
        Acc a;
        a.text =
            "const int e = sparse_find(probe, n) + 1;\n"
            "FIELD_WRITE_C(probe, e, 0, 1.0f);\n";
        a.writes = {"probe"};
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        check_form_error_between(e, 1, 2);
    }
    SUBCASE("e assigned an expression later") {
        Acc a;
        a.text =
            "int e = sparse_find(probe, n);\n"
            "e = e + 1;\n"
            "FIELD_WRITE_C(probe, e, 0, 1.0f);\n";
        a.writes = {"probe"};
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        check_form_error_between(e, 2, 3);
    }
    SUBCASE("compound assignment on e") {
        Acc a;
        a.text =
            "int e = sparse_find(probe, n);\n"
            "e += 1;\n"
            "FIELD_WRITE_C(probe, e, 0, 1.0f);\n";
        a.writes = {"probe"};
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        check_form_error_between(e, 2, 3);
    }
    SUBCASE("increment of e") {
        Acc a;
        a.text =
            "int e = sparse_find(probe, n);\n"
            "++e;\n"
            "FIELD_WRITE_C(probe, e, 0, 1.0f);\n";
        a.writes = {"probe"};
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        check_form_error_between(e, 2, 3);
    }
    SUBCASE("accepted: an integer literal and sparse_find(probe, n) are the only assignments") {
        Acc a;
        a.text =
            "int e = -1;\n"
            "const bool c = (n % 2u) == 0u;\n"
            "if (c) e = sparse_find(probe, n);\n"
            "if (e >= 0) FIELD_WRITE_C(probe, e, 0, 1.0f);\n";
        a.writes = {"probe"};
        CHECK_NOTHROW(a.assemble_it());
    }
}

TEST_CASE("entry rule tightened: the only literal is -1, the entry comes from sparse_find of the same field, no &e") {
    SUBCASE("(a) e = 0 after a sparse_find declaration") {
        Acc a;
        a.text =
            "const int e = sparse_find(probe, n);\n"
            "e = 0;\n"
            "FIELD_WRITE_C(probe, e, 0, 1.0f);\n";
        a.writes = {"probe"};
        check_form_error_between(turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); }), 1, 3);
    }
    SUBCASE("(a) the initialiser 0 and a later sparse_find") {
        Acc a;
        a.text =
            "int e = 0;\n"
            "e = sparse_find(probe, n);\n"
            "FIELD_WRITE_C(probe, e, 0, 1.0f);\n";
        a.writes = {"probe"};
        check_form_error_between(turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); }), 1, 3);
    }
    SUBCASE("(b) e takes sparse_find of another sparse field") {
        Acc a;
        a.second_field = true;
        a.text =
            "int e = sparse_find(other, n);\n"
            "e = sparse_find(probe, n);\n"
            "FIELD_WRITE_C(other, e, 0, 1.0f);\n";
        a.writes = {"probe", "other"};
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        CHECK((e.code() == ErrorCode::E_ACCESS_FORM));
        CHECK(e.module() == "test.acc");
        CHECK(ends_with(e.pos().file, "x.clh"));
        CHECK(e.pos().line >= 1);
        CHECK(e.pos().line <= 3);
        CHECK((contains(e.what(), "other") || contains(e.what(), "probe")));
    }
    SUBCASE("(c) the address of e") {
        Acc a;
        a.text =
            "const int e = sparse_find(probe, n);\n"
            "const int* p = &e;\n"
            "FIELD_WRITE_C(probe, e, 0, 1.0f);\n";
        a.writes = {"probe"};
        check_form_error_between(turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); }), 1, 3);
    }
    SUBCASE("accepted: the literal -1 and sparse_find(probe, n)") {
        Acc a;
        a.text =
            "int e = -1;\n"
            "const bool c = (n % 2u) == 0u;\n"
            "if (c) e = sparse_find(probe, n);\n"
            "if (e >= 0) FIELD_WRITE_C(probe, e, 0, 1.0f);\n";
        a.writes = {"probe"};
        CHECK_NOTHROW(a.assemble_it());
    }
}

TEST_CASE("(d): a fragment may not declare or assign n, with or without sparse fields") {
    const auto check_n = [](Acc& a, std::uint32_t line) {
        const auto e = turbolbm_m17a::expect_assembly_error([&] { a.assemble_it(); });
        CHECK((e.code() == ErrorCode::E_ACCESS_FORM));
        CHECK(e.module() == "test.acc");
        CHECK(e.requirement() == "ARCH-21");
        CHECK(ends_with(e.pos().file, "x.clh"));
        CHECK(e.pos().line == line);
        CHECK(contains(e.what(), "n"));
    };
    for (const bool sparse : {false, true}) {
        CAPTURE(sparse);
        const std::string find = sparse ? "const int e = sparse_find(probe, n);\n" : "";
        const std::uint32_t k = sparse ? 1u : 0u;
        const auto make = [&](const std::string& body) {
            Acc a;
            a.no_sparse = !sparse;
            a.text = find + body;
            a.writes = {"sink"};
            if (sparse) a.reads = {"probe"};
            return a;
        };
        SUBCASE("declaration of n in an inner block") {
            Acc a = make("const index_t m = 3;\n{ const index_t n = m; FIELD_WRITE(sink, n, 1.0f); }\n");
            check_n(a, k + 2);
        }
        SUBCASE("n = n + 1") {
            Acc a = make("n = n + 1;\nFIELD_WRITE(sink, n, 1.0f);\n");
            check_n(a, k + 1);
        }
        SUBCASE("n += 1") {
            Acc a = make("n += 1;\nFIELD_WRITE(sink, n, 1.0f);\n");
            check_n(a, k + 1);
        }
        SUBCASE("++n") {
            Acc a = make("++n;\nFIELD_WRITE(sink, n, 1.0f);\n");
            check_n(a, k + 1);
        }
    }
}
