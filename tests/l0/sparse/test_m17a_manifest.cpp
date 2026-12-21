#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../common/m17a_support.hpp"
#include "../modules_core/modules_root.hpp"
#include "base/error.hpp"
#include "model/model.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"
#include "model/registry/celltype.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm::model;
using turbolbm_m17a::TempTree;

namespace {

const std::string kHead = "[module]\nname = \"test.m\"\n\n";

Module parse(const std::string& body) {
    TempTree tmp("manifest");
    return turbolbm_m17a::write_and_parse(tmp, "m", kHead + body);
}

void expect_manifest_error(const std::string& body) {
    const AssemblyError e = turbolbm_m17a::expect_assembly_error([&] { (void)parse(body); });
    CHECK((e.code() == ErrorCode::E_MANIFEST));
    CHECK(e.module() == "test.m");
    CHECK(e.pos().line > 0);
}

const char* kEntries = "entries = { class = \"kind:fluid\", near = \"kind:wall\", stencil = \"lattice(f)\" }";

std::string field(const std::string& kind, const std::string& extra) {
    return "[[field]]\nname = \"a\"\nelement = \"f32\"\nkind = \"" + kind + "\"\n" + extra + "\n";
}

void assemble_bad(const std::string& body) {
    TempTree tmp("badclass");
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    reg.add(turbolbm_m17a::write_and_parse(tmp, "bad", "[module]\nname = \"test.bad\"\nrequires = [\"boundary.wall\", \"velocity:f\"]\n\n" + body));
    (void)assemble(reg, turbolbm_m17a::config("d2q9", {12, 10, 1}, {"test.bad"}));
}

std::string probe_with(const std::string& entries, const std::string& initial = "initial = \"u\"") {
    return "[[field]]\nname = \"probe\"\nelement = \"f32\"\nkind = \"sparse(3)\"\npersistence = \"checkpointed\"\n" + entries + "\n" + initial + "\n";
}

}

TEST_CASE("manifest keys: sparse(n) gives n components") {
    for (const std::uint32_t n : {1u, 2u, 3u, 4u, 19u, 27u}) {
        const Module m = parse(field("sparse(" + std::to_string(n) + ")", kEntries));
        REQUIRE(m.fields.size() == 1);
        CHECK((m.fields[0].kind == FieldKind::sparse));
        CHECK(m.fields[0].components == n);
        CHECK((m.fields[0].element == Elem::f32));
    }
    const Module bare = parse(field("sparse", kEntries));
    REQUIRE(bare.fields.size() == 1);
    CHECK((bare.fields[0].kind == FieldKind::sparse));
    CHECK(bare.fields[0].components == 1);
    for (const char* el : {"u32", "i32"}) {
        const Module m = parse("[[field]]\nname = \"a\"\nelement = \"" + std::string(el) + "\"\nkind = \"sparse(2)\"\n" + kEntries + "\n");
        CHECK((m.fields[0].element == (std::string(el) == "u32" ? Elem::u32 : Elem::i32)));
    }
    CHECK_FALSE(bare.fields[0].per_direction);
    CHECK(parse(field("sparse(19)", std::string(kEntries) + "\nper_direction = true")).fields[0].per_direction);
    for (const char* k : {"sparse(0)", "sparse(28)"})
        CHECK_THROWS_AS((void)parse(field(k, kEntries)), AssemblyError);
}

TEST_CASE("manifest keys: entries, initial and the rule of a cell-type group are parsed") {
    const Module m = parse(
        "[[field]]\nname = \"a\"\nelement = \"f32\"\nkind = \"sparse(3)\"\nentries = { class = \"kind:fluid\", near = \"kind:wall\", stencil = \"lattice(f)\" }\ninitial = \"u\"\n\n"
        "[[field]]\nname = \"b\"\nelement = \"u32\"\nkind = \"sparse\"\nentries = { class = \"kind:wall\" }\n\n"
        "[[celltype]]\nname = \"moving_adjacent\"\nwidth = 1\nvalues = [\"clear\", \"set\"]\nrule = { class = \"kind:fluid\", near = \"kind:moving_wall\", stencil = \"lattice(f)\" }\n\n"
        "[[celltype]]\nname = \"plain\"\nwidth = 2\nvalues = [\"a\", \"b\", \"c\", \"d\"]\n");
    REQUIRE(m.fields.size() == 2);
    REQUIRE(m.fields[0].entries.has_value());
    CHECK(m.fields[0].entries->cls == "kind:fluid");
    CHECK(m.fields[0].entries->near == "kind:wall");
    CHECK(m.fields[0].entries->stencil == "lattice(f)");
    CHECK(m.fields[0].initial == "u");
    REQUIRE(m.fields[1].entries.has_value());
    CHECK(m.fields[1].entries->cls == "kind:wall");
    CHECK(m.fields[1].entries->near.empty());
    CHECK(m.fields[1].entries->stencil.empty());
    CHECK(m.fields[1].initial.empty());
    REQUIRE(m.celltypes.size() == 2);
    REQUIRE(m.celltypes[0].rule.has_value());
    CHECK(m.celltypes[0].rule->cls == "kind:fluid");
    CHECK(m.celltypes[0].rule->near == "kind:moving_wall");
    CHECK(m.celltypes[0].rule->stencil == "lattice(f)");
    CHECK_FALSE(m.celltypes[1].rule.has_value());
    const Module faces = parse(field("sparse(1)", "entries = { class = \"kind:fluid\", near = \"kind:wall\", stencil = \"faces\" }"));
    CHECK(faces.fields[0].entries->stencil == "faces");
}

TEST_CASE("manifest keys: each error case is E_MANIFEST") {
    SUBCASE("entries on a field that is not sparse") {
        expect_manifest_error(field("vector(3)", kEntries));
        expect_manifest_error(field("scalar", kEntries));
    }
    SUBCASE("initial on a field that is not sparse") { expect_manifest_error(field("scalar", "initial = \"u\"")); }
    SUBCASE("per_direction on a field that is not sparse") { expect_manifest_error(field("scalar", "per_direction = true")); }
    SUBCASE("a sparse field without entries") {
        expect_manifest_error(field("sparse(3)", ""));
        expect_manifest_error(field("sparse", "initial = \"u\""));
    }
    SUBCASE("rule on a group wider than one bit") {
        expect_manifest_error(
            "[[celltype]]\nname = \"g\"\nwidth = 2\nvalues = [\"a\", \"b\", \"c\", \"d\"]\nrule = { class = \"kind:fluid\", near = \"kind:wall\", stencil = \"lattice(f)\" }\n");
    }
    SUBCASE("near without stencil, stencil without near") {
        expect_manifest_error(field("sparse(3)", "entries = { class = \"kind:fluid\", near = \"kind:wall\" }"));
        expect_manifest_error(field("sparse(3)", "entries = { class = \"kind:fluid\", stencil = \"lattice(f)\" }"));
        expect_manifest_error(
            "[[celltype]]\nname = \"g\"\nwidth = 1\nvalues = [\"clear\", \"set\"]\nrule = { class = \"kind:fluid\", near = \"kind:wall\" }\n");
        expect_manifest_error(
            "[[celltype]]\nname = \"g\"\nwidth = 1\nvalues = [\"clear\", \"set\"]\nrule = { class = \"kind:fluid\", stencil = \"lattice(f)\" }\n");
    }
    SUBCASE("an unknown key in the inline table") {
        expect_manifest_error(field("sparse(3)", "entries = { class = \"kind:fluid\", nera = \"kind:wall\", stencil = \"lattice(f)\" }"));
        expect_manifest_error(
            "[[celltype]]\nname = \"g\"\nwidth = 1\nvalues = [\"clear\", \"set\"]\nrule = { class = \"kind:fluid\", near = \"kind:wall\", stencil = \"lattice(f)\", extra = \"x\" }\n");
    }
}

TEST_CASE("manifest keys: class, stencil and initial text are checked at assembly") {
    SUBCASE("a valid module assembles") {
        CHECK_NOTHROW(assemble_bad(probe_with(std::string("entries = ") + turbolbm_m17a::kNearWallRule)));
    }
    SUBCASE("E_CLASS: a bare value name as class") {
        const auto e = turbolbm_m17a::expect_assembly_error([&] { assemble_bad(probe_with("entries = { class = \"fluid\" }")); });
        CHECK((e.code() == ErrorCode::E_CLASS));
        CHECK(e.module() == "test.bad");
    }
    SUBCASE("E_CLASS: an unknown value in near") {
        const auto e = turbolbm_m17a::expect_assembly_error(
            [&] { assemble_bad(probe_with("entries = { class = \"kind:fluid\", near = \"kind:ghost\", stencil = \"lattice(f)\" }")); });
        CHECK((e.code() == ErrorCode::E_CLASS));
    }
    SUBCASE("E_CLASS: a stencil that is not in the grammar") {
        const auto e = turbolbm_m17a::expect_assembly_error(
            [&] { assemble_bad(probe_with("entries = { class = \"kind:fluid\", near = \"kind:wall\", stencil = \"diagonal\" }")); });
        CHECK((e.code() == ErrorCode::E_CLASS));
    }
    SUBCASE("E_UNKNOWN_NAME: a stencil of a set that is not in the program") {
        const auto e = turbolbm_m17a::expect_assembly_error(
            [&] { assemble_bad(probe_with("entries = { class = \"kind:fluid\", near = \"kind:wall\", stencil = \"lattice(zz)\" }")); });
        CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
    }
    SUBCASE("E_UNKNOWN_NAME: initial names no registry field") {
        const auto e = turbolbm_m17a::expect_assembly_error(
            [&] { assemble_bad(probe_with("entries = { class = \"kind:fluid\" }", "initial = \"nosuch\"")); });
        CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
        CHECK(e.module() == "test.bad");
    }
    SUBCASE("E_CLASS: the rule of a group is checked the same way") {
        const auto e = turbolbm_m17a::expect_assembly_error([&] {
            assemble_bad("[[celltype]]\nname = \"tag\"\nwidth = 1\nvalues = [\"clear\", \"set\"]\n"
                         "rule = { class = \"fluid\", near = \"kind:wall\", stencil = \"lattice(f)\" }\n");
        });
        CHECK((e.code() == ErrorCode::E_CLASS));
    }
}

TEST_CASE("registry: a sparse field has no per-cell bytes and carries its manifest keys") {
    SUBCASE("FieldRegistry directly") {
        FieldRegistry r(BlockGeometry{{4, 4, 4}, {false, false, false}, 0});
        FieldSpec rho;
        rho.name = "rho";
        rho.elem = Elem::f32;
        rho.kind = FieldKind::scalar;
        r.add(rho);
        FieldSpec s;
        s.name = "s";
        s.elem = Elem::f32;
        s.kind = FieldKind::sparse;
        s.components = 3;
        s.entries = NeighbourRuleDecl{"kind:fluid", "kind:wall", "lattice(f)", {}};
        s.initial = "u";
        CHECK_NOTHROW(r.add(s));
        REQUIRE(r.find("s") != nullptr);
        CHECK(r.find("s")->components == 3);
        CHECK(r.find("s")->initial == "u");
        CHECK(r.bytes_per_cell() == 4);
        CHECK(r.footprint_bytes() == 4ull * 64);
        CHECK(r.footprint_bytes(BlockGeometry{{2, 2, 2}, {false, false, false}, 0}) == 4ull * 8);
        CHECK(turbolbm_m17a::expect_error_kind([&] { (void)r.buffer_bytes("s"); }) == turbolbm::ErrorKind::InvalidArgument);
        CHECK(r.buffer_bytes("rho") == 256);

        const CelltypeLayout layout = CelltypeLayout::allocate(std::vector<BitGroupRequest>{
            {"kind", 3, {"fluid", "wall", "moving_wall", "equilibrium", "pressure"}, {"wall", "moving_wall", "pressure"}, {"wall", "moving_wall", "pressure"}, "boundary.wall"}});
        const MemoryReport rep = r.report(layout);
        bool found = false;
        for (const FieldRow& row : rep.rows)
            if (row.name == "s") {
                found = true;
                CHECK(row.bytes_per_cell == 0);
                CHECK(row.bytes == 0);
                CHECK(row.components == 3);
            }
        CHECK(found);

        FieldSpec p;
        p.name = "p";
        p.elem = Elem::f32;
        p.kind = FieldKind::lagrangian;
        const std::uint64_t per_cell = r.bytes_per_cell();
        CHECK_NOTHROW(r.add(p));
        REQUIRE(r.find("p") != nullptr);
        CHECK(r.bytes_per_cell() == per_cell);
    }
    SUBCASE("build_registry with test.sparse") {
        TempTree tmp("regsparse");
        ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        turbolbm_m17a::add_test_modules(reg, tmp, true, false, false);
        const ModelConfig with = turbolbm_m17a::config("d2q9", {12, 10, 1}, {"test.sparse"});
        const ModelConfig without = turbolbm_m17a::config("d2q9", {12, 10, 1}, {});
        const ModelRegistry a = build_registry(resolve(reg, with.modules), with);
        const ModelRegistry b = build_registry(resolve(reg, without.modules), without);
        const FieldSpec* probe = a.fields.find("probe");
        REQUIRE(probe != nullptr);
        CHECK((probe->kind == FieldKind::sparse));
        CHECK(probe->components == 3);
        CHECK((probe->elem == Elem::f32));
        REQUIRE(probe->entries.has_value());
        CHECK(probe->entries->cls == "kind:fluid");
        CHECK(probe->entries->near == "kind:wall");
        CHECK(probe->entries->stencil == "lattice(f)");
        CHECK(probe->initial == "u");
        CHECK(b.fields.find("probe") == nullptr);
        CHECK(a.fields.bytes_per_cell() == b.fields.bytes_per_cell() + 4);
        CHECK(a.fields.footprint_bytes() == b.fields.footprint_bytes() + 4ull * 120);
    }
}
