#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../common/m17a_support.hpp"
#include "../../common/service_kernels_cut.hpp"
#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;
using turbolbm_m17a::TempTree;

namespace {

using turbolbm::test::count_of;
using turbolbm::test::lines_of;
using turbolbm::test::fnv1a64;

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

bool has_line(const std::string& text, const std::string& line) {
    for (const std::string& l : lines_of(text))
        if (l == line) return true;
    return false;
}

std::string sparse_find_text(bool index64) {
    const std::string mul = index64 ? "11400714819323198485ul" : "2654435769u";
    const std::string width = index64 ? "64u" : "32u";
    const std::string empty = index64 ? "0xFFFFFFFFFFFFFFFFul" : "0xFFFFFFFFu";
    return "__attribute__((always_inline))\n"
           "static inline int turbolbm_sparse_find(const GLOBAL index_t* restrict key, const GLOBAL uint* restrict val, const uint bits, const index_t k)\n"
           "{\n"
           "    if (bits == 0u) return -1;\n"
           "    const index_t mask = (((index_t)1) << bits) - (index_t)1;\n"
           "    index_t i = (index_t)(k * " + mul + ") >> (" + width + " - bits);\n"
           "    for (index_t p = (index_t)0; p <= mask; ++p) {\n"
           "        const index_t s = key[i];\n"
           "        if (s == k) return (int)val[i];\n"
           "        if (s == " + empty + ") return -1;\n"
           "        i = (i + (index_t)1) & mask;\n"
           "    }\n"
           "    return -1;\n"
           "}\n"
           "#define sparse_find(name, cell) turbolbm_sparse_find(sp_##name##_key, sp_##name##_val, sp_##name##_bits, (index_t)(cell))\n";
}

const KernelInfo& kernel(const ProgramSource& ps, const std::string& name) {
    for (const KernelInfo& k : ps.kernels)
        if (k.name == name) return k;
    FAIL("no kernel " << name);
    return ps.kernels.front();
}

int arg_index(const KernelInfo& k, const std::string& name) {
    for (std::size_t i = 0; i < k.args.size(); ++i)
        if (k.args[i].name == name) return static_cast<int>(i);
    return -1;
}

void check_five_args(const KernelInfo& k, bool index64, bool written) {
    const int i = arg_index(k, "fld_probe");
    REQUIRE(i >= 0);
    REQUIRE(static_cast<std::size_t>(i) + 4 < k.args.size());
    const KernelArg& payload = k.args[static_cast<std::size_t>(i)];
    const KernelArg& key = k.args[static_cast<std::size_t>(i) + 1];
    const KernelArg& val = k.args[static_cast<std::size_t>(i) + 2];
    const KernelArg& bits = k.args[static_cast<std::size_t>(i) + 3];
    const KernelArg& count = k.args[static_cast<std::size_t>(i) + 4];

    CHECK((payload.type == (written ? turbolbm::ArgType::buffer : turbolbm::ArgType::buffer_const)));
    CHECK((payload.elem == Elem::f32));
    CHECK((payload.src.kind == ArgSource::Kind::field));
    CHECK(payload.src.name == "probe");

    CHECK(key.name == "sp_probe_key");
    CHECK((key.type == turbolbm::ArgType::buffer_const));
    CHECK((key.elem == (index64 ? Elem::i64 : Elem::u32)));
    CHECK((key.src.kind == ArgSource::Kind::sparse_key));
    CHECK(key.src.name == "probe");

    CHECK(val.name == "sp_probe_val");
    CHECK((val.type == turbolbm::ArgType::buffer_const));
    CHECK((val.elem == Elem::u32));
    CHECK((val.src.kind == ArgSource::Kind::sparse_value));
    CHECK(val.src.name == "probe");

    CHECK(bits.name == "sp_probe_bits");
    CHECK((bits.type == turbolbm::ArgType::u32));
    CHECK((bits.src.kind == ArgSource::Kind::sparse_bits));
    CHECK(bits.src.name == "probe");

    CHECK(count.name == "sp_probe_count");
    CHECK((count.type == turbolbm::ArgType::u32));
    CHECK((count.src.kind == ArgSource::Kind::sparse_count));
    CHECK(count.src.name == "probe");

    CHECK(arg_index(k, "fld_probe") == i);
}

}

TEST_CASE("generated text: 32-bit, D2Q9 and D3Q19, probe read through sparse_find") {
    for (const std::string lat : {"d2q9", "d3q19"}) {
        TempTree tmp("text32");
        ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        turbolbm_m17a::add_test_modules(reg, tmp, true, false, false);
        const std::array<std::uint32_t, 3> owned = lat == "d2q9" ? std::array<std::uint32_t, 3>{12, 10, 1} : std::array<std::uint32_t, 3>{8, 6, 4};
        const ModelConfig cfg = turbolbm_m17a::config(lat, owned, {"test.sparse"});
        const ProgramSource ps = assemble(reg, cfg);

        const std::string find = sparse_find_text(false);
        CHECK(contains(ps.text, find));
        CHECK(count_of(ps.text, "turbolbm_sparse_find(const GLOBAL") == 1);
        CHECK(count_of(ps.text, "#define sparse_find(") == 1);
        CHECK_FALSE(contains(ps.text, "for (;;)"));
        const std::size_t at_find = ps.text.find("static inline int turbolbm_sparse_find(");
        REQUIRE(at_find != std::string::npos);
        CHECK(ps.text.find("#define FIELD_READ(name, cell) FR_##name(cell)") < at_find);
        CHECK(ps.text.find("#define FIELD_WRITE_C(name, cell, c, v) FWC_##name(cell, c, v)") < at_find);
        CHECK(ps.text.find("#define FR_u(c) ") < at_find);

        CHECK(has_line(ps.text, "#define FR_probe(c) fld_probe_ld(fld_probe, (ulong)(c))"));
        CHECK(has_line(ps.text, "#define FRC_probe(c, k) fld_probe_ld(fld_probe, (ulong)(k) * (ulong)sp_probe_count + (ulong)(c))"));
        CHECK(ps.text.find("#define FR_probe(c) ") < at_find);
        CHECK_FALSE(contains(ps.text, "#define FW_probe("));
        CHECK_FALSE(contains(ps.text, "#define FWC_probe("));

        check_five_args(kernel(ps, "fused_main_writing"), false, false);
        CHECK(arg_index(kernel(ps, "fused_main_lean"), "fld_probe") < 0);
        CHECK(arg_index(kernel(ps, "fused_main_lean"), "sp_probe_key") < 0);
        const std::size_t head = ps.text.find("KERNEL void fused_main_writing(");
        REQUIRE(head != std::string::npos);
        const std::string head_text = ps.text.substr(head, ps.text.find(')', head) - head);
        for (const char* a : {"fld_probe", "sp_probe_key", "sp_probe_val", "sp_probe_bits", "sp_probe_count"}) CHECK(contains(head_text, a));
        CHECK(head_text.find("fld_probe") < head_text.find("sp_probe_key"));
        CHECK(head_text.find("sp_probe_key") < head_text.find("sp_probe_val"));
        CHECK(head_text.find("sp_probe_val") < head_text.find("sp_probe_bits"));
        CHECK(head_text.find("sp_probe_bits") < head_text.find("sp_probe_count"));
        CHECK(contains(ps.text, "FIELD_WRITE(found, n, (float)sparse_find(probe, n));"));
        CHECK_FALSE(contains(ps.text, "11400714819323198485ul"));
    }
}

TEST_CASE("generated text: a written payload has store macros and a writable buffer") {
    TempTree tmp("textw");
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    turbolbm_m17a::add_test_modules(reg, tmp, true, true, false);
    const ModelConfig cfg = turbolbm_m17a::config("d2q9", {12, 10, 1}, {"test.sparse", "test.sparse_copy"});
    const ProgramSource ps = assemble(reg, cfg);

    CHECK(contains(ps.text, sparse_find_text(false)));
    CHECK(has_line(ps.text, "#define FR_probe(c) fld_probe_ld(fld_probe, (ulong)(c))"));
    CHECK(has_line(ps.text, "#define FRC_probe(c, k) fld_probe_ld(fld_probe, (ulong)(k) * (ulong)sp_probe_count + (ulong)(c))"));
    const std::vector<std::string> ls = lines_of(ps.text);
    int fw = 0, fwc = 0;
    for (const std::string& l : ls) {
        if (l.rfind("#define FW_probe(", 0) == 0) {
            ++fw;
            CHECK(contains(l, "fld_probe_st(fld_probe, (ulong)(c), (v))"));
        }
        if (l.rfind("#define FWC_probe(", 0) == 0) {
            ++fwc;
            CHECK(contains(l, "fld_probe_st(fld_probe, (ulong)(k) * (ulong)sp_probe_count + (ulong)(c)"));
        }
    }
    CHECK(fw == 1);
    CHECK(fwc == 1);

    check_five_args(kernel(ps, "fused_main_lean"), false, true);
    check_five_args(kernel(ps, "fused_main_writing"), false, true);
}

TEST_CASE("generated text: a mocked 64-bit block (2^32 cells) has the 64-bit text and i64 keys") {
    TempTree tmp("text64");
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    turbolbm_m17a::add_test_modules(reg, tmp, true, false, false);
    const ModelConfig cfg = turbolbm_m17a::config("d3q19", {2048, 2048, 1024}, {"test.sparse"});
    REQUIRE(cfg.block.index64());
    const ProgramSource ps = assemble(reg, cfg);

    CHECK(contains(ps.text, sparse_find_text(true)));
    CHECK(contains(ps.text, "typedef ulong index_t;"));
    CHECK(contains(ps.text, "(index_t)(k * 11400714819323198485ul) >> (64u - bits)"));
    CHECK(contains(ps.text, "if (s == 0xFFFFFFFFFFFFFFFFul) return -1;"));
    CHECK_FALSE(contains(ps.text, "2654435769u"));
    CHECK_FALSE(contains(ps.text, "for (;;)"));
    check_five_args(kernel(ps, "fused_main_writing"), true, false);
}

TEST_CASE("a program without sparse fields has no sparse text and keeps its bytes") {
    struct Frozen {
        const char* lat;
        std::array<std::uint32_t, 3> owned;
        WallMode wall;
        std::uint64_t hash;
    };
    const Frozen frozen[] = {
        {"d2q9", {12, 10, 1}, WallMode::one_step, 13110881007532474833ull},
        {"d3q19", {8, 6, 4}, WallMode::one_step, 5563012307987395588ull},
        {"d2q9", {12, 10, 1}, WallMode::implicit, 880318581737168032ull},
        {"d3q19", {2048, 2048, 1024}, WallMode::one_step, 1117780596865708931ull},
    };
    TempTree tmp("textplain");
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    turbolbm_m17a::add_test_modules(reg, tmp, true, true, true);
    for (const Frozen& f : frozen) {
        const ModelConfig cfg = turbolbm_m17a::config(f.lat, f.owned, {}, f.wall);
        const ProgramSource ps = assemble(reg, cfg);
        CHECK_FALSE(contains(ps.text, "sparse_find"));
        CHECK_FALSE(contains(ps.text, "sp_probe"));
        CHECK_FALSE(contains(ps.text, "FRC_"));
        for (const KernelInfo& k : ps.kernels)
            for (const KernelArg& a : k.args) CHECK(a.name.rfind("sp_", 0) != 0);
        CHECK(turbolbm_test::has_view_outgoing(ps.text));
        CHECK(fnv1a64(turbolbm_test::before_service_kernels(ps.text)) == f.hash);
    }
}

TEST_CASE("FIELD_READ_C is defined where the token occurs, for the vector fields that are read") {
    const std::string toml = R"toml(
[module]
name     = "test.rc"
requires = ["boundary.wall", "velocity:f"]

[[field]]
name         = "sink2"
element      = "f32"
kind         = "scalar"
mirror       = "mirrored"
persistence  = "derived"
si_exponents = [0, 0, 0, 0]
output       = true

[[fragment]]
stage    = "observe"
set      = "f"
file     = "rc.clh"
flavours = ["writing"]
reads    = ["u"]
writes   = ["sink2"]
)toml";
    TempTree tmp("textrc");
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    reg.add(turbolbm_m17a::write_and_parse(tmp, "rc", toml, {{"rc.clh", "FIELD_WRITE(sink2, n, FIELD_READ_C(u, n, 1));\n"}}));
    turbolbm_m17a::add_test_modules(reg, tmp, true, false, false);

    const ProgramSource used = assemble(reg, turbolbm_m17a::config("d2q9", {12, 10, 1}, {"test.rc"}));
    CHECK(has_line(used.text, "#define FIELD_READ_C(name, cell, c) FRC_##name(cell, c)"));
    CHECK(has_line(used.text, "#define FRC_u(c, k) fld_u_ld(fld_u, (ulong)(k) * N_PAD + (ulong)(c))"));
    CHECK_FALSE(contains(used.text, "#define FRC_rho("));
    CHECK_FALSE(contains(used.text, "#define FRC_celltype("));
    CHECK_FALSE(contains(used.text, "sparse_find"));

    const ProgramSource sparse = assemble(reg, turbolbm_m17a::config("d2q9", {12, 10, 1}, {"test.sparse"}));
    CHECK_FALSE(contains(sparse.text, "#define FIELD_READ_C("));
    CHECK(contains(sparse.text, "#define FRC_probe(c, k) "));
}
