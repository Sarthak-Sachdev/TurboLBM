#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "../../common/text_rules.hpp"
#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/gen_streaming/init.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/modules/registry.hpp"
#include "test_b_support.hpp"
#include "test_c_support.hpp"

using namespace turbolbm::model;
using namespace turbolbm_test_7c;
using turbolbm_test_7b::Ctx;

namespace {

BlockGeometry block(std::array<std::uint32_t, 3> owned) {
    BlockGeometry g;
    g.owned = owned;
    g.split = {false, false, false};
    g.halo = 0;
    return g;
}

struct Combo {
    Elem storage;
    WallMode wall;
    const char* label;
};
constexpr Combo kCombos[] = {{Elem::f32, WallMode::one_step, "f32 one_step"},
                             {Elem::f32, WallMode::implicit, "f32 implicit"},
                             {Elem::f16s, WallMode::one_step, "f16s one_step"},
                             {Elem::f16s, WallMode::implicit, "f16s implicit"}};

const BlockGeometry kBlock = block({6, 5, 4});

const std::string kInline = "__attribute__((always_inline))";
const std::string kProto ="static inline void f_feq_from_moments(const float rho, const float u[3], float feq[19]);";
const std::string kHead =
    "static inline void f_init(const index_t n, const uint4 xyz, GLOBAL pop_f_t* restrict pop_f, "
    "const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL fld_rho_t* restrict fld_rho, const GLOBAL fld_u_t* restrict fld_u) {";

std::string init_text(const Ctx& c, InitFault f = InitFault::none) {
    Emitter e;
    emit_init(e, c.sc, f);
    return e.text();
}

std::string num(std::uint64_t v) { return std::to_string(v); }

std::string u_line(const std::string& cell, std::uint64_t np) {
    std::string s = "const float u[3] = {";
    for (int a = 0; a < 3; ++a) s += std::string(a > 0 ? ", " : "") + "fld_u_ld(fld_u, (ulong)" + std::to_string(a) + " * " + num(np) + "ul + (ulong)" + cell + ")";
    return s + "};";
}

}

TEST_CASE("init uses the stage-7 function: prototype, head, 19 feq calls, one store_out, no loop, kernel head and KernelInfo") {
    for (const Combo& cb : kCombos) {
        INFO(cb.label);
        const Ctx c(kBlock, cb.storage, cb.wall);
        const std::string text = init_text(c);

        const std::vector<std::string> lines = split_lines(text);
        REQUIRE(lines.size() > 3);
        CHECK(lines[0] == kInline);
        CHECK(lines[1] == kProto);
        CHECK(count(text, kInline + "\n" + kProto + "\n") == 1);
        CHECK(count(text, kInline + "\n" + kHead + "\n") == 1);
        CHECK(count(text, kProto + "\n") == 1);
        CHECK(count(text, kHead + "\n") == 1);
        const std::size_t proto_at = find_line(lines, kProto);
        const std::size_t head_at = find_line(lines, kHead);
        CHECK(proto_at < head_at);
        CHECK(head_at < lines.size());
        CHECK(count(text, "f_feq_from_moments(") == 20);
        CHECK(count(text, kProto.substr(0, kProto.size() - 1) + " {") == 0);

        const std::string raw = raw_body_of(text, "f_init");
        const std::string body = body_of(text, "f_init");
        REQUIRE_FALSE(body.empty());
        CHECK(count(body, "f_feq_from_moments(") == 19);
        CHECK(count(body, "f_store_out(n, xyz, 1u, pop_f, fld_celltype, v);") == 1);
        CHECK(count(body, "f_store_out(") == 1);
        CHECK(count_word(body, "for") == 0);
        CHECK(count_word(body, "while") == 0);
        CHECK(count_word(body, "do") == 0);
        CHECK(count(body, "pop_f_ld(") == 0);
        CHECK(has_line(body, "const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);"));
        CHECK(has_line(body, "if (!f_is_updated(c)) return;"));
        const std::vector<std::string> bl = split_lines(body);
        CHECK(find_line(bl, "if (!f_is_updated(c)) return;") < find_line(bl, "f_store_out(n, xyz, 1u, pop_f, fld_celltype, v);"));
        CHECK_FALSE(raw.empty());

        Emitter e;
        emit_init(e, c.sc);
        for (std::size_t line = 1; line <= lines.size(); ++line) {
            const auto hit = e.lines().lookup(static_cast<std::uint32_t>(line));
            REQUIRE(hit.has_value());
            CHECK(hit->first.module == "streaming.inplace");
            CHECK(hit->first.file == "gen:streaming.inplace");
        }
        CHECK(init_text(c) == text);

        Emitter ek;
        const KernelInfo ki = emit_init_kernel(ek, c.sc);
        const std::string ktext = ek.text();
        const std::vector<std::string> kl = split_lines(ktext);
        const std::string expected_head =
            "KERNEL void init_f(GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype, "
            "const GLOBAL fld_rho_t* restrict fld_rho, const GLOBAL fld_u_t* restrict fld_u) {";
        const std::size_t brace = ktext.find('{');
        REQUIRE(brace != std::string::npos);
        CHECK(squeeze(ktext.substr(0, brace + 1)) == squeeze(expected_head));
        CHECK(ktext.rfind("KERNEL void init_f(", 0) == 0);
        std::size_t arg_lines = 0;
        for (const std::string& l : kl)
            if (l.find("restrict") != std::string::npos) {
                ++arg_lines;
                CHECK(count(l, "restrict") == 1);
            }
        CHECK(arg_lines == 4);
        std::size_t open_line = 0;
        while (open_line < kl.size() && kl[open_line].find('{') == std::string::npos) ++open_line;
        REQUIRE(open_line < kl.size());
        Emitter ref;
        c.index->emit_cell(ref);
        std::vector<std::string> want;
        for (const std::string& l : split_lines(ref.text())) want.push_back(trim(l));
        want.push_back("f_init(n, xyz, pop_f, fld_celltype, fld_rho, fld_u);");
        want.push_back("}");
        std::vector<std::string> got;
        for (std::size_t i = open_line + 1; i < kl.size(); ++i)
            if (!trim(kl[i]).empty()) got.push_back(trim(kl[i]));
        CHECK(got == want);
        for (std::size_t line = 1; line <= kl.size(); ++line) CHECK(ek.lines().lookup(static_cast<std::uint32_t>(line)).has_value());

        CHECK(ki.name == "init_f");
        CHECK(ki.domain == std::array<std::uint32_t, 3>{6, 5, 4});
        REQUIRE(ki.args.size() == 4);
        CHECK(ki.args[0].name == "pop_f");
        CHECK(ki.args[0].type == turbolbm::ArgType::buffer);
        CHECK(ki.args[0].elem == cb.storage);
        CHECK(ki.args[0].src.kind == ArgSource::Kind::population);
        CHECK(ki.args[0].src.name == "f");
        const char* names[] = {"fld_celltype", "fld_rho", "fld_u"};
        const char* fields[] = {"celltype", "rho", "u"};
        for (int i = 0; i < 3; ++i) {
            CHECK(ki.args[static_cast<std::size_t>(i) + 1].name == names[i]);
            CHECK(ki.args[static_cast<std::size_t>(i) + 1].type == turbolbm::ArgType::buffer_const);
            CHECK(ki.args[static_cast<std::size_t>(i) + 1].src.kind == ArgSource::Kind::field);
            CHECK(ki.args[static_cast<std::size_t>(i) + 1].src.name == fields[i]);
        }
        CHECK(ki.args[2].elem == Elem::f32);
        CHECK(ki.args[3].elem == Elem::f32);
    }
}

TEST_CASE("second generation only in implicit: 18 wall-like tests after the store in implicit, none in one_step, one_step equals implicit without it") {
    for (const Elem storage : {Elem::f32, Elem::f16s}) {
        INFO("storage " << (storage == Elem::f32 ? "f32" : "f16s"));
        const Ctx imp(kBlock, storage, WallMode::implicit);
        const Ctx one(kBlock, storage, WallMode::one_step);
        const std::string t_imp = init_text(imp);
        const std::string t_imp_no = init_text(imp, InitFault::no_second_generation);
        const std::string t_one = init_text(one);
        const std::string t_one_fault = init_text(one, InitFault::no_second_generation);

        const std::string store_call = "f_store_out(n, xyz, 1u, pop_f, fld_celltype, v);";
        const std::vector<std::string> il = split_lines(body_of(t_imp, "f_init"));
        const std::size_t at = find_line(il, store_call);
        REQUIRE(at < il.size());
        std::size_t wall_tests = 0;
        for (std::size_t i = 0; i < il.size(); ++i)
            if (il[i].find("if (f_is_wall_like(") != std::string::npos) {
                CHECK(i > at);
                ++wall_tests;
            }
        CHECK(wall_tests == 18);

        const std::size_t N = 120;
        std::size_t seen = 0;
        for (std::size_t i = at + 1; i < il.size(); ++i) {
            if (il[i].find("if (f_is_wall_like(") == std::string::npos) continue;
            ++seen;
            const std::size_t k = seen;
            INFO("direction " << k);
            CHECK(il[i].find("(ulong)nb" + num(k) + ")") != std::string::npos);
            const std::vector<std::string> blk = brace_block(il, i);
            REQUIRE_FALSE(blk.empty());
            std::string joined;
            for (std::size_t j = 1; j < blk.size(); ++j) joined += blk[j] + "\n";
            CHECK(count(joined, "pop_f_st(") == 2);
            CHECK(count(joined, "e0[" + num(k) + "]") == 2);
            if (k % 2 == 1) {
                CHECK(count(joined, "(ulong)nb" + num(k)) == 2);
                CHECK(count(joined, num(k * N) + "ul") == 1);
                CHECK(count(joined, num((k + 1) * N) + "ul") == 1);
            } else {
                CHECK(count(joined, "nb" + num(k)) == 0);
                CHECK(count(joined, num((k - 1) * N) + "ul") == 1);
                CHECK(count(joined, num(k * N) + "ul") == 1);
            }
        }
        CHECK(seen == 18);

        const std::string b_no = body_of(t_imp_no, "f_init");
        CHECK(count(b_no, "f_is_wall_like(") == 0);
        CHECK(count(b_no, "f_feq_from_moments(") == 19);
        CHECK(count(b_no, store_call) == 1);
        CHECK(count(b_no, "pop_f_st(") == 0);

        const std::string b_one = body_of(t_one, "f_init");
        CHECK(count(b_one, "f_is_wall_like(") == 0);
        CHECK(count(b_one, "pop_f_st(") == 0);
        CHECK(t_one == t_one_fault);
        CHECK(raw_body_of(t_one, "f_init") == raw_body_of(t_imp_no, "f_init"));
        CHECK(t_one == t_imp_no);
        CHECK(t_imp != t_imp_no);
    }
}

TEST_CASE("prepared moments: rho and u are read from the fields at n and at every m<k>, the tag is never read") {
    for (const Combo& cb : kCombos) {
        INFO(cb.label);
        const Ctx c(kBlock, cb.storage, cb.wall);
        const std::string text = init_text(c);
        const std::string body = body_of(text, "f_init");
        REQUIRE_FALSE(body.empty());

        CHECK(count(body, "const float rho = fld_rho_ld(fld_rho, (ulong)n);") == 1);
        CHECK(count(body, u_line("n", 120)) == 1);
        for (std::size_t k = 1; k < 19; ++k) {
            INFO("direction " << k);
            CHECK(count(body, "const float rho = fld_rho_ld(fld_rho, (ulong)m" + num(k) + ");") == 1);
            CHECK(count(body, u_line("m" + num(k), 120)) == 1);
        }
        CHECK(count(body, "const float u[3] = ") == 19);
        CHECK(count(body, "fld_rho_ld(fld_rho, (ulong)n)") >= 1);
        for (std::size_t a = 0; a < 3; ++a) CHECK(count(body, "fld_u_ld(fld_u, (ulong)" + num(a) + " * 120ul + (ulong)n)") >= 1);
        CHECK(count(body, "fld_u_ld(fld_u, (ulong)2 * 120ul + (ulong)n)") >= 1);
        for (std::size_t k = 1; k < 19; ++k) {
            INFO("direction " << k);
            const std::string m = "(ulong)m" + num(k);
            CHECK(count(body, "fld_rho_ld(fld_rho, " + m + ")") >= 1);
            for (std::size_t a = 0; a < 3; ++a) CHECK(count(body, "fld_u_ld(fld_u, (ulong)" + num(a) + " * 120ul + " + m + ")") >= 1);
            CHECK(count(body, "const index_t m" + num(k) + " = ") == 1);
            CHECK(count(body, "f_is_updated(fld_celltype_ld(fld_celltype, (ulong)nb" + num(k) + "))") >= 1);
        }
        CHECK(count(text, "CELL_HAS(") == 0);
        CHECK(count(text, "wall_adjacent") == 0);
        CHECK(count(text, "CT_MASK") == 0);
        CHECK(count(text, "fld_force") == 0);
        CHECK(count(text, "fld_rho_st(") == 0);
        CHECK(count(text, "fld_u_st(") == 0);
    }
}

TEST_CASE("init 64-bit literals: with N' = 2^32 the field offsets and slot offsets are ul literals") {
    const BlockGeometry big = block({65536, 65536, 1});
    for (const WallMode w : {WallMode::one_step, WallMode::implicit}) {
        const Ctx c(big, Elem::f32, w);
        const std::string body = body_of(init_text(c), "f_init");
        REQUIRE_FALSE(body.empty());
        CHECK(count(body, "fld_u_ld(fld_u, (ulong)2 * 4294967296ul + (ulong)n)") >= 1);
        CHECK(count(body, "fld_u_ld(fld_u, (ulong)2 * 120ul") == 0);
        if (w == WallMode::implicit) {
            CHECK(count(body, "4294967296ul") > 0);
            CHECK(count(body, "8589934592ul") > 0);
        }
    }
}

TEST_CASE("init on a split block: halo 1 on x gives N' = 160 for every field and slot offset, the launch still covers the 120 owned cells") {
    BlockGeometry g;
    g.owned = {6, 5, 4};
    g.split = {true, false, false};
    g.halo = 1;
    REQUIRE(g.cells_padded() == 160);
    for (const WallMode w : {WallMode::one_step, WallMode::implicit}) {
        INFO("wall mode " << (w == WallMode::one_step ? "one_step" : "implicit"));
        const Ctx c(g, Elem::f32, w);
        const std::string body = body_of(init_text(c), "f_init");
        REQUIRE_FALSE(body.empty());
        CHECK(count(body, u_line("n", 160)) == 1);
        for (std::size_t k = 1; k < 19; ++k) CHECK(count(body, u_line("m" + num(k), 160)) == 1);
        CHECK(count(body, "const float u[3] = ") == 19);
        CHECK(count(body, " 120ul") == 0);
        if (w == WallMode::implicit) {
            CHECK(count(body, "(ulong)nb1 + 160ul, e0[1]") == 1);
            CHECK(count(body, "(ulong)nb1 + 320ul, e0[1]") == 1);
            CHECK(count(body, "(ulong)n + 2720ul, e0[18]") == 1);
            CHECK(count(body, "(ulong)n + 2880ul, e0[18]") == 1);
        }
        Emitter ek;
        const KernelInfo ki = emit_init_kernel(ek, c.sc);
        const std::string kt = ek.text();
        CHECK(count(kt, "id >= 120u") == 1);
        CHECK(count(kt, "id >= 160") == 0);
        CHECK(ki.domain == std::array<std::uint32_t, 3>{6, 5, 4});
    }
}

TEST_CASE("init text has no 3-component vector parameter in a function head (both wall modes)") {
    for (const Combo& cb : kCombos) {
        INFO(cb.label);
        const Ctx c(kBlock, cb.storage, cb.wall);
        Emitter e;
        emit_init(e, c.sc);
        emit_init_kernel(e, c.sc);
        const turbolbm::test::TextRuleReport r = turbolbm::test::scan_vector3_parameters(e.text());
        CHECK(r.heads >= 2);
        for (const std::string& o : r.offenders) CHECK_MESSAGE(false, "offender: " << o);
        CHECK(r.offenders.empty());
    }
}

TEST_CASE("inlining: the assembled definition of f_feq_from_moments and the prototype emitted with the init function are each directly preceded by the always_inline attribute") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    cfg.storage["f"] = Elem::f32;
    cfg.flavours = {Flavour::lean, Flavour::writing};
    cfg.block = BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = ParamValue{{1.7}, false};
    const auto fe = make_front_end(cfg);
    AssemblerHooks hooks;
    hooks.streaming = [](std::string_view n) -> const StreamingGenerator* { return n == "streaming.inplace" ? &inplace_streaming() : nullptr; };
    hooks.fragments = [](std::string_view n) -> const FragmentGenerator* { return n == "field_write" ? &field_write_generator() : nullptr; };
    hooks.front = fe.get();
    const ProgramSource ps = assemble_with(reg, cfg, hooks);

    const std::string head = "static inline void f_feq_from_moments(";
    auto check_all = [&](const std::string& text, const char* what) {
        const std::vector<std::string> lines = split_lines(text);
        std::size_t found = 0;
        for (std::size_t i = 0; i < lines.size(); ++i) {
            if (trim(lines[i]).rfind(head, 0) != 0) continue;
            ++found;
            INFO(what << ", line " << i + 1);
            REQUIRE(i > 0);
            CHECK(trim(lines[i - 1]) == kInline);
        }
        return found;
    };
    CHECK(check_all(ps.text, "assembled definition") == 1);

    const Ctx c(kBlock, Elem::f32, WallMode::one_step);
    CHECK(check_all(init_text(c), "init prototype") == 1);
}
