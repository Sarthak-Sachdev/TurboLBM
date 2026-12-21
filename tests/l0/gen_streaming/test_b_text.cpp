#include <doctest/doctest.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "../../common/text_rules.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "test_b_support.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;
using turbolbm_test_7b::Ctx;
using turbolbm_test_7b::RigIndexEmitter;

namespace {

BlockGeometry block(std::array<std::uint32_t, 3> owned) {
    BlockGeometry g;
    g.owned = owned;
    g.split = {false, false, false};
    g.halo = 0;
    return g;
}

std::string functions_text(const Ctx& c) {
    Emitter e;
    inplace_streaming().emit_functions(e, c.sc);
    return e.text();
}

using turbolbm::test::split_lines;
using turbolbm::test::strip_comments;

std::size_t count(const std::string& hay, std::string_view needle) {
    std::size_t n = 0;
    for (std::size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + needle.size())) ++n;
    return n;
}

bool is_ident(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }

std::size_t count_word(const std::string& hay, std::string_view word) {
    std::size_t n = 0;
    for (std::size_t p = hay.find(word); p != std::string::npos; p = hay.find(word, p + word.size())) {
        const bool left = p == 0 || !is_ident(hay[p - 1]);
        const bool right = p + word.size() >= hay.size() || !is_ident(hay[p + word.size()]);
        if (left && right) ++n;
    }
    return n;
}

std::string body_of(const std::string& text, const std::string& name) {
    const std::string head = "static inline void " + name + "(";
    const std::vector<std::string> lines = split_lines(text);
    std::string out;
    bool inside = false;
    for (const std::string& l : lines) {
        if (!inside && l.rfind(head, 0) == 0) inside = true;
        if (inside) {
            out += l + "\n";
            if (l == "}") break;
        }
    }
    return strip_comments(out);
}

std::string trim(std::string s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\r')) s.pop_back();
    return s;
}

bool has_line(const std::string& text, const std::string& wanted) {
    for (const std::string& l : split_lines(text))
        if (trim(l) == wanted) return true;
    return false;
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

}

TEST_CASE("signatures: the six heads, defines, name, buffer_args, load, store and pass declaration") {
    const std::string heads[] = {
        "static inline void f_load_in(const index_t n, const uint4 xyz, const uint parity, const GLOBAL pop_f_t* restrict pop_f, float pop[19]) {",
        "static inline void f_load_out(const index_t n, const uint4 xyz, const uint parity, const GLOBAL pop_f_t* restrict pop_f, "
        "const GLOBAL fld_celltype_t* restrict fld_celltype, float pop[19]) {",
        "static inline void f_store(const index_t n, const uint4 xyz, const uint parity, const celltype_t celltype, GLOBAL pop_f_t* restrict pop_f, "
        "const GLOBAL fld_celltype_t* restrict fld_celltype, const float pop[19]) {",
        "static inline void f_store_out(const index_t n, const uint4 xyz, const uint parity, GLOBAL pop_f_t* restrict pop_f, "
        "const GLOBAL fld_celltype_t* restrict fld_celltype, const float pop[19]) {",
        "static inline void f_write_in(const index_t n, const uint4 xyz, const uint k, const uint parity, const float value, GLOBAL pop_f_t* restrict pop_f) {",
        "static inline void f_refile(const index_t m, const uint4 xyz, const uint k, const uint parity, const uint change, GLOBAL pop_f_t* restrict pop_f) {"};
    const StreamingGenerator& gen = inplace_streaming();
    CHECK(gen.name() == "streaming.inplace");

    for (const Combo& cb : kCombos) {
        INFO(cb.label);
        const Ctx c(kBlock, cb.storage, cb.wall);
        const std::string text = functions_text(c);
        const auto rule = turbolbm::test::scan_vector3_parameters(text);
        CHECK(rule.heads == 6u);
        CHECK(rule.offenders.empty());
        for (const std::string& h : heads) CHECK_MESSAGE(has_line(text, h), h);
        for (const std::string& h : heads) CHECK(count(text, h + "\n") == 1);
        CHECK(has_line(text, "#define TURBOLBM_PLUS_END_TO_WALL 0u"));
        CHECK(has_line(text, "#define TURBOLBM_PLUS_END_FROM_WALL 1u"));
        CHECK(has_line(text, "#define TURBOLBM_MINUS_END_TO_WALL 2u"));
        CHECK(has_line(text, "#define TURBOLBM_MINUS_END_FROM_WALL 3u"));

        const std::vector<KernelArg> args = gen.buffer_args(c.sc);
        REQUIRE(args.size() == 1);
        CHECK(args[0].name == "pop_f");
        CHECK(args[0].type == turbolbm::ArgType::buffer);
        CHECK(args[0].elem == cb.storage);
        CHECK(args[0].src.kind == ArgSource::Kind::population);
        CHECK(args[0].src.name == "f");
        CHECK(args[0].src.component == 0u);

        Emitter el;
        gen.emit_load(el, c.sc);
        CHECK(el.text() == "f_load_in(n, xyz, parity_f, pop_f, f.pop);\n");
        Emitter es;
        gen.emit_store(es, c.sc);
        CHECK(es.text() == "f_store(n, xyz, parity_f, celltype, pop_f, fld_celltype, f.pop);\n");

        const std::vector<PassDecl> passes = gen.passes(c.sc);
        REQUIRE(passes.size() == 1);
        CHECK(passes[0].name == "wall_adjacent_tag");
        CHECK(passes[0].domain == "cells");
        CHECK_FALSE(passes[0].file.has_value());
        REQUIRE(passes[0].reads.size() == 1);
        CHECK(passes[0].reads[0].kind == Access::Kind::celltype);
        CHECK(passes[0].reads[0].text == "celltype");
        CHECK(passes[0].reads[0].part.empty());
        REQUIRE(passes[0].writes.size() == 1);
        CHECK(passes[0].writes[0].kind == Access::Kind::celltype);
        CHECK(passes[0].writes[0].text == "celltype:wall_adjacent");
        CHECK(passes[0].writes[0].part == "wall_adjacent");
    }
}

TEST_CASE("literals only: no loop, no table lookup, the only if is the wall_adjacent branch, offsets as ul literals") {
    for (const Combo& cb : kCombos) {
        INFO(cb.label);
        const bool one_step = cb.wall == WallMode::one_step;
        const Ctx c(kBlock, cb.storage, cb.wall);
        const std::string text = strip_comments(functions_text(c));
        CHECK(count_word(text, "for") == 0);
        CHECK(count_word(text, "while") == 0);
        CHECK(count(text, "nb[") == 0);
        CHECK(count(text, "[k]") == 0);
        CHECK(count(text, "if (") == (one_step ? 1u : 0u));
        CHECK(count(text, "?") > 0);
        CHECK(count_word(body_of(text, "f_write_in"), "switch") == 1);
        CHECK(count_word(body_of(text, "f_refile"), "switch") == (one_step ? 1u : 0u));
        for (const char* fn : {"f_load_in", "f_load_out", "f_store", "f_store_out"}) CHECK(count_word(body_of(text, fn), "switch") == 0);
        CHECK(count(body_of(text, "f_store"), "if (") == (one_step ? 1u : 0u));
        if (one_step) CHECK(count(body_of(text, "f_store"), "if (CELL_HAS(celltype, wall_adjacent)) {") == 1);
        for (const char* fn : {"f_load_in", "f_load_out", "f_store", "f_store_out", "f_write_in", "f_refile"}) {
            const std::string b = body_of(text, fn);
            INFO(fn);
            REQUIRE_FALSE(b.empty());
            CHECK(has_line(b, "const ulong a1 = parity ? 120ul : 240ul, b1 = parity ? 240ul : 120ul;"));
            CHECK(has_line(b, "const ulong a9 = parity ? 1080ul : 1200ul, b9 = parity ? 1200ul : 1080ul;"));
            CHECK(has_line(b, "const ulong a17 = parity ? 2040ul : 2160ul, b17 = parity ? 2160ul : 2040ul;"));
            CHECK(count(b, "const ulong a") == 9);
        }
    }
}

TEST_CASE("prologue: only the neighbour indices a function uses are declared, from the IndexEmitter") {
    for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
        const bool one_step = wall == WallMode::one_step;
        const Ctx c(kBlock, Elem::f32, wall);
        const std::string text = strip_comments(functions_text(c));
        const std::size_t odd = 9, all = 18;
        CHECK(count(body_of(text, "f_load_in"), "const index_t nb") == odd);
        CHECK(count(body_of(text, "f_load_out"), "const index_t nb") == (one_step ? all : odd));
        CHECK(count(body_of(text, "f_store"), "const index_t nb") == (one_step ? all : odd));
        CHECK(count(body_of(text, "f_store_out"), "const index_t nb") == (one_step ? all : odd));
        CHECK(count(body_of(text, "f_write_in"), "const index_t nb") == odd);
        CHECK(count(body_of(text, "f_refile"), "const index_t nb") == 0);
        const std::string b = body_of(text, "f_load_in");
        CHECK(has_line(b, "const index_t nb1 = " + c.index->neighbour(1, 0, 0) + ";"));
        CHECK(has_line(b, "const index_t nb13 = " + c.index->neighbour(1, -1, 0) + ";"));
        CHECK(count(b, "nb2 ") == 0);
        if (one_step) {
            const std::string s = body_of(text, "f_store");
            CHECK(has_line(s, "const index_t nb2 = " + c.index->neighbour(-1, 0, 0) + ";"));
            CHECK(has_line(s, "const index_t nb18 = " + c.index->neighbour(0, -1, 1) + ";"));
        }
        CHECK(count(body_of(text, "f_load_in"), "pop_f_ld(") == 19);
        CHECK(count(body_of(text, "f_load_out"), "pop_f_ld(") == 19);
        CHECK(count(body_of(text, "f_store_out"), "pop_f_st(") == 19);
        CHECK(count(body_of(text, "f_write_in"), "pop_f_st(") == 19);
        CHECK(count(body_of(text, "f_store"), "pop_f_st(") == (one_step ? 38u : 19u));
    }
}

TEST_CASE("neighbour types: load_in never, implicit never, one_step store only inside the tagged branch, store_out and load_out always") {
    const std::string read = "f_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)nb";
    for (const Elem storage : {Elem::f32, Elem::f16s}) {
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
            const bool one_step = wall == WallMode::one_step;
            const Ctx c(kBlock, storage, wall);
            INFO("one_step: " << one_step);
            const std::string text = strip_comments(functions_text(c));
            const std::string load_in = body_of(text, "f_load_in"), load_out = body_of(text, "f_load_out"), store = body_of(text, "f_store"),
                              store_out = body_of(text, "f_store_out"), write_in = body_of(text, "f_write_in"),
                              refile = body_of(text, "f_refile");
            CHECK(count(load_in, "fld_celltype_ld") == 0);
            CHECK(count(write_in, "fld_celltype_ld") == 0);
            CHECK(count(refile, "fld_celltype_ld") == 0);
            CHECK(count(load_out, "fld_celltype_ld") == (one_step ? 18u : 0u));
            CHECK(count(store_out, "fld_celltype_ld") == (one_step ? 18u : 0u));
            CHECK(count(store, "fld_celltype_ld") == (one_step ? 18u : 0u));
            CHECK(count(load_out, read) == (one_step ? 18u : 0u));
            CHECK(count(store_out, read) == (one_step ? 18u : 0u));
            CHECK(count(store, read) == (one_step ? 18u : 0u));
            for (const std::string* b : {&load_in, &load_out, &store_out, &write_in, &refile}) {
                CHECK(count(*b, "wall_adjacent") == 0);
                CHECK(count(*b, "CELL_HAS") == 0);
            }
            if (one_step) {
                const std::size_t branch = store.find("if (CELL_HAS(celltype, wall_adjacent)) {");
                const std::size_t other = store.find("} else {");
                REQUIRE(branch != std::string::npos);
                REQUIRE(other != std::string::npos);
                REQUIRE(branch < other);
                CHECK(count(store.substr(branch, other - branch), "fld_celltype_ld") == 18);
                CHECK(count(store.substr(other), "fld_celltype_ld") == 0);
                CHECK(count(store, "CELL_HAS") == 1);
            } else {
                CHECK(count(store, "CELL_HAS") == 0);
                CHECK(count(store, "wall_adjacent") == 0);
            }
        }
    }
}

TEST_CASE("write_in and refile text: literal cases, default, raw copy for odd k only") {
    for (const Combo& cb : kCombos) {
        INFO(cb.label);
        const bool one_step = cb.wall == WallMode::one_step;
        const Ctx c(kBlock, cb.storage, cb.wall);
        const std::string text = strip_comments(functions_text(c));
        const std::string w = body_of(text, "f_write_in");
        CHECK(has_line(w, "switch (k) {"));
        CHECK(count(w, "case ") == 19);
        CHECK(count(w, "default: break;") == 1);
        const std::string r = body_of(text, "f_refile");
        if (one_step) {
            CHECK(has_line(r, "switch (k) {"));
            CHECK(count(r, "case ") == 9);
            CHECK(count(r, "default: break;") == 1);
            CHECK(count(r, "change == 0u || change == 3u") >= 1);
        } else {
            CHECK(count(r, "case ") == 0);
            CHECK(count(r, "(void)") > 0);
            CHECK(count(r, "pop_f[") == 0);
        }
    }
}

TEST_CASE("64-bit literals: 2^32 padded cells give ul slot offsets and the emitter's ul neighbour text") {
    const BlockGeometry big = block({65536, 65536, 1});
    REQUIRE(big.index64());
    for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
        const Ctx c(big, Elem::f32, wall);
        const std::string text = functions_text(c);
        CHECK(has_line(text, "const ulong a1 = parity ? 4294967296ul : 8589934592ul, b1 = parity ? 8589934592ul : 4294967296ul;"));
        CHECK(has_line(text, "const ulong a17 = parity ? 73014444032ul : 77309411328ul, b17 = parity ? 77309411328ul : 73014444032ul;"));
        CHECK(c.index->literal(7) == "7ul");
        CHECK(count(text, "const index_t nb1 = " + c.index->neighbour(1, 0, 0) + ";") >= 1);
        CHECK(c.index->neighbour(1, 0, 0).find("ul") != std::string::npos);
        CHECK(count(strip_comments(text), "4294967296u ") == 0);
    }
}

TEST_CASE("raw copy and origin: refile assigns the raw elements, every line maps to gen:streaming.inplace, text is deterministic") {
    for (const Combo& cb : kCombos) {
        INFO(cb.label);
        const Ctx c(kBlock, cb.storage, cb.wall);
        Emitter e1, e2;
        inplace_streaming().emit_functions(e1, c.sc);
        inplace_streaming().emit_functions(e2, c.sc);
        CHECK(e1.text() == e2.text());

        const std::string r = body_of(e1.text(), "f_refile");
        REQUIRE_FALSE(r.empty());
        CHECK(count(r, "_ld(") == 0);
        CHECK(count(r, "_st(") == 0);
        CHECK(count(r, "fld_celltype") == 0);
        if (cb.wall == WallMode::one_step) {
            CHECK(count(r, "pop_f[(ulong)m + ") >= 18);
            for (const std::string& l : split_lines(r))
                if (l.find("pop_f[") != std::string::npos) CHECK(l.find("] = pop_f[(ulong)m + ") != std::string::npos);
        }

        const std::size_t nlines = split_lines(e1.text()).size();
        REQUIRE(nlines > 0);
        for (std::size_t line = 1; line <= nlines; ++line) {
            const auto hit = e1.lines().lookup(static_cast<std::uint32_t>(line));
            REQUIRE(hit.has_value());
            CHECK(hit->first.module == "streaming.inplace");
            CHECK(hit->first.file == "gen:streaming.inplace");
        }
    }
}
