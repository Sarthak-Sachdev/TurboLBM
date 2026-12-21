#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "model/gen_streaming/init.hpp"
#include "model/gen_streaming/two_array.hpp"
#include "test_c_support.hpp"
#include "test_m14b_support.hpp"

using namespace turbolbm::model;
using namespace turbolbm_test_7c;
using namespace turbolbm_test_m14b;

namespace {

const std::array<LatInfo, 6> kSix = {{{"d2q5", 2, 5, true, {7, 5, 1}, false},
                                      {"d2q9", 2, 9, false, {7, 5, 1}, false},
                                      {"d3q7", 3, 7, true, {5, 4, 3}, false},
                                      {"d3q15", 3, 15, false, {5, 4, 3}, false},
                                      {"d3q19", 3, 19, false, {6, 5, 4}, false},
                                      {"d3q27", 3, 27, false, {5, 4, 3}, true}}};

std::string num(std::uint64_t v) { return std::to_string(v); }
std::string ul(std::uint64_t v) { return num(v) + "ul"; }

std::string functions_text(const LCtx& c) {
    Emitter e;
    two_array_streaming().emit_functions(e, c.sc);
    return e.text();
}

std::string init_text(const LCtx& c, InitFault f = InitFault::none) {
    Emitter e;
    emit_two_array_init(e, c.sc, f);
    return e.text();
}

const std::array<std::string, 6> kHeads19 = {
    "static inline void f_load_in(const index_t n, const uint4 xyz, const uint parity, const GLOBAL pop_f_t* restrict pop_f, "
    "const GLOBAL fld_celltype_t* restrict fld_celltype, float pop[19]) {",
    "static inline void f_load_out(const index_t n, const uint4 xyz, const uint parity, const GLOBAL pop_f_t* restrict pop_f, "
    "const GLOBAL fld_celltype_t* restrict fld_celltype, float pop[19]) {",
    "static inline void f_store(const index_t n, const uint4 xyz, const uint parity, const celltype_t celltype, GLOBAL pop_f_t* restrict pop_f, "
    "const GLOBAL fld_celltype_t* restrict fld_celltype, const float pop[19]) {",
    "static inline void f_store_out(const index_t n, const uint4 xyz, const uint parity, GLOBAL pop_f_t* restrict pop_f, "
    "const GLOBAL fld_celltype_t* restrict fld_celltype, const float pop[19]) {",
    "static inline void f_write_in(const index_t n, const uint4 xyz, const uint k, const uint parity, const float value, GLOBAL pop_f_t* restrict pop_f, "
    "const GLOBAL fld_celltype_t* restrict fld_celltype) {",
    "static inline void f_refile(const index_t m, const uint4 xyz, const uint k, const uint parity, const uint change, GLOBAL pop_f_t* restrict pop_f) {"};

std::string with_q(std::string head, int q) {
    const std::size_t at = head.find("[19]");
    if (at != std::string::npos) head.replace(at, 4, "[" + num(static_cast<std::uint64_t>(q)) + "]");
    return head;
}

std::string wall_test(int o) { return "f_is_wall_like(fld_celltype_ld(fld_celltype, (ulong)nb" + num(static_cast<std::uint64_t>(o)) + "))"; }

std::string load_address(const turbolbm::Lattice& lat, std::uint64_t np, int k, const std::string& wall_copy) {
    if (k == 0) return "c_ld + (ulong)n";
    const int o = lat.opp[static_cast<std::size_t>(k)];
    return "(" + wall_test(o) + " ? " + wall_copy + " + " + ul(static_cast<std::uint64_t>(o) * np) + " + (ulong)n : c_ld + " + ul(static_cast<std::uint64_t>(k) * np) +
           " + (ulong)nb" + num(static_cast<std::uint64_t>(o)) + ")";
}

std::string own_address(const std::string& copy, std::uint64_t np, int k) {
    return k == 0 ? copy + " + (ulong)n" : copy + " + " + ul(static_cast<std::uint64_t>(k) * np) + " + (ulong)n";
}

std::vector<std::string> body_lines(const std::string& body) {
    std::vector<std::string> out;
    for (const std::string& l : split_lines(body)) {
        const std::string t = trim(l);
        if (!t.empty()) out.push_back(t);
    }
    return out;
}

bool starts_with(const std::string& s, const std::string& p) { return s.rfind(p, 0) == 0; }

}

TEST_CASE("interface of the generator: name, buffer_args, emit_load, emit_store, no passes") {
    const StreamingGenerator& gen = two_array_streaming();
    CHECK(gen.name() == "streaming.two_array");
    CHECK(&gen == &two_array_streaming());
    for (const turbolbm::model::Elem storage : {turbolbm::model::Elem::f32, turbolbm::model::Elem::f16s}) {
        const LCtx c(turbolbm::lattice("d3q19"), block({6, 5, 4}), storage, WallMode::one_step);
        const std::vector<KernelArg> args = gen.buffer_args(c.sc);
        REQUIRE(args.size() == 1);
        CHECK(args[0].name == "pop_f");
        CHECK(args[0].type == turbolbm::ArgType::buffer);
        CHECK(args[0].elem == storage);
        CHECK(args[0].src.kind == ArgSource::Kind::population);
        CHECK(args[0].src.name == "f");
        CHECK(args[0].src.component == 0u);

        Emitter el;
        gen.emit_load(el, c.sc);
        CHECK(has_line(el.text(), "f_load_in(n, xyz, parity_f, pop_f, fld_celltype, f.pop);"));
        CHECK(count(el.text(), "\n") == 1);
        Emitter es;
        gen.emit_store(es, c.sc);
        CHECK(has_line(es.text(), "f_store(n, xyz, parity_f, celltype, pop_f, fld_celltype, f.pop);"));
        CHECK(count(es.text(), "\n") == 1);
        CHECK(gen.passes(c.sc).empty());
    }
}

TEST_CASE("two_array text, every lattice: heads, copy rule, counts as functions of q, literals only, no z text in 2D") {
    for (const LatInfo& L : kSix) {
        INFO("lattice " << std::string(L.name));
        const turbolbm::Lattice& lat = turbolbm::lattice(L.name);
        const BlockGeometry g = block(L.owned);
        const std::uint64_t np = g.cells_padded();
        const std::size_t q = static_cast<std::size_t>(L.q);
        const std::uint64_t qn = static_cast<std::uint64_t>(L.q) * np;
        const std::string c_ld_line = "const ulong c_ld = parity ? " + ul(qn) + " : 0ul;";
        const std::string c_st_line = "const ulong c_st = parity ? 0ul : " + ul(qn) + ";";

        for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
            const bool one_step = wall == WallMode::one_step;
            INFO("wall mode " << (one_step ? "one_step" : "implicit"));
            const LCtx c(lat, g, turbolbm::model::Elem::f32, wall);
            const std::string raw = functions_text(c);
            const std::string text = strip_comments(raw);

            CHECK(has_line(text, "#define TURBOLBM_PLUS_END_TO_WALL 0u"));
            CHECK(has_line(text, "#define TURBOLBM_PLUS_END_FROM_WALL 1u"));
            CHECK(has_line(text, "#define TURBOLBM_MINUS_END_TO_WALL 2u"));
            CHECK(has_line(text, "#define TURBOLBM_MINUS_END_FROM_WALL 3u"));

            const std::vector<std::string> lines = split_lines(raw);
            for (const std::string& h19 : kHeads19) {
                const std::string h = with_q(h19, L.q);
                INFO(h);
                CHECK(count(raw, h + "\n") == 1);
                const std::size_t at = find_line(lines, h);
                REQUIRE(at < lines.size());
                REQUIRE(at > 0);
                CHECK(lines[at - 1] == "__attribute__((always_inline))");
                CHECK(lines[at] == h);
            }
            CHECK(count(raw, "__attribute__((always_inline))") == 6);

            CHECK(count_word(text, "for") == 0);
            CHECK(count_word(text, "while") == 0);
            CHECK(count(text, "CELL_HAS") == 0);
            CHECK(count(text, "wall_adjacent") == 0);
            if (L.dim == 2) CHECK(count(text, "xyz.z") == 0);

            const std::string load_in = body_of(text, "f_load_in"), load_out = body_of(text, "f_load_out"), store = body_of(text, "f_store"),
                              store_out = body_of(text, "f_store_out"), write_in = body_of(text, "f_write_in"), refile = body_of(text, "f_refile");
            const std::string* all[6] = {&load_in, &load_out, &store, &store_out, &write_in, &refile};
            for (const std::string* b : all) {
                REQUIRE_FALSE(b->empty());
                CHECK(count_word(*b, "for") == 0);
                CHECK(count_word(*b, "while") == 0);
                CHECK(count(*b, "[k]") == 0);
                CHECK(count(*b, "nb[") == 0);
                if (L.dim == 2) CHECK(count(*b, "xyz.z") == 0);
            }

            CHECK(count(load_in, "c_ld =") == 1);
            CHECK(has_line(load_in, c_ld_line));
            CHECK(count(load_in, "c_st =") == (one_step ? 0u : 1u));
            if (!one_step) CHECK(has_line(load_in, c_st_line));
            CHECK(has_line(load_out, c_ld_line));
            CHECK(count(load_out, "c_st") == 0);
            CHECK(has_line(store, c_st_line));
            CHECK(count(store, "c_ld") == 0);
            CHECK(has_line(store_out, c_st_line));
            CHECK(count(store_out, "c_ld") == 0);
            CHECK(has_line(write_in, c_ld_line));
            CHECK(count(write_in, "c_st =") == (one_step ? 0u : 1u));
            if (!one_step) CHECK(has_line(write_in, c_st_line));
            CHECK(count(refile, "c_ld") == 0);
            CHECK(count(refile, "c_st") == 0);
            CHECK(count(refile, "const ulong") == 0);

            CHECK(count(load_in, "const index_t nb") == q - 1);
            CHECK(count(write_in, "const index_t nb") == q - 1);
            for (const std::string* b : {&load_out, &store, &store_out, &refile}) CHECK(count(*b, "const index_t nb") == 0);

            CHECK(count(load_in, "pop_f_ld(") == q);
            CHECK(count(load_in, "f_is_wall_like(") == q - 1);
            CHECK(count(load_in, "fld_celltype_ld(") == q - 1);
            CHECK(count(load_out, "pop_f_ld(") == q);
            CHECK(count(store, "pop_f_st(") == q);
            CHECK(count(store_out, "pop_f_st(") == q);
            CHECK(count(write_in, "pop_f_st(") == q);
            CHECK(count(write_in, "f_is_wall_like(") == q - 1);
            for (const std::string* b : {&load_out, &store, &store_out}) {
                CHECK(count(*b, "fld_celltype_ld") == 0);
                CHECK(count(*b, "f_is_wall_like") == 0);
            }
            CHECK(count(refile, "pop_f_ld") == 0);
            CHECK(count(refile, "pop_f_st") == 0);
            CHECK(count(refile, "f_is_wall_like") == 0);

            const std::string C = one_step ? "c_ld" : "c_st";
            CHECK(has_line(load_in, "pop[0] = pop_f_ld(pop_f, c_ld + (ulong)n);"));
            for (int k = 1; k < L.q; ++k) CHECK(has_line(load_in, "pop[" + num(static_cast<std::uint64_t>(k)) + "] = pop_f_ld(pop_f, " + load_address(lat, np, k, C) + ");"));

            CHECK(has_line(load_out, "(void)xyz;"));
            CHECK(has_line(load_out, "(void)fld_celltype;"));
            for (int k = 0; k < L.q; ++k)
                CHECK(has_line(load_out, "pop[" + num(static_cast<std::uint64_t>(k)) + "] = pop_f_ld(pop_f, " + own_address("c_ld", np, k) + ");"));

            CHECK(has_line(store, "(void)xyz;"));
            CHECK(has_line(store, "(void)celltype;"));
            CHECK(has_line(store, "(void)fld_celltype;"));
            CHECK(has_line(store_out, "(void)xyz;"));
            CHECK(has_line(store_out, "(void)fld_celltype;"));
            CHECK(count(store_out, "(void)celltype;") == 0);
            for (int k = 0; k < L.q; ++k) {
                const std::string st = "pop_f_st(pop_f, " + own_address("c_st", np, k) + ", pop[" + num(static_cast<std::uint64_t>(k)) + "]);";
                CHECK(has_line(store, st));
                CHECK(has_line(store_out, st));
            }

            CHECK(has_line(write_in, "switch (k) {"));
            CHECK(count(write_in, "case ") == q);
            CHECK(count(write_in, "default: break;") == 1);
            for (int k = 0; k < L.q; ++k)
                CHECK(has_line(write_in, "case " + num(static_cast<std::uint64_t>(k)) + "u: pop_f_st(pop_f, " + load_address(lat, np, k, C) + ", value); break;"));

            for (const char* v : {"(void)m;", "(void)xyz;", "(void)k;", "(void)parity;", "(void)change;", "(void)pop_f;"}) CHECK(has_line(refile, v));
            CHECK(count(refile, "switch") == 0);
            CHECK(count(refile, "case ") == 0);
        }

        {
            const LCtx one(lat, g, turbolbm::model::Elem::f32, WallMode::one_step);
            const LCtx imp(lat, g, turbolbm::model::Elem::f32, WallMode::implicit);
            const std::string t_one = strip_comments(functions_text(one)), t_imp = strip_comments(functions_text(imp));
            for (const char* fn : {"f_load_in", "f_write_in"}) {
                INFO(fn);
                const std::vector<std::string> a = body_lines(body_of(t_one, fn));
                std::vector<std::string> b = body_lines(body_of(t_imp, fn));
                std::size_t removed = 0;
                std::vector<std::string> undone;
                for (const std::string& l : b) {
                    if (l == c_st_line) {
                        ++removed;
                        continue;
                    }
                    std::string m = l;
                    const std::size_t at = m.find("? c_st + ");
                    if (at != std::string::npos) m.replace(at, 9, "? c_ld + ");
                    undone.push_back(m);
                }
                CHECK(removed == 1);
                CHECK(undone == a);
                std::size_t changed = 0;
                for (const std::string& l : b) changed += l.find("? c_st + ") != std::string::npos ? 1u : 0u;
                CHECK(changed == q - 1);
            }
            for (const char* fn : {"f_load_out", "f_store", "f_store_out", "f_refile"}) {
                INFO(fn);
                CHECK(body_of(t_one, fn) == body_of(t_imp, fn));
            }
        }

        {
            const LCtx c(lat, g, turbolbm::model::Elem::f32, WallMode::one_step);
            Emitter e;
            two_array_streaming().emit_functions(e, c.sc);
            const auto first = e.lines().lookup(1);
            const auto last = e.lines().lookup(e.next_line() - 1);
            REQUIRE(first.has_value());
            REQUIRE(last.has_value());
            CHECK(first->first.module == "streaming.two_array");
            CHECK(first->first.file == "gen:streaming.two_array");
            CHECK(last->first.module == "streaming.two_array");
            CHECK(last->first.file == "gen:streaming.two_array");
        }

        if (L.scalar) {
            const LCtx c(lat, g, turbolbm::model::Elem::f32, WallMode::implicit);
            CHECK(throws_with([&] { (void)init_text(c); }, turbolbm::ErrorKind::Configuration, "MEM-4"));
            CHECK(throws_with([&] { Emitter e; (void)emit_two_array_init_kernel(e, c.sc); }, turbolbm::ErrorKind::Configuration, "MEM-4"));
            continue;
        }

        for (const turbolbm::model::Elem storage : {turbolbm::model::Elem::f32, turbolbm::model::Elem::f16s}) {
            INFO("init, storage " << (storage == turbolbm::model::Elem::f32 ? "f32" : "f16s"));
            const LCtx one(lat, g, storage, WallMode::one_step);
            const LCtx imp(lat, g, storage, WallMode::implicit);
            const std::string t_one = init_text(one), t_imp = init_text(imp), t_imp_no2 = init_text(imp, InitFault::no_second_generation);
            const std::string b_one = body_of(t_one, "f_init"), b_imp = body_of(t_imp, "f_init");
            REQUIRE_FALSE(b_one.empty());
            REQUIRE_FALSE(b_imp.empty());
            const std::string proto = "static inline void f_feq_from_moments(const float rho, const float u[3], float feq[" + num(q) + "]);";
            CHECK(count(t_one, proto) == 1);
            CHECK(count(t_one, "f_feq_from_moments(") == q + 1);
            CHECK(count(b_one, "f_feq_from_moments(") == q);
            CHECK(count(b_imp, "f_feq_from_moments(") == q);
            CHECK(has_line(t_one, "static inline void f_init(const index_t n, const uint4 xyz, GLOBAL pop_f_t* restrict pop_f, "
                                  "const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL fld_rho_t* restrict fld_rho, const GLOBAL fld_u_t* restrict fld_u) {"));
            CHECK(count_word(b_one, "for") == 0);
            CHECK(count_word(b_imp, "for") == 0);
            CHECK(count_word(b_imp, "while") == 0);
            CHECK(count(b_one, "f_store_out(n, xyz, 1u, pop_f, fld_celltype, v);") == 1);
            CHECK(count(b_imp, "f_store_out(n, xyz, 1u, pop_f, fld_celltype, v);") == 1);

            const std::size_t store_at = b_imp.find("f_store_out(n, xyz, 1u, pop_f, fld_celltype, v);");
            REQUIRE(store_at != std::string::npos);
            CHECK(count(b_imp.substr(store_at), "if (f_is_wall_like(") == q - 1);
            CHECK(count(b_imp.substr(0, store_at), "if (f_is_wall_like(") == 0);
            CHECK(count(b_one, "if (f_is_wall_like(") == 0);
            const std::vector<std::string> bl = body_lines(b_imp.substr(store_at));
            for (int k = 1; k < L.q; ++k) {
                const std::string ifl = "if (" + wall_test(k) + ") {";
                const std::string stl = "pop_f_st(pop_f, (ulong)n + " + ul((q + static_cast<std::uint64_t>(k)) * np) + ", e0[" + num(static_cast<std::uint64_t>(k)) + "]);";
                const std::size_t at = find_line(bl, ifl);
                INFO(ifl);
                REQUIRE(at + 2 < bl.size());
                CHECK(bl[at + 1] == stl);
                CHECK(bl[at + 2] == "}");
            }
            CHECK(count(b_imp.substr(store_at), "pop_f_st(") == q - 1);
            CHECK(count(b_one, "pop_f_st(") == 0);
            CHECK(t_one == t_imp_no2);
            CHECK(t_imp != t_imp_no2);

            CHECK(count(b_one, "fld_u_ld(fld_u, (ulong)0 * " + ul(np) + " + (ulong)n)") >= 1);
            if (L.dim == 2) {
                CHECK(count(t_one, "xyz.z") == 0);
                CHECK(count(t_imp, "xyz.z") == 0);
                CHECK(count(b_one, "(ulong)2 * " + ul(np)) == 0);
            }

            Emitter ei;
            emit_two_array_init(ei, imp.sc);
            const auto f0 = ei.lines().lookup(1);
            REQUIRE(f0.has_value());
            CHECK(f0->first.module == "streaming.two_array");
            CHECK(f0->first.file == "gen:streaming.two_array");

            Emitter ek;
            const KernelInfo ki = emit_two_array_init_kernel(ek, imp.sc);
            const std::string kt = ek.text();
            CHECK(starts_with(kt, "KERNEL void init_f(GLOBAL pop_f_t* restrict pop_f,\n"));
            CHECK(count(kt, "f_init(n, xyz, pop_f, fld_celltype, fld_rho, fld_u);") == 1);
            CHECK(ki.name == "init_f");
            CHECK((ki.domain == g.owned));
            REQUIRE(ki.args.size() == 4);
            struct Want { const char* name; turbolbm::ArgType type; ArgSource::Kind kind; const char* src; };
            const Want wa[4] = {{"pop_f", turbolbm::ArgType::buffer, ArgSource::Kind::population, "f"},
                                {"fld_celltype", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "celltype"},
                                {"fld_rho", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "rho"},
                                {"fld_u", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "u"}};
            for (std::size_t i = 0; i < 4; ++i) {
                INFO("init argument " << i);
                CHECK(ki.args[i].name == wa[i].name);
                CHECK((ki.args[i].type == wa[i].type));
                CHECK((ki.args[i].src.kind == wa[i].kind));
                CHECK(ki.args[i].src.name == wa[i].src);
            }
            const auto k0 = ek.lines().lookup(1);
            REQUIRE(k0.has_value());
            CHECK(k0->first.module == "streaming.two_array");
            CHECK(k0->first.file == "gen:streaming.two_array");
        }
    }
}

TEST_CASE("two_array offsets on a block with a halo: the copy offset q N' and the slot offsets k N' are literals of the padded size") {
    struct Blk { const char* lat; std::array<std::uint32_t, 3> owned; };
    const Blk blocks[] = {{"d2q9", {7, 5, 1}}, {"d3q19", {6, 5, 4}}};
    for (const Blk& B : blocks) {
        const turbolbm::Lattice& lat = turbolbm::lattice(B.lat);
        const BlockGeometry g = block(B.owned, {true, false, false}, 1);
        const std::uint64_t np = g.cells_padded(), n = static_cast<std::uint64_t>(B.owned[0]) * B.owned[1] * B.owned[2];
        REQUIRE(np > n);
        const std::uint64_t q = static_cast<std::uint64_t>(lat.q);
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
            INFO("lattice " << std::string(B.lat) << ", wall mode " << std::string(wall == WallMode::one_step ? "one_step" : "implicit"));
            const LCtx c(lat, g, turbolbm::model::Elem::f32, wall);
            const std::string text = strip_comments(functions_text(c));
            const std::string load_in = body_of(text, "f_load_in"), load_out = body_of(text, "f_load_out"), store = body_of(text, "f_store"),
                              store_out = body_of(text, "f_store_out"), write_in = body_of(text, "f_write_in");
            CHECK(has_line(load_in, "const ulong c_ld = parity ? " + ul(q * np) + " : 0ul;"));
            CHECK(has_line(load_out, "const ulong c_ld = parity ? " + ul(q * np) + " : 0ul;"));
            CHECK(has_line(write_in, "const ulong c_ld = parity ? " + ul(q * np) + " : 0ul;"));
            CHECK(has_line(store, "const ulong c_st = parity ? 0ul : " + ul(q * np) + ";"));
            CHECK(has_line(store_out, "const ulong c_st = parity ? 0ul : " + ul(q * np) + ";"));
            if (wall == WallMode::implicit) CHECK(has_line(load_in, "const ulong c_st = parity ? 0ul : " + ul(q * np) + ";"));
            bool qn_collides = false;
            for (std::uint64_t j = 1; j <= q; ++j) qn_collides = qn_collides || j * np == q * n;
            if (!qn_collides) CHECK(count(text, " " + ul(q * n) + " ") + count(text, " " + ul(q * n) + ";") == 0);
            for (std::uint64_t k = 1; k < q; ++k) {
                CHECK(has_line(load_out, "pop[" + num(k) + "] = pop_f_ld(pop_f, c_ld + " + ul(k * np) + " + (ulong)n);"));
                CHECK(has_line(store, "pop_f_st(pop_f, c_st + " + ul(k * np) + " + (ulong)n, pop[" + num(k) + "]);"));
                CHECK(has_line(store_out, "pop_f_st(pop_f, c_st + " + ul(k * np) + " + (ulong)n, pop[" + num(k) + "]);"));
                bool collides = false;
                for (std::uint64_t j = 1; j < q; ++j) collides = collides || j * np == k * n;
                if (!collides) {
                    CHECK(count(load_out, " + " + ul(k * n) + " + (ulong)n") == 0);
                    CHECK(count(load_in, " + " + ul(k * n) + " + ") == 0);
                    CHECK(count(store, " + " + ul(k * n) + " + (ulong)n") == 0);
                }
            }
        }
    }
}
