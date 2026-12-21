#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "../../common/npz.hpp"
#include "model/gen_streaming/init.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "test_c_support.hpp"
#include "test_m14b_support.hpp"

using namespace turbolbm::model;
using namespace turbolbm_test_7c;
using namespace turbolbm_test_m14b;

namespace {

struct Combo {
    turbolbm::model::Elem storage;
    WallMode wall;
    const char* label;
};
const std::array<Combo, 4> kCombos = {{{turbolbm::model::Elem::f32, WallMode::one_step, "f32 one_step"},
                                       {turbolbm::model::Elem::f32, WallMode::implicit, "f32 implicit"},
                                       {turbolbm::model::Elem::f16s, WallMode::one_step, "f16s one_step"},
                                       {turbolbm::model::Elem::f16s, WallMode::implicit, "f16s implicit"}}};

std::string functions_text(const LCtx& c) {
    Emitter e;
    inplace_streaming().emit_functions(e, c.sc);
    return e.text();
}

std::string init_text(const LCtx& c, InitFault f = InitFault::none) {
    Emitter e;
    emit_init(e, c.sc, f);
    return e.text();
}

std::string num(std::uint64_t v) { return std::to_string(v); }

}

TEST_CASE("text, every lattice: counts as functions of q, literals only, no z text in 2D") {
    for (const LatInfo& L : kLattices) {
        INFO("lattice " << std::string(L.name));
        const turbolbm::test::Npz npz(oracle_path(L));
        const BlockGeometry g = block_of_case(npz, "periodic_nowall_one_step");
        const turbolbm::Lattice& lat = turbolbm::lattice(L.name);
        const std::size_t q = static_cast<std::size_t>(L.q), odd = (q - 1) / 2, all = q - 1;
        const std::uint64_t np = g.cells_padded();

        for (const Combo& cb : kCombos) {
            INFO(cb.label);
            const bool one_step = cb.wall == WallMode::one_step;
            const LCtx c(lat, g, cb.storage, cb.wall);
            const std::string text = strip_comments(functions_text(c));

            CHECK(count_word(text, "for") == 0);
            CHECK(count_word(text, "while") == 0);
            CHECK(count(text, "if (") == (one_step ? 1u : 0u));
            if (L.dim == 2) CHECK(count(text, "xyz.z") == 0);

            const std::string load_in = body_of(text, "f_load_in"), load_out = body_of(text, "f_load_out"), store = body_of(text, "f_store"),
                              store_out = body_of(text, "f_store_out"), write_in = body_of(text, "f_write_in"),
                              refile = body_of(text, "f_refile");
            for (const char* fn : {"f_load_in", "f_load_out", "f_store", "f_store_out", "f_write_in", "f_refile"}) {
                const std::string b = body_of(text, fn);
                INFO(fn);
                REQUIRE_FALSE(b.empty());
                CHECK(count(b, "const ulong a") == odd);
                for (std::uint64_t i = 1; i < q; i += 2)
                    CHECK(has_line(b, "const ulong a" + num(i) + " = parity ? " + num(i * np) + "ul : " + num((i + 1) * np) + "ul, b" + num(i) +
                                          " = parity ? " + num((i + 1) * np) + "ul : " + num(i * np) + "ul;"));
                CHECK(count_word(b, "for") == 0);
                CHECK(count_word(b, "while") == 0);
                CHECK(count(b, "nb[") == 0);
                CHECK(count(b, "[k]") == 0);
                if (L.dim == 2) CHECK(count(b, "xyz.z") == 0);
            }

            CHECK(count(load_in, "const index_t nb") == odd);
            CHECK(count(write_in, "const index_t nb") == odd);
            CHECK(count(refile, "const index_t nb") == 0);
            CHECK(count(load_out, "const index_t nb") == (one_step ? all : odd));
            CHECK(count(store, "const index_t nb") == (one_step ? all : odd));
            CHECK(count(store_out, "const index_t nb") == (one_step ? all : odd));
            for (std::size_t k = 1; k < q; ++k)
                CHECK(count(load_in, "const index_t nb" + std::to_string(k) + " = ") == (k % 2 == 1 ? 1u : 0u));

            CHECK(count(load_in, "fld_celltype_ld") == 0);
            CHECK(count(write_in, "fld_celltype_ld") == 0);
            CHECK(count(refile, "fld_celltype_ld") == 0);
            CHECK(count(load_out, "fld_celltype_ld") == (one_step ? all : 0u));
            CHECK(count(store_out, "fld_celltype_ld") == (one_step ? all : 0u));
            CHECK(count(store, "fld_celltype_ld") == (one_step ? all : 0u));
            if (one_step) {
                const std::size_t branch = store.find("if (CELL_HAS(celltype, wall_adjacent)) {");
                const std::size_t other = store.find("} else {");
                REQUIRE(branch != std::string::npos);
                REQUIRE(other != std::string::npos);
                REQUIRE(branch < other);
                CHECK(count(store.substr(branch, other - branch), "fld_celltype_ld") == all);
                CHECK(count(store.substr(other), "fld_celltype_ld") == 0);
                CHECK(count(store, "CELL_HAS") == 1);
            } else {
                CHECK(count(store, "CELL_HAS") == 0);
            }

            CHECK(count(load_in, "pop_f_ld(") == q);
            CHECK(count(load_out, "pop_f_ld(") == q);
            CHECK(count(store_out, "pop_f_st(") == q);
            CHECK(count(write_in, "pop_f_st(") == q);
            CHECK(count(store, "pop_f_st(") == (one_step ? 2 * q : q));

            CHECK(has_line(write_in, "switch (k) {"));
            CHECK(count(write_in, "case ") == q);
            CHECK(count(write_in, "default: break;") == 1);
            if (one_step) {
                CHECK(has_line(refile, "switch (k) {"));
                CHECK(count(refile, "case ") == odd);
                CHECK(count(refile, "default: break;") == 1);
            } else {
                CHECK(count(refile, "case ") == 0);
                CHECK(count(refile, "switch") == 0);
            }
        }

        {
            const LCtx c(lat, g, turbolbm::model::Elem::f32, WallMode::one_step);
            Emitter e;
            const SetContext* sets[1] = {&c.sc};
            (void)emit_tag_kernel(e, std::span<const SetContext* const>(sets, 1));
            const std::string t = strip_comments(e.text());
            const std::size_t at = t.find("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
            REQUIRE(at != std::string::npos);
            const std::string after = t.substr(at);
            CHECK(count(after, "f_is_wall_like(fld_celltype_ld(fld_celltype, ") == q - 1);
            CHECK(count_word(after, "for") == 0);
            if (L.dim == 2) CHECK(count(after, "xyz.z") == 0);
        }

        if (L.scalar) continue;

        for (const turbolbm::model::Elem storage : {turbolbm::model::Elem::f32, turbolbm::model::Elem::f16s}) {
            const LCtx one(lat, g, storage, WallMode::one_step);
            const LCtx imp(lat, g, storage, WallMode::implicit);
            const std::string t_one = init_text(one), t_imp = init_text(imp), t_imp_no2 = init_text(imp, InitFault::no_second_generation);
            const std::string b_one = body_of(t_one, "f_init"), b_imp = body_of(t_imp, "f_init");
            REQUIRE_FALSE(b_one.empty());
            REQUIRE_FALSE(b_imp.empty());
            CHECK(count(b_one, "f_feq_from_moments(") == q);
            CHECK(count(b_imp, "f_feq_from_moments(") == q);
            CHECK(count(t_one, "f_feq_from_moments(") == q + 1);
            CHECK(count(t_one, "static inline void f_feq_from_moments(const float rho, const float u[3], float feq[" + std::to_string(L.q) + "]);") == 1);
            CHECK(count_word(b_one, "for") == 0);
            CHECK(count_word(b_imp, "for") == 0);
            CHECK(count(b_one, "f_store_out(n, xyz, 1u, pop_f, fld_celltype, v);") == 1);

            const std::size_t store_at = b_imp.find("f_store_out(n, xyz, 1u, pop_f, fld_celltype, v);");
            REQUIRE(store_at != std::string::npos);
            CHECK(count(b_imp.substr(store_at), "if (f_is_wall_like(") == all);
            CHECK(count(b_imp.substr(0, store_at), "if (f_is_wall_like(") == 0);
            CHECK(count(b_one, "if (f_is_wall_like(") == 0);
            CHECK(t_one == t_imp_no2);
            CHECK(t_imp != t_imp_no2);

            CHECK(count(b_one, "fld_u_ld(fld_u, (ulong)0 * " + num(np) + "ul + (ulong)n)") >= 1);
            if (L.dim == 2) {
                CHECK(count(t_one, "xyz.z") == 0);
                CHECK(count(t_imp, "xyz.z") == 0);
                CHECK(count(b_one, "(ulong)2 * " + num(np) + "ul") == 0);
            }
        }
    }
}
