#include <ostream>

#include <doctest/doctest.h>

#include <string>

#include "base/error.hpp"
#include "model/gen_streaming/calls.hpp"
#include "test_b_support.hpp"

namespace md = turbolbm::model;
using turbolbm_test_7b::Ctx;

namespace {

const char* const kInplace = "streaming.inplace";
const char* const kTwoArray = "streaming.two_array";

void check_defaults(const md::SetContext& sc) {
    md::CallArgs a;
    a.parity = "parity_f";
    CHECK(md::primitive_call(kInplace, sc, md::Primitive::load_in, a) == "f_load_in(n, xyz, parity_f, pop_f, pop);");
    CHECK(md::primitive_call(kInplace, sc, md::Primitive::load_out, a) == "f_load_out(n, xyz, parity_f, pop_f, fld_celltype, pop);");
    CHECK(md::primitive_call(kInplace, sc, md::Primitive::write_in, a) == "f_write_in(n, xyz, k, parity_f, value, pop_f);");
    CHECK(md::primitive_call(kInplace, sc, md::Primitive::store_out, a) == "f_store_out(n, xyz, parity_f, pop_f, fld_celltype, pop);");
    CHECK(md::primitive_call(kInplace, sc, md::Primitive::refile, a) == "f_refile(n, xyz, k, parity_f, change, pop_f);");

    CHECK(md::primitive_call(kTwoArray, sc, md::Primitive::load_in, a) == "f_load_in(n, xyz, parity_f, pop_f, fld_celltype, pop);");
    CHECK(md::primitive_call(kTwoArray, sc, md::Primitive::load_out, a) == "f_load_out(n, xyz, parity_f, pop_f, fld_celltype, pop);");
    CHECK(md::primitive_call(kTwoArray, sc, md::Primitive::write_in, a) == "f_write_in(n, xyz, k, parity_f, value, pop_f, fld_celltype);");
    CHECK(md::primitive_call(kTwoArray, sc, md::Primitive::store_out, a) == "f_store_out(n, xyz, parity_f, pop_f, fld_celltype, pop);");
    CHECK(md::primitive_call(kTwoArray, sc, md::Primitive::refile, a) == "f_refile(n, xyz, k, parity_f, change, pop_f);");
}

void check_custom(const md::SetContext& sc) {
    md::CallArgs a;
    a.n = "m";
    a.xyz = "pos";
    a.k = "kk";
    a.parity = "1u - parity_f";
    a.value = "out_f[(ulong)kk * N_PAD + (ulong)m]";
    a.pop = "post";
    a.change = "(w1 ? TURBOLBM_PLUS_END_TO_WALL : TURBOLBM_PLUS_END_FROM_WALL)";
    CHECK(md::primitive_call(kInplace, sc, md::Primitive::load_in, a) == "f_load_in(m, pos, 1u - parity_f, pop_f, post);");
    CHECK(md::primitive_call(kInplace, sc, md::Primitive::load_out, a) == "f_load_out(m, pos, 1u - parity_f, pop_f, fld_celltype, post);");
    CHECK(md::primitive_call(kInplace, sc, md::Primitive::write_in, a) ==
          "f_write_in(m, pos, kk, 1u - parity_f, out_f[(ulong)kk * N_PAD + (ulong)m], pop_f);");
    CHECK(md::primitive_call(kInplace, sc, md::Primitive::store_out, a) == "f_store_out(m, pos, 1u - parity_f, pop_f, fld_celltype, post);");
    CHECK(md::primitive_call(kInplace, sc, md::Primitive::refile, a) ==
          "f_refile(m, pos, kk, 1u - parity_f, (w1 ? TURBOLBM_PLUS_END_TO_WALL : TURBOLBM_PLUS_END_FROM_WALL), pop_f);");

    CHECK(md::primitive_call(kTwoArray, sc, md::Primitive::load_in, a) == "f_load_in(m, pos, 1u - parity_f, pop_f, fld_celltype, post);");
    CHECK(md::primitive_call(kTwoArray, sc, md::Primitive::load_out, a) == "f_load_out(m, pos, 1u - parity_f, pop_f, fld_celltype, post);");
    CHECK(md::primitive_call(kTwoArray, sc, md::Primitive::write_in, a) ==
          "f_write_in(m, pos, kk, 1u - parity_f, out_f[(ulong)kk * N_PAD + (ulong)m], pop_f, fld_celltype);");
    CHECK(md::primitive_call(kTwoArray, sc, md::Primitive::store_out, a) == "f_store_out(m, pos, 1u - parity_f, pop_f, fld_celltype, post);");
    CHECK(md::primitive_call(kTwoArray, sc, md::Primitive::refile, a) ==
          "f_refile(m, pos, kk, 1u - parity_f, (w1 ? TURBOLBM_PLUS_END_TO_WALL : TURBOLBM_PLUS_END_FROM_WALL), pop_f);");
}

}

TEST_CASE("primitive call text: both generators, five primitives, default and non-default CallArgs, D2Q9 and D3Q19") {
    {
        INFO("D3Q19 12x10x8, one_step, f32");
        const Ctx ctx(md::BlockGeometry{{12, 10, 8}, {false, false, false}, 0}, md::Elem::f32, md::WallMode::one_step, "d3q19");
        check_defaults(ctx.sc);
        check_custom(ctx.sc);
    }
    {
        INFO("D2Q9 24x20x1, implicit, f16s");
        const Ctx ctx(md::BlockGeometry{{24, 20, 1}, {false, false, false}, 0}, md::Elem::f16s, md::WallMode::implicit, "d2q9");
        check_defaults(ctx.sc);
        check_custom(ctx.sc);
    }
}

TEST_CASE("primitive call text: the set name prefixes the function and the population buffer") {
    const Ctx ctx(md::BlockGeometry{{12, 10, 8}, {false, false, false}, 0}, md::Elem::f32, md::WallMode::one_step, "d3q19");
    md::SetDecl decl = ctx.set;
    decl.name = "g";
    const md::SetContext sg{decl, ctx.sc.lat, ctx.sc.storage, ctx.sc.wall, ctx.sc.index, ctx.sc.ct, ctx.sc.block};
    md::CallArgs a;
    a.parity = "P";
    CHECK(md::primitive_call(kInplace, sg, md::Primitive::load_in, a) == "g_load_in(n, xyz, P, pop_g, pop);");
    CHECK(md::primitive_call(kInplace, sg, md::Primitive::write_in, a) == "g_write_in(n, xyz, k, P, value, pop_g);");
    CHECK(md::primitive_call(kTwoArray, sg, md::Primitive::write_in, a) == "g_write_in(n, xyz, k, P, value, pop_g, fld_celltype);");
    CHECK(md::primitive_call(kTwoArray, sg, md::Primitive::refile, a) == "g_refile(n, xyz, k, P, change, pop_g);");
}

TEST_CASE("primitive call text: any other generator name throws Configuration naming it") {
    const Ctx ctx(md::BlockGeometry{{12, 10, 8}, {false, false, false}, 0}, md::Elem::f32, md::WallMode::one_step, "d3q19");
    md::CallArgs a;
    a.parity = "parity_f";
    for (const md::Primitive p : {md::Primitive::load_in, md::Primitive::load_out, md::Primitive::write_in, md::Primitive::store_out, md::Primitive::refile}) {
        bool thrown = false;
        try {
            (void)md::primitive_call("streaming.other", ctx.sc, p, a);
        } catch (const turbolbm::Error& e) {
            thrown = true;
            CHECK((e.kind() == turbolbm::ErrorKind::Configuration));
            const std::string what = e.what();
            CHECK(what.find("streaming.other") != std::string::npos);
            CHECK(what.find("ARCH-40") != std::string::npos);
        }
        CHECK(thrown);
    }
    CHECK_THROWS_AS((void)md::primitive_call("", ctx.sc, md::Primitive::load_in, a), turbolbm::Error);
}
