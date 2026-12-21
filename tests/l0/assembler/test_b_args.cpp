#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>

#include "fixture_b.hpp"

using namespace turbolbm_test_b;
using turbolbm::ArgType;

namespace {

std::uint32_t bits_of(float v) { return std::bit_cast<std::uint32_t>(v); }

std::string last_member(const std::string& init) {
    const auto end = init.rfind(" };");
    const auto start = init.rfind(", ", end);
    return init.substr(start + 2, end - start - 2);
}

Module extra_params_module() {
    Module m = make_module("extra.params");
    ParamDecl n;
    n.name = "n";
    n.type = ParamType::i32;
    n.len = 1;
    n.def = {3.0};
    m.params.push_back(n);
    ParamDecl c;
    c.name = "coeffs";
    c.type = ParamType::f32_array;
    c.len = 4;
    c.def = {1.0, 2.0, 3.0, 4.0};
    m.params.push_back(c);
    FragSpec s;
    s.stage = Stage::incoming;
    s.set = "f";
    s.file = "extra.clh";
    s.text = "f.rho_w = P.coeffs[1] + (float)P.n;\n";
    s.reads = {"P.n", "P.coeffs"};
    s.writes = {"f.rho_w"};
    add_fragment(m, s);
    return m;
}

}

TEST_CASE("float_literal: exact hexadecimal text") {
    CHECK(float_literal(0.1f) == "0x1.99999ap-4f");
    CHECK(float_literal(-0.0f) == "-0x0p+0f");
    CHECK(float_literal(0.0f) == "0x0p+0f");
    CHECK(float_literal(1.0f) == "0x1p+0f");
    CHECK(float_literal(-2.5f) == "-0x1.4p+1f");
    for (const float v : {1.0f / 3.0f, 1e-30f, 1e-40f, 3.4028235e38f, 1.17549435e-38f}) {
        std::string lit = float_literal(v);
        REQUIRE(lit.size() > 3);
        CHECK(lit.back() == 'f');
        lit.pop_back();
        CHECK(bits_of(std::strtof(lit.c_str(), nullptr)) == bits_of(v));
    }
}

TEST_CASE("struct and args: lean kernel") {
    World w;
    const auto ps = run_real(w);
    const std::string k = "fused_main_lean";
    CHECK(params_struct(ps.text, k) == "struct params_fused_main_lean { float body_force[3]; float omega; };");
    CHECK(params_init(ps.text, k) ==
          "const struct params_fused_main_lean P = { { p_body_force_0, p_body_force_1, p_body_force_2 }, p_omega };");

    const KernelInfo& info = kernel_info(ps, k);
    const std::vector<ArgRow> expected{{"pop_f", ArgType::buffer},         {"fld_celltype", ArgType::buffer_const},
                                       {"parity_f", ArgType::u32},         {"p_body_force_0", ArgType::f32},
                                       {"p_body_force_1", ArgType::f32},   {"p_body_force_2", ArgType::f32},
                                       {"p_omega", ArgType::f32}};
    CHECK(arg_rows(info) == expected);
    CHECK(info.name == k);
    CHECK(info.instance == "main");
    CHECK((info.flavour == Flavour::lean));
    CHECK((info.shape == w.cfg.shape));
    CHECK((info.domain == std::array<std::uint32_t, 3>{8, 6, 4}));

    REQUIRE(info.args.size() == expected.size());
    CHECK((info.args[0].src.kind == ArgSource::Kind::population));
    CHECK(info.args[0].src.name == "f");
    CHECK((info.args[0].elem == Elem::f32));
    CHECK((info.args[1].src.kind == ArgSource::Kind::field));
    CHECK(info.args[1].src.name == "celltype");
    CHECK((info.args[2].src.kind == ArgSource::Kind::parity));
    CHECK(info.args[2].src.name == "f");
    for (std::uint32_t c = 0; c < 3; ++c) {
        CHECK((info.args[3 + c].src.kind == ArgSource::Kind::param));
        CHECK(info.args[3 + c].src.name == "body_force");
        CHECK(info.args[3 + c].src.component == c);
    }
    CHECK((info.args[6].src.kind == ArgSource::Kind::param));
    CHECK(info.args[6].src.name == "omega");
}

TEST_CASE("struct and args: writing kernel adds the derived fields after the cell types") {
    World w(a1_modules_b());
    enable_output(w, {"rho", "u"});
    const auto ps = run_real(w);
    const KernelInfo& info = kernel_info(ps, "fused_main_writing");
    const std::vector<ArgRow> expected{
        {"pop_f", ArgType::buffer},         {"fld_celltype", ArgType::buffer_const}, {"fld_rho", ArgType::buffer},
        {"fld_u", ArgType::buffer},         {"parity_f", ArgType::u32},              {"p_body_force_0", ArgType::f32},
        {"p_body_force_1", ArgType::f32},   {"p_body_force_2", ArgType::f32},        {"p_omega", ArgType::f32}};
    CHECK(arg_rows(info) == expected);
    CHECK((info.flavour == Flavour::writing));
    CHECK(info.args[2].src.name == "rho");
    CHECK((info.args[2].src.kind == ArgSource::Kind::field));
    const std::string head = kernel_text(ps.text, "fused_main_writing");
    CHECK(contains(squash(head), "GLOBAL fld_rho_t* restrict fld_rho"));
    CHECK(contains(squash(head), "GLOBAL fld_u_t* restrict fld_u"));
    CHECK(contains(squash(head), "* restrict fld_celltype"));
    CHECK(contains(squash(head), "GLOBAL pop_f_t* restrict pop_f"));
    CHECK(contains(squash(head), "const uint parity_f"));
    CHECK(contains(squash(head), "const float p_omega"));
}

TEST_CASE("struct and args: i32 and array parameters") {
    World w;
    w.add_enabled(extra_params_module());
    const auto ps = run_real(w);
    const std::string k = "fused_main_lean";
    const std::string st = params_struct(ps.text, k);
    CHECK(contains(st, "int n;"));
    CHECK(contains(st, "const GLOBAL float* coeffs;"));
    CHECK(contains(st, "float body_force[3];"));
    CHECK(contains(st, "float omega;"));
    CHECK(pos_of(st, "int n;") < pos_of(st, "const GLOBAL float* coeffs;"));
    CHECK(pos_of(st, "const GLOBAL float* coeffs;") < pos_of(st, "float body_force[3];"));
    CHECK(pos_of(st, "float body_force[3];") < pos_of(st, "float omega;"));
    const std::string init = params_init(ps.text, k);
    CHECK(contains(init, "p_n"));
    CHECK(contains(init, "p_coeffs"));
    CHECK(contains(init, "{ p_body_force_0, p_body_force_1, p_body_force_2 }"));

    const KernelInfo& info = kernel_info(ps, k);
    const KernelArg* n = nullptr;
    const KernelArg* coeffs = nullptr;
    for (const KernelArg& a : info.args) {
        if (a.name == "p_n") n = &a;
        if (a.name == "p_coeffs") coeffs = &a;
    }
    REQUIRE(n != nullptr);
    REQUIRE(coeffs != nullptr);
    CHECK((n->type == ArgType::i32));
    CHECK((n->src.kind == ArgSource::Kind::param));
    CHECK(n->src.name == "n");
    CHECK((coeffs->type == ArgType::buffer_const));
    CHECK((coeffs->src.kind == ArgSource::Kind::param_array));
    CHECK(coeffs->src.name == "coeffs");
    CHECK((coeffs->elem == Elem::f32));
    CHECK(contains(squash(kernel_text(ps.text, k)), "const GLOBAL float* restrict p_coeffs"));
    CHECK(contains(squash(kernel_text(ps.text, k)), "const int p_n"));
}

TEST_CASE("struct and args: a folded i32 parameter is a decimal literal") {
    World w;
    w.add_enabled(extra_params_module());
    w.cfg.params["n"] = ParamValue{{7.0}, true};
    const auto ps = run_real(w);
    const std::string k = "fused_main_lean";
    CHECK_FALSE(contains(ps.text, "p_n"));
    CHECK(contains(params_init(ps.text, k), "{ 7, p_coeffs,"));
    for (const KernelArg& a : kernel_info(ps, k).args) CHECK(a.name != "p_n");

    World bad;
    bad.add_enabled(extra_params_module());
    bad.cfg.params["n"] = ParamValue{{2.5}, true};
    const auto e = expect_assembly_error([&] { run_real(bad); });
    CHECK((e.code() == ErrorCode::E_MANIFEST));
    CHECK(e.requirement() == "ARCH-16");
}

TEST_CASE("struct and args: no force module, no body_force anywhere") {
    World w(a1_modules(), false);
    const auto ps = run_real(w);
    CHECK_FALSE(contains(ps.text, "body_force"));
    CHECK_FALSE(contains(ps.text, "F["));
    const KernelInfo& info = kernel_info(ps, "fused_main_lean");
    for (const KernelArg& a : info.args) CHECK_FALSE(contains(a.name, "body_force"));
    CHECK(params_struct(ps.text, "fused_main_lean") == "struct params_fused_main_lean { float omega; };");
    CHECK(params_init(ps.text, "fused_main_lean") == "const struct params_fused_main_lean P = { p_omega };");
}

TEST_CASE("fold literal exact: the literal reads back to the bits of the float") {
    for (const double v : {0.1, 1.0 / 3.0, 1.9999999, 1e-30, 1e-40, -0.0}) {
        World w;
        w.cfg.params["omega"] = ParamValue{{v}, true};
        const auto ps = run_real(w);
        INFO("v = " << v);
        CHECK_FALSE(contains(ps.text, "p_omega"));
        for (const auto& k : ps.kernels)
            for (const KernelArg& a : k.args) CHECK(a.name != "p_omega");
        CHECK(contains(params_struct(ps.text, "fused_main_lean"), "float omega;"));
        const std::string init = params_init(ps.text, "fused_main_lean");
        REQUIRE(!init.empty());
        std::string lit = last_member(init);
        const float expected = static_cast<float>(v);
        CHECK(lit == float_literal(expected));
        REQUIRE(lit.size() > 3);
        REQUIRE(lit.back() == 'f');
        lit.pop_back();
        CHECK(bits_of(std::strtof(lit.c_str(), nullptr)) == bits_of(expected));
    }
}

TEST_CASE("fold literal exact: 0.1 gives 0x1.99999ap-4f") {
    World w;
    w.cfg.params["omega"] = ParamValue{{0.1}, true};
    const auto ps = run_real(w);
    CHECK(params_init(ps.text, "fused_main_lean") ==
          "const struct params_fused_main_lean P = { { p_body_force_0, p_body_force_1, p_body_force_2 }, 0x1.99999ap-4f };");
    CHECK(contains(ps.text, "0x1.99999ap-4f"));
}

TEST_CASE("fold: the user value wins over the default, the default is used otherwise") {
    World w;
    w.cfg.params["omega"] = ParamValue{{0.5}, true};
    CHECK(contains(run_real(w).text, "0x1p-1f"));
    World d;
    d.cfg.params["omega"] = ParamValue{std::vector<double>{}, true};
    CHECK(contains(run_real(d).text, float_literal(1.0f)));
}

TEST_CASE("front end: the same configuration gives the same text and arguments") {
    World w;
    const auto a = run_real(w);
    const auto b = run_real(w);
    CHECK(a.text == b.text);
    REQUIRE(a.kernels.size() == b.kernels.size());
    for (std::size_t i = 0; i < a.kernels.size(); ++i) CHECK(arg_rows(a.kernels[i]) == arg_rows(b.kernels[i]));
}

TEST_CASE("value checks: i32 not integral, float32 overflow and NaN are refused folded or not") {
    const double big = 1e300;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const bool fold : {false, true}) {
        INFO("fold " << fold);
        {
            World w;
            w.add_enabled(extra_params_module());
            w.cfg.params["n"] = ParamValue{{2.5}, fold};
            const auto e = expect_assembly_error([&] { run_real(w); });
            CHECK((e.code() == ErrorCode::E_MANIFEST));
            CHECK(e.requirement() == "ARCH-16");
            CHECK(contains(e.what(), "'n'"));
        }
        for (const double v : {big, nan}) {
            World w;
            w.cfg.params["omega"] = ParamValue{{v}, fold};
            const auto e = expect_assembly_error([&] { run_real(w); });
            CHECK((e.code() == ErrorCode::E_MANIFEST));
            CHECK(e.requirement() == "ARCH-16");
            CHECK(e.module() == "collision.srt");
            CHECK(contains(e.what(), "omega"));
        }
    }
}

TEST_CASE("conflict: two enabled modules declaring one parameter name") {
    World w;
    Module m = make_module("dup.omega");
    ParamDecl p;
    p.name = "omega";
    p.type = ParamType::f32;
    p.len = 1;
    p.def = {1.0};
    m.params.push_back(p);
    w.add_enabled(std::move(m));
    const auto e = expect_assembly_error([&] { run_real(w); });
    CHECK((e.code() == ErrorCode::E_CONFLICT));
    CHECK(contains(e.what(), "collision.srt"));
    CHECK(contains(e.what(), "dup.omega"));
}
