#include <doctest/doctest.h>

#include "fixture_a.hpp"

using namespace turbolbm_test_a;

namespace {

std::vector<LineInfo> lines_from(const ProgramSource& ps, const std::string& module, const std::string& file,
                                 std::vector<std::string>* text_out = nullptr) {
    std::vector<LineInfo> v;
    const auto org = origins(ps);
    const auto txt = split_lines(ps.text);
    for (std::size_t i = 0; i < org.size(); ++i)
        if (org[i] && org[i]->module == module && org[i]->file == file) {
            v.push_back(*org[i]);
            if (text_out) text_out->push_back(txt[i]);
        }
    return v;
}

std::size_t indent_of(const std::string& s) { return s.find_first_not_of(' '); }

}

TEST_CASE("disabled module absent: without force.uniform no trace of it") {
    World w(a1_modules(), false);
    const auto ps = w.run();
    for (const auto& o : origins(ps)) {
        REQUIRE(o.has_value());
        CHECK(o->module != "force.uniform");
    }
    CHECK_FALSE(contains(ps.text, "body_force"));
    CHECK_FALSE(contains(ps.text, "F["));
    CHECK_FALSE(contains(ps.text, "uniform_force"));
    CHECK_FALSE(contains(ps.text, "force.uniform"));
    CHECK_FALSE(contains(ps.text, "output.fields"));
    CHECK_FALSE(contains(ps.text, "FIELD_WRITE"));
}

TEST_CASE("disabled module absent: with force.uniform its fragment is emitted") {
    World w;
    const auto ps = w.run();
    CHECK(contains(ps.text, "F[0] += P.body_force[0];"));
    CHECK(contains(ps.text, "F[2] += P.body_force[2];"));
    CHECK(contains(squash(ps.text), "float F[3] = { 0.0f, 0.0f, 0.0f };"));
    CHECK_FALSE(contains(ps.text, "(f.pop[k] - f.feq[k]);"));
    const auto spans = lines_from(ps, "force.uniform", "uniform_force.clh");
    CHECK(spans.size() == 6u);
}

TEST_CASE("no preprocessor conditionals and no option branches in kernels") {
    World w;
    const auto ps = w.run();
    CHECK_FALSE(contains(ps.text, "#if"));
    CHECK_FALSE(contains(ps.text, "#ifdef"));
    CHECK_FALSE(contains(ps.text, "#ifndef"));
}

TEST_CASE("kernel shape: stage markers, fragment braces, indentation") {
    World w;
    const auto ps = w.run();
    const auto text = kernel_text(ps.text, "fused_main_lean");
    REQUIRE(!text.empty());
    const auto body = squash(text);
    const char* markers[] = {"/* 1 guard */", "if (!f.update) return;", "/* 2 load */", "/* 3 incoming: none */", "/* 4 moments */",
                             "/* 5 force */", "/* 6 velocity */", "/* 7 equilibrium */", "/* 8 observe: none */",
                             "/* 9 relaxation */", "/* 10 collide */", "/* 11 outgoing: none */", "/* 12 store */"};
    std::size_t last = 0;
    for (const char* m : markers) {
        CAPTURE(m);
        const auto p = body.find(m, last);
        REQUIRE(p != std::string::npos);
        last = p + 1;
    }
    CHECK(contains(body, "{ /* boundary.wall: wall_guard.clh */"));
    CHECK(contains(body, "/* streaming.inplace: gen:streaming.inplace */"));
    CHECK(contains(body, "{ /* collision.srt: srt_rate.clh */"));
    const auto lines = split_lines(text);
    std::size_t brace = lines.size();
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (contains(squash(lines[i]), "{ /* collision.srt: srt_rate.clh */")) brace = i;
    REQUIRE(brace + 2 < lines.size());
    CHECK(lines[brace + 1].find("f.omega = P.omega;") != std::string::npos);
    CHECK(indent_of(lines[brace + 1]) == indent_of(lines[brace]) + 4);
    CHECK(trim(lines[brace + 2]) == "}");
    CHECK(indent_of(lines[brace + 2]) == indent_of(lines[brace]));
}

TEST_CASE("line map: line i of srt_collide.clh maps to {collision.srt, srt_collide.clh, i}") {
    World w;
    const auto ps = w.run();
    const auto src = split_lines(kCollideForceText);
    std::vector<std::string> text;
    const auto info = lines_from(ps, "collision.srt", "srt_collide.clh", &text);
    REQUIRE(info.size() == 2 * src.size());
    for (std::size_t j = 0; j < info.size(); ++j) {
        const std::size_t i = info[j].line;
        REQUIRE(i >= 1);
        REQUIRE(i <= src.size());
        CHECK(trim(text[j]) == trim(src[i - 1]));
    }
    for (std::size_t i = 1; i <= src.size(); ++i) {
        std::size_t n = 0;
        for (const auto& li : info) n += li.line == i;
        CHECK(n == 2u);
    }
    const auto txt = split_lines(ps.text);
    for (std::size_t l = 0; l < txt.size(); ++l)
        if (contains(txt[l], "const float keep = 1.0f - 0.5f * f.omega;")) {
            const auto r = ps.lines.lookup(static_cast<std::uint32_t>(l + 1));
            REQUIRE(r.has_value());
            CHECK(r->first.module == "collision.srt");
            CHECK(r->first.file == "srt_collide.clh");
            CHECK(r->second == 1u);
        }
}

TEST_CASE("line map: every line of the program maps") {
    World w;
    w.cfg.derived_outputs = {"rho", "u"};
    w.enable("output.fields");
    const auto ps = w.run();
    const auto org = origins(ps);
    REQUIRE(!org.empty());
    for (std::size_t i = 0; i < org.size(); ++i) {
        CAPTURE(i + 1);
        CHECK(org[i].has_value());
    }
    CHECK_FALSE(ps.lines.lookup(program_lines(ps) + 1).has_value());
}

TEST_CASE("line map: generated text names its generator") {
    World w;
    w.cfg.derived_outputs = {"rho", "u"};
    w.enable("output.fields");
    const auto ps = w.run();
    const auto txt = split_lines(ps.text);
    const auto org = origins(ps);
    std::size_t loads = 0, writes = 0;
    for (std::size_t i = 0; i < txt.size(); ++i) {
        REQUIRE(org[i].has_value());
        if (contains(txt[i], "f_load_in(")) {
            ++loads;
            CHECK(org[i]->module == "streaming.inplace");
            CHECK(org[i]->file == "gen:streaming.inplace");
        }
        if (contains(txt[i], "FIELD_WRITE(rho, n, f.rho);")) {
            ++writes;
            CHECK(org[i]->module == "output.fields");
            CHECK(org[i]->file == "gen:field_write");
        }
    }
    CHECK(loads == 2u);
    CHECK(writes == 1u);
    CHECK(contains(kernel_text(ps.text, "fused_main_writing"), "gen:field_write"));
    CHECK_FALSE(contains(kernel_text(ps.text, "fused_main_lean"), "field_write"));
    for (const auto& k : w.front.seen) {
        if (k.flavour == turbolbm::model::Flavour::writing) {
            CHECK(k.fields == std::vector<std::string>{"rho", "u"});
            CHECK(k.fields_written == std::set<std::string>{"rho", "u"});
        } else {
            CHECK(k.fields.empty());
            CHECK(k.fields_written.empty());
        }
    }
}

TEST_CASE("line map: CRLF and a missing final newline give the same text and map") {
    const auto run = [](const std::string& collide_text) {
        Modules m = a1_modules();
        m.srt.fragment_text["srt_collide.clh"] = collide_text;
        World w(std::move(m));
        const auto ps = w.run();
        return std::make_pair(ps.text, origins(ps));
    };
    const auto base = run(kCollideForceText);
    CHECK(base.first.find('\r') == std::string::npos);
    const auto crlf = run(to_crlf(kCollideForceText));
    CHECK(crlf.first.find('\r') == std::string::npos);
    CHECK(crlf.first == base.first);
    CHECK(crlf.second == base.second);
    const auto bare = run(drop_trailing_newline(kCollideForceText));
    CHECK(bare.first == base.first);
    CHECK(bare.second == base.second);
    std::string crlf_text = to_crlf(kCollideForceText);
    crlf_text.resize(crlf_text.size() - 2);
    const auto crlf_bare = run(crlf_text);
    CHECK(crlf_bare.first == base.first);
    CHECK(crlf_bare.second == base.second);
}

TEST_CASE("A.3 tables only when used: CX and W present, OPP absent") {
    World w;
    const auto ps = w.run();
    const auto t = squash(ps.text);
    CHECK(contains(t, "CONSTANT int CX[19]"));
    CHECK(contains(t, "CONSTANT int CY[19]"));
    CHECK(contains(t, "CONSTANT int CZ[19]"));
    CHECK(contains(t, "CONSTANT float W[19] = { 0x1.555556p-2f, 0x1.c71c72p-5f,"));
    const bool cx_spaced = contains(t, "CONSTANT int CX[19] = { 0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0 };");
    const bool cx_tight = contains(t, "CONSTANT int CX[19] = { 0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 0, 0, 1,-1, 1,-1, 0, 0 };");
    CHECK((cx_spaced || cx_tight));
    CHECK_FALSE(contains(ps.text, "OPP"));
    CHECK(count_of(t, "CONSTANT float W[19]") == 1u);
    CHECK(contains(t, "#define Q 19"));
    CHECK(contains(t, "#define N_PAD 192u"));
}

TEST_CASE("A.3 tables only when used: a mention in a comment or string does not count") {
    World w;
    w.add_enabled(one_fragment_module("cmt.opp", Stage::observe, "f", "cmt.clh",
                                      "// OPP[k] is not used here\n"
                                      "/* OPP[k] */\n"
                                      "const char* s = \"OPP[k]\";\n"
                                      "const int OPP2 = 1;\n",
                                      {}, {}));
    const auto ps = w.run();
    CHECK_FALSE(contains(ps.text, "CONSTANT int OPP["));
}

TEST_CASE("A.3 tables only when used: OPP[k] in a fragment emits the table") {
    World w;
    w.add_enabled(one_fragment_module("use.opp", Stage::observe, "f", "use.clh",
                                      "for (int k = 0; k < Q; k++) { const int o = OPP[k]; }\n", {}, {}));
    const auto ps = w.run();
    const auto t = squash(ps.text);
    CHECK(contains(t, "CONSTANT int OPP[19] = { 0, 2, 1, 4, 3,"));
    CHECK(count_of(t, "CONSTANT int OPP[19]") == 1u);
    CHECK(pos_of(t, "CONSTANT int OPP[19]") < pos_of(t, "KERNEL void"));
}

TEST_CASE("A.3 tables only when used: a table used only by a fragment that is not selected is absent") {
    Modules m = a1_modules();
    m.srt.fragment_text["srt_collide_noforce.clh"] += "const int o = OPP[1];\n";
    World w(std::move(m));
    CHECK_FALSE(contains(w.run().text, "CONSTANT int OPP["));
}

TEST_CASE("cell-type macros: masks, value codes, accessors, types") {
    World w;
    const auto ps = w.run();
    const auto t = squash(ps.text);
    CHECK(contains(t, "#define CT_MASK_kind 0x07u"));
    CHECK(contains(t, "#define CT_MASK_user 0x18u"));
    CHECK(contains(t, "#define CT_MASK_wall_adjacent 0x20u"));
    CHECK(contains(t, "#define KIND_WALL 0x01u"));
    CHECK(contains(t, "#define KIND_PRESSURE 0x04u"));
    CHECK(contains(t, "#define WALL_ADJACENT_SET 0x20u"));
    CHECK(contains(t, "#define CELL_KIND(ct)"));
    CHECK(contains(t, "#define CELL_HAS(ct, g)"));
    CHECK(contains(t, "typedef uchar celltype_t;"));
    CHECK(contains(t, "typedef uint index_t;"));
    CHECK(count_of(t, "#define CT_MASK_kind ") == 1u);
}

TEST_CASE("cell-type macros: the cell-type element follows the number of bits") {
    World w;
    Module big = make_module("extra.bits");
    BitGroupDecl g;
    g.name = "big";
    g.width = 8;
    g.values = {"a", "b"};
    big.celltypes.push_back(g);
    w.add_enabled(std::move(big));
    const auto t = squash(w.run().text);
    CHECK(contains(t, "typedef ushort celltype_t;"));
    CHECK_FALSE(contains(t, "typedef uchar celltype_t;"));
}

TEST_CASE("cell-type macros: each predicate of the set is emitted once") {
    World w;
    const auto ps = w.run();
    const auto reg = w.model_registry();
    REQUIRE(reg.kinds.size() == 1u);
    const auto pred = predicate_source(reg.kinds[0], reg.celltypes);
    const auto lines = split_lines(pred);
    REQUIRE(lines.size() == 2u);
    for (const auto& l : lines) {
        CAPTURE(l);
        CHECK(count_of(ps.text, l) == 1u);
    }
    CHECK(contains(ps.text, "f_is_updated"));
    CHECK(contains(ps.text, "f_is_wall_like"));
}

TEST_CASE("feq function: signature, equilibrium body twice, both mapped to lattice.d3q19") {
    World w;
    w.cfg.flavours = {turbolbm::model::Flavour::lean};
    const auto ps = w.run();
    const auto t = squash(ps.text);
    CHECK(count_of(t, "static inline void f_feq_from_moments(const float rho, const float u[3], float feq[19])") == 1u);
    const auto txt = split_lines(ps.text);
    const auto org = origins(ps);
    const std::string key = squash(kEquilibriumLine);
    std::size_t n = 0;
    for (std::size_t i = 0; i < txt.size(); ++i)
        if (contains(squash(txt[i]), key)) {
            ++n;
            REQUIRE(org[i].has_value());
            CHECK(org[i]->module == "lattice.d3q19");
            CHECK(org[i]->file == "equilibrium.clh");
            CHECK(org[i]->line == 4u);
        }
    CHECK(n == 2u);
    CHECK(pos_of(t, "f_feq_from_moments(") < pos_of(t, "KERNEL void"));
}

TEST_CASE("feq function: a scalar set gets none") {
    World w;
    add_phase_set(w);
    w.cfg.instances = {{"main", {"f"}}, {"phase", {"g"}}};
    const auto ps = w.run();
    CHECK(contains(ps.text, "f_feq_from_moments("));
    CHECK_FALSE(contains(ps.text, "g_feq_from_moments("));
}

TEST_CASE("deterministic text: a second call gives identical text, map and kernels") {
    World w;
    const auto a = w.run();
    const auto b = w.run();
    CHECK(a.text == b.text);
    CHECK(origins(a) == origins(b));
    REQUIRE(a.kernels.size() == b.kernels.size());
    for (std::size_t i = 0; i < a.kernels.size(); ++i) {
        CHECK(a.kernels[i].name == b.kernels[i].name);
        CHECK(a.kernels[i].args.size() == b.kernels[i].args.size());
    }
    CHECK(w.front.check_calls == 2);
    CHECK(w.front.accessor_calls == 2);
    CHECK(w.front.head_calls == 2 * static_cast<int>(a.kernels.size()));
    CHECK(w.front.param_calls == 2 * static_cast<int>(a.kernels.size()));
    CHECK(w.front.signature_calls == 2 * static_cast<int>(a.kernels.size()));
    World w2;
    CHECK(w2.run().text == a.text);
}
