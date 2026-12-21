#include <doctest/doctest.h>

#include "../../common/service_kernels_cut.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <string>

#include "../modules_core/modules_root.hpp"
#include "fixture_m11.hpp"
#include "model/program/program.hpp"

using namespace turbolbm_test_m11;

namespace {

void run_obs(const std::string& file, const std::string& text, std::vector<std::string> reads, std::vector<std::string> writes) {
    M11World w;
    w.add_enabled(obs_module("acc.m", file, text, std::move(reads), std::move(writes)));
    (void)w.run();
}

}

TEST_CASE("undeclared read") {
    M11World w;
    w.add_enabled(obs_module("acc.r", "r.clh", "float a = 0.0f;\nconst float r = f.rho;\n", {}, {}));
    const auto e = expect_assembly_error([&] { w.run(); });
    check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "acc.r");
    check_text_pos(e, "r.clh", 2);
    CHECK(e.requirement() == "ARCH-42");
    CHECK(contains(e.what(), "f.rho"));
    CHECK(contains(e.what(), "read"));
    CHECK(w.front.check_calls == 0);

    SUBCASE("declared: accepted") {
        M11World w2;
        w2.add_enabled(obs_module("acc.r", "r.clh", "float a = 0.0f;\nconst float r = f.rho;\n", {"f.rho"}, {}));
        CHECK_NOTHROW(w2.run());
        CHECK(w2.front.check_calls == 1);
    }
}

TEST_CASE("undeclared write") {
    M11World w;
    w.add_enabled(frag_module("acc.w", Stage::incoming, "f", "w.clh", "f.rho_w = 1.0f;\n", {}, {}));
    const auto e = expect_assembly_error([&] { w.run(); });
    check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "acc.w");
    check_text_pos(e, "w.clh", 1);
    CHECK(contains(e.what(), "f.rho_w"));
    CHECK(contains(e.what(), "write"));
    CHECK(w.front.check_calls == 0);

    SUBCASE("declared under writes: accepted") {
        M11World w2;
        w2.add_enabled(frag_module("acc.w", Stage::incoming, "f", "w.clh", "f.rho_w = 1.0f;\n", {}, {"f.rho_w"}));
        CHECK_NOTHROW(w2.run());
    }
}

TEST_CASE("write declared under reads") {
    SUBCASE("a population-local write: f.rho = f.rho * 1.0f with reads {f.rho}") {
        M11World w;
        w.add_enabled(obs_module("acc.ro", "w.clh", "f.rho = f.rho * 1.0f;\n", {"f.rho"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_READONLY, "acc.ro");
        check_text_pos(e, "w.clh", 1);
        CHECK(contains(e.what(), "f.rho"));
        CHECK(w.front.check_calls == 0);
    }
    SUBCASE("the force local: F[0] += 1.0f with reads {F}") {
        M11World w;
        w.add_enabled(obs_module("acc.ro", "w.clh", "F[0] += 1.0f;\n", {"F"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_READONLY, "acc.ro");
        check_text_pos(e, "w.clh", 1);
    }
    SUBCASE("a field write: FIELD_WRITE(T, n, 0.0f) with reads {T}") {
        M11World w;
        w.add_enabled(obs_module("acc.ro", "w.clh", "FIELD_WRITE(T, n, 0.0f);\n", {"T"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_READONLY, "acc.ro");
        check_text_pos(e, "w.clh", 1);
    }
    SUBCASE("twins: a read under reads, a field write under writes") {
        CHECK_NOTHROW(run_obs("w.clh", "const float g = f.rho * 1.0f;\n", {"f.rho"}, {}));
        CHECK_NOTHROW(run_obs("w.clh", "const float g = F[0];\n", {"F"}, {}));
        CHECK_NOTHROW(run_obs("w.clh", "FIELD_WRITE(T, n, 0.0f);\n", {}, {"T"}));
    }
}

TEST_CASE("declared but unused") {
    M11World w;
    w.add_enabled(obs_module("acc.u", "u.clh", "const float r = f.rho;\n", {"f.rho", "f.u"}, {}));
    const auto e = expect_assembly_error([&] { w.run(); });
    check_error(e, ErrorCode::E_ACCESS_UNUSED, "acc.u");
    check_manifest_pos(e, "acc.u", 11);
    CHECK(contains(e.what(), "f.u"));
    CHECK(contains(e.what(), "modules/acc.u/module.toml"));
    CHECK(w.front.check_calls == 0);

    SUBCASE("a declared write that never occurs") {
        M11World w2;
        w2.add_enabled(frag_module("acc.u", Stage::incoming, "f", "u.clh", "f.rho_w = 1.0f;\n", {}, {"f.rho_w", "f.pop"}));
        const auto e2 = expect_assembly_error([&] { w2.run(); });
        check_error(e2, ErrorCode::E_ACCESS_UNUSED, "acc.u");
        check_manifest_pos(e2, "acc.u", 12);
        CHECK(contains(e2.what(), "f.pop"));
    }
    SUBCASE("used: accepted") {
        CHECK_NOTHROW(run_obs("u.clh", "const float r = f.rho + f.u[0];\n", {"f.rho", "f.u"}, {}));
    }
}

TEST_CASE("reserved name in a comment or string") {
    const std::string text =
        "const float r = f.rho;   // f.u\n"
        "/* F[0] = 1 */\n"
        "/* f.pop[0] =\n"
        "   f.u[1] */\n"
        "const char* s = \"P.omega\";\n";
    CHECK_NOTHROW(run_obs("c.clh", text, {"f.rho"}, {}));

    M11World w;
    w.add_enabled(obs_module("acc.c", "c.clh", text, {"f.rho", "f.u"}, {}));
    const auto e = expect_assembly_error([&] { w.run(); });
    check_error(e, ErrorCode::E_ACCESS_UNUSED, "acc.c");
    CHECK(contains(e.what(), "f.u"));
}

TEST_CASE("write forms") {
    SUBCASE("accepted: pop[k] =, ++rho_w, rho_w--, F[1] -= declared under writes") {
        M11World w;
        w.add_enabled(frag_module("wr.inc", Stage::incoming, "f", "inc.clh",
                                  "for (int k = 0; k < Q; k++) f.pop[k] = 0.0f;\n"
                                  "++f.rho_w;\n"
                                  "f.rho_w--;\n",
                                  {}, {"f.pop", "f.rho_w"}));
        w.add_enabled(frag_module("wr.force", Stage::force, "", "force.clh", "F[1] -= 1.0f;\n", {}, {"F"}, {"force.uniform"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("f.pop[k] = is a write") {
        M11World w;
        w.add_enabled(obs_module("wr.a", "a.clh", "for (int k = 0; k < Q; k++) f.pop[k] = 0.0f;\n", {"f.pop"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_READONLY, "wr.a");
        check_text_pos(e, "a.clh", 1);
    }
    SUBCASE("++x is a write") {
        M11World w;
        w.add_enabled(obs_module("wr.b", "b.clh", "++f.rho;\n", {"f.rho"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_READONLY, "wr.b");
        check_text_pos(e, "b.clh", 1);
    }
    SUBCASE("x-- is a write") {
        M11World w;
        w.add_enabled(obs_module("wr.c", "c.clh", "f.rho--;\n", {"f.rho"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_READONLY, "wr.c");
        check_text_pos(e, "c.clh", 1);
    }
    SUBCASE("F[1] -= is a write") {
        M11World w;
        w.add_enabled(obs_module("wr.d", "d.clh", "F[1] -= 1.0f;\n", {"F"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_READONLY, "wr.d");
        check_text_pos(e, "d.clh", 1);
    }
    SUBCASE("== and the other comparisons are reads") {
        CHECK_NOTHROW(run_obs("e.clh", "if (f.rho == 1.0f || f.rho != 2.0f || f.rho <= 3.0f || f.rho >= 4.0f) {}\n", {"f.rho"}, {}));
        CHECK_NOTHROW(run_obs("e.clh", "if (f.pop[0] == f.feq[0]) {}\n", {"f.pop", "f.feq"}, {}));
    }
}

TEST_CASE("forms") {
    SUBCASE("the address of a local") {
        M11World w;
        w.add_enabled(obs_module("fm.a", "a.clh", "const float* p = &f.rho;\n", {"f.rho"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_FORM, "fm.a");
        check_text_pos(e, "a.clh", 1);
        CHECK(e.requirement() == "ARCH-42");
        CHECK(w.front.check_calls == 0);
    }
    SUBCASE("a binary & next to a local is not an address") {
        CHECK_NOTHROW(run_obs("a.clh", "const int b = flag & f.update;\n", {"f.update"}, {}));
    }
    SUBCASE("an array local passed to a helper") {
        M11World w;
        w.add_enabled(obs_module("fm.b", "b.clh", "float a = 0.0f;\nhelper(f.pop);\n", {"f.pop"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_FORM, "fm.b");
        check_text_pos(e, "b.clh", 2);
        CHECK(contains(e.what(), "helper"));
    }
    SUBCASE("the generated helper f_feq_from_moments is allowed") {
        CHECK_NOTHROW(run_obs("c.clh", "float feq_copy[19];\nf_feq_from_moments(f.rho, f.u, feq_copy);\n", {"f.rho", "f.u"}, {}));
    }
    SUBCASE("the generated helper f_store reads its last argument") {
        CHECK_NOTHROW(run_obs("d.clh", "f_store(n, xyz, parity_f, pop_f, f.pop);\n", {"f.pop"}, {}));
    }
    SUBCASE("an array local indexed is not passed") {
        CHECK_NOTHROW(run_obs("e.clh", "helper(f.pop[3]);\n", {"f.pop"}, {}));
    }
    SUBCASE("FIELD_WRITE at a cell other than n") {
        M11World w;
        w.add_enabled(obs_module("fm.c", "c.clh", "FIELD_WRITE(T, m, 0.0f);\n", {}, {"T"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_FORM, "fm.c");
        check_text_pos(e, "c.clh", 1);
        CHECK(e.requirement() == "ARCH-21");
        CHECK(contains(e.what(), "[ARCH-21]"));
        CHECK(w.front.check_calls == 0);
    }
    SUBCASE("FIELD_WRITE at n is accepted") {
        CHECK_NOTHROW(run_obs("c.clh", "FIELD_WRITE(T, n, 0.0f);\n", {}, {"T"}));
    }
}

TEST_CASE("fields and parts") {
    SUBCASE("FIELD_READ(rho, n) is an own read of the field rho") {
        CHECK_NOTHROW(run_obs("a.clh", "const float v = FIELD_READ(rho, n);\n", {"rho"}, {}));
    }
    SUBCASE("FIELD_READ(rho, m) needs a non-own [[uses]]") {
        M11World w;
        w.add_enabled(obs_module("fp.a", "a.clh", "const float v = FIELD_READ(rho, m);\n", {"rho"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "fp.a");
        check_text_pos(e, "a.clh", 1);
        CHECK(contains(e.what(), "rho"));

        M11World w2;
        Module m = obs_module("fp.a", "a.clh", "const float v = FIELD_READ(rho, m);\n", {"rho"}, {});
        add_use(m, "rho", "faces");
        w2.add_enabled(std::move(m));
        CHECK_NOTHROW(w2.run());
    }
    SUBCASE("FIELD_READ(rho, m) with an own [[uses]] is still undeclared") {
        M11World w;
        Module m = obs_module("fp.a", "a.clh", "const float v = FIELD_READ(rho, m);\n", {"rho"}, {});
        add_use(m, "rho", "own");
        w.add_enabled(std::move(m));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "fp.a");
    }
    SUBCASE("FIELD_WRITE_C(T2, n, 1, x): the component is the part") {
        const std::string text = "const float x = 0.0f;\nFIELD_WRITE_C(T2, n, 1, x);\n";
        M11World w;
        w.add_enabled(obs_module("fp.b", "b.clh", text, {}, {"T2:0"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "fp.b");
        check_text_pos(e, "b.clh", 2);
        CHECK(contains(e.what(), "T2"));
        CHECK_NOTHROW(run_obs("b.clh", text, {}, {"T2:1"}));
        CHECK_NOTHROW(run_obs("b.clh", text, {}, {"T2"}));
    }
    SUBCASE("CELL_HAS(celltype, wall_adjacent) reads the part wall_adjacent") {
        const std::string text = "const bool wa = CELL_HAS(celltype, wall_adjacent);\n";
        M11World w;
        w.add_enabled(obs_module("fp.c", "c.clh", text, {"celltype:kind"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "fp.c");
        check_text_pos(e, "c.clh", 1);
        CHECK_NOTHROW(run_obs("c.clh", text, {"celltype"}, {}));
        CHECK_NOTHROW(run_obs("c.clh", text, {"celltype:wall_adjacent"}, {}));
    }
    SUBCASE("CELL_KIND(celltype) reads the part kind") {
        const std::string text = "const auto k = CELL_KIND(celltype);\n";
        CHECK_NOTHROW(run_obs("d.clh", text, {"celltype:kind"}, {}));
        CHECK_NOTHROW(run_obs("d.clh", text, {"celltype"}, {}));
        M11World w;
        w.add_enabled(obs_module("fp.d", "d.clh", text, {"celltype:mark"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "fp.d");
    }
    SUBCASE("any other use of celltype is the whole field") {
        const std::string text = "const bool ok = f_is_updated(celltype);\n";
        CHECK_NOTHROW(run_obs("e.clh", text, {"celltype"}, {}));
        M11World w;
        w.add_enabled(obs_module("fp.e", "e.clh", text, {"celltype:kind"}, {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "fp.e");
    }
}

TEST_CASE("generated fragments") {
    SUBCASE("the field-write fragment with derived_outputs {rho}: u is declared and absent") {
        World w(a1_modules_b({"rho"}));
        enable_output(w, {"rho"});
        CHECK_NOTHROW(run_real(w));
    }
    SUBCASE("a generated write that is not declared") {
        M11World w;
        Module m = make_module("gen.bad");
        m.generator = "m11_gen";
        FragSpec s;
        s.stage = Stage::observe;
        s.set = "f";
        s.reads = {"f.rho"};
        s.writes = {"rho"};
        add_frag(m, s);
        w.add_enabled(std::move(m));
        const StubGen gen("m11_gen", "FIELD_WRITE(T, n, f.rho);\n");
        const auto e = expect_assembly_error([&] { (void)run_with_generator(w, gen); });
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "gen.bad");
        CHECK(e.pos().file == "gen:m11_gen");
        CHECK(e.pos().line == 1);
        CHECK(contains(e.what(), "T"));
        CHECK(w.front.check_calls == 0);
    }
    SUBCASE("declared under writes, plus a declaration that does not occur") {
        M11World w;
        Module m = make_module("gen.ok");
        m.generator = "m11_gen";
        FragSpec s;
        s.stage = Stage::observe;
        s.set = "f";
        s.reads = {"f.rho"};
        s.writes = {"rho", "T"};
        add_frag(m, s);
        w.add_enabled(std::move(m));
        const StubGen gen("m11_gen", "FIELD_WRITE(T, n, f.rho);\n");
        CHECK_NOTHROW((void)run_with_generator(w, gen));
    }
    SUBCASE("a generated write declared only under reads") {
        M11World w;
        Module m = make_module("gen.ro");
        m.generator = "m11_gen";
        FragSpec s;
        s.stage = Stage::observe;
        s.set = "f";
        s.reads = {"f.rho", "T"};
        add_frag(m, s);
        w.add_enabled(std::move(m));
        const StubGen gen("m11_gen", "FIELD_WRITE(T, n, f.rho);\n");
        const auto e = expect_assembly_error([&] { (void)run_with_generator(w, gen); });
        check_error(e, ErrorCode::E_ACCESS_READONLY, "gen.ro");
        CHECK(e.pos().file == "gen:m11_gen");
    }
}

TEST_CASE("stage contract") {
    const auto streaming_error = [](auto&& edit, const std::string& needle) {
        Modules m = a1_modules();
        edit(m);
        World w(std::move(m));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_STAGE_EXCLUSIVE, "streaming.inplace");
        CHECK(e.requirement() == "ARCH-12");
        CHECK(contains(e.what(), needle));
        CHECK(w.front.check_calls == 0);
    };
    SUBCASE("a load that also writes rho") {
        streaming_error([](Modules& m) { find_fragment(m.streaming, "streaming.inplace/load.f").writes.push_back(acc("rho")); }, "rho");
    }
    SUBCASE("a load that reads") {
        streaming_error([](Modules& m) { find_fragment(m.streaming, "streaming.inplace/load.f").reads.push_back(acc("f.pop")); }, "f.pop");
    }
    SUBCASE("a load that does not write the populations") {
        streaming_error([](Modules& m) { find_fragment(m.streaming, "streaming.inplace/load.f").writes.clear(); }, "f.pop");
    }
    SUBCASE("a store that reads nothing") {
        streaming_error([](Modules& m) { find_fragment(m.streaming, "streaming.inplace/store.f").reads.clear(); }, "f.pop");
    }
    SUBCASE("a store that writes") {
        streaming_error([](Modules& m) { find_fragment(m.streaming, "streaming.inplace/store.f").writes.push_back(acc("rho")); }, "rho");
    }
    SUBCASE("the unchanged contract is accepted") {
        World w;
        CHECK_NOTHROW(w.run());
    }
}

namespace {

constexpr const char* kHashCommit = "7903c45 for rho u, eee1e31 for rho";
constexpr std::array<std::uint64_t, 16> kM0Hashes = {
    0x1e5e9be954c3a7beull, 0x4d33ca3852b6f404ull, 0xe9365f956db1f5f7ull, 0x028e38e3d2f1a4d1ull,
    0xf5af631278482dd0ull, 0xbd57211a5282cf92ull, 0xb214995a65445fedull, 0x50365789063861dbull,
    0xf4a40d190e60ce2cull, 0x3d260018464e66daull, 0x3958c4487c2f5e11ull, 0xf06c0a8f104bffbull,
    0xbb945dfc0a0bd32ull, 0xcb48b89b17e5105cull, 0x13f2fd0e364502bbull, 0xf93318d91dad8519ull,
};

ModelConfig six_config(Elem storage, WallMode wall, const std::vector<std::string>& outputs, bool force) {
    ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt"};
    if (force) cfg.modules.push_back("force.uniform");
    cfg.modules.push_back("output.fields");
    cfg.storage["f"] = storage;
    cfg.wall = wall;
    cfg.flavours = {Flavour::lean, Flavour::writing};
    cfg.block = BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = outputs;
    cfg.params["omega"] = ParamValue{{1.7}, false};
    return cfg;
}

}

TEST_CASE("the six core modules: every configuration assembles to the same text as before the access checks") {
    INFO("hashes recorded at commit " << kHashCommit);
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    std::size_t i = 0;
    for (const Elem storage : {Elem::f32, Elem::f16s})
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit})
            for (const std::vector<std::string>& outputs : {std::vector<std::string>{"rho", "u"}, std::vector<std::string>{"rho"}})
                for (const bool force : {true, false}) {
                    INFO("configuration index " << i);
                    const ProgramSource ps = assemble(reg, six_config(storage, wall, outputs, force));
                    CHECK(!ps.text.empty());
                    REQUIRE(i < kM0Hashes.size());
                    CHECK(turbolbm_test::has_view_outgoing(ps.text));
                    CHECK(fnv1a64(turbolbm_test::before_service_kernels(ps.text)) == kM0Hashes[i]);
                    CHECK((ps.text.find("/* ==== kernel prepare_f ==== */") != std::string::npos) == force);
                    ++i;
                }
    CHECK(i == kM0Hashes.size());
}

namespace {

std::size_t after_close(const std::string& t, std::size_t open) {
    int depth = 0;
    for (std::size_t i = open; i < t.size(); ++i) {
        if (t[i] == '(') ++depth;
        if (t[i] == ')' && --depth == 0) return i + 1;
    }
    return std::string::npos;
}

struct KernelParts { std::string params, body; };
KernelParts kernel_parts(const std::string& text, const std::string& name) {
    const std::string key = "KERNEL void " + name + "(";
    const std::size_t b = text.find(key);
    REQUIRE(b != std::string::npos);
    const std::size_t open = b + key.size() - 1;
    const std::size_t close = after_close(text, open);
    REQUIRE(close != std::string::npos);
    const std::size_t e = std::min(text.find("KERNEL void ", close), text.find("static inline ", close));
    return {text.substr(open, close - open), text.substr(close, e == std::string::npos ? std::string::npos : e - close)};
}

std::vector<std::string> param_names(const std::string& params) {
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    const auto is_id = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; };
    const auto flush = [&] {
        std::size_t e = cur.size();
        while (e > 0 && !is_id(cur[e - 1])) --e;
        std::size_t b = e;
        while (b > 0 && is_id(cur[b - 1])) --b;
        if (e > b) out.push_back(cur.substr(b, e - b));
        cur.clear();
    };
    for (std::size_t i = 1; i + 1 < params.size(); ++i) {
        const char c = params[i];
        if (c == '(') ++depth;
        if (c == ')') --depth;
        if (c == ',' && depth == 0) flush();
        else cur += c;
    }
    if (!cur.empty()) flush();
    return out;
}

}

TEST_CASE("derived outputs {rho}: no argument and no accessor for u in the fused kernels, init still reads u") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    for (const Elem storage : {Elem::f32, Elem::f16s})
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit})
            for (const bool force : {true, false}) {
                INFO("storage " << (storage == Elem::f32 ? "f32" : "f16s") << ", wall " << (wall == WallMode::one_step ? "one_step" : "implicit") << ", force " << force);
                const ProgramSource ps = assemble(reg, six_config(storage, wall, {"rho"}, force));
                const auto has = [](const std::string& t, const std::string& n) { return t.find(n) != std::string::npos; };
                int fused = 0;
                for (const KernelInfo& k : ps.kernels) {
                    if (k.role != KernelRole::fused) continue;
                    ++fused;
                    for (const KernelArg& a : k.args) CHECK_FALSE((a.src.kind == ArgSource::Kind::field && a.src.name == "u"));
                    const KernelParts kp = kernel_parts(ps.text, k.name);
                    CHECK_FALSE(has(kp.params, "fld_u"));
                    CHECK_FALSE(has(kp.body, "fld_u"));
                    CHECK_FALSE(has(kp.body, "FIELD_WRITE_C(u"));
                }
                CHECK(fused == 2);
                CHECK_FALSE(has(ps.text, "#define FW_u("));
                CHECK_FALSE(has(ps.text, "#define FWC_u("));
                bool init_reads_u = false;
                for (const KernelInfo& k : ps.kernels)
                    if (k.name == "init_f")
                        for (const KernelArg& a : k.args) init_reads_u = init_reads_u || (a.src.kind == ArgSource::Kind::field && a.src.name == "u");
                CHECK(init_reads_u);
                CHECK(has(kernel_parts(ps.text, "init_f").params, "fld_u"));
            }
}

TEST_CASE("the arguments in the kernel text are those of KernelInfo, in order, in every configuration of the hash test") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    std::size_t configurations = 0;
    for (const Elem storage : {Elem::f32, Elem::f16s})
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit})
            for (const std::vector<std::string>& outputs : {std::vector<std::string>{"rho", "u"}, std::vector<std::string>{"rho"}})
                for (const bool force : {true, false}) {
                    INFO("configuration index " << configurations);
                    const ProgramSource ps = assemble(reg, six_config(storage, wall, outputs, force));
                    REQUIRE_FALSE(ps.kernels.empty());
                    for (const KernelInfo& k : ps.kernels) {
                        CAPTURE(k.name);
                        std::vector<std::string> expected;
                        for (const KernelArg& a : k.args) expected.push_back(a.name);
                        CHECK(param_names(kernel_parts(ps.text, k.name).params) == expected);
                    }
                    ++configurations;
                }
    CHECK(configurations == 16);
}
