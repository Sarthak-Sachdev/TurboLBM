#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "fixture_m11.hpp"

using namespace turbolbm_test_m11;

namespace {

void run_obs(const std::string& text, std::vector<std::string> reads, std::vector<std::string> writes) {
    M11World w;
    w.add_enabled(obs_module("rv.m", "t.clh", text, std::move(reads), std::move(writes)));
    (void)w.run();
}

AssemblyError obs_error(const std::string& text, std::vector<std::string> reads, std::vector<std::string> writes) {
    M11World w;
    w.add_enabled(obs_module("rv.m", "t.clh", text, std::move(reads), std::move(writes)));
    const auto e = expect_assembly_error([&] { w.run(); });
    CHECK(w.front.check_calls == 0);
    return e;
}

}

TEST_CASE("names that only contain a reserved name are not occurrences") {
    SUBCASE("P.omega2 beside a declared P.omega: P.omega is unused") {
        const auto e = obs_error("const float a = P.omega2;\n", {"P.omega", "P.omega2"}, {});
        check_error(e, ErrorCode::E_ACCESS_UNUSED, "rv.m");
        CHECK(contains(e.what(), "P.omega"));
        CHECK_FALSE(contains(e.what(), "P.omega2"));
    }
    SUBCASE("the twin: both occur") {
        CHECK_NOTHROW(run_obs("const float a = P.omega2 + P.omega;\n", {"P.omega", "P.omega2"}, {}));
    }
    SUBCASE("my_f.rho, xF, celltype_copy declare nothing") {
        CHECK_NOTHROW(run_obs("const float a = my_f.rho + xF[0] + celltype_copy;\nmy_f.rho = 1.0f;\nxF = 2;\n", {}, {}));
    }
    SUBCASE("the twin: the real forms are occurrences") {
        const auto e = obs_error("const float a = f.rho;\n", {}, {});
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "rv.m");
    }
}

TEST_CASE("the line of an error after a comment") {
    SUBCASE("a /* */ comment over several lines") {
        const auto e = obs_error("/* a\n   b\n   c */\nconst float r = f.rho;\n", {}, {});
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "rv.m");
        check_text_pos(e, "t.clh", 4);
    }
    SUBCASE("a // comment continued by a backslash") {
        const auto e = obs_error("// comment \\\n   continued f.u\nconst float r = f.rho;\n", {}, {});
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "rv.m");
        check_text_pos(e, "t.clh", 3);
        CHECK(contains(e.what(), "f.rho"));
    }
    SUBCASE("the continued comment hides f.u") {
        CHECK_NOTHROW(run_obs("// comment \\\n   continued f.u\nconst float r = f.rho;\n", {"f.rho"}, {}));
    }
    SUBCASE("a string with a comment marker does not start a comment") {
        const auto e = obs_error("const char* s = \"//\";\nconst float r = f.rho;\n", {}, {});
        check_text_pos(e, "t.clh", 2);
    }
}

TEST_CASE("a write through nested indices") {
    SUBCASE("f.pop[a[b[1]]]++ is a write") {
        const auto e = obs_error("f.pop[a[b[1]]]++;\n", {"f.pop"}, {});
        check_error(e, ErrorCode::E_ACCESS_READONLY, "rv.m");
        check_text_pos(e, "t.clh", 1);
    }
    SUBCASE("the twin: a read of the same shape") {
        CHECK_NOTHROW(run_obs("const float v = f.pop[a[b[1]]] + 1.0f;\n", {"f.pop"}, {}));
    }
    SUBCASE("declared under writes (stage 3): accepted") {
        M11World w;
        w.add_enabled(frag_module("rv.w", Stage::incoming, "f", "w.clh", "f.pop[a[b[1]]]++;\n", {}, {"f.pop"}));
        CHECK_NOTHROW(w.run());
    }
}

TEST_CASE("operands in parentheses") {
    SUBCASE("(f.rho) = 1.0f is a write") {
        const auto e = obs_error("(f.rho) = 1.0f;\n", {"f.rho"}, {});
        check_error(e, ErrorCode::E_ACCESS_READONLY, "rv.m");
        check_text_pos(e, "t.clh", 1);
    }
    SUBCASE("((f.rho))++ is a write") {
        const auto e = obs_error("((f.rho))++;\n", {"f.rho"}, {});
        check_error(e, ErrorCode::E_ACCESS_READONLY, "rv.m");
    }
    SUBCASE("&(f.rho) is a form violation") {
        const auto e = obs_error("const float* p = &(f.rho);\n", {"f.rho"}, {});
        check_error(e, ErrorCode::E_ACCESS_FORM, "rv.m");
        check_text_pos(e, "t.clh", 1);
    }
    SUBCASE("twins: a parenthesised read, a comparison, a parenthesised write declared under writes") {
        CHECK_NOTHROW(run_obs("const float v = (f.rho) * 2.0f;\nif ((f.rho) == 1.0f) {}\nconst float w = ((f.rho));\n", {"f.rho"}, {}));
        M11World w;
        w.add_enabled(frag_module("rv.w", Stage::incoming, "f", "w.clh", "(f.rho_w) = 1.0f;\n((f.rho_w))++;\n", {}, {"f.rho_w"}));
        CHECK_NOTHROW(w.run());
    }
}

TEST_CASE("preprocessor lines") {
    const auto directive = [](const std::string& text, std::uint32_t line, const std::string& needle, std::vector<std::string> reads = {}) {
        const auto e = obs_error(text, std::move(reads), {});
        check_error(e, ErrorCode::E_ACCESS_FORM, "rv.m");
        check_text_pos(e, "t.clh", line);
        CHECK(e.requirement() == "ARCH-42");
        CHECK(contains(e.what(), needle));
    };
    SUBCASE("#define R f.rho names the directive line") { directive("float a = 0.0f;\n#define R f.rho\n", 2, "#define R f.rho", {"f.rho"}); }
    SUBCASE("an indented directive and a continuation line") { directive("float a = 0.0f;\n   #define R \\\n   f.rho\n", 2, "#define"); }
    SUBCASE("a function-like macro that hides a write") {
        directive("#define SET(a, v) a = v\nSET(f.rho, 1.0f);\n", 1, "#define SET", {"f.rho"});
    }
    SUBCASE("#define N 3 is a macro too") {
        directive("float a = 0.0f;\n#define N 3\nconst float r = f.rho * N;\n", 2, "#define N 3", {"f.rho"});
    }
    SUBCASE("#undef") { directive("float a = 0.0f;\n#undef N\n", 2, "#undef"); }
    SUBCASE("#include") { directive("float a = 0.0f;\n#include \"x.clh\"\n", 2, "#include"); }
    SUBCASE("#pragma") { directive("float a = 0.0f;\n#pragma unroll\nconst float r = f.rho;\n", 2, "#pragma", {"f.rho"}); }
    SUBCASE("conditionals around a read are accepted and both branches are lexed") {
        CHECK_NOTHROW(run_obs("#ifdef X\nconst float r = f.rho;\n#else\nconst float r = 1.0f;\n#endif\n", {"f.rho"}, {}));
        CHECK_NOTHROW(run_obs("#ifndef X\nconst float r = 1.0f;\n#else\nconst float r = f.rho;\n#endif\n", {"f.rho"}, {}));
        CHECK_NOTHROW(run_obs("#if 1\nconst float r = f.rho;\n#elif 0\nconst float r = 2.0f;\n#endif\n", {"f.rho"}, {}));
    }
    SUBCASE("a read in a branch that is not declared is undeclared") {
        const auto e = obs_error("#ifdef X\nconst float r = f.rho;\n#endif\n", {}, {});
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "rv.m");
        check_text_pos(e, "t.clh", 2);
    }
    SUBCASE("a declared read that occurs only in the other branch is used") {
        CHECK_NOTHROW(run_obs("#ifdef X\nconst float r = 1.0f;\n#else\nconst float r = f.rho;\n#endif\n", {"f.rho"}, {}));
    }
    SUBCASE("#if with a reserved form on its line") { directive("#if f.rho > 0\nconst float r = 1.0f;\n#endif\n", 1, "#if", {"f.rho"}); }
}

TEST_CASE("the address through a cast") {
    SUBCASE("(float*)&f.rho") {
        const auto e = obs_error("float* p = (float*)&f.rho;\n", {"f.rho"}, {});
        check_error(e, ErrorCode::E_ACCESS_FORM, "rv.m");
        check_text_pos(e, "t.clh", 1);
    }
    SUBCASE("(const float *)&(f.rho)") {
        const auto e = obs_error("const float* p = (const float *)&(f.rho);\n", {"f.rho"}, {});
        check_error(e, ErrorCode::E_ACCESS_FORM, "rv.m");
    }
    SUBCASE("twin: a = (b) & f.rho is a binary & and a read") {
        CHECK_NOTHROW(run_obs("int a = 0;\nint b = 1;\na = (b) & f.rho;\n", {"f.rho"}, {}));
    }
}

TEST_CASE("[[uses]] by with a [when] suffix") {
    const auto build = [](bool b_reads, const std::vector<std::string>& by) {
        Module m = make_module("gen.w");
        m.generator = "m11_gen";
        const auto add = [&](const std::string& when, bool reads) {
            FragSpec s;
            s.stage = Stage::observe;
            s.set = "f";
            s.when = when;
            if (reads) s.reads = {"T"};
            FragmentDecl& d = add_frag(m, s);
            d.id = "gen.w/observe.f[" + when + "]";
        };
        add("force:f", true);
        add("velocity:f", b_reads);
        add_use(m, "T", "faces", {}, by);
        return m;
    };
    const StubGen gen("m11_gen", "");
    const auto run = [&](Module m) {
        M11World w;
        w.add_enabled(std::move(m));
        (void)run_with_generator(w, gen);
    };
    const auto rejected = [&](Module m, ErrorCode code) {
        M11World w;
        w.add_enabled(std::move(m));
        const auto e = expect_assembly_error([&] { (void)run_with_generator(w, gen); });
        check_error(e, code, "gen.w");
        check_manifest_pos(e, "gen.w", 100);
    };
    SUBCASE("by = [m/x[a]] binds only that variant") {
        CHECK_NOTHROW(run(build(false, {"gen.w/observe.f[force:f]"})));
        rejected(build(false, {"gen.w/observe.f[velocity:f]"}), ErrorCode::E_ACCESS_UNDECLARED);
    }
    SUBCASE("by = [m/x] binds every variant") {
        CHECK_NOTHROW(run(build(true, {"gen.w/observe.f"})));
        rejected(build(false, {"gen.w/observe.f"}), ErrorCode::E_ACCESS_UNDECLARED);
    }
    SUBCASE("an unknown [when] is E_UNKNOWN_NAME") {
        rejected(build(true, {"gen.w/observe.f[nosuch:x]"}), ErrorCode::E_UNKNOWN_NAME);
    }
}

TEST_CASE("the component argument of FIELD_READ_C") {
    const std::string lit = "const float v = FIELD_READ_C(T2, n, 1u);\n";
    const std::string var = "const int k = 1;\nconst float v = FIELD_READ_C(T2, n, k);\n";
    SUBCASE("1u is the component 1") {
        CHECK_NOTHROW(run_obs(lit, {"T2:1"}, {}));
        CHECK_NOTHROW(run_obs("const float v = FIELD_READ_C(T2, n, 1U);\n", {"T2:1"}, {}));
        const auto e = obs_error(lit, {"T2:0"}, {});
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "rv.m");
    }
    SUBCASE("a variable component reads the whole field") {
        const auto e = obs_error(var, {"T2:1"}, {});
        check_error(e, ErrorCode::E_ACCESS_UNDECLARED, "rv.m");
        check_text_pos(e, "t.clh", 2);
        CHECK_NOTHROW(run_obs(var, {"T2"}, {}));
    }
    SUBCASE("a decimal literal without suffix") { CHECK_NOTHROW(run_obs("const float v = FIELD_READ_C(T2, n, 2);\n", {"T2:2"}, {})); }
}

TEST_CASE("postfix ++ ends an operand") {
    SUBCASE("a = x++ & f.rho is a binary &") {
        CHECK_NOTHROW(run_obs("int x = 0;\nint a = 0;\na = x++ & f.rho;\n", {"f.rho"}, {}));
        CHECK_NOTHROW(run_obs("int x = 0;\nint a = 0;\na = x-- & f.rho;\n", {"f.rho"}, {}));
    }
    SUBCASE("the read is a read: declared under reads, no READONLY") {
        CHECK_NOTHROW(run_obs("int x = 0;\nint a = 0;\na = x++ & f.rho;\n", {"f.rho"}, {}));
    }
    SUBCASE("rejected twins: an & after a comma or an operator is an address") {
        const auto e = obs_error("foo(x, &f.rho);\n", {"f.rho"}, {});
        check_error(e, ErrorCode::E_ACCESS_FORM, "rv.m");
        const auto e2 = obs_error("int a = 0;\na = x + &f.rho;\n", {"f.rho"}, {});
        check_error(e2, ErrorCode::E_ACCESS_FORM, "rv.m");
    }
}

TEST_CASE("passes ordered both ways count as unordered") {
    const auto writer = [](const std::string& name, std::vector<std::string> after) {
        Module m = pass_module(name);
        add_pass(m, "p", "cells", {}, {"T"}, std::move(after));
        return m;
    };
    SUBCASE("a and b name each other in after") {
        M11World w;
        w.add_enabled(writer("own.a", {"own.b"}));
        w.add_enabled(writer("own.b", {"own.a"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.b");
    }
    SUBCASE("the twin: one direction only") {
        M11World w;
        w.add_enabled(writer("own.a", {}));
        w.add_enabled(writer("own.b", {"own.a"}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("a cycle through a third pass") {
        M11World w;
        w.add_enabled(writer("own.a", {"own.c"}));
        Module c = pass_module("own.c");
        add_pass(c, "p", "cells", {}, {"T2:0"}, {"own.b"});
        w.add_enabled(std::move(c));
        w.add_enabled(writer("own.b", {"own.a"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.b");
    }
}
