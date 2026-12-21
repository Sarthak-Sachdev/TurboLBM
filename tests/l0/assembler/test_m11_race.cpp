#include <doctest/doctest.h>

#include <map>
#include <string>
#include <vector>

#include "fixture_m11.hpp"

using namespace turbolbm_test_m11;

namespace {

void run_t_race(const std::map<std::string, ClassUse>& t_classes, const std::vector<std::string>& read_classes) {
    M11World w(t_classes);
    w.add_enabled(obs_module("race.w", "w.clh", "FIELD_WRITE(T, n, f.rho);\n", {"f.rho"}, {"T"}));
    Module r = obs_module("race.r", "r.clh", "const float t = FIELD_READ(T, m);\n", {"T"}, {});
    add_use(r, "T", "faces", read_classes);
    w.add_enabled(std::move(r));
    (void)w.run();
}

AssemblyError race_t(const std::map<std::string, ClassUse>& t_classes, const std::vector<std::string>& read_classes) {
    const auto e = expect_assembly_error([&] { run_t_race(t_classes, read_classes); });
    check_error(e, ErrorCode::E_RACE, "race.r");
    CHECK(e.requirement() == "ARCH-32");
    return e;
}

Module t_pass_module(const std::string& domain, const std::vector<std::string>& classes, bool order_independent = false) {
    Module p = pass_module("race.p");
    add_pass(p, "p", domain, {"T"}, {"T"}, {}, {}, order_independent);
    add_use(p, "T", "lattice(f)", classes);
    return p;
}

}

TEST_CASE("fused read of a written field") {
    SUBCASE("output.fields writes rho in stage 8, a fragment reads rho at faces") {
        M11World w;
        w.enable("output.fields");
        Module r = obs_module("race.rd", "rd.clh", "const float v = FIELD_READ(rho, m);\n", {"rho"}, {});
        add_use(r, "rho", "faces");
        w.add_enabled(std::move(r));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_RACE, "race.rd");
        CHECK(e.requirement() == "ARCH-32");
        CHECK(contains(e.what(), "main"));
        CHECK(contains(e.what(), "modules/output.fields/module.toml:12"));
        CHECK((contains(e.what(), "modules/race.rd/module.toml:100") || contains(e.what(), "modules/race.rd/module.toml:11")));
        CHECK_FALSE(witness_of(e.what()).empty());
        CHECK(w.front.check_calls == 0);
    }
    SUBCASE("the later module is named: the reader enabled first") {
        M11World w;
        Module r = obs_module("race.rd", "rd.clh", "const float v = FIELD_READ(rho, m);\n", {"rho"}, {});
        add_use(r, "rho", "faces");
        w.add_enabled_first(std::move(r));
        w.enable("output.fields");
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_RACE, "output.fields");
        CHECK(contains(e.what(), "modules/race.rd/module.toml"));
        CHECK(contains(e.what(), "modules/output.fields/module.toml:12"));
    }
    SUBCASE("an own read of the written field is not a race") {
        M11World w;
        w.enable("output.fields");
        w.add_enabled(obs_module("race.rd", "rd.clh", "const float v = FIELD_READ(rho, n);\n", {"rho"}, {}));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("a neighbour read of a field the pass does not write is allowed") {
        M11World w;
        w.enable("output.fields");
        Module r = obs_module("race.rd", "rd.clh", "const float v = FIELD_READ(T, m);\n", {"T"}, {});
        add_use(r, "T", "faces");
        w.add_enabled(std::move(r));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("parts: component 0 read at faces, component 1 written") {
        M11World w;
        w.add_enabled(obs_module("race.w", "w.clh", "FIELD_WRITE_C(T2, n, 1, 0.0f);\n", {}, {"T2:1"}));
        Module r = obs_module("race.r", "r.clh", "const float v = FIELD_READ_C(T2, m, 0);\n", {"T2:0"}, {});
        add_use(r, "T2", "faces", {}, {}, "0");
        w.add_enabled(std::move(r));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("parts: the same component, or the whole field, is a race") {
        {
            M11World w;
            w.add_enabled(obs_module("race.w", "w.clh", "FIELD_WRITE_C(T2, n, 1, 0.0f);\n", {}, {"T2:1"}));
            Module r = obs_module("race.r", "r.clh", "const float v = FIELD_READ_C(T2, m, 1);\n", {"T2:1"}, {});
            add_use(r, "T2", "faces", {}, {}, "1");
            w.add_enabled(std::move(r));
            const auto e = expect_assembly_error([&] { w.run(); });
            check_error(e, ErrorCode::E_RACE, "race.r");
        }
        {
            M11World w;
            w.add_enabled(obs_module("race.w", "w.clh", "FIELD_WRITE_C(T2, n, 1, 0.0f);\n", {}, {"T2:1"}));
            Module r = obs_module("race.r", "r.clh", "const float v = FIELD_READ(T2, m);\n", {"T2"}, {});
            add_use(r, "T2", "faces");
            w.add_enabled(std::move(r));
            const auto e = expect_assembly_error([&] { w.run(); });
            check_error(e, ErrorCode::E_RACE, "race.r");
        }
    }
}

TEST_CASE("classes in a race check") {
    const std::map<std::string, ClassUse> wall_input = {{"kind:wall", ClassUse::input}};
    SUBCASE("T is an input in kind:wall: a read there is allowed") {
        CHECK_NOTHROW(run_t_race(wall_input, {"kind:wall"}));
    }
    SUBCASE("a read in kind:fluid, where T is written") {
        const auto e = race_t(wall_input, {"kind:fluid"});
        CHECK(witness_of(e.what()) == "kind:fluid");
    }
    SUBCASE("a read in !kind:fluid") {
        const auto e = race_t(wall_input, {"!kind:fluid"});
        CHECK(witness_of(e.what()) == "kind:equilibrium");
    }
    SUBCASE("T an input in kind:equilibrium: a read in !kind:fluid is allowed") {
        CHECK_NOTHROW(run_t_race({{"kind:equilibrium", ClassUse::input}}, {"!kind:fluid"}));
    }
    SUBCASE("no input class: a read in kind:wall is allowed anyway (the pass does not write there)") {
        CHECK_NOTHROW(run_t_race({}, {"kind:wall"}));
    }
    SUBCASE("no class given: a read in all cells") {
        const auto e = race_t(wall_input, {});
        CHECK_FALSE(witness_of(e.what()).empty());
    }
    SUBCASE("classes of one entry are a union") {
        race_t(wall_input, {"kind:wall", "kind:fluid"});
    }
    SUBCASE("a class that does not parse") {
        const auto e = expect_assembly_error([&] { run_t_race(wall_input, {"fluid"}); });
        check_error(e, ErrorCode::E_CLASS, "race.r");
        CHECK(contains(e.what(), "kind:fluid"));
    }
}

TEST_CASE("pass") {
    SUBCASE("a pass writes T in cells(kind:fluid) and reads it at lattice(f) in kind:wall") {
        M11World w;
        w.add_enabled(t_pass_module("cells(kind:fluid)", {"kind:wall"}));
        CHECK_NOTHROW(w.run());
        CHECK(w.front.check_calls == 1);
    }
    SUBCASE("without classes the read covers the written cells") {
        M11World w;
        w.add_enabled(t_pass_module("cells(kind:fluid)", {}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_RACE, "race.p");
        CHECK(witness_of(e.what()) == "kind:fluid");
        CHECK(contains(e.what(), "modules/race.p/module.toml:"));
        CHECK(w.front.check_calls == 0);
    }
    SUBCASE("order_independent lifts the rule") {
        M11World w;
        w.add_enabled(t_pass_module("cells(kind:fluid)", {}, true));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("a read in the written class") {
        M11World w;
        w.add_enabled(t_pass_module("cells(kind:fluid)", {"kind:fluid"}));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_RACE, "race.p");
    }
    SUBCASE("an own read of the written field is not a race") {
        M11World w;
        Module p = pass_module("race.p");
        add_pass(p, "p", "cells(kind:fluid)", {"T"}, {"T"});
        w.add_enabled(std::move(p));
        CHECK_NOTHROW(w.run());
    }
}

TEST_CASE("bit groups") {
    const auto tag_module = [](const std::string& read, const std::string& part) {
        Module p = pass_module("race.tag");
        add_pass(p, "tag", "cells", {read}, {"celltype:mark"});
        add_use(p, "celltype", "full", {}, {}, part);
        return p;
    };
    SUBCASE("writes celltype:mark, reads celltype:kind at full: distinct groups") {
        M11World w;
        w.add_enabled(tag_module("celltype:kind", "kind"));
        CHECK_NOTHROW(w.run());
    }
    SUBCASE("reads celltype:mark at full") {
        M11World w;
        w.add_enabled(tag_module("celltype:mark", "mark"));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_RACE, "race.tag");
    }
    SUBCASE("reads the whole celltype at full") {
        M11World w;
        w.add_enabled(tag_module("celltype", ""));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_RACE, "race.tag");
    }
}

TEST_CASE("class not stable") {
    const auto module = [](bool write_mark) {
        Module p = pass_module("race.m");
        add_pass(p, "p", "cells(mark:none)", {"T"}, write_mark ? std::vector<std::string>{"T", "celltype:mark"} : std::vector<std::string>{"T"});
        add_use(p, "T", "faces", {"mark:up"});
        return p;
    };
    SUBCASE("the pass writes mark and the read names mark") {
        M11World w;
        w.add_enabled(module(true));
        const auto e = expect_assembly_error([&] { w.run(); });
        check_error(e, ErrorCode::E_RACE, "race.m");
        CHECK(contains(e.what(), "mark"));
        CHECK(w.front.check_calls == 0);
    }
    SUBCASE("without the write of mark the classes are disjoint") {
        M11World w;
        w.add_enabled(module(false));
        CHECK_NOTHROW(w.run());
    }
}
