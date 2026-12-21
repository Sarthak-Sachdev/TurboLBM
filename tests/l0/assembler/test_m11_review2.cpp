#include <doctest/doctest.h>

#include <memory>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "fixture_m11.hpp"
#include "model/assembler/front_end.hpp"
#include "model/program/program.hpp"

using namespace turbolbm_test_m11;

namespace {

struct SixPlan {
    ModuleRegistry reg;
    ModelConfig cfg;
    std::unique_ptr<KernelFrontEnd> fe;
    AssemblerHooks hooks;
    ActiveSet active;
    ModelRegistry mreg;
    ProgramPlan plan;
    PlanExtra extra;

    static ModelConfig config(WallMode wall) {
        ModelConfig c;
        c.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
        c.storage["f"] = Elem::f32;
        c.wall = wall;
        c.flavours = {Flavour::lean, Flavour::writing};
        c.block = BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
        c.derived_outputs = {"rho", "u"};
        c.params["omega"] = ParamValue{{1.7}, false};
        return c;
    }
    static ModuleRegistry load() {
        ModuleRegistry r;
        r.load_tree(turbolbm_m08::modules_root());
        return r;
    }
    explicit SixPlan(WallMode wall)
        : reg(load()), cfg(config(wall)), fe(make_front_end(cfg)), hooks(production_hooks(*fe)),
          active(resolve(reg, cfg.modules)), mreg(build_registry(active, cfg)), plan{cfg, active, mreg, {}, {}} {
        build_plan(reg, hooks, plan, extra);
        order_fragments(reg, plan, extra);
        fill_usage(plan, extra);
    }
    SixPlan(const SixPlan&) = delete;
    SixPlan& operator=(const SixPlan&) = delete;
};

const PassAccess* find_pass(const std::vector<PassAccess>& v, const std::string& name) {
    for (const PassAccess& p : v)
        if (p.name == name) return &p;
    return nullptr;
}

bool reads_at_lattice(const PassAccess& p, const std::string& field, const std::string& part) {
    for (const FieldUse& u : p.uses)
        if (!u.write && u.field == field && u.part == part && u.where.neighbours && u.where.offsets.size() == 18u) return true;
    return false;
}

Module wide_module() {
    Module m = make_module("m11.wide");
    for (int i = 0; i < 17; ++i) {
        BitGroupDecl g;
        g.name = "w" + std::to_string(i);
        g.width = 1;
        g.values = {"off", "on"};
        g.pos = SrcPos{"modules/m11.wide/module.toml", 3u + static_cast<std::uint32_t>(i)};
        m.celltypes.push_back(g);
    }
    return m;
}

std::string all_of(int n) {
    std::string s;
    for (int i = 0; i < n; ++i) s += (i == 0 ? "" : " & ") + std::string("w") + std::to_string(i);
    return s;
}

}

TEST_CASE("pass_accesses of the six core modules, one_step") {
    SixPlan sp(WallMode::one_step);
    const auto v = pass_accesses(sp.reg, sp.plan, sp.extra);
    const PassAccess* fused = find_pass(v, "main");
    const PassAccess* tag = find_pass(v, "wall_adjacent_tag");
    const PassAccess* init = find_pass(v, "init");
    REQUIRE(fused != nullptr);
    REQUIRE(tag != nullptr);
    REQUIRE(init != nullptr);
    CHECK(fused->fused);
    CHECK_FALSE(tag->fused);
    CHECK(reads_at_lattice(*fused, "celltype", "kind"));
    CHECK(reads_at_lattice(*tag, "celltype", "kind"));
    CHECK(reads_at_lattice(*init, "celltype", "kind"));
    CHECK(reads_at_lattice(*init, "rho", ""));
    CHECK(reads_at_lattice(*init, "u", ""));
}

TEST_CASE("pass_accesses of the six core modules, implicit") {
    SixPlan sp(WallMode::implicit);
    const auto v = pass_accesses(sp.reg, sp.plan, sp.extra);
    const PassAccess* fused = find_pass(v, "main");
    const PassAccess* tag = find_pass(v, "wall_adjacent_tag");
    const PassAccess* init = find_pass(v, "init");
    REQUIRE(fused != nullptr);
    REQUIRE(tag != nullptr);
    REQUIRE(init != nullptr);
    CHECK_FALSE(reads_at_lattice(*fused, "celltype", "kind"));
    CHECK(reads_at_lattice(*tag, "celltype", "kind"));
    CHECK(reads_at_lattice(*init, "celltype", "kind"));
    CHECK(reads_at_lattice(*init, "rho", ""));
    CHECK(reads_at_lattice(*init, "u", ""));
}

TEST_CASE("pass_accesses: the tag pass writes the tag, never the kind") {
    SixPlan sp(WallMode::one_step);
    const auto v = pass_accesses(sp.reg, sp.plan, sp.extra);
    const PassAccess* tag = find_pass(v, "wall_adjacent_tag");
    REQUIRE(tag != nullptr);
    for (const FieldUse& u : tag->uses)
        if (u.write && u.field == "celltype") CHECK(u.part != "kind");
}

TEST_CASE("S0-5 overlap: more than 65536 combinations is undecided") {
    M11World w;
    w.add_enabled(wide_module());
    const ModelRegistry mr = w.model_registry();
    const ClassScope scope{w.reg, mr.celltypes, mr.kinds};
    const auto parse = [&](const std::string& s) { return parse_class(s, scope, "m11.base", SrcPos{"modules/m11.base/module.toml", 7}); };
    SUBCASE("17 groups named: 131072 combinations") {
        const auto r = overlap(parse(all_of(17)), parse("all"), mr.celltypes);
        REQUIRE(r.has_value());
        CHECK(*r == "undecided");
        const auto r2 = overlap(parse(all_of(17)), parse("!w0"), mr.celltypes);
        REQUIRE(r2.has_value());
        CHECK(*r2 == "undecided");
    }
    SUBCASE("16 groups named: 65536 combinations are decided") {
        CHECK_FALSE(overlap(parse(all_of(16)), parse("!w0"), mr.celltypes).has_value());
        const auto r = overlap(parse(all_of(16)), parse("all"), mr.celltypes);
        REQUIRE(r.has_value());
        CHECK(*r != "undecided");
    }
}

TEST_CASE("an undecided overlap of two writers counts as overlapping") {
    const auto two_writers = [](const std::string& class_a) {
        M11World w;
        w.add_enabled(wide_module());
        Module a = pass_module("own.a");
        add_pass(a, "p", "cells(" + class_a + ")", {}, {"T"});
        Module b = pass_module("own.b");
        add_pass(b, "p", "cells(!w0)", {}, {"T"});
        w.add_enabled(std::move(a));
        w.add_enabled(std::move(b));
        (void)w.run();
    };
    SUBCASE("17 groups: undecided, rejected although the classes are disjoint") {
        const auto e = expect_assembly_error([&] { two_writers(all_of(17)); });
        check_error(e, ErrorCode::E_TWO_WRITERS, "own.b");
    }
    SUBCASE("16 groups: decided disjoint, accepted") { CHECK_NOTHROW(two_writers(all_of(16))); }
}

TEST_CASE("an undecided overlap of a read class counts as overlapping") {
    const auto race = [](const std::string& read_class) {
        M11World w;
        w.add_enabled(wide_module());
        Module p = pass_module("race.p");
        add_pass(p, "p", "cells(!w0)", {"T"}, {"T"});
        add_use(p, "T", "lattice(f)", {read_class});
        w.add_enabled(std::move(p));
        (void)w.run();
    };
    SUBCASE("17 groups: undecided, a race") {
        const auto e = expect_assembly_error([&] { race(all_of(17)); });
        check_error(e, ErrorCode::E_RACE, "race.p");
    }
    SUBCASE("16 groups: decided disjoint, accepted") { CHECK_NOTHROW(race(all_of(16))); }
}

TEST_CASE("the other lattices assemble under the new checks") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    struct Case { const char* lattice; std::array<std::uint32_t, 3> block; };
    for (const Case& c : {Case{"lattice.d2q9", {8, 6, 1}}, Case{"lattice.d3q15", {8, 6, 4}}, Case{"lattice.d3q27", {8, 6, 4}}})
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
            INFO(c.lattice << (wall == WallMode::one_step ? " one_step" : " implicit"));
            ModelConfig cfg;
            cfg.modules = {c.lattice, "streaming.inplace", "boundary.wall", "collision.srt"};
            cfg.storage["f"] = Elem::f32;
            cfg.wall = wall;
            cfg.flavours = {Flavour::lean};
            cfg.block = BlockGeometry{{c.block[0], c.block[1], c.block[2]}, {false, false, false}, 0};
            cfg.params["omega"] = ParamValue{{1.7}, false};
            try {
                const ProgramSource ps = assemble(reg, cfg);
                CHECK(!ps.text.empty());
            } catch (const turbolbm::Error& e) {
                FAIL("rejected: " << e.what());
            }
        }
}
