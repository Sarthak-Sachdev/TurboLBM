#include <doctest/doctest.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "fixture_m11.hpp"

using namespace turbolbm_test_m11;

namespace {

const SrcPos kPos{"modules/m11.base/module.toml", 7};

struct Env {
    M11World w;
    ModelRegistry mr;
    ClassScope scope;
    Env() : mr(w.model_registry()), scope{w.reg, mr.celltypes, mr.kinds} {}
    Env(const Env&) = delete;
    Env& operator=(const Env&) = delete;

    CellClass parse(const std::string& s) const { return parse_class(s, scope, "m11.base", kPos); }
    std::uint32_t words() const { return 1u << mr.celltypes.bits_used(); }
    const BitGroup& group(const std::string& n) const { return *mr.celltypes.find(n); }
    bool kind_is(std::uint32_t word, const char* v) const { return (word & group("kind").mask()) == group("kind").code(v); }
    bool mark_is(std::uint32_t word, const char* v) const { return (word & group("mark").mask()) == group("mark").code(v); }
    bool tag(std::uint32_t word) const { return (word & group("wall_adjacent").mask()) != 0; }
    const SetKinds& kinds_f() const { return mr.kinds.at(0); }

    void check_all_words(const std::string& text, const std::function<bool(std::uint32_t)>& expected) const {
        INFO("class " << text);
        const CellClass c = parse(text);
        std::uint32_t hits = 0, bad = 0;
        for (std::uint32_t word = 0; word < words(); ++word) {
            const bool got = matches(c, mr.celltypes, word);
            if (got != expected(word)) ++bad;
            if (got) ++hits;
        }
        CHECK(bad == 0u);
        last_hits = hits;
    }
    mutable std::uint32_t last_hits = 0;
};

AssemblyError class_error(const Env& env, const std::string& text) {
    INFO("class " << text);
    const auto e = expect_assembly_error([&] { (void)env.parse(text); });
    CHECK((e.code() == ErrorCode::E_CLASS));
    CHECK(e.module() == "m11.base");
    CHECK(e.pos().file == kPos.file);
    CHECK(e.pos().line == kPos.line);
    CHECK(starts_with(e.what(), "[" + e.requirement() + "] m11.base ("));
    return e;
}

}

TEST_CASE("S0-5 classes: the cell-type word of the test world") {
    Env env;
    CHECK(env.mr.celltypes.find("phase2") == nullptr);
    CHECK(env.mr.celltypes.find("mark") != nullptr);
    CHECK(env.words() == 256u);
    REQUIRE(env.mr.kinds.size() == 1);
    CHECK(env.mr.kinds[0].set == "f");
}

TEST_CASE("S0-5 classes: matches over all words") {
    Env env;
    SUBCASE("group:value") {
        env.check_all_words("kind:fluid", [&](std::uint32_t x) { return env.kind_is(x, "fluid"); });
        CHECK(env.last_hits == env.words() / 8u);
        env.check_all_words("mark:up", [&](std::uint32_t x) { return env.mark_is(x, "up"); });
        CHECK(env.last_hits == env.words() / 4u);
    }
    SUBCASE("a bare group of width 1 holds when its bit is set") {
        env.check_all_words("wall_adjacent", [&](std::uint32_t x) { return env.tag(x); });
        CHECK(env.last_hits == env.words() / 2u);
    }
    SUBCASE("!, & and | with parentheses") {
        env.check_all_words("!kind:wall & (wall_adjacent | kind:equilibrium)",
                            [&](std::uint32_t x) { return !env.kind_is(x, "wall") && (env.tag(x) || env.kind_is(x, "equilibrium")); });
        env.check_all_words("!(kind:wall | kind:fluid)", [&](std::uint32_t x) { return !(env.kind_is(x, "wall") || env.kind_is(x, "fluid")); });
        env.check_all_words("!!kind:fluid", [&](std::uint32_t x) { return env.kind_is(x, "fluid"); });
    }
    SUBCASE("precedence: ! then & then |") {
        const auto expected = [&](std::uint32_t x) { return env.tag(x) || (env.kind_is(x, "fluid") && env.mark_is(x, "up")); };
        env.check_all_words("wall_adjacent | kind:fluid & mark:up", expected);
        env.check_all_words("wall_adjacent | (kind:fluid & mark:up)", expected);
        CHECK(to_text(env.parse("wall_adjacent | kind:fluid & mark:up")) == to_text(env.parse("wall_adjacent | (kind:fluid & mark:up)")));
        CHECK(to_text(env.parse("wall_adjacent | kind:fluid & mark:up")) != to_text(env.parse("(wall_adjacent | kind:fluid) & mark:up")));
        env.check_all_words("!kind:fluid & mark:up", [&](std::uint32_t x) { return !env.kind_is(x, "fluid") && env.mark_is(x, "up"); });
        CHECK(to_text(env.parse("!kind:fluid & mark:up")) == to_text(env.parse("(!kind:fluid) & mark:up")));
    }
    SUBCASE("blanks are ignored") {
        CHECK(to_text(env.parse("kind:fluid")) == to_text(env.parse("  kind : fluid ")));
        CHECK(to_text(env.parse("kind:fluid&mark:up")) == to_text(env.parse("kind:fluid & mark:up")));
    }
    SUBCASE("updated(f) and wall_like(f) are the predicates") {
        env.check_all_words("updated(f)", [&](std::uint32_t x) { return is_updated(env.kinds_f(), env.mr.celltypes, x); });
        CHECK(env.last_hits > 0u);
        CHECK(env.last_hits < env.words());
        env.check_all_words("wall_like(f)", [&](std::uint32_t x) { return is_wall_like(env.kinds_f(), env.mr.celltypes, x); });
        CHECK(env.last_hits > 0u);
        CHECK(env.last_hits < env.words());
        const std::uint32_t wall = env.group("kind").code("wall"), eq = env.group("kind").code("equilibrium");
        CHECK_FALSE(matches(env.parse("updated(f)"), env.mr.celltypes, wall));
        CHECK(matches(env.parse("wall_like(f)"), env.mr.celltypes, wall));
        CHECK(matches(env.parse("updated(f)"), env.mr.celltypes, eq));
        CHECK_FALSE(matches(env.parse("wall_like(f)"), env.mr.celltypes, eq));
    }
    SUBCASE("all") {
        env.check_all_words("all", [](std::uint32_t) { return true; });
        CHECK(env.last_hits == env.words());
    }
    SUBCASE("an atom of a registered module that is not enabled is false") {
        env.check_all_words("phase2:gas", [](std::uint32_t) { return false; });
        CHECK(env.last_hits == 0u);
        env.check_all_words("!phase2:gas", [](std::uint32_t) { return true; });
        CHECK(env.last_hits == env.words());
    }
}

TEST_CASE("S0-5 classes: errors") {
    Env env;
    SUBCASE("a value name without its group is not an atom") {
        const auto e = class_error(env, "fluid");
        CHECK(contains(e.what(), "kind:fluid"));
    }
    SUBCASE("none: the message lists every group:value spelling it could mean") {
        const auto e = class_error(env, "none");
        CHECK(contains(e.what(), "mark:none"));
        CHECK(contains(e.what(), "phase2:none"));
    }
    SUBCASE("an unknown value of a known group") { class_error(env, "kind:nosuch"); }
    SUBCASE("an unknown name") { class_error(env, "nosuch"); }
    SUBCASE("an unknown group") { class_error(env, "nosuch:fluid"); }
    SUBCASE("a missing value") { class_error(env, "kind:"); }
    SUBCASE("a bare group wider than one bit") { class_error(env, "kind"); }
    SUBCASE("an unbalanced parenthesis") { class_error(env, "(kind:wall"); }
    SUBCASE("a stray operator") {
        class_error(env, "kind:wall &");
        class_error(env, "| kind:wall");
    }
    SUBCASE("an empty class") { class_error(env, ""); }
    SUBCASE("a population set that does not exist") { class_error(env, "updated(g)"); }
    SUBCASE("wall_like of a set that does not exist") { class_error(env, "wall_like(g)"); }
}

TEST_CASE("S0-5 classes: overlap and witnesses") {
    Env env;
    const CellClass updated = env.parse("updated(f)");
    SUBCASE("updated(f) and !kind:fluid") {
        const auto w = overlap(updated, env.parse("!kind:fluid"), env.mr.celltypes);
        REQUIRE(w.has_value());
        CHECK(*w == "kind:equilibrium");
    }
    SUBCASE("the first hit in bit order, ascending") {
        const auto w = overlap(env.parse("kind:fluid"), env.parse("!kind:wall"), env.mr.celltypes);
        REQUIRE(w.has_value());
        CHECK(*w == "kind:fluid");
    }
    SUBCASE("disjoint classes") {
        CHECK_FALSE(overlap(env.parse("kind:fluid"), env.parse("kind:wall"), env.mr.celltypes).has_value());
        CHECK_FALSE(overlap(updated, env.parse("wall_like(f)"), env.mr.celltypes).has_value());
        CHECK_FALSE(overlap(env.parse("mark:none"), env.parse("mark:up"), env.mr.celltypes).has_value());
    }
    SUBCASE("classes of different groups overlap") {
        CHECK(overlap(env.parse("kind:fluid"), env.parse("mark:up"), env.mr.celltypes).has_value());
    }
    SUBCASE("no group named: every cell") {
        const auto w = overlap(env.parse("all"), env.parse("all"), env.mr.celltypes);
        REQUIRE(w.has_value());
        CHECK(*w == "every cell");
    }
    SUBCASE("a class that matches nothing overlaps nothing") {
        CHECK_FALSE(overlap(env.parse("phase2:gas"), env.parse("all"), env.mr.celltypes).has_value());
    }
}

TEST_CASE("S0-5 classes: stencils") {
    M11World w;
    PlanHolder ph(w);
    const auto use = [](const std::string& where) {
        UseDecl u;
        u.field = "T";
        u.where = where;
        u.pos = SrcPos{"modules/m11.base/module.toml", 30};
        return u;
    };
    SUBCASE("lattice(f): the 18 non-zero velocities of d3q19") {
        const Stencil s = parse_stencil(use("lattice(f)"), ph.plan, "m11.base");
        CHECK(s.neighbours);
        CHECK(s.offsets.size() == 18u);
        for (const auto& o : s.offsets) CHECK((o[0] != 0 || o[1] != 0 || o[2] != 0));
    }
    SUBCASE("faces, full, own") {
        const Stencil f = parse_stencil(use("faces"), ph.plan, "m11.base");
        CHECK(f.neighbours);
        CHECK(f.offsets.size() == 6u);
        const Stencil fl = parse_stencil(use("full"), ph.plan, "m11.base");
        CHECK(fl.neighbours);
        CHECK(fl.offsets.size() == 26u);
        const Stencil own = parse_stencil(use("own"), ph.plan, "m11.base");
        CHECK_FALSE(own.neighbours);
        CHECK(own.offsets.empty());
    }
    SUBCASE("explicit offsets") {
        UseDecl u = use("offsets");
        u.offsets = {{1, 0, 0}, {-1, 0, 0}, {0, 0, 2}};
        const Stencil s = parse_stencil(u, ph.plan, "m11.base");
        CHECK(s.neighbours);
        CHECK((s.offsets == u.offsets));
    }
    SUBCASE("lattice(g): no such set") {
        const auto e = expect_assembly_error([&] { (void)parse_stencil(use("lattice(g)"), ph.plan, "m11.base"); });
        CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
        CHECK(e.module() == "m11.base");
        CHECK(e.pos().file == "modules/m11.base/module.toml");
        CHECK(e.pos().line == 30);
    }
    SUBCASE("a malformed where") {
        const auto e = expect_assembly_error([&] { (void)parse_stencil(use("lattice()"), ph.plan, "m11.base"); });
        CHECK((e.code() == ErrorCode::E_CLASS));
        CHECK(e.module() == "m11.base");
    }
}

TEST_CASE("S0-5 classes: domains") {
    Env env;
    const auto dom = [&](const std::string& d) { return parse_domain(d, env.scope, "m11.base", kPos); };
    SUBCASE("cells is cells(all)") {
        CHECK(to_text(dom("cells")) == to_text(env.parse("all")));
        CHECK(to_text(dom("cells(all)")) == to_text(env.parse("all")));
    }
    SUBCASE("cells(<class>) is the class") {
        CHECK(to_text(dom("cells(kind:fluid)")) == to_text(env.parse("kind:fluid")));
        CHECK(to_text(dom("cells(phase2:gas & mark:new)")) == to_text(env.parse("phase2:gas & mark:new")));
        for (std::uint32_t x = 0; x < env.words(); ++x)
            CHECK(matches(dom("cells(!kind:wall & mark:none)"), env.mr.celltypes, x) == (!env.kind_is(x, "wall") && env.mark_is(x, "none")));
    }
    SUBCASE("cells(): E_CLASS") {
        const auto e = expect_assembly_error([&] { (void)dom("cells()"); });
        CHECK((e.code() == ErrorCode::E_CLASS));
        CHECK(e.module() == "m11.base");
        CHECK(e.pos().file == kPos.file);
        CHECK(e.pos().line == kPos.line);
    }
    SUBCASE("a bad class inside cells(...)") {
        const auto e = expect_assembly_error([&] { (void)dom("cells(fluid)"); });
        CHECK((e.code() == ErrorCode::E_CLASS));
        CHECK(contains(e.what(), "kind:fluid"));
    }
    SUBCASE("particles(x): a Configuration error (deferred domain)") {
        CHECK((expect_error_kind([&] { (void)dom("particles(x)"); }) == turbolbm::ErrorKind::Configuration));
    }
}
