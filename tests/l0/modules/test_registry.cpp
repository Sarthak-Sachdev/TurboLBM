#include "support.hpp"

#include <string>
#include <vector>

using namespace turbolbm::model;
using turbolbm_test::contains;
using turbolbm_test::expect_error;
using turbolbm_test::make_fragment;
using turbolbm_test::make_module;
using turbolbm_test::manifests_dir;

namespace {

std::vector<std::string> ids(const std::vector<const FragmentDecl*>& v) {
    std::vector<std::string> out;
    for (const FragmentDecl* f : v) out.push_back(f->id);
    return out;
}

}

TEST_CASE("registry: load_tree finds nested manifests") {
    ModuleRegistry reg;
    reg.load_tree(manifests_dir() / "tree");
    CHECK(reg.names() == std::vector<std::string>{"alpha", "beta", "gamma"});
    const Module* beta = reg.find("beta");
    REQUIRE(beta != nullptr);
    CHECK(beta->name == "beta");
    CHECK(beta->requires_ == std::vector<std::string>{"alpha"});
    CHECK(std::filesystem::equivalent(beta->dir, manifests_dir() / "tree" / "deep" / "er" / "beta"));
    REQUIRE(reg.find("alpha") != nullptr);
    CHECK(reg.find("alpha")->provides == std::vector<std::string>{"load:f"});
    CHECK(reg.find("nonexistent") == nullptr);

    reg.add(make_module("delta"));
    CHECK(reg.find("beta") == beta);
    CHECK(reg.find("delta") != nullptr);
    CHECK(reg.names() == std::vector<std::string>{"alpha", "beta", "delta", "gamma"});
}

TEST_CASE("registry: duplicate name rejected") {
    ModuleRegistry reg;
    const auto err = expect_error([&] { reg.load_tree(manifests_dir() / "dup"); });
    CHECK((err.code() == ErrorCode::E_MANIFEST));
    CHECK(err.module() == "twin");
    const std::string what = err.what();
    CHECK(contains(what, "dup_first"));
    CHECK(contains(what, "dup_second"));

    ModuleRegistry reg2;
    reg2.add(make_module("same"));
    const auto err2 = expect_error([&] { reg2.add(make_module("same")); });
    CHECK((err2.code() == ErrorCode::E_MANIFEST));
    CHECK(err2.module() == "same");
}

TEST_CASE("resolve: missing requirement names the module") {
    ModuleRegistry reg;
    reg.add(make_module("collision.srt", {"equilibrium:f"}, {}, {"collide:f"}));
    reg.add(make_module("lattice.d3q19", {}, {}, {"equilibrium:f"}));
    const std::vector<std::string> enabled = {"collision.srt"};
    const auto err = expect_error([&] { resolve(reg, enabled); });
    CHECK((err.code() == ErrorCode::E_REQUIRES));
    CHECK(err.module() == "collision.srt");
    CHECK(contains(err.what(), "collision.srt"));
    CHECK(contains(err.what(), "equilibrium:f"));
    CHECK_FALSE(err.requirement().empty());

    reg.add(make_module("needs.lattice", {"lattice.d3q19"}));
    const std::vector<std::string> enabled2 = {"needs.lattice"};
    const auto err2 = expect_error([&] { resolve(reg, enabled2); });
    CHECK((err2.code() == ErrorCode::E_REQUIRES));
    CHECK(err2.module() == "needs.lattice");
    CHECK(contains(err2.what(), "lattice.d3q19"));
}

TEST_CASE("resolve: requirement met by a capability") {
    ModuleRegistry reg;
    reg.add(make_module("collision.srt", {"equilibrium:f", "lattice.d3q19"}, {}, {"collide:f"}));
    reg.add(make_module("lattice.d3q19", {}, {}, {"equilibrium:f", "velocity:f"}));
    const std::vector<std::string> enabled = {"collision.srt", "lattice.d3q19"};
    const ActiveSet a = resolve(reg, enabled);
    REQUIRE(a.modules.size() == 2);
    CHECK(a.modules[0] == reg.find("collision.srt"));
    CHECK(a.modules[1] == reg.find("lattice.d3q19"));
    CHECK(a.provides("collide:f"));
    CHECK(a.provides("equilibrium:f"));
    CHECK(a.provides("velocity:f"));
    CHECK(a.provides("collision.srt"));
    CHECK(a.provides("lattice.d3q19"));
    CHECK_FALSE(a.provides("force:f"));
    CHECK(a.capabilities == std::set<std::string>{"collide:f", "equilibrium:f", "velocity:f",
                                                   "collision.srt", "lattice.d3q19"});

    const std::vector<std::string> reversed = {"lattice.d3q19", "collision.srt"};
    const ActiveSet b = resolve(reg, reversed);
    CHECK(b.modules[0] == reg.find("lattice.d3q19"));
}

TEST_CASE("resolve: conflict names both modules") {
    ModuleRegistry reg;
    reg.add(make_module("collision.srt", {}, {"collision.trt"}, {"collide:f"}));
    reg.add(make_module("collision.trt", {}, {}, {"collide:f"}));
    reg.add(make_module("collision.mrt", {}, {"collide:f"}, {}));
    reg.add(make_module("collision.cm", {}, {}, {"collide:f"}));

    const std::vector<std::string> e1 = {"collision.srt", "collision.trt"};
    const auto err = expect_error([&] { resolve(reg, e1); });
    CHECK((err.code() == ErrorCode::E_CONFLICT));
    CHECK(err.module() == "collision.srt");
    CHECK(contains(err.what(), "collision.srt"));
    CHECK(contains(err.what(), "collision.trt"));

    const std::vector<std::string> e2 = {"collision.mrt", "collision.cm"};
    const auto err2 = expect_error([&] { resolve(reg, e2); });
    CHECK((err2.code() == ErrorCode::E_CONFLICT));
    CHECK(err2.module() == "collision.mrt");
    CHECK(contains(err2.what(), "collision.mrt"));
    CHECK(contains(err2.what(), "collision.cm"));

    const std::vector<std::string> ok = {"collision.srt"};
    CHECK_NOTHROW(resolve(reg, ok));
}

TEST_CASE("resolve: unknown enabled module") {
    ModuleRegistry reg;
    reg.add(make_module("collision.srt"));
    const std::vector<std::string> enabled = {"collision.srt", "collision.typo"};
    const auto err = expect_error([&] { resolve(reg, enabled); });
    CHECK((err.code() == ErrorCode::E_UNKNOWN_NAME));
    CHECK(contains(err.what(), "collision.typo"));
    CHECK(err.module() == "collision.typo");
    CHECK_FALSE(err.requirement().empty());
    CHECK(err.requirement() == "ARCH-4");
}

TEST_CASE("resolve: a module enabled twice") {
    ModuleRegistry reg;
    reg.add(make_module("collision.srt"));
    const std::vector<std::string> enabled = {"collision.srt", "collision.srt"};
    const auto err = expect_error([&] { resolve(reg, enabled); });
    CHECK((err.code() == ErrorCode::E_MANIFEST));
    CHECK(err.module() == "collision.srt");
}

TEST_CASE("when: fragment selected by a provided capability") {
    ModuleRegistry reg;
    Module m = make_module("collision.srt");
    m.fragments.push_back(make_fragment("collision.srt", "collide_force", Stage::collide, "f", "force:f"));
    m.fragments.push_back(make_fragment("collision.srt", "collide_plain", Stage::collide, "f", "!force:f"));
    m.fragments.push_back(make_fragment("collision.srt", "collide_always", Stage::collide, "f"));
    m.fragments.push_back(make_fragment("collision.srt", "rate", Stage::relaxation, "f", "force:f"));
    reg.add(std::move(m));
    reg.add(make_module("force.uniform", {}, {}, {"force:f"}));

    const std::vector<std::string> with_force = {"collision.srt", "force.uniform"};
    const ActiveSet a = resolve(reg, with_force);
    CHECK(ids(a.fragments(Stage::collide)) ==
          std::vector<std::string>{"collision.srt/collide_force", "collision.srt/collide_always"});
    CHECK(ids(a.fragments(Stage::relaxation)) == std::vector<std::string>{"collision.srt/rate"});

    const std::vector<std::string> no_force = {"collision.srt"};
    const ActiveSet b = resolve(reg, no_force);
    CHECK(ids(b.fragments(Stage::collide)) ==
          std::vector<std::string>{"collision.srt/collide_plain", "collision.srt/collide_always"});
    CHECK(b.fragments(Stage::relaxation).empty());
    CHECK(b.fragments(Stage::guard).empty());

    const std::vector<std::string> swapped = {"force.uniform", "collision.srt"};
    const ActiveSet c = resolve(reg, swapped);
    CHECK(ids(c.fragments(Stage::collide)) ==
          std::vector<std::string>{"collision.srt/collide_force", "collision.srt/collide_always"});

    ModuleRegistry reg2;
    Module w = make_module("w");
    w.fragments.push_back(make_fragment("w", "needs_x", Stage::force, "", "x.mod"));
    w.fragments.push_back(make_fragment("w", "no_x", Stage::force, "", "!x.mod"));
    reg2.add(std::move(w));
    reg2.add(make_module("x.mod"));
    const std::vector<std::string> wx = {"w", "x.mod"};
    CHECK(ids(resolve(reg2, wx).fragments(Stage::force)) == std::vector<std::string>{"w/needs_x"});
    const std::vector<std::string> wo = {"w"};
    CHECK(ids(resolve(reg2, wo).fragments(Stage::force)) == std::vector<std::string>{"w/no_x"});
}

TEST_CASE("fragments are listed in enable order, then manifest order") {
    ModuleRegistry reg;
    for (const char* name : {"a", "b", "c"}) {
        Module m = make_module(name);
        m.fragments.push_back(make_fragment(name, "first", Stage::collide));
        m.fragments.push_back(make_fragment(name, "other_stage", Stage::force));
        m.fragments.push_back(make_fragment(name, "second", Stage::collide));
        reg.add(std::move(m));
    }
    const std::vector<std::string> enabled = {"c", "a", "b"};
    const ActiveSet a = resolve(reg, enabled);
    REQUIRE(a.modules.size() == 3);
    CHECK(a.modules[0]->name == "c");
    CHECK(a.modules[1]->name == "a");
    CHECK(a.modules[2]->name == "b");
    CHECK(ids(a.fragments(Stage::collide)) ==
          std::vector<std::string>{"c/first", "c/second", "a/first", "a/second", "b/first", "b/second"});
    CHECK(ids(a.fragments(Stage::force)) ==
          std::vector<std::string>{"c/other_stage", "a/other_stage", "b/other_stage"});

    CHECK(a.fragments(Stage::collide)[0] == &reg.find("c")->fragments[0]);
}
