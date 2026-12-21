#include <doctest/doctest.h>

#include <string>

#include "m17a_rig.hpp"

namespace {

using namespace turbolbm_m17a_l1;

std::string rule_only_toml() {
    return std::string(R"toml(
[module]
name     = "test.ruleonly"
requires = ["boundary.wall", "velocity:f"]

[[celltype]]
name   = "tagonly"
width  = 1
values = ["clear", "set"]
rule   = )toml") + turbolbm_m17a::kNearWallRule + "\n";
}

std::string setup_without_modules(const std::string& test_module, const std::string& toml, const std::string& dir) {
    turbolbm_m17a::TempTree tmp("nomod");
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    reg.add(turbolbm_m17a::write_and_parse(tmp, dir, toml, {{"found.clh", turbolbm_m17a::kFoundClh}}));
    sm::BuiltModel built = sm::build_model(be::test_device(), reg, turbolbm_m17a::config("d2q9", {8, 6, 1}, {test_module}));
    built.modules = nullptr;
    sm::Driver drv(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), sm::DriverOptions{});
    try {
        drv.setup();
    } catch (const turbolbm::Error& e) {
        CHECK((e.kind() == turbolbm::ErrorKind::Configuration));
        return e.what();
    }
    FAIL("setup() did not throw");
    return "";
}

}

TEST_CASE("setup() without a module registry refuses a model with a sparse field or a rule group") {
    SUBCASE("sparse field") {
        const std::string what = setup_without_modules("test.sparse", turbolbm_m17a::sparse_toml(), "sparse");
        CHECK(what.find("probe") != std::string::npos);
    }
    SUBCASE("rule group") {
        const std::string what = setup_without_modules("test.ruleonly", rule_only_toml(), "ruleonly");
        CHECK(what.find("tagonly") != std::string::npos);
    }
}
