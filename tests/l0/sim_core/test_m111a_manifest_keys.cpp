#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include "../modules/support.hpp"
#include "../modules_core/modules_root.hpp"

using namespace turbolbm::model;
using turbolbm_test::contains;
using turbolbm_test::expect_error;

namespace {

Module parse_param_block(const std::string& param_block) {
    static unsigned counter = 0;
    std::random_device rd;
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / ("turbolbm-m111a-manifest-keys-" + std::to_string(rd()) + "-" + std::to_string(rd()) + "-" + std::to_string(counter++));
    std::filesystem::create_directories(dir);
    {
        std::ofstream out(dir / "module.toml", std::ios::binary);
        out << "[module]\nname = \"keys.test\"\n\n[[param]]\nname = \"p\"\n" << param_block;
    }
    struct Remove {
        std::filesystem::path path;
        ~Remove() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    } remove{dir};
    return parse_manifest(dir / "module.toml");
}

void refused(const std::string& param_block, const std::vector<std::string>& keys) {
    INFO("param block: " << param_block);
    const AssemblyError e = expect_error([&] { parse_param_block(param_block); });
    CHECK((e.code() == ErrorCode::E_MANIFEST));
    CHECK(e.module() == "keys.test");
    bool named = false;
    for (const std::string& k : keys) named = named || contains(e.what(), k);
    CHECK_MESSAGE(named, "the message names none of the keys: " << e.what());
}

}

TEST_CASE("manifest keys: warn_range, warn_requirement and shear_rate parse") {
    SUBCASE("f32: warn_range with warn_requirement") {
        const Module m = parse_param_block("type = \"f32\"\nwarn_range = [0.0, 0.3]\nwarn_requirement = \"CORE-29\"\n");
        REQUIRE(m.params.size() == 1);
        REQUIRE(m.params[0].warn_range.has_value());
        CHECK((*m.params[0].warn_range)[0] == 0.0);
        CHECK((*m.params[0].warn_range)[1] == 0.3);
        CHECK(m.params[0].warn_requirement == "CORE-29");
        CHECK_FALSE(m.params[0].shear_rate);
    }
    SUBCASE("i32 with integer bounds, both bounds equal allowed") {
        const Module m = parse_param_block("type = \"i32\"\ndefault = 3\nwarn_range = [1, 8]\nwarn_requirement = \"ARCH-30\"\n");
        REQUIRE(m.params[0].warn_range.has_value());
        CHECK((*m.params[0].warn_range)[0] == 1.0);
        CHECK((*m.params[0].warn_range)[1] == 8.0);
        const Module e = parse_param_block("type = \"f32\"\nwarn_range = [2.5, 2.5]\nwarn_requirement = \"MEM-12\"\n");
        CHECK((*e.params[0].warn_range)[0] == 2.5);
        CHECK(e.params[0].warn_requirement == "MEM-12");
    }
    SUBCASE("warn_range is independent of range") {
        const Module m = parse_param_block("type = \"f32\"\nrange = [0.0, 1.0]\nwarn_range = [0.0, 0.3]\nwarn_requirement = \"CORE-29\"\n");
        REQUIRE(m.params[0].range.has_value());
        REQUIRE(m.params[0].warn_range.has_value());
        CHECK((*m.params[0].range)[1] == 1.0);
        CHECK((*m.params[0].warn_range)[1] == 0.3);
    }
    SUBCASE("shear_rate on an f32 scalar") {
        const Module m = parse_param_block("type = \"f32\"\nshear_rate = true\n");
        CHECK(m.params[0].shear_rate);
        CHECK_FALSE(m.params[0].warn_range.has_value());
        CHECK(m.params[0].warn_requirement.empty());
    }
    SUBCASE("the defaults: no key, no range, no requirement, not a shear rate") {
        const Module m = parse_param_block("type = \"f32\"\n");
        CHECK_FALSE(m.params[0].warn_range.has_value());
        CHECK(m.params[0].warn_requirement.empty());
        CHECK_FALSE(m.params[0].shear_rate);
    }
}

TEST_CASE("manifest keys: every refusal is E_MANIFEST naming the key") {
    SUBCASE("the pairing of warn_range and warn_requirement, both directions") {
        refused("type = \"f32\"\nwarn_range = [0.0, 0.3]\n", {"warn_requirement", "warn_range"});
        refused("type = \"f32\"\nwarn_requirement = \"CORE-29\"\n", {"warn_requirement", "warn_range"});
    }
    SUBCASE("warn_range only on an f32 or i32 scalar") {
        refused("type = \"vec3\"\nwarn_range = [0.0, 0.3]\nwarn_requirement = \"CORE-29\"\n", {"warn_range"});
        refused("type = \"f32[4]\"\nwarn_range = [0.0, 0.3]\nwarn_requirement = \"CORE-29\"\n", {"warn_range"});
    }
    SUBCASE("warn_range is two finite numbers with lo <= hi") {
        refused("type = \"f32\"\nwarn_range = [0.3]\nwarn_requirement = \"CORE-29\"\n", {"warn_range"});
        refused("type = \"f32\"\nwarn_range = [0.0, 0.3, 0.5]\nwarn_requirement = \"CORE-29\"\n", {"warn_range"});
        refused("type = \"f32\"\nwarn_range = 0.3\nwarn_requirement = \"CORE-29\"\n", {"warn_range"});
        refused("type = \"f32\"\nwarn_range = [\"a\", \"b\"]\nwarn_requirement = \"CORE-29\"\n", {"warn_range"});
        refused("type = \"f32\"\nwarn_range = [0.3, 0.0]\nwarn_requirement = \"CORE-29\"\n", {"warn_range"});
        refused("type = \"f32\"\nwarn_range = [nan, 1.0]\nwarn_requirement = \"CORE-29\"\n", {"warn_range"});
        refused("type = \"f32\"\nwarn_range = [0.0, inf]\nwarn_requirement = \"CORE-29\"\n", {"warn_range"});
        refused("type = \"f32\"\nwarn_range = [-inf, 1.0]\nwarn_requirement = \"CORE-29\"\n", {"warn_range"});
    }
    SUBCASE("warn_requirement matches [A-Z]+-[0-9]+") {
        for (const char* bad : {"core-29", "CORE29", "CORE-", "-29", "CORE-29a", "CORE_29", "", "CORE-29 ", " CORE-29", "C0RE-29", "CORE-2-9", "CORE--29"}) {
            INFO("requirement '" << bad << "'");
            refused(std::string("type = \"f32\"\nwarn_range = [0.0, 0.3]\nwarn_requirement = \"") + bad + "\"\n", {"warn_requirement"});
        }
        refused("type = \"f32\"\nwarn_range = [0.0, 0.3]\nwarn_requirement = 29\n", {"warn_requirement"});
        for (const char* good : {"CORE-29", "ARCH-1", "MEM-12", "VAL-18", "IO-27"}) {
            INFO("requirement '" << good << "'");
            const Module m = parse_param_block(std::string("type = \"f32\"\nwarn_range = [0.0, 0.3]\nwarn_requirement = \"") + good + "\"\n");
            CHECK(m.params[0].warn_requirement == good);
        }
    }
    SUBCASE("shear_rate only on an f32 scalar, and a boolean") {
        refused("type = \"i32\"\nshear_rate = true\n", {"shear_rate"});
        refused("type = \"vec3\"\nshear_rate = true\n", {"shear_rate"});
        refused("type = \"f32[4]\"\nshear_rate = true\n", {"shear_rate"});
        refused("type = \"f32\"\nshear_rate = 1\n", {"shear_rate"});
        refused("type = \"f32\"\nshear_rate = \"yes\"\n", {"shear_rate"});
    }
}

TEST_CASE("manifest keys: the shipped manifests carry exactly the keys of the interface") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    std::size_t shear = 0, ranged = 0;
    for (const std::string& name : reg.names()) {
        const Module* m = reg.find(name);
        REQUIRE(m != nullptr);
        for (const ParamDecl& p : m->params) {
            INFO("parameter " << m->name << "." << p.name);
            const bool is_omega = (m->name == "collision.srt" || m->name == "collision.trt" || m->name == "collision.rr" || m->name == "collision.hrr" || m->name == "collision.srt_projected" || m->name == "collision.trt_projected" || m->name == "collision.cumulant" || m->name == "collision.cumulant_d3q19") && p.name == "omega";
            const bool is_tau_T = (m->name == "thermal.d3q7" || m->name == "thermal.d2q5") && p.name == "tau_T";
            const bool is_wale = m->name == "subgrid.wale" && p.name == "wale_cw";
            const bool is_les = (m->name == "subgrid.smagorinsky" && p.name == "les_cs") || is_tau_T || is_wale;
            CHECK(p.shear_rate == is_omega);
            CHECK(p.warn_range.has_value() == is_les);
            CHECK(p.warn_requirement.empty() == !is_les);
            shear += p.shear_rate ? 1u : 0u;
            ranged += p.warn_range.has_value() ? 1u : 0u;
        }
    }
    CHECK(shear == 8u);
    CHECK(ranged == 4u);
    const Module* smag = reg.find("subgrid.smagorinsky");
    REQUIRE(smag != nullptr);
    for (const ParamDecl& p : smag->params)
        if (p.name == "les_cs") {
            REQUIRE(p.warn_range.has_value());
            CHECK((*p.warn_range)[0] == 0.0);
            CHECK((*p.warn_range)[1] == 0.3);
            CHECK(p.warn_requirement == "CORE-29");
            CHECK_FALSE(p.shear_rate);
        }
    const Module* wale = reg.find("subgrid.wale");
    REQUIRE(wale != nullptr);
    REQUIRE(wale->params.size() == 1u);
    const ParamDecl& cw = wale->params[0];
    CHECK(cw.name == "wale_cw");
    CHECK(cw.def == std::vector<double>{0.5});
    REQUIRE(cw.range.has_value());
    CHECK((*cw.range)[0] == 0.0);
    CHECK((*cw.range)[1] == 4.0);
    REQUIRE(cw.warn_range.has_value());
    CHECK((*cw.warn_range)[0] == 0.0);
    CHECK((*cw.warn_range)[1] == 1.0);
    CHECK(cw.warn_requirement == "WALE-3");
    CHECK_FALSE(cw.shear_rate);
    const Module* hrr = reg.find("collision.hrr");
    REQUIRE(hrr != nullptr);
    const ParamDecl* sg = nullptr;
    for (const ParamDecl& p : hrr->params)
        if (p.name == "reg_sigma") sg = &p;
    REQUIRE(sg != nullptr);
    CHECK(sg->def == std::vector<double>{0.9});
    REQUIRE(sg->range.has_value());
    CHECK((*sg->range)[0] == 0.0);
    CHECK((*sg->range)[1] == 1.0);
    CHECK_FALSE(sg->range_open);
    CHECK_FALSE(sg->warn_range.has_value());
    CHECK_FALSE(sg->shear_rate);
}
