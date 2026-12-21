#include <ostream>

#include <doctest/doctest.h>

#include <memory>
#include <string>
#include <vector>

#include "fixture_a.hpp"
#include "m17b_support.hpp"

namespace m = turbolbm_m17b;

namespace {

TEST_CASE("nb from stage 2: a guard-stage fragment declaring nb is refused, naming module, stage and nb") {
    const std::string toml =
        "[module]\nname = \"test.nbguard\"\n\n[[fragment]]\nstage = \"guard\"\nset = \"f\"\nfile = \"frag.clh\"\nreads = [\"nb\"]\n";
    const m::ParsedModule pm(toml, {{"frag.clh", "const index_t m17b_y = nb[1];\nif (m17b_y == n) { }\n"}});
    const turbolbm::model::ModuleRegistry reg = m::registry_with({&pm.module});
    for (const char* gen : {"streaming.inplace", "streaming.two_array"})
        for (const turbolbm::model::WallMode wall : {turbolbm::model::WallMode::one_step, turbolbm::model::WallMode::implicit}) {
            INFO(gen << " " << m::wall_name(wall));
            try {
                (void)turbolbm::model::assemble(reg, m::config(m::kD3Q19, gen, wall, {"test.nbguard"}));
                FAIL_CHECK("assemble accepted a guard-stage fragment that reads nb");
            } catch (const turbolbm::model::AssemblyError& e) {
                CHECK((e.code() == turbolbm::model::ErrorCode::E_LOCAL_FORBIDDEN));
                CHECK(e.module() == "test.nbguard");
                CHECK(m::has(e.what(), "guard"));
                CHECK(m::has(e.what(), "nb"));
            } catch (const turbolbm::Error& e) {
                FAIL_CHECK("not an AssemblyError: " << e.what());
            }
        }
}

TEST_CASE("reserved capability: provides holding a one_step: name is refused with E_MANIFEST naming the module and the name, in both wall modes") {
    for (const char* name : {"one_step:f", "one_step:zz"}) {
        INFO(name);
        const std::string toml = std::string("[module]\nname = \"test.provider\"\nprovides = [\"") + name + "\"]\n";
        bool refused = false;
        const auto check = [&](const turbolbm::model::AssemblyError& e) {
            refused = true;
            CHECK((e.code() == turbolbm::model::ErrorCode::E_MANIFEST));
            CHECK(e.module() == "test.provider");
            CHECK(m::has(e.what(), "test.provider"));
            CHECK(m::has(e.what(), name));
        };
        try {
            const m::ParsedModule pm(toml, {});
            try {
                const turbolbm::model::ModuleRegistry reg = m::registry_with({&pm.module});
                for (const turbolbm::model::WallMode wall : {turbolbm::model::WallMode::one_step, turbolbm::model::WallMode::implicit}) {
                    INFO(m::wall_name(wall));
                    try {
                        (void)turbolbm::model::assemble(reg, m::config(m::kD3Q19, "streaming.inplace", wall, {"test.provider"}));
                        FAIL_CHECK("a module providing " << name << " was accepted");
                    } catch (const turbolbm::model::AssemblyError& e) {
                        check(e);
                    }
                }
            } catch (const turbolbm::model::AssemblyError& e) {
                check(e);
            }
        } catch (const turbolbm::model::AssemblyError& e) {
            check(e);
        }
        CHECK(refused);
    }
    const m::ParsedModule ok("[module]\nname = \"test.provider_ok\"\nprovides = [\"one_stepper:f\"]\n", {});
    const turbolbm::model::ModuleRegistry reg = m::registry_with({&ok.module});
    CHECK_NOTHROW((void)turbolbm::model::assemble(reg, m::config(m::kD3Q19, "streaming.inplace", turbolbm::model::WallMode::one_step, {"test.provider_ok"})));
}

TEST_CASE("one_step capability: not added for a set of a module that is registered but not enabled") {
    const m::ParsedModule needs("[module]\nname = \"test.needs_g\"\nrequires = [\"boundary.wall\", \"one_step:g\"]\n", {});
    turbolbm::model::ModuleRegistry reg = m::registry_with({&needs.module});
    reg.add(turbolbm_test_a::scalar_set_modules().first);
    for (const turbolbm::model::WallMode wall : {turbolbm::model::WallMode::one_step, turbolbm::model::WallMode::implicit}) {
        INFO(m::wall_name(wall));
        try {
            (void)turbolbm::model::assemble(reg, m::config(m::kD3Q19, "streaming.inplace", wall, {"test.needs_g"}));
            FAIL_CHECK("one_step:g was provided for a set of a module that is not enabled");
        } catch (const turbolbm::model::AssemblyError& e) {
            CHECK((e.code() == turbolbm::model::ErrorCode::E_REQUIRES));
            CHECK(e.module() == "test.needs_g");
            CHECK(m::has(e.what(), "one_step:g"));
        }
    }
}

TEST_CASE("two sets: <s>_wall_adjacent only for the set whose token occurs; nb only in the kernel of the fragment's own set") {
    using namespace turbolbm_test_a;
    const auto build = [](const std::string& set, const std::string& text, const std::vector<std::string>& reads) {
        auto w = std::make_unique<World>();
        add_phase_set(*w);
        w->cfg.instances = {{"main", {"f"}}, {"phase", {"g"}}};
        w->add_enabled(one_fragment_module("two.user", Stage::observe, set, "u.clh", text, reads, {}));
        return w;
    };
    {
        const auto w = build("g", "const bool m17b_a = g_wall_adjacent(celltype);\n", {"celltype"});
        const ProgramSource ps = w->run();
        CHECK(count_of(ps.text, "#define g_wall_adjacent(") == 1u);
        CHECK(count_of(ps.text, "#define f_wall_adjacent(") == 0u);
    }
    {
        const auto w = build("f", "const bool m17b_a = f_wall_adjacent(celltype);\n", {"celltype"});
        const ProgramSource ps = w->run();
        CHECK(count_of(ps.text, "#define f_wall_adjacent(") == 1u);
        CHECK(count_of(ps.text, "#define g_wall_adjacent(") == 0u);
    }
    {
        const auto w = build("g", "const index_t m17b_y = nb[1];\nif (m17b_y == n) { }\n", {"nb"});
        const ProgramSource ps = w->run();
        const std::string main_text = kernel_text(ps.text, "fused_main_lean");
        const std::string phase_text = kernel_text(ps.text, "fused_phase_lean");
        REQUIRE_FALSE(main_text.empty());
        REQUIRE_FALSE(phase_text.empty());
        CHECK(count_of(main_text, "neighbour_at(") == 0u);
        CHECK(count_of(phase_text, "neighbour_at(n, xyz, 1)") == 1u);
        CHECK(count_of(ps.text, "const index_t nb[") == 0u);
    }
}

}
