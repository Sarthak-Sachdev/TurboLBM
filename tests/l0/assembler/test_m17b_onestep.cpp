#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "m17b_support.hpp"
#include "model/program/program.hpp"
#include "sim/scheduler/graph.hpp"

using namespace turbolbm_m17b;

namespace {

std::string needs_toml(const std::string& name, const std::string& capability) {
    return "[module]\nname = \"" + name + "\"\nrequires = [\"boundary.wall\", \"" + capability + "\"]\n";
}

template <class F>
std::string requires_error(F&& call, const std::string& module, const std::string& capability) {
    try {
        call();
    } catch (const md::AssemblyError& e) {
        CHECK((e.code() == md::ErrorCode::E_REQUIRES));
        CHECK(e.module() == module);
        CHECK(has(e.what(), module));
        CHECK(has(e.what(), capability));
        return e.what();
    } catch (const turbolbm::Error& e) {
        FAIL_CHECK("not an AssemblyError: " << e.what());
        return e.what();
    }
    FAIL_CHECK("no error: " << module << " requiring " << capability << " was accepted");
    return {};
}

template <class R, class C>
constexpr bool kHasConfigResolve = requires(const R& r, const C& c) { md::resolve(r, c); };

template <class R, class C>
void check_resolve_with_config(const R& reg, const C& one, const C& imp, const C& imp_plain) {
    if constexpr (kHasConfigResolve<R, C>) {
        const md::ActiveSet a1 = md::resolve(reg, one);
        CHECK(a1.provides("one_step:f"));
        CHECK_FALSE(a1.provides("one_step:g"));
        const md::ActiveSet a2 = md::resolve(reg, imp_plain);
        CHECK_FALSE(a2.provides("one_step:f"));
        (void)requires_error([&] { (void)md::resolve(reg, imp); }, "test.needs", "one_step:f");
    } else {
        FAIL_CHECK("missing declaration: turbolbm::model::ActiveSet resolve(const ModuleRegistry&, const ModelConfig&)");
    }
}

}

TEST_CASE("one_step capability: a module requiring one_step:f assembles in one_step and fails E_REQUIRES naming it in implicit") {
    const ParsedModule pm(needs_toml("test.needs", "one_step:f"), {});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    for (const Lat* lat : {&kD2Q9, &kD3Q19, &kD3Q27})
        for (const char* gen : {"streaming.inplace", "streaming.two_array"}) {
            INFO(lat->module << " " << gen);
            CHECK_NOTHROW((void)md::assemble(reg, config(*lat, gen, md::WallMode::one_step, {"test.needs"})));
            const std::string what = requires_error([&] { (void)md::assemble(reg, config(*lat, gen, md::WallMode::implicit, {"test.needs"})); },
                                                    "test.needs", "one_step:f");
            CHECK(has(what, "[ARCH-28]"));
        }
}

TEST_CASE("one_step capability: every call site that has a configuration uses it (assemble, program_access, program_graph, resolve)") {
    const ParsedModule pm(needs_toml("test.needs", "one_step:f"), {});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    const md::ModelConfig one = config(kD3Q19, "streaming.inplace", md::WallMode::one_step, {"test.needs"});
    const md::ModelConfig imp = config(kD3Q19, "streaming.inplace", md::WallMode::implicit, {"test.needs"});

    CHECK_NOTHROW((void)md::program_access(reg, one));
    CHECK_NOTHROW((void)turbolbm::sim::program_graph(reg, one));
    (void)requires_error([&] { (void)md::program_access(reg, imp); }, "test.needs", "one_step:f");
    (void)requires_error([&] { (void)turbolbm::sim::program_graph(reg, imp); }, "test.needs", "one_step:f");
    check_resolve_with_config(reg, one, imp, config(kD3Q19, "streaming.inplace", md::WallMode::implicit));
}

TEST_CASE("one_step capability: only the sets of the enabled modules; a capability of another name or set is not provided") {
    const ParsedModule pm(needs_toml("test.needs_g", "one_step:g"), {});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        INFO(wall_name(wall));
        (void)requires_error([&] { (void)md::assemble(reg, config(kD3Q19, "streaming.inplace", wall, {"test.needs_g"})); }, "test.needs_g", "one_step:g");
    }
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit})
        CHECK_NOTHROW((void)md::assemble(reg, config(kD3Q19, "streaming.inplace", wall)));
}
