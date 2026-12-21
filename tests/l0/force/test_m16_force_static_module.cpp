#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm_m17b;

namespace {

md::ModelConfig config_with(const Lat& lat, const char* streaming, const std::vector<std::string>& forces) {
    md::ModelConfig c = config(lat, streaming, md::WallMode::one_step);
    c.modules.erase(std::find(c.modules.begin(), c.modules.end(), "force.uniform"));
    c.modules.insert(std::find(c.modules.begin(), c.modules.end(), "output.fields"), forces.begin(), forces.end());
    return c;
}

std::string stage5_of(const md::ProgramSource& ps) {
    const std::string k = kernel_text(ps, "fused_main_lean");
    const std::size_t a = k.find("/* 5 force */");
    const std::size_t b = k.find("/* 6 velocity */");
    if (a == std::string::npos || b == std::string::npos || b < a) return {};
    return k.substr(a, b - a);
}

}

TEST_CASE("force.static: the registry holds force_static as a checkpointed f32 vector of three components without halo") {
    const md::ModuleRegistry reg = registry_with();
    for (const Lat* lat : {&kD2Q9, &kD3Q19}) {
        INFO(lat->module);
        const md::ModelConfig cfg = config_with(*lat, "streaming.inplace", {"force.uniform", "force.static"});
        const md::ActiveSet active = md::resolve(reg, cfg.modules);
        const md::ModelRegistry mreg = md::build_registry(active, cfg);
        const md::FieldSpec* f = mreg.fields.find("force_static");
        REQUIRE(f != nullptr);
        CHECK(f->elem == md::Elem::f32);
        CHECK(f->components == 3u);
        CHECK(f->kind == md::FieldKind::vector);
        CHECK(f->halo == md::HaloMode::none);
        CHECK(f->persistence == md::Persistence::checkpointed);
        CHECK(f->mirror == md::Mirror::mirrored);
        const md::Module* m = reg.find("force.static");
        REQUIRE(m != nullptr);
        REQUIRE(m->fields.size() == 1);
        CHECK(m->fields[0].name == "force_static");
        CHECK(m->fields[0].si_exponents == std::array<std::int32_t, 4>{-2, -2, 1, 0});
        CHECK(m->fields[0].force);
        CHECK(m->provides == std::vector<std::string>{"force:f"});
    }
    const md::ModelConfig plain = config(kD3Q19, "streaming.inplace", md::WallMode::one_step);
    const md::ModelRegistry mreg = md::build_registry(md::resolve(reg, plain.modules), plain);
    CHECK(mreg.fields.find("force_static") == nullptr);
}

TEST_CASE("force.static: stage 5 holds uniform_force.clh and then static_force.clh, in either listing order; srt_collide.clh is selected and F declared") {
    const md::ModuleRegistry reg = registry_with();
    const std::string uniform = "/* force.uniform: uniform_force.clh */";
    const std::string stat = "/* force.static: static_force.clh */";
    for (const Lat* lat : {&kD2Q9, &kD3Q19}) {
        for (const char* streaming : {"streaming.inplace", "streaming.two_array"}) {
            for (const std::vector<std::string>& forces : {std::vector<std::string>{"force.uniform", "force.static"}, std::vector<std::string>{"force.static", "force.uniform"}}) {
                INFO(lat->module << " " << streaming << " listing " << forces[0] << " first");
                const md::ProgramSource ps = md::assemble(reg, config_with(*lat, streaming, forces));
                const std::string st5 = stage5_of(ps);
                REQUIRE_FALSE(st5.empty());
                const std::size_t a = st5.find(uniform), b = st5.find(stat);
                REQUIRE(a != std::string::npos);
                REQUIRE(b != std::string::npos);
                CHECK(a < b);
                CHECK(count_of(st5, uniform) == 1);
                CHECK(count_of(st5, stat) == 1);
                for (int a_ = 0; a_ < 3; ++a_) CHECK(has(st5, "F[" + std::to_string(a_) + "] += FIELD_READ_C(force_static, n, " + std::to_string(a_) + ");"));
                const std::string k = kernel_text(ps, "fused_main_lean");
                CHECK(has(k, "/* collision.srt: srt_collide.clh */"));
                CHECK_FALSE(has(k, "srt_collide_noforce.clh"));
                CHECK(has(k, "float F[3] = { 0.0f, 0.0f, 0.0f };"));
            }
        }
    }
}

TEST_CASE("force.static alone: the same selection without uniform_force.clh") {
    const md::ModuleRegistry reg = registry_with();
    for (const Lat* lat : {&kD2Q9, &kD3Q19}) {
        INFO(lat->module);
        const md::ProgramSource ps = md::assemble(reg, config_with(*lat, "streaming.inplace", {"force.static"}));
        const std::string st5 = stage5_of(ps);
        REQUIRE_FALSE(st5.empty());
        CHECK(has(st5, "/* force.static: static_force.clh */"));
        CHECK_FALSE(has(st5, "uniform_force.clh"));
        const std::string k = kernel_text(ps, "fused_main_lean");
        CHECK(has(k, "/* collision.srt: srt_collide.clh */"));
        CHECK_FALSE(has(k, "srt_collide_noforce.clh"));
        CHECK(has(k, "float F[3] = { 0.0f, 0.0f, 0.0f };"));
        CHECK(has(k, "fld_force_static"));
    }
}

TEST_CASE("without a force module the force variant of the collide fragment is not selected") {
    const md::ModuleRegistry reg = registry_with();
    const md::ProgramSource ps = md::assemble(reg, config_with(kD3Q19, "streaming.inplace", {}));
    const std::string k = kernel_text(ps, "fused_main_lean");
    CHECK(has(k, "srt_collide_noforce.clh"));
    CHECK_FALSE(has(k, "force_static"));
    CHECK(stage5_of(ps).find("/* force.") == std::string::npos);
}
