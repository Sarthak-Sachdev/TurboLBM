#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm_m17b;

namespace {

const char* kDensityLabel = "/* boundary.wall_density_local: wall_density.clh */";
const char* kLocalLabel = "/* boundary.moving_wall: moving_wall_incoming_local.clh */";
const char* kReferenceLabel = "/* boundary.moving_wall: moving_wall_incoming.clh */";
const char* kEquilibriumMomentsLabel = "/* boundary.equilibrium: equilibrium_moments.clh */";
const char* kEquilibriumOutgoingLabel = "/* boundary.equilibrium: equilibrium_outgoing.clh */";
const char* kDensityStatement = "f.rho_w = s + 1.0f;";
const char* kLocalStatement = "f.pop[k] = f.pop[k] - 6.0f * W[k] * f.rho_w * cu;";
const char* kReferenceStatement = "f.pop[k] = f.pop[k] - 6.0f * W[k] * cu;";

std::vector<std::string> field_write_body(const std::string& kernel) {
    const std::vector<std::string> lines = split_lines(kernel);
    std::size_t open = lines.size();
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (has(lines[i], "output.fields: gen:field_write")) open = i;
    std::vector<std::string> body;
    if (open == lines.size()) return body;
    const std::size_t indent = lines[open].find_first_not_of(' ');
    for (std::size_t i = open + 1; i < lines.size(); ++i) {
        if (trim(lines[i]) == "}" && lines[i].find_first_not_of(' ') == indent) return body;
        body.push_back(trim(lines[i]));
    }
    return {};
}

const std::vector<std::string> kLocalModules = {"boundary.moving_wall", "boundary.wall_density_local"};
const std::vector<std::string> kLocalModulesReversed = {"boundary.wall_density_local", "boundary.moving_wall"};

}

TEST_CASE("stage 3 order: option local selects wall_density before moving_wall_incoming_local and not moving_wall_incoming; option reference the reverse selection") {
    const md::ModuleRegistry reg = registry_with();
    for (const Lat* lat : {&kD2Q9, &kD3Q19})
        for (const char* gen : {"streaming.inplace", "streaming.two_array"})
            for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
                INFO(lat->module << " " << gen << " " << wall_name(wall));
                for (const std::vector<std::string>& mods : {kLocalModules, kLocalModulesReversed}) {
                    INFO("modules " << mods[0] << ", " << mods[1]);
                    const md::ProgramSource ps = md::assemble(reg, config(*lat, gen, wall, mods));
                    const std::string body = kernel_text(ps, "fused_main_lean");
                    REQUIRE_FALSE(body.empty());
                    const std::size_t density = body.find(kDensityLabel), local = body.find(kLocalLabel);
                    REQUIRE(density != std::string::npos);
                    REQUIRE(local != std::string::npos);
                    CHECK(density < local);
                    CHECK(count_of(body, kDensityLabel) == 1u);
                    CHECK(count_of(body, kLocalLabel) == 1u);
                    CHECK_FALSE(has(body, kReferenceLabel));
                    CHECK(has(body, kDensityStatement));
                    CHECK(has(body, kLocalStatement));
                    CHECK_FALSE(has(body, kReferenceStatement));
                    const std::size_t moments = body.find("/* " + std::string(lat->module) + ": moments.clh */");
                    REQUIRE(moments != std::string::npos);
                    CHECK(local < moments);
                }
                const md::ProgramSource ref = md::assemble(reg, config(*lat, gen, wall, {"boundary.moving_wall"}));
                const std::string body = kernel_text(ref, "fused_main_lean");
                CHECK(count_of(body, kReferenceLabel) == 1u);
                CHECK_FALSE(has(body, kLocalLabel));
                CHECK_FALSE(has(body, kDensityLabel));
                CHECK(has(body, kReferenceStatement));
                CHECK_FALSE(has(body, kLocalStatement));
                CHECK_FALSE(has(body, kDensityStatement));
            }
}

TEST_CASE("without boundary.moving_wall no text of these files and no moving_adjacent group; with it the group is one bit wide") {
    const md::ModuleRegistry reg = registry_with();
    for (const Lat* lat : {&kD2Q9, &kD3Q19}) {
        INFO(lat->module);
        for (const std::vector<std::string>& extra : {std::vector<std::string>{}, std::vector<std::string>{"boundary.equilibrium"}}) {
            const md::ModelConfig cfg = config(*lat, "streaming.inplace", md::WallMode::one_step, extra);
            const md::ProgramSource ps = md::assemble(reg, cfg);
            for (const char* absent : {kDensityLabel, kLocalLabel, kReferenceLabel, kDensityStatement, kLocalStatement, kReferenceStatement, "moving_adjacent", "MOVING_ADJACENT"})
                CHECK_FALSE(has(ps.text, absent));
            const md::ActiveSet active = md::resolve(reg, cfg);
            const md::ModelRegistry registry = md::build_registry(active, cfg);
            CHECK(registry.celltypes.find("moving_adjacent") == nullptr);
            CHECK(registry.celltypes.find("kind") != nullptr);
        }
        for (const std::vector<std::string>& mods : {std::vector<std::string>{"boundary.moving_wall"}, kLocalModules}) {
            const md::ModelConfig cfg = config(*lat, "streaming.inplace", md::WallMode::one_step, mods);
            const md::ActiveSet active = md::resolve(reg, cfg);
            const md::ModelRegistry registry = md::build_registry(active, cfg);
            const md::BitGroup* g = registry.celltypes.find("moving_adjacent");
            REQUIRE(g != nullptr);
            CHECK(g->width == 1u);
            REQUIRE(g->values.size() == 2u);
            CHECK(g->values[0] == "clear");
            CHECK(g->values[1] == "set");
            CHECK(g->module == "boundary.moving_wall");
            const md::BitGroup* kind = registry.celltypes.find("kind");
            REQUIRE(kind != nullptr);
            CHECK(kind->width == 3u);
            CHECK((g->mask() & kind->mask()) == 0u);
        }
    }
}

TEST_CASE("boundary.wall_density_local alone is E_REQUIRES naming boundary.moving_wall") {
    const md::ModuleRegistry reg = registry_with();
    for (const char* gen : {"streaming.inplace", "streaming.two_array"}) {
        INFO(gen);
        bool thrown = false;
        try {
            (void)md::assemble(reg, config(kD3Q19, gen, md::WallMode::one_step, {"boundary.wall_density_local"}));
        } catch (const md::AssemblyError& e) {
            thrown = true;
            CHECK((e.code() == md::ErrorCode::E_REQUIRES));
            CHECK(e.module() == "boundary.wall_density_local");
            CHECK(has(e.what(), "boundary.moving_wall"));
        }
        CHECK(thrown);
    }
}

TEST_CASE("with boundary.equilibrium: the field write is guarded by if (!f.prescribed), without it unchanged; the equilibrium fragments are present") {
    const md::ModuleRegistry reg = registry_with();
    for (const Lat* lat : {&kD2Q9, &kD3Q19})
        for (const char* gen : {"streaming.inplace", "streaming.two_array"})
            for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
                INFO(lat->module << " " << gen << " " << wall_name(wall));
                const md::ProgramSource plain = md::assemble(reg, config(*lat, gen, wall, {"boundary.moving_wall"}));
                const md::ProgramSource with = md::assemble(reg, config(*lat, gen, wall, {"boundary.equilibrium"}));
                for (const char* kernel : {"fused_main_writing", "fused_main_moments"}) {
                    INFO("kernel " << kernel);
                    const std::vector<std::string> unguarded = field_write_body(kernel_text(plain, kernel));
                    const std::vector<std::string> guarded = field_write_body(kernel_text(with, kernel));
                    REQUIRE(unguarded.size() == 1u + lat->dim);
                    for (const std::string& l : unguarded) CHECK_FALSE(has(l, "prescribed"));
                    REQUIRE(guarded.size() == unguarded.size() + 2u);
                    CHECK(guarded.front() == "if (!f.prescribed) {");
                    CHECK(guarded.back() == "}");
                    for (std::size_t i = 0; i < unguarded.size(); ++i) CHECK(guarded[i + 1] == unguarded[i]);
                }
                const std::string body = kernel_text(with, "fused_main_lean");
                CHECK(count_of(body, kEquilibriumMomentsLabel) == 1u);
                CHECK(count_of(body, kEquilibriumOutgoingLabel) == 1u);
                CHECK(has(body, "f.prescribed = true;"));
                CHECK_FALSE(has(kernel_text(plain, "fused_main_lean"), kEquilibriumMomentsLabel));
            }
}
