#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "model/registry/registry.hpp"

using namespace turbolbm_m17b;

namespace {

const char* kIncomingLabel = "/* boundary.pressure: pressure_incoming.clh */";
const char* kObserveLabel = "/* boundary.pressure: pressure_observe.clh */";
const char* kDensityLabel = "/* boundary.wall_density_local: wall_density.clh */";
const char* kLocalLabel = "/* boundary.moving_wall: moving_wall_incoming_local.clh */";
const char* kReferenceLabel = "/* boundary.moving_wall: moving_wall_incoming.clh */";

const char* kUpdateStatement = "f.pop[k] = -f.pop[k] + 2.0f * W[k] * (rw - 1.0f) + 2.0f * W[k] * rw * (4.5f * cu * cu - 1.5f * uu);";
const char* kFindIncoming = "e = sparse_find(outlet_u_prev, n);";
const char* kFindObserve = "const int e = sparse_find(outlet_u_prev, n);";
const char* kWriteStatement = "FIELD_WRITE_C(outlet_u_prev, e, 2, f.u[2]);";

template <class F>
void expect_requires_pressure(F&& call) {
    bool thrown = false;
    try {
        call();
    } catch (const md::AssemblyError& e) {
        thrown = true;
        CHECK((e.code() == md::ErrorCode::E_REQUIRES));
        CHECK(e.module() == "boundary.pressure");
        CHECK(has(e.what(), "boundary.pressure"));
        CHECK(has(e.what(), "one_step:f"));
    }
    CHECK(thrown);
}

const std::vector<std::vector<std::string>> kLocalOrders = {
    {"boundary.pressure", "boundary.moving_wall", "boundary.wall_density_local"},
    {"boundary.wall_density_local", "boundary.moving_wall", "boundary.pressure"},
    {"boundary.moving_wall", "boundary.pressure", "boundary.wall_density_local"},
};
const std::vector<std::vector<std::string>> kReferenceOrders = {
    {"boundary.pressure", "boundary.moving_wall"},
    {"boundary.moving_wall", "boundary.pressure"},
};

}

TEST_CASE("implicit is rejected: E_REQUIRES naming boundary.pressure and one_step:f; with one_step it assembles; the registry has outlet_u_prev (sparse, 3 components)") {
    const md::ModuleRegistry reg = registry_with();
    const md::Module* pressure = reg.find("boundary.pressure");
    REQUIRE(pressure != nullptr);
    {
        std::vector<std::string> want = {"boundary.wall", "velocity:f", "one_step:f"}, got = pressure->requires_;
        std::sort(want.begin(), want.end());
        std::sort(got.begin(), got.end());
        CHECK(got == want);
    }
    for (const Lat* lat : {&kD2Q9, &kD3Q19, &kD3Q27})
        for (const char* gen : {"streaming.inplace", "streaming.two_array"}) {
            INFO(lat->module << " " << gen);
            const md::ModelConfig one = config(*lat, gen, md::WallMode::one_step, {"boundary.pressure"});
            const md::ModelConfig imp = config(*lat, gen, md::WallMode::implicit, {"boundary.pressure"});
            CHECK_NOTHROW((void)md::assemble(reg, one));
            expect_requires_pressure([&] { (void)md::assemble(reg, imp); });
            expect_requires_pressure([&] { (void)md::resolve(reg, imp); });
            expect_requires_pressure([&] { (void)md::assemble(reg, config(*lat, gen, md::WallMode::implicit, {"boundary.moving_wall", "boundary.pressure"})); });
            CHECK_NOTHROW((void)md::assemble(reg, config(*lat, gen, md::WallMode::implicit, {"boundary.moving_wall"})));
        }

    for (const Lat* lat : {&kD2Q9, &kD3Q19}) {
        INFO(lat->module);
        const md::ModelConfig cfg = config(*lat, "streaming.inplace", md::WallMode::one_step, {"boundary.pressure"});
        const md::ActiveSet active = md::resolve(reg, cfg);
        const md::ModelRegistry registry = md::build_registry(active, cfg);
        const md::FieldSpec* f = registry.fields.find("outlet_u_prev");
        REQUIRE(f != nullptr);
        CHECK((f->kind == md::FieldKind::sparse));
        CHECK(f->components == 3u);
        CHECK((f->elem == md::Elem::f32));
        CHECK((f->halo == md::HaloMode::none));
        CHECK((f->persistence == md::Persistence::checkpointed));
        CHECK(f->module == "boundary.pressure");
        CHECK(f->initial == "u");
        REQUIRE(f->entries.has_value());
        CHECK(f->entries->cls == "kind:fluid");
        CHECK(f->entries->near == "kind:pressure");
        CHECK(f->entries->stencil == "lattice(f)");
        const md::ModelConfig plain = config(*lat, "streaming.inplace", md::WallMode::one_step);
        const md::ModelRegistry without = md::build_registry(md::resolve(reg, plain), plain);
        CHECK(without.fields.find("outlet_u_prev") == nullptr);
        CHECK(registry.fields.bytes_per_cell() == without.fields.bytes_per_cell());
    }
}

TEST_CASE("stage 3 order with pressure: local gives pressure_incoming, wall_density, moving_wall_incoming_local; reference gives pressure_incoming before moving_wall_incoming; observe in lean and writing, not in moments-only") {
    const md::ModuleRegistry reg = registry_with();
    for (const Lat* lat : {&kD2Q9, &kD3Q19})
        for (const char* gen : {"streaming.inplace", "streaming.two_array"}) {
            INFO(lat->module << " " << gen);
            const std::string moments = "/* " + std::string(lat->module) + ": moments.clh */";
            for (const std::vector<std::string>& mods : kLocalOrders) {
                INFO("modules " << mods[0] << ", " << mods[1] << ", " << mods[2]);
                const md::ProgramSource ps = md::assemble(reg, config(*lat, gen, md::WallMode::one_step, mods));
                for (const char* kernel : {"fused_main_lean", "fused_main_writing", "fused_main_moments"}) {
                    INFO("kernel " << kernel);
                    const std::string body = kernel_text(ps, kernel);
                    REQUIRE_FALSE(body.empty());
                    const std::size_t pressure = body.find(kIncomingLabel), density = body.find(kDensityLabel), local = body.find(kLocalLabel), mom = body.find(moments);
                    REQUIRE(pressure != std::string::npos);
                    REQUIRE(density != std::string::npos);
                    REQUIRE(local != std::string::npos);
                    REQUIRE(mom != std::string::npos);
                    CHECK(pressure < density);
                    CHECK(density < local);
                    CHECK(local < mom);
                    CHECK(count_of(body, kIncomingLabel) == 1u);
                    CHECK_FALSE(has(body, kReferenceLabel));
                }
            }
            for (const std::vector<std::string>& mods : kReferenceOrders) {
                INFO("modules " << mods[0] << ", " << mods[1]);
                const md::ProgramSource ps = md::assemble(reg, config(*lat, gen, md::WallMode::one_step, mods));
                const std::string body = kernel_text(ps, "fused_main_lean");
                const std::size_t pressure = body.find(kIncomingLabel), reference = body.find(kReferenceLabel), mom = body.find(moments);
                REQUIRE(pressure != std::string::npos);
                REQUIRE(reference != std::string::npos);
                CHECK(pressure < reference);
                CHECK(reference < mom);
                CHECK_FALSE(has(body, kDensityLabel));
                CHECK_FALSE(has(body, kLocalLabel));
            }
            {
                const md::ProgramSource ps = md::assemble(reg, config(*lat, gen, md::WallMode::one_step, {"boundary.pressure"}));
                for (const char* kernel : {"fused_main_lean", "fused_main_writing", "fused_main_moments"}) {
                    INFO("kernel " << kernel);
                    const std::string body = kernel_text(ps, kernel);
                    CHECK(count_of(body, kIncomingLabel) == 1u);
                    CHECK(has(body, kUpdateStatement));
                    CHECK(has(body, kFindIncoming));
                    const bool observed = std::string(kernel) != "fused_main_moments";
                    CHECK(count_of(body, kObserveLabel) == (observed ? 1u : 0u));
                    CHECK(has(body, kFindObserve) == observed);
                    CHECK(has(body, kWriteStatement) == observed);
                    if (observed) {
                        CHECK(body.find(kIncomingLabel) < body.find(moments));
                        CHECK(body.find(moments) < body.find(kObserveLabel));
                    }
                }
                const std::string helper = std::string(gen) == "streaming.inplace" ? "#define f_wall_adjacent(ct) CELL_HAS(ct, wall_adjacent)" : "#define f_wall_adjacent(ct) ((void)(ct), true)";
                CHECK(has(ps.text, helper));
                const md::ProgramSource plain = md::assemble(reg, config(*lat, gen, md::WallMode::one_step, {"boundary.moving_wall"}));
                for (const char* absent : {kIncomingLabel, kObserveLabel, "outlet_u_prev", "sparse_find"}) CHECK_FALSE(has(plain.text, absent));
            }
        }
}
