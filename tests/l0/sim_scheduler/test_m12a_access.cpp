#include <doctest/doctest.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "model/assembler/access.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/internal.hpp"
#include "model/assembler/order.hpp"
#include "model/program/program.hpp"

using namespace turbolbm::model;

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

    static ModelConfig config(WallMode wall, Elem storage) {
        ModelConfig c;
        c.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
        c.storage["f"] = storage;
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
    SixPlan(WallMode wall, Elem storage)
        : reg(load()), cfg(config(wall, storage)), fe(make_front_end(cfg)), hooks(production_hooks(*fe)),
          active(resolve(reg, cfg.modules)), mreg(build_registry(active, cfg)), plan{cfg, active, mreg, {}, {}} {
        build_plan(reg, hooks, plan, extra);
        order_fragments(reg, plan, extra);
        fill_usage(plan, extra);
    }
    SixPlan(const SixPlan&) = delete;
    SixPlan& operator=(const SixPlan&) = delete;
};

bool has(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

}

TEST_CASE("guard: program_access gives the records of pass_accesses, four configurations of the six core modules") {
    for (const Elem storage : {Elem::f32, Elem::f16s})
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
            CAPTURE(static_cast<int>(storage));
            CAPTURE(static_cast<int>(wall));
            SixPlan sp(wall, storage);
            const std::vector<PassAccess> want = pass_accesses(sp.reg, sp.plan, sp.extra);
            const ProgramAccess got = program_access(sp.reg, sp.cfg);

            REQUIRE(got.passes.size() == want.size());
            for (std::size_t i = 0; i < want.size(); ++i) {
                CAPTURE(want[i].name);
                const PassAccess& a = got.passes[i];
                const PassAccess& b = want[i];
                CHECK(a.name == b.name);
                CHECK(a.module == b.module);
                CHECK(a.fused == b.fused);
                CHECK(a.order_independent == b.order_independent);
                CHECK(a.after == b.after);
                CHECK(a.before == b.before);
                REQUIRE(a.uses.size() == b.uses.size());
                for (std::size_t j = 0; j < b.uses.size(); ++j) {
                    CHECK(a.uses[j].field == b.uses[j].field);
                    CHECK(a.uses[j].part == b.uses[j].part);
                    CHECK(a.uses[j].write == b.uses[j].write);
                    CHECK(a.uses[j].where.neighbours == b.uses[j].where.neighbours);
                    CHECK(a.uses[j].where.offsets.size() == b.uses[j].where.offsets.size());
                }
            }

            const auto find = [&](const std::string& n) -> const PassAccess* {
                for (const PassAccess& p : got.passes)
                    if (p.name == n) return &p;
                return nullptr;
            };
            const auto reads_lattice = [](const PassAccess& p, const std::string& field, const std::string& part) {
                for (const FieldUse& u : p.uses)
                    if (!u.write && u.field == field && u.part == part && u.where.neighbours && u.where.offsets.size() == 18u) return true;
                return false;
            };
            const PassAccess* fused = find("main");
            const PassAccess* tag = find("wall_adjacent_tag");
            const PassAccess* init = find("init");
            REQUIRE(fused != nullptr);
            REQUIRE(tag != nullptr);
            REQUIRE(init != nullptr);
            CHECK(fused->fused);
            CHECK(reads_lattice(*fused, "celltype", "kind") == (wall == WallMode::one_step));
            CHECK(reads_lattice(*tag, "celltype", "kind"));
            CHECK(reads_lattice(*init, "celltype", "kind"));
            CHECK(reads_lattice(*init, "rho", ""));
            CHECK(reads_lattice(*init, "u", ""));

            CHECK(fused->phases.empty());
            CHECK(tag->phases == std::vector<PassPhase>{PassPhase::finalise, PassPhase::geometry});
            CHECK(init->phases == std::vector<PassPhase>{PassPhase::finalise});

            REQUIRE(got.kernels.size() == 2);
            CHECK(got.kernels[0].instance == "main");
            CHECK((got.kernels[0].flavour == Flavour::lean));
            CHECK(got.kernels[0].sets == std::vector<std::string>{"f"});
            CHECK(got.kernels[1].instance == "main");
            CHECK((got.kernels[1].flavour == Flavour::writing));
            CHECK(got.kernels[1].sets == std::vector<std::string>{"f"});
            CHECK_FALSE(has(got.kernels[0].fields_written, "rho"));
            CHECK_FALSE(has(got.kernels[0].fields_written, "u"));
            CHECK(has(got.kernels[1].fields_written, "rho"));
            CHECK(has(got.kernels[1].fields_written, "u"));
            for (std::size_t k = 0; k < got.kernels.size(); ++k) {
                CHECK(got.kernels[k].instance == sp.plan.kernels[k].instance);
                CHECK((got.kernels[k].flavour == sp.plan.kernels[k].flavour));
                CHECK(got.kernels[k].fields_written == std::vector<std::string>(sp.plan.kernels[k].fields_written.begin(),
                                                                                  sp.plan.kernels[k].fields_written.end()));
            }

            CHECK_NOTHROW((void)assemble(sp.reg, sp.cfg));
        }
}

TEST_CASE("guard: program_access fails exactly when assemble fails, with the same error") {
    SUBCASE("a missing lattice") {
        ModuleRegistry reg = SixPlan::load();
        ModelConfig cfg = SixPlan::config(WallMode::one_step, Elem::f32);
        cfg.modules.erase(cfg.modules.begin());
        std::string want_what;
        ErrorCode want_code = ErrorCode::E_MANIFEST;
        bool assembled = true;
        try {
            (void)assemble(reg, cfg);
        } catch (const AssemblyError& e) {
            want_what = e.what();
            want_code = e.code();
            assembled = false;
        }
        REQUIRE_FALSE(assembled);
        try {
            (void)program_access(reg, cfg);
            FAIL("program_access accepted a module set that assemble rejects");
        } catch (const AssemblyError& e) {
            CHECK((e.code() == want_code));
            CHECK((e.code() == ErrorCode::E_REQUIRES));
            CHECK(std::string(e.what()) == want_what);
        }
    }
    SUBCASE("an unknown module") {
        ModuleRegistry reg = SixPlan::load();
        ModelConfig cfg = SixPlan::config(WallMode::one_step, Elem::f32);
        cfg.modules.push_back("no.such.module");
        CHECK_THROWS_AS((void)assemble(reg, cfg), AssemblyError);
        try {
            (void)program_access(reg, cfg);
            FAIL("program_access accepted an unknown module");
        } catch (const AssemblyError& e) {
            CHECK((e.code() == ErrorCode::E_UNKNOWN_NAME));
        }
    }
    SUBCASE("a configuration that both accept") {
        ModuleRegistry reg = SixPlan::load();
        const ModelConfig cfg = SixPlan::config(WallMode::implicit, Elem::f32);
        CHECK_NOTHROW((void)assemble(reg, cfg));
        CHECK_NOTHROW((void)program_access(reg, cfg));
    }
}
