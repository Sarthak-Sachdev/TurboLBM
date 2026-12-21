#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "../modules_core/modules_root.hpp"
#include "base/error.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/core/schedule.hpp"

namespace sm = turbolbm::sim;
namespace md = turbolbm::model;

namespace {

md::ModelConfig six_modules(std::vector<md::Flavour> flavours = {md::Flavour::lean, md::Flavour::writing}) {
    md::ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    cfg.storage["f"] = md::Elem::f32;
    cfg.flavours = std::move(flavours);
    cfg.block = md::BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = md::ParamValue{{1.7}, false};
    return cfg;
}

bool has(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

turbolbm::ErrorKind kind_of_throw(const sm::Schedule& s, const std::string& name) {
    try {
        (void)s.step_class(name);
    } catch (const turbolbm::Error& e) {
        return e.kind();
    }
    FAIL("step_class(" << name << ") did not throw");
    return turbolbm::ErrorKind::Internal;
}

}

TEST_CASE("prototype schedule: setup passes, step classes and unknown class") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = six_modules();
    const md::ProgramSource ps = md::assemble(reg, cfg);
    const md::ActiveSet active = md::resolve(reg, cfg.modules);

    const sm::Schedule sch = sm::prototype_schedule(ps, active, cfg);

    REQUIRE(sch.setup.size() == 3);
    CHECK(sch.setup[0].name == "wall_adjacent_tag");
    CHECK(sch.setup[0].kernel == "tag_wall_adjacent");
    CHECK(sch.setup[0].domain == "cells");
    CHECK(sch.setup[0].reads == std::vector<std::string>{"celltype"});
    CHECK(sch.setup[0].writes == std::vector<std::string>{"celltype:wall_adjacent"});
    CHECK(sch.setup[1].name == "prepare");
    CHECK(sch.setup[1].kernel == "prepare_f");
    CHECK(sch.setup[1].domain == "cells");
    CHECK(sch.setup[1].reads == std::vector<std::string>{"celltype", "rho", "u"});
    CHECK(sch.setup[1].writes == std::vector<std::string>{"u"});
    const std::size_t init_at = 2;
    CHECK(sch.setup[init_at].name == "init");
    CHECK(sch.setup[init_at].kernel == "init_f");
    CHECK(sch.setup[init_at].domain == "cells");
    CHECK(sch.setup[init_at].reads == std::vector<std::string>{"celltype", "rho", "u"});
    CHECK(sch.setup[init_at].writes == std::vector<std::string>{"f"});

    REQUIRE(sch.steps.size() == 2);
    CHECK(sch.steps[0].name == "lean");
    CHECK(sch.steps[1].name == "writing");
    const sm::StepClass& lean = sch.step_class("lean");
    const sm::StepClass& writing = sch.step_class("writing");
    REQUIRE(lean.passes.size() == 1);
    REQUIRE(writing.passes.size() == 1);
    CHECK(lean.passes[0].kernel == "fused_main_lean");
    CHECK(writing.passes[0].kernel == "fused_main_writing");
    CHECK(lean.passes[0].name == "main");
    CHECK(writing.passes[0].name == "main");
    CHECK(lean.passes[0].domain == "cells");
    CHECK(writing.passes[0].domain == "cells");

    CHECK(has(lean.passes[0].reads, "f"));
    CHECK(has(lean.passes[0].reads, "celltype"));
    CHECK(has(lean.passes[0].writes, "f"));
    CHECK_FALSE(has(lean.passes[0].writes, "celltype"));
    CHECK_FALSE(has(lean.passes[0].writes, "rho"));
    CHECK_FALSE(has(lean.passes[0].writes, "u"));
    CHECK(has(writing.passes[0].writes, "f"));
    CHECK(has(writing.passes[0].writes, "rho"));
    CHECK(has(writing.passes[0].writes, "u"));
    for (const sm::ScheduledPass* p : {&lean.passes[0], &writing.passes[0]})
        for (const std::string& r : p->reads) {
            CHECK(r != "parity_f");
            CHECK(r != "omega");
        }

    for (const sm::ScheduledPass& p : sch.setup) {
        const auto it = std::find_if(ps.kernels.begin(), ps.kernels.end(), [&](const md::KernelInfo& k) { return k.name == p.kernel; });
        CHECK(it != ps.kernels.end());
    }
    for (const sm::StepClass& c : sch.steps)
        for (const sm::ScheduledPass& p : c.passes) {
            const auto it = std::find_if(ps.kernels.begin(), ps.kernels.end(), [&](const md::KernelInfo& k) { return k.name == p.kernel; });
            CHECK(it != ps.kernels.end());
        }

    CHECK_THROWS_AS((void)sch.step_class("x"), turbolbm::Error);
    CHECK(kind_of_throw(sch, "x") == turbolbm::ErrorKind::InvalidArgument);
    CHECK(kind_of_throw(sch, "") == turbolbm::ErrorKind::InvalidArgument);
    CHECK(kind_of_throw(sch, "Lean") == turbolbm::ErrorKind::InvalidArgument);
}

TEST_CASE("prototype schedule: the step classes follow cfg.flavours") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = six_modules({md::Flavour::lean});
    const md::ProgramSource ps = md::assemble(reg, cfg);
    const md::ActiveSet active = md::resolve(reg, cfg.modules);

    const sm::Schedule sch = sm::prototype_schedule(ps, active, cfg);
    REQUIRE(sch.steps.size() == 1);
    CHECK(sch.steps[0].name == "lean");
    REQUIRE(sch.step_class("lean").passes.size() == 1);
    CHECK(sch.step_class("lean").passes[0].kernel == "fused_main_lean");
    CHECK(kind_of_throw(sch, "writing") == turbolbm::ErrorKind::InvalidArgument);
    CHECK(sch.setup.size() == 3);
}

TEST_CASE("prototype schedule: a [[pass]] without a kernel in the program is a configuration error naming the pass") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = six_modules();
    const auto fe = md::make_front_end(cfg);
    md::AssemblerHooks hooks;
    hooks.streaming = [](std::string_view n) -> const md::StreamingGenerator* { return n == "streaming.inplace" ? &md::inplace_streaming() : nullptr; };
    hooks.fragments = [](std::string_view n) -> const md::FragmentGenerator* { return n == "field_write" ? &md::field_write_generator() : nullptr; };
    hooks.front = fe.get();
    const md::ProgramSource ps = md::assemble_with(reg, cfg, hooks);
    const md::ActiveSet active = md::resolve(reg, cfg.modules);

    try {
        (void)sm::prototype_schedule(ps, active, cfg);
        FAIL("prototype_schedule accepted a program without the kernel of pass wall_adjacent_tag");
    } catch (const turbolbm::Error& e) {
        CHECK(e.kind() == turbolbm::ErrorKind::Configuration);
        CHECK(std::string(e.what()).find("wall_adjacent_tag") != std::string::npos);
    }
}
