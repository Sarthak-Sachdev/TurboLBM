#include "fixture_m12a.hpp"

#include <algorithm>
#include <vector>

using namespace turbolbm_test_m12a;
using Seq = std::vector<std::string>;

namespace {

md::ModelConfig three_flavours(md::WallMode wall) {
    md::ModelConfig cfg = six_modules(wall);
    cfg.flavours = {md::Flavour::lean, md::Flavour::writing, md::Flavour::moments_only};
    return cfg;
}

sm::PassNode finalise_pass(const std::string& name, std::vector<std::string> before = {}) {
    sm::PassNode p;
    p.name = name;
    p.module = "mod." + name;
    p.before = std::move(before);
    return p;
}

}

TEST_CASE("finalisation of plain flow, one_step and implicit") {
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        CAPTURE(static_cast<int>(wall));
        const md::ModuleRegistry reg = load_modules();
        const md::ModelConfig cfg = three_flavours(wall);
        sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg));
        sm::bind_kernels(s, md::assemble(reg, cfg));

        CHECK(seq(s.setup) == Seq{"X{celltype:kind}", "tag_wall_adjacent", "prepare_f", "X{rho,u}", "init_f", "X{f/ddf}", "fused_main_moments"});
        REQUIRE(s.setup.size() == 7);
        const std::size_t shift = 1;

        CHECK((s.setup[0].role == sm::PassRole::exchange));
        REQUIRE(s.setup[0].exchange.size() == 1);
        CHECK(s.setup[0].exchange[0].field == "celltype");
        CHECK(s.setup[0].exchange[0].part == "kind");
        CHECK((s.setup[0].exchange[0].mode == md::HaloMode::read));

        CHECK((s.setup[1].role == sm::PassRole::pass));
        CHECK(s.setup[1].name == "wall_adjacent_tag");
        CHECK(s.setup[1].kernel == "tag_wall_adjacent");

        CHECK((s.setup[2].role == sm::PassRole::pass));
        CHECK(s.setup[2].name == "prepare");
        CHECK(s.setup[2].kernel == "prepare_f");
        CHECK((s.setup[2 + shift].role == sm::PassRole::exchange));
        REQUIRE(s.setup[2 + shift].exchange.size() == 2);
        CHECK(s.setup[2 + shift].exchange[0].field == "rho");
        CHECK(s.setup[2 + shift].exchange[1].field == "u");
        for (const sm::ExchangePart& e : s.setup[2 + shift].exchange) {
            CHECK(e.part.empty());
            CHECK((e.mode == md::HaloMode::read));
        }

        CHECK((s.setup[3 + shift].role == sm::PassRole::pass));
        CHECK(s.setup[3 + shift].name == "init");
        CHECK(s.setup[3 + shift].kernel == "init_f");

        CHECK((s.setup[4 + shift].role == sm::PassRole::exchange));
        REQUIRE(s.setup[4 + shift].exchange.size() == 1);
        CHECK(s.setup[4 + shift].exchange[0].field == "f");
        CHECK(s.setup[4 + shift].exchange[0].part.empty());
        CHECK((s.setup[4 + shift].exchange[0].mode == md::HaloMode::ddf));
        CHECK(parity_text(s.setup[4 + shift]) == "f0");

        const sm::ScheduledPass& m = s.setup[5 + shift];
        CHECK((m.role == sm::PassRole::fused));
        CHECK((m.flavour == md::Flavour::moments_only));
        CHECK(m.name == "main");
        CHECK(m.domain == "cells");
        CHECK(m.kernel == "fused_main_moments");
        CHECK(parity_text(m) == "f0");

        CHECK(seq(s.moments) == Seq{"fused_main_moments"});
        CHECK(class_names(s) == Seq{"lean", "writing"});
        CHECK(seq(s.step_class("lean").passes) == Seq{"fused_main_lean", "X{f/ddf}"});
        CHECK(seq(s.step_class("writing").passes) == Seq{"fused_main_writing", "X{f/ddf}"});
        CHECK(parity_text(s.step_class("lean").passes[0]) == "f0");
        CHECK(parity_text(s.step_class("lean").passes[1]) == "f1");
        CHECK(s.pins.empty());

        sm::Schedule h = sm::make_schedule(sm::program_graph(reg, cfg), sm::ScheduleOptions{{"rho", "u"}});
        sm::bind_kernels(h, md::assemble(reg, cfg));
        CHECK(class_names(h) == Seq{"lean", "writing", "writing+halo"});
        REQUIRE(h.setup.size() >= 2);
        CHECK(pass_text(h.setup.back()) == "X{rho,u}");
        CHECK(seq(h.setup) == Seq{"X{celltype:kind}", "tag_wall_adjacent", "prepare_f", "X{rho,u}", "init_f", "X{f/ddf}", "fused_main_moments", "X{rho,u}"});
    }
}

TEST_CASE("finalisation without a moments-only kernel is unchanged") {
    const md::ModuleRegistry reg = load_modules();
    const md::ModelConfig cfg = six_modules(md::WallMode::one_step);
    sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg));
    sm::bind_kernels(s, md::assemble(reg, cfg));
    CHECK(seq(s.setup) == Seq{"X{celltype:kind}", "tag_wall_adjacent", "prepare_f", "X{rho,u}", "init_f", "X{f/ddf}"});
}

TEST_CASE("finalisation order: sorted finalise passes, then moments-only last") {
    SUBCASE("Q2 before Q1 although Q1 is enabled first") {
        const sm::Schedule s = sm::make_schedule(mock_graph({finalise_pass("Q1"), finalise_pass("Q2", {"Q1"})}));
        CHECK(seq(s.setup) == Seq{"Q2", "Q1", "main"});
        CHECK((s.setup.back().flavour == md::Flavour::moments_only));
        CHECK((s.setup.back().role == sm::PassRole::fused));
        CHECK(parity_text(s.setup.back()) == "f0");
    }
    SUBCASE("a pass with `after` the fused pass is still ahead of the moments-only pass") {
        sm::PassNode f = step_pass("F", {"fused"});
        f.phases = {md::PassPhase::finalise};
        const sm::Schedule s = sm::make_schedule(mock_graph({f}));
        CHECK(seq(s.setup) == Seq{"F", "main"});
    }
    SUBCASE("an instance without a moments-only node appends nothing") {
        sm::ProgramGraph g = mock_graph({finalise_pass("Q1")});
        std::vector<sm::PassNode>& nodes = g.instances[0];
        nodes.erase(std::remove_if(nodes.begin(), nodes.end(), [](const sm::PassNode& n) { return n.flavour == md::Flavour::moments_only; }), nodes.end());
        const sm::Schedule s = sm::make_schedule(g);
        CHECK(seq(s.setup) == Seq{"Q1"});
    }
    SUBCASE("every instance that has a moments-only node contributes one, in instance order") {
        sm::ProgramGraph g = mock_graph({finalise_pass("Q1")});
        g.sets = {"f", "g"};
        g.instances = {fused_instance("A", {"f"}), fused_instance("B", {"g"})};
        const sm::Schedule s = sm::make_schedule(g);
        CHECK(seq(s.setup) == Seq{"Q1", "A", "B"});
        REQUIRE(s.setup.size() == 3);
        CHECK(parity_text(s.setup[1]) == "f0");
        CHECK(parity_text(s.setup[2]) == "g0");
    }
}
