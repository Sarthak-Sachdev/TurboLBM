#include "fixture_m12a.hpp"

#include <algorithm>

#include "model/assembler/front_end.hpp"
#include "model/program/program.hpp"
#include "model/registry/registry.hpp"
#include "../assembler/fixture_m11.hpp"

using namespace turbolbm_test_m12a;
using Seq = std::vector<std::string>;

namespace {

const sm::PartUse* find_use(const std::vector<sm::PartUse>& v, const std::string& field, const std::string& part) {
    for (const sm::PartUse& u : v)
        if (u.field == field && u.part == part) return &u;
    return nullptr;
}

const sm::PassNode* find_node(const sm::ProgramGraph& g, const std::string& name) {
    for (const sm::PassNode& p : g.passes)
        if (p.name == name) return &p;
    return nullptr;
}

const sm::FieldNode* find_field(const sm::ProgramGraph& g, const std::string& name) {
    for (const sm::FieldNode& f : g.fields)
        if (f.name == name) return &f;
    return nullptr;
}

}

TEST_CASE("plain flow, both wall modes") {
    for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
        CAPTURE(static_cast<int>(wall));
        const md::ModuleRegistry reg = load_modules();
        const md::ModelConfig cfg = six_modules(wall);
        const sm::ProgramGraph g = sm::program_graph(reg, cfg);

        REQUIRE(g.instances.size() == 1);
        REQUIRE(g.instances[0].size() == 2);
        CHECK((g.instances[0][0].flavour == md::Flavour::lean));
        CHECK((g.instances[0][1].flavour == md::Flavour::writing));
        for (const sm::PassNode& n : g.instances[0]) {
            CHECK(n.name == "main");
            CHECK((n.role == sm::PassRole::fused));
            CHECK(n.sets == Seq{"f"});
            const sm::PartUse* kind = find_use(n.reads, "celltype", "kind");
            if (wall == md::WallMode::one_step) {
                REQUIRE(kind != nullptr);
                CHECK((kind->reach == sm::Reach::neighbours));
            } else {
                CHECK(n.reads.empty());
            }
        }
        REQUIRE(g.sets == Seq{"f"});
        REQUIRE(g.passes.size() == 3);
        const sm::PassNode* tag = find_node(g, "wall_adjacent_tag");
        const sm::PassNode* init = find_node(g, "init");
        REQUIRE(tag != nullptr);
        REQUIRE(init != nullptr);
        CHECK(g.passes[0].name == "wall_adjacent_tag");
        CHECK(g.passes[1].name == "prepare");
        CHECK(g.passes[2].name == "init");
        {
            const sm::PassNode* prepare = find_node(g, "prepare");
            REQUIRE(prepare != nullptr);
            CHECK(prepare->reads.empty());
            const sm::PartUse* wu = find_use(prepare->writes, "u", "");
            REQUIRE(wu != nullptr);
            CHECK((wu->reach == sm::Reach::own));
            CHECK(std::find(prepare->reads_text.begin(), prepare->reads_text.end(), "rho") != prepare->reads_text.end());
            CHECK(std::find(prepare->reads_text.begin(), prepare->reads_text.end(), "u") != prepare->reads_text.end());
            CHECK(prepare->phases == std::vector<md::PassPhase>{md::PassPhase::finalise});
        }
        CHECK(find_use(tag->reads, "celltype", "kind") != nullptr);
        CHECK(find_use(init->reads, "celltype", "kind") != nullptr);
        CHECK(find_use(init->reads, "rho", "") != nullptr);
        CHECK(find_use(init->reads, "u", "") != nullptr);
        for (const sm::PartUse& u : tag->reads) CHECK((u.reach == sm::Reach::neighbours));
        for (const sm::PartUse& u : init->reads) CHECK((u.reach == sm::Reach::neighbours));
        CHECK(tag->phases == std::vector<md::PassPhase>{md::PassPhase::finalise, md::PassPhase::geometry});
        CHECK(init->phases == std::vector<md::PassPhase>{md::PassPhase::finalise});
        CHECK(find_use(tag->writes, "celltype", "wall_adjacent") != nullptr);

        const sm::FieldNode* rho = find_field(g, "rho");
        const sm::FieldNode* u = find_field(g, "u");
        const sm::FieldNode* f = find_field(g, "f");
        const sm::FieldNode* ct = find_field(g, "celltype");
        REQUIRE(rho != nullptr);
        REQUIRE(u != nullptr);
        REQUIRE(f != nullptr);
        REQUIRE(ct != nullptr);
        CHECK(rho->derived);
        CHECK(u->derived);
        CHECK_FALSE(f->derived);
        CHECK((rho->halo == md::HaloMode::read));
        CHECK((f->halo == md::HaloMode::ddf));
        CHECK(std::find(ct->parts.begin(), ct->parts.end(), "kind") != ct->parts.end());
        CHECK(std::find(ct->parts.begin(), ct->parts.end(), "wall_adjacent") != ct->parts.end());
        CHECK(rho->parts == Seq{""});

        sm::Schedule s = sm::make_schedule(g, sm::ScheduleOptions{{"rho", "u"}});
        sm::bind_kernels(s, md::assemble(reg, cfg));

        CHECK(class_names(s) == Seq{"lean", "writing", "writing+halo"});
        CHECK(seq(s.step_class("lean").passes) == Seq{"fused_main_lean", "X{f/ddf}"});
        CHECK(seq(s.step_class("writing").passes) == Seq{"fused_main_writing", "X{f/ddf}"});
        CHECK(seq(s.step_class("writing+halo").passes) == Seq{"fused_main_writing", "X{f/ddf,rho,u}"});
        CHECK(s.moments.empty());
        CHECK(seq(s.setup) == Seq{"X{celltype:kind}", "tag_wall_adjacent", "prepare_f", "X{rho,u}", "init_f", "X{f/ddf}"});

        CHECK((s.step_class("lean").flavour == md::Flavour::lean));
        CHECK((s.step_class("writing").flavour == md::Flavour::writing));
        CHECK((s.step_class("writing+halo").flavour == md::Flavour::writing));
        CHECK_FALSE(s.step_class("lean").halo);
        CHECK_FALSE(s.step_class("writing").halo);
        CHECK(s.step_class("writing+halo").halo);
        CHECK(s.pins.empty());

        for (const char* cls : {"lean", "writing", "writing+halo"}) {
            const auto& p = s.step_class(cls).passes;
            REQUIRE(p.size() == 2);
            CHECK((p[0].role == sm::PassRole::fused));
            CHECK(p[0].name == "main");
            CHECK(parity_text(p[0]) == "f0");
            CHECK((p[1].role == sm::PassRole::exchange));
            CHECK(p[1].name == "exchange");
            CHECK(p[1].kernel.empty());
            CHECK(p[1].domain == "halo");
            CHECK(parity_text(p[1]) == "f1");
            CHECK((p[1].exchange[0].mode == md::HaloMode::ddf));
        }
        const auto& x = s.step_class("writing+halo").passes[1].exchange;
        REQUIRE(x.size() == 3);
        CHECK(x[0].field == "f");
        CHECK(x[1].field == "rho");
        CHECK(x[2].field == "u");
        CHECK((x[1].mode == md::HaloMode::read));
        CHECK(x[1].part.empty());
        REQUIRE(s.sets.size() == 1);
        CHECK(s.sets[0].set == "f");
        CHECK(s.sets[0].phase == 0);

        sm::Schedule plain = sm::make_schedule(g);
        CHECK(class_names(plain) == Seq{"lean", "writing"});
    }
}

TEST_CASE("D052 roles") {
    const md::ModuleRegistry reg = load_modules();
    const md::ModelConfig cfg = six_modules(md::WallMode::one_step);
    const md::ProgramSource ps = md::assemble(reg, cfg);

    int fused = 0, passes = 0, views = 0;
    for (const md::KernelInfo& k : ps.kernels) {
        CAPTURE(k.name);
        if (k.name.rfind("fused_main_", 0) == 0) {
            CHECK((k.role == md::KernelRole::fused));
            ++fused;
        } else if (k.name == "tag_wall_adjacent" || k.name == "init_f" || k.name == "prepare_f") {
            CHECK((k.role == md::KernelRole::pass));
            CHECK(k.instance == (k.name == "init_f" ? "init" : (k.name == "prepare_f" ? "prepare" : "wall_adjacent_tag")));
            ++passes;
        } else if (k.name == "view_incoming_f") {
            CHECK((k.role == md::KernelRole::view));
            ++views;
        }
    }
    CHECK(fused == 2);
    CHECK(passes == 3);
    CHECK(views == 1);

    SUBCASE("a record that has no kernel: bind_kernels throws naming it") {
        sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg));
        sm::ScheduledPass nope;
        nope.name = "nope";
        nope.role = sm::PassRole::pass;
        s.setup.push_back(nope);
        const std::string msg = config_error([&] { sm::bind_kernels(s, ps); });
        CHECK(contains(msg, "nope"));
        CHECK(contains(msg, "bound by role"));
    }
    SUBCASE("the records bind to the kernels of their role, instance and flavour") {
        sm::Schedule s = sm::make_schedule(sm::program_graph(reg, cfg));
        sm::bind_kernels(s, ps);
        CHECK(s.step_class("lean").passes[0].kernel == "fused_main_lean");
        CHECK(s.step_class("writing").passes[0].kernel == "fused_main_writing");
        CHECK(s.moments.empty());
        CHECK(s.setup[1].kernel == "tag_wall_adjacent");
        CHECK(s.setup[2].kernel == "prepare_f");
        CHECK(s.setup[4].kernel == "init_f");
        CHECK(s.setup[0].kernel.empty());
    }
}

TEST_CASE("registry halos") {
    const md::ModuleRegistry reg = load_modules();
    const auto halos = [&](const std::string& lattice) {
        md::ModelConfig cfg = six_modules(md::WallMode::one_step);
        cfg.modules[0] = lattice;
        return md::build_registry(md::resolve(reg, cfg.modules), cfg);
    };
    SUBCASE("D3Q19: faces and edges") {
        const md::ModelRegistry m = halos("lattice.d3q19");
        for (const char* n : {"rho", "u"}) {
            CAPTURE(n);
            const md::FieldSpec* f = m.fields.find(n);
            REQUIRE(f != nullptr);
            CHECK((f->halo == md::HaloMode::read));
            CHECK(f->halo_width == 1);
            CHECK((f->halo_shape == md::HaloShape::faces_edges));
            CHECK((f->persistence == md::Persistence::derived));
        }
    }
    SUBCASE("D3Q27: full") {
        const md::ModelRegistry m = halos("lattice.d3q27");
        for (const char* n : {"rho", "u"}) {
            CAPTURE(n);
            const md::FieldSpec* f = m.fields.find(n);
            REQUIRE(f != nullptr);
            CHECK((f->halo == md::HaloMode::read));
            CHECK(f->halo_width == 1);
            CHECK((f->halo_shape == md::HaloShape::full));
        }
    }
    SUBCASE("D3Q15: full (a velocity has three non-zero components)") {
        const md::ModelRegistry m = halos("lattice.d3q15");
        CHECK((m.fields.find("rho")->halo_shape == md::HaloShape::full));
        CHECK((m.fields.find("u")->halo_shape == md::HaloShape::full));
    }
    SUBCASE("the buffer sizes do not change on an unsplit block") {
        const md::ModelRegistry m = halos("lattice.d3q19");
        CHECK(m.fields.buffer_bytes("rho") == 4u * 8u * 6u * 4u);
        CHECK(m.fields.buffer_bytes("u") == 3u * 4u * 8u * 6u * 4u);
    }
}

TEST_CASE("program_graph from records") {
    using namespace turbolbm_test_m11;
    M11World w;
    Module m = pass_module("m12.r");
    add_pass(m, "R", "cells", {"f:raw", "T"}, {"f:raw", "T2:0"}, {"fused"});
    m.passes[0].phases = {md::PassPhase::step};
    add_pass(m, "Z", "cells", {"T"}, {"T2:1"});
    w.add_enabled(std::move(m));
    const md::Module* mod = w.reg.find("m12.r");
    REQUIRE(mod != nullptr);

    const auto use = [](const std::string& field, const std::string& part, bool write, bool neighbours) {
        md::FieldUse u;
        u.field = field;
        u.part = part;
        u.write = write;
        u.where.neighbours = neighbours;
        return u;
    };
    md::ProgramAccess pa;
    md::PassAccess fused;
    fused.name = "main";
    fused.fused = true;
    fused.uses = {use("T", "", false, true), use("T", "", false, false)};
    md::PassAccess r;
    r.name = "R";
    r.module = mod;
    r.uses = {use("T", "", false, true), use("T", "", false, false), use("T2", "0", true, false)};
    r.after = {"fused"};
    r.phases = {md::PassPhase::step};
    md::PassAccess z;
    z.name = "Z";
    z.module = mod;
    z.uses = {use("T", "", false, false), use("T2", "1", true, false)};
    z.phases = {md::PassPhase::finalise};
    pa.passes = {fused, r, z};
    pa.kernels = {{"main", md::Flavour::lean, {"f"}, {"T"}}, {"main", md::Flavour::writing, {"f"}, {"T", "T2"}},
                  {"main", md::Flavour::moments_only, {"f"}, {"T2"}}};

    const sm::ProgramGraph g = sm::program_graph(w.reg, w.cfg, pa);

    const sm::FieldNode* T = find_field(g, "T");
    const sm::FieldNode* f = find_field(g, "f");
    const sm::FieldNode* ct = find_field(g, "celltype");
    REQUIRE(T != nullptr);
    REQUIRE(f != nullptr);
    REQUIRE(ct != nullptr);
    CHECK((T->halo == md::HaloMode::none));
    CHECK_FALSE(T->derived);
    CHECK((f->halo == md::HaloMode::ddf));
    CHECK(std::find(ct->parts.begin(), ct->parts.end(), "mark") != ct->parts.end());
    CHECK(std::find(ct->parts.begin(), ct->parts.end(), "kind") != ct->parts.end());
    CHECK(std::find(ct->parts.begin(), ct->parts.end(), "") == ct->parts.end());
    const sm::FieldNode* rho = find_field(g, "rho");
    if (rho != nullptr) CHECK(rho->derived);

    REQUIRE(g.passes.size() == 2);
    const sm::PassNode& R = g.passes[0];
    CHECK(R.name == "R");
    CHECK(R.module == "m12.r");
    CHECK(R.domain == "cells");
    CHECK((R.role == sm::PassRole::pass));
    CHECK(R.phases == std::vector<md::PassPhase>{md::PassPhase::step});
    CHECK(R.after == Seq{"fused"});
    REQUIRE(R.reads.size() == 1);
    CHECK(R.reads[0].field == "T");
    CHECK((R.reads[0].reach == sm::Reach::neighbours));
    REQUIRE(R.writes.size() == 1);
    CHECK(R.writes[0].field == "T2");
    CHECK(R.writes[0].part == "0");
    CHECK(R.reads_text == Seq{"f:raw", "T"});
    CHECK(R.writes_text == Seq{"f:raw", "T2:0"});
    REQUIRE(R.slots.size() == 1);
    CHECK(R.slots[0].set == "f");
    CHECK((R.slots[0].use == sm::SlotUse::refile));
    const sm::PassNode& Z = g.passes[1];
    CHECK(Z.name == "Z");
    CHECK(Z.reads.empty());
    CHECK(Z.slots.empty());
    CHECK(Z.phases == std::vector<md::PassPhase>{md::PassPhase::finalise});

    REQUIRE(g.instances.size() == 1);
    REQUIRE(g.instances[0].size() == 3);
    const auto& n = g.instances[0];
    CHECK((n[0].flavour == md::Flavour::lean));
    CHECK((n[1].flavour == md::Flavour::writing));
    CHECK((n[2].flavour == md::Flavour::moments_only));
    for (const sm::PassNode& x : n) {
        CHECK(x.name == "main");
        CHECK((x.role == sm::PassRole::fused));
        CHECK(x.sets == Seq{"f"});
        REQUIRE(x.reads.size() == 1);
        CHECK(x.reads[0].field == "T");
        CHECK((x.reads[0].reach == sm::Reach::neighbours));
    }
    REQUIRE(n[0].writes.size() == 1);
    CHECK(n[0].writes[0].field == "T");
    REQUIRE(n[1].writes.size() == 2);
    CHECK(n[1].writes[0].field == "T");
    CHECK(n[1].writes[1].field == "T2");
    REQUIRE(n[2].writes.size() == 1);
    CHECK(n[2].writes[0].field == "T2");
    REQUIRE(n[0].slots.size() == 2);
    CHECK((n[0].slots[0].use == sm::SlotUse::load));
    CHECK((n[0].slots[1].use == sm::SlotUse::store));
    REQUIRE(n[2].slots.size() == 1);
    CHECK((n[2].slots[0].use == sm::SlotUse::load));
    CHECK(n[2].slots[0].set == "f");
}

TEST_CASE("moments sequence") {
    using namespace turbolbm_test_m11;
    M11World w;
    md::ProgramAccess pa;
    md::PassAccess fused;
    fused.name = "main";
    fused.fused = true;
    pa.passes = {fused};
    pa.kernels = {{"main", md::Flavour::lean, {"f"}, {}}, {"main", md::Flavour::writing, {"f"}, {"rho", "u"}},
                  {"main", md::Flavour::moments_only, {"f"}, {"rho", "u"}}};
    const sm::Schedule s = sm::make_schedule(sm::program_graph(w.reg, w.cfg, pa));
    REQUIRE(s.moments.size() == 1);
    CHECK((s.moments[0].role == sm::PassRole::fused));
    CHECK((s.moments[0].flavour == md::Flavour::moments_only));
    CHECK(s.moments[0].name == "main");
    CHECK(parity_text(s.moments[0]) == "f0");
    CHECK(seq(s.moments) == Seq{"main"});
    CHECK(class_names(s) == Seq{"lean", "writing"});
    CHECK(seq(s.step_class("lean").passes) == Seq{"main", "X{f/ddf}"});
    CHECK(seq(s.step_class("writing").passes) == Seq{"main", "X{f/ddf}"});
}
