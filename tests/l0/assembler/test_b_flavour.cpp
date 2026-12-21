#include <doctest/doctest.h>

#include "fixture_b.hpp"

using namespace turbolbm_test_b;

namespace {

bool is_stage8_comment(const std::string& text) {
    const std::string t = trim(text);
    return t.rfind("/* 8 observe", 0) == 0;
}

std::vector<std::string> shared_lines(const ProgramSource& ps, const std::string& name) {
    std::vector<std::string> v;
    bool in_signature = true;
    for (const KernelLine& l : kernel_lines(ps, name)) {
        if (in_signature) {
            in_signature = l.text != "{";
            if (in_signature) continue;
        }
        if (l.mapped && l.origin.module == "output.fields") continue;
        if (is_stage8_comment(l.text)) continue;
        std::string t = l.text;
        for (std::size_t at = t.find(name); at != std::string::npos; at = t.find(name, at)) t.replace(at, name.size(), "<kernel>");
        v.push_back(t);
    }
    return v;
}

struct PlanHolder {
    explicit PlanHolder(const World& w)
        : active(resolve(w.reg, w.cfg.modules)), registry(build_registry(active, w.cfg)), plan{w.cfg, active, registry, {}, {}} {}
    ActiveSet active;
    ModelRegistry registry;
    ProgramPlan plan;
};

}

TEST_CASE("flavour text: lean and writing agree except head, output spans and the stage-8 comment") {
    World w(a1_modules_b());
    enable_output(w, {"rho", "u"});
    const auto ps = run_real(w);
    const auto lean = shared_lines(ps, "fused_main_lean");
    const auto writing = shared_lines(ps, "fused_main_writing");
    REQUIRE(lean.size() > 20u);
    CHECK(lean == writing);

    const std::string lk = kernel_text(ps.text, "fused_main_lean");
    const std::string wk = kernel_text(ps.text, "fused_main_writing");
    CHECK(contains(wk, "FIELD_WRITE(rho, n, f.rho);"));
    CHECK(contains(wk, "FIELD_WRITE_C(u, n, 0, f.u[0]);"));
    CHECK(contains(wk, "FIELD_WRITE_C(u, n, 1, f.u[1]);"));
    CHECK(contains(wk, "FIELD_WRITE_C(u, n, 2, f.u[2]);"));
    CHECK_FALSE(contains(wk, "FIELD_WRITE_C(u, n, 3,"));
    CHECK_FALSE(contains(lk, "FIELD_WRITE"));
    CHECK_FALSE(contains(lk, "fld_rho"));
    CHECK_FALSE(contains(lk, "fld_u"));
    CHECK(pos_of(wk, "/* 7 equilibrium") < pos_of(wk, "FIELD_WRITE(rho, n, f.rho);"));
    CHECK(pos_of(wk, "FIELD_WRITE(rho, n, f.rho);") < pos_of(wk, "/* 9 relaxation"));
    const auto org = origins(ps);
    const auto lines = split_lines(ps.text);
    int mapped = 0;
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (contains(lines[i], "FIELD_WRITE(rho, n, f.rho);") || contains(lines[i], "FIELD_WRITE_C(u, n, 2, f.u[2]);")) {
            REQUIRE(org[i].has_value());
            CHECK(org[i]->module == "output.fields");
            ++mapped;
        }
    CHECK(mapped == 2);
}

TEST_CASE("flavour text: derived_outputs = {rho} writes no velocity") {
    World w(a1_modules_b({"rho"}));
    enable_output(w, {"rho"});
    const auto ps = run_real(w);
    const std::string wk = kernel_text(ps.text, "fused_main_writing");
    CHECK(contains(wk, "FIELD_WRITE(rho, n, f.rho);"));
    CHECK_FALSE(contains(wk, "FIELD_WRITE_C"));
    CHECK_FALSE(contains(wk, "fld_u"));
    for (const KernelArg& a : kernel_info(ps, "fused_main_writing").args) CHECK(a.name != "fld_u");
    bool has_rho = false;
    for (const KernelArg& a : kernel_info(ps, "fused_main_writing").args) has_rho = has_rho || a.name == "fld_rho";
    CHECK(has_rho);
    CHECK(shared_lines(ps, "fused_main_lean") == shared_lines(ps, "fused_main_writing"));
}

TEST_CASE("flavour text: without the output module the writing kernel equals the lean one") {
    World w;
    const auto ps = run_real(w);
    CHECK(shared_lines(ps, "fused_main_lean") == shared_lines(ps, "fused_main_writing"));
    CHECK_FALSE(contains(ps.text, "FIELD_WRITE("));
}

TEST_CASE("output module: shape of the module and its fragment") {
    ModelConfig c;
    c.derived_outputs = {"rho", "u"};
    const Module m = output_fields_module(c, "f");
    CHECK(m.name == "output.fields");
    REQUIRE(m.generator.has_value());
    CHECK(*m.generator == "field_write");
    REQUIRE(m.fragments.size() == 1u);
    const FragmentDecl& f = m.fragments[0];
    CHECK((f.stage == Stage::observe));
    CHECK(f.set == "f");
    CHECK_FALSE(f.file.has_value());
    CHECK((f.flavours == FlavourSet{0b110}));
    REQUIRE(f.reads.size() == 3u);
    CHECK(f.reads[0].text == "f.rho");
    CHECK(f.reads[1].text == "f.u");
    CHECK(f.reads[2].text == "f.prescribed");
    REQUIRE(f.writes.size() == 2u);
    CHECK(f.writes[0].name == "rho");
    CHECK(f.writes[1].name == "u");
    CHECK(field_write_generator().name() == "field_write");
}

TEST_CASE("flavour rules: lean, writing and moments-only") {
    World w;
    const PlanHolder ph(w);
    const FlavourRule lean = flavour_rule(Flavour::lean, ph.plan);
    CHECK(lean.suffix == "lean");
    CHECK((lean.last == Stage::store));
    CHECK_FALSE(lean.populations_const);
    const FlavourRule writing = flavour_rule(Flavour::writing, ph.plan);
    CHECK(writing.suffix == "writing");
    CHECK((writing.last == Stage::store));
    CHECK_FALSE(writing.populations_const);
    const FlavourRule mom = flavour_rule(Flavour::moments_only, ph.plan);
    CHECK(mom.suffix == "moments");
    CHECK((mom.last == Stage::observe));
    CHECK(mom.populations_const);
    const auto fe = make_front_end(w.cfg);
    CHECK(fe->flavour(Flavour::lean, ph.plan).suffix == "lean");
    CHECK(fe->flavour(Flavour::moments_only, ph.plan).populations_const);
}

TEST_CASE("accessors: field macros and per-field accessors") {
    World w(a1_modules_b());
    enable_output(w, {"rho", "u"});
    const auto ps = run_real(w);
    const std::string t = squash(ps.text);
    CHECK(contains(t, "#define FIELD_READ(name, cell) FR_##name(cell)"));
    CHECK(contains(t, "#define FIELD_WRITE(name, cell, v) FW_##name(cell, v)"));
    CHECK(contains(t, "#define FIELD_WRITE_C(name, cell, c, v) FWC_##name(cell, c, v)"));
    CHECK(contains(t, "#define FR_celltype(c)"));
    CHECK(contains(t, "fld_celltype_ld(fld_celltype, (ulong)(c))"));
    CHECK(contains(t, "#define FW_rho(c, v)"));
    CHECK(contains(t, "fld_rho_st(fld_rho, (ulong)(c)"));
    CHECK(contains(t, "#define FWC_u(c, k, v)"));
    CHECK(contains(t, "fld_u_st(fld_u, (ulong)(k) * N_PAD + (ulong)(c)"));
    CHECK(contains(t, "fld_celltype_t"));
    CHECK(contains(t, "pop_f_t"));
    CHECK(count_of(t, "#define FIELD_READ(") == 1u);
}

TEST_CASE("accessors: f16s storage of the population set") {
    World w;
    w.cfg.storage["f"] = Elem::f16s;
    const auto hw = run_real(w);
    CHECK(contains(squash(hw.text), "typedef ushort pop_f_t;"));
    CHECK_FALSE(contains(hw.text, "turbolbm_f16s_dec"));
    World s;
    s.cfg.storage["f"] = Elem::f16s;
    s.cfg.f16s = F16sVariant::software;
    const auto sw = run_real(s);
    CHECK(contains(sw.text, "turbolbm_f16s_dec"));
    CHECK(contains(squash(sw.text), "typedef ushort pop_f_t;"));
}
