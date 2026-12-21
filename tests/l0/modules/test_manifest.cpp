#include "support.hpp"

#include <string>
#include <vector>

using namespace turbolbm::model;
using turbolbm_test::contains;
using turbolbm_test::expect_error;
using turbolbm_test::manifests_dir;
using turbolbm_test::read_file;

TEST_CASE("manifest: the Appendix A.2 example parses") {
    const auto dir = manifests_dir() / "appendix_a" / "collision.srt";
    const Module m = parse_manifest(dir / "module.toml");

    CHECK(m.name == "collision.srt");
    CHECK(m.requires_ == std::vector<std::string>{"equilibrium:f", "velocity:f"});
    CHECK(m.provides == std::vector<std::string>{"collide:f"});
    CHECK(m.conflicts.empty());
    CHECK_FALSE(m.generator.has_value());
    CHECK(m.fields.empty());
    CHECK(m.sets.empty());
    CHECK(m.celltypes.empty());
    CHECK(m.uses.empty());
    CHECK(m.passes.empty());
    CHECK(m.lagrangian.empty());
    CHECK(m.state.empty());
    CHECK(std::filesystem::equivalent(m.dir, dir));

    REQUIRE(m.params.size() == 1);
    const ParamDecl& p = m.params[0];
    CHECK(p.name == "omega");
    CHECK((p.type == ParamType::f32));
    CHECK(p.len == 1);
    CHECK(p.def.empty());
    REQUIRE(p.range.has_value());
    CHECK((*p.range)[0] == 0.0);
    CHECK((*p.range)[1] == 2.0);
    CHECK(p.pos.line == 6);
    CHECK(contains(p.pos.file, "module.toml"));

    REQUIRE(m.fragments.size() == 2);
    const FragmentDecl& a = m.fragments[0];
    CHECK(a.id == "collision.srt/srt_rate");
    CHECK((a.stage == Stage::relaxation));
    CHECK(a.set == "f");
    REQUIRE(a.file.has_value());
    CHECK(*a.file == "srt_rate.clh");
    CHECK(a.after.empty());
    CHECK(a.before.empty());
    CHECK_FALSE(a.when.has_value());
    CHECK(a.flavours.test(static_cast<size_t>(Flavour::lean)));
    CHECK(a.flavours.test(static_cast<size_t>(Flavour::writing)));
    CHECK(a.flavours.test(static_cast<size_t>(Flavour::moments_only)));
    CHECK(a.pos.line == 11);
    REQUIRE(a.reads.size() == 1);
    CHECK((a.reads[0].kind == Access::Kind::param));
    CHECK(a.reads[0].name == "omega");
    CHECK(a.reads[0].text == "P.omega");
    REQUIRE(a.writes.size() == 1);
    CHECK((a.writes[0].kind == Access::Kind::local));
    CHECK(a.writes[0].set == "f");
    CHECK(a.writes[0].name == "omega");
    CHECK(a.writes[0].text == "f.omega");

    const FragmentDecl& b = m.fragments[1];
    CHECK(b.id == "collision.srt/srt_collide");
    CHECK((b.stage == Stage::collide));
    CHECK(b.set == "f");
    CHECK(*b.file == "srt_collide.clh");
    CHECK(b.pos.line == 18);
    REQUIRE(b.reads.size() == 5);
    const char* const read_text[] = {"f.pop", "f.feq", "f.u", "F", "f.omega"};
    for (size_t i = 0; i < 5; ++i) CHECK(b.reads[i].text == read_text[i]);
    CHECK((b.reads[0].kind == Access::Kind::local));
    CHECK(b.reads[0].set == "f");
    CHECK(b.reads[0].name == "pop");
    CHECK((b.reads[3].kind == Access::Kind::force));
    CHECK((b.reads[4].kind == Access::Kind::local));
    REQUIRE(b.writes.size() == 1);
    CHECK(b.writes[0].text == "f.pop");

    REQUIRE(m.fragment_text.size() == 2);
    CHECK(m.fragment_text.at("srt_rate.clh") == read_file(dir / "srt_rate.clh"));
    CHECK(m.fragment_text.at("srt_collide.clh") == read_file(dir / "srt_collide.clh"));
    CHECK(contains(m.fragment_text.at("srt_rate.clh"), "f.omega = P.omega;"));
}

TEST_CASE("manifest: every table kind round-trips") {
    const auto dir = manifests_dir() / "all_tables";
    const Module m = parse_manifest(dir / "module.toml");

    CHECK(m.name == "all.tables");
    CHECK(m.requires_ == std::vector<std::string>{"lattice:f", "velocity:f"});
    CHECK(m.conflicts == std::vector<std::string>{"other.thing"});
    CHECK(m.provides == std::vector<std::string>{"collide:f", "force:f"});
    CHECK_FALSE(m.generator.has_value());

    REQUIRE(m.params.size() == 4);
    CHECK(m.params[0].name == "omega");
    CHECK((m.params[0].type == ParamType::f32));
    CHECK(m.params[0].len == 1);
    CHECK(m.params[0].def == std::vector<double>{1.5});
    REQUIRE(m.params[0].range.has_value());
    CHECK((*m.params[0].range)[1] == 2.0);
    CHECK(m.params[0].doc == "relaxation rate");
    CHECK(m.params[0].pos.line == 7);
    CHECK(m.params[1].name == "g");
    CHECK((m.params[1].type == ParamType::vec3));
    CHECK(m.params[1].len == 3);
    CHECK(m.params[1].def == std::vector<double>{0.0, 0.0, -0.5});
    CHECK_FALSE(m.params[1].range.has_value());
    CHECK(m.params[1].pos.line == 14);
    CHECK(m.params[2].name == "table");
    CHECK((m.params[2].type == ParamType::f32_array));
    CHECK(m.params[2].len == 4);
    CHECK(m.params[2].def == std::vector<double>{1.0, 2.0, 3.0, 4.0});
    CHECK(m.params[2].doc.empty());
    CHECK((m.params[3].type == ParamType::i32));
    CHECK(m.params[3].def == std::vector<double>{3.0});
    REQUIRE(m.params[3].range.has_value());
    CHECK((*m.params[3].range)[0] == 1.0);

    REQUIRE(m.fields.size() == 4);
    const FieldDecl& rho = m.fields[0];
    CHECK(rho.name == "rho");
    CHECK((rho.element == Elem::f32));
    CHECK((rho.kind == FieldKind::scalar));
    CHECK((rho.mirror == Mirror::mirrored));
    CHECK((rho.halo == HaloMode::read));
    CHECK(rho.halo_width == 2);
    CHECK((rho.halo_shape == HaloShape::faces_edges));
    CHECK((rho.persistence == Persistence::derived));
    REQUIRE(rho.classes.size() == 3);
    CHECK((rho.classes.at("fluid") == ClassUse::output));
    CHECK((rho.classes.at("wall") == ClassUse::unused));
    CHECK((rho.classes.at("boundary") == ClassUse::input));
    CHECK((rho.si_exponents == std::array<int32_t, 4>{-3, 0, 1, 0}));
    CHECK(rho.output);
    CHECK(rho.pos.line == 31);
    const FieldDecl& u = m.fields[1];
    CHECK(u.name == "u");
    CHECK((u.element == Elem::f16s));
    CHECK((u.kind == FieldKind::vector));
    CHECK(u.components == 3);
    CHECK((u.mirror == Mirror::device_only));
    CHECK((u.halo == HaloMode::none));
    CHECK(u.halo_width == 1);
    CHECK((u.halo_shape == HaloShape::faces));
    CHECK((u.persistence == Persistence::checkpointed));
    CHECK(u.classes.empty());
    CHECK((u.si_exponents == std::array<int32_t, 4>{0, 0, 0, 0}));
    CHECK_FALSE(u.output);
    CHECK((m.fields[2].kind == FieldKind::ddf));
    CHECK(m.fields[2].kind_arg == "d3q19");
    CHECK((m.fields[2].halo == HaloMode::ddf));
    CHECK((m.fields[3].kind == FieldKind::scalar));
    CHECK((m.fields[3].element == Elem::u16));

    REQUIRE(m.sets.size() == 1);
    CHECK(m.sets[0].name == "f");
    CHECK(m.sets[0].lattice == "d3q19");
    CHECK((m.sets[0].elem == Elem::f16s));
    CHECK(std::get<double>(m.sets[0].reference) == 1.0);
    CHECK(m.sets[0].pos.line == 68);

    REQUIRE(m.celltypes.size() == 1);
    CHECK(m.celltypes[0].name == "kind");
    CHECK(m.celltypes[0].width == 3);
    CHECK(m.celltypes[0].values == std::vector<std::string>{"fluid", "wall", "moving_wall"});
    CHECK(m.celltypes[0].pos.line == 74);

    REQUIRE(m.fragments.size() == 2);
    const FragmentDecl& f0 = m.fragments[0];
    CHECK(f0.id == "all.tables/frag");
    CHECK((f0.stage == Stage::collide));
    CHECK(f0.set == "f");
    CHECK(*f0.file == "frag.clh");
    CHECK(f0.after == std::vector<std::string>{"other/first", "othermod"});
    CHECK(f0.before == std::vector<std::string>{"last.mod"});
    REQUIRE(f0.when.has_value());
    CHECK(*f0.when == "!force:f");
    CHECK_FALSE(f0.flavours.test(static_cast<size_t>(Flavour::lean)));
    CHECK(f0.flavours.test(static_cast<size_t>(Flavour::writing)));
    REQUIRE(f0.reads.size() == 3);
    CHECK((f0.reads[2].kind == Access::Kind::nb));
    CHECK(f0.reads[2].text == "nb[rho]");
    CHECK(f0.pos.line == 79);
    const FragmentDecl& f1 = m.fragments[1];
    CHECK(f1.id == "all.tables/force");
    CHECK((f1.stage == Stage::force));
    CHECK(f1.set.empty());
    CHECK(f1.after.empty());
    CHECK_FALSE(f1.when.has_value());
    CHECK(f1.flavours.test(static_cast<size_t>(Flavour::lean)));
    CHECK(f1.flavours.test(static_cast<size_t>(Flavour::writing)));
    CHECK(f1.flavours.test(static_cast<size_t>(Flavour::moments_only)));
    REQUIRE(f1.writes.size() == 1);
    CHECK((f1.writes[0].kind == Access::Kind::force));
    CHECK(f1.pos.line == 90);

    REQUIRE(m.uses.size() == 2);
    CHECK(m.uses[0].field == "rho");
    CHECK(m.uses[0].part == "x");
    CHECK(m.uses[0].where == "faces");
    CHECK(m.uses[0].offsets.empty());
    CHECK(m.uses[0].classes == std::vector<std::string>{"fluid", "boundary"});
    CHECK(m.uses[0].pos.line == 95);
    CHECK(m.uses[1].field == "u");
    CHECK(m.uses[1].part.empty());
    CHECK(m.uses[1].where == "offsets");
    CHECK((m.uses[1].offsets == std::vector<std::array<int32_t, 3>>{{1, 0, 0}, {-1, 0, 0}, {0, 0, 2}}));
    CHECK(m.uses[1].classes.empty());

    REQUIRE(m.passes.size() == 1);
    const PassDecl& ps = m.passes[0];
    CHECK(ps.name == "tag");
    CHECK(ps.domain == "particles(markers)");
    REQUIRE(ps.file.has_value());
    CHECK(*ps.file == "pass.clh");
    CHECK(ps.after == std::vector<std::string>{"other/pass"});
    CHECK(ps.before == std::vector<std::string>{"late"});
    REQUIRE(ps.reads.size() == 2);
    CHECK((ps.reads[0].kind == Access::Kind::celltype));
    CHECK((ps.reads[1].kind == Access::Kind::field));
    REQUIRE(ps.writes.size() == 1);
    CHECK((ps.writes[0].kind == Access::Kind::celltype_out));
    CHECK(ps.order_independent);
    CHECK(ps.pos.line == 105);

    REQUIRE(m.lagrangian.size() == 1);
    const LagrangianDecl& lg = m.lagrangian[0];
    CHECK(lg.name == "markers");
    CHECK(lg.ghost_reach == 2);
    CHECK(lg.overflow == "stop");
    CHECK(lg.capacity_param == "n_iter");
    CHECK(lg.attributes.size() == 2);
    CHECK(lg.ghost_attributes.size() == 1);

    CHECK(m.state == std::vector<std::string>{"save_markers", "save_rng"});

    REQUIRE(m.fragment_text.size() == 3);
    CHECK(m.fragment_text.at("frag.clh") == read_file(dir / "frag.clh"));
    CHECK(m.fragment_text.at("force.clh") == read_file(dir / "force.clh"));
    CHECK(m.fragment_text.at("pass.clh") == read_file(dir / "pass.clh"));
}

TEST_CASE("manifest: generator module") {
    const auto dir = manifests_dir() / "generator";
    const Module m = parse_manifest(dir / "module.toml");
    CHECK(m.name == "streaming.inplace");
    REQUIRE(m.generator.has_value());
    CHECK(*m.generator == "streaming.inplace");
    CHECK(m.provides == std::vector<std::string>{"load:f", "store:f"});
    REQUIRE(m.fragments.size() == 2);
    CHECK(m.fragments[0].id == "streaming.inplace/load.f");
    CHECK((m.fragments[0].stage == Stage::load));
    CHECK_FALSE(m.fragments[0].file.has_value());
    CHECK(m.fragments[1].id == "streaming.inplace/store.f");
    CHECK((m.fragments[1].stage == Stage::store));
    CHECK_FALSE(m.fragments[1].file.has_value());
    REQUIRE(m.passes.size() == 1);
    CHECK_FALSE(m.passes[0].file.has_value());
    CHECK(m.passes[0].domain == "cells");
    CHECK(m.fragment_text.empty());

    for (const char* bad : {"gen_with_file", "gen_with_file_pass"}) {
        const auto err = expect_error([&] { parse_manifest(manifests_dir() / "errors" / bad / "module.toml"); });
        CHECK((err.code() == ErrorCode::E_MANIFEST));
        CHECK(err.module() == std::string("bad.") + bad);
        CHECK(err.pos().line == 8);
    }
    const auto err = expect_error(
        [&] { parse_manifest(manifests_dir() / "errors" / "nongen_without_file" / "module.toml"); });
    CHECK((err.code() == ErrorCode::E_MANIFEST));
    CHECK(err.module() == "bad.nongen_without_file");
}

TEST_CASE("manifest errors name module, file and line") {
    struct Case {
        const char* dir;
        const char* module;
        ErrorCode code;
        uint32_t line;
    };
    const Case cases[] = {
        {"unknown_key", "bad.unknown_key", ErrorCode::E_MANIFEST, 8},
        {"unknown_table", "bad.unknown_table", ErrorCode::E_MANIFEST, 5},
        {"unknown_stage", "bad.unknown_stage", ErrorCode::E_MANIFEST, 6},
        {"wrong_type", "bad.wrong_type", ErrorCode::E_MANIFEST, 3},
        {"wrong_type_param", "bad.wrong_type_param", ErrorCode::E_MANIFEST, 8},
        {"when_empty", "bad.when_empty", ErrorCode::E_MANIFEST, 8},
        {"when_space", "bad.when_space", ErrorCode::E_MANIFEST, 8},
        {"when_double_bang", "bad.when_double_bang", ErrorCode::E_MANIFEST, 8},
        {"default_out_of_range", "bad.default_out_of_range", ErrorCode::E_MANIFEST, 9},
        {"default_length", "bad.default_length", ErrorCode::E_MANIFEST, 8},
        {"unknown_param_type", "bad.unknown_param_type", ErrorCode::E_MANIFEST, 7},
        {"unknown_element", "bad.unknown_element", ErrorCode::E_MANIFEST, 7},
        {"unknown_flavour", "bad.unknown_flavour", ErrorCode::E_MANIFEST, 8},
        {"unknown_lattice_set_element", "bad.unknown_lattice_set_element", ErrorCode::E_MANIFEST, 8},
        {"missing_file", "bad.missing_file", ErrorCode::E_FILE_MISSING, 7},
        {"nameless", "nameless", ErrorCode::E_MANIFEST, 5},
        {"syntax", "syntax", ErrorCode::E_MANIFEST, 3},
    };
    for (const Case& c : cases) {
        CAPTURE(c.dir);
        const auto path = manifests_dir() / "errors" / c.dir / "module.toml";
        const auto err = expect_error([&] { parse_manifest(path); });
        CHECK((err.code() == c.code));
        CHECK(err.module() == c.module);
        CHECK(err.pos().line == c.line);
        CHECK(contains(err.pos().file, "module.toml"));
        CHECK_FALSE(err.requirement().empty());
        const std::string what = err.what();
        CHECK(contains(what, c.module));
        CHECK(contains(what, "module.toml"));
        CHECK(contains(what, ":" + std::to_string(c.line) + ")"));
        CHECK((err.kind() == turbolbm::ErrorKind::Configuration));
    }
}

TEST_CASE("access entries parse") {
    const Module m = parse_manifest(manifests_dir() / "access" / "module.toml");
    REQUIRE(m.fragments.size() == 1);
    const FragmentDecl& f = m.fragments[0];
    REQUIRE(f.reads.size() == 9);
    REQUIRE(f.writes.size() == 3);

    CHECK((f.reads[0].kind == Access::Kind::local));
    CHECK(f.reads[0].set == "f");
    CHECK(f.reads[0].name == "pop");
    CHECK(f.reads[0].text == "f.pop");
    CHECK((f.reads[1].kind == Access::Kind::force));
    CHECK(f.reads[1].text == "F");
    CHECK((f.reads[2].kind == Access::Kind::param));
    CHECK(f.reads[2].name == "omega");
    CHECK(f.reads[2].text == "P.omega");
    CHECK((f.reads[3].kind == Access::Kind::nb));
    CHECK(f.reads[3].text == "nb[rho]");
    CHECK((f.reads[4].kind == Access::Kind::nb));
    CHECK(f.reads[4].text == "nb");
    CHECK((f.reads[5].kind == Access::Kind::celltype));
    CHECK(f.reads[5].text == "celltype");
    CHECK((f.reads[6].kind == Access::Kind::celltype_out));
    CHECK(f.reads[6].text == "celltype_out");
    CHECK((f.reads[7].kind == Access::Kind::field));
    CHECK(f.reads[7].name == "rho");
    CHECK(f.reads[7].part.empty());
    CHECK(f.reads[7].text == "rho");
    CHECK((f.reads[8].kind == Access::Kind::field));
    CHECK(f.reads[8].name == "u");
    CHECK(f.reads[8].part == "x");
    CHECK(f.reads[8].text == "u:x");

    CHECK((f.writes[0].kind == Access::Kind::local));
    CHECK(f.writes[0].name == "omega");
    CHECK((f.writes[1].kind == Access::Kind::force));
    CHECK((f.writes[2].kind == Access::Kind::field));
    CHECK(f.writes[2].name == "bid");
    CHECK(f.writes[2].part == "payload");

    CHECK(f.reads[0].pos.line == 8);
    CHECK(f.writes[0].pos.line == 9);
}
