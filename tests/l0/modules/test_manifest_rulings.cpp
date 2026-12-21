#include "support.hpp"

#include <string>
#include <vector>

using namespace turbolbm::model;
using turbolbm_test::contains;
using turbolbm_test::expect_error;
using turbolbm_test::manifests_dir;

TEST_CASE("manifest: more errors name module, code and exact line") {
    struct Case {
        const char* dir;
        ErrorCode code;
        uint32_t line;
    };
    const Case cases[] = {
        {"field_wrong_type", ErrorCode::E_MANIFEST, 7},
        {"uses_wrong_type", ErrorCode::E_MANIFEST, 6},
        {"celltype_wrong_type", ErrorCode::E_MANIFEST, 7},
        {"unknown_field_kind", ErrorCode::E_MANIFEST, 8},
        {"halo_width_3", ErrorCode::E_MANIFEST, 9},
        {"param_single_table", ErrorCode::E_MANIFEST, 5},
        {"range_min_gt_max", ErrorCode::E_MANIFEST, 8},
        {"missing_module_table", ErrorCode::E_MANIFEST, 1},
        {"flavours_empty", ErrorCode::E_MANIFEST, 8},
        {"flavour_underscore", ErrorCode::E_MANIFEST, 8},
        {"dup_fragment_id", ErrorCode::E_MANIFEST, 9},
        {"dup_param", ErrorCode::E_MANIFEST, 9},
        {"dup_field", ErrorCode::E_MANIFEST, 10},
        {"dup_set", ErrorCode::E_MANIFEST, 10},
        {"dup_celltype", ErrorCode::E_MANIFEST, 10},
        {"dup_pass", ErrorCode::E_MANIFEST, 9},
        {"wall_like_unknown_value", ErrorCode::E_MANIFEST, 10},
        {"wall_like_not_in_not_updated", ErrorCode::E_MANIFEST, 10},
        {"not_updated_unknown_value", ErrorCode::E_MANIFEST, 9},
        {"name_dot_field", ErrorCode::E_MANIFEST, 6},
        {"name_colon_param", ErrorCode::E_MANIFEST, 6},
        {"name_dot_value", ErrorCode::E_MANIFEST, 8},
        {"name_dot_set", ErrorCode::E_MANIFEST, 6},
        {"name_dot_group", ErrorCode::E_MANIFEST, 6},
    };
    for (const Case& c : cases) {
        CAPTURE(c.dir);
        const auto err = expect_error([&] { parse_manifest(manifests_dir() / "errors2" / c.dir / "module.toml"); });
        CHECK((err.code() == c.code));
        const std::string module = std::string(c.dir) == "missing_module_table" ? c.dir : std::string("bad.") + c.dir;
        CHECK(err.module() == module);
        CHECK(err.pos().line == c.line);
        CHECK(contains(err.pos().file, "module.toml"));
        CHECK(contains(err.what(), module));
    }
}

TEST_CASE("manifest: flavour spelling, access parts, celltype keys, generated ids, positions") {
    const Module m = parse_manifest(manifests_dir() / "new_keys" / "module.toml");

    REQUIRE(m.fragments.size() == 2);
    CHECK(m.fragments[0].id == "new.keys/collide.f[force:f]");
    CHECK(m.fragments[1].id == "new.keys/collide.f[!force:f]");
    CHECK(m.fragments[0].flavours.test(static_cast<size_t>(Flavour::moments_only)));
    CHECK(m.fragments[0].flavours.test(static_cast<size_t>(Flavour::lean)));
    CHECK_FALSE(m.fragments[0].flavours.test(static_cast<size_t>(Flavour::writing)));

    REQUIRE(m.fragments[0].reads.size() == 2);
    CHECK((m.fragments[0].reads[0].kind == Access::Kind::celltype));
    CHECK(m.fragments[0].reads[0].part == "kind");
    CHECK((m.fragments[0].reads[1].kind == Access::Kind::celltype_out));
    CHECK(m.fragments[0].reads[1].part == "kind");

    REQUIRE(m.celltypes.size() == 1);
    CHECK(m.celltypes[0].wall_like == std::vector<std::string>{"wall"});
    CHECK(m.celltypes[0].not_updated == std::vector<std::string>{"wall", "ghost"});

    CHECK(m.manifest == manifests_dir() / "new_keys" / "module.toml");
    CHECK(m.pos.line == 1);
    CHECK(contains(m.pos.file, "module.toml"));
    REQUIRE(m.lagrangian_pos.size() == 1);
    CHECK(m.lagrangian_pos[0].line == 24);

    const Module a = parse_manifest(manifests_dir() / "all_tables" / "module.toml");
    CHECK(a.celltypes[0].wall_like.empty());
    CHECK(a.celltypes[0].not_updated.empty());
    CHECK(a.lagrangian_pos.size() == a.lagrangian.size());
    CHECK(a.lagrangian_pos[0].line == 115);
}

TEST_CASE("resolve: errors carry the manifest position of the module") {
    ModuleRegistry reg;
    reg.load_tree(manifests_dir() / "appendix_a");
    const std::vector<std::string> enabled = {"collision.srt"};
    const auto err = expect_error([&] { resolve(reg, enabled); });
    CHECK((err.code() == ErrorCode::E_REQUIRES));
    CHECK(err.module() == "collision.srt");
    CHECK(err.pos().line == 1);
    CHECK(contains(err.pos().file, "module.toml"));
}
