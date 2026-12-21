#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../../common/m17a_support.hpp"
#include "../modules_core/modules_root.hpp"
#include "base/error.hpp"
#include "model/model.hpp"
#include "model/modules/manifest.hpp"
#include "model/modules/registry.hpp"
#include "model/program/host_finalise.hpp"
#include "model/registry/registry.hpp"
#include "model/registry/sparse.hpp"

using namespace turbolbm::model;
using turbolbm_m17a::TempTree;

namespace {

const std::string kHead = "[module]\nname = \"test.m\"\n\n";

Module parse(const std::string& body) {
    TempTree tmp("m19b_manifest");
    return turbolbm_m17a::write_and_parse(tmp, "m", kHead + body);
}

void expect_manifest_error(const std::string& body) {
    const AssemblyError e = turbolbm_m17a::expect_assembly_error([&] { (void)parse(body); });
    CHECK((e.code() == ErrorCode::E_MANIFEST));
    CHECK(e.module() == "test.m");
    CHECK(e.pos().line > 0);
}

std::string field_with(const std::string& entries_and_more) {
    return "[[field]]\nname = \"a\"\nelement = \"u32\"\nkind = \"sparse(2)\"\npersistence = \"checkpointed\"\n" + entries_and_more + "\n";
}

}

TEST_CASE("user lists: the manifest key user is parsed and its combinations are refused") {
    {
        const Module m = parse(field_with("entries = { class = \"kind:wall\", user = true }"));
        REQUIRE(m.fields.size() == 1);
        REQUIRE(m.fields[0].entries.has_value());
        CHECK(m.fields[0].entries->user);
        CHECK(m.fields[0].entries->cls == "kind:wall");
        CHECK(m.fields[0].entries->near.empty());
        CHECK(m.fields[0].entries->stencil.empty());
        CHECK(m.fields[0].initial.empty());
        CHECK((m.fields[0].kind == FieldKind::sparse));
        CHECK(m.fields[0].components == 2);
    }
    {
        const Module m = parse(field_with("entries = { class = \"kind:wall | kind:moving_wall\", user = true }"));
        REQUIRE(m.fields[0].entries.has_value());
        CHECK(m.fields[0].entries->user);
        CHECK(m.fields[0].entries->cls == "kind:wall | kind:moving_wall");
    }
    {
        const Module m = parse(field_with("entries = { class = \"kind:fluid\", near = \"kind:wall\", stencil = \"lattice(f)\" }"));
        REQUIRE(m.fields[0].entries.has_value());
        CHECK_FALSE(m.fields[0].entries->user);
        const Module n = parse(field_with("entries = { class = \"kind:wall\", user = false }"));
        REQUIRE(n.fields[0].entries.has_value());
        CHECK_FALSE(n.fields[0].entries->user);
    }
    expect_manifest_error(field_with("entries = { class = \"kind:fluid\", near = \"kind:wall\", user = true }"));
    expect_manifest_error(field_with("entries = { class = \"kind:wall\", stencil = \"faces\", user = true }"));
    expect_manifest_error(field_with("entries = { class = \"kind:fluid\", near = \"kind:wall\", stencil = \"lattice(f)\", user = true }"));
    expect_manifest_error(field_with("entries = { class = \"kind:wall\", user = true }\ninitial = \"u\""));
    expect_manifest_error("[[celltype]]\nname = \"tag\"\nwidth = 1\nvalues = [\"clear\", \"set\"]\nrule = { class = \"kind:wall\", user = true }\n");
    expect_manifest_error("[[celltype]]\nname = \"tag\"\nwidth = 1\nvalues = [\"clear\", \"set\"]\nrule = { class = \"kind:fluid\", near = \"kind:wall\", stencil = \"lattice(f)\", user = true }\n");
}

namespace {

using Coord = std::array<int, 3>;

constexpr const char* kNearWall = "{ class = \"kind:fluid\", near = \"kind:wall\", stencil = \"lattice(f)\" }";

std::string module_toml() {
    return std::string(R"toml(
[module]
name     = "test.userlist"
requires = ["boundary.wall", "velocity:f"]

[[celltype]]
name   = "near_wall"
width  = 1
values = ["clear", "set"]
rule   = )toml") + kNearWall + R"toml(

[[field]]
name        = "ulist"
element     = "u32"
kind        = "sparse(2)"
persistence = "checkpointed"
entries     = { class = "kind:wall", user = true }

[[field]]
name        = "uboth"
element     = "f32"
kind        = "sparse"
persistence = "checkpointed"
entries     = { class = "kind:wall | kind:moving_wall", user = true }

[[field]]
name        = "utag"
element     = "u32"
kind        = "sparse"
persistence = "checkpointed"
entries     = { class = "near_wall:set", user = true }

[[field]]
name        = "ulist_none"
element     = "u32"
kind        = "sparse"
persistence = "checkpointed"
entries     = { class = "kind:wall", user = true }
)toml";
}

struct Rig {
    std::array<std::uint32_t, 3> n{12, 10, 1};
    TempTree tmp{"m19b_userlist"};
    ModuleRegistry reg;
    ModelConfig cfg;
    ActiveSet active;
    ModelRegistry mreg;
    std::size_t width = 0, cells = 0;
    std::vector<std::byte> celltype;

    static ModuleRegistry load(const TempTree& t) {
        ModuleRegistry r;
        r.load_tree(turbolbm_m08::modules_root());
        r.add(turbolbm_m17a::write_and_parse(t, "userlist", module_toml()));
        return r;
    }
    Rig()
        : reg(load(tmp)),
          cfg(turbolbm_m17a::config("d2q9", n, {"test.userlist"})),
          active(resolve(reg, cfg.modules)),
          mreg(build_registry(active, cfg)),
          width(elem_bytes(mreg.celltypes.elem())),
          cells(static_cast<std::size_t>(n[0]) * n[1] * n[2]),
          celltype(cells * width, std::byte{0}) {}
    std::uint64_t cell(int x, int y, int z = 0) const { return turbolbm_m17a::wrapped_index(n, x, y, z); }
    void place(int x, int y, const char* kind) {
        const BitGroup* g = mreg.celltypes.find("kind");
        REQUIRE(g != nullptr);
        const std::uint32_t w = g->code(kind);
        std::memcpy(celltype.data() + cell(x, y) * width, &w, width);
    }
    FinaliseOutput finalise(const std::vector<UserList>& lists) {
        const std::size_t cells_n = cells;
        const FieldBytes zeros = [cells_n](std::string_view name) {
            return std::vector<std::byte>(name == "u" ? cells_n * 2 * 4 : cells_n * 4);
        };
        const FinaliseInput in{reg, active, mreg, cfg, std::span<const std::byte>(celltype.data(), celltype.size()), zeros, {}, lists};
        return host_finalise(in);
    }
};

std::vector<std::byte> u32_bytes(const std::vector<std::uint32_t>& v) {
    std::vector<std::byte> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
std::vector<std::byte> f32_bytes(const std::vector<float>& v) {
    std::vector<std::byte> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

void check_list(const SparseList& l, const std::string& name, const std::vector<std::uint64_t>& cells, const std::vector<std::byte>& payload, std::size_t total_cells) {
    INFO("field " << name);
    CHECK(l.field == name);
    CHECK(l.cells == cells);
    CHECK(l.payload == payload);
    std::uint32_t want_bits = 0;
    if (!cells.empty()) {
        want_bits = 1;
        while ((std::uint64_t{1} << want_bits) < 2 * cells.size()) ++want_bits;
    }
    CHECK(l.table.bits == want_bits);
    for (std::size_t e = 0; e < cells.size(); ++e) CHECK(sparse_lookup(l.table, cells[e], false) == static_cast<std::int64_t>(e));
    std::size_t unlisted = 0;
    for (std::size_t i = 0; i < total_cells && unlisted < 40; ++i) {
        bool listed = false;
        for (const std::uint64_t c : cells) listed = listed || c == i;
        if (listed) continue;
        CHECK(sparse_lookup(l.table, i, false) == -1);
        ++unlisted;
    }
}

}

TEST_CASE("user lists: host_finalise uses the given list, table and payload; a field without a list has no entries") {
    Rig r;
    r.place(2, 2, "wall");
    r.place(9, 3, "wall");
    r.place(5, 5, "wall");
    r.place(0, 7, "wall");
    r.place(7, 8, "moving_wall");
    r.place(3, 6, "moving_wall");
    r.place(10, 1, "pressure");

    std::vector<std::uint64_t> walls = {r.cell(2, 2), r.cell(9, 3), r.cell(5, 5), r.cell(0, 7)};
    std::sort(walls.begin(), walls.end());
    const std::vector<std::uint32_t> pw = {7u, 8u, 9u, 10u, 100u, 200u, 300u, 400u};
    std::vector<std::uint64_t> both = {r.cell(2, 2), r.cell(9, 3), r.cell(5, 5), r.cell(0, 7), r.cell(7, 8), r.cell(3, 6)};
    std::sort(both.begin(), both.end());
    const std::vector<float> pb = {0.5f, -1.25f, 3.0f, 1e-20f, 7.5f, -0.0f};

    SUBCASE("lists of two fields, the others without a list") {
        const FinaliseOutput out = r.finalise({UserList{"ulist", walls, u32_bytes(pw)}, UserList{"uboth", both, f32_bytes(pb)}});
        REQUIRE(out.sparse.size() == 4);
        check_list(out.sparse[0], "ulist", walls, u32_bytes(pw), r.cells);
        check_list(out.sparse[1], "uboth", both, f32_bytes(pb), r.cells);
        check_list(out.sparse[2], "utag", {}, {}, r.cells);
        check_list(out.sparse[3], "ulist_none", {}, {}, r.cells);
        CHECK(out.sparse[2].table.keys.empty());
        CHECK(out.sparse[3].table.keys.empty());
        CHECK(out.warnings.empty());
    }
    SUBCASE("no list at all: every user field has 0 entries") {
        const FinaliseOutput out = r.finalise({});
        REQUIRE(out.sparse.size() == 4);
        for (const SparseList& l : out.sparse) {
            CHECK(l.cells.empty());
            CHECK(l.table.bits == 0);
            CHECK(l.table.keys.empty());
            CHECK(l.payload.empty());
        }
    }
    SUBCASE("the class is evaluated on the words after the rule groups: a cell that only the tag near_wall makes a member") {
        std::vector<std::uint64_t> tagged = {r.cell(4, 4), r.cell(6, 6)};
        const FinaliseOutput out = r.finalise({UserList{"utag", tagged, u32_bytes({11u, 22u})}});
        REQUIRE(out.sparse.size() == 4);
        check_list(out.sparse[2], "utag", tagged, u32_bytes({11u, 22u}), r.cells);
        CHECK(out.celltype_changed);
    }
    SUBCASE("the list is used as given, not recomputed from the cell types: a wall that is not listed has no entry") {
        const std::vector<std::uint64_t> one = {r.cell(5, 5)};
        const FinaliseOutput out = r.finalise({UserList{"ulist", one, u32_bytes({1u, 2u})}});
        check_list(out.sparse[0], "ulist", one, u32_bytes({1u, 2u}), r.cells);
        CHECK(sparse_lookup(out.sparse[0].table, r.cell(2, 2), false) == -1);
    }
}

TEST_CASE("user lists: a listed cell of another class is a Configuration error naming the first offending cell in list order") {
    Rig r;
    r.place(2, 2, "wall");
    r.place(9, 3, "wall");
    r.place(5, 5, "wall");
    r.place(7, 8, "moving_wall");
    r.place(4, 1, "equilibrium");

    auto message_of = [&](const std::vector<UserList>& lists) {
        try {
            (void)r.finalise(lists);
        } catch (const turbolbm::Error& e) {
            CHECK((e.kind() == turbolbm::ErrorKind::Configuration));
            return std::string(e.what());
        }
        FAIL("expected a turbolbm::Error, none thrown");
        return std::string();
    };

    std::vector<std::uint64_t> cells = {r.cell(2, 2), r.cell(4, 1), r.cell(5, 5), r.cell(7, 8), r.cell(9, 3)};
    std::sort(cells.begin(), cells.end());
    const std::vector<std::uint32_t> payload(2 * cells.size(), 1u);
    {
        const std::string m = message_of({UserList{"ulist", cells, u32_bytes(payload)}});
        INFO("message: " << m);
        CHECK(m.find("[ARCH-47] sparse field 'ulist': listed cell (4, 1, 0) is not of class 'kind:wall'") != std::string::npos);
        CHECK(m.find("(7, 8, 0)") == std::string::npos);
    }
    {
        const std::vector<float> pb(cells.size(), 1.0f);
        const std::string m = message_of({UserList{"uboth", cells, f32_bytes(pb)}});
        INFO("message: " << m);
        CHECK(m.find("[ARCH-47] sparse field 'uboth': listed cell (4, 1, 0) is not of class 'kind:wall | kind:moving_wall'") != std::string::npos);
    }
    {
        std::vector<std::uint64_t> c2 = {r.cell(2, 2), r.cell(5, 5), r.cell(7, 8)};
        std::sort(c2.begin(), c2.end());
        const std::string m = message_of({UserList{"ulist", c2, u32_bytes(std::vector<std::uint32_t>(2 * c2.size(), 1u))}});
        CHECK(m.find("listed cell (7, 8, 0) is not of class 'kind:wall'") != std::string::npos);
    }
    {
        const std::vector<std::uint64_t> ok = {r.cell(1, 1)};
        const FinaliseOutput out = r.finalise({UserList{"utag", ok, u32_bytes({5u})}});
        CHECK(out.sparse[2].cells == ok);
        const std::vector<std::uint64_t> bad = {r.cell(3, 8)};
        const std::string m = message_of({UserList{"utag", bad, u32_bytes({5u})}});
        CHECK(m.find("[ARCH-47] sparse field 'utag': listed cell (3, 8, 0) is not of class 'near_wall:set'") != std::string::npos);
    }
}

TEST_CASE("user lists: host_finalise refuses an unordered list and a cell that is not owned, naming its requirement code and the position") {
    Rig r;
    r.place(2, 2, "wall");
    r.place(9, 3, "wall");
    r.place(5, 5, "wall");
    r.place(0, 7, "wall");
    std::vector<std::uint64_t> asc = {r.cell(2, 2), r.cell(9, 3), r.cell(5, 5), r.cell(0, 7)};
    std::sort(asc.begin(), asc.end());
    auto message_of = [&](const std::vector<std::uint64_t>& cells) {
        try {
            (void)r.finalise({UserList{"ulist", cells, u32_bytes(std::vector<std::uint32_t>(2 * cells.size(), 1u))}});
        } catch (const turbolbm::Error& e) {
            CHECK((e.kind() == turbolbm::ErrorKind::Configuration));
            return std::string(e.what());
        }
        FAIL_CHECK("expected a turbolbm::Error, none thrown");
        return std::string();
    };
    {
        std::vector<std::uint64_t> bad = {asc[0], asc[2], asc[1], asc[3]};
        const std::string m = message_of(bad);
        INFO("message: " << m);
        CHECK(m.find("ARCH-47") != std::string::npos);
        CHECK(m.find("2") != std::string::npos);
        const std::string d = message_of({asc[0], asc[0]});
        CHECK(d.find("ARCH-47") != std::string::npos);
        CHECK(d.find("1") != std::string::npos);
    }
    {
        const std::string m = message_of({asc[0], static_cast<std::uint64_t>(r.cells) + 3});
        INFO("message: " << m);
        CHECK(m.find("ARCH-47") != std::string::npos);
        CHECK(m.find("1") != std::string::npos);
    }
}
