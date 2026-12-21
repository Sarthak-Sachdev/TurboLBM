#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../common/m17a_support.hpp"
#include "../modules_core/modules_root.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/program/host_finalise.hpp"
#include "model/registry/registry.hpp"
#include "model/registry/sparse.hpp"

using namespace turbolbm::model;
using turbolbm_m17a::TempTree;

namespace {

using Coord = std::array<int, 3>;

struct Placed {
    Coord at;
    const char* kind;
};

struct Case {
    std::string lat;
    std::array<std::uint32_t, 3> n;
    std::vector<Placed> placed;
    std::vector<Coord> preset_tag;
    std::vector<std::pair<Coord, const char*>> user_bits;
    std::vector<std::pair<Coord, bool>> faces_expect;
};

std::uint32_t read_word(const std::vector<std::byte>& b, std::size_t cell, std::size_t width) {
    std::uint32_t w = 0;
    std::memcpy(&w, b.data() + cell * width, width);
    return w;
}
void write_word(std::vector<std::byte>& b, std::size_t cell, std::size_t width, std::uint32_t w) { std::memcpy(b.data() + cell * width, &w, width); }

std::uint32_t bits_of(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

std::uint64_t cell_of(const std::array<std::uint32_t, 3>& n, Coord c) { return turbolbm_m17a::wrapped_index(n, c[0], c[1], c[2]); }

void run_case(const Case& c, bool check_second_pass = true) {
    TempTree tmp("host");
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    turbolbm_m17a::add_test_modules(reg, tmp, false, false, true);
    const ModelConfig cfg = turbolbm_m17a::config(c.lat, c.n, {"test.hostrule"});
    const ActiveSet active = resolve(reg, cfg.modules);
    const ModelRegistry mreg = build_registry(active, cfg);
    const CelltypeLayout& layout = mreg.celltypes;
    const BitGroup* kind = layout.find("kind");
    const BitGroup* nw = layout.find("near_wall");
    const BitGroup* user = layout.find("user");
    REQUIRE(kind != nullptr);
    REQUIRE(nw != nullptr);
    REQUIRE(user != nullptr);
    CHECK(nw->width == 1);
    const std::size_t width = elem_bytes(layout.elem());
    const std::size_t cells = static_cast<std::size_t>(c.n[0]) * c.n[1] * c.n[2];
    const FieldSpec* uspec = mreg.fields.find("u");
    REQUIRE(uspec != nullptr);
    const std::uint32_t dim = uspec->components;
    CHECK(dim == (c.lat == "d2q9" ? 2u : 3u));

    std::vector<std::uint32_t> in_words(cells, 0u);
    for (const Placed& p : c.placed) in_words[cell_of(c.n, p.at)] |= kind->code(p.kind);
    for (const Coord& t : c.preset_tag) in_words[cell_of(c.n, t)] |= nw->mask();
    for (const auto& [at, value] : c.user_bits) in_words[cell_of(c.n, at)] |= user->code(value);
    std::vector<std::byte> celltype(cells * width);
    for (std::size_t i = 0; i < cells; ++i) write_word(celltype, i, width, in_words[i]);

    std::vector<float> u(dim * cells), rho(cells);
    for (std::uint32_t a = 0; a < dim; ++a)
        for (std::size_t i = 0; i < cells; ++i) u[a * cells + i] = 0.01f * static_cast<float>(a + 1) + 1e-4f * static_cast<float>(i);
    for (std::size_t i = 0; i < cells; ++i) rho[i] = 1.0f + 1e-3f * static_cast<float>(i);
    const FieldBytes field = [&](std::string_view name) {
        const std::vector<float>& src = name == "u" ? u : rho;
        REQUIRE((name == "u" || name == "rho"));
        std::vector<std::byte> b(src.size() * 4);
        std::memcpy(b.data(), src.data(), b.size());
        return b;
    };

    const FinaliseInput in{reg, active, mreg, cfg, std::span<const std::byte>(celltype.data(), celltype.size()), field};
    const FinaliseOutput out = host_finalise(in);

    const BitGroup* nm = layout.find("near_moving");
    const BitGroup* wf = layout.find("wall_faces");
    REQUIRE(nm != nullptr);
    REQUIRE(wf != nullptr);
    const std::vector<Coord> offsets = turbolbm_m17a::neighbour_offsets(c.lat);
    std::vector<Coord> faces;
    for (const Coord& o : {Coord{1, 0, 0}, Coord{-1, 0, 0}, Coord{0, 1, 0}, Coord{0, -1, 0}, Coord{0, 0, 1}, Coord{0, 0, -1}}) faces.push_back(o);
    const auto kind_is = [&](const std::vector<std::uint32_t>& w, std::size_t i, const char* name) { return (w[i] & kind->mask()) == kind->code(name); };
    const auto any_near = [&](const std::vector<std::uint32_t>& w, std::uint32_t x, std::uint32_t y, std::uint32_t z, const std::vector<Coord>& offs, const char* name) {
        const std::size_t self = x + static_cast<std::size_t>(c.n[0]) * (y + static_cast<std::size_t>(c.n[1]) * z);
        for (const Coord& o : offs) {
            const std::size_t j = cell_of(c.n, {static_cast<int>(x) + o[0], static_cast<int>(y) + o[1], static_cast<int>(z) + o[2]});
            if (j != self && kind_is(w, j, name)) return true;
        }
        return false;
    };
    std::vector<std::uint32_t> want_words = in_words;
    {
        std::vector<std::uint32_t> before = want_words;
        for (std::uint32_t z = 0; z < c.n[2]; ++z)
            for (std::uint32_t y = 0; y < c.n[1]; ++y)
                for (std::uint32_t x = 0; x < c.n[0]; ++x) {
                    const std::size_t i = x + static_cast<std::size_t>(c.n[0]) * (y + static_cast<std::size_t>(c.n[1]) * z);
                    const bool m = kind_is(before, i, "fluid") && any_near(before, x, y, z, offsets, "wall");
                    want_words[i] = (before[i] & ~nw->mask()) | (m ? nw->mask() : 0u);
                }
        before = want_words;
        for (std::uint32_t z = 0; z < c.n[2]; ++z)
            for (std::uint32_t y = 0; y < c.n[1]; ++y)
                for (std::uint32_t x = 0; x < c.n[0]; ++x) {
                    const std::size_t i = x + static_cast<std::size_t>(c.n[0]) * (y + static_cast<std::size_t>(c.n[1]) * z);
                    const bool m = (before[i] & nw->mask()) != 0u && any_near(before, x, y, z, offsets, "moving_wall");
                    want_words[i] = (before[i] & ~nm->mask()) | (m ? nm->mask() : 0u);
                }
        before = want_words;
        for (std::uint32_t z = 0; z < c.n[2]; ++z)
            for (std::uint32_t y = 0; y < c.n[1]; ++y)
                for (std::uint32_t x = 0; x < c.n[0]; ++x) {
                    const std::size_t i = x + static_cast<std::size_t>(c.n[0]) * (y + static_cast<std::size_t>(c.n[1]) * z);
                    const bool m = kind_is(before, i, "wall") && any_near(before, x, y, z, faces, "wall");
                    want_words[i] = (before[i] & ~wf->mask()) | (m ? wf->mask() : 0u);
                }
    }
    {
        const BitGroup* wg = layout.find("wall");
        REQUIRE(wg != nullptr);
        const std::vector<std::uint32_t> before = want_words;
        for (std::uint32_t z = 0; z < c.n[2]; ++z)
            for (std::uint32_t y = 0; y < c.n[1]; ++y)
                for (std::uint32_t x = 0; x < c.n[0]; ++x) {
                    const std::size_t i = x + static_cast<std::size_t>(c.n[0]) * (y + static_cast<std::size_t>(c.n[1]) * z);
                    const bool m = kind_is(before, i, "wall") && any_near(before, x, y, z, offsets, "fluid");
                    want_words[i] = (before[i] & ~wg->mask()) | (m ? wg->mask() : 0u);
                }
    }
    std::vector<std::uint64_t> probe, tagged, wallrho;
    for (std::size_t i = 0; i < cells; ++i) {
        const bool fluid = kind_is(in_words, i, "fluid");
        if (fluid) {
            std::uint32_t x = static_cast<std::uint32_t>(i % c.n[0]), y = static_cast<std::uint32_t>((i / c.n[0]) % c.n[1]), z = static_cast<std::uint32_t>(i / (static_cast<std::size_t>(c.n[0]) * c.n[1]));
            if (any_near(in_words, x, y, z, offsets, "wall")) probe.push_back(i);
        }
        if ((want_words[i] & nw->mask()) != 0u) tagged.push_back(i);
        if (kind_is(in_words, i, "wall")) wallrho.push_back(i);
    }

    REQUIRE(out.celltype.size() == celltype.size());
    for (std::size_t i = 0; i < cells; ++i) CHECK(read_word(out.celltype, i, width) == want_words[i]);
    CHECK(out.celltype_changed == (want_words != in_words));
    for (const auto& [at, set] : c.faces_expect) CHECK(((read_word(out.celltype, cell_of(c.n, at), width) & wf->mask()) != 0u) == set);
    CHECK(out.warnings.empty());

    REQUIRE(out.sparse.size() == 3);
    const std::vector<std::vector<std::uint64_t>> wants = {probe, tagged, wallrho};
    const std::vector<std::string> names = {"probe", "tagged", "wallrho"};
    const std::vector<std::uint32_t> comps = {3, 2, 2};
    for (std::size_t f = 0; f < 3; ++f) {
        const SparseList& l = out.sparse[f];
        CHECK(l.field == names[f]);
        CHECK(l.cells == wants[f]);
        const std::size_t e_count = wants[f].size();
        for (std::size_t e = 1; e < l.cells.size(); ++e) CHECK(l.cells[e - 1] < l.cells[e]);
        std::uint32_t want_bits = 0;
        if (e_count > 0) {
            want_bits = 1;
            while ((std::uint64_t{1} << want_bits) < 2 * e_count) ++want_bits;
        }
        CHECK(l.table.bits == want_bits);
        for (std::size_t e = 0; e < l.cells.size(); ++e) CHECK(sparse_lookup(l.table, l.cells[e], false) == static_cast<std::int64_t>(e));
        std::size_t unlisted_checked = 0;
        for (std::size_t i = 0; i < cells && unlisted_checked < 40; ++i) {
            if (std::binary_search(l.cells.begin(), l.cells.end(), i)) continue;
            CHECK(sparse_lookup(l.table, i, false) == -1);
            ++unlisted_checked;
        }
        REQUIRE(l.payload.size() == e_count * comps[f] * 4);
        for (std::uint32_t k = 0; k < comps[f]; ++k)
            for (std::size_t e = 0; e < e_count; ++e) {
                std::uint32_t got;
                std::memcpy(&got, l.payload.data() + (k * e_count + e) * 4, 4);
                std::uint32_t want = 0;
                if (f == 2) {
                    if (k == 0) want = bits_of(rho[wants[f][e]]);
                } else if (k < dim) {
                    want = bits_of(u[k * cells + wants[f][e]]);
                }
                CHECK(got == want);
            }
    }

    if (check_second_pass) {
        const FinaliseInput in2{reg, active, mreg, cfg, std::span<const std::byte>(out.celltype.data(), out.celltype.size()), field};
        const FinaliseOutput again = host_finalise(in2);
        CHECK(again.celltype == out.celltype);
        CHECK_FALSE(again.celltype_changed);
        REQUIRE(again.sparse.size() == 3);
        for (std::size_t f = 0; f < 3; ++f) {
            CHECK(again.sparse[f].cells == out.sparse[f].cells);
            CHECK(again.sparse[f].table.keys == out.sparse[f].table.keys);
            CHECK(again.sparse[f].payload == out.sparse[f].payload);
        }
    }
}

}

TEST_CASE("host finalisation: D2Q9 12x10x1, walls with periodic wrap") {
    Case c;
    c.lat = "d2q9";
    c.n = {12, 10, 1};
    c.placed = {{{0, 5, 0}, "wall"},
                {{0, 0, 0}, "wall"},
                {{5, 5, 0}, "wall"},
                {{8, 2, 0}, "moving_wall"},
                {{9, 7, 0}, "pressure"},
                {{3, 8, 0}, "equilibrium"},
                {{4, 5, 0}, "equilibrium"},
                {{7, 8, 0}, "wall"},
                {{8, 8, 0}, "wall"},
                {{10, 2, 0}, "wall"}};
    c.preset_tag = {{2, 2, 0}, {5, 5, 0}, {9, 7, 0}, {4, 5, 0}, {1, 5, 0}};
    c.user_bits = {{{6, 6, 0}, "u2"}, {{1, 5, 0}, "u3"}, {{11, 5, 0}, "u1"}, {{0, 5, 0}, "u2"}};
    c.faces_expect = {{{5, 5, 0}, false}, {{0, 5, 0}, false}, {{0, 0, 0}, false}, {{10, 2, 0}, false}, {{7, 8, 0}, true}, {{8, 8, 0}, true}, {{3, 3, 0}, false}};
    run_case(c);

    SUBCASE("the cells at x = N - 1 next to a wall at x = 0 are members") {
        TempTree tmp("host_wrap");
        ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        turbolbm_m17a::add_test_modules(reg, tmp, false, false, true);
        const ModelConfig cfg = turbolbm_m17a::config("d2q9", c.n, {"test.hostrule"});
        const ActiveSet active = resolve(reg, cfg.modules);
        const ModelRegistry mreg = build_registry(active, cfg);
        const BitGroup* kind = mreg.celltypes.find("kind");
        REQUIRE(kind != nullptr);
        const std::size_t width = elem_bytes(mreg.celltypes.elem());
        std::vector<std::byte> celltype(120 * width);
        write_word(celltype, 0 + 12 * 5, width, kind->code("wall"));
        const FieldBytes zeros = [](std::string_view name) { return std::vector<std::byte>(name == "u" ? 120 * 2 * 4 : 120 * 4); };
        const FinaliseInput in{reg, active, mreg, cfg, std::span<const std::byte>(celltype.data(), celltype.size()), zeros};
        const FinaliseOutput out = host_finalise(in);
        REQUIRE(out.sparse.size() == 3);
        const std::vector<std::uint64_t>& probe = out.sparse[0].cells;
        const std::vector<std::uint64_t> want = {0 + 12 * 4, 1 + 12 * 4, 11 + 12 * 4, 1 + 12 * 5, 11 + 12 * 5, 0 + 12 * 6, 1 + 12 * 6, 11 + 12 * 6};
        std::vector<std::uint64_t> sorted = want;
        std::sort(sorted.begin(), sorted.end());
        CHECK(probe == sorted);
        CHECK(out.celltype_changed);
    }
}

TEST_CASE("host finalisation: D3Q19 8x6x4, no corner neighbours") {
    Case c;
    c.lat = "d3q19";
    c.n = {8, 6, 4};
    c.placed = {{{0, 0, 0}, "wall"},
                {{4, 3, 2}, "wall"},
                {{3, 0, 1}, "wall"},
                {{6, 1, 1}, "moving_wall"},
                {{1, 0, 0}, "pressure"},
                {{4, 2, 2}, "equilibrium"},
                {{7, 2, 1}, "wall"}};
    c.preset_tag = {{7, 5, 3}, {5, 4, 3}, {0, 0, 0}, {1, 0, 0}};
    c.user_bits = {{{7, 5, 3}, "u3"}, {{5, 3, 2}, "u1"}, {{1, 1, 1}, "u2"}};
    run_case(c);
}

TEST_CASE("host finalisation: no wall and no tag change nothing") {
    Case c;
    c.lat = "d2q9";
    c.n = {12, 10, 1};
    c.placed = {{{4, 4, 0}, "pressure"}, {{7, 2, 0}, "moving_wall"}};
    c.user_bits = {{{3, 3, 0}, "u1"}};
    run_case(c);

    TempTree tmp("host_none");
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    turbolbm_m17a::add_test_modules(reg, tmp, false, false, true);
    const ModelConfig cfg = turbolbm_m17a::config("d2q9", c.n, {"test.hostrule"});
    const ActiveSet active = resolve(reg, cfg.modules);
    const ModelRegistry mreg = build_registry(active, cfg);
    const std::size_t width = elem_bytes(mreg.celltypes.elem());
    const std::vector<std::byte> celltype(120 * width, std::byte{0});
    const FieldBytes zeros = [](std::string_view name) { return std::vector<std::byte>(name == "u" ? 120 * 2 * 4 : 120 * 4); };
    const FinaliseInput in{reg, active, mreg, cfg, std::span<const std::byte>(celltype.data(), celltype.size()), zeros};
    const FinaliseOutput out = host_finalise(in);
    CHECK_FALSE(out.celltype_changed);
    CHECK(out.celltype == celltype);
    REQUIRE(out.sparse.size() == 3);
    for (const SparseList& l : out.sparse) {
        CHECK(l.cells.empty());
        CHECK(l.table.bits == 0);
        CHECK(l.table.keys.empty());
        CHECK(l.payload.empty());
    }
    CHECK(out.warnings.empty());
}

TEST_CASE("a group whose class or neighbour class names its own tag is refused by the registry build") {
    for (const bool in_class : {true, false}) {
        CAPTURE(in_class);
        TempTree tmp("selfrule");
        ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        reg.add(turbolbm_m17a::write_and_parse(tmp, "selfrule", turbolbm_m17a::selfrule_toml(in_class)));
        const ModelConfig cfg = turbolbm_m17a::config("d2q9", {12, 10, 1}, {"test.selfrule"});
        const ActiveSet active = resolve(reg, cfg.modules);
        const AssemblyError e = turbolbm_m17a::expect_assembly_error([&] { (void)build_registry(active, cfg); });
        CHECK((e.code() == ErrorCode::E_MANIFEST));
        CHECK(e.module() == "test.selfrule");
        CHECK(std::string(e.what()).find("selfy") != std::string::npos);
    }
}

TEST_CASE("self-neighbour skip on a box of extent 2 along z") {
    Case c;
    c.lat = "d3q19";
    c.n = {8, 6, 2};
    c.placed = {{{3, 2, 0}, "wall"},
                {{3, 2, 1}, "wall"},
                {{5, 4, 1}, "wall"},
                {{6, 1, 0}, "moving_wall"}};
    c.preset_tag = {{0, 0, 0}, {5, 4, 1}};
    c.faces_expect = {{{3, 2, 0}, true}, {{3, 2, 1}, true}, {{5, 4, 1}, false}};
    run_case(c);
}
