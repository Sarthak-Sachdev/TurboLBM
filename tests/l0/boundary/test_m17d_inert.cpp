#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../../common/m17a_support.hpp"
#include "../assembler/m17b_support.hpp"
#include "model/program/host_finalise.hpp"
#include "model/registry/registry.hpp"

namespace {

namespace md = turbolbm::model;
using Coord = std::array<int, 3>;
constexpr std::array<std::uint32_t, 3> kN = {12, 10, 1};

struct Placed {
    Coord at;
    const char* kind;
};

struct Run {
    md::FinaliseOutput out;
    std::vector<std::string> kinds;
    std::vector<float> u;
    std::uint32_t dim = 2;
};

std::size_t index_of(Coord c) { return static_cast<std::size_t>(turbolbm_m17a::wrapped_index(kN, c[0], c[1], c[2])); }

Run run(const std::vector<Placed>& placed, const std::vector<std::string>& modules) {
    const md::ModuleRegistry reg = turbolbm_m17b::registry_with();
    md::ModelConfig cfg = turbolbm_m17b::config(turbolbm_m17b::kD2Q9, "streaming.inplace", md::WallMode::one_step, modules);
    cfg.block = md::BlockGeometry{kN, {false, false, false}, 0};
    const md::ActiveSet active = md::resolve(reg, cfg);
    const md::ModelRegistry mreg = md::build_registry(active, cfg);
    const md::CelltypeLayout& layout = mreg.celltypes;
    const md::BitGroup* kind = layout.find("kind");
    REQUIRE(kind != nullptr);
    const std::size_t width = md::elem_bytes(layout.elem());
    const std::size_t cells = static_cast<std::size_t>(kN[0]) * kN[1] * kN[2];

    Run r;
    r.kinds.assign(cells, "fluid");
    for (const Placed& p : placed) r.kinds[index_of(p.at)] = p.kind;
    std::vector<std::byte> celltype(cells * width);
    for (std::size_t i = 0; i < cells; ++i) {
        const std::uint32_t w = kind->code(r.kinds[i]);
        std::memcpy(celltype.data() + i * width, &w, width);
    }
    const md::FieldSpec* uspec = mreg.fields.find("u");
    REQUIRE(uspec != nullptr);
    r.dim = uspec->components;
    REQUIRE(r.dim == 2u);
    r.u.assign(r.dim * cells, 0.0f);
    for (std::uint32_t a = 0; a < r.dim; ++a)
        for (std::size_t i = 0; i < cells; ++i) r.u[a * cells + i] = 0.001f * static_cast<float>(a + 1) + 1e-5f * static_cast<float>(i);
    const md::FieldBytes field = [&](std::string_view name) {
        REQUIRE(name == "u");
        std::vector<std::byte> b(r.u.size() * sizeof(float));
        std::memcpy(b.data(), r.u.data(), b.size());
        return b;
    };
    const md::FinaliseInput in{reg, active, mreg, cfg, std::span<const std::byte>(celltype.data(), celltype.size()), field};
    r.out = md::host_finalise(in);
    return r;
}

bool is(const Run& r, Coord c, const char* kind) { return r.kinds[index_of(c)] == kind; }

std::vector<std::size_t> inert_cells(const Run& r) {
    std::vector<std::size_t> v;
    for (int y = 0; y < 10; ++y)
        for (int x = 0; x < 12; ++x) {
            if (!is(r, {x, y, 0}, "pressure")) continue;
            bool fluid = false;
            for (const Coord& o : turbolbm_m17a::neighbour_offsets("d2q9")) fluid = fluid || is(r, {x + o[0], y + o[1], 0}, "fluid");
            if (!fluid) v.push_back(index_of({x, y, 0}));
        }
    return v;
}
std::vector<std::uint64_t> member_cells(const Run& r) {
    std::vector<std::uint64_t> v;
    for (int y = 0; y < 10; ++y)
        for (int x = 0; x < 12; ++x) {
            if (!is(r, {x, y, 0}, "fluid")) continue;
            bool near = false;
            for (const Coord& o : turbolbm_m17a::neighbour_offsets("d2q9")) near = near || is(r, {x + o[0], y + o[1], 0}, "pressure");
            if (near) v.push_back(index_of({x, y, 0}));
        }
    return v;
}

std::vector<md::HostWarning> core31(const Run& r) {
    std::vector<md::HostWarning> v;
    for (const md::HostWarning& w : r.out.warnings)
        if (w.requirement == "CORE-31") v.push_back(w);
    return v;
}

std::string text(std::size_t count, Coord first) {
    return "[CORE-31] " + std::to_string(count) + " pressure cell(s) without a fluid neighbour (inert), first at (" + std::to_string(first[0]) + ", " + std::to_string(first[1]) + ", " + std::to_string(first[2]) + ")";
}

std::vector<Placed> walls_around(int x, int y) {
    std::vector<Placed> v;
    for (const Coord& o : turbolbm_m17a::neighbour_offsets("d2q9")) v.push_back({{x + o[0], y + o[1], 0}, "wall"});
    return v;
}
std::vector<Placed> cat(std::vector<Placed> a, const std::vector<Placed>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

void check_list(const Run& r) {
    REQUIRE(r.out.sparse.size() == 1u);
    const md::SparseList& s = r.out.sparse[0];
    CHECK(s.field == "outlet_u_prev");
    const std::vector<std::uint64_t> want = member_cells(r);
    CHECK(s.cells == want);
    const std::size_t E = want.size();
    REQUIRE(s.payload.size() >= 3 * E * sizeof(float));
    const std::size_t cells = static_cast<std::size_t>(kN[0]) * kN[1] * kN[2];
    std::size_t bad = 0;
    for (std::size_t e = 0; e < E; ++e)
        for (std::size_t c = 0; c < 3; ++c) {
            float got;
            std::memcpy(&got, s.payload.data() + (c * E + e) * sizeof(float), sizeof(float));
            const float exp = c < r.dim ? r.u[c * cells + static_cast<std::size_t>(want[e])] : 0.0f;
            bad += std::memcmp(&got, &exp, sizeof(float)) != 0 ? 1u : 0u;
        }
    CHECK(bad == 0u);
    for (const md::HostWarning& w : r.out.warnings) CHECK(w.requirement == "CORE-31");
}

const std::vector<std::string> kPressure = {"boundary.pressure"};

}

TEST_CASE("inert pressure cell warns: one pressure cell enclosed by walls gives one warning with its cell; a pressure column next to fluid gives none") {
    SUBCASE("one pressure cell enclosed by walls (the eight neighbours): count 1 and the cell") {
        const Run r = run(cat({{{5, 5, 0}, "pressure"}}, walls_around(5, 5)), kPressure);
        REQUIRE(core31(r).size() == 1u);
        CHECK(core31(r)[0].text == text(1, {5, 5, 0}));
        CHECK(inert_cells(r).size() == 1u);
        REQUIRE(r.out.sparse.size() == 1u);
        CHECK(r.out.sparse[0].cells.empty());
        CHECK(r.out.warnings.size() == 1u);
    }
    SUBCASE("a pressure column x = 0 between wall rows y = 0 and y = 9, fluid inside: no warning, the list is the fluid cells next to it (wrap included)") {
        std::vector<Placed> placed;
        for (int x = 0; x < 12; ++x) placed.push_back({{x, 0, 0}, "wall"}), placed.push_back({{x, 9, 0}, "wall"});
        for (int y = 1; y <= 8; ++y) placed.push_back({{0, y, 0}, "pressure"});
        const Run r = run(placed, kPressure);
        CHECK(core31(r).empty());
        CHECK(r.out.warnings.empty());
        CHECK(inert_cells(r).empty());
        const std::vector<std::uint64_t> members = member_cells(r);
        CHECK(members.size() == 16u);
        check_list(r);
    }
    SUBCASE("two inert cells: count 2, the first is the cell of the lowest index (x = 8, y = 3), not the lowest x") {
        const Run r = run(cat(cat({{{2, 7, 0}, "pressure"}, {{8, 3, 0}, "pressure"}}, walls_around(2, 7)), walls_around(8, 3)), kPressure);
        REQUIRE(core31(r).size() == 1u);
        CHECK(core31(r)[0].text == text(2, {8, 3, 0}));
        CHECK(inert_cells(r).size() == 2u);
        CHECK(r.out.warnings.size() == 1u);
    }
    SUBCASE("a fluid cell on a diagonal only: not inert (the neighbours are those of the lattice, not the faces)") {
        std::vector<Placed> placed = {{{5, 5, 0}, "pressure"}};
        for (const Coord& o : {Coord{1, 0, 0}, Coord{-1, 0, 0}, Coord{0, 1, 0}, Coord{0, -1, 0}}) placed.push_back({{5 + o[0], 5 + o[1], 0}, "wall"});
        const Run r = run(placed, kPressure);
        CHECK(core31(r).empty());
        CHECK(inert_cells(r).empty());
        check_list(r);
    }
    SUBCASE("a fluid cell across the periodic wrap only: not inert") {
        std::vector<Placed> placed = {{{0, 5, 0}, "pressure"}};
        for (const Coord& o : turbolbm_m17a::neighbour_offsets("d2q9"))
            if (o[0] >= 0) placed.push_back({{0 + o[0], 5 + o[1], 0}, "wall"});
        const Run r = run(placed, kPressure);
        CHECK(core31(r).empty());
        CHECK(inert_cells(r).empty());
        check_list(r);
        bool wrapped = false;
        for (const std::uint64_t c : r.out.sparse[0].cells) wrapped = wrapped || (c % 12u) == 11u;
        CHECK(wrapped);
    }
    SUBCASE("a pressure cell next to a pressure cell and walls, and one whose only open neighbour is an equilibrium cell: both are inert (only kind fluid counts)") {
        std::vector<Placed> placed = cat({{{3, 4, 0}, "pressure"}, {{4, 4, 0}, "pressure"}}, {});
        for (const Coord& c : {Coord{2, 3, 0}, Coord{3, 3, 0}, Coord{4, 3, 0}, Coord{5, 3, 0}, Coord{2, 4, 0}, Coord{5, 4, 0}, Coord{2, 5, 0}, Coord{3, 5, 0}, Coord{4, 5, 0}, Coord{5, 5, 0}}) placed.push_back({c, "wall"});
        placed.push_back({{9, 7, 0}, "pressure"});
        for (const Placed& w : walls_around(9, 7)) placed.push_back(w);
        placed.push_back({{10, 8, 0}, "equilibrium"});
        const Run r = run(placed, kPressure);
        REQUIRE(core31(r).size() == 1u);
        CHECK(core31(r)[0].text == text(3, {3, 4, 0}));
        CHECK(inert_cells(r).size() == 3u);
        check_list(r);
    }
    SUBCASE("a model without boundary.pressure checks nothing: an enclosed pressure cell stays a plain wall-like cell, no sparse field") {
        const Run r = run(cat({{{5, 5, 0}, "pressure"}}, walls_around(5, 5)), {"boundary.moving_wall"});
        CHECK(r.out.warnings.empty());
        CHECK(r.out.sparse.empty());
    }
    SUBCASE("a fluid cell is never reported, whatever its neighbours; the cell itself does not count as its own fluid neighbour") {
        std::vector<Placed> placed;
        for (int y = 0; y < 10; ++y)
            for (int x = 0; x < 12; ++x) placed.push_back({{x, y, 0}, "wall"});
        placed.push_back({{5, 5, 0}, "pressure"});
        const Run r = run(placed, kPressure);
        REQUIRE(core31(r).size() == 1u);
        CHECK(core31(r)[0].text == text(1, {5, 5, 0}));
        REQUIRE(r.out.sparse.size() == 1u);
        CHECK(r.out.sparse[0].cells.empty());
    }
}
