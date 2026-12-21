#include <doctest/doctest.h>

#include "bodies/bodies_world_rig.hpp"

namespace {

using namespace turbolbm_m311a;

std::vector<float> floats_of(sm::Driver& d, const char* field) { return turbolbm_m09b::floats_of(d.read_field(field)); }

void bar(World& w, std::uint32_t x0, std::uint32_t x1, std::uint32_t y0, std::uint32_t y1) {
    for (std::size_t n = 0; n < w.kind.size(); ++n)
        if (w.kind[n] == kMoving && w.id[n] == 1) {
            w.kind[n] = kFluid;
            w.id[n] = 0;
        }
    for (std::uint32_t y = y0; y <= y1; ++y)
        for (std::uint32_t x = x0; x <= x1; ++x) {
            w.kind[w.at(x, y)] = kMoving;
            w.id[w.at(x, y)] = 1;
        }
}

}

TEST_CASE("no minimum image on a non-periodic axis (walls on the x faces, a long rotating bar)") {
    World w("d2q9", {24, 20, 1});
    for (std::uint32_t y = 0; y < 20; ++y) {
        w.kind[w.at(0, y)] = kWall;
        w.kind[w.at(23, y)] = kWall;
    }
    bar(w, 3, 20, 9, 11);
    md::ModelConfig cfg = world_config(w, "streaming.inplace", false, false);
    set_vec3(cfg, "body1_Omega", {0.0, 0.0, 0.01});
    set_vec3(cfg, "body1_R", {2.0, 10.0, 0.0});
    m24::Single s(cfg);
    const Codes4 codes = codes4_of(s.built.registry);
    load_world(s.drv, w, codes, false);
    s.drv.setup();
    const F3 Om{0.0f, 0.0f, 0.01f};
    const auto check = [&](const World& world, const char* when) {
        const List l = body_cells_of(world);
        const std::vector<float> u = floats_of(s.drv, "u");
        const std::size_t N = world.c.cells();
        std::size_t bad = 0, far = 0;
        for (const std::uint64_t n : l.cells) {
            const std::array<std::int64_t, 3> p = coords_of(world.c, n);
            const float rx = static_cast<float>(p[0]) - 2.0f, ry = static_cast<float>(p[1]) - 10.0f;
            const float want[2] = {0.0f - Om[2] * ry, 0.0f + Om[2] * rx};
            for (std::size_t a = 0; a < 2; ++a) bad += std::memcmp(&u[a * N + n], &want[a], sizeof(float)) != 0 ? 1u : 0u;
            far += rx > 12.0f ? 1u : 0u;
        }
        INFO(when << ": " << l.cells.size() << " listed cells, " << far << " of them more than 12 cells from R in x");
        CHECK(far >= 3);
        CHECK(bad == 0);
    };
    s.drv.run(2, "lean");
    check(w, "after setup");
    World w2 = w;
    bar(w2, 4, 21, 9, 11);
    move_single(s.drv, convert_world(w, w2, codes));
    s.drv.run(2, "lean");
    check(w2, "after one move_body");
}

TEST_CASE("host mirror of the cell types: celltype_mirror_matches after setup, moves, a refused move, write_field, change_cells and restore") {
    World w("d2q9", {32, 24, 1});
    w.ball(1, 12, 12, 0, 4);
    const md::ModelConfig cfg = world_config(w, "streaming.inplace", false, false);
    m24::Single s(cfg);
    const Codes4 codes = codes4_of(s.built.registry);
    load_world(s.drv, w, codes, false);
    s.drv.setup();
    const auto step_move = [&](World& cur, double cx) {
        s.drv.run(2, "lean");
        World next = cur;
        next.retarget(1, cx, 12, 0, 4);
        move_single(s.drv, convert_world(cur, next, codes));
        cur = next;
    };
    SUBCASE("(a) after setup") { CHECK(s.drv.celltype_mirror_matches()); }
    SUBCASE("(b) after three moves in a row, and the device words equal those of a fresh setup of the final geometry (all bits, tags included)") {
        World cur = w;
        for (int i = 1; i <= 3; ++i) {
            step_move(cur, 12.0 + i);
            INFO("move " << i);
            CHECK(s.drv.celltype_mirror_matches());
        }
        m24::Single fresh(cfg);
        load_world(fresh.drv, cur, codes, false);
        fresh.drv.setup();
        CHECK(m24::count_diff(s.drv.read_field("celltype"), fresh.drv.read_field("celltype")) == 0);
    }
    SUBCASE("(c) after a refused move") {
        const std::uint64_t cells[1] = {w.at(2, 2)};
        const std::uint32_t words[1] = {codes.code[kFluid]};
        const float rho[1] = {1.0f};
        try {
            s.drv.move_body(1, cells, words, rho);
        } catch (const turbolbm::Error&) {
        }
        CHECK(s.drv.celltype_mirror_matches());
    }
    SUBCASE("(d1) write_field(celltype) over an earlier one before setup, then a move") {
        m24::Single t(cfg);
        load_world(t.drv, w, codes, false);
        World other = w;
        other.retarget(1, 14, 14, 0, 4);
        t.drv.write_field("celltype", world_words(other, codes));
        const List bc = body_cells_of(other);
        t.drv.set_sparse_list("body_cells", bc.cells, bc.payload());
        t.drv.setup();
        CHECK(t.drv.celltype_mirror_matches());
        t.drv.run(2, "lean");
        World next = other;
        next.retarget(1, 15, 14, 0, 4);
        move_single(t.drv, convert_world(other, next, codes));
        CHECK(t.drv.celltype_mirror_matches());
    }
    SUBCASE("(d2) change_cells followed by a move") {
        World next = w;
        next.retarget(1, 13, 12, 0, 4);
        const Conversion cv = convert_world(w, next, codes);
        sm::Activation act;
        act.set = "f";
        act.cells = {};
        for (const std::size_t j : cv.unc) act.cells.push_back(cv.cells[j]);
        act.values = m24::activation_values(turbolbm::lattice("d2q9"), act.cells.size());
        CHECK_THROWS_AS(s.drv.change_cells(world_words(next, codes), std::span<const sm::Activation>(&act, 1)), turbolbm::Error);
        World cur = w;
        step_move(cur, 14.0);
        CHECK(s.drv.celltype_mirror_matches());
    }
    SUBCASE("(e) restore followed by a move") {
        const sm::RawState saved = s.drv.raw_state();
        World cur = w;
        step_move(cur, 13.0);
        s.drv.restore(saved);
        World again = w;
        step_move(again, 13.0);
        CHECK(s.drv.celltype_mirror_matches());
    }
}
