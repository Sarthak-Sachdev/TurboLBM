#include <doctest/doctest.h>

#include "bodies/bodies_rig.hpp"

namespace {

using namespace turbolbm_m311a;

constexpr std::uint64_t kCheckEvery = 50;

void start_single(m24::Single& s, const Cylinder& cyl) {
    const Codes codes = codes_of(s.built.registry);
    cyl.load(codes, [&](const char* name, const std::vector<std::byte>& bytes) { s.drv.write_field(name, bytes); });
    const std::vector<std::uint64_t> list = body_cell_list(cyl.grid(), cyl.mask_at(0.0));
    s.drv.set_sparse_list("body_cells", list, id_payload(list.size()));
    s.drv.set_parameter("body1_U", Cylinder::table_U());
    s.drv.set_parameter("body1_R", Cylinder::table_R());
    s.drv.setup();
}

void start_group(sm::BlockGroup& g, const Cylinder& cyl, const Codes& codes) {
    cyl.load(codes, [&](const char* name, const std::vector<std::byte>& bytes) { g.write_field(name, bytes); });
    const std::vector<std::uint64_t> list = body_cell_list(cyl.grid(), cyl.mask_at(0.0));
    g.set_sparse_list("body_cells", list, id_payload(list.size()));
    for (std::size_t b = 0; b < g.size(); ++b) {
        g.driver(b).set_parameter("body1_U", Cylinder::table_U());
        g.driver(b).set_parameter("body1_R", Cylinder::table_R());
    }
    g.setup();
}

}

TEST_CASE("oscillating cylinder: streaming.inplace equals streaming.two_array bit for bit at every 50th step") {
    Cylinder cyl;
    m24::Single inplace(cyl.config("streaming.inplace")), two_array(cyl.config("streaming.two_array"));
    const Codes codes = codes_of(inplace.built.registry);
    start_single(inplace, cyl);
    start_single(two_array, cyl);
    std::size_t differing = 0, checks = 0;
    for (std::uint64_t t = 0; t < Cylinder::kSteps;) {
        inplace.drv.run(1, "lean");
        two_array.drv.run(1, "lean");
        ++t;
        Conversion cv;
        if (cyl.update(t, cv, codes)) {
            move_single(inplace.drv, cv);
            move_single(two_array.drv, cv);
        }
        if (t % kCheckEvery != 0) continue;
        ++checks;
        const std::size_t din = m24::count_diff(inplace.drv.incoming("f"), two_array.drv.incoming("f"));
        const std::size_t dout = m24::count_diff(inplace.drv.outgoing("f"), two_array.drv.outgoing("f"));
        INFO("t = " << t << ": differing elements of incoming " << din << ", of outgoing " << dout);
        CHECK(din == 0);
        CHECK(dout == 0);
        differing += din + dout;
    }
    CHECK(checks == 6);
    CHECK(differing == 0);
    CHECK(cyl.revoxelisations >= 40);
    CHECK(cyl.uncovered >= 100);
    CHECK(cyl.covered >= 100);
}

TEST_CASE("moving body across the cuts: block groups equal the single block bit for bit at every 50th step; ghost densities taken as 1 differ") {
    struct Part {
        const char* name;
        std::array<std::vector<std::uint32_t>, 3> cuts;
    };
    const std::vector<Part> parts = {{"2 blocks along x (21 | 27 cells), unequal", {{{21}, {}, {}}}}, {"2 x 2 blocks (x cut 21, y cut 14), unequal", {{{21}, {14}, {}}}}};
    for (const Part& part : parts) {
        INFO(part.name);
        Cylinder cyl;
        const md::ModelConfig cfg = cyl.config("streaming.inplace");
        m24::Single single(cfg);
        const Codes codes = codes_of(single.built.registry);
        std::unique_ptr<sm::BlockGroup> group = make_body_group(cyl, cfg, part.cuts);
        std::unique_ptr<sm::BlockGroup> control = make_body_group(cyl, cfg, part.cuts, sm::GeometryFault::ghost_density_one);
        REQUIRE(group->size() == (part.cuts[1].empty() ? 2u : 4u));
        start_single(single, cyl);
        start_group(*group, cyl, codes);
        start_group(*control, cyl, codes);
        {
            INFO("before the first step");
            CHECK(diff_group(single, *group).total() == 0);
        }
        std::size_t group_diff = 0, control_diff = 0, checks = 0;
        for (std::uint64_t t = 0; t < Cylinder::kSteps;) {
            single.drv.run(1, "lean");
            group->run(1, "lean");
            control->run(1, "lean");
            ++t;
            Conversion cv;
            if (cyl.update(t, cv, codes)) {
                move_single(single.drv, cv);
                move_group(*group, cv);
                move_group(*control, cv);
            }
            if (t % kCheckEvery != 0) continue;
            ++checks;
            const GroupDiff dg = diff_group(single, *group);
            INFO("t = " << t << ": group differs from the single block in incoming " << dg.in << ", outgoing " << dg.out << ", raw slots " << dg.raw << ", cell types " << dg.celltype << ", u " << dg.u);
            CHECK(dg.in == 0);
            CHECK(dg.out == 0);
            CHECK(dg.raw == 0);
            CHECK(dg.celltype == 0);
            CHECK(dg.u == 0);
            group_diff += dg.total();
            control_diff += diff_group(single, *control).total();
        }
        CHECK(checks == 6);
        CHECK(group_diff == 0);
        CHECK(control_diff > 0);
        CHECK(cyl.revoxelisations >= 40);
        CHECK(cyl.uncovered >= 100);
    }
}
