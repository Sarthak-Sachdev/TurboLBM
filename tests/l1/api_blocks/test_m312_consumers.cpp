#include <doctest/doctest.h>

#include "m312_rig.hpp"

using namespace m312;

namespace {

struct Case1Run {
    Fields f0, f50;
    std::vector<std::array<double, 7>> rows;
    ol::Simulation::ForceValue force{};
    std::string describe;
    fs::path out;
};

Case1Run run_case1(const Part& blocks, const fs::path& dir, const char* wall_mode = "one_step") {
    Case1Run r;
    r.out = dir / "out";
    ol::Options o = opts_b(kCase1, blocks, "D3Q19", kCase1Nu);
    o.wall_mode = wall_mode;
    ol::Simulation sim(o);
    const ol::Body b = declare_case1_mode(sim, wall_mode, 5, 4, 5, "drag");
    sim.output_fields(r.out.string(), {"rho", "u"}, 7);
    sim.finalize();
    r.f0 = snapshot(sim);
    REQUIRE(sim.time() == 0);
    sim.run(50);
    REQUIRE(sim.time() == 50);
    r.f50 = snapshot(sim);
    r.rows = sim.diagnostic_values("drag");
    r.force = sim.forces(b);
    r.describe = sim.describe();
    return r;
}

}

TEST_CASE("consumers on blocks") {
    const fs::path d = out_dir("arch19_consumers_on_blocks");
    const Case1Run ref = run_case1({1, 1, 1}, d / "ref");
    CHECK(vtkhdf_files(ref.out).size() == 7);
    REQUIRE(ref.rows.size() == 10);
    double fmax = 0.0;
    for (const auto& r : ref.rows) fmax = std::max(fmax, std::fabs(r[1]));
    CHECK(fmax > 1e-9);
    CHECK(compare_fields(ref.f0, ref.f50, "t=0 against t=50", false) > 0);
    CHECK(ref.force.links > 0);
    CHECK(ref.force.step == 50);
    for (std::size_t r = 0; r < ref.rows.size(); ++r) CHECK(ref.rows[r][0] == 5.0 * static_cast<double>(r + 1));

    for (const Part& p : partitions()) {
        INFO("blocks " << label(p));
        const Case1Run g = run_case1(p, d / label(p));
        compare_fields(ref.f0, g.f0, "time 0, blocks " + label(p));
        compare_fields(ref.f50, g.f50, "time 50, blocks " + label(p));
        CHECK_MESSAGE(same_rows(ref.rows, g.rows), "the force rows differ, blocks " << label(p));
        CHECK_MESSAGE(same_force(ref.force, g.force), "forces(body) differs, blocks " << label(p));
        compare_outputs(ref.out, g.out, {"rho", "u"}, "blocks " + label(p));
        CHECK_MESSAGE(manifest_blocks(g.out) == static_cast<std::size_t>(p[0]) * p[1] * p[2], "the run manifest lists the blocks of the partition");
        CHECK(manifest_blocks(ref.out) == 1);
        const auto files = vtkhdf_files(g.out);
        REQUIRE(!files.empty());
        CHECK(H5(files.begin()->second).dims("/VTKHDF/PointData/u") == std::vector<hsize_t>{10, 12, 16, 3});
    }

    {
        ol::Simulation sim(opts_b(kCase1, {2, 2, 1}, "D3Q19", kCase1Nu));
        (void)declare_case1(sim, 5, 4, 5, "drag");
        sim.output_fields((d / "ctl" / "out").string(), {"rho", "u"}, 7);
        sim.set_parameter("body_force", {8e-5, 0.0, 0.0});
        sim.run(50);
        const Fields f = snapshot(sim);
        CHECK(compare_fields(ref.f50, f, "control", false) > 0);
        CHECK_FALSE(same_rows(ref.rows, sim.diagnostic_values("drag")));
    }
}

TEST_CASE("consumers on blocks, implicit wall mode") {
    const fs::path d = out_dir("arch19_consumers_on_blocks_implicit");
    const Case1Run ref = run_case1({1, 1, 1}, d / "ref", "implicit");
    const Case1Run one_step = run_case1({1, 1, 1}, d / "one_step", "one_step");
    CHECK(compare_fields(ref.f50, one_step.f50, "implicit against one_step", false) > 0);
    CHECK(vtkhdf_files(ref.out).size() == 7);
    for (const Part& p : std::vector<Part>{{2, 2, 1}, {2, 2, 2}}) {
        INFO("blocks " << label(p));
        const Case1Run g = run_case1(p, d / label(p), "implicit");
        compare_fields(ref.f0, g.f0, "time 0, blocks " + label(p));
        compare_fields(ref.f50, g.f50, "time 50, blocks " + label(p));
        CHECK_MESSAGE(same_rows(ref.rows, g.rows), "the force rows differ, blocks " << label(p));
        CHECK_MESSAGE(same_force(ref.force, g.force), "forces(body) differs, blocks " << label(p));
        compare_outputs(ref.out, g.out, {"rho", "u"}, "implicit, blocks " + label(p));
    }
}

TEST_CASE("consumer due at step 25 on blocks") {
    out_dir("val21_on_blocks");
    const auto declare = [](ol::Simulation& s) { (void)declare_case1(s); };
    ol::Simulation single(opts_b(kCase1, {1, 1, 1}, "D3Q19", kCase1Nu));
    declare(single);
    single.run(50);
    const Fields ref = snapshot(single);

    for (const Part& p : std::vector<Part>{{2, 2, 1}, {3, 1, 1}}) {
        INFO("blocks " << label(p));
        ol::Simulation pieces(opts_b(kCase1, p, "D3Q19", kCase1Nu));
        declare(pieces);
        pieces.run(25);
        const ol::FieldArray u25 = pieces.field_host("u");
        CHECK(u25.valid_time.value_or(0) == 25);
        pieces.run(25);
        CHECK(pieces.time() == 50);
        compare_fields(ref, snapshot(pieces), "run(25) host run(25), blocks " + label(p));

        ol::Simulation whole(opts_b(kCase1, p, "D3Q19", kCase1Nu));
        declare(whole);
        whole.run(50);
        compare_fields(ref, snapshot(whole), "run(50), blocks " + label(p));

        ol::Simulation shorter(opts_b(kCase1, p, "D3Q19", kCase1Nu));
        declare(shorter);
        shorter.run(49);
        CHECK(compare_fields(ref, snapshot(shorter), "49 steps", false) > 0);
    }

    const auto strict_at_25 = [&](const Part& p, bool with_consumer, const fs::path& dir) {
        ol::Options o = opts_b(kCase1, p, "D3Q19", kCase1Nu);
        o.policy = "strict";
        ol::Simulation s(o);
        declare(s);
        if (with_consumer) s.output_fields((dir / "out").string(), {"rho"}, 25);
        s.run(25);
        std::vector<Read> reads;
        reads.push_back(read_or_error(s, "rho"));
        reads.push_back(read_or_error(s, "u"));
        reads.push_back(read_or_error(s, "celltype"));
        return reads;
    };
    {
        const fs::path d = out_dir("val21_on_blocks_strict");
        const std::vector<Read> r1 = strict_at_25({1, 1, 1}, false, d / "s1");
        REQUIRE(r1.size() == 3);
        CHECK(r1[0].thrown);
        CHECK(r1[0].kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_FALSE(r1[2].thrown);
        for (const Part& p : std::vector<Part>{{2, 1, 1}, {2, 2, 1}}) {
            const std::vector<Read> rg = strict_at_25(p, false, d / ("g" + label(p)));
            for (std::size_t i = 0; i < 3; ++i) {
                CHECK_MESSAGE(rg[i].thrown == r1[i].thrown, "strict, no consumer, field " << i << ", blocks " << label(p));
                CHECK(rg[i].kind == r1[i].kind);
                if (!rg[i].thrown && !r1[i].thrown) CHECK(same_bytes(rg[i].array.bytes, r1[i].array.bytes));
            }
        }
        const std::vector<Read> c1 = strict_at_25({1, 1, 1}, true, d / "c1");
        for (const Part& p : std::vector<Part>{{2, 1, 1}, {2, 2, 1}}) {
            const std::vector<Read> cg = strict_at_25(p, true, d / ("cg" + label(p)));
            for (std::size_t i = 0; i < 3; ++i) {
                CHECK_MESSAGE(cg[i].thrown == c1[i].thrown, "strict, consumer due at 25, field " << i << ", blocks " << label(p));
                if (!cg[i].thrown && !c1[i].thrown) {
                    CHECK(same_bytes(cg[i].array.bytes, c1[i].array.bytes));
                    CHECK(cg[i].array.valid_time == c1[i].array.valid_time);
                }
            }
        }
    }
}

TEST_CASE("output at the end of a run on blocks") {
    const fs::path d = out_dir("arch9_output_at_end_on_blocks");
    const auto go = [&](const Part& p, const char* name, std::vector<std::uint64_t> pieces) {
        const fs::path out = d / name / "out";
        ol::Simulation s(opts_b(kCase1, p, "D3Q19", kCase1Nu));
        (void)declare_case1(s);
        s.output_fields(out.string(), {"rho", "u"}, 10);
        for (const std::uint64_t n : pieces) s.run(n);
        return std::make_pair(out, snapshot(s));
    };
    const auto ref20 = go({1, 1, 1}, "ref20", {20});
    const auto ref15 = go({1, 1, 1}, "ref15", {15});
    const auto g20 = go({2, 2, 1}, "g20", {20});
    const auto g10 = go({2, 2, 1}, "g10", {10, 10});
    const auto g15 = go({2, 2, 1}, "g15", {15});
    compare_outputs(ref20.first, g20.first, {"rho", "u"}, "run(20)");
    compare_outputs(ref20.first, g10.first, {"rho", "u"}, "run(10) run(10)");
    compare_outputs(ref15.first, g15.first, {"rho", "u"}, "run(15)");
    compare_fields(ref20.second, g20.second, "run(20)");
    compare_fields(ref20.second, g10.second, "run(10) run(10)");
    compare_fields(ref15.second, g15.second, "run(15)");
    CHECK(vtkhdf_files(ref15.first).size() == 1);
}

TEST_CASE("set_parameter on blocks") {
    out_dir("arch41_set_parameter_on_blocks");
    const auto go = [](const Part& p, bool change) {
        ol::Simulation s(opts_b(kCase1, p, "D3Q19", kCase1Nu));
        const ol::Body b = declare_case1(s, 5, 100, 5, "drag");
        s.run(10);
        if (change) s.set_parameter("body_force", {6e-5, 1e-5, 0.0});
        s.run(20);
        if (change) s.set_parameter("body_force", {-3e-5, 0.0, 2e-5});
        s.run(20);
        struct R { Fields f; std::vector<std::array<double, 7>> rows; ol::Simulation::ForceValue fv; } r;
        r.f = snapshot(s);
        r.rows = s.diagnostic_values("drag");
        r.fv = s.forces(b);
        return r;
    };
    const auto ref = go({1, 1, 1}, true);
    const auto unchanged = go({1, 1, 1}, false);
    CHECK(compare_fields(ref.f, unchanged.f, "control", false) > 0);
    CHECK_FALSE(same_rows(ref.rows, unchanged.rows));
    for (const Part& p : std::vector<Part>{{2, 1, 1}, {2, 2, 2}, {3, 1, 1}}) {
        INFO("blocks " << label(p));
        const auto g = go(p, true);
        compare_fields(ref.f, g.f, "blocks " + label(p));
        CHECK(same_rows(ref.rows, g.rows));
        CHECK(same_force(ref.fv, g.fv));
        CHECK(compare_fields(unchanged.f, g.f, "control", false) > 0);
    }
}
