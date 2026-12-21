#include <doctest/doctest.h>

#include <cctype>

#include "m312_rig.hpp"

using namespace m312;

namespace {

constexpr std::array<std::uint32_t, 3> kHealthShape{16, 8, 1};

void declare_health(ol::Simulation& s, bool fast) {
    (void)s.geometry_add(box({-1.0, -1.0, -1.0}, {7.5, 9.0, 1.0}), "wall");
    s.init("u", fast ? "where(x >= 8, 0.9, 0), 0" : "0, 0");
}

struct HealthRun {
    Thrown t;
    toml::table manifest;
    fs::path out;
};
HealthRun run_health(const Part& blocks, const fs::path& dir, bool fast, std::uint64_t steps) {
    HealthRun r;
    r.out = dir / "out";
    r.t = catch_error([&] {
        ol::Simulation s(opts_b(kHealthShape, blocks, "D2Q9", 0.1));
        declare_health(s, fast);
        s.output_fields(r.out.string(), {"rho"}, 250);
        s.run(steps);
    });
    if (fs::exists(r.out / "run_manifest.toml")) r.manifest = read_toml(r.out / "run_manifest.toml");
    return r;
}
long count_before(const std::string& msg, const std::string& what) {
    const std::size_t at = msg.find(" cell(s) with " + what);
    if (at == std::string::npos) return -1;
    std::size_t b = at;
    while (b > 0 && std::isdigit(static_cast<unsigned char>(msg[b - 1]))) --b;
    return std::stol(msg.substr(b, at - b));
}

}

TEST_CASE("health stop on blocks") {
    const fs::path d = out_dir("arch30_on_blocks");
    const HealthRun ref = run_health({1, 1, 1}, d / "ref", true, 1500);
    REQUIRE(ref.t.thrown);
    CHECK(ref.t.kind == turbolbm::ErrorKind::Numerical);
    CHECK_MESSAGE(has(ref.t.message, "step 1000"), ref.t.message);
    REQUIRE(int_of(ref.manifest, "health.step") == 1000);
    const std::array<std::uint32_t, 3> cell = {static_cast<std::uint32_t>(int_of(ref.manifest, "health.cell[0]")), static_cast<std::uint32_t>(int_of(ref.manifest, "health.cell[1]")),
                                               static_cast<std::uint32_t>(int_of(ref.manifest, "health.cell[2]"))};
    REQUIRE_MESSAGE(cell[0] >= 8, "the failing cell of the reference is (" << cell[0] << ", " << cell[1] << ", " << cell[2] << "): the case does not separate the blocks");
    const std::string tuple = "(" + std::to_string(cell[0]) + ", " + std::to_string(cell[1]) + ", " + std::to_string(cell[2]) + ")";
    const long ref_invalid = count_before(ref.t.message, "a population"), ref_fast = count_before(ref.t.message, "|u|");
    CHECK((ref_invalid > 0 || ref_fast > 0));

    for (const Part& p : std::vector<Part>{{2, 1, 1}, {2, 2, 1}}) {
        INFO("blocks " << label(p));
        const HealthRun g = run_health(p, d / ("g" + label(p)), true, 1500);
        REQUIRE(g.t.thrown);
        CHECK(g.t.kind == turbolbm::ErrorKind::Numerical);
        CHECK_MESSAGE(has(g.t.message, "step 1000"), g.t.message);
        const std::uint32_t owner = owner_of(kHealthShape, p, cell);
        CHECK_MESSAGE(owner > 0, "the owner of the failing cell is not block 0");
        CHECK_MESSAGE(has(g.t.message, "block " + std::to_string(owner)), g.t.message);
        CHECK_MESSAGE(has(g.t.message, tuple), "the GLOBAL cell " << tuple << " is named: " << g.t.message);
        CHECK_MESSAGE(count_before(g.t.message, "a population") == ref_invalid, "the sum of the invalid cells: " << g.t.message << " against " << ref.t.message);
        CHECK_MESSAGE(count_before(g.t.message, "|u|") == ref_fast, "the sum of the fast cells: " << g.t.message << " against " << ref.t.message);
        CHECK(str_of(g.manifest, "run.status") == "failed");
        CHECK(int_of(g.manifest, "health.step") == 1000);
        CHECK(int_of(g.manifest, "health.block") == static_cast<std::int64_t>(owner));
        for (int a = 0; a < 3; ++a) CHECK(int_of(g.manifest, "health.cell[" + std::to_string(a) + "]") == static_cast<std::int64_t>(cell[static_cast<std::size_t>(a)]));
        compare_outputs(ref.out, g.out, {"rho"}, "health, blocks " + label(p));
        for (const auto& kv : vtkhdf_files(g.out)) CHECK_MESSAGE(kv.first < 1000, "an output file of step " << kv.first << " was written after the failure");
    }
    for (const Part& p : std::vector<Part>{{1, 1, 1}, {2, 1, 1}, {2, 2, 1}}) {
        const HealthRun ok = run_health(p, d / ("ok" + label(p)), false, 1100);
        CHECK_MESSAGE(!ok.t.thrown, "blocks " << label(p) << ": " << ok.t.message);
    }
}

TEST_CASE("stop on blocks") {
    const fs::path d = out_dir("io24_stop_on_blocks");
    const auto declare = [&](ol::Simulation& s, const fs::path& dir) {
        shear_wave(s);
        s.output_fields(dir.string(), {"rho"}, 1000);
        s.checkpoint(dir, 100000);
    };
    Fields ref;
    {
        ol::Simulation r(opts_b({12, 12, 1}, {1, 1, 1}, "D2Q9", 0.1));
        declare(r, d / "ref");
        r.run(200);
        ref = snapshot(r);
    }
    {
        ol::Simulation s(opts_b({12, 12, 1}, {2, 2, 1}, "D2Q9", 0.1));
        declare(s, d / "full");
        s.run(200);
        CHECK(s.time() == 200);
        CHECK_FALSE(s.stopped());
        CHECK(str_of(read_toml(d / "full" / "run_manifest.toml"), "run.status") == "completed");
        compare_fields(ref, snapshot(s), "uninterrupted group");
    }
    const fs::path stopdir = d / "stop";
    {
        ol::Simulation s(opts_b({12, 12, 1}, {2, 2, 1}, "D2Q9", 0.1));
        declare(s, stopdir);
        s.finalize();
        {
            std::ofstream stop(stopdir / "STOP");
            stop << "stop\n";
        }
        s.run(1000);
        CHECK(s.stopped());
        CHECK(s.stop_reason() == ol::StopReason::file);
        CHECK(s.time() == 100);
        CHECK_FALSE(fs::exists(stopdir / "STOP"));
        CHECK(ckpt_steps(stopdir) == std::vector<std::uint64_t>{100});
        for (int b = 0; b < 4; ++b) CHECK_MESSAGE(fs::exists(ckpt_dir(stopdir, 100) / ("block_" + std::to_string(b) + ".h5")), "no file of block " << b);
        const toml::table m = read_toml(stopdir / "run_manifest.toml");
        CHECK(str_of(m, "run.status") == "stopped");
        CHECK(int_of(m, "run.last_step") == 100);
        CHECK(manifest_blocks(stopdir) == 4);
    }
    ol::Simulation c = ol::Simulation::restart(stopdir);
    CHECK(c.time() == 100);
    CHECK_FALSE(c.stopped());
    c.run(100);
    CHECK(c.time() == 200);
    compare_fields(ref, snapshot(c), "100 + restart + 100 on blocks");
    ol::Simulation z(opts_b({12, 12, 1}, {1, 1, 1}, "D2Q9", 0.1));
    shear_wave(z);
    CHECK(compare_fields(ref, snapshot(z), "start", false) > 0);
}

static ol::Options with_wall(ol::Options o, const char* wall) {
    o.wall_mode = wall;
    return o;
}
static void val5_on_blocks(const char* wall, const std::vector<Part>& parts, const char* name) {
    const fs::path d = out_dir(name);
    const auto declare = [wall](ol::Simulation& s, const fs::path& out, const fs::path& ck) {
        (void)declare_case1_mode(s, wall, 5, 4, 5, "drag");
        s.output_fields(out.string(), {"rho", "u"}, 10);
        s.checkpoint(ck, 1000000);
    };
    Fields ref;
    std::vector<std::array<double, 7>> ref_rows;
    const fs::path ref_out = d / "ref_out";
    {
        ol::Simulation A(with_wall(opts_b(kCase1, {1, 1, 1}, "D3Q19", kCase1Nu), wall));
        declare(A, ref_out, d / "ref_ck");
        A.run(10);
        A.set_parameter("body_force", {4e-5, 0.0, 0.0});
        A.run(30);
        ref = snapshot(A);
        ref_rows = A.diagnostic_values("drag");
    }
    REQUIRE(ref_rows.size() == 8);
    CHECK(vtkhdf_files(ref_out).size() == 4);

    for (const Part& p : parts) {
        INFO("blocks " << label(p));
        const fs::path dir = d / label(p);
        const fs::path out = dir / "out", ck = dir / "ck";
        std::vector<std::string> blocks_lines;
        {
            ol::Simulation B(with_wall(opts_b(kCase1, p, "D3Q19", kCase1Nu), wall));
            declare(B, out, ck);
            B.run(10);
            B.set_parameter("body_force", {4e-5, 0.0, 0.0});
            B.run(10);
            B.write_checkpoint();
            CHECK(B.time() == 20);
            for (const std::string& l : lines_of(B.describe()))
                if (starts_with(l, "blocks:") || starts_with(l, "block ")) blocks_lines.push_back(l);
        }
        CHECK(blocks_lines.size() == 1 + static_cast<std::size_t>(p[0]) * p[1] * p[2]);
        CHECK(ckpt_steps(ck) == std::vector<std::uint64_t>{20});
        for (std::uint32_t b = 0; b < p[0] * p[1] * p[2]; ++b) CHECK_MESSAGE(fs::exists(ckpt_dir(ck, 20) / ("block_" + std::to_string(b) + ".h5")), "no file of block " << b);

        ol::Simulation C = ol::Simulation::restart(ck);
        CHECK(C.time() == 20);
        std::vector<std::string> restarted;
        for (const std::string& l : lines_of(C.describe()))
            if (starts_with(l, "blocks:") || starts_with(l, "block ")) restarted.push_back(l);
        CHECK_MESSAGE(restarted == blocks_lines, "the restarted group has another partition than the stored one");
        C.run(20);
        CHECK(C.time() == 40);
        compare_fields(ref, snapshot(C), "restart on blocks " + label(p));
        CHECK_MESSAGE(same_rows(ref_rows, C.diagnostic_values("drag")), "the force rows after restart-and-continue differ from the uninterrupted single block");
        compare_outputs(ref_out, out, {"rho", "u"}, "restart on blocks " + label(p));

        ol::Simulation C2 = ol::Simulation::restart(ckpt_dir(ck, 20));
        C2.run(19);
        CHECK(compare_fields(ref, snapshot(C2), "19 steps", false) > 0);
    }
}

TEST_CASE("through the API on blocks") { val5_on_blocks("one_step", {{2, 2, 1}, {3, 1, 1}}, "val5_through_the_api_on_blocks"); }

TEST_CASE("through the API on blocks, implicit wall mode") { val5_on_blocks("implicit", {{2, 2, 1}, {2, 2, 2}}, "val5_through_the_api_on_blocks_implicit"); }
