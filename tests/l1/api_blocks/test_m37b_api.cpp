#include <doctest/doctest.h>

#include <algorithm>

#include "m312_rig.hpp"
#include "api_bodies/bodies_front_rig.hpp"

using namespace m312;

namespace {

std::size_t product(const Part& p) { return static_cast<std::size_t>(p[0]) * p[1] * p[2]; }

std::size_t block_files(const fs::path& ckdir) {
    std::size_t n = 0;
    for (std::size_t b = 0;; ++b) {
        if (!fs::exists(ckdir / ("block_" + std::to_string(b) + ".h5"))) break;
        ++n;
    }
    std::size_t all = 0;
    for (const auto& e : fs::directory_iterator(ckdir))
        if (e.path().extension() == ".h5") ++all;
    return all == n ? n : all + 1000;
}

ol::Options with_mode(ol::Options o, const char* wall) {
    o.wall_mode = wall;
    return o;
}

void val5_other_partition(const char* wall, const char* name) {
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
        ol::Simulation A(with_mode(opts_b(kCase1, {1, 1, 1}, "D3Q19", kCase1Nu), wall));
        declare(A, ref_out, d / "ref_ck");
        A.run(10);
        A.set_parameter("body_force", {4e-5, 0.0, 0.0});
        A.run(30);
        ref = snapshot(A);
        ref_rows = A.diagnostic_values("drag");
    }
    REQUIRE(ref_rows.size() == 8);
    CHECK(vtkhdf_files(ref_out).size() == 4);

    for (const Part& target : std::vector<Part>{{1, 1, 1}, {1, 2, 2}, {2, 2, 1}}) {
        INFO("written on 2x1x1, restarted on " << label(target) << ", " << wall);
        const fs::path dir = d / ("to_" + label(target));
        const fs::path out = dir / "out", ck = dir / "ck";
        {
            ol::Simulation B(with_mode(opts_b(kCase1, {2, 1, 1}, "D3Q19", kCase1Nu), wall));
            declare(B, out, ck);
            B.run(10);
            B.set_parameter("body_force", {4e-5, 0.0, 0.0});
            B.run(10);
            B.write_checkpoint();
            CHECK(B.time() == 20);
        }
        CHECK(ckpt_steps(ck) == std::vector<std::uint64_t>{20});
        CHECK(block_files(ckpt_dir(ck, 20)) == 2);

        ol::Simulation C = ol::Simulation::restart(ck, {}, ol::RestartOptions{.motions = {}, .blocks = target});
        CHECK(C.time() == 20);
        if (target != Part{1, 1, 1}) {
            std::size_t block_lines = 0;
            for (const std::string& l : lines_of(C.describe()))
                if (starts_with(l, "block ")) ++block_lines;
            CHECK_MESSAGE(block_lines == product(target), "describe() lists " << block_lines << " blocks");
        }
        C.run(20);
        CHECK(C.time() == 40);
        compare_fields(ref, snapshot(C), "restart on " + label(target));
        CHECK_MESSAGE(same_rows(ref_rows, C.diagnostic_values("drag")), "the force rows after restart-on-another-partition and continue differ from the uninterrupted single block");
        compare_outputs(ref_out, out, {"rho", "u"}, "restart on " + label(target));
        CHECK_MESSAGE(manifest_blocks(out) == product(target), "the output manifest lists " << manifest_blocks(out) << " [[block]] tables");

        C.write_checkpoint();
        CHECK_MESSAGE(block_files(ckpt_dir(ck, 40)) == product(target), "a checkpoint written after the restart holds " << block_files(ckpt_dir(ck, 40)) << " block files");
        CHECK(fs::exists(ckpt_dir(ck, 20)));
    }

    {
        const fs::path dir = d / "control";
        ol::Simulation B(with_mode(opts_b(kCase1, {2, 1, 1}, "D3Q19", kCase1Nu), wall));
        declare(B, dir / "out", dir / "ck");
        B.run(10);
        B.set_parameter("body_force", {4e-5, 0.0, 0.0});
        B.run(10);
        B.write_checkpoint();
        ol::Simulation C = ol::Simulation::restart(dir / "ck", {}, ol::RestartOptions{.motions = {}, .blocks = Part{1, 2, 2}});
        C.run(19);
        CHECK(compare_fields(ref, snapshot(C), "19 steps", false) > 0);
    }
}

}

TEST_CASE("restart on another partition through the API") { val5_other_partition("one_step", "m37b_other_partition"); }

TEST_CASE("restart on another partition through the API, implicit wall mode") { val5_other_partition("implicit", "m37b_other_partition_implicit"); }

TEST_CASE("two restarts on two other partitions in a row") {
    const fs::path d = out_dir("m37b_two_restarts");
    const auto declare = [](ol::Simulation& s, const fs::path& ck) {
        (void)declare_case1(s, 5, 4, 5, "drag");
        s.checkpoint(ck, 1000000, 3);
    };
    Fields ref;
    std::vector<std::array<double, 7>> ref_rows;
    {
        ol::Simulation A(opts_b(kCase1, {1, 1, 1}, "D3Q19", kCase1Nu));
        declare(A, d / "ref_ck");
        A.run(40);
        ref = snapshot(A);
        ref_rows = A.diagnostic_values("drag");
    }
    const fs::path ck = d / "ck";
    {
        ol::Simulation B(opts_b(kCase1, {2, 1, 1}, "D3Q19", kCase1Nu));
        declare(B, ck);
        B.run(10);
        B.write_checkpoint();
    }
    {
        ol::Simulation C = ol::Simulation::restart(ck, {}, ol::RestartOptions{.motions = {}, .blocks = Part{1, 2, 2}});
        C.run(10);
        C.write_checkpoint();
        CHECK(block_files(ckpt_dir(ck, 20)) == 4);
    }
    ol::Simulation E = ol::Simulation::restart(ck, {}, ol::RestartOptions{.motions = {}, .blocks = Part{2, 2, 1}});
    CHECK(E.time() == 20);
    E.run(20);
    compare_fields(ref, snapshot(E), "two restarts on two partitions");
    CHECK(same_rows(ref_rows, E.diagnostic_values("drag")));
}

TEST_CASE("an edited partition entry is refused also when a partition is asked for at restart") {
    const fs::path d = out_dir("m37b_edited_entry");
    const fs::path src = d / "src";
    {
        ol::Simulation s(opts_b(kCase1, {2, 2, 1}, "D3Q19", kCase1Nu));
        (void)declare_case1(s);
        s.checkpoint(src / "ck", 1000000);
        s.run(6);
        s.write_checkpoint();
    }
    const fs::path edited = d / "edited";
    fs::copy(src, edited, fs::copy_options::recursive);
    {
        const fs::path toml = ckpt_dir(edited / "ck", 6) / "checkpoint.toml";
        std::ifstream in(toml, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        in.close();
        const std::string from = "blocks = [ 2, 2, 1 ]";
        const std::size_t at = text.find(from);
        REQUIRE_MESSAGE(at != std::string::npos, "no '" << from << "' in the checkpoint file");
        text.replace(at, from.size(), "blocks = [ 1, 2, 2 ]");
        std::ofstream out(toml, std::ios::binary | std::ios::trunc);
        out << text;
    }
    for (const Part& asked : std::vector<Part>{{2, 2, 1}, {1, 2, 2}, {1, 1, 1}}) {
        INFO("asked " << label(asked));
        const Thrown t = catch_error([&] { (void)ol::Simulation::restart(edited / "ck", {}, ol::RestartOptions{.motions = {}, .blocks = asked}); });
        CHECK_MESSAGE(t.thrown, "the edited checkpoint was accepted");
        CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK_MESSAGE(has(t.message, "IO-19"), t.message);
    }
    ol::Simulation r = ol::Simulation::restart(src / "ck", {}, ol::RestartOptions{.motions = {}, .blocks = Part{1, 2, 2}});
    CHECK(r.time() == 6);
}

TEST_CASE("a partition that cannot be built is refused at restart") {
    const fs::path d = out_dir("m37b_unbuildable");
    {
        ol::Simulation s(opts_b(kCase1, {2, 1, 1}, "D3Q19", kCase1Nu));
        (void)declare_case1(s);
        s.checkpoint(d / "ck", 1000000);
        s.run(4);
        s.write_checkpoint();
    }
    const Thrown t = catch_error([&] { (void)ol::Simulation::restart(d / "ck", {}, ol::RestartOptions{.motions = {}, .blocks = Part{1, 1, 11}}); });
    CHECK_MESSAGE(t.thrown, "11 blocks along an axis of 10 cells was accepted");
    CHECK_MESSAGE((t.kind == turbolbm::ErrorKind::InvalidArgument || t.kind == turbolbm::ErrorKind::Configuration), "kind " << static_cast<int>(t.kind));
    CHECK(ckpt_steps(d / "ck") == std::vector<std::uint64_t>{4});
    ol::Simulation ok = ol::Simulation::restart(d / "ck", {}, ol::RestartOptions{.motions = {}, .blocks = Part{1, 1, 2}});
    CHECK(ok.time() == 4);
}

TEST_CASE("restart from a copied root on a new partition") {
    const fs::path d = out_dir("m37b_copied_root");
    const fs::path A = d / "A", B = d / "B";
    const auto declare = [](ol::Simulation& s, const fs::path& root) {
        shear_wave(s);
        s.checkpoint(root / "ckpt", 10, 2);
        s.output_fields((root / "out").string(), {"rho", "u"}, 10);
    };
    const auto tree = [](const fs::path& root) {
        std::map<std::string, std::pair<std::uintmax_t, std::uint64_t>> m;
        for (const auto& e : fs::recursive_directory_iterator(root)) {
            if (!e.is_regular_file()) continue;
            std::ifstream in(e.path(), std::ios::binary);
            std::uint64_t h = 1469598103934665603ull;
            char c;
            while (in.get(c)) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull;
            m[fs::relative(e.path(), root).generic_string()] = {fs::file_size(e.path()), h};
        }
        return m;
    };
    {
        ol::Simulation s(opts_b({12, 12, 1}, {2, 1, 1}, "D2Q9", 0.1));
        declare(s, A);
        s.run(20);
    }
    const auto before = tree(A);
    REQUIRE(before.size() > 4);
    fs::copy(A, B, fs::copy_options::recursive);

    Fields ref;
    {
        ol::Simulation r(opts_b({12, 12, 1}, {1, 1, 1}, "D2Q9", 0.1));
        declare(r, d / "R");
        r.run(40);
        ref = snapshot(r);
    }
    {
        ol::Simulation C = ol::Simulation::restart(B / "ckpt", {}, ol::RestartOptions{.motions = {}, .blocks = Part{2, 2, 1}});
        CHECK(C.time() == 20);
        C.run(10);
        CHECK(C.time() == 30);
    }
    CHECK_MESSAGE(before == tree(A), "a file under the original tree changed or appeared by the restart on a new partition");
    CHECK(ckpt_steps(A / "ckpt") == std::vector<std::uint64_t>{10, 20});
    CHECK(ckpt_steps(B / "ckpt") == std::vector<std::uint64_t>{20, 30});
    CHECK(block_files(ckpt_dir(B / "ckpt", 30)) == 4);
    CHECK(block_files(ckpt_dir(B / "ckpt", 20)) == 2);
    {
        ol::Simulation E = ol::Simulation::restart(B / "ckpt");
        CHECK(E.time() == 30);
        std::size_t block_lines = 0;
        for (const std::string& l : lines_of(E.describe()))
            if (starts_with(l, "block ")) ++block_lines;
        CHECK_MESSAGE(block_lines == 4, "the second restart has " << block_lines << " blocks, not the 4 of the stored partition");
        E.run(10);
        CHECK(E.time() == 40);
        compare_fields(ref, snapshot(E), "second restart without blocks");
    }
    CHECK(before == tree(A));
}

namespace {

ol::Simulation declare_moving(const m311b::Scenario& sc, const Part& blocks, const fs::path& root) {
    ol::Simulation s(opts_b(sc.shape, blocks, "D2Q9", 0.1));
    const ol::Body b = s.geometry_add_moving(sc.spec, sc.motion.to_api(), true);
    s.diagnostic_force("f", b, 5, 4, 0);
    s.checkpoint(root / "ck", 1000000, 2);
    s.output_fields((root / "out").string(), {"rho"}, 1000000);
    return s;
}

std::int64_t body_moves_of(const fs::path& out) { return int_of(read_toml(out / "run_manifest.toml"), "run.body_moves", -1); }

std::uint64_t step_between_revoxelisations(const m311b::Scenario& sc) {
    const std::vector<std::uint64_t> rv = m311b::revox_steps(sc, 400);
    for (std::size_t i = 0; i + 1 < rv.size(); ++i)
        if (rv[i] >= 100 && rv[i + 1] - rv[i] >= 4) return rv[i] + 2;
    return 0;
}

void moving_body_restart(bool callable, const char* name) {
    const m311b::Scenario sc = m311b::osc_scenario(callable);
    const std::uint64_t n = step_between_revoxelisations(sc);
    REQUIRE_MESSAGE(n > 0, "no gap of 4 steps between re-voxelisations after step 100");
    {
        const std::vector<std::uint64_t> rv = m311b::revox_steps(sc, 400);
        CHECK_MESSAGE(std::find(rv.begin(), rv.end(), n) == rv.end(), "n = " << n << " is a re-voxelisation step");
        CHECK_MESSAGE(std::find(rv.begin(), rv.end(), n - 1) == rv.end(), "n - 1 is a re-voxelisation step");
        CHECK(std::count_if(rv.begin(), rv.end(), [&](std::uint64_t r) { return r <= n; }) >= 5);
    }
    ol::MotionFunctions again;
    if (callable) again.position[sc.motion.position_name] = m311b::osc_position;
    const fs::path d = out_dir(name);

    Fields ref;
    std::vector<std::array<double, 7>> ref_rows;
    std::int64_t ref_moves = -1;
    {
        ol::Simulation A = declare_moving(sc, {1, 1, 1}, d / "ref");
        A.run(2 * n);
        ref = snapshot(A);
        ref_rows = A.diagnostic_values("f");
        ref_moves = body_moves_of(d / "ref" / "out");
    }
    REQUIRE(ref_rows.size() >= 40);
    CHECK(ref_moves > 0);

    for (const Part& target : std::vector<Part>{{1, 1, 1}, {1, 2, 1}, {2, 2, 1}}) {
        INFO("written on 2x1x1 at step " << n << ", restarted on " << label(target) << (callable ? ", callable" : ", table"));
        const fs::path dir = d / ("to_" + label(target));
        {
            ol::Simulation B = declare_moving(sc, {2, 1, 1}, dir);
            B.run(n - 1);
            B.write_checkpoint();
            B.run(1);
            B.write_checkpoint();
        }
        REQUIRE(ckpt_steps(dir / "ck") == std::vector<std::uint64_t>{n - 1, n});
        {
            ol::Simulation C = ol::Simulation::restart(ckpt_dir(dir / "ck", n), {}, ol::RestartOptions{.motions = again, .blocks = target});
            CHECK(C.time() == n);
            C.run(n);
            CHECK(C.time() == 2 * n);
            const Fields got = snapshot(C);
            const std::size_t diff = m311b::compare_fields_fluid_rho(ref, got, "moving body restarted on " + label(target));
            CHECK_MESSAGE(diff == 0, diff << " bytes differ");
            const std::vector<std::array<double, 7>> rows = C.diagnostic_values("f");
            REQUIRE(rows.size() == ref_rows.size());
            std::size_t force_bad = 0, torque_bad = 0, time_bad = 0;
            for (std::size_t r = 0; r < rows.size(); ++r) {
                if (bits(rows[r][0]) != bits(ref_rows[r][0])) ++time_bad;
                for (std::size_t c = 1; c <= 3; ++c) force_bad += bits(rows[r][c]) != bits(ref_rows[r][c]) ? 1 : 0;
                for (std::size_t c = 4; c <= 6; ++c) torque_bad += bits(rows[r][c]) != bits(ref_rows[r][c]) ? 1 : 0;
            }
            CHECK_MESSAGE(time_bad == 0, time_bad << " force rows with another time");
            CHECK_MESSAGE(force_bad == 0, force_bad << " force values differ from the uninterrupted run");
            CHECK_MESSAGE(torque_bad == 0, torque_bad << " torque values differ from the uninterrupted run");
            CHECK_MESSAGE(body_moves_of(dir / "out") == ref_moves, "[run] body_moves " << body_moves_of(dir / "out") << " against " << ref_moves);
        }
        {
            ol::Simulation E = ol::Simulation::restart(ckpt_dir(dir / "ck", n - 1), {}, ol::RestartOptions{.motions = again, .blocks = target});
            CHECK(E.time() == n - 1);
            E.run(n);
            CHECK(E.time() == 2 * n - 1);
            CHECK_MESSAGE(m311b::compare_fields_fluid_rho(ref, snapshot(E), "control", false) > 0, "a restart one step earlier gives the state of step 2 n");
        }
    }
}

}

TEST_CASE("moving body, restart on another partition: table motion") { moving_body_restart(false, "m37b_moving_table"); }

TEST_CASE("moving body, restart on another partition: callable motion given again at restart") { moving_body_restart(true, "m37b_moving_callable"); }
