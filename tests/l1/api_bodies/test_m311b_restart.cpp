#include <doctest/doctest.h>

#include "bodies_front_rig.hpp"

namespace {

using namespace m311b;

constexpr std::uint64_t kTotal = 400, kHalf = 200;

ol::Simulation declared(const Scenario& sc, const fs::path& root, bool si = false) {
    ol::Options o = opts_b(sc.shape, {1, 1, 1}, "D2Q9", 0.1);
    ol::ShapeSpec spec = sc.spec;
    if (si) {
        o.units = std::array<std::pair<double, double>, 3>{std::pair<double, double>{8.0, 16.0}, std::pair<double, double>{2.0, 0.0625}, std::pair<double, double>{4.0, 1.0}};
        spec = sphere({12.0, 8.0, 0.0}, 1.65, true);
    }
    ol::Simulation s(o);
    s.geometry_add_moving(spec, sc.motion.to_api());
    s.checkpoint(root / "ck", 1000000, 2);
    return s;
}

ol::MotionFunctions functions_of(const Scenario& sc, double scale = 1.0) {
    ol::MotionFunctions f;
    if (sc.motion.position_fn) {
        const auto fn = sc.motion.position_fn;
        f.position[sc.motion.position_name] = [fn, scale](double t) {
            std::array<double, 3> x = fn(t);
            for (double& c : x) c *= scale;
            return x;
        };
    }
    return f;
}

struct Result {
    std::size_t field_diff = 0, pops_diff = 0;
    std::size_t pops_bytes = 0;
};
Result val5(const Scenario& sc, const std::string& test, const ol::MotionFunctions& at_restart, bool check, bool si = false) {
    const fs::path d = out_dir(test);
    const fs::path A = d / "A", B = d / "B";
    Fields ref;
    Pops pa;
    {
        ol::Simulation a = declared(sc, A, si);
        a.run(kTotal);
        a.write_checkpoint();
        ref = snapshot(a);
        pa = checkpoint_pops(ckpt_dir(A / "ck", kTotal));
    }
    {
        ol::Simulation b = declared(sc, B, si);
        b.run(kHalf);
        b.write_checkpoint();
    }
    REQUIRE(ckpt_steps(B / "ck") == std::vector<std::uint64_t>{kHalf});
    ol::Simulation r = ol::Simulation::restart(ckpt_dir(B / "ck", kHalf), {}, ol::RestartOptions{.motions = at_restart, .blocks = {}});
    if (check) CHECK(r.time() == kHalf);
    r.run(kHalf);
    r.write_checkpoint();
    if (check) CHECK(r.time() == kTotal);
    const Fields got = snapshot(r);
    const Pops pb = checkpoint_pops(ckpt_dir(B / "ck", kTotal));
    Result res;
    res.field_diff = compare_fields_fluid_rho(ref, got, test, check);
    res.pops_bytes = pa.bytes.size();
    res.pops_diff = count_diff(pa.bytes, pb.bytes) + (pa.parity != pb.parity ? 1 : 0) + (pa.dims != pb.dims ? 1 : 0);
    if (check) {
        CHECK_MESSAGE(res.pops_diff == 0, test << ": the populations of the checkpoint of step " << kTotal << " differ in " << res.pops_diff << " bytes");
        CHECK(res.pops_bytes > 0);
    }
    return res;
}

}

TEST_CASE("moving body with a table motion: 400 steps equal 200 + checkpoint + restart + 200, bit for bit") {
    const Scenario sc = osc_scenario(false);
    const Result r = val5(sc, "m311b_val5_table", ol::MotionFunctions{}, true);
    CHECK(r.pops_bytes > 0);
    CHECK_MESSAGE(revox_steps(sc, kTotal).size() >= 30, "the body is re-voxelised too rarely for the case to mean anything");
}

TEST_CASE("moving body with a callable motion (stored by name): bit for bit, and the other callable of a negative control differs") {
    const Scenario sc = osc_scenario(true);
    const Result r = val5(sc, "m311b_val5_callable", functions_of(sc), true);
    CHECK(r.pops_bytes > 0);
    CHECK_MESSAGE(revox_steps(sc, kTotal).size() >= 30, "the body is re-voxelised too rarely for the case to mean anything");
    const Result bad = val5(sc, "m311b_val5_callable_other", functions_of(sc, 1.02), false);
    CHECK_MESSAGE(bad.field_diff + bad.pops_diff > 0, "a different callable gives the same state: the comparison cannot fail");
}

TEST_CASE("a callable motion that is missing at the restart is refused, by name; a table motion needs none") {
    const Scenario sc = osc_scenario(true);
    const fs::path d = out_dir("m311b_io19_missing");
    {
        ol::Simulation b = declared(sc, d);
        b.run(40);
        b.write_checkpoint();
    }
    const fs::path ck = ckpt_dir(d / "ck", 40);
    const auto refused = [&](const ol::MotionFunctions& f, const char* what) {
        const Thrown t = catch_error([&] { (void)ol::Simulation::restart(ck, {}, ol::RestartOptions{.motions = f, .blocks = {}}); });
        CHECK_MESSAGE(t.thrown, what << ": the restart was accepted");
        CHECK_MESSAGE((t.kind == turbolbm::ErrorKind::InvalidArgument || t.kind == turbolbm::ErrorKind::Configuration), what << ": kind " << static_cast<int>(t.kind));
        CHECK_MESSAGE(has(t.message, "IO-19"), what << ": " << t.message);
        CHECK_MESSAGE(has(t.message, "osc_disc"), what << " (the name is missing from the message): " << t.message);
    };
    refused(ol::MotionFunctions{}, "no callables given");
    ol::MotionFunctions other;
    other.position["another_name"] = osc_position;
    refused(other, "a callable of another name");
    ol::MotionFunctions only_angle;
    only_angle.angle["osc_disc"] = [](double) { return 0.0; };
    refused(only_angle, "the name registered for the wrong quantity");
    ol::Simulation ok = ol::Simulation::restart(ck, {}, ol::RestartOptions{.motions = functions_of(sc), .blocks = {}});
    CHECK(ok.time() == 40);
    const Scenario tab = osc_scenario(false);
    const fs::path d2 = out_dir("m311b_io19_table");
    {
        ol::Simulation b = declared(tab, d2);
        b.run(40);
        b.write_checkpoint();
    }
    ol::Simulation ok2 = ol::Simulation::restart(ckpt_dir(d2 / "ck", 40), {}, ol::RestartOptions{});
    CHECK(ok2.time() == 40);
}

TEST_CASE("restart with units: a callable motion with a shape given in SI continues bit for bit when the callable is given again") {
    const Scenario sc = osc_scenario(true);
    const Result r = val5(sc, "m311b_val5_si_callable", functions_of(sc), true, true);
    CHECK(r.pops_bytes > 0);
}
