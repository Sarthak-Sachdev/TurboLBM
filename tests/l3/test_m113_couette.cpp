#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <set>
#include <string>
#include <vector>

#include "l3_rig.hpp"

using namespace turbolbm_l3;

namespace {

constexpr double kTau = 0.9;
constexpr std::uint32_t kN = 9;
constexpr double kU = 0.1;

CaseConfig couette_config(Lat lat, Op op, bool local, md::Elem store) {
    CaseConfig c;
    c.lat = lat;
    c.op = op;
    c.store = store;
    c.box = {1, kN + 2, 1};
    c.moving = true;
    c.local = local;
    c.tau = kTau;
    return c;
}

struct Result {
    double E = 0.0;
    std::vector<float> u;
    double seconds = 0.0;
};

Result couette_run(Program& prog, double rho0, double lid, double u_ref, std::uint64_t steps) {
    const Lat lat = prog.config().lat;
    const std::size_t N = kN + 2;
    Init s = make_init(lat, N, static_cast<float>(rho0));
    s.kind[0] = 1;
    s.kind[kN + 1] = 2;
    s.rho[0] = s.rho[kN + 1] = 1.0f;
    s.u[kN + 1] = static_cast<float>(lid);
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<sm::Driver> drv = prog.driver();
    load(*drv, prog.built(), s);
    drv->setup();
    check_warnings(*drv, {});
    drv->run(steps, "lean");
    Result r;
    r.u = turbolbm_m09b::floats_of(drv->read("u"));
    REQUIRE(r.u.size() == static_cast<std::size_t>(s.dim) * N);
    std::vector<std::size_t> cells;
    std::vector<std::array<double, 3>> ua;
    for (std::uint32_t y = 1; y <= kN; ++y) {
        cells.push_back(y);
        ua.push_back({u_ref * (static_cast<double>(y) - 0.5) / kN, 0.0, 0.0});
    }
    r.E = vector_error(r.u, N, s.dim, cells, ua);
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

std::string run_name(Lat lat, Op op, bool local, double rho0, md::Elem store) {
    return std::string(name(lat)) + "_" + name(op) + "_" + (local ? "local" : "reference") + "_" + (rho0 > 1.0 ? "1.05" : "1.00") + "_" + name(store);
}

void write_profile(const std::string& run, Lat lat, const Result& r, const std::string& tier) {
    const std::size_t N = kN + 2;
    const int dim = dim_of(lat);
    Csv17 csv({"y", "u_x", "u_a", "u_y", "u_z"});
    for (std::uint32_t y = 1; y <= kN; ++y) {
        const double uy = dim >= 2 ? static_cast<double>(r.u[N + y]) : 0.0;
        const double uz = dim == 3 ? static_cast<double>(r.u[2 * N + y]) : 0.0;
        csv.row({static_cast<double>(y), static_cast<double>(r.u[y]), kU * (static_cast<double>(y) - 0.5) / kN, uy, uz});
    }
    csv.write(output_dir("couette", tier) / (run + ".csv"));
}

struct Row {
    Lat lat;
    Op op;
};
std::vector<Row> f32_rows() {
    std::vector<Row> v;
    for (const Lat l : {Lat::d2q9, Lat::d3q15, Lat::d3q19, Lat::d3q27}) {
        v.push_back({l, Op::srt});
        v.push_back({l, Op::trt});
        if (l != Lat::d3q27) v.push_back({l, Op::mrt_trt});
    }
    return v;
}

void run_program(Lat lat, Op op, bool local, md::Elem store, bool judged, TextCsv& summary, const std::string& tier) {
    Program prog(couette_config(lat, op, local, store));
    for (const double rho0 : {1.0, 1.05}) {
        const std::string run = run_name(lat, op, local, rho0, store);
        INFO("run " << run);
        const Result r = couette_run(prog, rho0, kU, kU, 4000);
        write_profile(run, lat, r, tier);
        const std::string key = rho0 == 1.0 ? "C1/f32" : (local ? "C2/local/f32" : "C2/reference");
        const std::string rk = run_key(rho0 == 1.0 ? "C1" : "C2", name(lat), name(op), kTau, std::string(local ? "local" : "reference") + "_" + name(store));
        const Frozen f = frozen(key);
        if (!judged) {
            MESSAGE("[report " << run << "] E = " << r.E << " (" << key << " threshold " << f.threshold << " is not applied to 16-bit storage), " << r.seconds << " s");
            CHECK(std::isfinite(r.E));
            report_value(key, rk, name(store), r.E);
            summary.row(run, {r.E, f.threshold, f.baseline.value_or(0.0), f.low.value_or(0.0)});
            continue;
        }
        if (f.low) {
            MESSAGE("[" << run << "] E = " << r.E << " in the band " << *f.low << " to " << f.threshold << " (analytic 1 - 1/1.05 = 0.047619), " << r.seconds << " s");
            CHECK(r.E >= *f.low);
            CHECK(r.E <= f.threshold);
        } else {
            judge(run, rk, r.E, f, true, key);
            MESSAGE("[" << run << "] wall time " << r.seconds << " s (8000 steps = 2 x 4000)");
        }
        summary.row(run, {r.E, f.threshold, run_baseline(rk).value_or(f.baseline.value_or(0.0)), f.low.value_or(0.0)});
    }
}

}

TEST_CASE("Couette flow, D2Q9 SRT f32, wall density reference and local") {
    TextCsv summary("run,E,threshold,baseline,low");
    for (const bool local : {false, true}) run_program(Lat::d2q9, Op::srt, local, md::Elem::f32, true, summary, "l3");
    summary.write(output_dir("couette", "l3") / "summary.csv");
}

TEST_CASE("Couette controls: a short run and a wrong lid fail the C1 threshold") {
    Program prog(couette_config(Lat::d2q9, Op::srt, true, md::Elem::f32));
    const Frozen c1 = frozen("C1/f32");
    {
        const Result r = couette_run(prog, 1.0, kU, kU, 400);
        MESSAGE("[control run(400)] E = " << r.E << " (designer 1.13e-3; C1 threshold " << c1.threshold << ")");
        CHECK(r.E > c1.threshold);
        CHECK(r.E > 1e-4);
    }
    {
        const Result r = couette_run(prog, 1.0, 0.101, kU, 4000);
        MESSAGE("[control lid 0.101] E = " << r.E << " (designer 1.0e-2; C1 threshold " << c1.threshold << ")");
        CHECK(r.E > c1.threshold);
        CHECK(r.E > 5e-3);
    }
}

void couette_f32_cases(const std::string& tier) {
    TextCsv summary("run,E,threshold,baseline,low");
    for (const Row& r : f32_rows())
        for (const bool local : {false, true}) run_program(r.lat, r.op, local, md::Elem::f32, true, summary, tier);
    summary.write(output_dir("couette", tier) / "summary.csv");
}
void couette_16bit_cases(const std::string& tier) {
    TextCsv summary("run,E,threshold,baseline,low");
    for (const md::Elem store : {md::Elem::f16s, md::Elem::f16c})
        for (const Row& r : f32_rows())
            for (const bool local : {false, true}) run_program(r.lat, r.op, local, store, false, summary, tier);
    summary.write(output_dir("couette", tier) / "summary_16bit.csv");
}

TEST_CASE("Couette flow, every lattice and operator, f32, the GPU forms" * doctest::test_suite("full")) {
    require_gpu(be::test_device());
    couette_f32_cases("full");
}

TEST_CASE("Couette flow with 16-bit storage, report only" * doctest::test_suite("full")) {
    require_gpu(be::test_device());
    couette_16bit_cases("full");
}
