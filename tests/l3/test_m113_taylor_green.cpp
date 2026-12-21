#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numbers>
#include <string>
#include <vector>

#include "l3_rig.hpp"

using namespace turbolbm_l3;

namespace {

std::string& g_tier = tier_ref();
constexpr double kU0 = 0.03;

CaseConfig tg_config(Lat lat, Op op, md::Elem store, std::uint32_t L) {
    CaseConfig c;
    c.lat = lat;
    c.op = op;
    c.store = store;
    c.box = {L, L, 1};
    c.tau = 0.8;
    return c;
}

struct Fields {
    std::vector<double> ux, uy;
};
Fields tg_analytic(std::uint32_t L, double nu, double t) {
    const double k = 2.0 * std::numbers::pi / L, e = std::exp(-2.0 * nu * k * k * t);
    Fields f;
    f.ux.resize(static_cast<std::size_t>(L) * L);
    f.uy.resize(f.ux.size());
    for (std::uint32_t y = 0; y < L; ++y)
        for (std::uint32_t x = 0; x < L; ++x) {
            f.ux[x + static_cast<std::size_t>(L) * y] = kU0 * std::cos(k * x) * std::sin(k * y) * e;
            f.uy[x + static_cast<std::size_t>(L) * y] = -kU0 * std::sin(k * x) * std::cos(k * y) * e;
        }
    return f;
}

struct TgRun {
    double E = 0.0;
    std::vector<float> u;
    Fields ua;
    double seconds = 0.0;
};

TgRun tg_run(Program& prog, double tau_run, double tau_an, std::uint64_t steps) {
    const CaseConfig& c = prog.config();
    const std::uint32_t L = c.box[0];
    const std::size_t N = static_cast<std::size_t>(L) * L;
    const double k = 2.0 * std::numbers::pi / L;
    Init s = make_init(c.lat, N);
    for (std::uint32_t y = 0; y < L; ++y)
        for (std::uint32_t x = 0; x < L; ++x) {
            const std::size_t n = x + static_cast<std::size_t>(L) * y;
            s.rho[n] = static_cast<float>(1.0 - 0.75 * kU0 * kU0 * (std::cos(2 * k * x) + std::cos(2 * k * y)));
            s.u[n] = static_cast<float>(kU0 * std::cos(k * x) * std::sin(k * y));
            s.u[N + n] = static_cast<float>(-kU0 * std::sin(k * x) * std::cos(k * y));
        }
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<sm::Driver> drv = prog.driver();
    load(*drv, prog.built(), s);
    if (c.op == Op::mrt_trt || c.op == Op::mrt_unity) drv->set_parameter("mrt_q", mrt_q_for(c.lat, c.op, tau_run, std::nullopt));
    else drv->set_parameter("omega", {1.0 / tau_run});
    drv->setup();
    check_warnings(*drv, {});
    drv->run(steps, "lean");
    TgRun r;
    r.u = turbolbm_m09b::floats_of(drv->read("u"));
    const int dim = s.dim;
    REQUIRE(r.u.size() == static_cast<std::size_t>(dim) * N);
    r.ua = tg_analytic(L, (tau_an - 0.5) / 3.0, static_cast<double>(steps));
    std::vector<std::size_t> cells(N);
    std::vector<std::array<double, 3>> ua(N);
    for (std::size_t n = 0; n < N; ++n) {
        cells[n] = n;
        ua[n] = {r.ua.ux[n], r.ua.uy[n], 0.0};
    }
    r.E = vector_error(r.u, N, dim, cells, ua);
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

void write_npz(const std::string& run, std::uint32_t L, const TgRun& r) {
    const std::size_t N = static_cast<std::size_t>(L) * L;
    turbolbm_m08::NpzWriter npz;
    const std::vector<std::uint64_t> shape = {L, L};
    std::vector<float> ux(r.u.begin(), r.u.begin() + static_cast<std::ptrdiff_t>(N)), uy(r.u.begin() + static_cast<std::ptrdiff_t>(N), r.u.begin() + static_cast<std::ptrdiff_t>(2 * N));
    std::vector<float> ax(N), ay(N);
    for (std::size_t n = 0; n < N; ++n) {
        ax[n] = static_cast<float>(r.ua.ux[n]);
        ay[n] = static_cast<float>(r.ua.uy[n]);
    }
    npz.add("u_x", shape, ux);
    npz.add("u_y", shape, uy);
    npz.add("u_x_analytic", shape, ax);
    npz.add("u_y_analytic", shape, ay);
    npz.write(output_dir("taylor_green", g_tier) / (run + ".npz"));
}

struct Row {
    Lat lat;
    Op op;
};
std::vector<Row> rows() {
    std::vector<Row> v;
    for (const Lat l : {Lat::d2q9, Lat::d3q15, Lat::d3q19, Lat::d3q27}) {
        v.push_back({l, Op::srt});
        v.push_back({l, Op::trt});
        if (l != Lat::d3q27) v.push_back({l, Op::mrt_trt});
    }
    return v;
}
const char* key_of(Op op) { return op == Op::srt ? "TG/srt" : "TG/trt_mrt"; }

void run_row(const Row& row, md::Elem store, bool judged, TextCsv& summary) {
    Program prog(tg_config(row.lat, row.op, store, 64));
    const std::string run = std::string("tg_") + name(row.lat) + "_" + name(row.op) + "_" + name(store);
    INFO("run " << run);
    const TgRun r = tg_run(prog, 0.8, 0.8, 500);
    const Frozen f = frozen(key_of(row.op));
    if (row.op == Op::trt && (row.lat == Lat::d2q9 || (row.lat == Lat::d3q19 && g_tier == "full"))) write_npz(run, 64, r);
    if (!judged) {
        MESSAGE("[report " << run << "] E = " << r.E << " (" << key_of(row.op) << " threshold " << f.threshold << " is not applied to 16-bit storage)");
        CHECK(std::isfinite(r.E));
        report_value(key_of(row.op), run_key("TG", name(row.lat), name(row.op), 0.8), name(store), r.E);
        summary.row(run, {r.E, f.threshold, 0.0});
        return;
    }
    const std::string rk = run_key("TG", name(row.lat), name(row.op), 0.8);
    judge(run, rk, r.E, f, true, key_of(row.op));
    MESSAGE("[" << run << "] wall time " << r.seconds << " s");
    summary.row(run, {r.E, f.threshold, run_baseline(rk).value_or(f.baseline.value_or(0.0))});
}

}

TEST_CASE("Taylor-Green decay, D2Q9 TRT f32 (every build)") {
    g_tier = "l3";
    TextCsv summary("run,E,threshold,baseline");
    run_row({Lat::d2q9, Op::trt}, md::Elem::f32, true, summary);
    summary.write(output_dir("taylor_green", "l3") / "summary.csv");
}

TEST_CASE("Taylor-Green control: tau 0.81 judged as 0.8 fails the threshold") {
    g_tier = "l3";
    Program prog(tg_config(Lat::d2q9, Op::trt, md::Elem::f32, 64));
    const TgRun r = tg_run(prog, 0.81, 0.8, 500);
    const Frozen f = frozen("TG/trt_mrt");
    MESSAGE("[control tau 0.81 judged as 0.8] E = " << r.E << " (designer 3.2e-2; threshold " << f.threshold << ")");
    CHECK(r.E > f.threshold);
    CHECK(r.E > frozen("TG/srt").threshold);
}

void tg_f32_cases() {
    TextCsv summary("run,E,threshold,baseline");
    for (const Row& r : rows()) run_row(r, md::Elem::f32, true, summary);
    summary.write(output_dir("taylor_green", "full") / "summary.csv");
}

TEST_CASE("Taylor-Green decay, every lattice and operator, f32, the GPU form" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    tg_f32_cases();
}

TEST_CASE("Taylor-Green resolution: the coarse grid L = 32 fails the thresholds, L = 128 for the order plot" * doctest::test_suite("full")) {
    g_tier = "full";
    require_gpu(be::test_device());
    Csv17 order({"L", "E_trt", "E_srt"});
    std::vector<std::array<double, 3>> pts;
    double e64[2] = {0.0, 0.0};
    {
        for (const Op op : {Op::trt, Op::srt}) {
            Program prog(tg_config(Lat::d2q9, op, md::Elem::f32, 64));
            e64[op == Op::trt ? 0 : 1] = tg_run(prog, 0.8, 0.8, 500).E;
        }
        pts.push_back({64.0, e64[0], e64[1]});
    }
    for (const std::uint32_t L : {32u, 128u}) {
        const double tau = 3.0 * (0.1 * L / 64.0) + 0.5;
        const std::uint64_t steps = static_cast<std::uint64_t>(std::llround(500.0 * L / 64.0));
        double e[2];
        for (const Op op : {Op::trt, Op::srt}) {
            Program prog(tg_config(Lat::d2q9, op, md::Elem::f32, L));
            const TgRun r = tg_run(prog, tau, tau, steps);
            e[op == Op::trt ? 0 : 1] = r.E;
            const Frozen f = frozen(key_of(op));
            MESSAGE("[TG resolution L = " << L << " " << name(op) << "] tau " << tau << ", " << steps << " steps, E = " << r.E << " (threshold " << f.threshold << ")");
            if (L == 32) CHECK(r.E > f.threshold);
        }
        pts.push_back({static_cast<double>(L), e[0], e[1]});
    }
    std::sort(pts.begin(), pts.end());
    for (const auto& r : pts) order.row({r[0], r[1], r[2]});
    order.write(output_dir("taylor_green", "full") / "order.csv");
}

void tg_16bit_cases() {
    TextCsv summary("run,E,threshold,baseline");
    for (const md::Elem store : {md::Elem::f16s, md::Elem::f16c})
        for (const Row& r : rows()) run_row(r, store, false, summary);
    summary.write(output_dir("taylor_green", "full") / "summary_16bit.csv");
}

TEST_CASE("Taylor-Green decay with 16-bit storage, report only" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    tg_16bit_cases();
}
