#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include "l3_rig.hpp"

using namespace turbolbm_l3;

namespace {

std::string& g_tier = tier_ref();

constexpr std::uint32_t kN = 64;
constexpr double kA = 1e-3;
constexpr std::uint64_t kSteps = 1500;
constexpr double kFitFrom = 375.0;
constexpr double kK = 2.0 * std::numbers::pi / kN;

CaseConfig sw_config(Lat lat, Op op, md::Elem store) {
    CaseConfig c;
    c.lat = lat;
    c.op = op;
    c.store = store;
    c.box = {kN, 1, 1};
    c.tau = 0.8;
    return c;
}

struct Fit {
    double slope = 0.0;
};
double slope_of(const std::vector<double>& t, const std::vector<double>& y) {
    double sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (t[i] < kFitFrom) continue;
        sx += t[i];
        sy += y[i];
        sxx += t[i] * t[i];
        sxy += t[i] * y[i];
        n += 1;
    }
    return (n * sxy - sx * sy) / (n * sxx - sx * sx);
}

struct SwRun {
    std::vector<double> t, a, b, h, ln_e, ln_h2;
    double slope_e = 0.0, slope_h = 0.0;
    double seconds = 0.0;
    std::uint64_t bytes = 0;
    double nu(double k = kK) const { return -slope_h / (2.0 * k * k); }
    double nu_bulk(double k = kK) const { return -slope_e / (k * k) - 4.0 / 3.0 * nu(k); }
};

SwRun sw_run(Program& prog, double tau, std::optional<double> nu_B) {
    const CaseConfig& c = prog.config();
    const turbolbm::Lattice& lat = turbolbm::lattice(name(c.lat));
    const std::size_t N = kN, q = static_cast<std::size_t>(lat.q);
    Init s = make_init(c.lat, N);
    for (std::size_t x = 0; x < N; ++x) {
        const double cs = std::cos(kK * static_cast<double>(x));
        s.rho[x] = static_cast<float>(1.0 + kA * cs);
        s.u[N + x] = static_cast<float>(kA * cs);
    }
    std::unique_ptr<sm::Driver> drv = prog.driver();
    load(*drv, prog.built(), s);
    if (c.op == Op::mrt_trt || c.op == Op::mrt_unity) drv->set_parameter("mrt_q", mrt_q_for(c.lat, c.op, tau, nu_B));
    else drv->set_parameter("omega", {1.0 / tau});
    drv->setup();
    check_warnings(*drv, {});
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> views;
    views.push_back(drv->incoming("f"));
    for (std::vector<float>& v : run_reading_each_step(*drv, prog.built(), kSteps)) views.push_back(std::move(v));
    SwRun r;
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    REQUIRE(views.size() == kSteps + 1);
    REQUIRE(views.front().size() == q * N);
    r.bytes = views.size() * q * N * sizeof(float);
    for (std::size_t ti = 0; ti < views.size(); ++ti) {
        const std::vector<float>& g = views[ti];
        double a = 0, b = 0, h = 0;
        for (std::size_t n = 0; n < N; ++n) {
            double sum = 0, jx = 0, jy = 0;
            for (std::size_t k = 0; k < q; ++k) {
                const double v = static_cast<double>(g[k * N + n]);
                sum += v;
                jx += lat.c[k][0] * v;
                jy += lat.c[k][1] * v;
            }
            const double x = kK * static_cast<double>(n);
            a += sum * std::cos(x);
            b += jx * std::sin(x);
            h += jy * std::cos(x);
        }
        a *= 2.0 / N;
        b *= 2.0 / N;
        h *= 2.0 / N;
        r.t.push_back(static_cast<double>(ti));
        r.a.push_back(a);
        r.b.push_back(b);
        r.h.push_back(h);
        r.ln_e.push_back(std::log(a * a + 3.0 * b * b));
        r.ln_h2.push_back(std::log(h * h));
    }
    r.slope_e = slope_of(r.t, r.ln_e);
    r.slope_h = slope_of(r.t, r.ln_h2);
    return r;
}

struct Row {
    Lat lat;
    Op op;
    bool nb_set;
};
std::string row_name(const Row& r) { return name(r.lat) + "_" + name(r.op) + (r.nb_set ? "_nb2nu" : ""); }
std::vector<Row> rows() {
    std::vector<Row> v;
    for (const Lat l : {Lat::d2q9, Lat::d3q15, Lat::d3q19, Lat::d3q27}) {
        v.push_back({l, Op::srt, false});
        v.push_back({l, Op::trt, false});
        if (l != Lat::d3q27) v.push_back({l, Op::mrt_trt, false});
    }
    return v;
}

void run_program(const Row& row, md::Elem store, bool judged, TextCsv& summary, const std::string& tier, const std::vector<double>& taus) {
    Program prog(sw_config(row.lat, row.op, store));
    const bool mrt = row.op == Op::mrt_trt;
    for (const bool nb_set : (mrt ? std::vector<bool>{false, true} : std::vector<bool>{false}))
        for (const double tau : taus) {
            const double nu = (tau - 0.5) / 3.0;
            const double nu_B = nb_set ? 2.0 * nu : 2.0 / 3.0 * nu;
            const Row rr{row.lat, row.op, nb_set};
            const std::string run = row_name(rr) + "_tau" + std::to_string(static_cast<int>(std::lround(tau * 10))) + "_" + name(store);
            INFO("run " << run);
            const SwRun r = sw_run(prog, tau, nb_set ? std::optional<double>(nu_B) : std::nullopt);
            const double e_nu = std::fabs(r.nu() / nu - 1.0), e_nb = std::fabs(r.nu_bulk() / nu_B - 1.0);
            Csv17 csv({"t", "a", "b", "h", "ln_a2_3b2", "ln_h2"});
            for (std::size_t i = 0; i < r.t.size(); ++i) csv.row({r.t[i], r.a[i], r.b[i], r.h[i], r.ln_e[i], r.ln_h2[i]});
            csv.write(output_dir("soundwave", tier) / (run + ".csv"));
            const Frozen f_nu = frozen("SW1/nu"), f_nb = frozen("SW1/nu_bulk");
            summary.row(run, {kK, kFitFrom, nu, r.nu(), e_nu, nu_B, r.nu_bulk(), e_nb, f_nu.threshold, f_nb.threshold, judged ? 1.0 : 0.0});
            const std::string lat = name(row.lat), opn = name(row.op) + (nb_set ? "_nb2nu" : "");
            if (!judged) {
                MESSAGE("[report " << run << "] |nu/nu - 1| = " << e_nu << ", |nu_B/nu_B - 1| = " << e_nb);
                CHECK(std::isfinite(e_nu));
                CHECK(std::isfinite(e_nb));
                report_value("SW1/nu", run_key("SW1", lat, opn, tau, "nu"), name(store), e_nu);
                report_value("SW1/nu_bulk", run_key("SW1", lat, opn, tau, "nu_bulk"), name(store), e_nb);
                continue;
            }
            judge(run + " nu", run_key("SW1", lat, opn, tau, "nu"), e_nu, f_nu, true, "SW1/nu");
            judge(run + " nu_B", run_key("SW1", lat, opn, tau, "nu_bulk"), e_nb, f_nb, true, "SW1/nu_bulk");
            MESSAGE("[" << run << "] " << r.t.size() << " reads of incoming(f), " << r.bytes << " B (" << r.bytes / 1e6 << " MB), " << r.seconds << " s");
        }
}

const std::string kSummaryHeader = "run,k,fit_from,nu_expected,nu_measured,nu_error,nu_B_expected,nu_B_measured,nu_B_error,threshold_nu,threshold_nu_bulk,judged";

}

TEST_CASE("sound-wave decay, D2Q9 SRT f32, tau 0.8 (every build)") {
    g_tier = "l3";
    TextCsv summary(kSummaryHeader);
    run_program({Lat::d2q9, Op::srt, false}, md::Elem::f32, true, summary, "l3", {0.8});
    summary.write(output_dir("soundwave", "l3") / "summary.csv");
}

TEST_CASE("sound-wave controls: a wrong viscosity and a wrong wave number fail the threshold") {
    g_tier = "l3";
    Program prog(sw_config(Lat::d2q9, Op::srt, md::Elem::f32));
    const Frozen f_nu = frozen("SW1/nu");
    {
        const SwRun r = sw_run(prog, 0.61, std::nullopt);
        const double e = r.nu() / (0.1 / 3.0) - 1.0;
        MESSAGE("[control tau 0.61 judged as 0.6] nu error " << e << " (designer +10.1 %; threshold " << f_nu.threshold << ")");
        CHECK(e > f_nu.threshold);
    }
    {
        const SwRun r = sw_run(prog, 0.8, std::nullopt);
        const double k_wrong = 2.0 * std::numbers::pi / 65.0;
        const double e = r.nu(k_wrong) / 0.1 - 1.0;
        MESSAGE("[control wave number 2 pi / 65] nu error " << e << " (about +3.1 %; threshold " << f_nu.threshold << ")");
        CHECK(std::fabs(e) > f_nu.threshold);
    }
}

void sw_f32_cases() {
    TextCsv summary(kSummaryHeader);
    for (const Row& r : rows()) run_program(r, md::Elem::f32, true, summary, "full", {0.6, 0.8, 1.2});
    summary.write(output_dir("soundwave", "full") / "summary.csv");
}

TEST_CASE("sound-wave decay, every lattice and operator, f32, the GPU form" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    sw_f32_cases();
}

TEST_CASE("control: MRT nu_B = 2 nu judged as 2/3 nu fails the bulk-viscosity threshold" * doctest::test_suite("full")) {
    g_tier = "full";
    require_gpu(be::test_device());
    Program prog(sw_config(Lat::d3q19, Op::mrt_trt, md::Elem::f32));
    const SwRun r = sw_run(prog, 0.8, 0.2);
    const double e = r.nu_bulk() / (2.0 / 3.0 * 0.1) - 1.0;
    MESSAGE("[control nu_B = 2 nu judged as 2/3 nu] nu_B error " << e << " (designer +200 %; threshold " << frozen("SW1/nu_bulk").threshold << ")");
    CHECK(e > frozen("SW1/nu_bulk").threshold);
    CHECK(std::fabs(r.nu_bulk() / 0.2 - 1.0) <= frozen("SW1/nu_bulk").threshold);
}

void sw_16bit_cases() {
    TextCsv summary(kSummaryHeader);
    for (const md::Elem store : {md::Elem::f16s, md::Elem::f16c})
        for (const Row& r : rows()) run_program(r, store, false, summary, "full", {0.6, 0.8, 1.2});
    summary.write(output_dir("soundwave", "full") / "summary_16bit.csv");
}

TEST_CASE("sound-wave decay with 16-bit storage, report only" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    sw_16bit_cases();
}
