#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "l3_rig.hpp"

using namespace turbolbm_l3;

namespace {

std::string& g_tier = tier_ref();

constexpr double kUmax = 0.1;
constexpr std::uint32_t kR = 63;
constexpr double kNu = 1.0 / 6.0;

double f_channel(std::uint32_t R, double nu, double umax) { return 2.0 * nu * umax / (static_cast<double>(R) * R); }
double f_pipe(std::uint32_t R, double nu, double umax) { return 4.0 * nu * umax / (static_cast<double>(R) * R); }

struct Run {
    PoisRun p;
    bool health_ok = true;
};

Run run_row(Program& prog, const Init& init, const PoisCase& pc, const std::vector<double>& force, const std::set<std::string>& warnings, std::optional<double> trt_lambda = std::nullopt) {
    std::unique_ptr<sm::Driver> drv = prog.driver();
    const CaseConfig& c = prog.config();
    load(*drv, prog.built(), init);
    const std::size_t N = init.cells();
    if (c.force_field) {
        std::vector<float> field(3 * N, 0.0f);
        for (std::size_t n = 0; n < N; ++n)
            for (std::size_t a = 0; a < 3; ++a) field[a * N + n] = static_cast<float>(force[a]);
        drv->write_field("force_static", turbolbm_m09b::bytes_of(field));
    } else if (c.force) {
        drv->set_parameter("body_force", force);
    }
    if (trt_lambda) drv->set_parameter("trt_lambda", {*trt_lambda});
    drv->setup();
    check_warnings(*drv, warnings);
    Run r;
    r.p = run_protocol(*drv, pc, init.dim, N);
    r.health_ok = !drv->health_failure().has_value();
    return r;
}

void write_history(const std::string& stem, const PoisRun& p, double threshold) {
    Csv17 csv({"step", "E", "threshold"});
    for (const auto& h : p.history) csv.row({h[0], h[1], threshold});
    csv.write(output_dir("poiseuille", g_tier) / (stem + "_history.csv"));
}

std::string steps_text(const PoisRun& p) { return std::to_string(p.steps) + " steps (" + (p.criterion ? "criterion met" : "step limit") + "), " + std::to_string(p.seconds) + " s"; }

CaseConfig p2_config(Op op, md::Elem store, bool field = false) {
    CaseConfig c;
    c.lat = Lat::d2q9;
    c.op = op;
    c.store = store;
    c.box = {1, 2 * kR + 2, 1};
    c.force = true;
    c.force_field = field;
    c.health = true;
    c.tau = 1.0;
    c.body_force = {f_channel(kR, kNu, kUmax), 0.0, 0.0};
    return c;
}
Init p2_init() {
    Init s = make_init(Lat::d2q9, 2 * kR + 2);
    const std::vector<std::uint8_t> m = turbolbm_geom::channel_2d(kR, 1);
    for (std::size_t n = 0; n < m.size(); ++n) s.kind[n] = m[n];
    return s;
}
PoisCase p2_case() { return channel_case(kR, f_channel(kR, kNu, kUmax), kNu); }

void write_p2_profile(const std::string& stem, const PoisCase& pc, const PoisRun& p) {
    const std::size_t N = 2 * kR + 2;
    Csv17 csv({"j", "u", "u_a"});
    for (std::size_t i = 0; i < pc.cells.size(); ++i) {
        const double ux = static_cast<double>(p.u[pc.cells[i]]), uy = static_cast<double>(p.u[N + pc.cells[i]]);
        csv.row({static_cast<double>(pc.cells[i]), std::sqrt(ux * ux + uy * uy), pc.ua[i]});
    }
    csv.write(output_dir("poiseuille", g_tier) / (stem + "_profile.csv"));
}

struct P2Row {
    Op op;
    const char* key;
};
const std::vector<P2Row>& p2_rows() {
    static const std::vector<P2Row> v = {{Op::trt, "P2/trt/f32"}, {Op::srt, "P2/srt/f32"}, {Op::mrt_unity, "P2/mrt_unity/f32"}, {Op::mrt_trt, "P2/mrt_trt/f32"}};
    return v;
}

double p2_row(const P2Row& row, md::Elem store = md::Elem::f32, bool judged = true) {
    Program prog(p2_config(row.op, store));
    const PoisCase pc = p2_case();
    const std::string stem = std::string("P2_") + name(row.op) + "_" + name(store);
    INFO("P2 " << name(row.op) << " " << name(store));
    const Run r = run_row(prog, p2_init(), pc, {f_channel(kR, kNu, kUmax), 0.0, 0.0}, {"CORE-11"});
    write_p2_profile(stem, pc, r.p);
    write_history(stem, r.p, judged ? frozen(row.key).threshold : 0.0);
    CHECK(r.health_ok);
    if (!judged) {
        MESSAGE("[report P2 " << name(row.op) << " " << name(store) << "] E = " << r.p.E << " after " << steps_text(r.p));
        CHECK(std::isfinite(r.p.E));
        report_value(row.key, run_key("P2", "d2q9", name(row.op), 1.0), name(store), r.p.E);
        return r.p.E;
    }
    const Frozen f = frozen(row.key);
    judge(std::string("P2 ") + name(row.op), run_key("P2", "d2q9", name(row.op), 1.0), r.p.E, f, true, row.key);
    MESSAGE("[P2 " << name(row.op) << "] " << steps_text(r.p));
    if (row.op == Op::mrt_trt) CHECK(r.p.steps > 0);
    else CHECK(r.p.criterion);
    return r.p.E;
}

}

TEST_CASE("Poiseuille channel, D2Q9 TRT f32, with the controls") {
    g_tier = "l3";
    Program prog(p2_config(Op::trt, md::Elem::f32));
    const PoisCase pc = p2_case();
    const double f = f_channel(kR, kNu, kUmax);
    INFO("P2 TRT");
    const Run r = run_row(prog, p2_init(), pc, {f, 0.0, 0.0}, {"CORE-11"});
    const Frozen thr = frozen("P2/trt/f32");
    write_p2_profile("P2_trt_f32", pc, r.p);
    write_history("P2_trt_f32", r.p, thr.threshold);
    CHECK(r.health_ok);
    judge("P2 trt", run_key("P2", "d2q9", "trt", 1.0), r.p.E, thr, true, "P2/trt/f32");
    MESSAGE("[P2 trt] " << steps_text(r.p) << " (designer: 0.029335 % after 75 000 steps)");
    CHECK(r.p.criterion);
    CHECK(r.p.E < 1.0);

    {
        const Run c = run_row(prog, p2_init(), pc, {0.98 * f, 0.0, 0.0}, {"CORE-11"});
        MESSAGE("[control body_force x 0.98] E = " << c.p.E << " (designer 2.08 %), " << steps_text(c.p));
        CHECK(c.p.E > frozen("P2/srt/f32").threshold);
    }
    {
        const PoisCase shifted = channel_case(kR, f, kNu, 0.5);
        const double e = magnitude_error(r.p.u, 2 * kR + 2, 2, shifted.cells, shifted.ua);
        MESSAGE("[control axis at R] E = " << e << " (designer 1.25 %)");
        CHECK(e > frozen("P2/srt/f32").threshold);
    }
    {
        const PoisCase wrong = channel_case(kR, f, kNu * 1.01);
        const double e = magnitude_error(r.p.u, 2 * kR + 2, 2, wrong.cells, wrong.ua);
        MESSAGE("[control nu x 1.01] E = " << e << " (about 1 %)");
        CHECK(e > frozen("P2/srt/f32").threshold);
    }
}

namespace {
Init p2_analytic_init() {
    Init s = p2_init();
    const PoisCase pc = p2_case();
    for (std::size_t i = 0; i < pc.cells.size(); ++i) s.u[pc.cells[i]] = static_cast<float>(pc.ua[i]);
    return s;
}

}

void p2_analytic_case() {
    Program prog(p2_config(Op::trt, md::Elem::f32));
    const PoisCase pc = p2_case();
    const double f = f_channel(kR, kNu, kUmax);
    const Frozen thr = frozen("P2/trt_analytic/f32");
    const Run r = run_row(prog, p2_analytic_init(), pc, {f, 0.0, 0.0}, {"CORE-11"});
    write_p2_profile("P2_trt_analytic_f32", pc, r.p);
    write_history("P2_trt_analytic_f32", r.p, thr.threshold);
    judge("P2 trt from the analytic profile", run_key("P2", "d2q9", "trt", 1.0, "analytic"), r.p.E, thr, true, "P2/trt_analytic/f32");
    MESSAGE("[P2 trt analytic start] " << steps_text(r.p) << " (0.0052 % after 3000 steps)");
    CHECK(r.p.criterion);
    CHECK(r.p.steps > 0);
    for (const double lambda : {1.0}) {
        const Run c = run_row(prog, p2_analytic_init(), pc, {f, 0.0, 0.0}, {"CORE-11"}, lambda);
        MESSAGE("[control trt_lambda = " << lambda << "] E = " << c.p.E << " after " << steps_text(c.p) << " (threshold " << thr.threshold << ")");
        CHECK(c.p.E > thr.threshold);
    }
}

TEST_CASE("TRT from the analytic profile: E below the frozen level, a magic parameter of 1 above it") {

    g_tier = "l3";
    p2_analytic_case();
}

void p2_f32_cases() {
    for (const P2Row& r : p2_rows()) p2_row(r);
}

TEST_CASE("Poiseuille channel, the four operators, f32, GPU form" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    p2_f32_cases();
}

void p2_static_field_case() {
    const PoisCase pc = p2_case();
    const double f = f_channel(kR, kNu, kUmax);
    Program uni(p2_config(Op::trt, md::Elem::f32, false));
    Program fld(p2_config(Op::trt, md::Elem::f32, true));
    const Run a = run_row(uni, p2_init(), pc, {f, 0.0, 0.0}, {"CORE-11"});
    const Run b = run_row(fld, p2_init(), pc, {f, 0.0, 0.0}, {"CORE-11"});
    write_history("P2_trt_f32_static_field", b.p, frozen("P2/trt/f32").threshold);
    MESSAGE("[P2 static field] E = " << b.p.E << " after " << steps_text(b.p) << "; uniform force E = " << a.p.E << " after " << steps_text(a.p));
    CHECK(a.p.steps == b.p.steps);
    CHECK(a.p.criterion == b.p.criterion);
    REQUIRE(a.p.u.size() == b.p.u.size());
    CHECK(std::memcmp(a.p.u.data(), b.p.u.data(), a.p.u.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(&a.p.E, &b.p.E, sizeof(double)) == 0);
    judge("P2 trt static field", run_key("P2", "d2q9", "trt", 1.0, "static_field"), b.p.E, frozen("P2/trt/f32"), true, "P2/trt/f32");
}

TEST_CASE("Poiseuille channel with the force as a static field equals the uniform force bit for bit" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    p2_static_field_case();
}

void p2_16bit_cases() {
    for (const md::Elem store : {md::Elem::f16s, md::Elem::f16c})
        for (const P2Row& r : p2_rows()) p2_row(r, store, false);
}

TEST_CASE("Poiseuille channel with 16-bit storage, report only" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    p2_16bit_cases();
}

namespace {

CaseConfig pipe_config(Lat lat, Op op, md::Elem store, std::uint32_t R, double tau, double f, bool health) {
    CaseConfig c;
    c.lat = lat;
    c.op = op;
    c.store = store;
    c.box = {1, 2 * R + 2, 2 * R + 2};
    c.force = true;
    c.health = health;
    c.tau = tau;
    c.body_force = {f, 0.0, 0.0};
    return c;
}
Init pipe_init(Lat lat, std::uint32_t R) {
    const std::uint32_t n = 2 * R + 2;
    Init s = make_init(lat, static_cast<std::size_t>(n) * n);
    const std::vector<std::uint8_t> m = turbolbm_geom::pipe_3d(R, 1);
    for (std::size_t c = 0; c < m.size(); ++c) s.kind[c] = m[c];
    return s;
}
void write_pipe_files(const std::string& stem, std::uint32_t R, const PoisCase& pc, const PoisRun& p, double umax, double threshold) {
    const std::size_t n = 2 * R + 2, N = n * n;
    Csv17 csv({"r", "u", "u_a", "u_max"});
    for (std::size_t i = 0; i < pc.cells.size(); ++i) {
        const double dy = static_cast<double>(pc.cells[i] % n) - R - 0.5, dz = static_cast<double>(pc.cells[i] / n) - R - 0.5;
        double m2 = 0.0;
        for (std::size_t a = 0; a < 3; ++a) {
            const double c = static_cast<double>(p.u[a * N + pc.cells[i]]);
            m2 += c * c;
        }
        csv.row({std::sqrt(dy * dy + dz * dz), std::sqrt(m2), pc.ua[i], umax});
    }
    csv.write(output_dir("poiseuille", g_tier) / (stem + "_profile.csv"));
    write_history(stem, p, threshold);
}

struct PipeRow {
    Lat lat;
    Op op;
    const char* key;
};
const std::vector<PipeRow>& pipe_rows() {
    static const std::vector<PipeRow> v = {{Lat::d3q19, Op::trt, "P3/d3q19/trt/f32"}, {Lat::d3q19, Op::srt, "P3/d3q19/srt/f32"},     {Lat::d3q19, Op::mrt_trt, "P3/d3q19/mrt_trt/f32"},
                                           {Lat::d3q15, Op::srt, "P3/d3q15/srt/f32"}, {Lat::d3q15, Op::trt, "P3/d3q15/trt/f32"},     {Lat::d3q15, Op::mrt_trt, "P3/d3q15/mrt_trt/f32"},
                                           {Lat::d3q27, Op::srt, "P3/d3q27/srt/f32"}, {Lat::d3q27, Op::trt, "P3/d3q27/trt/f32"}};
    return v;
}

double p3_row(const PipeRow& row, md::Elem store) {
    const double f = f_pipe(kR, kNu, kUmax);
    Program prog(pipe_config(row.lat, row.op, store, kR, 1.0, f, true));
    const PoisCase pc = pipe_case(kR, f, kNu);
    REQUIRE(pc.cells.size() == 12492);
    const std::string stem = std::string("P3_") + name(row.lat) + "_" + name(row.op) + "_" + name(store);
    INFO("P3 " << name(row.lat) << " " << name(row.op) << " " << name(store));
    const Run r = run_row(prog, pipe_init(row.lat, kR), pc, {f, 0.0, 0.0}, {});
    write_pipe_files(stem, kR, pc, r.p, kUmax, store == md::Elem::f32 ? frozen(row.key).threshold : 0.0);
    CHECK(r.health_ok);
    if (store != md::Elem::f32) {
        MESSAGE("[report P3 " << name(row.lat) << " " << name(row.op) << " " << name(store) << "] E = " << r.p.E << " after " << steps_text(r.p));
        CHECK(std::isfinite(r.p.E));
        report_value(row.key, run_key("P3", name(row.lat), name(row.op), 1.0), name(store), r.p.E);
        return r.p.E;
    }
    judge(std::string("P3 ") + name(row.lat) + " " + name(row.op), run_key("P3", name(row.lat), name(row.op), 1.0), r.p.E, frozen(row.key), true, row.key);
    MESSAGE("[P3 " << name(row.lat) << " " << name(row.op) << "] " << steps_text(r.p) << std::string(row.op == Op::mrt_trt ? " (the step limit is an expected stop for MRT trt)" : ""));
    return r.p.E;
}

struct P3rRow {
    std::uint32_t R;
    double nu, tau, f;
};
P3rRow p3r_row(std::uint32_t R) {
    constexpr double umax = 0.25, Re = 7.56;
    P3rRow r;
    r.R = R;
    r.nu = 2.0 * R * umax / Re;
    r.tau = 3.0 * r.nu + 0.5;
    r.f = f_pipe(R, r.nu, umax);
    return r;
}
double p3r_run(std::uint32_t R, md::Elem store, bool health) {
    const P3rRow row = p3r_row(R);
    Program prog(pipe_config(Lat::d3q19, Op::trt, store, R, row.tau, row.f, health));
    const PoisCase pc = pipe_case(R, row.f, row.nu);
    INFO("P3R R = " << R << " " << name(store));
    const Run r = run_row(prog, pipe_init(Lat::d3q19, R), pc, {row.f, 0.0, 0.0}, {"CORE-29"});
    write_pipe_files(std::string("P3R_R") + std::to_string(R) + "_" + name(store), R, pc, r.p, 0.25, 0.0);
    CHECK(r.health_ok);
    MESSAGE("[P3R R = " << R << " " << name(store) << "] tau " << row.tau << ", E = " << r.p.E << " after " << steps_text(r.p) << " (limit " << pc.limit << ")");
    CHECK(std::isfinite(r.p.E));
    if (store != md::Elem::f32) report_value("P3R/R" + std::to_string(R), run_key("P3R", "d3q19", "trt", row.tau, "R" + std::to_string(R)), name(store), r.p.E);
    return r.p.E;
}

}

TEST_CASE("Poiseuille pipe at R = 15, D3Q19 TRT f32 (reduced form) and its coarse-grid control") {
    g_tier = "l3";
    const double e = p3r_run(15, md::Elem::f32, false);
    const Frozen f = frozen("smoke/P3R15");
    judge("P3R R = 15", run_key("P3R", "d3q19", "trt", p3r_row(15).tau, "R15"), e, f, true, "smoke/P3R15");
    CHECK(e < 1.0);
    CHECK(e > frozen("P3/d3q19/trt/f32").threshold);
    Csv17 csv({"R", "E"});
    csv.row({15.0, e});
    csv.write(output_dir("poiseuille", g_tier) / "P3R_convergence_reduced.csv");
}

void p3_f32_cases() {
    for (const PipeRow& r : pipe_rows()) p3_row(r, md::Elem::f32);
}

TEST_CASE("Poiseuille pipe, eight rows, f32, GPU form" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    p3_f32_cases();
}

TEST_CASE("control: the same pipe at R = 7 is above the D3Q19 TRT threshold" * doctest::test_suite("full")) {
    g_tier = "full";
    require_gpu(be::test_device());
    constexpr std::uint32_t R = 7;
    const double f = f_pipe(R, kNu, kUmax);
    Program prog(pipe_config(Lat::d3q19, Op::trt, md::Elem::f32, R, 1.0, f, false));
    const PoisCase pc = pipe_case(R, f, kNu);
    const Run r = run_row(prog, pipe_init(Lat::d3q19, R), pc, {f, 0.0, 0.0}, {});
    write_pipe_files("P3_control_R7", R, pc, r.p, kUmax, frozen("P3/d3q19/trt/f32").threshold);
    MESSAGE("[control R = 7] E = " << r.p.E << " (designer 3.94 % in FP64) after " << steps_text(r.p));
    CHECK(r.p.E > frozen("P3/d3q19/trt/f32").threshold);
}

void p3r_f32_cases() {
    std::vector<double> e;
    Csv17 csv({"R", "E"});
    for (const std::uint32_t R : {15u, 31u, 63u, 127u}) {
        e.push_back(p3r_run(R, md::Elem::f32, true));
        csv.row({static_cast<double>(R), e.back()});
    }
    csv.write(output_dir("poiseuille", g_tier) / "P3R_convergence.csv");
    CHECK(e[0] > e[1]);
    CHECK(e[1] > e[2]);
    CHECK(e[2] > e[3]);
    judge("P3R R = 15 (reduced threshold)", run_key("P3R", "d3q19", "trt", p3r_row(15).tau, "R15"), e[0], frozen("smoke/P3R15"), true, "smoke/P3R15");
}

TEST_CASE("Poiseuille pipe, R = 15, 31, 63, 127: the error decreases with R, D3Q19 TRT f32" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    p3r_f32_cases();
}

void p3_16bit_cases() {
    for (const md::Elem store : {md::Elem::f16s, md::Elem::f16c}) {
        for (const PipeRow& r : pipe_rows()) p3_row(r, store);
        for (const std::uint32_t R : {15u, 31u, 63u, 127u}) p3r_run(R, store, true);
    }
}

TEST_CASE("Poiseuille pipe with 16-bit storage, report only" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    p3_16bit_cases();
}

void p2_magic_default_case() {
    CaseConfig c;
    c.lat = Lat::d2q9;
    c.op = Op::trt;
    c.box = {1, 16, 1};
    c.force = true;
    c.tau = 1.0;
    c.body_force = {1e-3, 0.0, 0.0};
    Program prog(c);
    Init s = make_init(Lat::d2q9, 16);
    s.kind[0] = 1;
    s.kind[15] = 1;
    const auto view = [&](std::optional<double> lambda) {
        std::unique_ptr<sm::Driver> drv = prog.driver();
        load(*drv, prog.built(), s);
        if (lambda) drv->set_parameter("trt_lambda", {*lambda});
        drv->setup();
        drv->run(300, "lean");
        return drv->incoming("f");
    };
    const std::vector<float> a = view(std::nullopt), b = view(0.1875);
    REQUIRE(a.size() == b.size());
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    const std::vector<float> other = view(0.5);
    CHECK(std::memcmp(a.data(), other.data(), a.size() * sizeof(float)) != 0);
}

TEST_CASE("TRT with trt_lambda unset equals trt_lambda = 0.1875 bit for bit (the default magic parameter 3/16)") {
    p2_magic_default_case();
}

void p2_magic_controls_case() {
    Program prog(p2_config(Op::trt, md::Elem::f32));
    const PoisCase pc = p2_case();
    const double f = f_channel(kR, kNu, kUmax);
    const Frozen thr = frozen("P2/trt_analytic/f32");
    for (const double lambda : {1.0 / 12.0, 0.5}) {
        const Run c = run_row(prog, p2_analytic_init(), pc, {f, 0.0, 0.0}, {"CORE-11"}, lambda);
        write_history(std::string("P2_trt_analytic_lambda_") + (lambda < 0.1 ? "1_12" : "1_2"), c.p, thr.threshold);
        MESSAGE("[control trt_lambda = " << lambda << " from the analytic profile] E = " << c.p.E << " after " << steps_text(c.p) << " (threshold " << thr.threshold << ", reviewer: 2.05e-4 at 1/12, 5.4e-5 at 1/2)");
        CHECK(c.p.E > thr.threshold);
    }
}

TEST_CASE("magic parameters 1/12 and 1/2 from the analytic profile exceed the frozen threshold" * doctest::test_suite("full")) {
    g_tier = "full";
    require_gpu(be::test_device());
    p2_magic_controls_case();
}
