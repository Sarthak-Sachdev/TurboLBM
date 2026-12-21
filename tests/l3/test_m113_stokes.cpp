#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <numbers>
#include <string>
#include <vector>

#include "l3_rig.hpp"

using namespace turbolbm_l3;

namespace {

std::string& g_tier = tier_ref();
constexpr double kNu = 1.0, kTau = 3.5, kRe = 0.01;

struct Cfg {
    std::uint32_t L = 64, R = 4;
    md::Elem store = md::Elem::f32;
    Variant variant = Variant::inplace;
    bool uniform_faces = false;
    double face_scale = 1.0;
    std::uint64_t limit = 0;
    bool fail_on_limit = true;
    bool keep_u = false;
    double u0() const { return kRe * kNu / (2.0 * R); }
    std::uint64_t step_limit() const { return limit != 0 ? limit : static_cast<std::uint64_t>(4.0 * L * L / kNu); }
    double f_th(double radius) const { return 6.0 * std::numbers::pi * kNu * radius * u0(); }
};

CaseConfig stokes_config(const Cfg& c) {
    CaseConfig k;
    k.lat = Lat::d3q19;
    k.op = Op::trt;
    k.store = c.store;
    k.variant = c.variant;
    k.box = {c.L, c.L, c.L};
    k.moving = true;
    k.observe_force = true;
    k.health = c.L >= 256;
    k.tau = kTau;
    return k;
}

std::array<double, 3> stokes_u(const Cfg& c, double x, double y, double z) {
    const double ctr = 0.5 * (static_cast<double>(c.L) - 1.0), R = c.R, u0 = c.u0();
    const double dx = x - ctr, dy = y - ctr, dz = z - ctr;
    const double r2 = dx * dx + dy * dy + dz * dz, r = std::sqrt(r2);
    const double a = R / r + R * R * R / (3.0 * r2 * r), b = R / (r2 * r) - R * R * R / (r2 * r2 * r);
    const double dot = u0 * dx;
    return {u0 - 0.75 * (a * u0 + b * dot * dx), -0.75 * b * dot * dy, -0.75 * b * dot * dz};
}

struct Sample {
    std::uint64_t T;
    double Fx, Fy, Fz, E, rel_diff;
};
struct Result {
    std::vector<Sample> hist;
    bool converged = false;
    std::uint64_t converged_T = 0, steps = 0;
    double E = 0.0, Fx = 0, Fy = 0, Fz = 0, weight_diff = 0.0;
    double s3_max = 0.0, s3_rms = 0.0;
    std::uint64_t s3_cells = 0;
    std::vector<float> plane_u, plane_ua;
    std::vector<std::array<double, 5>> faces;
    double seconds = 0.0, loop_seconds = 0.0, mlups = 0.0;
    std::uint64_t series_bytes = 0;
    std::vector<sm::ForceResult> raw;
    bool weight_equal = true;
    double weight_max = 0.0;
    std::vector<float> u_full;
};

Init stokes_init(const Cfg& c) {
    const std::size_t L = c.L, N = L * L * L;
    Init s = make_init(Lat::d3q19, N);
    const double u0 = c.u0();
    const double ctr = 0.5 * (static_cast<double>(L) - 1.0), rr = static_cast<double>(c.R) * c.R;
    for (std::size_t z = 0; z < L; ++z)
        for (std::size_t y = 0; y < L; ++y)
            for (std::size_t x = 0; x < L; ++x) {
                const std::size_t n = x + L * (y + L * z);
                const bool face = x == 0 || y == 0 || z == 0 || x == L - 1 || y == L - 1 || z == L - 1;
                if (face) {
                    s.kind[n] = 2;
                    const std::array<double, 3> u = c.uniform_faces ? std::array<double, 3>{u0, 0.0, 0.0} : stokes_u(c, static_cast<double>(x), static_cast<double>(y), static_cast<double>(z));
                    for (std::size_t a = 0; a < 3; ++a) s.u[a * N + n] = static_cast<float>(u[a] * c.face_scale);
                    continue;
                }
                const double dx = static_cast<double>(x) - ctr, dy = static_cast<double>(y) - ctr, dz = static_cast<double>(z) - ctr;
                if (dx * dx + dy * dy + dz * dz <= rr) {
                    s.kind[n] = 1;
                    s.user[n] = 1;
                    continue;
                }
                const std::array<double, 3> u = stokes_u(c, static_cast<double>(x), static_cast<double>(y), static_cast<double>(z));
                for (std::size_t a = 0; a < 3; ++a) s.u[a * N + n] = static_cast<float>(u[a]);
            }
    return s;
}

bool criterion(const std::vector<Sample>& h) {
    const std::size_t k = h.size() - 1;
    if (k < 2) return false;
    const double e = h[k].E, e1 = h[k - 1].E, e2 = h[k - 2].E;
    return std::fabs(e - e1) < 1e-4 * e && std::fabs(e - 2.0 * e1 + e2) < 1e-4 * e;
}

Result stokes_run(Program& prog, const Cfg& c) {
    const std::size_t L = c.L, N = L * L * L;
    Result r;
    const auto t0 = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point loop0{};
    std::unique_ptr<sm::Driver> drv = prog.driver();
    load_consuming(*drv, prog.built(), stokes_init(c));
    drv->setup();
    check_warnings(*drv, {"CORE-29"});
    sm::ForceSeries fs;
    fs.set = "f";
    sm::ForceBody body;
    body.user = 1;
    const double ctr0 = 0.5 * (static_cast<double>(L) - 1.0);
    body.R = std::array<double, 3>{ctr0, ctr0, ctr0};
    fs.bodies = {body};
    fs.start = 100;
    fs.every = 100;
    fs.flush = 10;
    const std::size_t sid = drv->add_force_series(fs);
    const double fth = c.f_th(c.R);
    const std::uint64_t limit = c.step_limit();
    std::uint64_t done = 0;
    bool met = false;
    drv->finish();
    loop0 = std::chrono::steady_clock::now();
    while (done < limit && !met) {
        const std::uint64_t n = std::min<std::uint64_t>(1000, limit - done);
        drv->run(n, "lean");
        done += n;
        for (const sm::ForceResult& f : drv->take_force_series(sid)) {
            r.series_bytes += 224;
            r.raw.push_back(f);
            for (std::size_t a = 0; a < 3; ++a) {
                if (std::memcmp(&f.force[a], &f.force_rel[a], sizeof(double)) != 0) r.weight_equal = false;
                r.weight_max = std::max(r.weight_max, std::fabs(f.force[a] - f.force_rel[a]));
            }
            const double nrm = std::sqrt(f.force[0] * f.force[0] + f.force[1] * f.force[1] + f.force[2] * f.force[2]);
            const double dn = std::sqrt((f.force[0] - f.force_rel[0]) * (f.force[0] - f.force_rel[0]) + (f.force[1] - f.force_rel[1]) * (f.force[1] - f.force_rel[1]) + (f.force[2] - f.force_rel[2]) * (f.force[2] - f.force_rel[2]));
            Sample smp;
            smp.T = f.step;
            smp.Fx = f.force[0];
            smp.Fy = f.force[1];
            smp.Fz = f.force[2];
            smp.E = std::fabs(nrm - fth) / fth;
            smp.rel_diff = dn / nrm;
            r.hist.push_back(smp);
            if (!met && criterion(r.hist)) {
                met = true;
                r.converged_T = smp.T;
                break;
            }
        }
    }
    drv->finish();
    r.steps = done;
    r.converged = met;
    const auto t1 = std::chrono::steady_clock::now();
    r.loop_seconds = std::chrono::duration<double>(t1 - loop0).count();
    r.seconds = std::chrono::duration<double>(t1 - t0).count();
    r.mlups = static_cast<double>(N) * static_cast<double>(done) / r.loop_seconds / 1e6;
    if (!met && c.fail_on_limit)
        FAIL("Stokes run not converged after " << limit << " steps (the limit 4 L^2 / nu): last E = " << r.hist.back().E);
    const Sample& last = r.hist.back();
    r.E = last.E;
    r.Fx = last.Fx;
    r.Fy = last.Fy;
    r.Fz = last.Fz;
    r.weight_diff = last.rel_diff;

    const std::vector<std::byte> ub = drv->read("u");
    REQUIRE(ub.size() == 3 * N * sizeof(float));
    drv.reset();
    if (c.keep_u) {
        r.u_full.resize(3 * N);
        std::memcpy(r.u_full.data(), ub.data(), 3 * N * sizeof(float));
    }
    const auto uval = [&](std::size_t a, std::size_t n) {
        float f;
        std::memcpy(&f, ub.data() + (a * N + n) * sizeof(float), sizeof f);
        return static_cast<double>(f);
    };
    const double u0 = c.u0();
    const double ctr = 0.5 * (static_cast<double>(L) - 1.0);
    const double dmin = ctr - 1.0, dmax = std::sqrt(3.0) * (ctr - 1.0);
    constexpr int nb = 16;
    std::vector<double> bmax(nb, 0.0), bsum(nb, 0.0), bcnt(nb, 0.0);
    double sum2 = 0.0;
    const auto visit = [&](std::size_t x, std::size_t y, std::size_t z) {
        const std::size_t n = x + L * (y + L * z);
        const std::array<double, 3> ua = stokes_u(c, static_cast<double>(x), static_cast<double>(y), static_cast<double>(z));
        const double d0 = uval(0, n) - ua[0], d1 = uval(1, n) - ua[1], d2 = uval(2, n) - ua[2];
        const double e = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2) / u0;
        r.s3_max = std::max(r.s3_max, e);
        sum2 += e * e;
        ++r.s3_cells;
        const double dx = static_cast<double>(x) - ctr, dy = static_cast<double>(y) - ctr, dz = static_cast<double>(z) - ctr;
        const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
        const int b = std::min(nb - 1, std::max(0, static_cast<int>((d - dmin) / (dmax - dmin) * nb)));
        bmax[b] = std::max(bmax[b], e);
        bsum[b] += e;
        bcnt[b] += 1.0;
    };
    const std::size_t lo = 1, hi = L - 2;
    for (std::size_t z = lo; z <= hi; ++z)
        for (std::size_t y = lo; y <= hi; ++y) {
            if (z == lo || z == hi || y == lo || y == hi) {
                for (std::size_t x = lo; x <= hi; ++x) visit(x, y, z);
            } else {
                visit(lo, y, z);
                visit(hi, y, z);
            }
        }
    r.s3_rms = std::sqrt(sum2 / static_cast<double>(r.s3_cells));
    for (int b = 0; b < nb; ++b)
        r.faces.push_back({dmin + (dmax - dmin) * b / nb, dmin + (dmax - dmin) * (b + 1) / nb, bcnt[b], bmax[b], bcnt[b] > 0 ? bsum[b] / bcnt[b] : 0.0});
    const std::size_t zp = L / 2 - 1;
    for (std::size_t y = 0; y < L; ++y)
        for (std::size_t x = 0; x < L; ++x) {
            const std::size_t n = x + L * (y + L * zp);
            r.plane_u.push_back(static_cast<float>(uval(0, n)));
            const double dx = static_cast<double>(x) - ctr, dy = static_cast<double>(y) - ctr, dz = static_cast<double>(zp) - ctr;
            const bool inside = dx * dx + dy * dy + dz * dz <= static_cast<double>(c.R) * c.R;
            r.plane_ua.push_back(inside ? 0.0f : static_cast<float>(stokes_u(c, static_cast<double>(x), static_cast<double>(y), static_cast<double>(zp))[0]));
        }
    return r;
}

void add_summary(const std::string& label, const Result& r, double threshold) {
    static std::map<std::string, TextCsv> tables;
    auto it = tables.find(g_tier);
    if (it == tables.end()) it = tables.emplace(g_tier, TextCsv("case,E,threshold,converged,converged_T,steps,s3_max,s3_rms,loop_seconds,total_seconds,mlups,weight_max_abs_diff")).first;
    it->second.row(label, {r.E, threshold, r.converged ? 1.0 : 0.0, static_cast<double>(r.converged_T), static_cast<double>(r.steps), r.s3_max, r.s3_rms, r.loop_seconds, r.seconds, r.mlups, r.weight_max});
    it->second.write(output_dir("stokes", g_tier) / "summary.csv");
}

void write_case(const std::string& name_, const Cfg& c, const Result& r, double threshold = 0.0) {
    add_summary(name_, r, threshold);
    const std::filesystem::path d = output_dir("stokes", g_tier);
    Csv17 f({"T", "F_x", "F_y", "F_z", "E", "F_th", "threshold", "converged"});
    for (const Sample& s : r.hist) f.row({static_cast<double>(s.T), s.Fx, s.Fy, s.Fz, s.E, c.f_th(c.R), threshold, r.converged ? 1.0 : 0.0});
    f.write(d / (name_ + "_force.csv"));
    Csv17 fc({"d_lo", "d_hi", "count", "max_err_over_u0", "mean_err_over_u0"});
    for (const auto& b : r.faces) fc.row({b[0], b[1], b[2], b[3], b[4]});
    fc.write(d / (name_ + "_faces.csv"));
    turbolbm_m08::NpzWriter npz;
    npz.add("u_x", {c.L, c.L}, r.plane_u);
    npz.add("u_x_analytic", {c.L, c.L}, r.plane_ua);
    npz.write(d / (name_ + "_plane.npz"));
}

void judge_case(const std::string& label, const Cfg& c, const Result& r, const std::string& e_key, int with_s3) {
    const Frozen fe = frozen(e_key);
    const std::string tail = "L" + std::to_string(c.L) + "_R" + std::to_string(c.R);
    judge(label, run_key(label, "d3q19", "trt", kTau, tail), r.E, fe, true, e_key);
    MESSAGE("[" << label << "] converged at sample T = " << r.converged_T << " (chunk end " << r.steps << " steps), F = (" << r.Fx << ", " << r.Fy << ", " << r.Fz << "), F_th = " << c.f_th(c.R) << "; stepping loop " << r.loop_seconds << " s = " << r.mlups
                      << " MLUPs (set-up, upload and loop " << r.seconds << " s); force series " << r.series_bytes << " B; weight terms: max |F - F_rel| = " << r.weight_max << " over " << r.raw.size() << " samples");
    CHECK(r.weight_equal);
    CHECK(r.converged);
    CHECK(r.Fx > 0.0);
    CHECK(std::fabs(r.Fy) <= 1e-3 * r.Fx);
    CHECK(std::fabs(r.Fz) <= 1e-3 * r.Fx);
    if (with_s3 == 2) judge(label + " S3", run_key("S3", "d3q19", "trt", kTau, tail), r.s3_max, frozen("smoke/S3L64"), true, "smoke/S3L64");
    if (with_s3 == 1) judge(label + " S3", run_key("S3", "d3q19", "trt", kTau, tail), r.s3_max, frozen("S3"), true, "S3");
    if (with_s3 != 0) {
        MESSAGE("[" << label << " S3] max " << r.s3_max << ", rms " << r.s3_rms << " over " << r.s3_cells << " face-layer cells");
    }
}

}

void stokes_reduced_case() {
    Cfg c;
    c.L = 64;
    c.R = 4;
    Program prog(stokes_config(c));
    const Result r = stokes_run(prog, c);
    write_case("reduced_R4_L64", c, r, frozen("smoke/S4L64").threshold);
    judge_case("smoke S4L64", c, r, "smoke/S4L64", 2);
    CHECK(r.s3_cells == 6 * 62 * 62 - 12 * 62 + 8);
    const double e_wrong = std::fabs(std::sqrt(r.Fx * r.Fx + r.Fy * r.Fy + r.Fz * r.Fz) - c.f_th(3.5)) / c.f_th(3.5);
    MESSAGE("[control radius 3.5 in the reference] E = " << e_wrong << " (threshold " << frozen("smoke/S4L64").threshold << ")");
    CHECK(e_wrong > frozen("smoke/S4L64").threshold);
}

TEST_CASE("Stokes drag and face-layer measure of the reduced sphere R = 4, L = 64 (every build)") {

    g_tier = "l3";
    stokes_reduced_case();
}

bool same_result(const sm::ForceResult& a, const sm::ForceResult& b) {
    const auto eq3 = [](const std::array<double, 3>& x, const std::array<double, 3>& y) { return std::memcmp(x.data(), y.data(), sizeof(double) * 3) == 0; };
    if (a.step != b.step || a.links != b.links || !(a.R == b.R) || a.s_force != b.s_force || a.s_torque != b.s_torque) return false;
    if (!eq3(a.force, b.force) || !eq3(a.torque, b.torque) || !eq3(a.force_rel, b.force_rel) || !eq3(a.torque_rel, b.torque_rel)) return false;
    for (std::size_t k = 0; k < 12; ++k)
        if (!(a.raw[k] == b.raw[k])) return false;
    return true;
}

TEST_CASE("Stokes reduced sphere: streaming.inplace and streaming.two_array agree bit for bit (every sample of the force series, the whole velocity field)") {
    g_tier = "l3";
    Cfg a;
    a.L = 64;
    a.R = 4;
    a.keep_u = true;
    Cfg b = a;
    b.variant = Variant::two_array;
    Program pa(stokes_config(a)), pb(stokes_config(b));
    const Result ra = stokes_run(pa, a), rb = stokes_run(pb, b);
    MESSAGE("[in-place vs two-array] E " << ra.E << " and " << rb.E << ", S3 " << ra.s3_max << " and " << rb.s3_max << ", steps " << ra.steps << " and " << rb.steps << ", " << ra.raw.size() << " and " << rb.raw.size() << " samples");
    CHECK(ra.steps == rb.steps);
    REQUIRE(ra.raw.size() == rb.raw.size());
    bool all_same = true;
    for (std::size_t i = 0; i < ra.raw.size(); ++i) all_same = all_same && same_result(ra.raw[i], rb.raw[i]);
    CHECK(all_same);
    CHECK(std::memcmp(&ra.E, &rb.E, sizeof(double)) == 0);
    CHECK(std::memcmp(&ra.s3_max, &rb.s3_max, sizeof(double)) == 0);
    REQUIRE(ra.u_full.size() == 3u * 64 * 64 * 64);
    REQUIRE(ra.u_full.size() == rb.u_full.size());
    CHECK(std::memcmp(ra.u_full.data(), rb.u_full.data(), ra.u_full.size() * sizeof(float)) == 0);
}

void stokes_s1_s2_cases() {
    Cfg s1;
    s1.L = 256;
    s1.R = 8;
    Program prog(stokes_config(s1));
    {
        const Result r = stokes_run(prog, s1);
        write_case("S1", s1, r, frozen("S1").threshold);
        judge_case("S1", s1, r, "S1", 1);
    }
    Cfg s2 = s1;
    s2.R = 16;
    {
        const Result r = stokes_run(prog, s2);
        write_case("S2", s2, r, frozen("S2").threshold);
        judge_case("S2", s2, r, "S2", 0);
        MESSAGE("[S2 face-layer measure, not a spec case] max " << r.s3_max << ", rms " << r.s3_rms);
    }
}

TEST_CASE("Stokes drag at 256^3, f32 in place, the GPU form" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    stokes_s1_s2_cases();
}

TEST_CASE("Stokes controls on the reduced box: uniform face velocities and a wrong face scale fail" * doctest::test_suite("full")) {
    g_tier = "full";
    require_gpu(be::test_device());
    Cfg u;
    u.L = 64;
    u.R = 4;
    u.uniform_faces = true;
    u.fail_on_limit = false;
    Program prog(stokes_config(u));
    {
        const Result r = stokes_run(prog, u);
        write_case("control_uniform_faces", u, r, frozen("smoke/S4L64").threshold);
        MESSAGE("[control uniform faces] E = " << r.E << " (designer 35.6 %), S3 " << r.s3_max << " (designer 0.195), " << r.steps << " steps, converged " << r.converged);
        CHECK(r.E > frozen("smoke/S4L64").threshold);
        CHECK(r.s3_max > frozen("S3").threshold);
    }
    Cfg f = u;
    f.uniform_faces = false;
    f.face_scale = 1.02;
    {
        const Result r = stokes_run(prog, f);
        write_case("control_faces_x1.02", f, r, frozen("smoke/S4L64").threshold);
        MESSAGE("[control faces x 1.02] E = " << r.E << ", S3 " << r.s3_max << " (threshold " << frozen("S3").threshold << ")");
        CHECK(r.s3_max > frozen("S3").threshold);
    }
}

void stokes_16bit_cases() {
    for (const md::Elem store : {md::Elem::f16s, md::Elem::f16c}) {
        Cfg s1;
        s1.L = 256;
        s1.R = 8;
        s1.store = store;
        s1.limit = 40000;
        s1.fail_on_limit = false;
        Program prog(stokes_config(s1));
        const Result r = stokes_run(prog, s1);
        write_case(std::string("S1_") + name(store), s1, r);
        MESSAGE("[report S1 " << name(store) << "] E = " << r.E << " after " << r.steps << " steps (" << (r.converged ? "converged" : "STOPPED AT THE STEP CAP of " + std::to_string(s1.limit) + " steps, not converged") << "), S3 " << r.s3_max << "; stepping loop " << r.loop_seconds << " s = " << r.mlups
                          << " MLUPs (set-up, upload and loop " << r.seconds << " s)");
        CHECK(std::isfinite(r.E));
        CHECK(std::isfinite(r.s3_max));
        report_value("S1", run_key("S1", "d3q19", "trt", kTau, "L256_R8"), name(store), r.E);
        report_value("S3", run_key("S3", "d3q19", "trt", kTau, "L256_R8"), name(store), r.s3_max);
    }
}

TEST_CASE("Stokes drag with 16-bit storage, S1 report only" * doctest::test_suite("full")) {

    g_tier = "full";
    require_gpu(be::test_device());
    stokes_16bit_cases();
}
