#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "collision_rig.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "collide_mirror.hpp"

using namespace turbolbm_m15a;

namespace {

constexpr std::uint32_t kN = 4096;
constexpr std::uint32_t kCsvSamples = 512;
constexpr double kTol = 1.0 / 131072.0;

const float kLambdas[4] = {1.0f / 12.0f, 1.0f / 6.0f, 3.0f / 16.0f, 0.25f};

std::vector<FragSample> make_samples(const turbolbm::Lattice& lat) {
    std::mt19937 g(20261118 + static_cast<std::uint32_t>(lat.q));
    std::vector<FragSample> s(kN);
    for (std::uint32_t i = 0; i < kN; ++i) {
        FragSample& x = s[i];
        x.p_lambda = kLambdas[i % 4];
        for (int k = 0; k < lat.q; ++k) {
            x.pop[k] = uniform(g, -0.1f, 0.1f);
            x.feq[k] = uniform(g, -0.05f, 0.05f);
        }
        for (int a = 0; a < lat.dim; ++a) {
            x.u[a] = uniform(g, -0.2f, 0.2f);
            x.F[a] = uniform(g, -1e-3f, 1e-3f);
        }
        x.p_omega = uniform(g, 0.2f, 1.95f);
        x.f_omega = i % 2 == 1 ? uniform(g, 0.2f, 1.95f) : x.p_omega;
    }
    return s;
}

struct Ref {
    std::vector<double> value, scale;
};

Ref reference(const turbolbm::Lattice& lat, const FragSample& s, bool force) {
    const std::size_t q = static_cast<std::size_t>(lat.q);
    Ref r;
    r.value.assign(q, 0.0);
    r.scale.assign(q, 0.0);
    const double c2 = 1.0 / 3.0, c4 = 1.0 / 9.0;
    const double op = s.f_omega;
    const double tau = 1.0 / op;
    const double tau_m = static_cast<double>(s.p_lambda) / (tau - 0.5) + 0.5;
    const double om = 1.0 / tau_m;
    const double kp = 1.0 - 0.5 * op, km = 1.0 - 0.5 * om;
    double uf = 0.0;
    for (std::size_t a = 0; a < 3; ++a) uf += static_cast<double>(s.u[a]) * static_cast<double>(s.F[a]);
    std::vector<double> Fi(q, 0.0);
    if (force)
        for (std::size_t k = 0; k < q; ++k) {
            double cu = 0.0, cf = 0.0;
            for (std::size_t a = 0; a < 3; ++a) {
                cu += lat.c[k][a] * static_cast<double>(s.u[a]);
                cf += lat.c[k][a] * static_cast<double>(s.F[a]);
            }
            Fi[k] = lat.w[k] / c4 * (cf * (cu + c2) - c2 * uf);
        }
    {
        const double f = s.pop[0], e = s.feq[0];
        r.value[0] = f - op * (f - e) + kp * Fi[0];
        r.scale[0] = std::fabs(f) + op * std::fabs(f) + op * std::fabs(e) + kp * std::fabs(Fi[0]);
    }
    for (std::size_t i = 1; i < q; i += 2) {
        const double fi = s.pop[i], fj = s.pop[i + 1], ei = s.feq[i], ej = s.feq[i + 1];
        const double fp = 0.5 * (fi + fj), fm = 0.5 * (fi - fj), ep = 0.5 * (ei + ej), em = 0.5 * (ei - ej);
        const double Fp = 0.5 * (Fi[i] + Fi[i + 1]), Fm = 0.5 * (Fi[i] - Fi[i + 1]);
        const double rel_p = op * (fp - ep), rel_m = om * (fm - em);
        r.value[i] = fi - rel_p - rel_m + kp * Fp + km * Fm;
        r.value[i + 1] = fj - rel_p + rel_m + kp * Fp - km * Fm;
        const double t = op * std::fabs(fp) + op * std::fabs(ep) + om * std::fabs(fm) + om * std::fabs(em) + kp * std::fabs(Fp) + km * std::fabs(Fm);
        r.scale[i] = std::fabs(fi) + t;
        r.scale[i + 1] = std::fabs(fj) + t;
    }
    return r;
}

}

TEST_CASE("trt collision: device fragments against the host mirror and the double reference, four lattices") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const std::string frag[4] = {fragment_text(reg, "collision.trt", "trt_collide.clh"), fragment_text(reg, "collision.trt", "trt_collide_noforce.clh"),
                                 fragment_text(reg, "collision.srt", "srt_collide.clh"), fragment_text(reg, "collision.srt", "srt_collide_noforce.clh")};
    turbolbm_m08::Csv csv({"lattice", "force", "sample", "k", "omega", "lambda", "device", "reference", "scale", "error_over_scale"});
    int lattice_index = 0;

    for (const char* name : {"d2q9", "d3q15", "d3q19", "d3q27"}) {
        INFO("lattice " << std::string(name));
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        const std::size_t q = static_cast<std::size_t>(lat.q);
        FragRig rig(lat, {{"t_trt", frag[0]}, {"t_trt_nf", frag[1]}, {"t_srt", frag[2]}, {"t_srt_nf", frag[3]}});
        const std::vector<FragSample> sm = make_samples(lat);
        std::vector<FragSample> sm_eq = sm;
        for (FragSample& x : sm_eq) {
            const double t = 1.0 / static_cast<double>(x.f_omega) - 0.5;
            x.p_lambda = static_cast<float>(t * t);
        }

        for (const bool force : {true, false}) {
            INFO("fragment " << (force ? "trt_collide.clh" : "trt_collide_noforce.clh"));
            const std::vector<FragOut> d = rig.run(force ? "t_trt" : "t_trt_nf", sm);
            const std::vector<FragOut> srt = rig.run(force ? "t_srt" : "t_srt_nf", sm);
            const std::vector<FragOut> d_eq = rig.run(force ? "t_trt" : "t_trt_nf", sm_eq);
            const std::vector<FragOut> srt_eq = rig.run(force ? "t_srt" : "t_srt_nf", sm_eq);

            std::size_t mirror_bad = 0, ref_bad = 0, eq_bad = 0, zero_bad = 0;
            double worst_ref = 0.0, worst_mirror = 0.0, worst_eq = 0.0;
            for (std::uint32_t i = 0; i < kN; ++i) {
                float mir[27];
                mirror_trt(lat, sm[i].pop, sm[i].feq, sm[i].u, sm[i].F, sm[i].f_omega, sm[i].p_lambda, force, mir);
                const Ref ref = reference(lat, sm[i], force);
                const Ref ref_eq = reference(lat, sm_eq[i], force);
                for (std::size_t k = 0; k < q; ++k) {
                    const float dev = d[i].pop[k];
                    const double T = ref.scale[k];
                    if (rig.correctly_rounded()) {
                        mirror_bad += bits_of(dev) == bits_of(mir[k]) ? 0u : 1u;
                    } else {
                        mirror_bad += std::fabs(static_cast<double>(dev) - static_cast<double>(mir[k])) <= kTol * T ? 0u : 1u;
                    }
                    worst_mirror = std::max(worst_mirror, T > 0.0 ? std::fabs(static_cast<double>(dev) - static_cast<double>(mir[k])) / T : 0.0);
                    const double err = std::fabs(static_cast<double>(dev) - ref.value[k]);
                    ref_bad += err <= kTol * T ? 0u : 1u;
                    worst_ref = std::max(worst_ref, T > 0.0 ? err / T : (err == 0.0 ? 0.0 : std::numeric_limits<double>::infinity()));
                    const double e2 = std::fabs(static_cast<double>(d_eq[i].pop[k]) - static_cast<double>(srt_eq[i].pop[k]));
                    eq_bad += e2 <= kTol * ref_eq.scale[k] ? 0u : 1u;
                    worst_eq = std::max(worst_eq, ref_eq.scale[k] > 0.0 ? e2 / ref_eq.scale[k] : 0.0);
                    if (i < kCsvSamples)
                        csv.row({static_cast<double>(lattice_index), force ? 1.0 : 0.0, static_cast<double>(i), static_cast<double>(k), sm[i].f_omega, sm[i].p_lambda,
                                 dev, ref.value[k], T, T > 0.0 ? err / T : 0.0});
                }
                zero_bad += d[i].pop[0] == srt[i].pop[0] ? 0u : 1u;
            }
            INFO("worst |device - double reference| " << worst_ref << " T_k (tolerance 2^-17 = " << kTol << "), worst |device - mirror| " << worst_mirror
                                                      << " T_k, worst |TRT(lambda = (1/omega - 1/2)^2) - SRT| " << worst_eq << " T_k, device division correctly rounded: "
                                                      << rig.correctly_rounded());
            CHECK(mirror_bad == 0);
            CHECK(ref_bad == 0);
            CHECK(eq_bad == 0);
            CHECK(zero_bad == 0);
        }
        ++lattice_index;
    }
    csv.write(turbolbm_m08::output_dir("trt_collide") / "trt_collide.csv");
}
