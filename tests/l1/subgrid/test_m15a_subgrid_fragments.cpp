#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "../collision/collision_rig.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "les_mirror.hpp"

using namespace turbolbm_m15a;

namespace {

constexpr std::uint32_t kN = 4096;
constexpr std::uint32_t kCsvSamples = 1024;
constexpr double kRelOmega = 1.0 / 524288.0;
constexpr double kTauRel = 4e-6;
constexpr double kNuAbs = 4e-6;

enum Kind : std::uint32_t { generic = 0, cs_zero = 1, pi_zero = 2 };

std::vector<FragSample> make_samples(const turbolbm::Lattice& lat) {
    std::mt19937 g(20261118 + 7u * static_cast<std::uint32_t>(lat.q));
    std::vector<FragSample> s(kN);
    for (std::uint32_t i = 0; i < kN; ++i) {
        FragSample& x = s[i];
        if (i == 0) {
            x.rho = 1.0f;
            x.p_omega = 1.7f;
            x.p_cs = 0.1f;
            continue;
        }
        const std::uint32_t kind = i % 8 == 1 ? cs_zero : (i % 8 == 2 ? pi_zero : generic);
        for (int k = 0; k < lat.q; ++k) {
            x.feq[k] = uniform(g, -0.05f, 0.05f);
            const float mag = std::pow(10.0f, uniform(g, -6.0f, -2.0f));
            x.pop[k] = kind == pi_zero ? x.feq[k] : x.feq[k] + (uniform(g, -1.0f, 1.0f) < 0.0f ? -mag : mag);
        }
        for (int a = 0; a < lat.dim; ++a) {
            x.u[a] = uniform(g, -0.2f, 0.2f);
            x.F[a] = kind == pi_zero ? 0.0f : uniform(g, -1e-3f, 1e-3f);
        }
        x.rho = uniform(g, 0.5f, 2.0f);
        x.p_omega = uniform(g, 0.2f, 1.95f);
        x.p_cs = kind == cs_zero ? 0.0f : uniform(g, 0.0f, 0.3f);
    }
    return s;
}

}

TEST_CASE("subgrid fragments: smagorinsky.clh, smagorinsky_noforce.clh and nu_t.clh against the host mirror and the double reference, D2Q9 and D3Q19") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const std::string frag[3] = {fragment_text(reg, "subgrid.smagorinsky", "smagorinsky.clh"), fragment_text(reg, "subgrid.smagorinsky", "smagorinsky_noforce.clh"),
                                 fragment_text(reg, "subgrid.nu_t", "nu_t.clh")};
    turbolbm_m08::Csv csv({"lattice", "force", "sample", "kind", "omega", "les_cs", "rho", "f_omega_device", "f_omega_reference", "nu_t_device", "nu_t_reference", "tau_eff_reference"});
    int lattice_index = 0;

    for (const char* name : {"d2q9", "d3q19"}) {
        INFO("lattice " << std::string(name));
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        FragRig rig(lat, {{"t_smag", frag[0]}, {"t_smag_nf", frag[1]}, {"t_nu_t", frag[2]}});
        const bool cr = rig.correctly_rounded();
        const std::vector<FragSample> sm = make_samples(lat);

        for (const bool force : {true, false}) {
            INFO("fragment " << (force ? "smagorinsky.clh" : "smagorinsky_noforce.clh"));
            const std::vector<FragOut> d = rig.run(force ? "t_smag" : "t_smag_nf", sm);
            std::vector<FragSample> sm2 = sm;
            for (std::uint32_t i = 0; i < kN; ++i) sm2[i].f_omega = d[i].f_omega;
            const std::vector<FragOut> dn = rig.run("t_nu_t", sm2);

            std::size_t mirror_bad = 0, nu_mirror_bad = 0, tau_bad = 0, nu_bad = 0, exact_bad = 0, nonneg_bad = 0, nan_bad = 0;
            double worst_tau = 0.0, worst_nu = 0.0, worst_om = 0.0, worst_num = 0.0;
            for (std::uint32_t i = 0; i < kN; ++i) {
                const FragSample& s = sm[i];
                const LesMirror mir = mirror_smagorinsky(lat, s.pop, s.feq, s.u, s.F, force, s.rho, s.p_omega, s.p_cs);
                const float nu_mir = mirror_nu_t(s.p_omega, mir.f_omega);
                const float om = d[i].f_omega, nu = dn[i].nu_t;
                nan_bad += std::isfinite(om) && std::isfinite(nu) ? 0u : 1u;

                const double rel_om = std::fabs(static_cast<double>(om) - static_cast<double>(mir.f_omega)) / static_cast<double>(mir.f_omega);
                worst_om = std::max(worst_om, rel_om);
                const double dnu = std::fabs(static_cast<double>(nu) - static_cast<double>(nu_mir));
                worst_num = std::max(worst_num, dnu);
                if (cr) {
                    mirror_bad += bits_of(om) == bits_of(mir.f_omega) ? 0u : 1u;
                    nu_mirror_bad += bits_of(nu) == bits_of(nu_mir) ? 0u : 1u;
                } else {
                    mirror_bad += rel_om <= kRelOmega ? 0u : 1u;
                    nu_mirror_bad += dnu <= kNuAbs ? 0u : 1u;
                }

                const double tau_eff = reference_tau_eff(lat, s.pop, s.feq, s.u, s.F, force, s.rho, s.p_omega, s.p_cs);
                const double tau0 = 1.0 / static_cast<double>(s.p_omega);
                const double rel_tau = std::fabs(1.0 / static_cast<double>(om) - tau_eff) / tau_eff;
                const double nu_ref = (tau_eff - tau0) / 3.0;
                const double err_nu = std::fabs(static_cast<double>(nu) - nu_ref);
                worst_tau = std::max(worst_tau, rel_tau);
                worst_nu = std::max(worst_nu, err_nu);
                tau_bad += rel_tau <= kTauRel ? 0u : 1u;
                nu_bad += err_nu <= kNuAbs ? 0u : 1u;
                nonneg_bad += (cr ? nu >= 0.0f : nu >= -kNuAbs) ? 0u : 1u;

                const bool special = i == 0 || i % 8 == 1 || i % 8 == 2;
                if (special) {
                    if (cr) exact_bad += (bits_of(om) == bits_of(s.p_omega) && nu == 0.0f) ? 0u : 1u;
                    else exact_bad += (std::fabs(static_cast<double>(om) - s.p_omega) <= kTauRel * s.p_omega && std::fabs(nu) <= kNuAbs) ? 0u : 1u;
                }
                if (i < kCsvSamples)
                    csv.row({static_cast<double>(lattice_index), force ? 1.0 : 0.0, static_cast<double>(i), static_cast<double>(i == 0 ? 3 : i % 8 == 1 ? cs_zero : i % 8 == 2 ? pi_zero : generic),
                             s.p_omega, s.p_cs, s.rho, om, 1.0 / tau_eff, nu, nu_ref, tau_eff});
            }
            INFO("device sqrt and division correctly rounded: " << cr << "; worst |1/f.omega - tau_eff| / tau_eff " << worst_tau << ", worst |nu_t - (tau_eff - tau0)/3| " << worst_nu
                                                                  << ", worst f.omega relative to the mirror " << worst_om << ", worst nu_t against the mirror " << worst_num);
            CHECK(nan_bad == 0);
            CHECK(mirror_bad == 0);
            CHECK(nu_mirror_bad == 0);
            CHECK(tau_bad == 0);
            CHECK(nu_bad == 0);
            CHECK(nonneg_bad == 0);
            CHECK(exact_bad == 0);
        }
        ++lattice_index;
    }
    csv.write(turbolbm_m08::output_dir("les_nu_t") / "les_fragments.csv");
}
