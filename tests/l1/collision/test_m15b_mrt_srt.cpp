#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "../../common/mrt_reference.hpp"
#include "collision_rig.hpp"
#include "model/collision/mrt.hpp"

using namespace turbolbm_m15a;
namespace ref = turbolbm_mrt_ref;

namespace {

constexpr std::uint32_t kPerOmega = 1024;
constexpr std::uint32_t kCsvPerOmega = 64;
constexpr double kTol = 1e-6;

}

TEST_CASE("mrt equals srt: S = omega on every non-conserved moment, no force, near-equilibrium input, MRT within 1e-6 max|srt| of SRT on the device") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const std::string srt_text = fragment_text(reg, "collision.srt", "srt_collide_noforce.clh");
    turbolbm_m08::Csv csv({"lattice", "omega", "sample", "max_abs_difference", "max_abs_srt", "difference_over_max_srt"});
    const double omegas[4] = {0.3, 1.0, 1.6, 1.95};
    std::mt19937 gen(20261118);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    int lattice_index = 0;

    for (const char* name : {"d2q9", "d3q15", "d3q19"}) {
        INFO("lattice " << name);
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        const std::size_t q = static_cast<std::size_t>(lat.q);
        const std::string module = std::string("collision.mrt.") + name;
        const std::string dir = std::string(name) == "d3q19" ? "" : "../d3q19/";
        FragRig rig(lat, {{"t_mrt_nf", fragment_text(reg, module.c_str(), (dir + "mrt_collide_noforce.clh").c_str())}, {"t_srt_nf", srt_text}}, true);
        const std::vector<int> M = ref::matrix(name);
        const std::string kind = ref::kinds(name);

        for (const double omega : omegas) {
            INFO("omega " << omega);
            turbolbm::model::MrtRates mr;
            mr.omega = omega;
            mr.preset = turbolbm::model::MrtPreset::trt;
            mr.lambda = (1.0 / omega - 0.5) * (1.0 / omega - 0.5);
            const std::vector<double> q_if = turbolbm::model::mrt_collision_matrix(lat, mr);
            REQUIRE(q_if.size() == q * q);
            std::vector<float> q_dev(q * q);
            for (std::size_t i = 0; i < q * q; ++i) q_dev[i] = static_cast<float>(q_if[i]);

            std::vector<FragSample> sm(kPerOmega);
            for (FragSample& x : sm) {
                const double rho = 0.95 + 0.1 * uni(gen);
                double u[3] = {0.0, 0.0, 0.0};
                for (int a = 0; a < lat.dim; ++a) u[a] = 0.1 * (uni(gen) - 0.5);
                std::vector<double> n(q, 0.0), mom(q, 0.0), pop(q, 0.0);
                for (std::size_t k = 0; k < q; ++k) n[k] = 1e-3 * lat.w[k] * normal(gen);
                for (std::size_t j = 0; j < q; ++j)
                    for (std::size_t k = 0; k < q; ++k) mom[j] += M[j * q + k] * n[k];
                std::vector<double> proj(q, 0.0);
                for (std::size_t j = 0; j < q; ++j) {
                    if (kind[j] == 'c') continue;
                    double nn = 0.0;
                    for (std::size_t k = 0; k < q; ++k) nn += static_cast<double>(M[j * q + k]) * M[j * q + k];
                    for (std::size_t k = 0; k < q; ++k) proj[k] += M[j * q + k] * (mom[j] / nn);
                }
                const double u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                for (std::size_t k = 0; k < q; ++k) {
                    const double cu = lat.c[k][0] * u[0] + lat.c[k][1] * u[1] + lat.c[k][2] * u[2];
                    const double feq = lat.w[k] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
                    x.feq[k] = static_cast<float>(feq);
                    x.pop[k] = static_cast<float>(feq + proj[k]);
                }
                for (int a = 0; a < 3; ++a) x.u[a] = static_cast<float>(u[a]);
                x.rho = static_cast<float>(rho);
                x.f_omega = x.p_omega = static_cast<float>(omega);
            }

            const std::vector<FragOut> m = rig.run("t_mrt_nf", sm, q_dev);
            const std::vector<FragOut> s = rig.run("t_srt_nf", sm, q_dev);
            std::size_t bad = 0;
            double worst = 0.0;
            for (std::uint32_t i = 0; i < kPerOmega; ++i) {
                double diff = 0.0, mag = 0.0;
                for (std::size_t k = 0; k < q; ++k) {
                    diff = std::max(diff, std::fabs(static_cast<double>(m[i].pop[k]) - static_cast<double>(s[i].pop[k])));
                    mag = std::max(mag, std::fabs(static_cast<double>(s[i].pop[k])));
                }
                bad += diff <= kTol * mag ? 0u : 1u;
                worst = std::max(worst, diff / mag);
                if (i < kCsvPerOmega) csv.row({static_cast<double>(lattice_index), omega, static_cast<double>(i), diff, mag, diff / mag});
            }
            INFO("worst max|MRT - SRT| / max|SRT| " << worst << " (tolerance " << kTol << ")");
            CHECK(bad == 0);
        }
        ++lattice_index;
    }
    csv.write(turbolbm_m08::output_dir("mrt_collide") / "mrt_srt.csv");
}
