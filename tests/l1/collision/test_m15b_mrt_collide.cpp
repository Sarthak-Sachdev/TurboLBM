#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "../../common/mrt_reference.hpp"
#include "collision_rig.hpp"
#include "model/collision/mrt.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "mrt_mirror.hpp"

using namespace turbolbm_m15a;
using turbolbm_m15b::mirror_mrt;
namespace ref = turbolbm_mrt_ref;

namespace {

constexpr std::uint32_t kPerGroup = 1024;
constexpr std::uint32_t kCsvPerGroup = 32;
constexpr double kTol = 1.0 / 524288.0;

struct RateSet {
    const char* label;
    ref::Preset preset;
    double lambda;
    std::optional<double> nu_bulk_ratio;
    int plot_id;
};

struct LatCase {
    const char* name;
    std::vector<RateSet> sets;
};

std::vector<LatCase> lat_cases() {
    return {{"d2q9", {{"trt", ref::Preset::trt, 3.0 / 16.0, std::nullopt, 0}, {"unity", ref::Preset::unity, 3.0 / 16.0, std::nullopt, 1}, {"trt Lambda 1/12 nu_B = 2 nu", ref::Preset::trt, 1.0 / 12.0, 2.0, 2}}},
            {"d3q15", {{"trt", ref::Preset::trt, 3.0 / 16.0, std::nullopt, 0}, {"unity", ref::Preset::unity, 3.0 / 16.0, std::nullopt, 1}, {"kr-d3q15-cavity", ref::Preset::kr_d3q15_cavity, 3.0 / 16.0, std::nullopt, 2}}},
            {"d3q19", {{"trt", ref::Preset::trt, 3.0 / 16.0, std::nullopt, 0}, {"unity", ref::Preset::unity, 3.0 / 16.0, std::nullopt, 1}, {"kr-d3q19-shearwave", ref::Preset::kr_d3q19_shearwave, 3.0 / 16.0, std::nullopt, 2}}}};
}

turbolbm::model::MrtPreset to_preset(ref::Preset p) {
    switch (p) {
        case ref::Preset::trt: return turbolbm::model::MrtPreset::trt;
        case ref::Preset::unity: return turbolbm::model::MrtPreset::unity;
        case ref::Preset::kr_d3q19_shearwave: return turbolbm::model::MrtPreset::kr_d3q19_shearwave;
        default: return turbolbm::model::MrtPreset::kr_d3q15_cavity;
    }
}

std::vector<FragSample> make_samples(const turbolbm::Lattice& lat, std::uint32_t seed) {
    std::mt19937 g(seed);
    std::vector<FragSample> s(kPerGroup);
    for (FragSample& x : s) {
        for (int k = 0; k < lat.q; ++k) {
            x.pop[k] = uniform(g, -0.1f, 0.1f);
            x.feq[k] = uniform(g, -0.05f, 0.05f);
        }
        for (int a = 0; a < lat.dim; ++a) {
            x.u[a] = uniform(g, -0.2f, 0.2f);
            x.F[a] = uniform(g, -1e-3f, 1e-3f);
        }
    }
    return s;
}

struct Ref {
    std::vector<double> value, scale;
};

Ref reference(const turbolbm::Lattice& lat, const std::vector<double>& Q, const FragSample& s, bool force) {
    const std::size_t q = static_cast<std::size_t>(lat.q);
    Ref r;
    r.value.assign(q, 0.0);
    r.scale.assign(q, 0.0);
    const double c2 = 1.0 / 3.0, c4 = 1.0 / 9.0;
    double uf = 0.0;
    for (std::size_t a = 0; a < 3; ++a) uf += static_cast<double>(s.u[a]) * static_cast<double>(s.F[a]);
    std::vector<double> Fi(q, 0.0), d(q, 0.0);
    for (std::size_t k = 0; k < q; ++k) {
        if (force) {
            double cu = 0.0, cf = 0.0;
            for (std::size_t a = 0; a < 3; ++a) {
                cu += lat.c[k][a] * static_cast<double>(s.u[a]);
                cf += lat.c[k][a] * static_cast<double>(s.F[a]);
            }
            Fi[k] = lat.w[k] / c4 * (cf * (cu + c2) - c2 * uf);
        }
        d[k] = static_cast<double>(s.pop[k]) - static_cast<double>(s.feq[k]) + 0.5 * Fi[k];
    }
    for (std::size_t k = 0; k < q; ++k) {
        double sum = 0.0, mag = 0.0;
        for (std::size_t l = 0; l < q; ++l) {
            sum += Q[k * q + l] * d[l];
            mag += std::fabs(Q[k * q + l]) * std::fabs(d[l]);
        }
        r.value[k] = static_cast<double>(s.pop[k]) - sum + Fi[k];
        r.scale[k] = std::fabs(static_cast<double>(s.pop[k])) + mag + std::fabs(Fi[k]);
    }
    return r;
}

}

TEST_CASE("mrt collision: device fragments against the host mirror and the double reference, D2Q9, D3Q15 and D3Q19, three rate sets each") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    turbolbm_m08::Csv csv({"lattice", "rate_set", "force", "omega", "sample", "k", "device", "reference", "scale", "error_over_scale"});
    const double omegas[4] = {0.3, 0.9, 1.4, 1.9};
    int lattice_index = 0;

    for (const LatCase& lc : lat_cases()) {
        INFO("lattice " << lc.name);
        const turbolbm::Lattice& lat = turbolbm::lattice(lc.name);
        const std::size_t q = static_cast<std::size_t>(lat.q);
        const std::string module = std::string("collision.mrt.") + lc.name;
        const std::string dir = std::string(lc.name) == "d3q19" ? "" : "../d3q19/";
        FragRig rig(lat, {{"t_mrt", fragment_text(reg, module.c_str(), (dir + "mrt_collide.clh").c_str())}, {"t_mrt_nf", fragment_text(reg, module.c_str(), (dir + "mrt_collide_noforce.clh").c_str())}}, true);

        for (const RateSet& rs : lc.sets) {
            for (std::size_t oi = 0; oi < 4; ++oi) {
                const double omega = omegas[oi];
                INFO("rate set " << rs.label << ", omega " << omega);
                turbolbm::model::MrtRates mr;
                mr.omega = omega;
                mr.lambda = rs.lambda;
                mr.preset = to_preset(rs.preset);
                mr.nu_bulk_ratio = rs.nu_bulk_ratio;
                const std::vector<double> q_if = turbolbm::model::mrt_collision_matrix(lat, mr);
                const std::vector<double> q_ref = ref::collision_matrix(lc.name, ref::rates(lc.name, rs.preset, omega, rs.lambda, std::nullopt, rs.nu_bulk_ratio));
                REQUIRE(q_if.size() == q * q);
                std::vector<float> q_dev(q * q);
                for (std::size_t i = 0; i < q * q; ++i) q_dev[i] = static_cast<float>(q_if[i]);

                const std::vector<FragSample> sm = make_samples(lat, 20261118u + static_cast<std::uint32_t>(100 * lattice_index + 10 * rs.plot_id + oi));
                for (const bool force : {true, false}) {
                    INFO("fragment " << (force ? "mrt_collide.clh" : "mrt_collide_noforce.clh"));
                    const std::vector<FragOut> d = rig.run(force ? "t_mrt" : "t_mrt_nf", sm, q_dev);

                    std::size_t mirror_bad = 0, ref_bad = 0;
                    double worst_ref = 0.0, worst_mirror = 0.0;
                    for (std::uint32_t i = 0; i < kPerGroup; ++i) {
                        float mir[27];
                        mirror_mrt(lat, sm[i].pop, sm[i].feq, sm[i].u, sm[i].F, q_dev.data(), force, mir);
                        const Ref rf = reference(lat, q_ref, sm[i], force);
                        for (std::size_t k = 0; k < q; ++k) {
                            const float dev = d[i].pop[k];
                            const double T = rf.scale[k];
                            mirror_bad += bits_of(dev) == bits_of(mir[k]) ? 0u : 1u;
                            worst_mirror = std::max(worst_mirror, T > 0.0 ? std::fabs(static_cast<double>(dev) - static_cast<double>(mir[k])) / T : 0.0);
                            const double err = std::fabs(static_cast<double>(dev) - rf.value[k]);
                            ref_bad += err <= kTol * T ? 0u : 1u;
                            worst_ref = std::max(worst_ref, T > 0.0 ? err / T : (err == 0.0 ? 0.0 : std::numeric_limits<double>::infinity()));
                            if (i < kCsvPerGroup)
                                csv.row({static_cast<double>(lattice_index), static_cast<double>(rs.plot_id), force ? 1.0 : 0.0, omega, static_cast<double>(i), static_cast<double>(k), dev,
                                         rf.value[k], T, T > 0.0 ? err / T : 0.0});
                        }
                    }
                    INFO("worst |device - double reference| " << worst_ref / std::ldexp(1.0, -24) << " x 2^-24 T_k (tolerance 2^-19 = 32 x 2^-24), worst |device - mirror| " << worst_mirror << " T_k");
                    CHECK(mirror_bad == 0);
                    CHECK(ref_bad == 0);
                }
            }
        }
        ++lattice_index;
    }
    csv.write(turbolbm_m08::output_dir("mrt_collide") / "mrt_collide.csv");
}
