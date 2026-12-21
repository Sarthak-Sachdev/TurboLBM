#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "../../common/mrt_reference.hpp"
#include "base/error.hpp"
#include "model/collision/mrt.hpp"
#include "model/lattice/lattice.hpp"

namespace ref = turbolbm_mrt_ref;
using namespace turbolbm::model;

namespace {

MrtMoment moment_of(char c) {
    switch (c) {
        case 'c': return MrtMoment::conserved;
        case 'e': return MrtMoment::e;
        case 'E': return MrtMoment::epsilon;
        case 'q': return MrtMoment::q;
        case 's': return MrtMoment::stress;
        case 'p': return MrtMoment::pi;
        default: return MrtMoment::m;
    }
}

MrtPreset to_preset(ref::Preset p) {
    switch (p) {
        case ref::Preset::trt: return MrtPreset::trt;
        case ref::Preset::unity: return MrtPreset::unity;
        case ref::Preset::kr_d3q19_shearwave: return MrtPreset::kr_d3q19_shearwave;
        default: return MrtPreset::kr_d3q15_cavity;
    }
}

template <class Fn>
bool refused(Fn&& fn, turbolbm::ErrorKind kind, const char* id) {
    try {
        fn();
    } catch (const turbolbm::Error& e) {
        return e.kind() == kind && std::string(e.what()).find(id) != std::string::npos;
    }
    return false;
}

struct LatCase {
    const char* name;
    std::vector<ref::Preset> presets;
};

std::vector<LatCase> lat_cases() {
    return {{"d2q9", {ref::Preset::trt, ref::Preset::unity}},
            {"d3q15", {ref::Preset::trt, ref::Preset::unity, ref::Preset::kr_d3q15_cavity}},
            {"d3q19", {ref::Preset::trt, ref::Preset::unity, ref::Preset::kr_d3q19_shearwave}}};
}

}

TEST_CASE("matrices: Appendix A, M M^T, momentum rows, row kinds, the other lattices are refused") {
    for (const LatCase& lc : lat_cases()) {
        INFO("lattice " << lc.name);
        const turbolbm::Lattice& lat = turbolbm::lattice(lc.name);
        const std::size_t q = static_cast<std::size_t>(lat.q);
        REQUIRE(q == ref::q_of(lc.name));

        const std::span<const std::int8_t> m = mrt_matrix(lat);
        REQUIRE(m.size() == q * q);
        const std::vector<int> typed = ref::matrix(lc.name);
        std::size_t differ = 0;
        for (std::size_t i = 0; i < q * q; ++i) differ += static_cast<int>(m[i]) == typed[i] ? 0u : 1u;
        CHECK(differ == 0);

        const std::vector<double>& diag = ref::stated_diagonal(lc.name);
        std::size_t gram_bad = 0;
        for (std::size_t a = 0; a < q; ++a)
            for (std::size_t b = 0; b < q; ++b) {
                long g = 0;
                for (std::size_t i = 0; i < q; ++i) g += static_cast<long>(m[a * q + i]) * m[b * q + i];
                gram_bad += static_cast<double>(g) == (a == b ? diag[a] : 0.0) ? 0u : 1u;
            }
        CHECK(gram_bad == 0);

        const std::size_t rows[3] = {3, 5, 7};
        std::size_t mom_bad = 0;
        for (int a = 0; a < lat.dim; ++a)
            for (std::size_t i = 0; i < q; ++i) mom_bad += static_cast<int>(m[rows[a] * q + i]) == lat.c[i][static_cast<std::size_t>(a)] ? 0u : 1u;
        CHECK(mom_bad == 0);

        const std::span<const MrtMoment> kinds = mrt_moments(lat);
        REQUIRE(kinds.size() == q);
        const std::string want = ref::kinds(lc.name);
        std::size_t kind_bad = 0;
        for (std::size_t j = 0; j < q; ++j) kind_bad += kinds[j] == moment_of(want[j]) ? 0u : 1u;
        CHECK(kind_bad == 0);
    }
}

TEST_CASE("matrices: D3Q27, D2Q5 and D3Q7 have no MRT and are refused with the id") {
    for (const char* name : {"d3q27", "d2q5", "d3q7"}) {
        INFO("lattice " << name);
        const turbolbm::Lattice& lat = turbolbm::lattice(name);
        CHECK(refused([&] { (void)mrt_matrix(lat); }, turbolbm::ErrorKind::Configuration, "CORE-9"));
        CHECK(refused([&] { (void)mrt_moments(lat); }, turbolbm::ErrorKind::Configuration, "CORE-9"));
        MrtRates r;
        r.omega = 1.25;
        CHECK(refused([&] { (void)mrt_rates(lat, r); }, turbolbm::ErrorKind::Configuration, "CORE-9"));
        CHECK(refused([&] { (void)mrt_collision_matrix(lat, r); }, turbolbm::ErrorKind::Configuration, "CORE-9"));
        CHECK(refused([&] { (void)mrt_bulk_ratio(lat, r); }, turbolbm::ErrorKind::Configuration, "CORE-9"));
    }
}

TEST_CASE("collision matrix: M Q = diag(S) M, conservation of mass and momentum, Q (f - feq) = omega (f - feq) when every rate is omega") {
    const double omegas[4] = {0.3, 1.0, 1.25, 1.9};
    std::mt19937 gen(20261118);
    std::normal_distribution<double> normal(0.0, 1.0);
    double worst_mq = 0.0, worst_cons = 0.0, worst_all = 0.0, worst_sym = 0.0, worst_rate = 0.0;

    for (const LatCase& lc : lat_cases()) {
        const turbolbm::Lattice& lat = turbolbm::lattice(lc.name);
        const std::size_t q = static_cast<std::size_t>(lat.q);
        const std::vector<int> M = ref::matrix(lc.name);
        const std::string kind = ref::kinds(lc.name);

        for (const ref::Preset preset : lc.presets) {
            for (const double omega : omegas) {
                INFO("lattice " << lc.name << ", preset " << static_cast<int>(preset) << ", omega " << omega);
                MrtRates r;
                r.omega = omega;
                r.preset = to_preset(preset);
                const std::vector<double> S = ref::rates(lc.name, preset, omega);
                const std::vector<double> Q = mrt_collision_matrix(lat, r);
                REQUIRE(Q.size() == q * q);

                const std::vector<double> S_if = mrt_rates(lat, r);
                REQUIRE(S_if.size() == q);
                for (std::size_t j = 0; j < q; ++j) worst_rate = std::max(worst_rate, std::fabs(S_if[j] - S[j]));

                for (std::size_t j = 0; j < q; ++j)
                    for (std::size_t k = 0; k < q; ++k) {
                        double mq = 0.0;
                        for (std::size_t i = 0; i < q; ++i) mq += static_cast<double>(M[j * q + i]) * Q[i * q + k];
                        worst_mq = std::max(worst_mq, std::fabs(mq - S[j] * M[j * q + k]));
                    }

                for (std::size_t k = 0; k < q; ++k) {
                    double mass = 0.0;
                    double mom[3] = {0.0, 0.0, 0.0};
                    for (std::size_t i = 0; i < q; ++i) {
                        mass += Q[i * q + k];
                        for (std::size_t a = 0; a < 3; ++a) mom[a] += lat.c[i][a] * Q[i * q + k];
                    }
                    worst_cons = std::max({worst_cons, std::fabs(mass), std::fabs(mom[0]), std::fabs(mom[1]), std::fabs(mom[2])});
                    for (std::size_t l = 0; l < q; ++l) worst_sym = std::max(worst_sym, std::fabs(Q[k * q + l] - Q[l * q + k]));
                }
            }
        }

        for (const double omega : omegas) {
            INFO("lattice " << lc.name << ", all rates omega = " << omega);
            MrtRates r;
            r.omega = omega;
            r.preset = MrtPreset::trt;
            r.lambda = (1.0 / omega - 0.5) * (1.0 / omega - 0.5);
            const std::vector<double> Q = mrt_collision_matrix(lat, r);
            REQUIRE(Q.size() == q * q);
            for (int trial = 0; trial < 20; ++trial) {
                std::vector<double> d(q, 0.0);
                std::vector<double> mom(q, 0.0);
                for (std::size_t i = 0; i < q; ++i) d[i] = normal(gen);
                for (std::size_t j = 0; j < q; ++j)
                    for (std::size_t i = 0; i < q; ++i) mom[j] += M[j * q + i] * d[i];
                std::fill(d.begin(), d.end(), 0.0);
                for (std::size_t j = 0; j < q; ++j) {
                    if (kind[j] == 'c') continue;
                    double n = 0.0;
                    for (std::size_t i = 0; i < q; ++i) n += static_cast<double>(M[j * q + i]) * M[j * q + i];
                    for (std::size_t i = 0; i < q; ++i) d[i] += M[j * q + i] * (mom[j] / n);
                }
                for (std::size_t k = 0; k < q; ++k) {
                    double qd = 0.0;
                    for (std::size_t l = 0; l < q; ++l) qd += Q[k * q + l] * d[l];
                    worst_all = std::max(worst_all, std::fabs(qd - omega * d[k]));
                }
            }
        }
    }
    INFO("worst |M Q - diag(S) M| " << worst_mq << ", worst mass and momentum column sum " << worst_cons << ", worst |Q - Q^T| " << worst_sym << ", worst |Q d - omega d| " << worst_all
                                    << ", worst |S - S_reference| " << worst_rate);
    CHECK(worst_mq <= 1e-12);
    CHECK(worst_cons <= 1e-14);
    CHECK(worst_all <= 1e-14);
    CHECK(worst_sym <= 1e-14);
    CHECK(worst_rate <= 1e-15);
}
