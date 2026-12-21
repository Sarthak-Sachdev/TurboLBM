#include "model/collision/mrt.hpp"

#include <cmath>
#include <string>

#include "base/error.hpp"

namespace turbolbm::model {

namespace {

constexpr std::int8_t kMatrixD2q9[81] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1,
    -4, -1, -1, -1, -1, 2, 2, 2, 2,
    4, -2, -2, -2, -2, 1, 1, 1, 1,
    0, 1, -1, 0, 0, 1, -1, 1, -1,
    0, -2, 2, 0, 0, 1, -1, 1, -1,
    0, 0, 0, 1, -1, 1, -1, -1, 1,
    0, 0, 0, -2, 2, 1, -1, -1, 1,
    0, 1, 1, -1, -1, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 1, 1, -1, -1,
};

constexpr std::int8_t kMatrixD3q15[225] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    -2, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1,
    16, -4, -4, -4, -4, -4, -4, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, -1, 1,
    0, -4, 4, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, -1, 1,
    0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, -1, 1, 1, -1,
    0, 0, 0, -4, 4, 0, 0, 1, -1, 1, -1, -1, 1, 1, -1,
    0, 0, 0, 0, 0, 1, -1, 1, -1, -1, 1, 1, -1, 1, -1,
    0, 0, 0, 0, 0, -4, 4, 1, -1, -1, 1, 1, -1, 1, -1,
    0, 2, 2, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, -1,
    0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1, -1, -1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1,
    0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, -1, 1, -1, 1,
};

constexpr std::int8_t kMatrixD3q19[361] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    -30, -11, -11, -11, -11, -11, -11, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    12, -4, -4, -4, -4, -4, -4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0,
    0, -4, 4, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0,
    0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1,
    0, 0, 0, -4, 4, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1,
    0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1,
    0, 0, 0, 0, 0, -4, 4, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1,
    0, 2, 2, -1, -1, -1, -1, 1, 1, 1, 1, -2, -2, 1, 1, 1, 1, -2, -2,
    0, -4, -4, 2, 2, 2, 2, 1, 1, 1, 1, -2, -2, 1, 1, 1, 1, -2, -2,
    0, 0, 0, 1, 1, -1, -1, 1, 1, -1, -1, 0, 0, 1, 1, -1, -1, 0, 0,
    0, 0, 0, -2, -2, 2, 2, 1, 1, -1, -1, 0, 0, 1, 1, -1, -1, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, -1, -1, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, -1, -1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, -1, -1, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1, -1, 1, 0, 0,
    0, 0, 0, 0, 0, 0, 0, -1, 1, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, -1, -1, 1, 0, 0, -1, 1, 1, -1,
};
using K = MrtMoment;
constexpr MrtMoment kKindsD2q9[9] = {K::conserved, K::e, K::epsilon, K::conserved, K::q, K::conserved, K::q, K::stress, K::stress};
constexpr MrtMoment kKindsD3q15[15] = {K::conserved, K::e, K::epsilon, K::conserved, K::q, K::conserved, K::q, K::conserved,
                                       K::q,         K::stress, K::stress, K::stress, K::stress, K::stress, K::m};
constexpr MrtMoment kKindsD3q19[19] = {K::conserved, K::e, K::epsilon, K::conserved, K::q, K::conserved, K::q, K::conserved, K::q, K::stress,
                                       K::pi,        K::stress, K::pi, K::stress, K::stress, K::stress, K::m, K::m, K::m};

[[noreturn]] void refuse(ErrorKind kind, const std::string& what) { throw Error(kind, what); }

int which(const turbolbm::Lattice& lat) {
    if (lat.name == "d2q9") return 0;
    if (lat.name == "d3q15") return 1;
    if (lat.name == "d3q19") return 2;
    refuse(ErrorKind::Configuration, "CORE-9: no MRT matrix for lattice " + std::string(lat.name) + " (d2q9, d3q15 and d3q19 only)");
}

double omega_minus(double omega, double lambda) { return 1.0 / (lambda / (1.0 / omega - 0.5) + 0.5); }

}

MrtPreset mrt_preset(std::string_view name) {
    if (name == "trt") return MrtPreset::trt;
    if (name == "unity") return MrtPreset::unity;
    if (name == "kr-d3q19-shearwave") return MrtPreset::kr_d3q19_shearwave;
    if (name == "kr-d3q15-cavity") return MrtPreset::kr_d3q15_cavity;
    refuse(ErrorKind::InvalidArgument, "unknown MRT preset '" + std::string(name) + "' (trt, unity, kr-d3q19-shearwave, kr-d3q15-cavity)");
}

std::span<const std::int8_t> mrt_matrix(const turbolbm::Lattice& lat) {
    switch (which(lat)) {
        case 0: return kMatrixD2q9;
        case 1: return kMatrixD3q15;
        default: return kMatrixD3q19;
    }
}

std::span<const MrtMoment> mrt_moments(const turbolbm::Lattice& lat) {
    switch (which(lat)) {
        case 0: return kKindsD2q9;
        case 1: return kKindsD3q15;
        default: return kKindsD3q19;
    }
}

std::vector<double> mrt_rates(const turbolbm::Lattice& lat, const MrtRates& r) {
    const int w = which(lat);
    if (r.nu_bulk && r.nu_bulk_ratio) refuse(ErrorKind::InvalidArgument, "MRT bulk viscosity: nu_bulk and nu_bulk_ratio are both set (at most one)");
    if (!(r.omega > 0.0 && r.omega < 2.0)) refuse(ErrorKind::Configuration, "CORE-7: omega " + std::to_string(r.omega) + " is outside the open range (0, 2)");
    if (!(r.lambda > 0.0 && r.lambda < 100.0)) refuse(ErrorKind::Configuration, "CORE-8: the magic parameter Lambda " + std::to_string(r.lambda) + " is outside the open range (0, 100)");
    if ((r.nu_bulk && !std::isfinite(*r.nu_bulk)) || (r.nu_bulk_ratio && !std::isfinite(*r.nu_bulk_ratio))) refuse(ErrorKind::Configuration, "CORE-30: the bulk viscosity input is not finite");
    if ((r.preset == MrtPreset::kr_d3q19_shearwave && w != 2) || (r.preset == MrtPreset::kr_d3q15_cavity && w != 1))
        refuse(ErrorKind::Configuration, "CORE-28: the Krueger preset does not exist for lattice " + std::string(lat.name));

    const double om = omega_minus(r.omega, r.lambda);
    const MrtPreset p = r.preset;
    std::vector<double> s;
    for (const MrtMoment k : mrt_moments(lat)) {
        double v = 0.0;
        switch (k) {
            case MrtMoment::conserved: v = 0.0; break;
            case MrtMoment::stress: v = r.omega; break;
            case MrtMoment::e: v = p == MrtPreset::kr_d3q19_shearwave ? 1.19 : p == MrtPreset::kr_d3q15_cavity ? 1.6 : r.omega; break;
            case MrtMoment::epsilon: v = p == MrtPreset::trt ? r.omega : p == MrtPreset::unity ? 1.0 : p == MrtPreset::kr_d3q19_shearwave ? 1.4 : 1.2; break;
            case MrtMoment::q: v = p == MrtPreset::trt ? om : p == MrtPreset::unity ? 1.0 : p == MrtPreset::kr_d3q19_shearwave ? 1.2 : 1.6; break;
            case MrtMoment::pi: v = p == MrtPreset::trt ? r.omega : p == MrtPreset::unity ? 1.0 : 1.4; break;
            case MrtMoment::m: v = p == MrtPreset::trt ? om : p == MrtPreset::unity ? 1.0 : p == MrtPreset::kr_d3q19_shearwave ? 1.98 : 1.2; break;
        }
        s.push_back(v);
    }
    if (r.nu_bulk || r.nu_bulk_ratio) {
        const double nu = (1.0 / r.omega - 0.5) / 3.0;
        const double nb = r.nu_bulk ? *r.nu_bulk : *r.nu_bulk_ratio * nu;
        s[1] = w == 0 ? 1.0 / (0.5 + 3.0 * nb + nu) : 1.0 / (0.5 + 4.5 * nb);
    }
    if (!(s[1] > 0.0 && s[1] < 2.0)) refuse(ErrorKind::Configuration, "CORE-30: the energy rate " + std::to_string(s[1]) + " is outside the open range (0, 2)");
    return s;
}

std::vector<double> mrt_collision_matrix(const turbolbm::Lattice& lat, const MrtRates& r) {
    const std::vector<double> s = mrt_rates(lat, r);
    const std::span<const std::int8_t> m = mrt_matrix(lat);
    const std::size_t q = static_cast<std::size_t>(lat.q);
    std::vector<double> out(q * q, 0.0);
    for (std::size_t j = 0; j < q; ++j) {
        double n = 0.0;
        for (std::size_t i = 0; i < q; ++i) n += static_cast<double>(m[j * q + i]) * m[j * q + i];
        for (std::size_t a = 0; a < q; ++a)
            for (std::size_t b = 0; b < q; ++b) out[a * q + b] += m[j * q + a] * (s[j] / n) * m[j * q + b];
    }
    return out;
}

double mrt_bulk_ratio(const turbolbm::Lattice& lat, const MrtRates& r) {
    const double e = mrt_rates(lat, r)[1];
    const double nu = (1.0 / r.omega - 0.5) / 3.0;
    return lat.name == "d2q9" ? ((1.0 / e - 0.5) / 3.0 - nu / 3.0) / nu : (2.0 / 9.0) * (1.0 / e - 0.5) / nu;
}

}
