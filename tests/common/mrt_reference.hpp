#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace turbolbm_mrt_ref {

constexpr int kM_d2q9[9][9] = {
    { 1,  1,  1,  1,  1,  1,  1,  1,  1},
    {-4, -1, -1, -1, -1,  2,  2,  2,  2},
    { 4, -2, -2, -2, -2,  1,  1,  1,  1},
    { 0,  1, -1,  0,  0,  1, -1,  1, -1},
    { 0, -2,  2,  0,  0,  1, -1,  1, -1},
    { 0,  0,  0,  1, -1,  1, -1, -1,  1},
    { 0,  0,  0, -2,  2,  1, -1, -1,  1},
    { 0,  1,  1, -1, -1,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  1,  1, -1, -1},
};
constexpr int kM_d3q15[15][15] = {
    { 1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1},
    {-2, -1, -1, -1, -1, -1, -1,  1,  1,  1,  1,  1,  1,  1,  1},
    {16, -4, -4, -4, -4, -4, -4,  1,  1,  1,  1,  1,  1,  1,  1},
    { 0,  1, -1,  0,  0,  0,  0,  1, -1,  1, -1,  1, -1, -1,  1},
    { 0, -4,  4,  0,  0,  0,  0,  1, -1,  1, -1,  1, -1, -1,  1},
    { 0,  0,  0,  1, -1,  0,  0,  1, -1,  1, -1, -1,  1,  1, -1},
    { 0,  0,  0, -4,  4,  0,  0,  1, -1,  1, -1, -1,  1,  1, -1},
    { 0,  0,  0,  0,  0,  1, -1,  1, -1, -1,  1,  1, -1,  1, -1},
    { 0,  0,  0,  0,  0, -4,  4,  1, -1, -1,  1,  1, -1,  1, -1},
    { 0,  2,  2, -1, -1, -1, -1,  0,  0,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  1,  1, -1, -1,  0,  0,  0,  0,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  1,  1,  1,  1, -1, -1, -1, -1},
    { 0,  0,  0,  0,  0,  0,  0,  1,  1, -1, -1, -1, -1,  1,  1},
    { 0,  0,  0,  0,  0,  0,  0,  1,  1, -1, -1,  1,  1, -1, -1},
    { 0,  0,  0,  0,  0,  0,  0,  1, -1, -1,  1, -1,  1, -1,  1},
};
constexpr int kM_d3q19[19][19] = {
    { 1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1},
    {-30, -11, -11, -11, -11, -11, -11,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8},
    {12, -4, -4, -4, -4, -4, -4,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1,  1},
    { 0,  1, -1,  0,  0,  0,  0,  1, -1,  1, -1,  0,  0,  1, -1,  1, -1,  0,  0},
    { 0, -4,  4,  0,  0,  0,  0,  1, -1,  1, -1,  0,  0,  1, -1,  1, -1,  0,  0},
    { 0,  0,  0,  1, -1,  0,  0,  1, -1,  0,  0,  1, -1, -1,  1,  0,  0,  1, -1},
    { 0,  0,  0, -4,  4,  0,  0,  1, -1,  0,  0,  1, -1, -1,  1,  0,  0,  1, -1},
    { 0,  0,  0,  0,  0,  1, -1,  0,  0,  1, -1,  1, -1,  0,  0, -1,  1, -1,  1},
    { 0,  0,  0,  0,  0, -4,  4,  0,  0,  1, -1,  1, -1,  0,  0, -1,  1, -1,  1},
    { 0,  2,  2, -1, -1, -1, -1,  1,  1,  1,  1, -2, -2,  1,  1,  1,  1, -2, -2},
    { 0, -4, -4,  2,  2,  2,  2,  1,  1,  1,  1, -2, -2,  1,  1,  1,  1, -2, -2},
    { 0,  0,  0,  1,  1, -1, -1,  1,  1, -1, -1,  0,  0,  1,  1, -1, -1,  0,  0},
    { 0,  0,  0, -2, -2,  2,  2,  1,  1, -1, -1,  0,  0,  1,  1, -1, -1,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  1,  1,  0,  0,  0,  0, -1, -1,  0,  0,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  1,  0,  0,  0,  0, -1, -1},
    { 0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  1,  0,  0,  0,  0, -1, -1,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0,  1, -1, -1,  1,  0,  0,  1, -1, -1,  1,  0,  0},
    { 0,  0,  0,  0,  0,  0,  0, -1,  1,  0,  0,  1, -1,  1, -1,  0,  0,  1, -1},
    { 0,  0,  0,  0,  0,  0,  0,  0,  0,  1, -1, -1,  1,  0,  0, -1,  1,  1, -1},
};

inline const std::vector<double>& stated_diagonal(const std::string& lat) {
    static const std::vector<double> d2q9 = {9, 36, 36, 6, 12, 6, 12, 4, 4};
    static const std::vector<double> d3q15 = {15, 18, 360, 10, 40, 10, 40, 10, 40, 12, 4, 8, 8, 8, 8};
    static const std::vector<double> d3q19 = {19, 2394, 252, 10, 40, 10, 40, 10, 40, 36, 72, 12, 24, 4, 4, 4, 8, 8, 8};
    return lat == "d2q9" ? d2q9 : lat == "d3q15" ? d3q15 : d3q19;
}

inline std::string kinds(const std::string& lat) {
    if (lat == "d2q9") return "ceEcqcqss";
    if (lat == "d3q15") return "ceEcqcqcqsssssm";
    return "ceEcqcqcqspspsssmmm";
}

inline std::size_t q_of(const std::string& lat) { return lat == "d2q9" ? 9 : lat == "d3q15" ? 15 : 19; }

inline std::vector<int> matrix(const std::string& lat) {
    const std::size_t q = q_of(lat);
    std::vector<int> m(q * q);
    for (std::size_t j = 0; j < q; ++j)
        for (std::size_t i = 0; i < q; ++i) m[j * q + i] = lat == "d2q9" ? kM_d2q9[j][i] : lat == "d3q15" ? kM_d3q15[j][i] : kM_d3q19[j][i];
    return m;
}

enum class Preset { trt, unity, kr_d3q19_shearwave, kr_d3q15_cavity };

inline double omega_minus(double omega, double lambda) { return 1.0 / (lambda / (1.0 / omega - 0.5) + 0.5); }

inline std::vector<double> rates(const std::string& lat, Preset preset, double omega, double lambda = 3.0 / 16.0, std::optional<double> nu_bulk = std::nullopt,
                                 std::optional<double> nu_bulk_ratio = std::nullopt) {
    const double om = omega_minus(omega, lambda);
    const std::string k = kinds(lat);
    std::vector<double> s;
    for (const char c : k) {
        double r = 0.0;
        switch (c) {
            case 'c': r = 0.0; break;
            case 's': r = omega; break;
            case 'e': r = preset == Preset::kr_d3q19_shearwave ? 1.19 : preset == Preset::kr_d3q15_cavity ? 1.6 : omega; break;
            case 'E': r = preset == Preset::trt ? omega : preset == Preset::unity ? 1.0 : preset == Preset::kr_d3q19_shearwave ? 1.4 : 1.2; break;
            case 'q': r = preset == Preset::trt ? om : preset == Preset::unity ? 1.0 : preset == Preset::kr_d3q19_shearwave ? 1.2 : 1.6; break;
            case 'p': r = preset == Preset::trt ? omega : preset == Preset::unity ? 1.0 : 1.4; break;
            case 'm': r = preset == Preset::trt ? om : preset == Preset::unity ? 1.0 : preset == Preset::kr_d3q19_shearwave ? 1.98 : 1.2; break;
            default: break;
        }
        s.push_back(r);
    }
    if (nu_bulk || nu_bulk_ratio) {
        const double nu = (1.0 / omega - 0.5) / 3.0;
        const double nb = nu_bulk ? *nu_bulk : *nu_bulk_ratio * nu;
        s[1] = lat == "d2q9" ? 1.0 / (0.5 + 3.0 * nb + nu) : 1.0 / (0.5 + 4.5 * nb);
    }
    return s;
}

inline std::vector<double> collision_matrix(const std::string& lat, const std::vector<double>& s) {
    const std::size_t q = q_of(lat);
    const std::vector<int> m = matrix(lat);
    std::vector<double> Q(q * q, 0.0);
    for (std::size_t j = 0; j < q; ++j) {
        double n = 0.0;
        for (std::size_t i = 0; i < q; ++i) n += static_cast<double>(m[j * q + i]) * m[j * q + i];
        for (std::size_t a = 0; a < q; ++a)
            for (std::size_t b = 0; b < q; ++b) Q[a * q + b] += m[j * q + a] * (s[j] / n) * m[j * q + b];
    }
    return Q;
}

inline double bulk_ratio(const std::string& lat, double e, double omega) {
    const double nu = (1.0 / omega - 0.5) / 3.0;
    return lat == "d2q9" ? ((1.0 / e - 0.5) / 3.0 - nu / 3.0) / nu : (2.0 / 9.0) * (1.0 / e - 0.5) / nu;
}

}
