#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "model/free_surface/plic.hpp"
#include "npz.hpp"

namespace turbolbm::test::m52 {

using Vec3 = std::array<double, 3>;

inline std::string oracle_path() { return std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/plic.npz"; }
inline std::string clh_path() { return std::string(TURBOLBM_SOURCE_DIR) + "/modules/free_surface/fs_plic.clh"; }

inline std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

inline std::vector<double> doubles(const Npz& z, const char* name) {
    const auto raw = z.at(name).as<std::int64_t>();
    std::vector<double> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) out[i] = std::bit_cast<double>(raw[i]);
    return out;
}

inline std::vector<Vec3> triples(const std::vector<double>& flat) {
    std::vector<Vec3> out(flat.size() / 3);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = {flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]};
    return out;
}

struct Fs36 {
    std::vector<Vec3> n;
    std::vector<double> V0, d0;
};
inline Fs36 load_fs36(const Npz& z) {
    Fs36 s;
    s.n = triples(doubles(z, "fs36_n_bits"));
    s.V0 = doubles(z, "fs36_V0_bits");
    s.d0 = doubles(z, "fs36_d0_bits");
    return s;
}

struct Fwd {
    std::vector<Vec3> n;
    std::vector<double> d0, V0;
};
inline Fwd load_fwd(const Npz& z, const char* prefix) {
    const std::string p = prefix;
    Fwd f;
    f.n = triples(doubles(z, (p + "_n_bits").c_str()));
    f.d0 = doubles(z, (p + "_d0_bits").c_str());
    f.V0 = doubles(z, (p + "_V0_bits").c_str());
    return f;
}

struct Tgt {
    std::vector<std::array<float, 3>> n;
    std::vector<float> V0;
    std::vector<std::int32_t> group, cas;
    std::vector<double> d0_ref;
};
inline Tgt load_tgt(const Npz& z) {
    Tgt t;
    const auto n = z.at("tgt_n").as<float>();
    t.V0 = z.at("tgt_V0").as<float>();
    t.group = z.at("tgt_group").as<std::int32_t>();
    t.cas = z.at("tgt_case").as<std::int32_t>();
    t.d0_ref = doubles(z, "tgt_d0_ref_bits");
    t.n.resize(n.size() / 3);
    for (std::size_t i = 0; i < t.n.size(); ++i) t.n[i] = {n[3 * i], n[3 * i + 1], n[3 * i + 2]};
    return t;
}

inline Vec3 as_double(const std::array<float, 3>& n) { return {static_cast<double>(n[0]), static_cast<double>(n[1]), static_cast<double>(n[2])}; }

inline Vec3 unit(Vec3 n) {
    const double r = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    return {n[0] / r, n[1] / r, n[2] / r};
}

inline double l1_norm(const Vec3& n) { return std::abs(n[0]) + std::abs(n[1]) + std::abs(n[2]); }

inline double volume_error(double d0, const Vec3& n, double V0) {
    if (!std::isfinite(d0)) return std::numeric_limits<double>::infinity();
    return std::abs(turbolbm::model::fs::plic_volume(d0, n) - V0);
}

enum class Variant { corrected, printed_eq26, no_guard };

inline double ref_f(double x, double y, double a, double b, double c) {
    const double r2 = x * x + y * y;
    return c - 2.0 * (a + b * std::cbrt(r2)) / std::pow(r2, 1.0 / 6.0) * std::sin(std::numbers::pi / 6.0 - std::atan2(y, x) / 3.0);
}
inline double ref_d3(double V, double n1, double n2, double n3) {
    const double x = 81.0 * n1 * n2 * (n1 + n2 - 2.0 * V * n3);
    const double y = std::sqrt(std::max(23328.0 * std::pow(n1 * n2, 3) - x * x, 0.0));
    return ref_f(x, y, std::cbrt(54.0) * n1 * n2, 1.0 / std::cbrt(432.0), n1 + n2);
}
inline double ref_d4(double V, double n1, double n2, double n3) {
    const double t = 9.0 * (n1 + n2 + n3) * (n1 + n2 + n3) - 18.0;
    const double x = std::max(324.0 * n1 * n2 * n3 * (1.0 - 2.0 * V), static_cast<double>(std::numeric_limits<float>::min()));
    const double y = std::sqrt(std::max(4.0 * t * t * t - x * x, 0.0));
    return ref_f(x, y, t / std::cbrt(864.0), 1.0 / std::cbrt(3456.0), 0.5 * (n1 + n2 + n3));
}
inline double ref_d_reduced(double V, double n1, double n2, double n3, Variant v) {
    if (v == Variant::no_guard) {
        const double d5 = V * n3 + 0.5 * (n1 + n2);
        if (std::min(n1 + n2, n3) <= d5 && d5 <= n3) return d5;
        const double d2 = 0.5 * n1 + std::sqrt(std::max(2.0 * V * n2 * n3 - n1 * n1 / 12.0, 0.0));
        if (n1 <= d2 && d2 <= n2) return d2;
        const double d1 = std::cbrt(6.0 * V * n1 * n2 * n3);
        if (d1 < n1) return d1;
        const double d3 = ref_d3(V, n1, n2, n3);
        return d3 <= n3 ? d3 : ref_d4(V, n1, n2, n3);
    }
    if (n1 + n2 <= 2.0 * V * n3) return V * n3 + 0.5 * (n1 + n2);
    const double lhs = 3.0 * n2 * ((v == Variant::printed_eq26 ? V : 2.0 * V) * n3 + n1 - n2);
    if (lhs <= n1 * n1 && n1 * n1 <= 6.0 * V * n2 * n3) return 0.5 * n1 + std::sqrt(std::max(2.0 * V * n2 * n3 - n1 * n1 / 12.0, 0.0));
    if (6.0 * V * n2 * n3 < n1 * n1) return std::cbrt(6.0 * V * n1 * n2 * n3);
    const double d3 = ref_d3(V, n1, n2, n3);
    return d3 <= n3 ? d3 : ref_d4(V, n1, n2, n3);
}
inline double ref_d0(double V0, const Vec3& n, Variant v) {
    std::array<double, 3> a{std::abs(n[0]), std::abs(n[1]), std::abs(n[2])};
    std::sort(a.begin(), a.end());
    const double S = a[0] + a[1] + a[2];
    const double V = 0.5 - std::abs(V0 - 0.5);
    const double d = ref_d_reduced(V, a[0], a[1], a[2], v);
    const double sgn = V0 > 0.5 ? 1.0 : (V0 < 0.5 ? -1.0 : 0.0);
    return sgn * (S / 2.0 - d);
}

}
