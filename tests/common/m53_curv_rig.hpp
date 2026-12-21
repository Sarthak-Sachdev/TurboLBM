#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "m52_plic_rig.hpp"
#include "model/free_surface/plic.hpp"
#include "npz.hpp"

namespace turbolbm::test::m53 {

using turbolbm::model::fs::plic_d0_analytic;
using turbolbm::model::fs::plic_volume;
using Vec3 = std::array<double, 3>;

inline int sdx(int i) { return i % 3 - 1; }
inline int sdy(int i) { return (i / 3) % 3 - 1; }
inline int sdz(int i) { return i / 9 - 1; }
inline int stencil_index(int dx, int dy, int dz) { return (dx + 1) + 3 * (dy + 1) + 9 * (dz + 1); }
inline double py_weight(int i) {
    const int n2 = sdx(i) * sdx(i) + sdy(i) * sdy(i) + sdz(i) * sdz(i);
    return n2 == 1 ? 4.0 : (n2 == 2 ? 2.0 : (n2 == 3 ? 1.0 : 0.0));
}
constexpr std::uint32_t kCentreBit = 1u << 13;
constexpr std::uint32_t kAllCand = ((1u << 27) - 1u) & ~kCentreBit;

struct SphereLimit {
    int R;
    double E_pct, bias_pct;
};
constexpr SphereLimit kSphereLimits[2] = {{8, 6.4, 1.8}, {16, 8.3, 1.4}};
constexpr double kPlaneMaxMean = 0.017;
constexpr double kPlaneSymmetricMaxMean = 1e-6;
constexpr double kClampBound = 1.0;

constexpr double kHostVsOracle = 1e-9;
constexpr double kDevMedian = 4.4e-7;
constexpr double kDevMean = 3.4e-7;
constexpr double kDevMax = 1.6e-6;
constexpr double kDevGuard = 2.1e-6;
constexpr double kDevCollinear = 2.5e-6;
constexpr double kDevPlaneMean = 5e-8;
constexpr double kOraclePlaneMean = 1.8e-6;
constexpr double kDevEpct = 0.04;
constexpr double kDevMeanKR = 1.6e-4;
constexpr double kSymHost = 1e-12;
constexpr double kSymDevice = 1.9e-6;
constexpr double kSumRel = 1e-12;
constexpr double kAbsDevRel = 1e-6;
constexpr double kCylE_pct[2] = {14.0, 18.0};
constexpr double kCylBias_pct[2] = {3.4, 2.4};

struct HostKappa {
    double kappa = 0.0;
    bool no_normal = false;
    bool frame_switched = false;
    int n_cand = 0;
    int used = 0;
    double cond_scaled = 0.0;
    Vec3 n{0, 0, 0};
};

inline HostKappa kappa_host(const double* phi, std::uint32_t cand, bool clamp = true) {
    HostKappa out;
    Vec3 g{0, 0, 0};
    for (int i = 0; i < 27; ++i) {
        if (i == 13) continue;
        const double w = py_weight(i) * phi[i];
        g[0] += w * sdx(i);
        g[1] += w * sdy(i);
        g[2] += w * sdz(i);
    }
    const double gg = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    if (!(gg > 0x1p-20)) {
        out.no_normal = true;
        return out;
    }
    const double inv = 1.0 / std::sqrt(gg);
    out.n = {-g[0] * inv, -g[1] * inv, -g[2] * inv};
    const Vec3& n = out.n;
    auto cross = [](const Vec3& a, const Vec3& b) { return Vec3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; };
    Vec3 r{0.56270900, 0.32704452, 0.75921047};
    Vec3 c = cross(n, r);
    if (!(c[0] * c[0] + c[1] * c[1] + c[2] * c[2] > 0x1p-10)) {
        out.frame_switched = true;
        c = cross(n, Vec3{0.0, 1.0, 0.0});
    }
    const double cn = 1.0 / std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    const Vec3 by{c[0] * cn, c[1] * cn, c[2] * cn};
    const Vec3 bx = cross(by, n);
    const double d00 = plic_d0_analytic(phi[13], n);
    double M[5][5] = {}, b[5] = {};
    for (int i = 0; i < 27; ++i) {
        if (i == 13 || !((cand >> i) & 1u) || !(phi[i] > 0.0 && phi[i] < 1.0)) continue;
        ++out.n_cand;
        const double ex = sdx(i), ey = sdy(i), ez = sdz(i);
        const double x = ex * bx[0] + ey * bx[1] + ez * bx[2];
        const double y = ex * by[0] + ey * by[1] + ez * by[2];
        const double z = ex * n[0] + ey * n[1] + ez * n[2] + plic_d0_analytic(phi[i], n) - d00;
        const double q[5] = {x * x, y * y, x * y, x, y};
        for (int k = 0; k < 5; ++k) {
            for (int l = 0; l < 5; ++l) M[k][l] += q[k] * q[l];
            b[k] += z * q[k];
        }
    }
    if (out.n_cand < 6) return out;
    double A[5][5], yv[5];
    for (int k = 0; k < 5; ++k) {
        yv[k] = b[k];
        for (int l = 0; l < 5; ++l) A[k][l] = M[k][l];
    }
    int used = 5;
    for (int k = 0; k < 5; ++k) {
        const double piv = A[k][k];
        if (!std::isfinite(piv) || !(piv > 1e-3 * M[k][k])) {
            used = k;
            break;
        }
        for (int rr = k + 1; rr < 5; ++rr) {
            const double f = A[rr][k] / piv;
            for (int l = k; l < 5; ++l) A[rr][l] -= f * A[k][l];
            yv[rr] -= f * yv[k];
        }
    }
    out.used = used;
    if (used == 0) return out;
    {
        double B[5][5];
        for (int k = 0; k < used; ++k)
            for (int l = 0; l < used; ++l) B[k][l] = M[k][l] / std::sqrt(M[k][k] * M[l][l]);
        for (int sweep = 0; sweep < 60; ++sweep) {
            double off = 0.0;
            for (int k = 0; k < used; ++k)
                for (int l = k + 1; l < used; ++l) off += B[k][l] * B[k][l];
            if (off < 1e-30) break;
            for (int k = 0; k < used; ++k)
                for (int l = k + 1; l < used; ++l) {
                    if (B[k][l] == 0.0) continue;
                    const double th = (B[l][l] - B[k][k]) / (2.0 * B[k][l]);
                    const double t = (th >= 0.0 ? 1.0 : -1.0) / (std::abs(th) + std::sqrt(th * th + 1.0));
                    const double cs = 1.0 / std::sqrt(t * t + 1.0), sn = t * cs;
                    for (int m = 0; m < used; ++m) {
                        const double a = B[m][k], b2 = B[m][l];
                        B[m][k] = cs * a - sn * b2;
                        B[m][l] = sn * a + cs * b2;
                    }
                    for (int m = 0; m < used; ++m) {
                        const double a = B[k][m], b2 = B[l][m];
                        B[k][m] = cs * a - sn * b2;
                        B[l][m] = sn * a + cs * b2;
                    }
                }
        }
        double lo = B[0][0], hi = B[0][0];
        for (int k = 1; k < used; ++k) {
            lo = std::min(lo, B[k][k]);
            hi = std::max(hi, B[k][k]);
        }
        out.cond_scaled = lo > 0.0 ? hi / lo : 1e300;
    }
    double xs[5] = {0, 0, 0, 0, 0};
    for (int rr = used - 1; rr >= 0; --rr) {
        double s = yv[rr];
        for (int l = rr + 1; l < used; ++l) s -= A[rr][l] * xs[l];
        xs[rr] = s / A[rr][rr];
    }
    const double Aa = xs[0], Bb = xs[1], Cc = xs[2], Hh = xs[3], Ii = xs[4];
    const double den = std::sqrt(Hh * Hh + Ii * Ii + 1.0);
    double kap = (Aa * (Ii * Ii + 1.0) + Bb * (Hh * Hh + 1.0) - Cc * Hh * Ii) / (den * den * den);
    if (clamp) kap = std::min(std::max(kap, -kClampBound), kClampBound);
    out.kappa = kap;
    return out;
}

constexpr double kDevCondFactor = 1.7;

struct CondGate {
    std::size_t n = 0, flagged = 0, first_flagged = 0;
    double mean_err = 0.0, max_err = 0.0, max_ratio = 0.0;
};
inline CondGate cond_gate(const std::vector<float>& dev, const std::vector<double>& ref, const std::vector<double>& cond) {
    CondGate g;
    g.n = dev.size();
    double s = 0.0;
    for (std::size_t i = 0; i < dev.size(); ++i) {
        const double e = std::abs(static_cast<double>(dev[i]) - ref[i]);
        const double unit = 0x1p-24 * cond[i];
        s += e;
        g.max_err = std::max(g.max_err, e);
        if (unit > 0.0) g.max_ratio = std::max(g.max_ratio, e / unit);
        if (!(e <= kDevCondFactor * unit)) {
            if (g.flagged == 0) g.first_flagged = i;
            ++g.flagged;
        }
    }
    g.mean_err = dev.empty() ? 0.0 : s / static_cast<double>(dev.size());
    return g;
}

inline HostKappa kappa_host(const float* phi, std::uint32_t cand) {
    double p[27];
    for (int i = 0; i < 27; ++i) p[i] = static_cast<double>(phi[i]);
    return kappa_host(p, cand);
}

using Dims3 = std::array<int, 3>;
inline std::size_t lin(const Dims3& d, int x, int y, int z) { return static_cast<std::size_t>(x) + static_cast<std::size_t>(d[0]) * (static_cast<std::size_t>(y) + static_cast<std::size_t>(d[1]) * static_cast<std::size_t>(z)); }
inline Dims3 unlin(const Dims3& d, std::size_t n) {
    const std::size_t sx = static_cast<std::size_t>(d[0]), sy = static_cast<std::size_t>(d[1]);
    return {static_cast<int>(n % sx), static_cast<int>((n / sx) % sy), static_cast<int>(n / (sx * sy))};
}

inline std::uint32_t gather27(const std::vector<double>& f, const Dims3& d, int x, int y, int z, double* out, const std::vector<std::uint8_t>* wall = nullptr) {
    const double c = f[lin(d, x, y, z)];
    std::uint32_t cand = kAllCand;
    for (int i = 0; i < 27; ++i) {
        const std::size_t n = lin(d, x + sdx(i), y + sdy(i), z + sdz(i));
        if (wall != nullptr && (*wall)[n] != 0 && i != 13) {
            out[i] = c;
            cand &= ~(1u << i);
        } else {
            out[i] = f[n];
        }
    }
    out[13] = c;
    return cand;
}

inline void transform_stencil(const double* in, std::uint32_t cand_in, int perm, int flips, double* out, std::uint32_t& cand_out) {
    static const int P[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    cand_out = 0;
    for (int i = 0; i < 27; ++i) {
        const int e[3] = {sdx(i), sdy(i), sdz(i)};
        int t[3];
        for (int a = 0; a < 3; ++a) t[a] = (((flips >> a) & 1) != 0 ? -1 : 1) * e[P[perm][a]];
        const int j = stencil_index(t[0], t[1], t[2]);
        out[j] = in[i];
        if ((cand_in >> i) & 1u) cand_out |= 1u << j;
    }
}

inline std::vector<std::size_t> interface_cells(const std::vector<double>& f, const Dims3& d, const std::vector<std::uint8_t>* wall = nullptr) {
    std::vector<std::size_t> out;
    for (int z = 1; z + 1 < d[2]; ++z)
        for (int y = 1; y + 1 < d[1]; ++y)
            for (int x = 1; x + 1 < d[0]; ++x) {
                const std::size_t n = lin(d, x, y, z);
                if (wall != nullptr && (*wall)[n] != 0) continue;
                if (f[n] > 0.0 && f[n] < 1.0) out.push_back(n);
            }
    return out;
}

inline Vec3 sphere_centre(int R) {
    const double L = 2.0 * R + 8.0;
    return {L / 2 + 0.31, L / 2 + 0.17, L / 2 - 0.23};
}
inline std::vector<double> sphere_fill(int R, const Vec3& centre, int L) {
    std::vector<double> phi(static_cast<std::size_t>(L) * L * L);
    const Dims3 d{L, L, L};
    for (int z = 0; z < L; ++z)
        for (int y = 0; y < L; ++y)
            for (int x = 0; x < L; ++x) {
                const Vec3 rel{x - centre[0], y - centre[1], z - centre[2]};
                const double r = std::sqrt(rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]);
                double v;
                if (r < R - 1.0) {
                    v = 1.0;
                } else if (r > R + 1.0) {
                    v = 0.0;
                } else {
                    const double rr = std::max(r, 1e-12);
                    v = plic_volume(R - r, {rel[0] / rr, rel[1] / rr, rel[2] / rr});
                }
                phi[lin(d, x, y, z)] = v;
            }
    return phi;
}
inline std::vector<double> sphere_fill_symmetric(int R, int c, int L) {
    std::vector<double> phi(static_cast<std::size_t>(L) * L * L);
    const Dims3 d{L, L, L};
    for (int z = 0; z < L; ++z)
        for (int y = 0; y < L; ++y)
            for (int x = 0; x < L; ++x) {
                std::array<double, 3> a{std::abs(static_cast<double>(x - c)), std::abs(static_cast<double>(y - c)), std::abs(static_cast<double>(z - c))};
                std::sort(a.begin(), a.end(), [](double p, double q) { return p > q; });
                const double r = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
                double v;
                if (r < R - 1.0) {
                    v = 1.0;
                } else if (r > R + 1.0) {
                    v = 0.0;
                } else {
                    const double rr = std::max(r, 1e-12);
                    v = plic_volume(R - r, {a[0] / rr, a[1] / rr, a[2] / rr});
                }
                phi[lin(d, x, y, z)] = v;
            }
    return phi;
}
inline Dims3 symmetry_image(int op, int c, const Dims3& p) {
    switch (op) {
        case 0: return {2 * c - p[0], p[1], p[2]};
        case 1: return {p[0], 2 * c - p[1], p[2]};
        case 2: return {p[0], p[1], 2 * c - p[2]};
        case 3: return {p[1], p[0], p[2]};
        case 4: return {p[0], p[2], p[1]};
        default: return {p[2], p[1], p[0]};
    }
}

inline double disc_square_area(double a0, double a1, double b0, double b1, double R) {
    const double lo = std::max(a0, -R), hi = std::min(a1, R);
    if (lo >= hi) return 0.0;
    std::vector<double> pts{lo, hi};
    for (const double b : {b0, b1})
        if (std::abs(b) <= R) {
            const double s = std::sqrt(R * R - b * b);
            pts.push_back(s);
            pts.push_back(-s);
        }
    std::sort(pts.begin(), pts.end());
    auto F = [R](double x) { return 0.5 * (x * std::sqrt(std::max(R * R - x * x, 0.0)) + R * R * std::asin(std::max(-1.0, std::min(1.0, x / R)))); };
    double tot = 0.0;
    for (std::size_t k = 0; k + 1 < pts.size(); ++k) {
        const double p = pts[k], q = pts[k + 1];
        if (p < lo || q > hi || q - p <= 0.0) continue;
        const double m = 0.5 * (p + q);
        const double h = std::sqrt(std::max(R * R - m * m, 0.0));
        if (std::min(b1, h) <= std::max(b0, -h)) continue;
        const double iu = b1 <= h ? b1 * (q - p) : F(q) - F(p);
        const double il = b0 >= -h ? b0 * (q - p) : -(F(q) - F(p));
        tot += iu - il;
    }
    return tot;
}
inline std::vector<double> cylinder_fill(int R, int L, int Lz) {
    std::vector<double> phi(static_cast<std::size_t>(L) * L * Lz);
    const Dims3 d{L, L, Lz};
    const double cx = L / 2.0 + 0.31, cy = L / 2.0 + 0.17;
    for (int y = 0; y < L; ++y)
        for (int x = 0; x < L; ++x) {
            const double rx = x - cx, ry = y - cy, r = std::hypot(rx, ry);
            double v;
            if (r < R - 1.0) {
                v = 1.0;
            } else if (r > R + 1.0) {
                v = 0.0;
            } else {
                v = std::min(std::max(disc_square_area(rx - 0.5, rx + 0.5, ry - 0.5, ry + 0.5, R), 0.0), 1.0);
            }
            for (int z = 0; z < Lz; ++z) phi[lin(d, x, y, z)] = v;
        }
    return phi;
}
inline std::vector<double> plane_fill(double theta_deg, double delta) {
    constexpr int L = 32;
    const double t = theta_deg * std::numbers::pi / 180.0;
    const Vec3 n{0.0, -std::sin(t), std::cos(t)};
    const double S = std::abs(n[0]) + std::abs(n[1]) + std::abs(n[2]);
    const double base = 15.5 * (n[0] + n[1] + n[2]);
    std::vector<double> phi(static_cast<std::size_t>(L) * L * L);
    const Dims3 d{L, L, L};
    for (int z = 0; z < L; ++z)
        for (int y = 0; y < L; ++y)
            for (int x = 0; x < L; ++x) {
                const double d0 = base + delta - (n[0] * x + n[1] * y + n[2] * z);
                phi[lin(d, x, y, z)] = d0 >= 0.5 * S ? 1.0 : (std::abs(d0) < 0.5 * S ? plic_volume(d0, n) : 0.0);
            }
    return phi;
}

struct SphereStats {
    double E = 0.0, mean = 0.0;
    std::size_t n = 0;
    double bias() const { return std::abs(mean - 1.0); }
};
inline SphereStats sphere_stats(const std::vector<double>& kappa, double R_eff, double sgn) {
    SphereStats s;
    s.n = kappa.size();
    for (const double k : kappa) {
        const double v = sgn * k * R_eff;
        s.E += std::abs(v - 1.0);
        s.mean += v;
    }
    if (s.n != 0) {
        s.E /= static_cast<double>(s.n);
        s.mean /= static_cast<double>(s.n);
    }
    return s;
}

inline double compensated_sum(const std::vector<double>& v) {
    double s = 0.0, c = 0.0;
    for (const double x : v) {
        const double t = s + x;
        c += std::abs(s) >= std::abs(x) ? (s - t) + x : (x - t) + s;
        s = t;
    }
    return s + c;
}

struct DevDiff {
    double median = 0.0, mean = 0.0, max = 0.0;
    std::size_t n = 0, nonfinite = 0;
};
inline DevDiff dev_diff(const std::vector<float>& dev, const std::vector<double>& host) {
    DevDiff r;
    std::vector<double> d;
    d.reserve(dev.size());
    for (std::size_t i = 0; i < dev.size(); ++i) {
        if (!std::isfinite(dev[i])) {
            ++r.nonfinite;
            continue;
        }
        d.push_back(std::abs(static_cast<double>(dev[i]) - host[i]));
    }
    r.n = dev.size();
    if (d.empty()) return r;
    double s = 0.0;
    for (const double v : d) {
        s += v;
        r.max = std::max(r.max, v);
    }
    r.mean = s / static_cast<double>(d.size());
    std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2), d.end());
    r.median = d[d.size() / 2];
    return r;
}

inline std::string oracle_path() { return std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/m5_3_curv.npz"; }
inline std::string clh_path() { return std::string(TURBOLBM_SOURCE_DIR) + "/modules/free_surface/fs_curv.clh"; }
inline std::string plic_clh_path() { return std::string(TURBOLBM_SOURCE_DIR) + "/modules/free_surface/fs_plic.clh"; }

class Oracle {
public:
    Oracle() : z_(oracle_path()) {}
    std::vector<double> d(const char* name) const { return turbolbm::test::m52::doubles(z_, name); }
    std::vector<float> f(const char* name) const { return z_.at(name).as<float>(); }
    std::vector<std::int32_t> i(const char* name) const { return z_.at(name).as<std::int32_t>(); }

private:
    turbolbm::test::Npz z_;
};
inline const Oracle& oracle() {
    static const Oracle o;
    return o;
}

inline std::vector<std::size_t> oracle_order(const std::vector<std::int32_t>& idx) {
    std::vector<std::size_t> o(idx.size());
    for (std::size_t i = 0; i < o.size(); ++i) o[i] = i;
    std::sort(o.begin(), o.end(), [&](std::size_t p, std::size_t q) { return idx[p] < idx[q]; });
    return o;
}

inline int sphere_slot(int R) { return R == 4 ? 0 : (R == 8 ? 1 : (R == 16 ? 2 : 3)); }

inline void write_csv(const std::string& test, const std::string& file, const std::string& header, const std::vector<std::string>& rows) {
    try {
        const std::filesystem::path dir = std::filesystem::path("test-output") / test;
        std::filesystem::create_directories(dir);
        std::ofstream out(dir / file);
        out << header << '\n';
        for (const auto& r : rows) out << r << '\n';
    } catch (...) {
    }
}
inline std::string row(std::initializer_list<double> v) {
    std::ostringstream o;
    o << std::setprecision(9);
    bool first = true;
    for (const double x : v) {
        o << (first ? "" : ",") << x;
        first = false;
    }
    return o.str();
}

}
