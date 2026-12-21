#include "model/collision_reg/reg_ref.hpp"

#include <cstddef>
#include <string>

#include "base/error.hpp"

namespace turbolbm::model::reg {

namespace {

constexpr int kPa[6] = {0, 1, 2, 0, 0, 1};
constexpr int kPb[6] = {0, 1, 2, 1, 2, 2};

struct Triple {
    int a, b, g;
};
constexpr Triple kP[3] = {{0, 0, 1}, {0, 2, 2}, {1, 1, 2}};
constexpr Triple kQ[3] = {{1, 2, 2}, {0, 1, 1}, {0, 0, 2}};

template <class T>
struct Consts {
    static constexpr T cs2 = T(1) / T(3);
    static constexpr T inv_cs2 = T(3);
    static constexpr T inv_2cs4 = T(4.5);
    static constexpr T inv_2cs6 = T(13.5);
    static constexpr T inv_6cs6 = T(4.5);
    static constexpr T m2cs2 = sizeof(T) == sizeof(float) ? T(-0.6666667) : T(-2) / T(3);
};

template <class T>
T h3(const T c[3], int a, int b, int g) {
    const T cs2 = Consts<T>::cs2;
    return c[a] * c[b] * c[g] - cs2 * (c[a] * T(b == g ? 1 : 0) + c[b] * T(a == g ? 1 : 0) + c[g] * T(a == b ? 1 : 0));
}

void require_lattice(const Lattice& lat) {
    if (lat.q != 19 && lat.q != 9)
        throw turbolbm::Error(turbolbm::ErrorKind::Configuration, "REG-13: the regularised collision has third-order terms for D3Q19 and D2Q9 only (lattice " + std::string(lat.name) + ")");
}

template <class T>
void third_t(const Lattice& lat, const T a2[6], const T u[3], T* out) {
    const auto a3 = [&](int a, int b, int g) {
        const auto s = [&](int i, int j) { return a2[i == j ? i : (i + j == 1 ? 3 : (i + j == 2 ? 4 : 5))]; };
        return u[a] * s(b, g) + u[b] * s(g, a) + u[g] * s(a, b);
    };
    if (lat.q == 19) {
        for (int p = 0; p < 3; ++p) {
            const T ap = a3(kP[p].a, kP[p].b, kP[p].g), aq = a3(kQ[p].a, kQ[p].b, kQ[p].g);
            out[2 * p] = (ap + aq) * Consts<T>::inv_2cs6;
            out[2 * p + 1] = (ap - aq) * Consts<T>::inv_6cs6;
        }
    } else {
        out[0] = a3(0, 0, 1) * Consts<T>::inv_2cs6;
        out[1] = a3(0, 1, 1) * Consts<T>::inv_2cs6;
    }
}

template <class T>
T feq_sh(T w, T rho, const T u[3], const T c[3]) {
    const T B = T(3) * (c[0] * u[0] + c[1] * u[1] + c[2] * u[2]);
    const T C = T(-3) * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    const T A = w * rho;
    const T D = w * (rho - T(1));
    return A * (T(0.5) * (B * B + C) + B) + D;
}

template <class T>
std::vector<T> collide_t(const Lattice& lat, const std::vector<T>& pop, const State& st, T omega, const T* s_fd, T sigma) {
    require_lattice(lat);
    const std::size_t q = static_cast<std::size_t>(lat.q);
    const T rho = static_cast<T>(st.rho);
    const T u[3] = {static_cast<T>(st.u[0]), static_cast<T>(st.u[1]), static_cast<T>(st.u[2])};
    const T F[3] = {static_cast<T>(st.force[0]), static_cast<T>(st.force[1]), static_cast<T>(st.force[2])};
    const bool forcing = st.forcing;
    const auto cdir = [&](std::size_t i, T c[3]) {
        for (std::size_t a = 0; a < 3; ++a) c[a] = static_cast<T>(lat.c[i][a]);
    };

    std::vector<T> feq(q), d(q);
    T a1[3] = {T(0), T(0), T(0)}, pt[6] = {T(0), T(0), T(0), T(0), T(0), T(0)};
    for (std::size_t i = 0; i < q; ++i) {
        T c[3];
        cdir(i, c);
        feq[i] = feq_sh<T>(static_cast<T>(lat.w[i]), rho, u, c);
        d[i] = pop[i] - feq[i];
        for (int a = 0; a < 3; ++a) a1[a] += c[a] * d[i];
        for (int m = 0; m < 6; ++m) pt[m] += (c[kPa[m]] * c[kPb[m]]) * d[i];
    }
    T fu[6] = {T(0), T(0), T(0), T(0), T(0), T(0)};
    if (forcing)
        for (int m = 0; m < 6; ++m) {
            fu[m] = kPa[m] == kPb[m] ? F[kPa[m]] * u[kPa[m]] : T(0.5) * (F[kPa[m]] * u[kPb[m]] + u[kPa[m]] * F[kPb[m]]);
            pt[m] = pt[m] + fu[m];
        }
    T a2[6], b2[6];
    const T tau = T(1) / omega;
    for (int m = 0; m < 6; ++m) {
        a2[m] = s_fd ? sigma * pt[m] + (T(1) - sigma) * (Consts<T>::m2cs2 * rho * tau * s_fd[m]) : pt[m];
        b2[m] = forcing ? a2[m] - fu[m] : a2[m];
    }
    T a3[6] = {T(0), T(0), T(0), T(0), T(0), T(0)};
    third_t<T>(lat, a2, u, a3);

    const T keep = T(1) - T(0.5) * omega;
    const T relax = T(1) - omega;
    std::vector<T> out(q);
    for (std::size_t i = 0; i < q; ++i) {
        T c[3];
        cdir(i, c);
        const T w = static_cast<T>(lat.w[i]);
        T br = T(0);
        if (forcing) br = (c[0] * a1[0] + c[1] * a1[1] + c[2] * a1[2]) * Consts<T>::inv_cs2;
        T h2 = T(0);
        for (int m = 0; m < 3; ++m) h2 += (c[m] * c[m] - Consts<T>::cs2) * b2[m];
        for (int m = 3; m < 6; ++m) h2 += T(2) * (c[kPa[m]] * c[kPb[m]]) * b2[m];
        br += h2 * Consts<T>::inv_2cs4;
        if (lat.q == 19) {
            for (int p = 0; p < 3; ++p) {
                const T hp = h3<T>(c, kP[p].a, kP[p].b, kP[p].g), hq = h3<T>(c, kQ[p].a, kQ[p].b, kQ[p].g);
                br += (hp + hq) * a3[2 * p] + (hp - hq) * a3[2 * p + 1];
            }
        } else {
            br += h3<T>(c, 0, 0, 1) * a3[0] + h3<T>(c, 0, 1, 1) * a3[1];
        }
        T v = feq[i] + relax * (w * br);
        if (forcing) {
            const T cF = c[0] * F[0] + c[1] * F[1] + c[2] * F[2];
            const T uF = u[0] * F[0] + u[1] * F[1] + u[2] * F[2];
            const T cu = c[0] * u[0] + c[1] * u[1] + c[2] * u[2];
            const T source = w * (T(3) * (cF - uF) + T(9) * cu * cF);
            v = v + keep * source;
        }
        out[i] = v;
    }
    return out;
}

}

void moments(const Lattice& lat, const std::vector<double>& pop, const std::vector<double>& feq, const State& s, Vec3& a1, Sym6& pi_t) {
    a1 = {0.0, 0.0, 0.0};
    pi_t = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < static_cast<std::size_t>(lat.q); ++i) {
        const double d = pop[i] - feq[i];
        double c[3];
        for (std::size_t a = 0; a < 3; ++a) c[a] = static_cast<double>(lat.c[i][a]);
        for (std::size_t a = 0; a < 3; ++a) a1[a] += c[a] * d;
        for (std::size_t m = 0; m < 6; ++m) pi_t[m] += (c[static_cast<std::size_t>(kPa[m])] * c[static_cast<std::size_t>(kPb[m])]) * d;
    }
    if (s.forcing)
        for (std::size_t m = 0; m < 6; ++m) {
            const std::size_t a = static_cast<std::size_t>(kPa[m]), b = static_cast<std::size_t>(kPb[m]);
            pi_t[m] += a == b ? s.force[a] * s.u[a] : 0.5 * (s.force[a] * s.u[b] + s.u[a] * s.force[b]);
        }
}

Sym6 mix(const Sym6& pi_t, const Sym6& s_fd, double sigma, double rho, double omega) {
    const double tau = 1.0 / omega;
    Sym6 a2{};
    for (std::size_t m = 0; m < 6; ++m) a2[m] = sigma * pi_t[m] + (1.0 - sigma) * (-2.0 * rho * (1.0 / 3.0) * tau * s_fd[m]);
    return a2;
}

std::vector<double> third(const Lattice& lat, const Sym6& a2, const Vec3& u) {
    require_lattice(lat);
    double out[6] = {0, 0, 0, 0, 0, 0};
    third_t<double>(lat, a2.data(), u.data(), out);
    return std::vector<double>(out, out + (lat.q == 19 ? 6 : 2));
}

std::vector<double> collide(const Lattice& lat, const std::vector<double>& pop, const State& s, double omega, const Sym6* s_fd, double sigma) {
    double sf[6] = {0, 0, 0, 0, 0, 0};
    if (s_fd)
        for (std::size_t m = 0; m < 6; ++m) sf[m] = (*s_fd)[m];
    return collide_t<double>(lat, pop, s, omega, s_fd ? sf : nullptr, sigma);
}

std::vector<float> collide_device(const Lattice& lat, const std::vector<float>& pop, const State& s, float omega, const float* s_fd, float sigma) {
    return collide_t<float>(lat, pop, s, omega, s_fd, sigma);
}

Sym6 strain(const double g[3][3]) {
    return {g[0][0], g[1][1], g[2][2], 0.5 * (g[0][1] + g[1][0]), 0.5 * (g[0][2] + g[2][0]), 0.5 * (g[1][2] + g[2][1])};
}

}
