#include "model/collision_cum/cum_ref.hpp"

namespace turbolbm::model::cum {

namespace {

constexpr int kDir[27] = {20, 8, 22, 10, 2, 16, 24, 14, 25, 12, 4, 18, 6, 0, 5, 17, 3, 11, 26, 13, 23, 15, 1, 9, 21, 7, 19};

constexpr int at(int a, int b, int g) { return 9 * a + 3 * b + g; }

double ipow(double x, int n) { return n == 0 ? 1.0 : (n == 1 ? x : x * x); }

void bwd1(double k0, double k1, double k2, double x, double& pm, double& p0, double& pp) {
    p0 = k0 * (1.0 - x * x) - 2.0 * x * k1 - k2;
    pm = (k0 * (x * x - x) + k1 * (2.0 * x - 1.0) + k2) * 0.5;
    pp = (k0 * (x * x + x) + k1 * (2.0 * x + 1.0) + k2) * 0.5;
}

template <class T>
struct Lit;
template <>
struct Lit<float> {
    static constexpr float third = 0.33333334f;
    static constexpr float ninth = 0.11111111f;
};
template <>
struct Lit<double> {
    static constexpr double third = 1.0 / 3.0;
    static constexpr double ninth = 1.0 / 9.0;
};

template <class T>
void lp(T gm, T g0, T gp, T x, T& k0, T& k1, T& k2) {
    const T sg = gp + gm;
    const T df = gp - gm;
    k0 = sg + g0;
    k1 = df - x * k0;
    k2 = (sg - T(2) * x * df) + (x * x) * k0;
}

template <class T>
void lm(T k0, T k1, T k2, T x, T& pm, T& p0, T& pp) {
    const T x2 = x * x;
    p0 = (k0 * (T(1) - x2) - T(2) * x * k1) - k2;
    pm = ((k0 * (x2 - x) + k1 * (T(2) * x - T(1))) + k2) * T(0.5);
    pp = ((k0 * (x2 + x) + k1 * (T(2) * x + T(1))) + k2) * T(0.5);
}

}

int direction(int i, int j, int k) { return kDir[at(i + 1, j + 1, k + 1)]; }

Cube forward(const Pop& pop, const Vec3& u) {
    double t1[27] = {}, t2[27] = {};
    Cube K{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int g = 0; g < 3; ++g)
                for (int k = 0; k < 3; ++k) t1[at(i, j, g)] += pop[static_cast<std::size_t>(kDir[at(i, j, k)])] * ipow(static_cast<double>(k - 1) - u[2], g);
    for (int i = 0; i < 3; ++i)
        for (int b = 0; b < 3; ++b)
            for (int g = 0; g < 3; ++g)
                for (int j = 0; j < 3; ++j) t2[at(i, b, g)] += t1[at(i, j, g)] * ipow(static_cast<double>(j - 1) - u[1], b);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            for (int g = 0; g < 3; ++g)
                for (int i = 0; i < 3; ++i) K[static_cast<std::size_t>(at(a, b, g))] += t2[at(i, b, g)] * ipow(static_cast<double>(i - 1) - u[0], a);
    return K;
}

Pop backward(const Cube& K, const Vec3& u) {
    double t2[27] = {}, t1[27] = {}, g[27] = {};
    for (int b = 0; b < 3; ++b)
        for (int c = 0; c < 3; ++c) bwd1(K[at(0, b, c)], K[at(1, b, c)], K[at(2, b, c)], u[0], t2[at(0, b, c)], t2[at(1, b, c)], t2[at(2, b, c)]);
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < 3; ++c) bwd1(t2[at(i, 0, c)], t2[at(i, 1, c)], t2[at(i, 2, c)], u[1], t1[at(i, 0, c)], t1[at(i, 1, c)], t1[at(i, 2, c)]);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) bwd1(t1[at(i, j, 0)], t1[at(i, j, 1)], t1[at(i, j, 2)], u[2], g[at(i, j, 0)], g[at(i, j, 1)], g[at(i, j, 2)]);
    Pop out{};
    for (int p = 0; p < 27; ++p) out[static_cast<std::size_t>(kDir[p])] = g[p];
    return out;
}

Pop collide_plain(const Pop& g, const Vec3& F, double w1, double w2) {
    double rho = 0.0;
    Vec3 m{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) {
                const double f = g[static_cast<std::size_t>(kDir[at(i, j, k)])];
                rho += f;
                m[0] += (i - 1) * f;
                m[1] += (j - 1) * f;
                m[2] += (k - 1) * f;
            }
    const Vec3 u = {(m[0] + F[0] / 2) / rho, (m[1] + F[1] / 2) / rho, (m[2] + F[2] / 2) / rho};
    const Cube K = forward(g, u);
    const auto k = [&](int a, int b, int c) { return K[static_cast<std::size_t>(at(a, b, c))]; };
    const double C200 = k(2, 0, 0), C020 = k(0, 2, 0), C002 = k(0, 0, 2), k000 = k(0, 0, 0);
    const double S = C200 + C020 + C002;
    const double Dxu = -w1 / (2 * rho) * (2 * C200 - C020 - C002) - w2 / (2 * rho) * (S - k000);
    const double Dyv = Dxu + 3 * w1 / (2 * rho) * (C200 - C020);
    const double Dzw = Dxu + 3 * w1 / (2 * rho) * (C200 - C002);
    const double d1 = (1 - w1) * (C200 - C020) - 3 * rho * (1 - w1 / 2) * (u[0] * u[0] * Dxu - u[1] * u[1] * Dyv);
    const double d2 = (1 - w1) * (C200 - C002) - 3 * rho * (1 - w1 / 2) * (u[0] * u[0] * Dxu - u[2] * u[2] * Dzw);
    const double tr = k000 * w2 + (1 - w2) * S - 3 * rho * (1 - w2 / 2) * (u[0] * u[0] * Dxu + u[1] * u[1] * Dyv + u[2] * u[2] * Dzw);
    Cube Ks{};
    const auto set = [&](int a, int b, int c, double v) { Ks[static_cast<std::size_t>(at(a, b, c))] = v; };
    const auto s = [&](int a, int b, int c) { return Ks[static_cast<std::size_t>(at(a, b, c))]; };
    set(0, 0, 0, rho);
    set(1, 0, 0, -k(1, 0, 0));
    set(0, 1, 0, -k(0, 1, 0));
    set(0, 0, 1, -k(0, 0, 1));
    set(2, 0, 0, (d1 + d2 + tr) / 3);
    set(0, 2, 0, s(2, 0, 0) - d1);
    set(0, 0, 2, s(2, 0, 0) - d2);
    set(1, 1, 0, (1 - w1) * k(1, 1, 0));
    set(1, 0, 1, (1 - w1) * k(1, 0, 1));
    set(0, 1, 1, (1 - w1) * k(0, 1, 1));
    set(2, 1, 1, (s(2, 0, 0) * s(0, 1, 1) + 2 * s(1, 1, 0) * s(1, 0, 1)) / rho);
    set(1, 2, 1, (s(0, 2, 0) * s(1, 0, 1) + 2 * s(1, 1, 0) * s(0, 1, 1)) / rho);
    set(1, 1, 2, (s(0, 0, 2) * s(1, 1, 0) + 2 * s(1, 0, 1) * s(0, 1, 1)) / rho);
    set(2, 2, 0, (s(2, 0, 0) * s(0, 2, 0) + 2 * s(1, 1, 0) * s(1, 1, 0)) / rho);
    set(2, 0, 2, (s(2, 0, 0) * s(0, 0, 2) + 2 * s(1, 0, 1) * s(1, 0, 1)) / rho);
    set(0, 2, 2, (s(0, 2, 0) * s(0, 0, 2) + 2 * s(0, 1, 1) * s(0, 1, 1)) / rho);
    set(1, 2, 2, (s(0, 0, 2) * s(1, 2, 0) + s(0, 2, 0) * s(1, 0, 2) + 4 * s(0, 1, 1) * s(1, 1, 1) + 2 * (s(1, 0, 1) * s(0, 2, 1) + s(1, 1, 0) * s(0, 1, 2))) / rho);
    set(2, 1, 2, (s(0, 0, 2) * s(2, 1, 0) + s(2, 0, 0) * s(0, 1, 2) + 4 * s(1, 0, 1) * s(1, 1, 1) + 2 * (s(0, 1, 1) * s(2, 0, 1) + s(1, 1, 0) * s(1, 0, 2))) / rho);
    set(2, 2, 1, (s(2, 0, 0) * s(0, 2, 1) + s(0, 2, 0) * s(2, 0, 1) + 4 * s(1, 1, 0) * s(1, 1, 1) + 2 * (s(1, 0, 1) * s(1, 2, 0) + s(0, 1, 1) * s(2, 1, 0))) / rho);
    set(2, 2, 2, (4 * s(1, 1, 1) * s(1, 1, 1) + s(2, 0, 0) * s(0, 2, 2) + s(0, 2, 0) * s(2, 0, 2) + s(0, 0, 2) * s(2, 2, 0) + 4 * (s(0, 1, 1) * s(2, 1, 1) + s(1, 0, 1) * s(1, 2, 1) + s(1, 1, 0) * s(1, 1, 2)) +
                  2 * (s(1, 2, 0) * s(1, 0, 2) + s(2, 1, 0) * s(0, 1, 2) + s(2, 0, 1) * s(0, 2, 1))) / rho -
                     (16 * s(1, 1, 0) * s(1, 0, 1) * s(0, 1, 1) + 4 * (s(1, 0, 1) * s(1, 0, 1) * s(0, 2, 0) + s(0, 1, 1) * s(0, 1, 1) * s(2, 0, 0) + s(1, 1, 0) * s(1, 1, 0) * s(0, 0, 2)) +
                      2 * s(2, 0, 0) * s(0, 2, 0) * s(0, 0, 2)) / (rho * rho));
    return backward(Ks, u);
}

Pop product_equilibrium(double rho, const Vec3& u) {
    const auto phi = [](int c, double x) { return c == 0 ? 2.0 / 3.0 - x * x : (1.0 / 3.0 + x * x + c * x) / 2.0; };
    Pop f{};
    for (int i = -1; i <= 1; ++i)
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) f[static_cast<std::size_t>(direction(i, j, k))] = rho * phi(i, u[0]) * phi(j, u[1]) * phi(k, u[2]);
    return f;
}

template <class T>
std::array<T, 27> collide_shifted(const std::array<T, 27>& gs, T rho, const std::array<T, 3>& uvw, const T* F, T w1, T w2) {
    const T one = T(1), two = T(2), three = T(3), eight = T(8), half = T(0.5), zero = T(0);
    const T third = Lit<T>::third, ninth = Lit<T>::ninth;
    const T u = uvw[0], v = uvw[1], w = uvw[2];
    T g[27], Z[27], Y[27], dk[27];
    for (int p = 0; p < 27; ++p) g[p] = gs[static_cast<std::size_t>(kDir[p])];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) lp(g[at(i, j, 0)], g[at(i, j, 1)], g[at(i, j, 2)], w, Z[at(i, j, 0)], Z[at(i, j, 1)], Z[at(i, j, 2)]);
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < 3; ++c) lp(Z[at(i, 0, c)], Z[at(i, 1, c)], Z[at(i, 2, c)], v, Y[at(i, 0, c)], Y[at(i, 1, c)], Y[at(i, 2, c)]);
    for (int b = 0; b < 3; ++b)
        for (int c = 0; c < 3; ++c) lp(Y[at(0, b, c)], Y[at(1, b, c)], Y[at(2, b, c)], u, dk[at(0, b, c)], dk[at(1, b, c)], dk[at(2, b, c)]);
    const T drho = dk[at(0, 0, 0)];
    const T r = one / rho;
    const T a200 = dk[at(2, 0, 0)] + (u * u - drho * third);
    const T a020 = dk[at(0, 2, 0)] + (v * v - drho * third);
    const T a002 = dk[at(0, 0, 2)] + (w * w - drho * third);
    const T a110 = dk[at(1, 1, 0)] + u * v;
    const T a101 = dk[at(1, 0, 1)] + u * w;
    const T a011 = dk[at(0, 1, 1)] + v * w;
    const T h = half * r;
    const T c1 = w1 * h;
    const T c2 = w2 * h;
    const T t = (a200 + a020) + a002;
    const T Gx = -c1 * ((two * a200 - a020) - a002) - c2 * t;
    const T Gy = Gx + (three * c1) * (a200 - a020);
    const T Gz = Gx + (three * c1) * (a200 - a002);
    const T s110 = (one - w1) * a110;
    const T s101 = (one - w1) * a101;
    const T s011 = (one - w1) * a011;
    const T q1 = (one - w1) * (a200 - a020) - (three * rho) * (one - half * w1) * (u * u * Gx - v * v * Gy);
    const T q2 = (one - w1) * (a200 - a002) - (three * rho) * (one - half * w1) * (u * u * Gx - w * w * Gz);
    const T ts = (one - w2) * t - (three * rho) * (one - half * w2) * ((u * u * Gx + v * v * Gy) + w * w * Gz);
    const T s200 = ((q1 + q2) + ts) * third;
    const T s020 = s200 - q1;
    const T s002 = s200 - q2;
    T Q[27];
    for (T& x : Q) x = zero;
    if (F) {
        Q[at(1, 0, 0)] = half * F[0];
        Q[at(0, 1, 0)] = half * F[1];
        Q[at(0, 0, 1)] = half * F[2];
    }
    Q[at(2, 0, 0)] = s200;
    Q[at(0, 2, 0)] = s020;
    Q[at(0, 0, 2)] = s002;
    Q[at(1, 1, 0)] = s110;
    Q[at(1, 0, 1)] = s101;
    Q[at(0, 1, 1)] = s011;
    Q[at(2, 1, 1)] = s011 * third + (s200 * s011 + two * s110 * s101) * r;
    Q[at(1, 2, 1)] = s101 * third + (s020 * s101 + two * s110 * s011) * r;
    Q[at(1, 1, 2)] = s110 * third + (s002 * s110 + two * s101 * s011) * r;
    Q[at(2, 2, 0)] = (s200 + s020) * third + (s200 * s020 + two * s110 * s110) * r;
    Q[at(2, 0, 2)] = (s200 + s002) * third + (s200 * s002 + two * s101 * s101) * r;
    Q[at(0, 2, 2)] = (s020 + s002) * third + (s020 * s002 + two * s011 * s011) * r;
    const T r3 = r * third;
    Q[at(2, 2, 2)] = ((((s200 + s020) + s002) * ninth + (((s200 * s020 + s200 * s002) + s020 * s002) + two * ((s110 * s110 + s101 * s101) + s011 * s011)) * r3) +
                      ((s200 * s020 * s002 + two * ((s200 * s011 * s011 + s020 * s101 * s101) + s002 * s110 * s110)) + eight * s110 * s101 * s011) * (r * r));
    const T e[3] = {one, zero, third};
    const T mu[3] = {zero, -u, u * u};
    const T Mv[3] = {one, -v, third + v * v}, mv[3] = {zero, -v, v * v};
    const T Mw[3] = {one, -w, third + w * w}, mw[3] = {zero, -w, w * w};
    T D[27];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
            for (int c = 0; c < 3; ++c) {
                const T corr = (mu[a] * Mv[b] * Mw[c] + e[a] * mv[b] * Mw[c]) + e[a] * e[b] * mw[c];
                D[at(a, b, c)] = (drho * (e[a] * e[b] * e[c]) - corr) + Q[at(a, b, c)];
            }
    T Ys[27], Zs[27], out[27];
    for (int b = 0; b < 3; ++b)
        for (int c = 0; c < 3; ++c) lm(D[at(0, b, c)], D[at(1, b, c)], D[at(2, b, c)], u, Ys[at(0, b, c)], Ys[at(1, b, c)], Ys[at(2, b, c)]);
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < 3; ++c) lm(Ys[at(i, 0, c)], Ys[at(i, 1, c)], Ys[at(i, 2, c)], v, Zs[at(i, 0, c)], Zs[at(i, 1, c)], Zs[at(i, 2, c)]);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) lm(Zs[at(i, j, 0)], Zs[at(i, j, 1)], Zs[at(i, j, 2)], w, out[at(i, j, 0)], out[at(i, j, 1)], out[at(i, j, 2)]);
    std::array<T, 27> res{};
    for (int p = 0; p < 27; ++p) res[static_cast<std::size_t>(kDir[p])] = out[p];
    return res;
}

template std::array<float, 27> collide_shifted<float>(const std::array<float, 27>&, float, const std::array<float, 3>&, const float*, float, float);
template std::array<double, 27> collide_shifted<double>(const std::array<double, 27>&, double, const std::array<double, 3>&, const double*, double, double);

template <class T>
std::array<T, 27> prune(const std::array<T, 27>& f) {
    T g[27];
    for (int p = 0; p < 27; ++p) g[p] = f[static_cast<std::size_t>(kDir[p])];
    for (int i = 0; i < 3; i += 2)
        for (int j = 0; j < 3; j += 2)
            for (int k = 0; k < 3; k += 2) {
                const T p = g[at(i, j, k)];
                g[at(i, j, 1)] += p;
                g[at(i, 1, k)] += p;
                g[at(1, j, k)] += p;
                g[at(i, 1, 1)] -= p;
                g[at(1, j, 1)] -= p;
                g[at(1, 1, k)] -= p;
                g[at(1, 1, 1)] += p;
                g[at(i, j, k)] = T(0);
            }
    std::array<T, 27> res{};
    for (int p = 0; p < 27; ++p) res[static_cast<std::size_t>(kDir[p])] = g[p];
    return res;
}

template <class T>
std::array<T, 27> collide_shifted_q19(std::array<T, 27> gs, T rho, const std::array<T, 3>& u, const T* F, T w1, T w2) {
    for (std::size_t k = 19; k < 27; ++k) gs[k] = T(0);
    return prune(collide_shifted(gs, rho, u, F, w1, w2));
}

template std::array<float, 27> prune<float>(const std::array<float, 27>&);
template std::array<double, 27> prune<double>(const std::array<double, 27>&);
template std::array<float, 27> collide_shifted_q19<float>(std::array<float, 27>, float, const std::array<float, 3>&, const float*, float, float);
template std::array<double, 27> collide_shifted_q19<double>(std::array<double, 27>, double, const std::array<double, 3>&, const double*, double, double);

std::array<double, 6> second_order(const Pop& gs, const Vec3& u) {
    const Cube dk = forward(gs, u);
    const double drho = dk[at(0, 0, 0)];
    return {dk[at(2, 0, 0)] + (u[0] * u[0] - drho / 3), dk[at(0, 2, 0)] + (u[1] * u[1] - drho / 3), dk[at(0, 0, 2)] + (u[2] * u[2] - drho / 3),
            dk[at(1, 1, 0)] + u[0] * u[1],                dk[at(1, 0, 1)] + u[0] * u[2],                dk[at(0, 1, 1)] + u[1] * u[2]};
}

}
