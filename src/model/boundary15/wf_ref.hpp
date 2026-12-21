#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <type_traits>

#include "model/lattice/lattice.hpp"

namespace turbolbm::model::bnd15 {

enum WfCode : int { wf_none = 0, wf_velocity = 1, wf_pressure = 2, wf_slip = 3 };

inline int wf_face(const std::array<int, 3>& xyz, const std::array<int, 3>& ext, int faces, bool slip) {
    for (int g = 0; g < 6; ++g) {
        const int code = (faces >> (2 * g)) & 3;
        if (code == wf_none || (code == wf_slip) != slip) continue;
        const int a = g / 2;
        if (xyz[static_cast<std::size_t>(a)] == (g % 2 == 0 ? 0 : ext[static_cast<std::size_t>(a)] - 1)) return g;
    }
    return -1;
}

inline int comp(const Lattice& lat, int k, int a) { return lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]; }

inline int mirror(const Lattice& lat, int i, int axis) {
    for (int m = 0; m < lat.q; ++m) {
        bool same = true;
        for (int a = 0; a < 3; ++a) same = same && comp(lat, m, a) == (a == axis ? -comp(lat, i, a) : comp(lat, i, a));
        if (same) return m;
    }
    return -1;
}

template <class T>
T feq_shifted(const Lattice& lat, int k, T rho, T ux, T uy, T uz) {
    const T uu = ux * ux + uy * uy + uz * uz;
    const T C = T(-3) * uu;
    const T D0 = rho - T(1);
    const T B = T(3) * (T(comp(lat, k, 0)) * ux + T(comp(lat, k, 1)) * uy + T(comp(lat, k, 2)) * uz);
    const T w = static_cast<T>(lat.w[static_cast<std::size_t>(k)]);
    const T A = w * rho;
    return A * (T(0.5) * (B * B + C) + B) + w * D0;
}

template <class T>
T neq(const Lattice& lat, int k, const T pv[6]) {
    const T cs2 = std::is_same_v<T, float> ? T(0.33333334f) : T(1) / T(3);
    const T cx = T(comp(lat, k, 0)), cy = T(comp(lat, k, 1)), cz = T(comp(lat, k, 2));
    const T qpi = (cx * cx - cs2) * pv[0] + (cy * cy - cs2) * pv[1] + (cz * cz - cs2) * pv[2] + T(2) * (cx * cy * pv[3] + cx * cz * pv[4] + cy * cz * pv[5]);
    return (static_cast<T>(lat.w[static_cast<std::size_t>(k)]) * T(4.5)) * qpi;
}

template <class T>
struct WfResult {
    T rho = T(1);
    std::array<T, 3> u{};
    std::array<T, 6> pi{};
};

template <class T>
WfResult<T> wf_rebuild(const Lattice& lat, T* pop, int kind, int s, int g, T ux, T uy, T uz, T rho_b) {
    WfResult<T> r;
    if (s >= 0) {
        const int as = s / 2, ss = s % 2 == 0 ? -1 : 1;
        for (int i = 0; i < lat.q; ++i)
            if (comp(lat, i, as) * ss < 0) pop[i] = pop[mirror(lat, i, as)];
    }
    if (kind == wf_slip || g < 0) return r;
    const int ag = g / 2, sg = g % 2 == 0 ? -1 : 1;
    std::array<T, 3> u{ux, uy, uz};
    if (s >= 0) u[static_cast<std::size_t>(s / 2)] = T(0);
    T pp = T(0), p0 = T(0);
    for (int i = 0; i < lat.q; ++i) {
        const int cn = comp(lat, i, ag) * sg;
        if (cn > 0) pp = pp + pop[i];
        else if (cn == 0) p0 = p0 + pop[i];
    }
    T rho;
    if (kind == wf_velocity) {
        const T un = u[static_cast<std::size_t>(ag)] * T(sg);
        rho = T(1) + (T(2) * pp + p0 - un) / (T(1) + un);
    } else {
        rho = rho_b;
        const T un = (T(2) * pp + p0 - (rho_b - T(1))) / rho_b;
        u = {T(0), T(0), T(0)};
        u[static_cast<std::size_t>(ag)] = un * T(sg);
    }
    std::array<T, 27> e{};
    T pv[6] = {T(0), T(0), T(0), T(0), T(0), T(0)};
    for (int i = 0; i < lat.q; ++i) {
        e[static_cast<std::size_t>(i)] = feq_shifted<T>(lat, i, rho, u[0], u[1], u[2]);
        const int cn = comp(lat, i, ag) * sg;
        if (cn < 0) continue;
        const T d = cn > 0 ? T(2) * (pop[i] - e[static_cast<std::size_t>(i)]) : pop[i] - e[static_cast<std::size_t>(i)];
        const T cx = T(comp(lat, i, 0)), cy = T(comp(lat, i, 1)), cz = T(comp(lat, i, 2));
        pv[0] = pv[0] + cx * cx * d;
        pv[1] = pv[1] + cy * cy * d;
        pv[2] = pv[2] + cz * cz * d;
        pv[3] = pv[3] + cx * cy * d;
        pv[4] = pv[4] + cx * cz * d;
        pv[5] = pv[5] + cy * cz * d;
    }
    for (int i = 0; i < lat.q; ++i) pop[i] = e[static_cast<std::size_t>(i)] + neq<T>(lat, i, pv);
    r.rho = rho;
    r.u = u;
    for (int a = 0; a < 6; ++a) r.pi[static_cast<std::size_t>(a)] = pv[a];
    return r;
}

template <class T>
T sponge_sigma(T xi) {
    return T(12.20703125) * (T(1) - xi) * (xi * xi * xi * xi);
}

inline float sponge_chi(const std::array<int, 3>& xyz, const std::array<int, 3>& ext, int faces, int t, int bounded, float chi) {
    for (std::size_t a = 0; a < 3; ++a)
        if (((bounded >> a) & 1) != 0 && (xyz[a] == 0 || xyz[a] == ext[a] - 1)) return 0.0f;
    float out = 0.0f;
    for (int g = 0; g < 6; ++g) {
        if (((faces >> g) & 1) == 0) continue;
        const std::size_t a = static_cast<std::size_t>(g / 2);
        const int k = g % 2 == 0 ? xyz[a] : ext[a] - 1 - xyz[a];
        if (k < 1 || k > t) continue;
        const float xi = (static_cast<float>(t) + 0.5f - static_cast<float>(k)) / static_cast<float>(t);
        out = std::max(out, sponge_sigma<float>(xi));
    }
    return chi * out;
}

template <class T>
void sponge_star(T chi, T rho_f, const std::array<T, 3>& u_f, T& rho, std::array<T, 3>& j) {
    const T h = T(0.5) * chi;
    const T d = T(1) + h;
    rho = T(1) + ((rho - T(1)) + h * (rho_f - T(1))) / d;
    for (std::size_t a = 0; a < 3; ++a) j[a] = (j[a] + h * rho_f * u_f[a]) / d;
}

template <class T>
T ibb_lt(T q, T f_back, T f_pull) {
    const T tq = T(2) * q;
    return tq * f_back + (T(1) - tq) * f_pull;
}
template <class T>
T ibb_gt(T q, T a, T b) {
    const T tq = T(2) * q;
    return a / tq + ((tq - T(1)) / tq) * b;
}

}
