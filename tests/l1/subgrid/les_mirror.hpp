#pragma once

#include <cmath>
#include <cstddef>

#include "model/lattice/lattice.hpp"

namespace turbolbm_m15a {

constexpr float kLesK = 25.4558449f;

struct LesMirror {
    float f_omega = 0.0f;
};

inline LesMirror mirror_smagorinsky(const turbolbm::Lattice& lat, const float* pop, const float* feq, const float* u, const float* F, bool force, float rho, float omega, float cs) {
    float pxx = 0.0f, pyy = 0.0f, pzz = 0.0f, pxy = 0.0f, pyz = 0.0f, pxz = 0.0f;
    for (int k = 0; k < lat.q; ++k) {
        const int cx = lat.c[static_cast<std::size_t>(k)][0], cy = lat.c[static_cast<std::size_t>(k)][1], cz = lat.c[static_cast<std::size_t>(k)][2];
        const float d = pop[k] - feq[k];
        const float txx = static_cast<float>(cx * cx) * d;
        pxx = pxx + txx;
        const float tyy = static_cast<float>(cy * cy) * d;
        pyy = pyy + tyy;
        const float tzz = static_cast<float>(cz * cz) * d;
        pzz = pzz + tzz;
        const float txy = static_cast<float>(cx * cy) * d;
        pxy = pxy + txy;
        const float tyz = static_cast<float>(cy * cz) * d;
        pyz = pyz + tyz;
        const float txz = static_cast<float>(cx * cz) * d;
        pxz = pxz + txz;
    }
    if (force) {
        const float fxx = F[0] * u[0];
        pxx = pxx + fxx;
        const float fyy = F[1] * u[1];
        pyy = pyy + fyy;
        const float fzz = F[2] * u[2];
        pzz = pzz + fzz;
        const float a01 = F[0] * u[1];
        const float b01 = u[0] * F[1];
        const float s01 = a01 + b01;
        const float h01 = 0.5f * s01;
        pxy = pxy + h01;
        const float a12 = F[1] * u[2];
        const float b12 = u[1] * F[2];
        const float s12 = a12 + b12;
        const float h12 = 0.5f * s12;
        pyz = pyz + h12;
        const float a02 = F[0] * u[2];
        const float b02 = u[0] * F[2];
        const float s02 = a02 + b02;
        const float h02 = 0.5f * s02;
        pxz = pxz + h02;
    }
    const float xx = pxx * pxx;
    const float yy = pyy * pyy;
    const float s1 = xx + yy;
    const float zz = pzz * pzz;
    const float diag = s1 + zz;
    const float xy = pxy * pxy;
    const float yz = pyz * pyz;
    const float s2 = xy + yz;
    const float xz = pxz * pxz;
    const float off = s2 + xz;
    const float off2 = 2.0f * off;
    const float n2 = diag + off2;
    const float tau0 = 1.0f / omega;
    const float t0 = tau0 * tau0;
    const float c2 = cs * cs;
    const float k1 = kLesK * c2;
    const float r = std::sqrt(n2);
    const float k2 = k1 * r;
    const float k3 = k2 / rho;
    const float rad = t0 + k3;
    const float root = std::sqrt(rad);
    const float sum = tau0 + root;
    const float tau = 0.5f * sum;
    const float q = tau0 / tau;
    return {omega * q};
}

inline float mirror_nu_t(float omega, float f_omega) {
    const float num = omega - f_omega;
    const float d1 = 3.0f * omega;
    const float den = d1 * f_omega;
    return num / den;
}

inline double reference_tau_eff(const turbolbm::Lattice& lat, const float* pop, const float* feq, const float* u, const float* F, bool force, float rho, float omega, float cs) {
    double P[3][3] = {};
    for (int k = 0; k < lat.q; ++k)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                P[a][b] += static_cast<double>(lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]) * lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(b)] *
                           (static_cast<double>(pop[k]) - static_cast<double>(feq[k]));
    if (force)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) P[a][b] += 0.5 * (static_cast<double>(F[a]) * u[b] + static_cast<double>(u[a]) * F[b]);
    double n2 = 0.0;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) n2 += P[a][b] * P[a][b];
    const double tau0 = 1.0 / static_cast<double>(omega);
    return 0.5 * (tau0 + std::sqrt(tau0 * tau0 + 18.0 * std::sqrt(2.0) * static_cast<double>(cs) * cs * std::sqrt(n2) / static_cast<double>(rho)));
}

}
