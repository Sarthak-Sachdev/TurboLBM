#pragma once

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include <cstddef>

#include "model/lattice/lattice.hpp"

namespace turbolbm_m17c {

inline int cvel(const turbolbm::Lattice& lat, int k, int a) { return lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]; }
inline float wf(const turbolbm::Lattice& lat, int k) { return static_cast<float>(lat.w[static_cast<std::size_t>(k)]); }
inline int opp(const turbolbm::Lattice& lat, int k) { return lat.opp[static_cast<std::size_t>(k)]; }

inline void moments(const turbolbm::Lattice& lat, const float* pop, float& rho, float j[3]) {
    float sum = pop[0];
    for (int k = 1; k < lat.q; ++k) sum = sum + pop[k];
    rho = sum + 1.0f;
    for (int a = 0; a < 3; ++a) {
        float acc = 0.0f;
        bool first = true;
        for (int i = 1; i < lat.q; i += 2) {
            const int ca = cvel(lat, i, a);
            if (ca == 0) continue;
            const int plus = ca > 0 ? i : i + 1;
            const int minus = ca > 0 ? i + 1 : i;
            if (first) {
                acc = pop[plus];
                first = false;
            } else {
                acc = acc + pop[plus];
            }
            acc = acc - pop[minus];
        }
        j[a] = acc;
    }
}

inline void velocity(const float j[3], float rho, const float F[3], float u[3], float* d_term = nullptr, float* e_term = nullptr) {
    for (int a = 0; a < 3; ++a) {
        const float d = j[a] / rho;
        const float two_rho = 2.0f * rho;
        const float e = F[a] / two_rho;
        u[a] = d + e;
        if (d_term != nullptr) d_term[a] = d;
        if (e_term != nullptr) e_term[a] = e;
    }
}

inline void equilibrium(const turbolbm::Lattice& lat, float rho, const float u[3], float* feq) {
    const float u0 = u[0], u1 = u[1], u2 = u[2];
    const float a0 = u0 * u0;
    const float a1 = u1 * u1;
    const float s01 = a0 + a1;
    const float a2 = u2 * u2;
    const float uu = s01 + a2;
    const float C = -3.0f * uu;
    const float D0 = rho - 1.0f;
    for (int k = 0; k < lat.q; ++k) {
        const float cx = static_cast<float>(cvel(lat, k, 0));
        const float cy = static_cast<float>(cvel(lat, k, 1));
        const float cz = static_cast<float>(cvel(lat, k, 2));
        const float w = wf(lat, k);
        const float p0 = cx * u0;
        const float p1 = cy * u1;
        const float p01 = p0 + p1;
        const float p2 = cz * u2;
        const float cu = p01 + p2;
        const float B = 3.0f * cu;
        const float A = w * rho;
        const float bb = B * B;
        const float bc = bb + C;
        const float h = 0.5f * bc;
        const float hb = h + B;
        const float r = A * hb;
        const float wd = w * D0;
        feq[k] = r + wd;
    }
}

inline float wall_density(const turbolbm::Lattice& lat, const float* pop) {
    float s = pop[0];
    for (int k = 1; k < lat.q; ++k) s = s + pop[k];
    return s + 1.0f;
}

inline void moving_wall(const turbolbm::Lattice& lat, bool local, float rho_w, const bool* moving, const float (*uw)[3], float* pop) {
    for (int k = 1; k < lat.q; ++k) {
        if (!moving[k]) continue;
        const float ux = uw[k][0];
        const float uy = uw[k][1];
        const float uz = lat.dim == 3 ? uw[k][2] : 0.0f;
        const int o = opp(lat, k);
        const float cx = static_cast<float>(cvel(lat, o, 0));
        const float cy = static_cast<float>(cvel(lat, o, 1));
        const float cz = static_cast<float>(cvel(lat, o, 2));
        const float p0 = cx * ux;
        const float p1 = cy * uy;
        const float p01 = p0 + p1;
        const float p2 = cz * uz;
        const float cu = p01 + p2;
        const float a = 6.0f * wf(lat, k);
        float b;
        if (local) {
            const float a2 = a * rho_w;
            b = a2 * cu;
        } else {
            b = a * cu;
        }
        pop[k] = pop[k] - b;
    }
}

}
