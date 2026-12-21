#pragma once

#include "model/lattice/lattice.hpp"

namespace turbolbm_m15b {

inline void mirror_mrt(const turbolbm::Lattice& lat, const float* s_pop, const float* s_feq, const float* s_u, const float* s_F, const float* Q, bool force, float* out) {
    const int q = lat.q;
    float delta[27];
    float force_i[27];
    float uF = 0.0f;
    if (force) {
        const float q0 = s_u[0] * s_F[0];
        const float q1 = s_u[1] * s_F[1];
        const float q01 = q0 + q1;
        const float q2 = s_u[2] * s_F[2];
        uF = q01 + q2;
    }
    for (int l = 0; l < q; ++l) {
        if (force) {
            const float cx = static_cast<float>(lat.c[static_cast<std::size_t>(l)][0]);
            const float cy = static_cast<float>(lat.c[static_cast<std::size_t>(l)][1]);
            const float cz = static_cast<float>(lat.c[static_cast<std::size_t>(l)][2]);
            const float u0 = cx * s_u[0];
            const float u1 = cy * s_u[1];
            const float u01 = u0 + u1;
            const float u2 = cz * s_u[2];
            const float cu = u01 + u2;
            const float f0 = cx * s_F[0];
            const float f1 = cy * s_F[1];
            const float f01 = f0 + f1;
            const float f2 = cz * s_F[2];
            const float cF = f01 + f2;
            const float a1 = cF - uF;
            const float a2 = 3.0f * a1;
            const float a3 = 9.0f * cu;
            const float a4 = a3 * cF;
            const float a5 = a2 + a4;
            force_i[l] = static_cast<float>(lat.w[static_cast<std::size_t>(l)]) * a5;
            const float d1 = s_pop[l] - s_feq[l];
            const float d2 = 0.5f * force_i[l];
            delta[l] = d1 + d2;
        } else {
            delta[l] = s_pop[l] - s_feq[l];
        }
    }
    for (int k = 0; k < q; ++k) {
        float s = 0.0f;
        for (int l = 0; l < q; ++l) {
            const float p = Q[k * q + l] * delta[l];
            s = s + p;
        }
        const float x = s_pop[k] - s;
        out[k] = force ? x + force_i[k] : x;
    }
}

}
