#pragma once

#include "model/lattice/lattice.hpp"

namespace turbolbm_m15a {

inline void mirror_trt(const turbolbm::Lattice& lat, const float* s_pop, const float* s_feq, const float* s_u, const float* s_F, float omega, float lambda, bool force, float* out) {
    float pop[27];
    for (int k = 0; k < lat.q; ++k) pop[k] = s_pop[k];
    const float r1 = 1.0f / omega;
    const float r2 = r1 - 0.5f;
    const float r3 = lambda / r2;
    const float r4 = r3 + 0.5f;
    const float omega_m = 1.0f / r4;
    float keep_p = 0.0f, keep_m = 0.0f, uF = 0.0f;
    if (force) {
        const float h = 0.5f * omega;
        keep_p = 1.0f - h;
        const float hm = 0.5f * omega_m;
        keep_m = 1.0f - hm;
        const float q0 = s_u[0] * s_F[0];
        const float q1 = s_u[1] * s_F[1];
        const float q01 = q0 + q1;
        const float q2 = s_u[2] * s_F[2];
        uF = q01 + q2;
    }
    const float w0 = static_cast<float>(lat.w[0]);
    {
        const float d = pop[0] - s_feq[0];
        const float m = omega * d;
        const float t = pop[0] - m;
        if (force) {
            const float n3 = -3.0f * uF;
            const float w3 = w0 * n3;
            const float kk = keep_p * w3;
            pop[0] = t + kk;
        } else {
            pop[0] = t;
        }
    }
    for (int i = 1; i < lat.q; i += 2) {
        const float wi = static_cast<float>(lat.w[static_cast<std::size_t>(i)]);
        float sp = 0.0f, sm = 0.0f;
        if (force) {
            const float cx = static_cast<float>(lat.c[static_cast<std::size_t>(i)][0]);
            const float cy = static_cast<float>(lat.c[static_cast<std::size_t>(i)][1]);
            const float cz = static_cast<float>(lat.c[static_cast<std::size_t>(i)][2]);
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
            const float a1 = 9.0f * cu;
            const float a2 = a1 * cF;
            const float a3 = 3.0f * uF;
            const float a4 = a2 - a3;
            const float a5 = wi * a4;
            sp = keep_p * a5;
            const float b1 = 3.0f * cF;
            const float b2 = wi * b1;
            sm = keep_m * b2;
        }
        const float c1 = pop[i] + pop[i + 1];
        const float c2 = 0.5f * c1;
        const float c3 = s_feq[i] + s_feq[i + 1];
        const float c4 = 0.5f * c3;
        const float c5 = c2 - c4;
        const float a = omega * c5;
        const float e1 = pop[i] - pop[i + 1];
        const float e2 = 0.5f * e1;
        const float e3 = s_feq[i] - s_feq[i + 1];
        const float e4 = 0.5f * e3;
        const float e5 = e2 - e4;
        const float b = omega_m * e5;
        const float pi0 = pop[i], pj0 = pop[i + 1];
        const float x1 = pi0 - a;
        const float x2 = x1 - b;
        const float y1 = pj0 - a;
        const float y2 = y1 + b;
        if (force) {
            const float x3 = x2 + sp;
            pop[i] = x3 + sm;
            const float y3 = y2 + sp;
            pop[i + 1] = y3 - sm;
        } else {
            pop[i] = x2;
            pop[i + 1] = y2;
        }
    }
    for (int k = 0; k < lat.q; ++k) out[k] = pop[k];
}

inline void mirror_srt(const turbolbm::Lattice& lat, const float* s_pop, const float* s_feq, const float* s_u, const float* s_F, float omega, bool force, float* out) {
    float keep = 0.0f;
    if (force) {
        const float h = 0.5f * omega;
        keep = 1.0f - h;
    }
    for (int k = 0; k < lat.q; ++k) {
        const float d = s_pop[k] - s_feq[k];
        const float m = omega * d;
        const float t = s_pop[k] - m;
        if (!force) {
            out[k] = t;
            continue;
        }
        const float cx = static_cast<float>(lat.c[static_cast<std::size_t>(k)][0]);
        const float cy = static_cast<float>(lat.c[static_cast<std::size_t>(k)][1]);
        const float cz = static_cast<float>(lat.c[static_cast<std::size_t>(k)][2]);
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
        const float q0 = s_u[0] * s_F[0];
        const float q1 = s_u[1] * s_F[1];
        const float q01 = q0 + q1;
        const float q2 = s_u[2] * s_F[2];
        const float uF = q01 + q2;
        const float a1 = cF - uF;
        const float a2 = 3.0f * a1;
        const float a3 = 9.0f * cu;
        const float a4 = a3 * cF;
        const float a5 = a2 + a4;
        const float source = static_cast<float>(lat.w[static_cast<std::size_t>(k)]) * a5;
        const float ks = keep * source;
        out[k] = t + ks;
    }
}

}
