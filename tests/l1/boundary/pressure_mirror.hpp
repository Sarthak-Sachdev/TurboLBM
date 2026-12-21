#pragma once

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "boundary_mirror.hpp"

namespace turbolbm_m17d {

inline void pressure_incoming(const turbolbm::Lattice& lat, const bool* link, const float* rho_w, const float uw[3], bool flip_sign, float* pop) {
    const float uw0 = uw[0];
    const float uw1 = uw[1];
    const float uw2 = uw[2];
    const float a0 = uw0 * uw0;
    const float a1 = uw1 * uw1;
    const float s01 = a0 + a1;
    const float a2 = uw2 * uw2;
    const float uu = s01 + a2;
    for (int k = 1; k < lat.q; ++k) {
        if (!link[k]) continue;
        const float rw = rho_w[k];
        const float cx = static_cast<float>(turbolbm_m17c::cvel(lat, k, 0));
        const float cy = static_cast<float>(turbolbm_m17c::cvel(lat, k, 1));
        const float cz = static_cast<float>(turbolbm_m17c::cvel(lat, k, 2));
        const float p0 = cx * uw0;
        const float p1 = cy * uw1;
        const float p01 = p0 + p1;
        const float p2 = cz * uw2;
        const float cu = p01 + p2;
        const float tw = 2.0f * turbolbm_m17c::wf(lat, k);
        const float rm = rw - 1.0f;
        const float A = tw * rm;
        const float tw2 = tw * rw;
        const float q1 = 4.5f * cu;
        const float q2 = q1 * cu;
        const float q3 = 1.5f * uu;
        const float q4 = q2 - q3;
        const float B = tw2 * q4;
        const float neg = flip_sign ? pop[k] : -pop[k];
        const float s1 = neg + A;
        pop[k] = s1 + B;
    }
}

}
