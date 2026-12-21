#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "model/lattice/lattice.hpp"

namespace turbolbm_m16 {

inline std::uint32_t bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float prepare_u(float u0, float F, float rho0) {
    const float d = 2.0f * rho0;
    const float q = F / d;
    return u0 - q;
}

inline void force_at(const float body[3], const float* field, float F[3]) {
    for (int a = 0; a < 3; ++a) {
        float f = 0.0f;
        f = f + body[a];
        if (field != nullptr) f = f + field[a];
        F[a] = f;
    }
}

inline void feq_sh(const turbolbm::Lattice& lat, float rho, const float u[3], float* feq) {
    const float uu0 = u[0] * u[0];
    const float uu1 = u[1] * u[1];
    const float uu01 = uu0 + uu1;
    const float uu2 = u[2] * u[2];
    const float uu = uu01 + uu2;
    const float C = -3.0f * uu;
    const float D0 = rho - 1.0f;
    for (int k = 0; k < lat.q; ++k) {
        const std::array<int, 3>& c = lat.c[static_cast<std::size_t>(k)];
        const float s0 = static_cast<float>(c[0]) * u[0];
        const float s1 = static_cast<float>(c[1]) * u[1];
        const float s01 = s0 + s1;
        const float s2 = static_cast<float>(c[2]) * u[2];
        const float s = s01 + s2;
        const float B = 3.0f * s;
        const float w = static_cast<float>(lat.w[static_cast<std::size_t>(k)]);
        const float A = w * rho;
        const float b2 = B * B;
        const float t = b2 + C;
        const float h = 0.5f * t;
        const float g = h + B;
        const float e = A * g;
        const float d = w * D0;
        feq[k] = e + d;
    }
}

inline void moments_of(const turbolbm::Lattice& lat, const float* pop, float& rho, float j[3]) {
    float s = pop[0];
    for (int k = 1; k < lat.q; ++k) s = s + pop[k];
    rho = s + 1.0f;
    for (int a = 0; a < 3; ++a) {
        j[a] = 0.0f;
        if (a >= lat.dim) continue;
        bool first = true;
        float acc = 0.0f;
        for (int i = 1; i < lat.q; i += 2) {
            const int ci = lat.c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)];
            if (ci == 0) continue;
            const int p = ci > 0 ? i : lat.opp[static_cast<std::size_t>(i)];
            const int m = lat.opp[static_cast<std::size_t>(p)];
            if (first) {
                acc = pop[p] - pop[m];
                first = false;
            } else {
                acc = acc + pop[p];
                acc = acc - pop[m];
            }
        }
        j[a] = acc;
    }
}

inline void velocity_of(const turbolbm::Lattice& lat, float rho, const float j[3], const float F[3], float u[3]) {
    u[2] = 0.0f;
    for (int a = 0; a < lat.dim; ++a) {
        const float t1 = j[a] / rho;
        const float d = 2.0f * rho;
        const float t2 = F[a] / d;
        u[a] = t1 + t2;
    }
}

}
