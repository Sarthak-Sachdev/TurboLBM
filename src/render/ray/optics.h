#ifdef __cplusplus
#pragma once
#include <cmath>
namespace turbolbm::render::ray {
#define OPT_FN inline
#define OPT_SQRT(x) std::sqrt(x)
#else
#ifndef OPT_FN
#define OPT_FN static inline
#define OPT_SQRT(x) sqrt(x)
#endif
#endif

typedef struct Optics {
    float n[3];
    float c;
    int inside;
    int refracted;
    float t[3];
    float refl[3];
    float R;
} Optics;

OPT_FN void optics_hit(const float* d, const float* n, const float index, Optics* o)
{
    const float c0 = -(d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
    const int inside = c0 < 0.0f;
    const float sg = inside ? -1.0f : 1.0f;
    const float c = inside ? -c0 : c0;
    const float n1 = inside ? index : 1.0f, n2 = inside ? 1.0f : index;
    const float eta = n1 / n2;
    const float k = 1.0f - eta * eta * (1.0f - c * c);
    const int refracted = k > 0.0f;
    const float sk = refracted ? OPT_SQRT(k) : 0.0f;
    o->inside = inside;
    o->refracted = refracted;
    o->c = c;
    for (int a = 0; a < 3; ++a) {
        const float na = sg * n[a];
        o->n[a] = na;
        o->t[a] = refracted ? eta * d[a] + (eta * c - sk) * na : 0.0f;
        o->refl[a] = d[a] + 2.0f * c * na;
    }
    const float q = (n1 - n2) / (n1 + n2);
    const float r0 = q * q;
    const float w = 1.0f - (inside ? sk : c);
    const float w2 = w * w;
    o->R = refracted ? r0 + (1.0f - r0) * (w2 * w2 * w) : 1.0f;
}

#ifdef __cplusplus
#undef OPT_FN
#undef OPT_SQRT
}
#endif
