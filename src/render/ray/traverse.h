#ifdef __cplusplus
#pragma once
#include <cmath>
#include <limits>
namespace turbolbm::render::ray {
#define RAY_FN inline
#define RAY_INF std::numeric_limits<float>::infinity()
#define RAY_FLOOR(x) std::floor(x)
#define RAY_ISINF(x) std::isinf(x)
#else
#ifndef RAY_FN
#define RAY_FN static inline
#define RAY_INF INFINITY
#define RAY_FLOOR(x) floor(x)
#define RAY_ISINF(x) isinf(x)
#endif
#endif

typedef struct Trav {
    float o[3];
    float r[3];
    int s[3];
    int c[3];
} Trav;

RAY_FN int ray_axis_cell(const float o, const float d, const float off)
{
    int c = (int)RAY_FLOOR(o - off);
    const float lo = (float)c + off;
    if (o < lo) --c;
    else if (o >= lo + 1.0f) ++c;
    if (d < 0.0f && o == (float)c + off) --c;
    return c;
}

RAY_FN float ray_tmax_axis(const float o, const float r, const int s, const int c, const float off)
{
    if (RAY_ISINF(r)) return RAY_INF;
    const float b = (float)(s > 0 ? c + 1 : c) + off;
    return (b - o) * r;
}

RAY_FN int ray_event_before(const float o, const float r, const int s, const int c0, const float off, const int j, const float tl, const int al, const int a)
{
    if (j <= 0) return 1;
    const float b = (float)(s > 0 ? c0 + j : c0 + 1 - j) + off;
    const float tj = (b - o) * r;
    return (tj < tl) || (tj == tl && a <= al);
}

RAY_FN int ray_count(const float o, const float r, const int s, const int c0, const float off, const float tl, const int al, const int a)
{
    if (RAY_ISINF(r) || !(tl > 0.0f) || !(tl < 1.0e30f)) return 0;
    const float x = o + tl / r;
    const float base = (float)c0 + off;
    float kf = s > 0 ? RAY_FLOOR(x - base) : RAY_FLOOR(base + 1.0f - x);
    if (!(kf > 0.0f)) kf = 0.0f;
    if (kf > 16777216.0f) kf = 16777216.0f;
    int k = (int)kf;
    for (int i = 0; i < 4 && k > 0 && !ray_event_before(o, r, s, c0, off, k, tl, al, a); ++i) --k;
    for (int i = 0; i < 4 && ray_event_before(o, r, s, c0, off, k + 1, tl, al, a); ++i) ++k;
    return k;
}

RAY_FN void trav_init(Trav* t, const float* o, const float* d)
{
    for (int a = 0; a < 3; ++a) {
        t->o[a] = o[a];
        t->r[a] = d[a] == 0.0f ? RAY_INF : 1.0f / d[a];
        t->s[a] = d[a] < 0.0f ? -1 : 1;
        t->c[a] = ray_axis_cell(o[a], d[a], 0.0f);
    }
}

RAY_FN float trav_tmax(const Trav* t, const int a)
{
    return ray_tmax_axis(t->o[a], t->r[a], t->s[a], t->c[a], 0.0f);
}

RAY_FN int trav_step(Trav* t)
{
    int a = 0;
    float m = trav_tmax(t, 0);
    for (int q = 1; q < 3; ++q) {
        const float v = trav_tmax(t, q);
        if (v < m) {
            m = v;
            a = q;
        }
    }
    t->c[a] += t->s[a];
    return a;
}

RAY_FN int trav_enter(Trav* t, const float* o, const float* d, const int* lo, const int* hi, const float t_end)
{
    trav_init(t, o, d);
    const int c0[3] = {t->c[0], t->c[1], t->c[2]};
    float et = 0.0f;
    int ea = -1;
    for (int a = 0; a < 3; ++a) {
        float tt;
        if (c0[a] < lo[a]) {
            if (t->s[a] < 0 || RAY_ISINF(t->r[a])) return 0;
            tt = ((float)lo[a] - t->o[a]) * t->r[a];
        } else if (c0[a] >= hi[a]) {
            if (t->s[a] > 0 || RAY_ISINF(t->r[a])) return 0;
            tt = ((float)hi[a] - t->o[a]) * t->r[a];
        } else {
            continue;
        }
        if (ea < 0 || tt > et || (tt == et && a > ea)) {
            et = tt;
            ea = a;
        }
    }
    if (ea < 0) return 1;
    if (!(et <= t_end)) return 0;
    for (int a = 0; a < 3; ++a) t->c[a] = c0[a] + t->s[a] * ray_count(t->o[a], t->r[a], t->s[a], c0[a], 0.0f, et, ea, a);
    for (int a = 0; a < 3; ++a)
        if (t->c[a] < lo[a] || t->c[a] >= hi[a]) return 0;
    return 1;
}

#ifdef __cplusplus
#undef RAY_FN
#undef RAY_INF
#undef RAY_FLOOR
#undef RAY_ISINF
}
#endif
