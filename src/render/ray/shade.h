#ifdef __cplusplus
#pragma once
#include <cmath>
#include "render/ray/hits.h"
#include "render/ray/optics.h"
namespace turbolbm::render::ray {
#define SH_FN inline
#define SH_SQRT(x) std::sqrt(x)
#else
#ifndef SH_FN
#define SH_FN static inline
#define SH_SQRT(x) sqrt(x)
#endif
#endif

#ifdef __cplusplus
struct TraceStats;
typedef struct RayScene {
    WallMap wm;
    const float* phi;
    int n[3];
} RayScene;
SH_FN void ray_cell_at(const RayScene* s, const int x, const int y, const int z, float* val, int* wall)
{
    if (x < 0 || y < 0 || z < 0 || x >= s->n[0] || y >= s->n[1] || z >= s->n[2]) {
        *val = 0.0f;
        *wall = 1;
        return;
    }
    const int i = x + s->n[0] * (y + s->n[1] * z);
    const int w = s->wm.flag[i] != 0;
    *wall = w;
    *val = w ? 0.0f : s->phi[i];
}
#endif

typedef struct RayCtx {
    RayScene scene;
    float iso, index;
    int max_level, cells;
    int offset_on;
    float ilo[3], ihi[3], wlo[3], whi[3];
    int clo[3], chi[3];
    float nadir[3], zenith[3], wall_colour[3], liquid[3], fwd[3];
#ifdef __cplusplus
    TraceStats* stats;
#endif
} RayCtx;

typedef struct RayHit {
    int kind;
    int tri;
    int axis;
    int cell[3];
    float t;
} RayHit;

SH_FN int sh_slot(const int i, const int j, const int k, const int compact)
{
    if (compact == 0) return i + 4 * (j + 4 * k);
    if (i == 0 || i == 3) return 8 + (i == 3 ? 1 : 0) + 2 * (j - 1) + 4 * (k - 1);
    if (j == 0 || j == 3) return 16 + (j == 3 ? 1 : 0) + 2 * (i - 1) + 4 * (k - 1);
    if (k == 0 || k == 3) return 24 + (k == 3 ? 1 : 0) + 2 * (i - 1) + 4 * (j - 1);
    return (i - 1) + 2 * (j - 1) + 4 * (k - 1);
}

SH_FN void sh_stencil(const RayScene* s, const int gx, const int gy, const int gz, float* v, unsigned char* w)
{
    for (int k = 0; k < 4; ++k)
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i) {
                const int outer = (i == 0 || i == 3) + (j == 0 || j == 3) + (k == 0 || k == 3);
                if (outer > 1) continue;
                float val = 0.0f;
                int wl = 0;
                ray_cell_at(s, gx + i - 1, gy + j - 1, gz + k - 1, &val, &wl);
                const int p = sh_slot(i, j, k, 1);
                v[p] = val;
                w[p] = (unsigned char)wl;
            }
}

SH_FN float sh_val(const float* v, const unsigned char* w, const int i, const int j, const int k, const int compact, const float sub)
{
    const int p = sh_slot(i, j, k, compact);
    return w[p] != 0 ? sub : v[p];
}

SH_FN void sh_gradient(const float* v, const unsigned char* wall, const int compact, const float* frac, float* g)
{
    float sum = 0.0f;
    int terms = 0;
    for (int c = 0; c < 8; ++c) {
        const int p = sh_slot(1 + (c & 1), 1 + ((c >> 1) & 1), 1 + ((c >> 2) & 1), compact);
        if (wall[p] == 0) {
            sum += v[p];
            ++terms;
        }
    }
    const float sub = terms > 0 ? sum / (float)terms : 1.0f;
    g[0] = 0.0f;
    g[1] = 0.0f;
    g[2] = 0.0f;
    for (int c = 0; c < 8; ++c) {
        const int di = c & 1, dj = (c >> 1) & 1, dk = (c >> 2) & 1;
        const int i = 1 + di, j = 1 + dj, k = 1 + dk;
        const float wx = di != 0 ? frac[0] : 1.0f - frac[0];
        const float wy = dj != 0 ? frac[1] : 1.0f - frac[1];
        const float wz = dk != 0 ? frac[2] : 1.0f - frac[2];
        const float wgt = wx * wy * wz;
        g[0] += wgt * (-(sh_val(v, wall, i + 1, j, k, compact, sub) - sh_val(v, wall, i - 1, j, k, compact, sub)) * 0.5f);
        g[1] += wgt * (-(sh_val(v, wall, i, j + 1, k, compact, sub) - sh_val(v, wall, i, j - 1, k, compact, sub)) * 0.5f);
        g[2] += wgt * (-(sh_val(v, wall, i, j, k + 1, compact, sub) - sh_val(v, wall, i, j, k - 1, compact, sub)) * 0.5f);
    }
}

SH_FN void shade_gradient(const float* v, const unsigned char* wall, const float* frac, float* g)
{
    sh_gradient(v, wall, 0, frac, g);
}

SH_FN int sh_normal(const float* v, const unsigned char* wall, const int compact, const float* frac, const float* d, float* n)
{
    float g[3];
    sh_gradient(v, wall, compact, frac, g);
    const float g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    if (g2 > 9.5367431640625e-07f) {
        const float len = SH_SQRT(g2);
        n[0] = g[0] / len;
        n[1] = g[1] / len;
        n[2] = g[2] / len;
        return 0;
    }
    n[0] = -d[0];
    n[1] = -d[1];
    n[2] = -d[2];
    return 1;
}

SH_FN int shade_normal(const float* v, const unsigned char* wall, const float* frac, const float* d, float* n)
{
    return sh_normal(v, wall, 0, frac, d, n);
}

SH_FN int sh_hit_normal(const RayCtx* c, const int* cell, const float* x, const float* d, float* n)
{
    float v[32];
    unsigned char w[32];
    float frac[3];
    sh_stencil(&c->scene, cell[0], cell[1], cell[2], v, w);
    for (int a = 0; a < 3; ++a) {
        const float f = x[a] - (float)cell[a];
        frac[a] = f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);
    }
    return sh_normal(v, w, 1, frac, d, n);
}

#ifdef __cplusplus
#undef SH_FN
#undef SH_SQRT
}
#include "render/ray/trace.h"
#endif
