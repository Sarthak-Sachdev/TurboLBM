#ifdef __cplusplus
#pragma once
#include <cmath>
#include <limits>
#include "render/ray/traverse.h"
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

#ifdef __cplusplus
typedef struct WallMap {
    const unsigned char* flag;
    int lo[3];
    int n[3];
} WallMap;
RAY_FN int ray_wall_at(const WallMap* m, const int x, const int y, const int z)
{
    const int c[3] = {x, y, z};
    for (int a = 0; a < 3; ++a)
        if (c[a] < m->lo[a] || c[a] >= m->lo[a] + m->n[a]) return 0;
    return m->flag[(c[0] - m->lo[0]) + m->n[0] * ((c[1] - m->lo[1]) + m->n[1] * (c[2] - m->lo[2]))] != 0;
}
#else
typedef struct WallMap {
    const GLOBAL fld_celltype_t* ct;
} WallMap;
static inline int ray_wall_at(const WallMap* m, const int x, const int y, const int z)
{
    const uint ct = rd_read_ct(m->ct, x, y, z);
    (void)ct;
    return RD_IS_WALL(ct) ? 1 : 0;
}
#endif

typedef struct WallHit {
    float t;
    int cell[3];
    int axis;
} WallHit;

RAY_FN void ray_region(const int* own_lo, const int* own_hi, const int* n, const int* periodic, const int for_walls, float* lo, float* hi)
{
    for (int a = 0; a < 3; ++a) {
        lo[a] = (float)own_lo[a];
        hi[a] = (float)own_hi[a];
        if (for_walls == 0 && periodic[a] == 0 && own_hi[a] > n[a] - 1) hi[a] = (float)(n[a] - 1);
        if (for_walls != 0) {
            if (own_lo[a] == 0) lo[a] = -0.5f;
            if (own_hi[a] == n[a]) hi[a] = (float)n[a] - 0.5f;
        }
    }
}

RAY_FN int ray_inside(const float* ent, const float* ext, const int* s, const float te, const int b)
{
    if (te == ent[b] || te == ext[b]) return 0;
    for (int a = 0; a < 3; ++a) {
        if (s[a] > 0) {
            if (!(te >= ent[a] && te < ext[a])) return 0;
        } else {
            if (!(te > ent[a] && te <= ext[a])) return 0;
        }
    }
    return 1;
}

RAY_FN int wall_hit(const WallMap* m, const float* o, const float* d, const float* lo, const float* hi, WallHit* out)
{
    float r[3], ent[3], ext[3];
    int s[3], c[3];
    float tin = 0.0f, tout = RAY_INF;
    for (int a = 0; a < 3; ++a) {
        s[a] = d[a] < 0.0f ? -1 : 1;
        r[a] = d[a] == 0.0f ? RAY_INF : 1.0f / d[a];
        ent[a] = -RAY_INF;
        ext[a] = RAY_INF;
        if (RAY_ISINF(r[a])) {
            if (!(o[a] >= lo[a] && o[a] < hi[a])) return 0;
            continue;
        }
        const float ta = (lo[a] - o[a]) * r[a], tb = (hi[a] - o[a]) * r[a];
        ent[a] = s[a] > 0 ? ta : tb;
        ext[a] = s[a] > 0 ? tb : ta;
        if (ent[a] > tin) tin = ent[a];
        if (ext[a] < tout) tout = ext[a];
    }
    if (!(tin < tout)) return 0;
    for (int a = 0; a < 3; ++a) {
        const int c0 = ray_axis_cell(o[a], d[a], -0.5f);
        c[a] = c0 + s[a] * ray_count(o[a], r[a], s[a], c0, -0.5f, tin, -1, a);
    }
    const int cap = (int)((hi[0] - lo[0]) + (hi[1] - lo[1]) + (hi[2] - lo[2])) + 9;
    int wall = ray_wall_at(m, c[0], c[1], c[2]);
    for (int it = 0; it < cap; ++it) {
        int b = 0;
        float te = ray_tmax_axis(o[0], r[0], s[0], c[0], -0.5f);
        for (int q = 1; q < 3; ++q) {
            const float v = ray_tmax_axis(o[q], r[q], s[q], c[q], -0.5f);
            if (v < te) {
                te = v;
                b = q;
            }
        }
        if (!(te <= tout)) break;
        c[b] += s[b];
        const int now = ray_wall_at(m, c[0], c[1], c[2]);
        if (wall == 0 && now != 0 && ray_inside(ent, ext, s, te, b) != 0) {
            out->t = te;
            out->cell[0] = c[0];
            out->cell[1] = c[1];
            out->cell[2] = c[2];
            out->axis = b;
            return 1;
        }
        wall = now;
    }
    return 0;
}

RAY_FN int ray_triangle(const float* o, const float* d, const float* v, float* t_out)
{
    const float e1x = v[3] - v[0], e1y = v[4] - v[1], e1z = v[5] - v[2];
    const float e2x = v[6] - v[0], e2y = v[7] - v[1], e2z = v[8] - v[2];
    const float px = d[1] * e2z - d[2] * e2y, py = d[2] * e2x - d[0] * e2z, pz = d[0] * e2y - d[1] * e2x;
    const float det = e1x * px + e1y * py + e1z * pz;
    const float inv = 1.0f / det;
    const float tx = o[0] - v[0], ty = o[1] - v[1], tz = o[2] - v[2];
    const float u = (tx * px + ty * py + tz * pz) * inv;
    const float qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
    const float w = (d[0] * qx + d[1] * qy + d[2] * qz) * inv;
    const float t = (e2x * qx + e2y * qy + e2z * qz) * inv;
    const int ok = (det != 0.0f) & (u >= 0.0f) & (u <= 1.0f) & (w >= 0.0f) & (u + w <= 1.0f) & (t > 0.0f) & (t < 3.0e38f);
    *t_out = t;
    return ok;
}

#ifdef __cplusplus
#undef RAY_FN
#undef RAY_INF
#undef RAY_FLOOR
#undef RAY_ISINF
}
#endif
