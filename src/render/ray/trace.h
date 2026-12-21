#ifdef __cplusplus
#pragma once
#include <cmath>
#include <bit>
#include <limits>
#include "render/mc/mc_tables.hpp"
#include "render/mc/mc_vertex.h"
#include "render/raster/camera.h"
#include "render/ray/shade.h"
namespace turbolbm::render::ray {
#define SH_FN inline
#define SH_UINT unsigned int
#define SH_INF std::numeric_limits<float>::infinity()
#define SH_ISINF(x) std::isinf(x)
#define SH_FMIN(a, b) std::fmin((a), (b))
#define SH_BITS(x) std::bit_cast<unsigned int>(x)
#define SH_FROM_BITS(u) std::bit_cast<float>(u)
#define SH_NIBBLE(cfg, n) mc::mc_nibble((cfg), (n))
#define SH_EDGE_CORNER(e, k) mc::kMcEdgeCorner[(e)][(k)]
#define SH_VERTEX_T mc::McVertex
#define SH_VERTEX mc::mc_vertex
#define SH_CUBE mc::mc_cube_index
#define SH_SKY cam::sky_colour
#define SH_FLAT cam::flat_shade
#ifndef SH_HAS_WALL
#define SH_HAS_WALL 1
#endif
#define SH_HAS_ISO 1
#define SH_SQRT(x) std::sqrt(x)
#define SH_OFFSET_ON(c) ((c)->offset_on)
inline void sh_corners(const RayCtx* c, const int gx, const int gy, const int gz, float* vout, unsigned* cfg, unsigned* cnt)
{
    float v[8];
    float sum = 0.0f;
    int nonwall = 0;
    unsigned wallmask = 0u;
    for (int k = 0; k < 8; ++k) {
        float val;
        int wl;
        ray_cell_at(&c->scene, gx + (k & 1), gy + ((k >> 1) & 1), gz + ((k >> 2) & 1), &val, &wl);
        if (wl != 0) {
            wallmask |= 1u << k;
            val = 0.0f;
        } else {
            sum += val;
            ++nonwall;
        }
        v[k] = val;
    }
    if (wallmask != 0u) {
        const float sub = nonwall > 0 ? sum / (float)nonwall : 1.0f;
        for (int k = 0; k < 8; ++k)
            if (((wallmask >> k) & 1u) != 0u) v[k] = sub;
    }
    for (int k = 0; k < 8; ++k) vout[k] = v[k];
    *cfg = mc::mc_cube_index(v, c->iso);
    int finite = 1;
    for (int k = 0; k < 8; ++k) finite = finite && std::isfinite(v[k]);
    *cnt = finite != 0 ? mc::mc_nibble(*cfg, 15) : 0u;
}
inline void sh_triangle(const RayCtx* c, const int gx, const int gy, const int gz, const float* v, const unsigned cfg, const unsigned i, float* tv)
{
    for (int k = 0; k < 3; ++k) {
        const int e = (int)mc::mc_nibble(cfg, 3 * (int)i + k);
        const int ca = mc::kMcEdgeCorner[e][0], cb = mc::kMcEdgeCorner[e][1];
        const mc::McVertex p = mc::mc_vertex(gx + (ca & 1), gy + ((ca >> 1) & 1), gz + ((ca >> 2) & 1), v[ca], gx + (cb & 1), gy + ((cb >> 1) & 1), gz + ((cb >> 2) & 1), v[cb], c->iso);
        tv[3 * k] = p.x;
        tv[3 * k + 1] = p.y;
        tv[3 * k + 2] = p.z;
    }
}
#define SH_CORNERS(c, gx, gy, gz, v, cfg, cnt) sh_corners((c), (gx), (gy), (gz), (v), (cfg), (cnt))
#define SH_TRIANGLE(c, gx, gy, gz, v, cfg, i, tv) sh_triangle((c), (gx), (gy), (gz), (v), (cfg), (i), (tv))
inline void sh_note(const RayCtx* c, int secondary, const float* o, const float* d, const RayHit* h);
inline void sh_note_surface(const RayCtx* c, int fallback);
#define SH_NOTE(c, secondary, o, d, h) sh_note((c), (secondary), (o), (d), (h))
#define SH_NOTE_SURFACE(c, fb) sh_note_surface((c), (fb))
#else
#ifndef SH_UINT
#define SH_UINT uint
#define SH_INF INFINITY
#define SH_ISINF(x) isinf(x)
#define SH_FMIN(a, b) fmin((a), (b))
#define SH_BITS(x) as_uint(x)
#define SH_FROM_BITS(u) as_float(u)
#define SH_NIBBLE(cfg, n) rd_mc_nibble((cfg), (n))
#define SH_EDGE_CORNER(e, k) rd_mc_edge_corner[2 * (e) + (k)]
#define SH_VERTEX_T McVertex
#define SH_VERTEX mc_vertex
#define SH_CUBE mc_cube_index
#define SH_SKY sky_colour
#define SH_FLAT flat_shade
#define SH_CORNERS(c, gx, gy, gz, v, cfg, cnt) rd_mc_corners((c)->scene.wm.ct, (c)->scene.iso, (gx), (gy), (gz), (c)->iso, (v), (cfg), (cnt))
#define SH_TRIANGLE(c, gx, gy, gz, v, cfg, i, tv) rd_mc_triangle((gx), (gy), (gz), (v), (cfg), (i), (c)->iso, (tv))
#define SH_OFFSET_ON(c) (1)
#define SH_NOTE(c, secondary, o, d, h) ((void)0)
#define SH_NOTE_SURFACE(c, fb) ((void)0)
#endif
#endif

#define SH_MAX_DEPTH 4
#define SH_STACK 5
#define SH_MAX_RAYS 64

typedef struct RayItem {
    float o[3];
    float d[3];
    float w;
    int level;
    int ig[4];
} RayItem;

SH_FN void sh_cell(const RayCtx* c, const int gx, const int gy, const int gz, const float* o, const float* d, const float t0, const int* ig, SH_UINT* bkey, RayHit* h)
{
    float v[8];
    SH_UINT cfg, cnt;
    SH_CORNERS(c, gx, gy, gz, v, &cfg, &cnt);
    const int same_cell = gx == ig[0] && gy == ig[1] && gz == ig[2];
    for (SH_UINT i = 0u; i < cnt; ++i) {
        if (same_cell != 0 && (int)i == ig[3]) continue;
        float tv[9];
        SH_TRIANGLE(c, gx, gy, gz, v, cfg, i, tv);
        float t;
        if (ray_triangle(o, d, tv, &t) == 0) continue;
        const float depth = t0 + t;
        if (!(depth < 3.0e38f)) continue;
        const SH_UINT key = SH_BITS(depth);
        if (key >= *bkey) continue;
        *bkey = key;
        h->kind = 1;
        h->t = t;
        h->tri = (int)i;
        h->cell[0] = gx;
        h->cell[1] = gy;
        h->cell[2] = gz;
    }
}

SH_FN void ray_nearest(const RayCtx* c, const float* o, const float* d, const float t0, const int* ig, RayHit* h)
{
    h->kind = 0;
    h->tri = -1;
    h->axis = 0;
    h->cell[0] = h->cell[1] = h->cell[2] = -1;
    h->t = 0.0f;
    SH_UINT bkey = 0xFFFFFFFFu;
#if SH_HAS_WALL
    {
        WallHit wh;
        if (wall_hit(&c->scene.wm, o, d, c->wlo, c->whi, &wh) != 0) {
            const float depth = t0 + wh.t;
            if (depth < 3.0e38f) {
                bkey = SH_BITS(depth);
                h->kind = 2;
                h->t = wh.t;
                h->axis = wh.axis;
                h->cell[0] = wh.cell[0];
                h->cell[1] = wh.cell[1];
                h->cell[2] = wh.cell[2];
            }
        }
    }
#endif
#if SH_HAS_ISO
    if (c->cells != 0) {
        Trav tr;
        trav_init(&tr, o, d);
        float t_end = SH_INF;
        for (int a = 0; a < 3; ++a)
            if (!SH_ISINF(tr.r[a])) t_end = SH_FMIN(t_end, ((d[a] > 0.0f ? c->ihi[a] : c->ilo[a]) - o[a]) * tr.r[a]);
        if (trav_enter(&tr, o, d, c->clo, c->chi, t_end) != 0) {
            const int cap = (c->chi[0] - c->clo[0]) + (c->chi[1] - c->clo[1]) + (c->chi[2] - c->clo[2]) + 3;
            for (int it = 0; it < cap; ++it) {
                sh_cell(c, tr.c[0], tr.c[1], tr.c[2], o, d, t0, ig, &bkey, h);
                float tn = trav_tmax(&tr, 0);
                for (int q = 1; q < 3; ++q) tn = SH_FMIN(tn, trav_tmax(&tr, q));
                if (!(tn <= t_end)) break;
                if (bkey != 0xFFFFFFFFu && SH_FROM_BITS(bkey) + 0.000244140625f * (1.0f + t0 + tn) < t0 + tn) break;
                const int a = trav_step(&tr);
                if (tr.c[a] < c->clo[a] || tr.c[a] >= c->chi[a]) break;
            }
        }
    }
#endif
}

SH_FN void sh_add(float* acc, const float w, const float* col)
{
    for (int k = 0; k < 3; ++k) acc[k] += w * col[k];
}

SH_FN void sh_wall_colour(const RayCtx* c, const int axis, float* rgb)
{
    float nn[3] = {0.0f, 0.0f, 0.0f};
    nn[axis] = 1.0f;
    SH_FLAT(c->wall_colour, nn, c->fwd, rgb);
}

SH_FN void sh_set_item(RayItem* r, const float* o, const float* d, const float w, const int level, const RayHit* from)
{
    for (int k = 0; k < 3; ++k) {
        r->o[k] = o[k];
        r->d[k] = d[k];
        r->ig[k] = from->cell[k];
    }
    r->ig[3] = from->tri;
    r->w = w;
    r->level = level;
}

SH_FN void sh_starts(const RayCtx* c, const RayHit* h, const float* x, const float* d, float* xin, float* xout)
{
    for (int a = 0; a < 3; ++a) {
        xin[a] = x[a];
        xout[a] = x[a];
    }
    if (SH_OFFSET_ON(c) == 0 || h->kind != 1) return;
    float v[8];
    SH_UINT cfg, cnt;
    SH_CORNERS(c, h->cell[0], h->cell[1], h->cell[2], v, &cfg, &cnt);
    if ((SH_UINT)h->tri >= cnt) return;
    float tv[9];
    SH_TRIANGLE(c, h->cell[0], h->cell[1], h->cell[2], v, cfg, (SH_UINT)h->tri, tv);
    float n[3];
    n[0] = (tv[4] - tv[1]) * (tv[8] - tv[2]) - (tv[5] - tv[2]) * (tv[7] - tv[1]);
    n[1] = (tv[5] - tv[2]) * (tv[6] - tv[0]) - (tv[3] - tv[0]) * (tv[8] - tv[2]);
    n[2] = (tv[3] - tv[0]) * (tv[7] - tv[1]) - (tv[4] - tv[1]) * (tv[6] - tv[0]);
    const float len = SH_SQRT(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (!(len > 0.0f)) return;
    float m = 1.0f;
    for (int a = 0; a < 3; ++a) {
        const float ax = x[a] < 0.0f ? -x[a] : x[a];
        m = ax > m ? ax : m;
    }
    const float delta = 9.5367431640625e-07f * m;
    const float side = (n[0] * d[0] + n[1] * d[1] + n[2] * d[2]) < 0.0f ? 1.0f : -1.0f;
    for (int a = 0; a < 3; ++a) {
        const float off = side * delta * (n[a] / len);
        xin[a] = x[a] + off;
        xout[a] = x[a] - off;
    }
}

SH_FN void ray_shade(const RayCtx* c, const float* o, const float* d, const RayHit* h0, float* rgb)
{
    float acc[3] = {0.0f, 0.0f, 0.0f};
    RayItem st[SH_STACK];
    RayItem cur;
    int sp = 0;
    RayHit h = *h0;
    int known = 1;
    int max_level = c->max_level < SH_MAX_DEPTH ? c->max_level : SH_MAX_DEPTH;
    if (max_level < 0) max_level = 0;
    for (int k = 0; k < 3; ++k) {
        cur.o[k] = o[k];
        cur.d[k] = d[k];
    }
    cur.w = 1.0f;
    cur.level = 0;
    for (int k = 0; k < 4; ++k) cur.ig[k] = -1;
    for (int it = 0; it < SH_MAX_RAYS; ++it) {
        if (known == 0) {
            ray_nearest(c, cur.o, cur.d, 0.0f, cur.ig, &h);
            SH_NOTE(c, 1, cur.o, cur.d, &h);
        }
        known = 0;
        int next = 0;
        if (h.kind == 0) {
            float s[3];
            SH_SKY(cur.d, c->nadir, c->zenith, s);
            sh_add(acc, cur.w, s);
        } else if (h.kind == 2) {
            float s[3];
            sh_wall_colour(c, h.axis, s);
            sh_add(acc, cur.w, s);
        } else if (cur.level > max_level) {
            sh_add(acc, cur.w, c->liquid);
        } else {
            float x[3], n[3];
            for (int a = 0; a < 3; ++a) x[a] = cur.o[a] + h.t * cur.d[a];
            const int fb = sh_hit_normal(c, h.cell, x, cur.d, n);
            SH_NOTE_SURFACE(c, fb);
            Optics op;
            optics_hit(cur.d, n, c->index, &op);
            const float wt = cur.w * (1.0f - op.R);
            const float wr = cur.w * op.R;
            const int lv = cur.level + 1;
            float xin[3], xout[3];
            sh_starts(c, &h, x, cur.d, xin, xout);
            RayItem tr;
            tr = cur;
            int have_t = 0;
            if (op.inside == 0) {
                if (op.refracted != 0) {
                    RayHit e;
                    const int igh[4] = {h.cell[0], h.cell[1], h.cell[2], h.tri};
                    ray_nearest(c, xout, op.t, 0.0f, igh, &e);
                    SH_NOTE(c, 1, xout, op.t, &e);
                    float s[3];
                    if (e.kind == 0) {
                        SH_SKY(op.t, c->nadir, c->zenith, s);
                        sh_add(acc, wt, s);
                    } else if (e.kind == 2) {
                        sh_wall_colour(c, e.axis, s);
                        sh_add(acc, wt, s);
                    } else {
                        float xe[3], ne[3];
                        for (int a = 0; a < 3; ++a) xe[a] = xout[a] + e.t * op.t[a];
                        const int fe = sh_hit_normal(c, e.cell, xe, op.t, ne);
                        SH_NOTE_SURFACE(c, fe);
                        Optics oe;
                        optics_hit(op.t, ne, c->index, &oe);
                        if (oe.refracted != 0) {
                            float xei[3], xeo[3];
                            sh_starts(c, &e, xe, op.t, xei, xeo);
                            sh_set_item(&tr, xeo, oe.t, wt, lv, &e);
                            have_t = 1;
                        } else {
                            sh_add(acc, wt, c->liquid);
                        }
                    }
                }
            } else if (op.refracted != 0) {
                sh_set_item(&tr, xout, op.t, wt, lv, &h);
                have_t = 1;
            }
            if (have_t != 0 && sp < SH_STACK) st[sp++] = tr;
            sh_set_item(&cur, xin, op.refl, wr, lv, &h);
            next = 1;
        }
        if (next == 0) {
            if (sp == 0) break;
            cur = st[--sp];
        }
    }
    rgb[0] = acc[0];
    rgb[1] = acc[1];
    rgb[2] = acc[2];
}

SH_FN SH_UINT ray_trace_primary(const RayCtx* c, const float* o, const float* d, const float t0, float* rgb)
{
    RayHit h;
    const int none[4] = {-1, -1, -1, -1};
    ray_nearest(c, o, d, t0, none, &h);
    SH_NOTE(c, 0, o, d, &h);
    if (h.kind == 0) return 0xFFFFFFFFu;
    ray_shade(c, o, d, &h, rgb);
    return SH_BITS(t0 + h.t);
}

#ifdef __cplusplus
#undef SH_FN
#undef SH_UINT
#undef SH_INF
#undef SH_ISINF
#undef SH_FMIN
#undef SH_BITS
#undef SH_FROM_BITS
#undef SH_NIBBLE
#undef SH_EDGE_CORNER
#undef SH_VERTEX_T
#undef SH_VERTEX
#undef SH_CUBE
#undef SH_SKY
#undef SH_FLAT
#undef SH_HAS_WALL
#undef SH_HAS_ISO
#undef SH_SQRT
#undef SH_OFFSET_ON
#undef SH_NOTE
#undef SH_CORNERS
#undef SH_TRIANGLE
#undef SH_NOTE_SURFACE
#undef SH_MAX_DEPTH
#undef SH_STACK
#undef SH_MAX_RAYS
}
#include "render/ray/host_trace.hpp"
#endif
