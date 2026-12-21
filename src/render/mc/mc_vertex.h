#ifndef TURBOLBM_RENDER_MC_MC_VERTEX_H
#define TURBOLBM_RENDER_MC_MC_VERTEX_H

#ifdef __OPENCL_VERSION__
#define TURBOLBM_MC_FN static inline
#define TURBOLBM_MC_BEGIN_NS
#define TURBOLBM_MC_END_NS
#define TURBOLBM_MC_ARR8(a) const float* a
#else
#define TURBOLBM_MC_FN inline
#define TURBOLBM_MC_BEGIN_NS namespace turbolbm::render::mc {
#define TURBOLBM_MC_END_NS }
#define TURBOLBM_MC_ARR8(a) const float(&a)[8]
#endif

TURBOLBM_MC_BEGIN_NS

typedef struct McVertex {
    float x, y, z;
} McVertex;

TURBOLBM_MC_FN int mc_inside(float value, float iso) { return value >= iso; }

TURBOLBM_MC_FN unsigned mc_cube_index(TURBOLBM_MC_ARR8(v), float iso) {
    return (unsigned)(v[0] >= iso) | ((unsigned)(v[1] >= iso) << 1) | ((unsigned)(v[2] >= iso) << 2) | ((unsigned)(v[3] >= iso) << 3) | ((unsigned)(v[4] >= iso) << 4) |
           ((unsigned)(v[5] >= iso) << 5) | ((unsigned)(v[6] >= iso) << 6) | ((unsigned)(v[7] >= iso) << 7);
}

TURBOLBM_MC_FN McVertex mc_vertex(int ax, int ay, int az, float va, int bx, int by, int bz, float vb, float iso) {
    const int swap = (bz < az) || (bz == az && (by < ay || (by == ay && bx < ax)));
    const int lx = swap ? bx : ax, ly = swap ? by : ay, lz = swap ? bz : az;
    const int hx = swap ? ax : bx, hy = swap ? ay : by, hz = swap ? az : bz;
    const float vl = swap ? vb : va, vh = swap ? va : vb;
    const float t = (iso - vl) / (vh - vl);
    McVertex r;
    r.x = (float)lx + t * ((float)hx - (float)lx);
    r.y = (float)ly + t * ((float)hy - (float)ly);
    r.z = (float)lz + t * ((float)hz - (float)lz);
    return r;
}

TURBOLBM_MC_END_NS

#endif
