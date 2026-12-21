/* reference emission of streaming.inplace for set f: D3Q19, padded block 6x5x4, split none */
/* ---- test shims, NOT part of the emission (supplied by the accessor and cell-type packages) ---- */
typedef uint index_t;
typedef uchar celltype_t;
typedef float turbolbm_f_t;
#define KIND_FLUID 0u
#define CELL_KIND(c) ((uint)(c) & 7u)
#define CELL_HAS_wall_adjacent(c) (((uint)(c) & 8u) != 0u)
#define WALL_ADJACENT_BIT ((celltype_t)8u)
#define CELL_HAS(c, group) CELL_HAS_##group(c)
static inline float turbolbm_load(global const turbolbm_f_t* b, const ulong a) { return b[a]; }
static inline void turbolbm_store(global turbolbm_f_t* b, const ulong a, const float v) { b[a] = v; }
/* ---- emission ---- */
static inline bool f_wall_like(const celltype_t c) { return (CELL_KIND(c) != KIND_FLUID); }
static inline bool f_updated(const celltype_t c) { return (CELL_KIND(c) == KIND_FLUID); }
static inline void f_neighbours(const index_t n, index_t nb[19]) {
    const index_t x = n % 6u, y = (n / 6u) % 5u, z = n / 30u;
    const index_t x0 = x, xp = ((x == 5u) ? 0u : x + 1u), xm = ((x == 0u) ? 5u : x - 1u);
    const index_t y0 = y * 6u, yp = ((y == 4u) ? 0u : y + 1u) * 6u, ym = ((y == 0u) ? 4u : y - 1u) * 6u;
    const index_t z0 = z * 30u, zp = ((z == 3u) ? 0u : z + 1u) * 30u, zm = ((z == 0u) ? 3u : z - 1u) * 30u;
    nb[0] = x0 + y0 + z0;  /* c = (+0,+0,+0) */
    nb[1] = xp + y0 + z0;  /* c = (+1,+0,+0) */
    nb[2] = xm + y0 + z0;  /* c = (-1,+0,+0) */
    nb[3] = x0 + yp + z0;  /* c = (+0,+1,+0) */
    nb[4] = x0 + ym + z0;  /* c = (+0,-1,+0) */
    nb[5] = x0 + y0 + zp;  /* c = (+0,+0,+1) */
    nb[6] = x0 + y0 + zm;  /* c = (+0,+0,-1) */
    nb[7] = xp + yp + z0;  /* c = (+1,+1,+0) */
    nb[8] = xm + ym + z0;  /* c = (-1,-1,+0) */
    nb[9] = xp + y0 + zp;  /* c = (+1,+0,+1) */
    nb[10] = xm + y0 + zm;  /* c = (-1,+0,-1) */
    nb[11] = x0 + yp + zp;  /* c = (+0,+1,+1) */
    nb[12] = x0 + ym + zm;  /* c = (+0,-1,-1) */
    nb[13] = xp + ym + z0;  /* c = (+1,-1,+0) */
    nb[14] = xm + yp + z0;  /* c = (-1,+1,+0) */
    nb[15] = xp + y0 + zm;  /* c = (+1,+0,-1) */
    nb[16] = xm + y0 + zp;  /* c = (-1,+0,+1) */
    nb[17] = x0 + yp + zm;  /* c = (+0,+1,-1) */
    nb[18] = x0 + ym + zp;  /* c = (+0,-1,+1) */
}
static inline void f_load_in(global const turbolbm_f_t* restrict fbuf, const index_t n, const uint parity, float pop[19]) {
    index_t nb[19]; f_neighbours(n, nb);
    const ulong a1 = parity ? 120ul : 240ul, b1 = parity ? 240ul : 120ul;  /* s_p(1)*N', s_p(2)*N' */
    const ulong a3 = parity ? 360ul : 480ul, b3 = parity ? 480ul : 360ul;  /* s_p(3)*N', s_p(4)*N' */
    const ulong a5 = parity ? 600ul : 720ul, b5 = parity ? 720ul : 600ul;  /* s_p(5)*N', s_p(6)*N' */
    const ulong a7 = parity ? 840ul : 960ul, b7 = parity ? 960ul : 840ul;  /* s_p(7)*N', s_p(8)*N' */
    const ulong a9 = parity ? 1080ul : 1200ul, b9 = parity ? 1200ul : 1080ul;  /* s_p(9)*N', s_p(10)*N' */
    const ulong a11 = parity ? 1320ul : 1440ul, b11 = parity ? 1440ul : 1320ul;  /* s_p(11)*N', s_p(12)*N' */
    const ulong a13 = parity ? 1560ul : 1680ul, b13 = parity ? 1680ul : 1560ul;  /* s_p(13)*N', s_p(14)*N' */
    const ulong a15 = parity ? 1800ul : 1920ul, b15 = parity ? 1920ul : 1800ul;  /* s_p(15)*N', s_p(16)*N' */
    const ulong a17 = parity ? 2040ul : 2160ul, b17 = parity ? 2160ul : 2040ul;  /* s_p(17)*N', s_p(18)*N' */
    pop[0] = turbolbm_load(fbuf, (ulong)n);
    pop[1] = turbolbm_load(fbuf, (ulong)n + a1);
    pop[2] = turbolbm_load(fbuf, (ulong)nb[1] + b1);
    pop[3] = turbolbm_load(fbuf, (ulong)n + a3);
    pop[4] = turbolbm_load(fbuf, (ulong)nb[3] + b3);
    pop[5] = turbolbm_load(fbuf, (ulong)n + a5);
    pop[6] = turbolbm_load(fbuf, (ulong)nb[5] + b5);
    pop[7] = turbolbm_load(fbuf, (ulong)n + a7);
    pop[8] = turbolbm_load(fbuf, (ulong)nb[7] + b7);
    pop[9] = turbolbm_load(fbuf, (ulong)n + a9);
    pop[10] = turbolbm_load(fbuf, (ulong)nb[9] + b9);
    pop[11] = turbolbm_load(fbuf, (ulong)n + a11);
    pop[12] = turbolbm_load(fbuf, (ulong)nb[11] + b11);
    pop[13] = turbolbm_load(fbuf, (ulong)n + a13);
    pop[14] = turbolbm_load(fbuf, (ulong)nb[13] + b13);
    pop[15] = turbolbm_load(fbuf, (ulong)n + a15);
    pop[16] = turbolbm_load(fbuf, (ulong)nb[15] + b15);
    pop[17] = turbolbm_load(fbuf, (ulong)n + a17);
    pop[18] = turbolbm_load(fbuf, (ulong)nb[17] + b17);
}
/* stage 12, reflect = implicit */
static inline void f_store_implicit(global turbolbm_f_t* restrict fbuf, global const celltype_t* restrict ct, const index_t n, const uint parity, const celltype_t celltype, const float pop[19]) {
    index_t nb[19]; f_neighbours(n, nb);
    const ulong a1 = parity ? 120ul : 240ul, b1 = parity ? 240ul : 120ul;  /* s_p(1)*N', s_p(2)*N' */
    const ulong a3 = parity ? 360ul : 480ul, b3 = parity ? 480ul : 360ul;  /* s_p(3)*N', s_p(4)*N' */
    const ulong a5 = parity ? 600ul : 720ul, b5 = parity ? 720ul : 600ul;  /* s_p(5)*N', s_p(6)*N' */
    const ulong a7 = parity ? 840ul : 960ul, b7 = parity ? 960ul : 840ul;  /* s_p(7)*N', s_p(8)*N' */
    const ulong a9 = parity ? 1080ul : 1200ul, b9 = parity ? 1200ul : 1080ul;  /* s_p(9)*N', s_p(10)*N' */
    const ulong a11 = parity ? 1320ul : 1440ul, b11 = parity ? 1440ul : 1320ul;  /* s_p(11)*N', s_p(12)*N' */
    const ulong a13 = parity ? 1560ul : 1680ul, b13 = parity ? 1680ul : 1560ul;  /* s_p(13)*N', s_p(14)*N' */
    const ulong a15 = parity ? 1800ul : 1920ul, b15 = parity ? 1920ul : 1800ul;  /* s_p(15)*N', s_p(16)*N' */
    const ulong a17 = parity ? 2040ul : 2160ul, b17 = parity ? 2160ul : 2040ul;  /* s_p(17)*N', s_p(18)*N' */
    turbolbm_store(fbuf, (ulong)n, pop[0]);
    turbolbm_store(fbuf, (ulong)nb[1] + b1, pop[1]);
    turbolbm_store(fbuf, (ulong)n + a1, pop[2]);
    turbolbm_store(fbuf, (ulong)nb[3] + b3, pop[3]);
    turbolbm_store(fbuf, (ulong)n + a3, pop[4]);
    turbolbm_store(fbuf, (ulong)nb[5] + b5, pop[5]);
    turbolbm_store(fbuf, (ulong)n + a5, pop[6]);
    turbolbm_store(fbuf, (ulong)nb[7] + b7, pop[7]);
    turbolbm_store(fbuf, (ulong)n + a7, pop[8]);
    turbolbm_store(fbuf, (ulong)nb[9] + b9, pop[9]);
    turbolbm_store(fbuf, (ulong)n + a9, pop[10]);
    turbolbm_store(fbuf, (ulong)nb[11] + b11, pop[11]);
    turbolbm_store(fbuf, (ulong)n + a11, pop[12]);
    turbolbm_store(fbuf, (ulong)nb[13] + b13, pop[13]);
    turbolbm_store(fbuf, (ulong)n + a13, pop[14]);
    turbolbm_store(fbuf, (ulong)nb[15] + b15, pop[15]);
    turbolbm_store(fbuf, (ulong)n + a15, pop[16]);
    turbolbm_store(fbuf, (ulong)nb[17] + b17, pop[17]);
    turbolbm_store(fbuf, (ulong)n + a17, pop[18]);
}
/* stage 12, reflect = one_step */
static inline void f_store_one_step(global turbolbm_f_t* restrict fbuf, global const celltype_t* restrict ct, const index_t n, const uint parity, const celltype_t celltype, const float pop[19]) {
    index_t nb[19]; f_neighbours(n, nb);
    const ulong a1 = parity ? 120ul : 240ul, b1 = parity ? 240ul : 120ul;  /* s_p(1)*N', s_p(2)*N' */
    const ulong a3 = parity ? 360ul : 480ul, b3 = parity ? 480ul : 360ul;  /* s_p(3)*N', s_p(4)*N' */
    const ulong a5 = parity ? 600ul : 720ul, b5 = parity ? 720ul : 600ul;  /* s_p(5)*N', s_p(6)*N' */
    const ulong a7 = parity ? 840ul : 960ul, b7 = parity ? 960ul : 840ul;  /* s_p(7)*N', s_p(8)*N' */
    const ulong a9 = parity ? 1080ul : 1200ul, b9 = parity ? 1200ul : 1080ul;  /* s_p(9)*N', s_p(10)*N' */
    const ulong a11 = parity ? 1320ul : 1440ul, b11 = parity ? 1440ul : 1320ul;  /* s_p(11)*N', s_p(12)*N' */
    const ulong a13 = parity ? 1560ul : 1680ul, b13 = parity ? 1680ul : 1560ul;  /* s_p(13)*N', s_p(14)*N' */
    const ulong a15 = parity ? 1800ul : 1920ul, b15 = parity ? 1920ul : 1800ul;  /* s_p(15)*N', s_p(16)*N' */
    const ulong a17 = parity ? 2040ul : 2160ul, b17 = parity ? 2160ul : 2040ul;  /* s_p(17)*N', s_p(18)*N' */
    if (CELL_HAS(celltype, wall_adjacent)) {
        turbolbm_store(fbuf, (ulong)n, pop[0]);
        turbolbm_store(fbuf, (ulong)nb[1] + (f_wall_like(ct[nb[1]]) ? a1 : b1), pop[1]);
        turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[2]]) ? b1 : a1), pop[2]);
        turbolbm_store(fbuf, (ulong)nb[3] + (f_wall_like(ct[nb[3]]) ? a3 : b3), pop[3]);
        turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[4]]) ? b3 : a3), pop[4]);
        turbolbm_store(fbuf, (ulong)nb[5] + (f_wall_like(ct[nb[5]]) ? a5 : b5), pop[5]);
        turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[6]]) ? b5 : a5), pop[6]);
        turbolbm_store(fbuf, (ulong)nb[7] + (f_wall_like(ct[nb[7]]) ? a7 : b7), pop[7]);
        turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[8]]) ? b7 : a7), pop[8]);
        turbolbm_store(fbuf, (ulong)nb[9] + (f_wall_like(ct[nb[9]]) ? a9 : b9), pop[9]);
        turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[10]]) ? b9 : a9), pop[10]);
        turbolbm_store(fbuf, (ulong)nb[11] + (f_wall_like(ct[nb[11]]) ? a11 : b11), pop[11]);
        turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[12]]) ? b11 : a11), pop[12]);
        turbolbm_store(fbuf, (ulong)nb[13] + (f_wall_like(ct[nb[13]]) ? a13 : b13), pop[13]);
        turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[14]]) ? b13 : a13), pop[14]);
        turbolbm_store(fbuf, (ulong)nb[15] + (f_wall_like(ct[nb[15]]) ? a15 : b15), pop[15]);
        turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[16]]) ? b15 : a15), pop[16]);
        turbolbm_store(fbuf, (ulong)nb[17] + (f_wall_like(ct[nb[17]]) ? a17 : b17), pop[17]);
        turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[18]]) ? b17 : a17), pop[18]);
    } else {
        turbolbm_store(fbuf, (ulong)n, pop[0]);
        turbolbm_store(fbuf, (ulong)nb[1] + b1, pop[1]);
        turbolbm_store(fbuf, (ulong)n + a1, pop[2]);
        turbolbm_store(fbuf, (ulong)nb[3] + b3, pop[3]);
        turbolbm_store(fbuf, (ulong)n + a3, pop[4]);
        turbolbm_store(fbuf, (ulong)nb[5] + b5, pop[5]);
        turbolbm_store(fbuf, (ulong)n + a5, pop[6]);
        turbolbm_store(fbuf, (ulong)nb[7] + b7, pop[7]);
        turbolbm_store(fbuf, (ulong)n + a7, pop[8]);
        turbolbm_store(fbuf, (ulong)nb[9] + b9, pop[9]);
        turbolbm_store(fbuf, (ulong)n + a9, pop[10]);
        turbolbm_store(fbuf, (ulong)nb[11] + b11, pop[11]);
        turbolbm_store(fbuf, (ulong)n + a11, pop[12]);
        turbolbm_store(fbuf, (ulong)nb[13] + b13, pop[13]);
        turbolbm_store(fbuf, (ulong)n + a13, pop[14]);
        turbolbm_store(fbuf, (ulong)nb[15] + b15, pop[15]);
        turbolbm_store(fbuf, (ulong)n + a15, pop[16]);
        turbolbm_store(fbuf, (ulong)nb[17] + b17, pop[17]);
        turbolbm_store(fbuf, (ulong)n + a17, pop[18]);
    }
}
/* store_out, reflect = one_step: redirection always evaluated (tag may be stale or absent) */
static inline void f_store_out_one_step(global turbolbm_f_t* restrict fbuf, global const celltype_t* restrict ct, const index_t n, const uint parity, const float pop[19]) {
    index_t nb[19]; f_neighbours(n, nb);
    const ulong a1 = parity ? 120ul : 240ul, b1 = parity ? 240ul : 120ul;  /* s_p(1)*N', s_p(2)*N' */
    const ulong a3 = parity ? 360ul : 480ul, b3 = parity ? 480ul : 360ul;  /* s_p(3)*N', s_p(4)*N' */
    const ulong a5 = parity ? 600ul : 720ul, b5 = parity ? 720ul : 600ul;  /* s_p(5)*N', s_p(6)*N' */
    const ulong a7 = parity ? 840ul : 960ul, b7 = parity ? 960ul : 840ul;  /* s_p(7)*N', s_p(8)*N' */
    const ulong a9 = parity ? 1080ul : 1200ul, b9 = parity ? 1200ul : 1080ul;  /* s_p(9)*N', s_p(10)*N' */
    const ulong a11 = parity ? 1320ul : 1440ul, b11 = parity ? 1440ul : 1320ul;  /* s_p(11)*N', s_p(12)*N' */
    const ulong a13 = parity ? 1560ul : 1680ul, b13 = parity ? 1680ul : 1560ul;  /* s_p(13)*N', s_p(14)*N' */
    const ulong a15 = parity ? 1800ul : 1920ul, b15 = parity ? 1920ul : 1800ul;  /* s_p(15)*N', s_p(16)*N' */
    const ulong a17 = parity ? 2040ul : 2160ul, b17 = parity ? 2160ul : 2040ul;  /* s_p(17)*N', s_p(18)*N' */
    turbolbm_store(fbuf, (ulong)n, pop[0]);
    turbolbm_store(fbuf, (ulong)nb[1] + (f_wall_like(ct[nb[1]]) ? a1 : b1), pop[1]);
    turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[2]]) ? b1 : a1), pop[2]);
    turbolbm_store(fbuf, (ulong)nb[3] + (f_wall_like(ct[nb[3]]) ? a3 : b3), pop[3]);
    turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[4]]) ? b3 : a3), pop[4]);
    turbolbm_store(fbuf, (ulong)nb[5] + (f_wall_like(ct[nb[5]]) ? a5 : b5), pop[5]);
    turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[6]]) ? b5 : a5), pop[6]);
    turbolbm_store(fbuf, (ulong)nb[7] + (f_wall_like(ct[nb[7]]) ? a7 : b7), pop[7]);
    turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[8]]) ? b7 : a7), pop[8]);
    turbolbm_store(fbuf, (ulong)nb[9] + (f_wall_like(ct[nb[9]]) ? a9 : b9), pop[9]);
    turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[10]]) ? b9 : a9), pop[10]);
    turbolbm_store(fbuf, (ulong)nb[11] + (f_wall_like(ct[nb[11]]) ? a11 : b11), pop[11]);
    turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[12]]) ? b11 : a11), pop[12]);
    turbolbm_store(fbuf, (ulong)nb[13] + (f_wall_like(ct[nb[13]]) ? a13 : b13), pop[13]);
    turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[14]]) ? b13 : a13), pop[14]);
    turbolbm_store(fbuf, (ulong)nb[15] + (f_wall_like(ct[nb[15]]) ? a15 : b15), pop[15]);
    turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[16]]) ? b15 : a15), pop[16]);
    turbolbm_store(fbuf, (ulong)nb[17] + (f_wall_like(ct[nb[17]]) ? a17 : b17), pop[17]);
    turbolbm_store(fbuf, (ulong)n + (f_wall_like(ct[nb[18]]) ? b17 : a17), pop[18]);
}
static inline void f_store_out_implicit(global turbolbm_f_t* restrict fbuf, global const celltype_t* restrict ct, const index_t n, const uint parity, const float pop[19]) {
    index_t nb[19]; f_neighbours(n, nb);
    const ulong a1 = parity ? 120ul : 240ul, b1 = parity ? 240ul : 120ul;  /* s_p(1)*N', s_p(2)*N' */
    const ulong a3 = parity ? 360ul : 480ul, b3 = parity ? 480ul : 360ul;  /* s_p(3)*N', s_p(4)*N' */
    const ulong a5 = parity ? 600ul : 720ul, b5 = parity ? 720ul : 600ul;  /* s_p(5)*N', s_p(6)*N' */
    const ulong a7 = parity ? 840ul : 960ul, b7 = parity ? 960ul : 840ul;  /* s_p(7)*N', s_p(8)*N' */
    const ulong a9 = parity ? 1080ul : 1200ul, b9 = parity ? 1200ul : 1080ul;  /* s_p(9)*N', s_p(10)*N' */
    const ulong a11 = parity ? 1320ul : 1440ul, b11 = parity ? 1440ul : 1320ul;  /* s_p(11)*N', s_p(12)*N' */
    const ulong a13 = parity ? 1560ul : 1680ul, b13 = parity ? 1680ul : 1560ul;  /* s_p(13)*N', s_p(14)*N' */
    const ulong a15 = parity ? 1800ul : 1920ul, b15 = parity ? 1920ul : 1800ul;  /* s_p(15)*N', s_p(16)*N' */
    const ulong a17 = parity ? 2040ul : 2160ul, b17 = parity ? 2160ul : 2040ul;  /* s_p(17)*N', s_p(18)*N' */
    turbolbm_store(fbuf, (ulong)n, pop[0]);
    turbolbm_store(fbuf, (ulong)nb[1] + b1, pop[1]);
    turbolbm_store(fbuf, (ulong)n + a1, pop[2]);
    turbolbm_store(fbuf, (ulong)nb[3] + b3, pop[3]);
    turbolbm_store(fbuf, (ulong)n + a3, pop[4]);
    turbolbm_store(fbuf, (ulong)nb[5] + b5, pop[5]);
    turbolbm_store(fbuf, (ulong)n + a5, pop[6]);
    turbolbm_store(fbuf, (ulong)nb[7] + b7, pop[7]);
    turbolbm_store(fbuf, (ulong)n + a7, pop[8]);
    turbolbm_store(fbuf, (ulong)nb[9] + b9, pop[9]);
    turbolbm_store(fbuf, (ulong)n + a9, pop[10]);
    turbolbm_store(fbuf, (ulong)nb[11] + b11, pop[11]);
    turbolbm_store(fbuf, (ulong)n + a11, pop[12]);
    turbolbm_store(fbuf, (ulong)nb[13] + b13, pop[13]);
    turbolbm_store(fbuf, (ulong)n + a13, pop[14]);
    turbolbm_store(fbuf, (ulong)nb[15] + b15, pop[15]);
    turbolbm_store(fbuf, (ulong)n + a15, pop[16]);
    turbolbm_store(fbuf, (ulong)nb[17] + b17, pop[17]);
    turbolbm_store(fbuf, (ulong)n + a17, pop[18]);
}
/* load_out(n, parity): store table at parity 1 - parity; s_{1-p}(i) = s_p(ibar), so the a/b roles swap */
static inline void f_load_out_one_step(global const turbolbm_f_t* restrict fbuf, global const celltype_t* restrict ct, const index_t n, const uint parity, float pop[19]) {
    index_t nb[19]; f_neighbours(n, nb);
    const ulong a1 = parity ? 120ul : 240ul, b1 = parity ? 240ul : 120ul;  /* s_p(1)*N', s_p(2)*N' */
    const ulong a3 = parity ? 360ul : 480ul, b3 = parity ? 480ul : 360ul;  /* s_p(3)*N', s_p(4)*N' */
    const ulong a5 = parity ? 600ul : 720ul, b5 = parity ? 720ul : 600ul;  /* s_p(5)*N', s_p(6)*N' */
    const ulong a7 = parity ? 840ul : 960ul, b7 = parity ? 960ul : 840ul;  /* s_p(7)*N', s_p(8)*N' */
    const ulong a9 = parity ? 1080ul : 1200ul, b9 = parity ? 1200ul : 1080ul;  /* s_p(9)*N', s_p(10)*N' */
    const ulong a11 = parity ? 1320ul : 1440ul, b11 = parity ? 1440ul : 1320ul;  /* s_p(11)*N', s_p(12)*N' */
    const ulong a13 = parity ? 1560ul : 1680ul, b13 = parity ? 1680ul : 1560ul;  /* s_p(13)*N', s_p(14)*N' */
    const ulong a15 = parity ? 1800ul : 1920ul, b15 = parity ? 1920ul : 1800ul;  /* s_p(15)*N', s_p(16)*N' */
    const ulong a17 = parity ? 2040ul : 2160ul, b17 = parity ? 2160ul : 2040ul;  /* s_p(17)*N', s_p(18)*N' */
    pop[0] = turbolbm_load(fbuf, (ulong)n);
    pop[1] = turbolbm_load(fbuf, (ulong)nb[1] + (f_wall_like(ct[nb[1]]) ? b1 : a1));
    pop[2] = turbolbm_load(fbuf, (ulong)n + (f_wall_like(ct[nb[2]]) ? a1 : b1));
    pop[3] = turbolbm_load(fbuf, (ulong)nb[3] + (f_wall_like(ct[nb[3]]) ? b3 : a3));
    pop[4] = turbolbm_load(fbuf, (ulong)n + (f_wall_like(ct[nb[4]]) ? a3 : b3));
    pop[5] = turbolbm_load(fbuf, (ulong)nb[5] + (f_wall_like(ct[nb[5]]) ? b5 : a5));
    pop[6] = turbolbm_load(fbuf, (ulong)n + (f_wall_like(ct[nb[6]]) ? a5 : b5));
    pop[7] = turbolbm_load(fbuf, (ulong)nb[7] + (f_wall_like(ct[nb[7]]) ? b7 : a7));
    pop[8] = turbolbm_load(fbuf, (ulong)n + (f_wall_like(ct[nb[8]]) ? a7 : b7));
    pop[9] = turbolbm_load(fbuf, (ulong)nb[9] + (f_wall_like(ct[nb[9]]) ? b9 : a9));
    pop[10] = turbolbm_load(fbuf, (ulong)n + (f_wall_like(ct[nb[10]]) ? a9 : b9));
    pop[11] = turbolbm_load(fbuf, (ulong)nb[11] + (f_wall_like(ct[nb[11]]) ? b11 : a11));
    pop[12] = turbolbm_load(fbuf, (ulong)n + (f_wall_like(ct[nb[12]]) ? a11 : b11));
    pop[13] = turbolbm_load(fbuf, (ulong)nb[13] + (f_wall_like(ct[nb[13]]) ? b13 : a13));
    pop[14] = turbolbm_load(fbuf, (ulong)n + (f_wall_like(ct[nb[14]]) ? a13 : b13));
    pop[15] = turbolbm_load(fbuf, (ulong)nb[15] + (f_wall_like(ct[nb[15]]) ? b15 : a15));
    pop[16] = turbolbm_load(fbuf, (ulong)n + (f_wall_like(ct[nb[16]]) ? a15 : b15));
    pop[17] = turbolbm_load(fbuf, (ulong)nb[17] + (f_wall_like(ct[nb[17]]) ? b17 : a17));
    pop[18] = turbolbm_load(fbuf, (ulong)n + (f_wall_like(ct[nb[18]]) ? a17 : b17));
}
kernel void f_tag_wall_adjacent(global const celltype_t* restrict ct, global celltype_t* restrict ct_next) {
    const index_t n = (index_t)get_global_id(0); if (n >= 120u) return;  /* launch mapping: ARCH-48 package */
    const celltype_t c = ct[n]; index_t nb[19]; f_neighbours(n, nb);
    const bool any = f_wall_like(ct[nb[1]])
        || f_wall_like(ct[nb[2]])
        || f_wall_like(ct[nb[3]])
        || f_wall_like(ct[nb[4]])
        || f_wall_like(ct[nb[5]])
        || f_wall_like(ct[nb[6]])
        || f_wall_like(ct[nb[7]])
        || f_wall_like(ct[nb[8]])
        || f_wall_like(ct[nb[9]])
        || f_wall_like(ct[nb[10]])
        || f_wall_like(ct[nb[11]])
        || f_wall_like(ct[nb[12]])
        || f_wall_like(ct[nb[13]])
        || f_wall_like(ct[nb[14]])
        || f_wall_like(ct[nb[15]])
        || f_wall_like(ct[nb[16]])
        || f_wall_like(ct[nb[17]])
        || f_wall_like(ct[nb[18]]);
    ct_next[n] = (f_updated(c) && any) ? (celltype_t)(c | WALL_ADJACENT_BIT) : (celltype_t)(c & (celltype_t)~WALL_ADJACENT_BIT);
}
kernel void f_tagperm_step_one_step(global turbolbm_f_t* restrict fbuf, global const celltype_t* restrict ct, const uint parity) {
    const index_t n = (index_t)get_global_id(0); if (n >= 120u) return;
    const celltype_t celltype = ct[n];
    /* 1 guard */ if (!f_updated(celltype)) return;
    float pop[19];
    /* 2 load  */ f_load_in(fbuf, n, parity, pop);
    /* 12 store */ f_store_one_step(fbuf, ct, n, parity, celltype, pop);
}
kernel void f_tagperm_step_implicit(global turbolbm_f_t* restrict fbuf, global const celltype_t* restrict ct, const uint parity) {
    const index_t n = (index_t)get_global_id(0); if (n >= 120u) return;
    const celltype_t celltype = ct[n];
    /* 1 guard */ if (!f_updated(celltype)) return;
    float pop[19];
    /* 2 load  */ f_load_in(fbuf, n, parity, pop);
    /* 12 store */ f_store_implicit(fbuf, ct, n, parity, celltype, pop);
}
/* stand-in for the assembler-supplied equilibrium of the prepared moments: the tag 1 + 19 m + k */
static inline void f_prepared_feq(const index_t m, float e[19]) { for (int k = 0; k < 19; ++k) e[k] = (float)(1u + 19u * m + (uint)k); }
kernel void f_init_one_step(global turbolbm_f_t* restrict fbuf, global const celltype_t* restrict ct) {
    const index_t n = (index_t)get_global_id(0); if (n >= 120u) return;
    if (!f_updated(ct[n])) return;
    index_t nb[19]; f_neighbours(n, nb);
    float own[19], v[19], e[19]; f_prepared_feq(n, own); v[0] = own[0];
    if (f_updated(ct[nb[1]])) { f_prepared_feq(nb[1], e); v[1] = e[1]; } else { v[1] = own[1]; }
    if (f_updated(ct[nb[2]])) { f_prepared_feq(nb[2], e); v[2] = e[2]; } else { v[2] = own[2]; }
    if (f_updated(ct[nb[3]])) { f_prepared_feq(nb[3], e); v[3] = e[3]; } else { v[3] = own[3]; }
    if (f_updated(ct[nb[4]])) { f_prepared_feq(nb[4], e); v[4] = e[4]; } else { v[4] = own[4]; }
    if (f_updated(ct[nb[5]])) { f_prepared_feq(nb[5], e); v[5] = e[5]; } else { v[5] = own[5]; }
    if (f_updated(ct[nb[6]])) { f_prepared_feq(nb[6], e); v[6] = e[6]; } else { v[6] = own[6]; }
    if (f_updated(ct[nb[7]])) { f_prepared_feq(nb[7], e); v[7] = e[7]; } else { v[7] = own[7]; }
    if (f_updated(ct[nb[8]])) { f_prepared_feq(nb[8], e); v[8] = e[8]; } else { v[8] = own[8]; }
    if (f_updated(ct[nb[9]])) { f_prepared_feq(nb[9], e); v[9] = e[9]; } else { v[9] = own[9]; }
    if (f_updated(ct[nb[10]])) { f_prepared_feq(nb[10], e); v[10] = e[10]; } else { v[10] = own[10]; }
    if (f_updated(ct[nb[11]])) { f_prepared_feq(nb[11], e); v[11] = e[11]; } else { v[11] = own[11]; }
    if (f_updated(ct[nb[12]])) { f_prepared_feq(nb[12], e); v[12] = e[12]; } else { v[12] = own[12]; }
    if (f_updated(ct[nb[13]])) { f_prepared_feq(nb[13], e); v[13] = e[13]; } else { v[13] = own[13]; }
    if (f_updated(ct[nb[14]])) { f_prepared_feq(nb[14], e); v[14] = e[14]; } else { v[14] = own[14]; }
    if (f_updated(ct[nb[15]])) { f_prepared_feq(nb[15], e); v[15] = e[15]; } else { v[15] = own[15]; }
    if (f_updated(ct[nb[16]])) { f_prepared_feq(nb[16], e); v[16] = e[16]; } else { v[16] = own[16]; }
    if (f_updated(ct[nb[17]])) { f_prepared_feq(nb[17], e); v[17] = e[17]; } else { v[17] = own[17]; }
    if (f_updated(ct[nb[18]])) { f_prepared_feq(nb[18], e); v[18] = e[18]; } else { v[18] = own[18]; }
    f_store_out_one_step(fbuf, ct, n, 1u, v);
}
kernel void f_init_implicit(global turbolbm_f_t* restrict fbuf, global const celltype_t* restrict ct) {
    const index_t n = (index_t)get_global_id(0); if (n >= 120u) return;
    if (!f_updated(ct[n])) return;
    index_t nb[19]; f_neighbours(n, nb);
    float own[19], v[19], e[19]; f_prepared_feq(n, own); v[0] = own[0];
    if (f_updated(ct[nb[1]])) { f_prepared_feq(nb[1], e); v[1] = e[1]; } else { v[1] = own[1]; }
    if (f_updated(ct[nb[2]])) { f_prepared_feq(nb[2], e); v[2] = e[2]; } else { v[2] = own[2]; }
    if (f_updated(ct[nb[3]])) { f_prepared_feq(nb[3], e); v[3] = e[3]; } else { v[3] = own[3]; }
    if (f_updated(ct[nb[4]])) { f_prepared_feq(nb[4], e); v[4] = e[4]; } else { v[4] = own[4]; }
    if (f_updated(ct[nb[5]])) { f_prepared_feq(nb[5], e); v[5] = e[5]; } else { v[5] = own[5]; }
    if (f_updated(ct[nb[6]])) { f_prepared_feq(nb[6], e); v[6] = e[6]; } else { v[6] = own[6]; }
    if (f_updated(ct[nb[7]])) { f_prepared_feq(nb[7], e); v[7] = e[7]; } else { v[7] = own[7]; }
    if (f_updated(ct[nb[8]])) { f_prepared_feq(nb[8], e); v[8] = e[8]; } else { v[8] = own[8]; }
    if (f_updated(ct[nb[9]])) { f_prepared_feq(nb[9], e); v[9] = e[9]; } else { v[9] = own[9]; }
    if (f_updated(ct[nb[10]])) { f_prepared_feq(nb[10], e); v[10] = e[10]; } else { v[10] = own[10]; }
    if (f_updated(ct[nb[11]])) { f_prepared_feq(nb[11], e); v[11] = e[11]; } else { v[11] = own[11]; }
    if (f_updated(ct[nb[12]])) { f_prepared_feq(nb[12], e); v[12] = e[12]; } else { v[12] = own[12]; }
    if (f_updated(ct[nb[13]])) { f_prepared_feq(nb[13], e); v[13] = e[13]; } else { v[13] = own[13]; }
    if (f_updated(ct[nb[14]])) { f_prepared_feq(nb[14], e); v[14] = e[14]; } else { v[14] = own[14]; }
    if (f_updated(ct[nb[15]])) { f_prepared_feq(nb[15], e); v[15] = e[15]; } else { v[15] = own[15]; }
    if (f_updated(ct[nb[16]])) { f_prepared_feq(nb[16], e); v[16] = e[16]; } else { v[16] = own[16]; }
    if (f_updated(ct[nb[17]])) { f_prepared_feq(nb[17], e); v[17] = e[17]; } else { v[17] = own[17]; }
    if (f_updated(ct[nb[18]])) { f_prepared_feq(nb[18], e); v[18] = e[18]; } else { v[18] = own[18]; }
    f_store_out_implicit(fbuf, ct, n, 1u, v);
    if (f_wall_like(ct[nb[1]])) { turbolbm_store(fbuf, (ulong)nb[1] + 120ul, own[1]); turbolbm_store(fbuf, (ulong)nb[1] + 240ul, own[1]); }
    if (f_wall_like(ct[nb[2]])) { turbolbm_store(fbuf, (ulong)n + 120ul, own[2]); turbolbm_store(fbuf, (ulong)n + 240ul, own[2]); }
    if (f_wall_like(ct[nb[3]])) { turbolbm_store(fbuf, (ulong)nb[3] + 360ul, own[3]); turbolbm_store(fbuf, (ulong)nb[3] + 480ul, own[3]); }
    if (f_wall_like(ct[nb[4]])) { turbolbm_store(fbuf, (ulong)n + 360ul, own[4]); turbolbm_store(fbuf, (ulong)n + 480ul, own[4]); }
    if (f_wall_like(ct[nb[5]])) { turbolbm_store(fbuf, (ulong)nb[5] + 600ul, own[5]); turbolbm_store(fbuf, (ulong)nb[5] + 720ul, own[5]); }
    if (f_wall_like(ct[nb[6]])) { turbolbm_store(fbuf, (ulong)n + 600ul, own[6]); turbolbm_store(fbuf, (ulong)n + 720ul, own[6]); }
    if (f_wall_like(ct[nb[7]])) { turbolbm_store(fbuf, (ulong)nb[7] + 840ul, own[7]); turbolbm_store(fbuf, (ulong)nb[7] + 960ul, own[7]); }
    if (f_wall_like(ct[nb[8]])) { turbolbm_store(fbuf, (ulong)n + 840ul, own[8]); turbolbm_store(fbuf, (ulong)n + 960ul, own[8]); }
    if (f_wall_like(ct[nb[9]])) { turbolbm_store(fbuf, (ulong)nb[9] + 1080ul, own[9]); turbolbm_store(fbuf, (ulong)nb[9] + 1200ul, own[9]); }
    if (f_wall_like(ct[nb[10]])) { turbolbm_store(fbuf, (ulong)n + 1080ul, own[10]); turbolbm_store(fbuf, (ulong)n + 1200ul, own[10]); }
    if (f_wall_like(ct[nb[11]])) { turbolbm_store(fbuf, (ulong)nb[11] + 1320ul, own[11]); turbolbm_store(fbuf, (ulong)nb[11] + 1440ul, own[11]); }
    if (f_wall_like(ct[nb[12]])) { turbolbm_store(fbuf, (ulong)n + 1320ul, own[12]); turbolbm_store(fbuf, (ulong)n + 1440ul, own[12]); }
    if (f_wall_like(ct[nb[13]])) { turbolbm_store(fbuf, (ulong)nb[13] + 1560ul, own[13]); turbolbm_store(fbuf, (ulong)nb[13] + 1680ul, own[13]); }
    if (f_wall_like(ct[nb[14]])) { turbolbm_store(fbuf, (ulong)n + 1560ul, own[14]); turbolbm_store(fbuf, (ulong)n + 1680ul, own[14]); }
    if (f_wall_like(ct[nb[15]])) { turbolbm_store(fbuf, (ulong)nb[15] + 1800ul, own[15]); turbolbm_store(fbuf, (ulong)nb[15] + 1920ul, own[15]); }
    if (f_wall_like(ct[nb[16]])) { turbolbm_store(fbuf, (ulong)n + 1800ul, own[16]); turbolbm_store(fbuf, (ulong)n + 1920ul, own[16]); }
    if (f_wall_like(ct[nb[17]])) { turbolbm_store(fbuf, (ulong)nb[17] + 2040ul, own[17]); turbolbm_store(fbuf, (ulong)nb[17] + 2160ul, own[17]); }
    if (f_wall_like(ct[nb[18]])) { turbolbm_store(fbuf, (ulong)n + 2040ul, own[18]); turbolbm_store(fbuf, (ulong)n + 2160ul, own[18]); }
}
