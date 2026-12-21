#include "model/gen_particles/spread_gather.hpp"

#include <string>

#include "model/gen_particles/particle_step.hpp"
#include "model/gen_particles/services.hpp"

namespace turbolbm::model {

namespace {

using A = ArgType;

const char* const kGatherText = R"CL(
static inline int gs_mod(const int v, const int L) { const int r = v % L; return r < 0 ? r + L : r; }

static inline int gs_bins(const int j, const int org, const int G, const int pad, const uint periodic, const int olo, const int ohi, int* out)
{
  int cnt = 0;
  int seen[4];
  for (int o = olo; o <= ohi; ++o) {
    int b = org + j - o;
    if (periodic != 0u) {
      b = gs_mod(b, G);
    } else if (b < 0 || b >= G) {
      continue;
    }
    int dup = 0;
    for (int q = 0; q < cnt; ++q)
      if (seen[q] == b) dup = 1;
    if (dup == 0) {
      seen[cnt] = b;
      out[cnt++] = pad > 0 ? j + pad - o : b;
    }
  }
  return cnt;
}

static inline int gs_match(const int v, const int G, const uint periodic, const int g)
{
  return periodic != 0u ? (gs_mod(v, G) == g) : (v == g);
}

KERNEL void spread_gather(GLOBAL uchar* pb, const uint cap, GLOBAL const uint* bstart, GLOBAL const uint* bslots, const uint nown, const int L0, const int L1, const int L2, const uint pmask,
                          const int olo, const int ohi, const uint rev, const uint ncell%ARGS%)
{
  const uint n = (uint)get_global_id(0);
  if (n >= ncell) return;
  const int x = (int)(n % (uint)L0);
  const int y = (int)((n / (uint)L0) % (uint)L1);
  const int z = (int)(n / ((uint)L0 * (uint)L1));
  gs_ctx cx;
  cx.L[0] = L0;
  cx.L[1] = L1;
  cx.L[2] = L2;
  cx.per = pmask;
%CTX%
  const ulong cell = gs_cell_of(&cx, x, y, z);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
  if (gs_class_of(&cx, cell) == PS_FLUID) {
    int bx[4], by[4], bz[4];
    const int nx = gs_bins(x, gs_org(&cx, 0), gs_glob(&cx, 0), gs_pad(&cx, 0), pmask & 1u, olo, ohi, bx);
    const int ny = gs_bins(y, gs_org(&cx, 1), gs_glob(&cx, 1), gs_pad(&cx, 1), pmask & 2u, olo, ohi, by);
    const int nz = gs_bins(z, gs_org(&cx, 2), gs_glob(&cx, 2), gs_pad(&cx, 2), pmask & 4u, olo, ohi, bz);
    const uint E0 = (uint)(L0 + 2 * gs_pad(&cx, 0)), E1 = (uint)(L1 + 2 * gs_pad(&cx, 1));
    for (int kz = 0; kz < nz; ++kz)
      for (int ky = 0; ky < ny; ++ky)
        for (int kx = 0; kx < nx; ++kx) {
          const uint bin = (uint)bx[kx] + E0 * ((uint)by[ky] + E1 * (uint)bz[kz]);
          const uint first = bstart[bin];
          const uint count = bstart[bin + 1u] - first;
          for (uint q = 0; q < count; ++q) {
            const uint slot = bslots[rev != 0u ? first + count - 1u - q : first + q];
            if (slot < nown && ps_kind(pb, cap)[slot] != (uchar)1) continue;
            const ps_ax_t ax = ps_axis(ps_idx(pb, cap, 0)[slot], as_float(ps_off(pb, cap, 0)[slot]));
            const ps_ax_t ay = ps_axis(ps_idx(pb, cap, 1)[slot], as_float(ps_off(pb, cap, 1)[slot]));
            const ps_ax_t az = ps_axis(ps_idx(pb, cap, 2)[slot], as_float(ps_off(pb, cap, 2)[slot]));
            const float f0 = as_float(ps_force(pb, cap, 0)[slot]);
            const float f1 = as_float(ps_force(pb, cap, 1)[slot]);
            const float f2 = as_float(ps_force(pb, cap, 2)[slot]);
            for (int jz = 0; jz < PS_NODES; ++jz) {
              if (!gs_match(az.n[jz], gs_glob(&cx, 2), pmask & 4u, gs_org(&cx, 2) + z)) continue;
              for (int jy = 0; jy < PS_NODES; ++jy) {
                if (!gs_match(ay.n[jy], gs_glob(&cx, 1), pmask & 2u, gs_org(&cx, 1) + y)) continue;
                for (int jx = 0; jx < PS_NODES; ++jx) {
                  if (!gs_match(ax.n[jx], gs_glob(&cx, 0), pmask & 1u, gs_org(&cx, 0) + x)) continue;
                  const float w = (ax.w[jx] * ay.w[jy]) * az.w[jz];
                  if (w == 0.0f) continue;
                  const float c0 = w * f0;
                  const float c1 = w * f1;
                  const float c2 = w * f2;
                  a0 = a0 + c0;
                  a1 = a1 + c1;
                  a2 = a2 + c2;
                }
              }
            }
          }
        }
  }
%STORE%
}
)CL";

void replace_all(std::string& s, const std::string& from, const std::string& to) {
    for (std::size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size())) s.replace(at, from.size(), to);
}

std::string assemble_gather(const std::string& args, const std::string& ctx, const std::string& store, const std::string& kname) {
    std::string t = kGatherText;
    replace_all(t, "%ARGS%", args);
    replace_all(t, "%CTX%", ctx);
    replace_all(t, "%STORE%", store);
    replace_all(t, "%KNAME%", kname);
    return t;
}

const char* kernel_name(int kernel) { return kernel == 0 ? "phi2" : kernel == 1 ? "phi3" : kernel == 2 ? "phi4" : "phi4p"; }

const char* const kHarnessBinding = R"CL(
typedef struct { GLOBAL const uchar* cls; GLOBAL float* out; ulong nc; int L[3]; uint per; } gs_ctx;
static inline int gs_glob(const gs_ctx* c, const int a) { return c->L[a]; }
static inline int gs_org(const gs_ctx* c, const int a) { return 0; }
static inline int gs_pad(const gs_ctx* c, const int a) { return 0; }
static inline ulong gs_cell_of(const gs_ctx* c, const int x, const int y, const int z) { return (ulong)x + (ulong)c->L[0] * ((ulong)y + (ulong)c->L[1] * (ulong)z); }
static inline uint gs_class_of(const gs_ctx* c, const ulong n) { return (uint)c->cls[n]; }
)CL";

}

std::string spread_gather_harness_source(int kernel) {
    const std::string store = "  gs_store(&cx, cell, a0, a1, a2);";
    std::string t = std::string(particle_layout_source()) + particle_weights_source(kernel) + particle_class_defs() + kHarnessBinding +
                    "static inline void gs_store(const gs_ctx* c, const ulong cell, const float a0, const float a1, const float a2)\n{\n  c->out[cell] = a0;\n  c->out[c->nc + cell] = a1;\n  c->out[2ul * c->nc + cell] = a2;\n}\n";
    return t + assemble_gather(", GLOBAL const uchar* gcls, GLOBAL float* gout", "  cx.cls = gcls;\n  cx.out = gout;\n  cx.nc = (ulong)ncell;", store, kernel_name(kernel));
}

std::vector<backend::KernelSignature> spread_gather_harness_signatures() {
    return {
        {"spread_gather",
         {{"pb", A::buffer}, {"cap", A::u32}, {"bstart", A::buffer_const}, {"bslots", A::buffer_const}, {"nown", A::u32}, {"L0", A::i32}, {"L1", A::i32}, {"L2", A::i32}, {"pmask", A::u32}, {"olo", A::i32}, {"ohi", A::i32},
          {"rev", A::u32}, {"ncell", A::u32}, {"gcls", A::buffer_const}, {"gout", A::buffer}}},
    };
}

std::string spread_gather_production_source(int kernel, const BlockGeometry& block) {
    const std::array<std::uint32_t, 3> pad = block.pad(), padded = block.padded();
    const std::string binding =
        "\n"
        "typedef struct { GLOBAL const fld_celltype_t* ct; GLOBAL fld_force_spread_t* fs; int L[3]; int G[3]; int O[3]; uint per; } gs_ctx;\n"
        "static inline int gs_glob(const gs_ctx* c, const int a) { return c->G[a]; }\n"
        "static inline int gs_org(const gs_ctx* c, const int a) { return c->O[a]; }\n"
        "static inline int gs_pad(const gs_ctx* c, const int a) { return a == 0 ? " + std::to_string(pad[0]) + " : (a == 1 ? " + std::to_string(pad[1]) + " : " + std::to_string(pad[2]) + "); }\n"
        "static inline ulong gs_cell_of(const gs_ctx* c, const int x, const int y, const int z)\n{\n"
        "  return (ulong)((uint)x + " + std::to_string(pad[0]) + "u) + (ulong)" + std::to_string(padded[0]) + "u * ((ulong)((uint)y + " + std::to_string(pad[1]) + "u) + (ulong)" + std::to_string(padded[1]) +
        "u * (ulong)((uint)z + " + std::to_string(pad[2]) + "u));\n}\n"
        "static inline uint gs_class_of(const gs_ctx* c, const ulong n)\n{\n  const uint k = (uint)CELL_KIND(fld_celltype_ld(c->ct, n));\n"
        "#ifdef KIND_WALL\n  if (k == (uint)KIND_WALL) return PS_WALL;\n#endif\n#ifdef KIND_MOVING_WALL\n  if (k == (uint)KIND_MOVING_WALL) return PS_MOVING;\n#endif\n"
        "#ifdef KIND_EQUILIBRIUM\n  if (k == (uint)KIND_EQUILIBRIUM) return PS_EQUIL;\n#endif\n#ifdef KIND_PRESSURE\n  if (k == (uint)KIND_PRESSURE) return PS_PRESSURE;\n#endif\n  return PS_FLUID;\n}\n"
        "static inline void gs_store(const gs_ctx* c, const ulong cell, const float a0, const float a1, const float a2)\n{\n"
        "  fld_force_spread_st(c->fs, cell, a0);\n  fld_force_spread_st(c->fs, (ulong)N_PAD + cell, a1);\n  fld_force_spread_st(c->fs, 2ul * (ulong)N_PAD + cell, a2);\n}\n";
    return binding + assemble_gather(", const GLOBAL fld_celltype_t* restrict fld_celltype, GLOBAL fld_force_spread_t* restrict fld_force_spread, const int gs_gx, const int gs_gy, const int gs_gz, const int gs_ox, const int gs_oy, const int gs_oz",
                                      "  cx.ct = fld_celltype;\n  cx.fs = fld_force_spread;\n  cx.G[0] = gs_gx;\n  cx.G[1] = gs_gy;\n  cx.G[2] = gs_gz;\n  cx.O[0] = gs_ox;\n  cx.O[1] = gs_oy;\n  cx.O[2] = gs_oz;", "  gs_store(&cx, cell, a0, a1, a2);",
                                      kernel_name(kernel));
}

std::string spread_scatter_production_source(bool plain_add) {
    const char* const add = plain_add ? R"CL(
static inline void ss_add(GLOBAL fld_force_spread_t* fs, const ulong at, const float v)
{
  GLOBAL float* p = (GLOBAL float*)fs + at;
  *p = *p + v;
}
)CL"
                                      : R"CL(
static inline void ss_add(GLOBAL fld_force_spread_t* fs, const ulong at, const float v)
{
  volatile GLOBAL uint* p = (volatile GLOBAL uint*)fs + at;
  uint old = *p;
  for (;;) {
    const uint seen = atomic_cmpxchg(p, old, as_uint(as_float(old) + v));
    if (seen == old) break;
    old = seen;
  }
}
)CL";
    return std::string(add) + R"CL(

KERNEL void spread_scatter(GLOBAL uchar* pb, const uint cap, const uint nown, const int L0, const int L1, const int L2, const uint pmask, const GLOBAL fld_celltype_t* restrict fld_celltype,
                           GLOBAL fld_force_spread_t* restrict fld_force_spread, const int ps_ox, const int ps_oy, const int ps_oz)
{
  const uint i = (uint)get_global_id(0);
  if (i >= nown) return;
  if (ps_active(pb, cap)[i] == (uchar)0 || ps_kind(pb, cap)[i] != (uchar)1) return;
  ps_ctx cx;
  cx.u = 0;
  cx.ct = fld_celltype;
  cx.L[0] = L0;
  cx.L[1] = L1;
  cx.L[2] = L2;
  cx.org[0] = ps_ox;
  cx.org[1] = ps_oy;
  cx.org[2] = ps_oz;
  cx.per = pmask;
  const ps_ax_t ax = ps_axis(ps_idx(pb, cap, 0)[i], as_float(ps_off(pb, cap, 0)[i]));
  const ps_ax_t ay = ps_axis(ps_idx(pb, cap, 1)[i], as_float(ps_off(pb, cap, 1)[i]));
  const ps_ax_t az = ps_axis(ps_idx(pb, cap, 2)[i], as_float(ps_off(pb, cap, 2)[i]));
  const ps_res_t rx = ps_resolve(ax, L0, pmask & 1u), ry = ps_resolve(ay, L1, pmask & 2u), rz = ps_resolve(az, L2, pmask & 4u);
  const float f0 = as_float(ps_force(pb, cap, 0)[i]);
  const float f1 = as_float(ps_force(pb, cap, 1)[i]);
  const float f2 = as_float(ps_force(pb, cap, 2)[i]);
  for (int jz = 0; jz < PS_NODES; ++jz)
    for (int jy = 0; jy < PS_NODES; ++jy)
      for (int jx = 0; jx < PS_NODES; ++jx) {
        if ((rx.out[jx] | ry.out[jy] | rz.out[jz]) != 0u) continue;
        const ulong cell = ps_cell_of(&cx, rx.c[jx], ry.c[jy], rz.c[jz]);
        if (ps_class_of(&cx, cell) != PS_FLUID) continue;
        const float w = (ax.w[jx] * ay.w[jy]) * az.w[jz];
        if (w == 0.0f) continue;
        const float c0 = w * f0;
        const float c1 = w * f1;
        const float c2 = w * f2;
        ss_add(fld_force_spread, cell, c0);
        ss_add(fld_force_spread, (ulong)N_PAD + cell, c1);
        ss_add(fld_force_spread, 2ul * (ulong)N_PAD + cell, c2);
      }
}
)CL";
}

}
