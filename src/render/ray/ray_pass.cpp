#include "render/ray/ray_pass.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <format>
#include <string>

#include "base/error.hpp"
#include "render/core/binding.hpp"
#include "render/core/block_renderer.hpp"
#include "render/core/sections.hpp"
#include "render/mc/mc_section.hpp"
#include "render/ray/hits.h"

namespace turbolbm::render {

bool ray_section_enabled(const SectionContext& c) { return c.st.raytrace; }

namespace {

const char* kRayFunctions = R"(static inline void rd_ray_store(GLOBAL uint* depth, GLOBAL uint* ray, const uint pixel, const uint key, const uint packed)
{
    depth[pixel] = key;
    ray[2u * pixel] = key;
    ray[2u * pixel + 1u] = packed;
}
static inline void rd_ray_resolve(const GLOBAL uint* ray, const GLOBAL uint* depth, GLOBAL uint* colour, const uint pixel)
{
    if (ray[2u * pixel] == depth[pixel]) colour[pixel] = min(colour[pixel], ray[2u * pixel + 1u]);
}
static inline void rd_ray_keep(uint* bkey, uint* bcol, const uint key, const uint col)
{
    if (key < *bkey || (key == *bkey && col < *bcol)) {
        *bkey = key;
        *bcol = col;
    }
})";

std::string bits(const float v) { return std::format("as_float(0x{:08x}u)", std::bit_cast<std::uint32_t>(v)); }

}

void emit_ray_section(SectionContext& c) {
    const BlockInputs& in = c.in;
    const bool iso = c.st.isosurface && c.iso != nullptr;
    const model::BitGroup* kind = in.registry->celltypes.find("kind");
    bool has_wall = false;
    if (kind != nullptr)
        for (const std::string& v : kind->values) has_wall = has_wall || v == "wall" || v == "moving_wall";
    int per[3], olo[3], ohi[3], gn[3];
    for (std::size_t a = 0; a < 3; ++a) {
        olo[a] = static_cast<int>(in.offset[a]);
        ohi[a] = olo[a] + static_cast<int>(in.geometry.owned[a]);
        gn[a] = static_cast<int>(in.global[a]);
        per[a] = in.periodic[a] ? 1 : 0;
    }
    const mc::McDualBox dual = block_dual_cells(in);
    float ilo[3], ihi[3], wlo[3], whi[3];
    ray::ray_region(olo, ohi, gn, per, 0, ilo, ihi);
    ray::ray_region(olo, ohi, gn, per, 1, wlo, whi);
    static const char axis[3] = {'X', 'Y', 'Z'};
    bool empty = false;
    for (std::size_t a = 0; a < 3; ++a) {
        const std::string x(1, axis[a]);
        c.e.line("#define RAY_CLO_" + x + " " + std::to_string(dual.lo[a]));
        c.e.line("#define RAY_CHI_" + x + " " + std::to_string(dual.hi[a]));
        c.e.line("#define RAY_ILO_" + x + " " + bits(ilo[a]));
        c.e.line("#define RAY_IHI_" + x + " " + bits(ihi[a]));
        c.e.line("#define RAY_WLO_" + x + " " + bits(wlo[a]));
        c.e.line("#define RAY_WHI_" + x + " " + bits(whi[a]));
        empty = empty || dual.hi[a] <= dual.lo[a];
    }
    c.e.line(ray_traverse_text());
    const bool bodies = c.st.bodies;
    if (bodies) {
        std::string hits = ray_hits_text();
        const auto swap = [&hits](const std::string& from, const std::string& to) {
            const std::size_t at = hits.find(from);
            if (at == std::string::npos) throw Error(ErrorKind::Internal, "GFX-37: the device text of hits.h has changed; the body rule of the wall hits does not apply");
            hits.replace(at, from.size(), to);
        };
        swap("    const GLOBAL fld_celltype_t* ct;\n} WallMap;", "    const GLOBAL fld_celltype_t* ct;\n    const GLOBAL float* sb;\n} WallMap;");
        swap("    return RD_IS_WALL(ct) ? 1 : 0;", "    return RD_IS_WALL(ct) && !RD_IS_BODY(ct, rd_sb_at(m->sb, x, y, z)) ? 1 : 0;");
        c.e.line(hits);
    } else {
        c.e.line(ray_hits_text());
    }
    c.e.line(kRayFunctions);
    const std::string celltype_arg = std::string("const GLOBAL fld_celltype_t* restrict fld_celltype") + (bodies ? ", const GLOBAL float* restrict rd_sb" : "");
    const std::string celltype_name = bodies ? "fld_celltype, rd_sb" : "fld_celltype";
    std::string iso_arg, iso_name;
    if (iso) {
        const std::string p = "fld_" + c.iso->name;
        iso_arg = ", const GLOBAL " + p + "_t* restrict " + p;
        iso_name = ", " + p;
        c.e.line(ray_optics_text());
        c.e.line(std::string("typedef struct RayScene {\n    WallMap wm;\n    const GLOBAL ") + p + "_t* iso;\n} RayScene;");
        c.e.line(std::string("static inline void ray_cell_at(const RayScene* s, const int x, const int y, const int z, float* val, int* wall)\n{\n    const uint ct = rd_read_ct(s->wm.ct, x, y, z);\n    if (RD_IS_WALL(ct)) {\n        *wall = 1;\n        *val = 0.0f;\n        return;\n    }\n    *wall = 0;\n    *val = RD_IS_EQUIL(ct) ? 1.0f : rd_read_iso(s->iso, x, y, z);\n}"));
        c.e.line(ray_shade_text());
        c.e.line(std::string("#define SH_HAS_WALL ") + (has_wall && c.st.ray_walls ? "1" : "0") + "\n#define SH_HAS_ISO 1");
        c.e.line(ray_trace_text());
    }
    c.e.line("static inline void rd_ray_pixel(" + celltype_arg + iso_arg + ", GLOBAL uint* restrict rd_frame, GLOBAL uint* restrict rd_ray, const GLOBAL uint* restrict rd_settings, const uint px, const uint py)");
    std::string body = R"({
    const Basis b = rd_basis(rd_settings);
    float d[3];
    pixel_ray(b, px, py, d);
    const float t0 = ray_start(b, d);
    float o[3];
    for (int k = 0; k < 3; ++k) o[k] = b.p[k] + d[k] * t0;
    if (!(t0 > 0.0f && t0 < 1.0e30f)) return;
    for (int k = 0; k < 3; ++k)
        if (!(fabs(d[k]) <= 2.0f) || !(fabs(o[k]) < 8.0e6f)) return;
)";
    if (iso) {
        body += R"(    RayCtx c;
    c.scene.wm.ct = fld_celltype;RAY_WM_SB
    c.scene.iso = FLD_ISO;
    c.iso = as_float(rd_settings[)" + settings_ix(kSettingsIso, kSetIsoValue) + R"(]);
    c.index = as_float(rd_settings[RAY_W_INDEX]);
    c.max_level = (int)min(rd_settings[RAY_W_DEPTH], 4u);
    c.cells = RAY_CELLS;
    const int clo[3] = {RAY_CLO_X, RAY_CLO_Y, RAY_CLO_Z}, chi[3] = {RAY_CHI_X, RAY_CHI_Y, RAY_CHI_Z};
    const float il[3] = {RAY_ILO_X, RAY_ILO_Y, RAY_ILO_Z}, ih[3] = {RAY_IHI_X, RAY_IHI_Y, RAY_IHI_Z};
    const float wl[3] = {RAY_WLO_X, RAY_WLO_Y, RAY_WLO_Z}, wh[3] = {RAY_WHI_X, RAY_WHI_Y, RAY_WHI_Z};
    for (int a = 0; a < 3; ++a) {
        c.clo[a] = clo[a];
        c.chi[a] = chi[a];
        c.ilo[a] = il[a];
        c.ihi[a] = ih[a];
        c.wlo[a] = wl[a];
        c.whi[a] = wh[a];
        c.nadir[a] = as_float(rd_settings[RAY_W_NADIR + a]);
        c.zenith[a] = as_float(rd_settings[RAY_W_ZENITH + a]);
        c.wall_colour[a] = as_float(rd_settings[)" + settings_ix(kSettingsRaster, kSetWallColour) + R"( + a]);
        c.liquid[a] = as_float(rd_settings[RAY_W_TERM + a]);
        c.fwd[a] = b.f[a];
    }
    float rgb[3];
    const uint key = ray_trace_primary(&c, o, d, t0, rgb);
    if (key != 0xFFFFFFFFu) rd_ray_store(rd_frame + RD_WIDTH * RD_HEIGHT, rd_ray, py * RD_WIDTH + px, key, pack_colour(rgb));
}
)";
        for (const auto& [tag, at] : {std::pair<const char*, std::size_t>{"RAY_W_NADIR", kRayWordsFirst + kRayNadirAt}, {"RAY_W_TERM", kRayWordsFirst + kRayTerminalAt}, {"RAY_W_ZENITH", kRayWordsFirst + kRayZenithAt}, {"RAY_W_DEPTH", kRayWordsFirst + kRayDepthAt}, {"RAY_W_INDEX", kRayWordsFirst + kRayIndexAt}})
            for (std::size_t pos; (pos = body.find(tag)) != std::string::npos;) body.replace(pos, std::string(tag).size(), std::to_string(at) + "u");
        body.replace(body.find("FLD_ISO"), 7, iso_name.substr(2));
        body.replace(body.find("RAY_CELLS"), 9, empty ? "0" : "1");
    } else {
        body += "    uint bkey = 0xFFFFFFFFu, bcol = 0xFFFFFFFFu;\n";
        if (has_wall && c.st.ray_walls)
            body += R"(    {
        WallMap wm;
        wm.ct = fld_celltype;RAY_WM_SB
        WallHit h;
        const float wl[3] = {RAY_WLO_X, RAY_WLO_Y, RAY_WLO_Z}, wh[3] = {RAY_WHI_X, RAY_WHI_Y, RAY_WHI_Z};
        if (wall_hit(&wm, o, d, wl, wh, &h) != 0) {
            const float depth = t0 + h.t;
            if (depth < 3.0e38f) {
                const float wc[3] = {as_float(rd_settings[)" + settings_ix(kSettingsRaster, kSetWallColour) + R"(]), as_float(rd_settings[)" + settings_ix(kSettingsRaster, kSetWallColour + 1) + R"(]), as_float(rd_settings[)" + settings_ix(kSettingsRaster, kSetWallColour + 2) + R"(])};
                float nn[3] = {0.0f, 0.0f, 0.0f}, rgb[3];
                nn[h.axis] = 1.0f;
                flat_shade(wc, nn, b.f, rgb);
                rd_ray_keep(&bkey, &bcol, as_uint(depth), pack_colour(rgb));
            }
        }
    }
)";
        body += "    if (bkey != 0xFFFFFFFFu) rd_ray_store(rd_frame + RD_WIDTH * RD_HEIGHT, rd_ray, py * RD_WIDTH + px, bkey, bcol);\n}";
    }
    for (std::size_t pos; (pos = body.find("RAY_WM_SB")) != std::string::npos;) body.replace(pos, 9, bodies ? (iso ? "\n    c.scene.wm.sb = rd_sb;" : "\n        wm.sb = rd_sb;") : "");
    c.e.line(body);

    using model::Elem;
    {
        std::vector<model::KernelArg> args;
        args.push_back(sim_arg(*c.in.registry->fields.find("celltype")));
        if (bodies) args.push_back(own_arg(kBodyBuffer, Elem::f32, true));
        if (iso) args.push_back(sim_arg(*c.iso));
        args.push_back(own_arg(kFrameBuffer, Elem::u32));
        args.push_back(own_arg(kRayBuffer, Elem::u32));
        args.push_back(own_arg(kSettingsBuffer, Elem::u32, true));
        c.begin_kernel("rd_px_ray", "__attribute__((reqd_work_group_size(8, 8, 1)))", std::move(args), {c.st.width, c.st.height, 1});
        c.e.line(std::string("{\n    const uint x = (uint)get_global_id(0), y = (uint)get_global_id(1);\n    if (x >= RD_WIDTH || y >= RD_HEIGHT) return;\n    rd_ray_pixel(") + celltype_name + iso_name +
                 ", rd_frame, rd_ray, rd_settings, x, y);\n}");
    }
    {
        std::vector<model::KernelArg> args;
        args.push_back(own_arg(kFrameBuffer, Elem::u32));
        args.push_back(own_arg(kRayBuffer, Elem::u32, true));
        c.begin_kernel("rd_px_resolve", "__attribute__((reqd_work_group_size(8, 8, 1)))", std::move(args), {c.st.width, c.st.height, 1});
        c.e.line(R"({
    const uint x = (uint)get_global_id(0), y = (uint)get_global_id(1);
    if (x >= RD_WIDTH || y >= RD_HEIGHT) return;
    rd_ray_resolve(rd_ray, rd_frame + RD_WIDTH * RD_HEIGHT, rd_frame, y * RD_WIDTH + x);
})");
    }
}

std::array<std::uint32_t, kRaySettingsWords> ray_settings_words(const RasterScene& s, const int depth, const float index, const std::array<float, 3>* terminal_colour) {
    std::array<std::uint32_t, kRaySettingsWords> w{};
    std::size_t n = 0;
    for (const float* v : {s.sky.nadir.data(), s.sky.zenith.data()})
        for (int k = 0; k < 3; ++k) w[n++] = std::bit_cast<std::uint32_t>(v[k]);
    w[n++] = static_cast<std::uint32_t>(depth);
    w[n++] = std::bit_cast<std::uint32_t>(index);
    const std::array<float, 3> term = terminal_colour != nullptr ? *terminal_colour : (s.isosurface ? s.isosurface->colour : std::array<float, 3>{});
    for (int k = 0; k < 3; ++k) w[n++] = std::bit_cast<std::uint32_t>(term[static_cast<std::size_t>(k)]);
    return w;
}

void check_ray_shading(const int depth, const float index) {
    if (depth < 0 || depth > 4) throw Error(ErrorKind::InvalidArgument, "GFX-5: the recursion depth of a raytraced frame is 0 to 4 (at most 94 traversals per pixel, GFX-12), not " + std::to_string(depth));
    if (!std::isfinite(index) || !(index > 0.0f)) throw Error(ErrorKind::InvalidArgument, "GFX-24: the refractive index of the liquid must be finite and positive");
}

void BlockRenderer::ray_pass(std::uint32_t tile_w, std::uint32_t tile_h) {
    if (!st_.raytrace) throw Error(ErrorKind::Internal, "GFX-5: the ray pass needs RenderSettings::raytrace");
    auto round8 = [](std::uint32_t v) { return v == 0 ? 64u : (v + 7u) / 8u * 8u; };
    const std::uint64_t tw = round8(tile_w), th = round8(tile_h);
    const std::uint64_t fw = (st_.width + 7ull) / 8 * 8, fh = (st_.height + 7ull) / 8 * 8;
    ray_launches_ = 0;
    for (std::uint64_t y0 = 0; y0 < fh; y0 += th)
        for (std::uint64_t x0 = 0; x0 < fw; x0 += tw) {
            backend::Launch l;
            l.dims = 2;
            l.global = {std::min(tw, fw - x0), std::min(th, fh - y0), 1};
            l.local = {8, 8, 1};
            l.offset = {x0, y0, 0};
            launch("rd_px_ray", l);
            ++ray_launches_;
        }
}

void BlockRenderer::ray_resolve() {
    if (!st_.raytrace) throw Error(ErrorKind::Internal, "GFX-20: the ray resolve needs RenderSettings::raytrace");
    launch_2d("rd_px_resolve");
}

}
