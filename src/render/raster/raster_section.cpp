#include "render/core/binding.hpp"
#include "render/bodies/bodies.hpp"
#include "render/core/sections.hpp"
#include "render/raster/raster.hpp"

namespace turbolbm::render {

namespace {

const std::string kDepthText = std::string(R"(static inline void rd_depth_pass1(GLOBAL uint* depth, const uint pixel, const uint key)
{
    atomic_min(depth + pixel, key);
}
static inline void rd_depth_pass2(const GLOBAL uint* depth, GLOBAL uint* colour, const uint pixel, const uint key, const uint packed)
{
    if (depth[pixel] == key) atomic_min(colour + pixel, packed);
}
static inline Basis rd_basis(const GLOBAL uint* restrict s)
{
    Basis b;
    for (int k = 0; k < 3; ++k) {
        b.p[k] = as_float(s[)") + settings_ix(kSettingsRaster, kSetCamP) + R"( + k]);
        b.f[k] = as_float(s[)" + settings_ix(kSettingsRaster, kSetCamF) + R"( + k]);
        b.r[k] = as_float(s[)" + settings_ix(kSettingsRaster, kSetCamR) + R"( + k]);
        b.u[k] = as_float(s[)" + settings_ix(kSettingsRaster, kSetCamU) + R"( + k]);
    }
    b.h = as_float(s[)" + settings_ix(kSettingsRaster, kSetCamH) + R"(]);
    b.aspect = as_float(s[)" + settings_ix(kSettingsRaster, kSetCamAspect) + R"(]);
    b.near_d = as_float(s[)" + settings_ix(kSettingsRaster, kSetCamNear) + R"(]);
    b.width = RD_WIDTH;
    b.height = RD_HEIGHT;
    return b;
})";

const char* kRasterText = R"(static inline float rd_edge(const float ax, const float ay, const float bx, const float by, const float px, const float py)
{
    const bool sw = ay > by || (ay == by && ax > bx);
    const float x0 = sw ? bx : ax, y0 = sw ? by : ay, x1 = sw ? ax : bx, y1 = sw ? ay : by;
    const float e = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0);
    return sw ? -e : e;
}
static inline bool rd_top_left(const float ax, const float ay, const float bx, const float by)
{
    return by < ay || (by == ay && bx > ax);
}
static inline bool rd_covers(const float e, const bool tl)
{
    return e > 0.0f || (e == 0.0f && tl);
}
static inline uint rd_fill(const Basis b, const float sx[3], const float sy[3], const float q0[3], const float nn[3], const uint packed, const uint mode, GLOBAL uint* restrict rd_frame)
{
    float ax = sx[0], ay = sy[0], bx = sx[1], by = sy[1], cx = sx[2], cy = sy[2];
    const float area = rd_edge(ax, ay, bx, by, cx, cy);
    if (!(area != 0.0f)) return 0u;
    if (area < 0.0f) {
        const float tx = bx, ty = by;
        bx = cx;
        by = cy;
        cx = tx;
        cy = ty;
    }
    const float xmin = fmin(ax, fmin(bx, cx)), xmax = fmax(ax, fmax(bx, cx)), ymin = fmin(ay, fmin(by, cy)), ymax = fmax(ay, fmax(by, cy));
    const float fi0 = ceil(fmax(xmin - 0.5f, 0.0f)), fi1 = floor(fmin(xmax - 0.5f, (float)RD_WIDTH - 1.0f));
    const float fj0 = ceil(fmax(ymin - 0.5f, 0.0f)), fj1 = floor(fmin(ymax - 0.5f, (float)RD_HEIGHT - 1.0f));
    if (!(fi0 <= fi1) || !(fj0 <= fj1)) return 0u;
    const bool tl0 = rd_top_left(bx, by, cx, cy), tl1 = rd_top_left(cx, cy, ax, ay), tl2 = rd_top_left(ax, ay, bx, by);
    uint n = 0u;
    for (uint j = (uint)fj0; j <= (uint)fj1; ++j) {
        for (uint i = (uint)fi0; i <= (uint)fi1; ++i) {
            const float px = (float)i + 0.5f, py = (float)j + 0.5f;
            if (!(rd_covers(rd_edge(bx, by, cx, cy, px, py), tl0) && rd_covers(rd_edge(cx, cy, ax, ay, px, py), tl1) && rd_covers(rd_edge(ax, ay, bx, by, px, py), tl2))) continue;
            float d[3];
            pixel_ray(b, i, j, d);
            const float dn = d[0] * nn[0] + d[1] * nn[1] + d[2] * nn[2];
            if (dn == 0.0f) continue;
            const float t = ((q0[0] - b.p[0]) * nn[0] + (q0[1] - b.p[1]) * nn[1] + (q0[2] - b.p[2]) * nn[2]) / dn;
            if (!(t > ray_start(b, d)) || !(t < 3.0e38f)) continue;
            ++n;
            const uint pixel = j * RD_WIDTH + i;
            if (mode == 1u) rd_depth_pass1(rd_frame + RD_WIDTH * RD_HEIGHT, pixel, as_uint(t));
            else rd_depth_pass2(rd_frame + RD_WIDTH * RD_HEIGHT, rd_frame, pixel, as_uint(t), packed);
        }
    }
    return n;
}
static inline uint rd_tri(const Basis b, const float v[9], const uint packed, const uint mode, GLOBAL uint* restrict rd_frame)
{
    float nn[3];
    {
        const float e0 = v[3] - v[0], e1 = v[4] - v[1], e2 = v[5] - v[2], g0 = v[6] - v[0], g1 = v[7] - v[1], g2 = v[8] - v[2];
        nn[0] = e1 * g2 - e2 * g1;
        nn[1] = e2 * g0 - e0 * g2;
        nn[2] = e0 * g1 - e1 * g0;
    }
    float xs[4], ys[4], z[3], xy[2];
    bool in[3];
    uint m = 0u, front = 0u;
    for (int k = 0; k < 3; ++k) {
        float zz;
        in[k] = project(b, v + 3 * k, xy, &zz);
        z[k] = zz;
        xs[k] = xy[0];
        ys[k] = xy[1];
        front += in[k] ? 1u : 0u;
    }
    if (front == 0u) return 0u;
    if (front == 3u) return rd_fill(b, xs, ys, v, nn, packed, mode, rd_frame);
    float px[4], py[4];
    for (int k = 0; k < 3; ++k) {
        const int k2 = (k + 1) % 3;
        if (in[k]) {
            px[m] = xs[k];
            py[m] = ys[k];
            ++m;
        }
        if (in[k] != in[k2]) {
            const int a = in[k] ? k : k2, c = in[k] ? k2 : k;
            const float lam = (b.near_d - z[a]) / (z[c] - z[a]);
            float x[3], zz;
            for (int q = 0; q < 3; ++q) x[q] = v[3 * a + q] + (v[3 * c + q] - v[3 * a + q]) * lam;
            (void)project(b, x, xy, &zz);
            px[m] = xy[0];
            py[m] = xy[1];
            ++m;
        }
    }
    float tx[3] = {px[0], px[1], px[2]}, ty[3] = {py[0], py[1], py[2]};
    uint n = rd_fill(b, tx, ty, v, nn, packed, mode, rd_frame);
    if (m == 4u) {
        tx[1] = px[2];
        ty[1] = py[2];
        tx[2] = px[3];
        ty[2] = py[3];
        n += rd_fill(b, tx, ty, v, nn, packed, mode, rd_frame);
    }
    return n;
}
static inline uint rd_face(const Basis b, const int gx, const int gy, const int gz, const uint side, const float c0[3], const uint mode, GLOBAL uint* restrict rd_frame)
{
    const uint axis = side >> 1;
    const uint a1 = (axis + 1u) % 3u, a2 = (axis + 2u) % 3u;
    const float base[3] = {(float)gx, (float)gy, (float)gz};
    const float s1[4] = {-0.5f, 0.5f, 0.5f, -0.5f}, s2[4] = {-0.5f, -0.5f, 0.5f, 0.5f};
    float q[12];
    for (uint k = 0u; k < 4u; ++k) {
        q[3u * k + axis] = base[axis] + ((side & 1u) != 0u ? 0.5f : -0.5f);
        q[3u * k + a1] = base[a1] + s1[k];
        q[3u * k + a2] = base[a2] + s2[k];
    }
    float n[3] = {0.0f, 0.0f, 0.0f}, rgb[3];
    n[axis] = 1.0f;
    flat_shade(c0, n, b.f, rgb);
    const uint packed = pack_colour(rgb);
    float t[9];
    for (int k = 0; k < 3; ++k) {
        t[k] = q[k];
        t[3 + k] = q[3 + k];
        t[6 + k] = q[6 + k];
    }
    uint cnt = rd_tri(b, t, packed, mode, rd_frame);
    for (int k = 0; k < 3; ++k) {
        t[3 + k] = q[6 + k];
        t[6 + k] = q[9 + k];
    }
    cnt += rd_tri(b, t, packed, mode, rd_frame);
    return cnt;
})";

}

void emit_raster_section(SectionContext& c) {
    const bool count = c.st.count_fragments;
    const model::BitGroup* kind = c.in.registry->celltypes.find("kind");
    bool has_wall = false, has_moving = false;
    if (kind != nullptr)
        for (const std::string& v : kind->values) {
            has_wall = has_wall || v == "wall";
            has_moving = has_moving || v == "moving_wall";
        }
    c.e.line(camera_header_text());
    c.e.line(kDepthText);
    c.e.line(kRasterText);
    if (!has_wall && !has_moving) c.e.line("#define RD_IS_WALL(ct) (0)");
    else
        c.e.line(std::string("#define RD_IS_WALL(ct) (") + (has_wall ? "((ct) & CT_MASK_kind) == KIND_WALL" : "0") + (has_moving ? " || ((ct) & CT_MASK_kind) == KIND_MOVING_WALL" : "") + ")");
    const bool bodies = c.st.bodies;
    if (bodies) c.e.line(body_predicate_text(has_wall));
    c.e.line(std::string("static inline void rd_wall_cell(const GLOBAL fld_celltype_t* restrict fld_celltype, GLOBAL uint* restrict rd_frame, const GLOBAL uint* restrict rd_settings") +
             (count ? ", GLOBAL uint* restrict rd_count" : "") + (bodies ? ", const GLOBAL float* restrict rd_sb" : "") + ", const uint id, const uint mode)");
    std::string cell_text = R"({
    const int gx = (int)(id % RD_OWN_X) + RD_OFF_X;
    const int gy = (int)((id / RD_OWN_X) % RD_OWN_Y) + RD_OFF_Y;
    const int gz = (int)(id / (RD_OWN_X * RD_OWN_Y)) + RD_OFF_Z;
    const bool wall = RD_IS_WALL(rd_ct_at(gx, gy, gz));
    const Basis b = rd_basis(rd_settings);
    const float c0[3] = {as_float(rd_settings[)" + settings_ix(kSettingsRaster, kSetWallColour) + "]), as_float(rd_settings[" + settings_ix(kSettingsRaster, kSetWallColour + 1) + "]), as_float(rd_settings[" + settings_ix(kSettingsRaster, kSetWallColour + 2) + R"(])};
    for (uint d = 0u; d < 6u; ++d) {
        uint n = 0u;
        if (wall) {
            const int sg = (d & 1u) != 0u ? 1 : -1;
            const int nx = gx + (d >> 1 == 0u ? sg : 0), ny = gy + (d >> 1 == 1u ? sg : 0), nz = gz + (d >> 1 == 2u ? sg : 0);
            const bool inside = (RD_PER_X != 0 || (nx >= 0 && nx < RD_GLOB_X)) && (RD_PER_Y != 0 || (ny >= 0 && ny < RD_GLOB_Y)) && (RD_PER_Z != 0 || (nz >= 0 && nz < RD_GLOB_Z));
            const uint ax = d >> 1;
            const float sgf = (float)sg;
            const float gaxis = (float)(ax == 0u ? gx : (ax == 1u ? gy : gz));
            const bool facing = sgf * (b.p[ax] - (gaxis + 0.5f * sgf)) > 0.0f;
            if (facing && inside && !RD_IS_WALL(rd_ct_at(nx, ny, nz))) n = rd_face(b, gx, gy, gz, d, c0, mode, rd_frame);
        })";
    if (bodies) {
        const std::string a = "    const bool wall = RD_IS_WALL(rd_ct_at(gx, gy, gz));", n = "!RD_IS_WALL(rd_ct_at(nx, ny, nz))";
        cell_text.replace(cell_text.find(a), a.size(), "    const uint ct0 = rd_ct_at(gx, gy, gz);\n    const bool wall = RD_IS_WALL(ct0) && !RD_IS_BODY(ct0, rd_sb_at(rd_sb, gx, gy, gz));");
        cell_text.replace(cell_text.find(n), n.size(), "(!RD_IS_WALL(rd_ct_at(nx, ny, nz)) || RD_IS_BODY(rd_ct_at(nx, ny, nz), rd_sb_at(rd_sb, nx, ny, nz)))");
    }
    c.e.line(cell_text);
    if (count)
        c.e.line(R"(        if (mode == 1u) rd_count[6ul * ((ulong)gx + (ulong)RD_GLOB_X * ((ulong)gy + (ulong)RD_GLOB_Y * (ulong)gz)) + d] = n;)");
    c.e.line("    }\n}");
    if (c.st.test_triangles > 0) {
        c.e.line(std::string("static inline void rd_test_triangle(const GLOBAL float* restrict tris, GLOBAL uint* restrict rd_frame, const GLOBAL uint* restrict rd_settings") + (count ? ", GLOBAL uint* restrict rd_tcount" : "") +
                 ", const uint id, const uint mode)");
        c.e.line(R"({
    const Basis b = rd_basis(rd_settings);
    float v[9], c0[3], nn[3], rgb[3];
    for (int k = 0; k < 9; ++k) v[k] = tris[12u * id + k];
    for (int k = 0; k < 3; ++k) c0[k] = tris[12u * id + 9u + k];
    nn[0] = (v[4] - v[1]) * (v[8] - v[2]) - (v[5] - v[2]) * (v[7] - v[1]);
    nn[1] = (v[5] - v[2]) * (v[6] - v[0]) - (v[3] - v[0]) * (v[8] - v[2]);
    nn[2] = (v[3] - v[0]) * (v[7] - v[1]) - (v[4] - v[1]) * (v[6] - v[0]);
    const float len = sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
    uint n = 0u;
    if (len > 0.0f) {
        for (int k = 0; k < 3; ++k) nn[k] = nn[k] / len;
        flat_shade(c0, nn, b.f, rgb);
        n = rd_tri(b, v, pack_colour(rgb), mode, rd_frame);
    })");
        if (count) c.e.line("    if (mode == 1u) rd_tcount[id] = n;");
        c.e.line("}");
        for (const int pass : {1, 2}) {
            std::vector<model::KernelArg> args;
            args.push_back(own_arg(kFrameBuffer, model::Elem::u32));
            args.push_back(own_arg(kSettingsBuffer, model::Elem::u32, true));
            args.push_back(own_arg(kTriBuffer, model::Elem::f32, true));
            if (count) args.push_back(own_arg(kTriCountBuffer, model::Elem::u32));
            c.begin_kernel("rd_ras_tri_" + std::to_string(pass), "", std::move(args), {c.st.test_triangles, 1, 1});
            c.e.line(std::string("{\n    const uint id = (uint)get_global_id(0);\n    if (id >= ") + std::to_string(c.st.test_triangles) + "u) return;\n    rd_test_triangle(rd_tris, rd_frame, rd_settings" + (count ? ", rd_tcount" : "") + ", id, " +
                     std::to_string(pass) + "u);\n}");
        }
    }
    for (const int pass : {1, 2}) {
        std::vector<model::KernelArg> args;
        args.push_back(sim_arg(*c.in.registry->fields.find("celltype")));
        args.push_back(own_arg(kFrameBuffer, model::Elem::u32));
        args.push_back(own_arg(kSettingsBuffer, model::Elem::u32, true));
        if (count) args.push_back(own_arg(kCountBuffer, model::Elem::u32));
        if (bodies) args.push_back(own_arg(kBodyBuffer, model::Elem::f32, true));
        c.begin_kernel("rd_ras_wall_" + std::to_string(pass), "", std::move(args), c.in.geometry.owned);
        c.e.line(std::string("{\n    const uint id = (uint)get_global_id(0);\n    if ((ulong)id >= RD_OWNED_CELLS) return;\n    rd_wall_cell(fld_celltype, rd_frame, rd_settings") + (count ? ", rd_count" : "") + (bodies ? ", rd_sb" : "") + ", id, " +
                 std::to_string(pass) + "u);\n}");
    }
}

}
