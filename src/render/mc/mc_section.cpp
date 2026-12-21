#include "render/mc/mc_section.hpp"

#include <algorithm>
#include <cstring>
#include <string>

#include "base/error.hpp"
#include "render/core/binding.hpp"
#include "render/core/block_renderer.hpp"
#include "render/core/sections.hpp"
#include "render/mc/mc_tables.hpp"

namespace turbolbm::render {

mc::McDualBox block_dual_cells(const BlockInputs& in) {
    std::array<int, 3> lo{}, hi{}, n{};
    std::array<bool, 3> per{};
    for (std::size_t a = 0; a < 3; ++a) {
        lo[a] = static_cast<int>(in.offset[a]);
        hi[a] = lo[a] + static_cast<int>(in.geometry.owned[a]);
        n[a] = static_cast<int>(in.global[a]);
        per[a] = in.periodic[a];
    }
    return mc::mc_owned_dual_cells(lo, hi, n, per);
}

std::array<std::uint32_t, 3> iso_dual_dims(const BlockInputs& in) {
    const mc::McDualBox box = block_dual_cells(in);
    std::array<std::uint32_t, 3> d{};
    for (std::size_t a = 0; a < 3; ++a) d[a] = box.hi[a] > box.lo[a] ? static_cast<std::uint32_t>(box.hi[a] - box.lo[a]) : 0u;
    return d;
}

std::size_t iso_record_words(const BlockInputs& in) {
    const std::array<std::uint32_t, 3> d = iso_dual_dims(in);
    return 11ull * mc::kMcMaxTriangles * d[0] * d[1] * d[2];
}

bool iso_section_enabled(const SectionContext& c) { return c.st.isosurface; }

namespace {

const std::string kIsoHeadText = std::string(R"(    const int gx = (int)(id % RD_DUAL_X) + RD_OFF_X;
    const int gy = (int)((id / RD_DUAL_X) % RD_DUAL_Y) + RD_OFF_Y;
    const int gz = (int)(id / (RD_DUAL_X * RD_DUAL_Y)) + RD_OFF_Z;
    const Basis b = rd_basis(rd_settings);
    const float iso = as_float(rd_settings[)" + settings_ix(kSettingsIso, kSetIsoValue) + R"(]);
    const float c0[3] = {as_float(rd_settings[)" + settings_ix(kSettingsIso, kSetIsoColour) + R"(]), as_float(rd_settings[)" + settings_ix(kSettingsIso, kSetIsoColour + 1) + R"(]), as_float(rd_settings[)" + settings_ix(kSettingsIso, kSetIsoColour + 2) + R"(])};
)");

const char* kCornerText = R"(    float v[8];
    float sum = 0.0f;
    int nonwall = 0;
    uint wallmask = 0u;
    for (int c = 0; c < 8; ++c) {
        const int cx = gx + (c & 1), cy = gy + ((c >> 1) & 1), cz = gz + ((c >> 2) & 1);
        const uint ct = rd_ct_at(cx, cy, cz);
        float val = 0.0f;
        if (RD_IS_WALL(ct)) {
            wallmask |= 1u << c;
        } else {
            val = RD_IS_EQUIL(ct) ? 1.0f : rd_iso_at(cx, cy, cz);
            sum += val;
            ++nonwall;
        }
        v[c] = val;
    }
    if (wallmask != 0u) {
        const float sub = nonwall > 0 ? sum / (float)nonwall : 1.0f;
        for (int c = 0; c < 8; ++c)
            if (((wallmask >> c) & 1u) != 0u) v[c] = sub;
    }
    const uint cfg = mc_cube_index(v, iso);
    int finite = 1;
    for (int c = 0; c < 8; ++c) finite = finite && isfinite(v[c]);
    const uint cnt = finite != 0 ? rd_mc_nibble(cfg, 15) : 0u;)";

const char* kTriangleText = R"(        float tv[9];
        for (int k = 0; k < 3; ++k) {
            const int e = (int)rd_mc_nibble(cfg, 3 * (int)i + k);
            const int ca = rd_mc_edge_corner[2 * e], cb = rd_mc_edge_corner[2 * e + 1];
            const McVertex p = mc_vertex(gx + (ca & 1), gy + ((ca >> 1) & 1), gz + ((ca >> 2) & 1), v[ca], gx + (cb & 1), gy + ((cb >> 1) & 1), gz + ((cb >> 2) & 1), v[cb], iso);
            tv[3 * k] = p.x;
            tv[3 * k + 1] = p.y;
            tv[3 * k + 2] = p.z;
        })";

const char* kIsoRestText = R"(
        float n[3];
        n[0] = (tv[4] - tv[1]) * (tv[8] - tv[2]) - (tv[5] - tv[2]) * (tv[7] - tv[1]);
        n[1] = (tv[5] - tv[2]) * (tv[6] - tv[0]) - (tv[3] - tv[0]) * (tv[8] - tv[2]);
        n[2] = (tv[3] - tv[0]) * (tv[7] - tv[1]) - (tv[4] - tv[1]) * (tv[6] - tv[0]);
        const float len = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (len > 0.0f) {
            for (int k = 0; k < 3; ++k) n[k] = n[k] / len;
            float rgb[3];
            flat_shade(c0, n, b.f, rgb);
            (void)rd_tri(b, tv, pack_colour(rgb), mode, rd_frame);
        }
        RD_ISO_RECORD
    })";

}

const char* mc_corner_text() { return kCornerText; }
const char* mc_triangle_text() { return kTriangleText; }
const char* mc_shaded_tail_text() {
    return R"(
        float nn[3];
        nn[0] = (tv[4] - tv[1]) * (tv[8] - tv[2]) - (tv[5] - tv[2]) * (tv[7] - tv[1]);
        nn[1] = (tv[5] - tv[2]) * (tv[6] - tv[0]) - (tv[3] - tv[0]) * (tv[8] - tv[2]);
        nn[2] = (tv[3] - tv[0]) * (tv[7] - tv[1]) - (tv[4] - tv[1]) * (tv[6] - tv[0]);
        const float len = sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2]);
        if (len > 0.0f) {
            for (int k = 0; k < 3; ++k) nn[k] = nn[k] / len;
            float rgb[3];
            flat_shade(c0, nn, b.f, rgb);
            (void)rd_tri(b, tv, pack_colour(rgb), mode, rd_frame);
        }
    }
})";
}

void emit_mc_common(SectionContext& c, const std::string& extra) {
    const std::array<std::uint32_t, 3> d = iso_dual_dims(c.in);
    c.e.line("#define RD_DUAL_X " + std::to_string(std::max(d[0], 1u)));
    c.e.line("#define RD_DUAL_Y " + std::to_string(std::max(d[1], 1u)));
    c.e.line("#define RD_DUAL_CELLS " + std::to_string(static_cast<std::uint64_t>(d[0]) * d[1] * d[2]) + "u");
    c.e.line("#define RD_MC_MAXTRI " + std::to_string(mc::kMcMaxTriangles) + "u");
    if (!extra.empty()) c.e.line(extra);
    c.e.line(mc_vertex_text());
    c.e.line(mc_tables_text());
    std::string ec = "__constant int rd_mc_edge_corner[24] = {";
    for (int e = 0; e < 12; ++e) ec += std::to_string(mc::kMcEdgeCorner[e][0]) + ", " + std::to_string(mc::kMcEdgeCorner[e][1]) + (e < 11 ? ", " : "};");
    c.e.line(ec);
    c.e.line("static inline uint rd_mc_nibble(const uint cfg, const int n)\n{\n    return (mc_tri_words[2u * cfg + (uint)(n >> 3)] >> (uint)(4 * (n & 7))) & 15u;\n}");
}

void emit_iso_section(SectionContext& c) {
    if (c.iso == nullptr) throw Error(ErrorKind::Configuration, "GFX-4: an isosurface needs a scalar field (ProbeFrameOptions::iso_field)");
    const bool emit = c.st.iso_emit;
    const std::array<std::uint32_t, 3> d = iso_dual_dims(c.in);
    const model::BitGroup* kind = c.in.registry->celltypes.find("kind");
    bool has_equil = false;
    if (kind != nullptr)
        for (const std::string& v : kind->values) has_equil = has_equil || v == "equilibrium";
    emit_mc_common(c, has_equil ? "#define RD_IS_EQUIL(ct) (((ct) & CT_MASK_kind) == KIND_EQUILIBRIUM)" : "#define RD_IS_EQUIL(ct) (0)");
    const std::string p = "fld_" + c.iso->name;
    std::string sig = "static inline void rd_iso_cell(const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL " + p + "_t* restrict " + p +
                      ", GLOBAL uint* restrict rd_frame, const GLOBAL uint* restrict rd_settings" + (emit ? ", GLOBAL uint* restrict rd_isotri" : "") + ", const uint id, const uint mode)";
    std::string body;
    if (!c.st.raytrace) {
        body = std::string(kIsoHeadText) + kCornerText + "\n    for (uint i = 0u; i < cnt; ++i) {\n" + kTriangleText + kIsoRestText;
    } else {
        const std::string args = "const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL " + p + "_t* restrict " + p;
        c.e.line("static inline void rd_mc_corners(" + args + ", const int gx, const int gy, const int gz, const float iso, float* vout, uint* cfgout, uint* cntout)\n{\n" + kCornerText +
                 "\n    for (int c = 0; c < 8; ++c) vout[c] = v[c];\n    *cfgout = cfg;\n    *cntout = cnt;\n}");
        c.e.line(std::string("static inline void rd_mc_triangle(const int gx, const int gy, const int gz, const float* v, const uint cfg, const uint i, const float iso, float* tvout)\n{\n") + kTriangleText +
                 "\n    for (int k = 0; k < 9; ++k) tvout[k] = tv[k];\n}");
        body = std::string(kIsoHeadText) + "    float v[8];\n    uint cfg, cnt;\n    rd_mc_corners(fld_celltype, " + p + ", gx, gy, gz, iso, v, &cfg, &cnt);\n    for (uint i = 0u; i < cnt; ++i) {\n        float tv[9];\n        rd_mc_triangle(gx, gy, gz, v, cfg, i, iso, tv);" + kIsoRestText;
    }
    c.e.line(sig);
    c.e.line("{");
    const std::string record = R"(if (mode == 1u) {
            const uint o = (id * RD_MC_MAXTRI + i) * 11u;
            rd_isotri[o] = (uint)gx + (uint)RD_GLOB_X * ((uint)gy + (uint)RD_GLOB_Y * (uint)gz);
            rd_isotri[o + 1u] = i;
            for (int k = 0; k < 9; ++k) rd_isotri[o + 2u + (uint)k] = as_uint(tv[k]);
        })";
    const std::string tag = "RD_ISO_RECORD";
    body.replace(body.find(tag), tag.size(), emit ? record : std::string());
    c.e.line(body);
    if (emit)
        c.e.line("    if (mode == 1u)\n        for (uint i = cnt; i < RD_MC_MAXTRI; ++i) rd_isotri[(id * RD_MC_MAXTRI + i) * 11u] = 0xFFFFFFFFu;");
    c.e.line("}");
    for (const int pass : {1, 2}) {
        std::vector<model::KernelArg> args;
        args.push_back(sim_arg(*c.in.registry->fields.find("celltype")));
        args.push_back(sim_arg(*c.iso));
        args.push_back(own_arg(kFrameBuffer, model::Elem::u32));
        args.push_back(own_arg(kSettingsBuffer, model::Elem::u32, true));
        if (emit) args.push_back(own_arg(kIsoTriBuffer, model::Elem::u32));
        c.begin_kernel("rd_iso_" + std::to_string(pass), "", std::move(args), d);
        c.e.line(std::string("{\n    const uint id = (uint)get_global_id(0);\n    if (id >= RD_DUAL_CELLS) return;\n    rd_iso_cell(fld_celltype, ") + p + ", rd_frame, rd_settings" + (emit ? ", rd_isotri" : "") + ", id, " +
                 std::to_string(pass) + "u);\n}");
    }
}

void BlockRenderer::raster_iso(const int pass) {
    const std::string kernel = pass_kernel("rd_iso", pass);
    if (!st_.isosurface) return;
    const std::array<std::uint32_t, 3> d = iso_dual_dims(in_);
    const std::uint64_t cells = static_cast<std::uint64_t>(d[0]) * d[1] * d[2];
    if (cells == 0) return;
    launch_1d(kernel, cells);
}

std::vector<IsoTriangle> BlockRenderer::read_iso_triangles() const {
    if (!isotri_) throw Error(ErrorKind::InvalidArgument, "GFX-4: the isosurface triangles are kept only when the scene asks for them (IsoSurface::emit_triangles)");
    std::vector<IsoTriangle> out;
    const std::size_t words = iso_record_words(in_);
    if (words == 0) return out;
    std::vector<std::uint32_t> raw(words);
    in_.queue->read(*isotri_, 0, 4 * static_cast<std::uint64_t>(words), raw.data()).wait();
    for (std::size_t o = 0; o < words; o += 11) {
        if (raw[o] == 0xFFFFFFFFu) continue;
        IsoTriangle t;
        t.cell = raw[o];
        t.index = raw[o + 1];
        for (std::size_t k = 0; k < 9; ++k) std::memcpy(&t.v[k], &raw[o + 2 + k], 4);
        out.push_back(t);
    }
    return out;
}

}
