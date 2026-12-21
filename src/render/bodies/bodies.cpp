#include "render/bodies/bodies.hpp"

#include <string>
#include <vector>

#include "base/error.hpp"
#include "render/core/binding.hpp"
#include "render/core/block_renderer.hpp"
#include "render/core/sections.hpp"
#include "render/mc/mc_section.hpp"

namespace turbolbm::render {

std::string body_predicate_text(const bool has_wall) {
    return std::string(R"(static inline float rd_sb_at(const GLOBAL float* restrict sb, const int gx, const int gy, const int gz)
{
    const long n = rd_cell(gx, gy, gz);
    return n < 0 ? -1.0f : sb[n];
}
)") + (has_wall ? "#define RD_IS_BODY(ct, s) (((ct) & CT_MASK_kind) == KIND_WALL && (s) >= 0.0f)" : "#define RD_IS_BODY(ct, s) (0)");
}

BodyDualBox body_dual_box(const BlockInputs& in) {
    const mc::McDualBox m = block_dual_cells(in);
    BodyDualBox b{m.lo, m.hi};
    for (std::size_t a = 0; a < 3; ++a)
        if (in.periodic[a] && in.offset[a] == 0) b.lo[a] = -1;
    return b;
}

namespace {

const std::string kBodyCellHead = R"(    const int gx = (int)(id % RD_BD_X) + RD_BD_LO_X;
    const int gy = (int)((id / RD_BD_X) % RD_BD_Y) + RD_BD_LO_Y;
    const int gz = (int)(id / (RD_BD_X * RD_BD_Y)) + RD_BD_LO_Z;
    const float iso = 0.0f;
    float v[8];
    for (int c = 0; c < 8; ++c) {
        const int cx = gx + (c & 1), cy = gy + ((c >> 1) & 1), cz = gz + ((c >> 2) & 1);
        const int qx = RD_PER_X != 0 && cx < 0 ? 0 : (RD_PER_X != 0 && cx >= RD_GLOB_X ? RD_GLOB_X - 1 : cx);
        const int qy = RD_PER_Y != 0 && cy < 0 ? 0 : (RD_PER_Y != 0 && cy >= RD_GLOB_Y ? RD_GLOB_Y - 1 : cy);
        const int qz = RD_PER_Z != 0 && cz < 0 ? 0 : (RD_PER_Z != 0 && cz >= RD_GLOB_Z ? RD_GLOB_Z - 1 : cz);
        const bool beyond = qx != cx || qy != cy || qz != cz;
        const float s = rd_sb_at(rd_sb, qx, qy, qz);
        const bool body = RD_IS_BODY(rd_ct_at(qx, qy, qz), s);
        v[c] = body ? (beyond ? -(s + 1.0e-30f) : s) : fmin(s, -1.0e-30f);
    }
    const uint cfg = mc_cube_index(v, iso);
    int finite = 1;
    for (int c = 0; c < 8; ++c) finite = finite && isfinite(v[c]);
    const uint cnt = finite != 0 ? rd_mc_nibble(cfg, 15) : 0u;
    if (cnt == 0u) return;
    const Basis b = rd_basis(rd_settings);
    const float c0[3] = {as_float(rd_settings[)" + settings_ix(kSettingsRaster, kSetWallColour) + "]), as_float(rd_settings[" + settings_ix(kSettingsRaster, kSetWallColour + 1) + "]), as_float(rd_settings[" +
                                    settings_ix(kSettingsRaster, kSetWallColour + 2) + R"(])};
    for (uint i = 0u; i < cnt; ++i) {
)";

}

void emit_body_section(SectionContext& c) {
    if (!c.st.isosurface && !c.st.qcriterion) emit_mc_common(c, "");
    const model::FieldSpec& ct = *c.in.registry->fields.find("celltype");
    const BodyDualBox box = body_dual_box(c.in);
    std::array<std::uint32_t, 3> d{};
    static const char axis[3] = {'X', 'Y', 'Z'};
    for (std::size_t a = 0; a < 3; ++a) {
        d[a] = box.hi[a] > box.lo[a] ? static_cast<std::uint32_t>(box.hi[a] - box.lo[a]) : 0u;
        c.e.line(std::string("#define RD_BD_LO_") + axis[a] + " " + std::to_string(box.lo[a]));
        if (a < 2) c.e.line(std::string("#define RD_BD_") + axis[a] + " " + std::to_string(std::max(d[a], 1u)));
    }
    c.e.line("#define RD_BD_CELLS " + std::to_string(static_cast<std::uint64_t>(d[0]) * d[1] * d[2]) + "u");
    c.e.line("static inline void rd_body_cell(const GLOBAL fld_celltype_t* restrict fld_celltype, const GLOBAL float* restrict rd_sb, GLOBAL uint* restrict rd_frame, const GLOBAL uint* restrict rd_settings, const uint id, const uint mode)\n{");
    c.e.line(kBodyCellHead + mc_triangle_text() + mc_shaded_tail_text());
    for (const int pass : {1, 2}) {
        c.begin_kernel("rd_body_" + std::to_string(pass), "", {sim_arg(ct), own_arg(kBodyBuffer, model::Elem::f32, true), own_arg(kFrameBuffer, model::Elem::u32), own_arg(kSettingsBuffer, model::Elem::u32, true)}, d);
        c.e.line("{\n    const uint id = (uint)get_global_id(0);\n    if (id >= RD_BD_CELLS) return;\n    rd_body_cell(fld_celltype, rd_sb, rd_frame, rd_settings, id, " + std::to_string(pass) + "u);\n}");
    }
}

std::shared_ptr<backend::Buffer> make_body_buffer(const BlockInputs& in, std::span<const float> padded) {
    const std::uint64_t npad = in.geometry.cells_padded();
    if (padded.size() != npad) throw Error(ErrorKind::Internal, "GFX-37: the body sample of a block has one value per padded cell");
    std::shared_ptr<backend::Buffer> b = in.device->allocate(backend::BufferDesc{4 * npad, false, false});
    (void)in.queue->write(*b, 0, 4 * npad, padded.data());
    in.queue->finish();
    return b;
}

void BlockRenderer::set_bodies(std::shared_ptr<backend::Buffer> sample) {
    if (!st_.bodies) throw Error(ErrorKind::Internal, "GFX-37: the body sample needs RenderSettings::bodies");
    sb_ = std::move(sample);
}

void BlockRenderer::raster_bodies(const int pass) {
    const std::string kernel = pass_kernel("rd_body", pass);
    if (!st_.bodies) return;
    if (!sb_) throw Error(ErrorKind::Internal, "GFX-37: the body sample of the block was not set");
    const BodyDualBox box = body_dual_box(in_);
    std::uint64_t cells = 1;
    for (std::size_t a = 0; a < 3; ++a) cells *= box.hi[a] > box.lo[a] ? static_cast<std::uint64_t>(box.hi[a] - box.lo[a]) : 0u;
    if (cells == 0) return;
    launch_1d(kernel, cells);
}

}
