#include "render/core/binding.hpp"
#include "render/core/sections.hpp"

namespace turbolbm::render {

void emit_probe_section(SectionContext& c) {
    using model::Elem;
    std::vector<model::KernelArg> args = c.sim_args();
    args.push_back(own_arg(kFrameBuffer, Elem::u32));
    const model::BlockGeometry& g = c.in.geometry;
    c.begin_kernel("rd_probe", "", std::move(args), g.owned);
    c.e.line(R"({
    const uint id = (uint)get_global_id(0);
    if ((ulong)id >= RD_OWNED_CELLS) return;
    const int gx = (int)(id % RD_OWN_X) + RD_OFF_X;
    const int gy = (int)((id / RD_OWN_X) % RD_OWN_Y) + RD_OFF_Y;
    const int gz = (int)(id / (RD_OWN_X * RD_OWN_Y)) + RD_OFF_Z;
    uint h = rd_mix(rd_mix(rd_mix(0x811C9DC5u, (uint)gx), (uint)gy), (uint)gz);
    for (int dz = -2; dz <= 2; ++dz)
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
                h = rd_mix(h, as_uint(rd_iso_at(gx + dx, gy + dy, gz + dz)));
                h = rd_mix(h, rd_ct_at(gx + dx, gy + dy, gz + dz) & (uint)RD_CT_SURFACE);
            }
    const long n = rd_cell(gx, gy, gz);)");
    if (c.colour != nullptr) {
        const std::string p = "fld_" + c.colour->name;
        for (std::uint32_t k = 0; k < c.colour->components; ++k)
            c.e.line("    h = rd_mix(h, as_uint((float)" + p + "_ld(" + p + ", (ulong)" + std::to_string(k) + "u * RD_NPAD + (ulong)n)));");
    }
    c.e.line(R"(    const ulong gi = (ulong)gx + (ulong)RD_GLOB_X * ((ulong)gy + (ulong)RD_GLOB_Y * (ulong)gz);
    atomic_xor(rd_frame + (uint)(gi % (ulong)(RD_WIDTH * RD_HEIGHT)), h);
})");
}

}
