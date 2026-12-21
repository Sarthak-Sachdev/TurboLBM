#include "render/core/binding.hpp"
#include "render/core/sections.hpp"

namespace turbolbm::render {

void emit_clear_section(SectionContext& c) {
    using model::Elem;
    c.begin_kernel("rd_px_clear", "__attribute__((reqd_work_group_size(8, 8, 1)))",
                   {own_arg(kFrameBuffer, Elem::u32), own_arg(kRayBuffer, Elem::u32)}, {c.st.width, c.st.height, 1});
    c.e.line(R"({
    const uint W = RD_WIDTH, H = RD_HEIGHT;
    const uint x = (uint)get_global_id(0), y = (uint)get_global_id(1);
    if (x >= W || y >= H) return;
    const uint i = y * W + x;
    rd_frame[i] = 0xFFFFFFFFu;
    rd_frame[W * H + i] = 0xFFFFFFFFu;
    rd_ray[2u * i] = 0xFFFFFFFFu;
    rd_ray[2u * i + 1u] = 0xFFFFFFFFu;
})");
}

}
