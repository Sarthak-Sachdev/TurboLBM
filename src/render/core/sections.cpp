#include "render/core/sections.hpp"

namespace turbolbm::render {

void emit_clear_section(SectionContext&);
void emit_probe_section(SectionContext&);
void emit_raster_section(SectionContext&);
void emit_iso_section(SectionContext&);
bool iso_section_enabled(const SectionContext&);
void emit_tracer_section(SectionContext&);
void emit_ray_section(SectionContext&);
bool ray_section_enabled(const SectionContext&);
void emit_slice_section(SectionContext&);
bool slice_section_enabled(const SectionContext&);
void emit_q_section(SectionContext&);
void emit_body_section(SectionContext&);

std::span<const Section> render_sections() {
    static const Section list[] = {
        {"clear", emit_clear_section},
        {"probe", emit_probe_section},
        {"raster", emit_raster_section},
        {"iso", emit_iso_section, iso_section_enabled},
        {"tracers", emit_tracer_section, [](const SectionContext& c) { return c.st.tracers; }},
        {"ray", emit_ray_section, ray_section_enabled},
        {"slices", emit_slice_section, slice_section_enabled},
        {"qcrit", emit_q_section, [](const SectionContext& c) { return c.st.qcriterion; }},
        {"bodies", emit_body_section, [](const SectionContext& c) { return c.st.bodies; }},
    };
    return list;
}

}
