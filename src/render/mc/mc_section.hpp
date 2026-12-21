#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "render/core/inputs.hpp"
#include "render/mc/mc_ownership.hpp"

namespace turbolbm::render {

mc::McDualBox block_dual_cells(const BlockInputs&);
std::array<std::uint32_t, 3> iso_dual_dims(const BlockInputs&);
#define TURBOLBM_MC_SHARED_CELL_TEXT 1
const char* mc_corner_text();
const char* mc_triangle_text();
const char* mc_shaded_tail_text();
struct SectionContext;
void emit_mc_common(SectionContext&, const std::string& extra);
std::size_t iso_record_words(const BlockInputs&);

const char* mc_vertex_text();
const char* mc_tables_text();

}
