#pragma once

#include <cstdint>

namespace turbolbm::render::mc {

inline constexpr int kMcEdgeCorner[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};

namespace tables {
#define TURBOLBM_MC_DECL(type, name, n) inline constexpr type name[n]
#define TURBOLBM_MC_U32 std::uint32_t
#define TURBOLBM_MC_U16 std::uint16_t
#include "render/mc/mc_tables.inc"
#undef TURBOLBM_MC_DECL
#undef TURBOLBM_MC_U32
#undef TURBOLBM_MC_U16
}

inline constexpr int kMcMaxTriangles = TURBOLBM_MC_MAX_TRIANGLES;
#undef TURBOLBM_MC_MAX_TRIANGLES
#undef TURBOLBM_MC_TOTAL_TRIANGLES

constexpr unsigned mc_edge_mask(unsigned cfg) { return tables::mc_edge_mask[cfg & 255u]; }

constexpr unsigned mc_nibble(unsigned cfg, int n) { return (tables::mc_tri_words[2 * (cfg & 255u) + static_cast<unsigned>(n >> 3)] >> (4 * (n & 7))) & 15u; }

constexpr int mc_triangle_count(unsigned cfg) { return static_cast<int>(mc_nibble(cfg, 15)); }

constexpr int mc_triangle_edge(unsigned cfg, int tri, int k) { return static_cast<int>(mc_nibble(cfg, 3 * tri + k)); }

}
