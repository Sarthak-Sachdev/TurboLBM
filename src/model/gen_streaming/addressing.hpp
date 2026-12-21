#pragma once

#include <cstdint>

#include "model/gen_streaming/slot_tables.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

std::uint64_t neighbour_index(const BlockGeometry&, const turbolbm::Lattice&, std::uint64_t n, int k);

std::uint64_t load_address(const BlockGeometry&, const turbolbm::Lattice&, std::uint64_t n, int k, unsigned parity);

std::uint64_t store_address(const BlockGeometry&, const turbolbm::Lattice&, WallMode, std::uint64_t n, int k,
                            unsigned parity, bool target_wall_like);

std::uint64_t outgoing_address(const BlockGeometry&, const turbolbm::Lattice&, WallMode, std::uint64_t n, int k,
                               unsigned parity, bool target_wall_like);

std::uint64_t load_address(const BlockGeometry&, const turbolbm::Lattice&, const SlotTables&, std::uint64_t n, int k, unsigned parity);
std::uint64_t store_address(const BlockGeometry&, const turbolbm::Lattice&, const SlotTables&, WallMode, std::uint64_t n, int k,
                            unsigned parity, bool target_wall_like);
std::uint64_t outgoing_address(const BlockGeometry&, const turbolbm::Lattice&, const SlotTables&, WallMode, std::uint64_t n, int k,
                               unsigned parity, bool target_wall_like);

enum class RefileChange : std::uint32_t { plus_end_to_wall = 0, plus_end_from_wall = 1,
                                          minus_end_to_wall = 2, minus_end_from_wall = 3 };

struct SlotCopy { std::uint64_t src, dst; };

SlotCopy refile_addresses(const BlockGeometry&, std::uint64_t m, int k, unsigned parity, RefileChange);

}
