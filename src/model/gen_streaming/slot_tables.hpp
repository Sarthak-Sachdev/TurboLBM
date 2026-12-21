#pragma once

#include <array>
#include <vector>

#include "model/lattice/lattice.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

struct SlotRef { int dir; int slot; };

struct SlotTables {
    int q = 0;
    std::array<std::vector<SlotRef>, 2> load, store;
    std::array<std::vector<int>, 2> redirect_slot;
    std::vector<int> redirect_test;
};

int s_p(int k, unsigned parity) noexcept;

SlotTables slot_tables(const turbolbm::Lattice&);

SlotRef store_target(const SlotTables&, WallMode, unsigned parity, int k, bool target_wall_like);

}
