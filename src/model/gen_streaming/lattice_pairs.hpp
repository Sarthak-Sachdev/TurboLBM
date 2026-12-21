#pragma once

#include "model/lattice/lattice.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

int opposite(int k) noexcept;

void check_pairing(const turbolbm::Lattice&);

void check_block(const turbolbm::Lattice&, const BlockGeometry&);

}
