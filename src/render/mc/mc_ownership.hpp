#pragma once

#include <algorithm>
#include <array>

namespace turbolbm::render::mc {

struct McDualBox {
    std::array<int, 3> lo, hi;
};

inline McDualBox mc_owned_dual_cells(std::array<int, 3> owned_lo, std::array<int, 3> owned_hi, std::array<int, 3> global_n, std::array<bool, 3> periodic) {
    McDualBox b{owned_lo, owned_hi};
    for (int a = 0; a < 3; ++a)
        if (!periodic[a]) b.hi[a] = std::min(b.hi[a], global_n[a] - 1);
    return b;
}

}
