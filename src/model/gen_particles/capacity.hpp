#pragma once

#include <algorithm>
#include <cstdint>

namespace turbolbm::model {

inline std::uint64_t lagrangian_capacity(std::uint64_t declared, std::uint64_t n0, std::uint32_t blocks) {
    if (declared > 0) return declared;
    const std::uint64_t b = blocks == 0 ? 1 : blocks;
    const std::uint64_t d = 2 * b;
    return std::max<std::uint64_t>(1024, (3 * n0 + d - 1) / d);
}

}
