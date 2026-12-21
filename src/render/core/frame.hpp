#pragma once

#include <cstdint>
#include <vector>

namespace turbolbm::render {

struct Frame {
    std::uint32_t w = 0, h = 0;
    std::vector<std::uint32_t> colour, depth;
};

}
