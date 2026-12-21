#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace turbolbm::sim {

struct ForceBody {
    std::uint32_t id = 0;
    std::uint32_t user = 0;
    std::optional<std::array<double, 3>> R;
};

struct ForceSeries {
    std::string set;
    std::vector<ForceBody> bodies;
    std::uint64_t start = 0, every = 1;
    std::uint32_t flush = 1000;
};

}
