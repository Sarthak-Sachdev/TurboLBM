#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "sim/geometry/faces.hpp"

namespace turbolbm::sim::geo {

struct Issue {
    std::string requirement;
    std::uint64_t count = 0;
    std::array<std::uint32_t, 3> first{};
    std::string text;
};

std::vector<Issue> consistency(const Grid&, std::span<const FaceSpec>, std::array<bool, 5> enabled);

}
