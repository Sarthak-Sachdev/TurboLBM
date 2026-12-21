#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "render/core/frame.hpp"
#include "render/raster/camera.hpp"

namespace turbolbm::render {

struct Composite {
    std::uint32_t w = 0, h = 0;
    std::vector<std::uint32_t> colour, depth;
};

Composite composite_blocks(std::span<const Frame>, const CameraSetup&, const SkySpec&);

std::vector<std::uint8_t> composite_rgba(const Composite&);

}
