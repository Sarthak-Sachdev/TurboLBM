#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "render/raster/raster.hpp"

namespace turbolbm::render {

struct TracerScene {
    float range_min = 0.0f, range_max = 1.0f;
    std::array<float, 3> colour{1.0f, 1.0f, 1.0f};
    bool count_points = false;
};

inline constexpr std::size_t kTracerSettingsFirst = kSettingsTracers.first;
inline constexpr std::size_t kTracerSettingsWords = kSettingsTracers.count;
std::array<std::uint32_t, kTracerSettingsWords> tracer_settings_words(const TracerScene&, std::uint32_t owned_bound);

}
