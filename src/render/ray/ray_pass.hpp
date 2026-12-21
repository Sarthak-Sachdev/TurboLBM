#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "render/core/settings_layout.hpp"
#include "render/raster/camera.hpp"

namespace turbolbm::render {

const char* ray_traverse_text();
const char* ray_hits_text();
const char* ray_optics_text();
const char* ray_shade_text();
const char* ray_trace_text();

inline constexpr std::size_t kRayWordsFirst = kSettingsRay.first;
inline constexpr std::size_t kRayNadirAt = 0, kRayZenithAt = 3, kRayDepthAt = 6, kRayIndexAt = 7, kRayTerminalAt = 8;
inline constexpr std::size_t kRaySettingsWords = kSettingsRay.count;
static_assert(kRayTerminalAt + 3 == kRaySettingsWords, "the offsets of the ray shading words do not fill the range of settings_layout.hpp");
std::array<std::uint32_t, kRaySettingsWords> ray_settings_words(const RasterScene&, int depth, float index, const std::array<float, 3>* terminal_colour = nullptr);
void check_ray_shading(int depth, float index);

}
