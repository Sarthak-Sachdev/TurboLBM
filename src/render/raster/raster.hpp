#pragma once

#include <array>
#include <cstdint>

#include "render/core/settings_layout.hpp"
#include "render/raster/camera.hpp"

namespace turbolbm::render {

inline constexpr std::size_t kRasterSettingsFirst = kSettingsRaster.first;
inline constexpr std::size_t kRasterSettingsWords = kSettingsRaster.count + kSettingsIso.count;
std::array<std::uint32_t, kRasterSettingsWords> raster_settings_words(const RasterScene&);

const char* camera_header_text();

}
