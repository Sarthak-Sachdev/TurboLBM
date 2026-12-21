#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "render/core/settings_layout.hpp"
#include "render/raster/camera.hpp"

namespace turbolbm::render {

enum class SliceSource : std::uint32_t { u = 0, ux = 1, uy = 2, uz = 3, rho = 4, T = 5, phi = 6, fill = 7 };
inline constexpr std::array<std::string_view, 8> kSliceSourceNames{"u", "ux", "uy", "uz", "rho", "T", "phi", "fill"};
std::optional<SliceSource> slice_source(std::string_view name);
std::string_view slice_registry_field(SliceSource);
std::optional<std::uint32_t> slice_colormap(std::string_view name);

std::array<std::uint32_t, kSettingsSlices.count> slice_settings_words(std::span<const SliceScene>);

const char* slice_map_text();

}
