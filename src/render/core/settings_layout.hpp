#pragma once

#include <cstddef>
#include <string>

namespace turbolbm::render {

inline constexpr std::size_t kSettingsBytes = 256;

struct SettingsRange {
    std::size_t first;
    std::size_t count;
};

inline constexpr SettingsRange kSettingsRaster{4, 18};
inline constexpr std::size_t kSetCamP = 0, kSetCamF = 3, kSetCamR = 6, kSetCamU = 9, kSetCamH = 12, kSetCamAspect = 13, kSetCamNear = 14, kSetWallColour = 15;
inline constexpr SettingsRange kSettingsIso{kSettingsRaster.first + kSettingsRaster.count, 4};
inline constexpr std::size_t kSetIsoValue = 0, kSetIsoColour = 1;
inline constexpr std::size_t kSetQValue = 0, kSetQRangeMin = 1, kSetQRangeMax = 2, kSetQMap = 3;
inline constexpr SettingsRange kSettingsTracers{kSettingsIso.first + kSettingsIso.count, 6};
inline constexpr std::size_t kSetTrRangeMin = 0, kSetTrRangeMax = 1, kSetTrColour = 2, kSetTrOwned = 5;
inline constexpr SettingsRange kSettingsRay{kSettingsTracers.first + kSettingsTracers.count, 11};
inline constexpr std::size_t kSliceWords = 7, kMaxSlices = 3;
inline constexpr SettingsRange kSettingsSlices{kSettingsRay.first + kSettingsRay.count, kSliceWords * kMaxSlices};
inline constexpr std::size_t kSetSlAxis = 0, kSetSlCell = 1, kSetSlSource = 2, kSetSlRangeMin = 3, kSetSlRangeMax = 4, kSetSlMap = 5, kSetSlOpacity = 6;

inline constexpr std::size_t kSettingsWordsUsed = kSettingsSlices.first + kSettingsSlices.count;

static_assert(kSettingsRaster.first == 4, "the words 0 to 3 of the settings buffer are the reserved words and the step");
static_assert(kSettingsIso.first == kSettingsRaster.first + kSettingsRaster.count, "the ranges of the raster and isosurface sections overlap or leave a gap");
static_assert(kSettingsTracers.first == kSettingsIso.first + kSettingsIso.count, "the ranges of the isosurface and tracer sections overlap or leave a gap");
static_assert(kSettingsRay.first == kSettingsTracers.first + kSettingsTracers.count, "the ranges of the tracer and ray shading sections overlap or leave a gap");
static_assert(kSettingsSlices.first == kSettingsRay.first + kSettingsRay.count && kSetSlOpacity + 1 == kSliceWords, "the slice range does not follow the ray shading range or does not match its words");
static_assert(kSetWallColour + 3 == kSettingsRaster.count && kSetIsoColour + 3 == kSettingsIso.count && kSetQMap + 1 == kSettingsIso.count && kSetTrOwned + 1 == kSettingsTracers.count, "a section range does not match its words");
static_assert(4 * kSettingsWordsUsed <= kSettingsBytes, "the sections of the settings buffer do not fit the buffer");

inline std::string settings_ix(const SettingsRange& r, const std::size_t offset) { return std::to_string(r.first + offset); }

}
