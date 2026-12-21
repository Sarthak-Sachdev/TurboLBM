#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace turbolbm::render {

inline std::uint32_t dib_of(const std::uint32_t v) { return ((v & 0xFFu) << 16) | (v & 0xFF00u) | ((v >> 16) & 0xFFu); }

struct OverlayBar {
    std::string label;
    std::uint32_t map = 1;
    float lo = 0.0f, hi = 1.0f;
    bool operator==(const OverlayBar&) const = default;
};

struct Overlay {
    std::optional<OverlayBar> bar;
    bool help = false;
    std::string help_text;
    std::string status;
    bool operator==(const Overlay&) const = default;
};

struct OverlayRect {
    std::uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};
OverlayRect overlay_bar_rect(std::uint32_t w, std::uint32_t h);

void draw_overlay(std::vector<std::uint32_t>& px, std::uint32_t w, std::uint32_t h, const Overlay&);

}
