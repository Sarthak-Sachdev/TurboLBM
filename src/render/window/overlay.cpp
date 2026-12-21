#include "render/window/overlay.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "render/raster/camera.h"
#include "render/slices/slice_map.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace turbolbm::render {

namespace {

void fill_strip(std::uint32_t* px, const std::uint32_t w, const OverlayRect& r, const std::uint32_t map) {
    const std::uint32_t n = r.y1 - r.y0;
    for (std::uint32_t y = r.y0; y < r.y1; ++y) {
        const float g = n > 1 ? static_cast<float>(r.y1 - 1 - y) / static_cast<float>(n - 1) : 0.0f;
        float rgb[3];
        slm::slice_colour(map, g, rgb);
        const std::uint32_t c = dib_of(cam::pack_colour(rgb));
        for (std::uint32_t x = r.x0; x < r.x1; ++x) px[static_cast<std::size_t>(y) * w + x] = c;
    }
}

#ifdef _WIN32
void darken(std::uint32_t* px, const std::uint32_t w, const std::uint32_t h, int x0, int y0, int x1, int y1, const unsigned shift = 1) {
    const std::uint32_t mask = (0xFFu >> shift) * 0x010101u;
    x0 = std::max(x0, 0);
    y0 = std::max(y0, 0);
    x1 = std::min(x1, static_cast<int>(w));
    y1 = std::min(y1, static_cast<int>(h));
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) {
            std::uint32_t& p = px[static_cast<std::size_t>(y) * w + x];
            p = (p >> shift) & mask;
        }
}

struct Gdi {
    HDC dc = nullptr;
    HBITMAP bm = nullptr;
    HFONT font = nullptr;
    HGDIOBJ old_bm = nullptr, old_font = nullptr;
    Gdi() = default;
    Gdi(const Gdi&) = delete;
    Gdi& operator=(const Gdi&) = delete;
    ~Gdi() {
        if (old_font != nullptr) SelectObject(dc, old_font);
        if (font != nullptr) DeleteObject(font);
        if (old_bm != nullptr) SelectObject(dc, old_bm);
        if (bm != nullptr) DeleteObject(bm);
        if (dc != nullptr) DeleteDC(dc);
    }
};

std::wstring wide(const std::string& s) { return std::wstring(s.begin(), s.end()); }

std::vector<std::string> lines_of(const std::string& s) {
    std::vector<std::string> v;
    std::size_t a = 0;
    while (a < s.size()) {
        const std::size_t b = s.find('\n', a);
        v.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
        if (b == std::string::npos) break;
        a = b + 1;
    }
    return v;
}
#endif

}

OverlayRect overlay_bar_rect(const std::uint32_t w, const std::uint32_t h) {
    const std::uint32_t margin = std::max<std::uint32_t>(8, w / 60), width = std::max<std::uint32_t>(10, w / 48);
    OverlayRect r;
    r.x1 = w > margin ? w - margin : w;
    r.x0 = r.x1 > width ? r.x1 - width : 0;
    r.y0 = h / 5;
    r.y1 = h - h / 5;
    return r;
}

void draw_overlay(std::vector<std::uint32_t>& px, const std::uint32_t w, const std::uint32_t h, const Overlay& o) {
    if (w == 0 || h == 0 || px.size() < static_cast<std::size_t>(w) * h) return;
    const OverlayRect r = overlay_bar_rect(w, h);
#ifdef _WIN32
    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof bi.bmiHeader;
    bi.bmiHeader.biWidth = static_cast<LONG>(w);
    bi.bmiHeader.biHeight = -static_cast<LONG>(h);
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    thread_local Gdi g;
    thread_local std::uint32_t gw = 0, gh = 0;
    thread_local void* bits = nullptr;
    if (g.dc == nullptr) g.dc = CreateCompatibleDC(nullptr);
    if (g.dc == nullptr) return;
    HDC dc = g.dc;
    const int fh = std::clamp(static_cast<int>(h) / 40, 11, 28), m = static_cast<int>(std::max<std::uint32_t>(8, w / 60));
    if (g.bm == nullptr || gw != w || gh != h) {
        if (g.old_font != nullptr) SelectObject(dc, g.old_font);
        if (g.font != nullptr) DeleteObject(g.font);
        if (g.old_bm != nullptr) SelectObject(dc, g.old_bm);
        if (g.bm != nullptr) DeleteObject(g.bm);
        g.font = nullptr;
        g.old_font = g.old_bm = nullptr;
        gw = gh = 0;
        g.bm = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
        if (g.bm == nullptr || bits == nullptr) return;
        g.old_bm = SelectObject(dc, g.bm);
        g.font = CreateFontW(-fh, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
        g.old_font = SelectObject(dc, g.font);
        gw = w;
        gh = h;
    }
    std::uint32_t* p = static_cast<std::uint32_t*>(bits);
    std::memcpy(p, px.data(), static_cast<std::size_t>(w) * h * 4);
    const auto width_of = [&](const std::string& s) {
        SIZE z{};
        const std::wstring ws = wide(s);
        GetTextExtentPoint32W(dc, ws.c_str(), static_cast<int>(ws.size()), &z);
        return static_cast<int>(z.cx);
    };
    struct Text {
        int x, y;
        UINT align;
        std::string s;
    };
    std::vector<Text> texts;
    if (o.help) {
        const std::vector<std::string> ls = lines_of(o.help_text);
        int tw = 0;
        for (const std::string& l : ls) tw = std::max(tw, width_of(l));
        const int pad = fh / 2;
        darken(p, w, h, m, m, m + tw + 2 * pad, m + static_cast<int>(ls.size()) * fh + 2 * pad, 2);
        for (std::size_t i = 0; i < ls.size(); ++i) texts.push_back({m + pad, m + pad + static_cast<int>(i) * fh, TA_LEFT | TA_TOP, ls[i]});
    } else {
        const std::string hint = "H: help";
        darken(p, w, h, m, m, m + width_of(hint) + fh / 2, m + fh + fh / 4);
        texts.push_back({m + fh / 4, m + fh / 8, TA_LEFT | TA_TOP, hint});
    }
    if (!o.status.empty()) {
        darken(p, w, h, m, static_cast<int>(h) - m - fh - fh / 4, m + width_of(o.status) + fh / 2, static_cast<int>(h) - m);
        texts.push_back({m + fh / 4, static_cast<int>(h) - m - fh - fh / 8, TA_LEFT | TA_TOP, o.status});
    }
    std::vector<int> tick_y;
    if (o.bar) {
        int tw = 0;
        std::vector<std::string> ticks;
        for (int k = 0; k <= 4; ++k) {
            char b[32];
            std::snprintf(b, sizeof b, "%.3g", static_cast<double>(o.bar->lo + (o.bar->hi - o.bar->lo) * static_cast<float>(k) / 4.0f));
            ticks.push_back(b);
            tw = std::max(tw, width_of(b));
            tick_y.push_back(static_cast<int>(r.y1) - 1 - static_cast<int>((static_cast<std::int64_t>(r.y1 - r.y0 - 1) * k) / 4));
        }
        const int x0 = static_cast<int>(r.x0), x1 = static_cast<int>(r.x1);
        darken(p, w, h, std::min(x0 - tw - 12, x1 - width_of(o.bar->label) - 4), static_cast<int>(r.y0) - fh - 10, x1 + 4, static_cast<int>(r.y1) + fh / 2 + 4);
        fill_strip(p, w, r, o.bar->map);
        for (int k = 0; k <= 4; ++k) texts.push_back({x0 - 8, tick_y[k] - fh / 2, TA_RIGHT | TA_TOP, ticks[k]});
        texts.push_back({x1, static_cast<int>(r.y0) - 4, TA_RIGHT | TA_BOTTOM, o.bar->label});
    }
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, RGB(235, 235, 235));
    for (const Text& t : texts) {
        SetTextAlign(dc, t.align);
        const std::wstring ws = wide(t.s);
        TextOutW(dc, t.x, t.y, ws.c_str(), static_cast<int>(ws.size()));
    }
    if (o.bar) {
        SelectObject(dc, GetStockObject(DC_PEN));
        SetDCPenColor(dc, RGB(235, 235, 235));
        const int x0 = static_cast<int>(r.x0) - 1, x1 = static_cast<int>(r.x1), y0 = static_cast<int>(r.y0) - 1, y1 = static_cast<int>(r.y1);
        MoveToEx(dc, x0, y0, nullptr);
        LineTo(dc, x1, y0);
        LineTo(dc, x1, y1);
        LineTo(dc, x0, y1);
        LineTo(dc, x0, y0);
        for (const int y : tick_y) {
            MoveToEx(dc, x0 - 5, y, nullptr);
            LineTo(dc, x0, y);
        }
    }
    GdiFlush();
    std::memcpy(px.data(), p, static_cast<std::size_t>(w) * h * 4);
#else
    if (o.bar) fill_strip(px.data(), w, r, o.bar->map);
#endif
}

}
