#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "render/ray/shade.h"

namespace turbolbm::render::ray {

struct TraceStats {
    int traversals = 0;
    int surface_hits = 0;
    int fallback_normals = 0;
    bool record = false;
    std::vector<std::array<float, 6>> secondary;
};

struct HostScene {
    int n[3];
    const float* phi;
    const unsigned char* wall;
    float isovalue;
    float index;
    float sky_nadir[3];
    float sky_zenith[3];
    float wall_colour[3];
    float terminal_colour[3];
    int max_level;
    float forward[3] = {0.0f, 0.0f, 0.0f};
    bool secondary_offset = true;
};

inline void sh_note(const RayCtx* c, const int secondary, const float* o, const float* d, const RayHit* h) {
    TraceStats* st = c->stats;
    if (st == nullptr) return;
    ++st->traversals;
    if (secondary == 0 || !st->record) return;
    std::array<float, 6> seg{};
    float t = h->t;
    if (h->kind == 0) {
        t = std::numeric_limits<float>::infinity();
        for (int a = 0; a < 3; ++a)
            if (d[a] != 0.0f) t = std::fmin(t, ((d[a] > 0.0f ? c->whi[a] : c->wlo[a]) - o[a]) / d[a]);
        if (!(t >= 0.0f) || !std::isfinite(t)) t = 0.0f;
    }
    for (int a = 0; a < 3; ++a) {
        seg[static_cast<std::size_t>(a)] = o[a];
        seg[static_cast<std::size_t>(3 + a)] = o[a] + t * d[a];
    }
    st->secondary.push_back(seg);
}

inline void sh_note_surface(const RayCtx* c, const int fallback) {
    TraceStats* st = c->stats;
    if (st == nullptr) return;
    ++st->surface_hits;
    st->fallback_normals += fallback != 0 ? 1 : 0;
}

inline void host_trace(const HostScene& s, const float* o, const float* d, const float t_start, float* rgb, TraceStats* stats) {
    RayCtx c{};
    c.scene.wm.flag = s.wall;
    for (int a = 0; a < 3; ++a) {
        c.scene.wm.lo[a] = 0;
        c.scene.wm.n[a] = s.n[a];
        c.scene.n[a] = s.n[a];
    }
    c.scene.phi = s.phi;
    c.iso = s.isovalue;
    c.index = s.index;
    c.max_level = s.max_level;
    c.offset_on = s.secondary_offset ? 1 : 0;
    const int own_lo[3] = {0, 0, 0}, per[3] = {0, 0, 0};
    ray_region(own_lo, s.n, s.n, per, 0, c.ilo, c.ihi);
    ray_region(own_lo, s.n, s.n, per, 1, c.wlo, c.whi);
    c.cells = 1;
    for (int a = 0; a < 3; ++a) {
        c.clo[a] = 0;
        c.chi[a] = s.n[a] - 1;
        c.cells = c.cells != 0 && c.chi[a] > c.clo[a];
        c.nadir[a] = s.sky_nadir[a];
        c.zenith[a] = s.sky_zenith[a];
        c.wall_colour[a] = s.wall_colour[a];
        c.liquid[a] = s.terminal_colour[a];
        c.fwd[a] = d[a];
    }
    if (s.forward[0] != 0.0f || s.forward[1] != 0.0f || s.forward[2] != 0.0f)
        for (int a = 0; a < 3; ++a) c.fwd[a] = s.forward[a];
    c.stats = stats;
    float p[3];
    for (int a = 0; a < 3; ++a) p[a] = o[a] + d[a] * t_start;
    if (ray_trace_primary(&c, p, d, t_start, rgb) == 0xFFFFFFFFu) cam::sky_colour(d, c.nadir, c.zenith, rgb);
}

}
