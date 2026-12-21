#ifdef __cplusplus
#pragma once
namespace turbolbm::render::slm {
#define SLM_FN inline
#else
#define SLM_FN static inline
#endif

SLM_FN float slice_scale(const float s, const float lo, const float hi)
{
    const float g = (s - lo) / (hi - lo);
    return g >= 0.0f ? (g > 1.0f ? 1.0f : g) : 0.0f;
}

SLM_FN void slice_colour(const unsigned int map, const float g, float rgb[3])
{
    const float vir[15] = {68.0f, 1.0f, 84.0f, 59.0f, 82.0f, 139.0f, 33.0f, 145.0f, 140.0f, 94.0f, 201.0f, 98.0f, 253.0f, 231.0f, 37.0f};
    const float div[9] = {59.0f, 76.0f, 192.0f, 221.0f, 221.0f, 221.0f, 180.0f, 4.0f, 38.0f};
    if (map == 1u || map == 2u) {
        const int segments = map == 1u ? 4 : 2;
        const float f = g * (float)segments;
        int i = (int)f;
        if (i > segments - 1) i = segments - 1;
        if (i < 0) i = 0;
        const float a = f - (float)i;
        for (int k = 0; k < 3; ++k) {
            const float c0 = map == 1u ? vir[3 * i + k] : div[3 * i + k];
            const float c1 = map == 1u ? vir[3 * i + 3 + k] : div[3 * i + 3 + k];
            rgb[k] = (c0 + a * (c1 - c0)) / 255.0f;
        }
        return;
    }
    for (int k = 0; k < 3; ++k) rgb[k] = g;
}

SLM_FN bool slice_door(const unsigned int i, const unsigned int j, const float opacity)
{
    const unsigned int pattern[16] = {0u, 8u, 2u, 10u, 12u, 4u, 14u, 6u, 3u, 11u, 1u, 9u, 15u, 7u, 13u, 5u};
    return ((float)pattern[4u * (j & 3u) + (i & 3u)] + 0.5f) / 16.0f < opacity;
}

#ifdef __cplusplus
#undef SLM_FN
}
#endif
