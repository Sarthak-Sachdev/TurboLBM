#ifdef __cplusplus
#pragma once
#include <cmath>
#include <cstdint>
namespace turbolbm::render::cam {
#define CAM_FN inline
#define CAM_REF(T) const T&
typedef std::uint32_t cam_uint;
#define CAM_SQRT(x) std::sqrt(x)
#define CAM_RINT(x) std::nearbyint(x)
#define CAM_ABS(x) std::fabs(x)
#else
#define CAM_FN static inline
#define CAM_REF(T) const T
typedef unsigned int cam_uint;
#define CAM_SQRT(x) sqrt(x)
#define CAM_RINT(x) rint(x)
#define CAM_ABS(x) fabs(x)
#endif

typedef struct Basis {
    float p[3];
    float f[3];
    float r[3];
    float u[3];
    float h;
    float aspect;
    float near_d;
    cam_uint width;
    cam_uint height;
} Basis;

CAM_FN void pixel_ray(CAM_REF(Basis) b, const cam_uint i, const cam_uint j, float d[3])
{
    const float sx = (2.0f * ((float)i + 0.5f) / (float)b.width - 1.0f) * b.h * b.aspect;
    const float sy = (1.0f - 2.0f * ((float)j + 0.5f) / (float)b.height) * b.h;
    float v[3];
    for (int k = 0; k < 3; ++k) v[k] = b.f[k] + sx * b.r[k] + sy * b.u[k];
    const float len = CAM_SQRT(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    for (int k = 0; k < 3; ++k) d[k] = v[k] / len;
}

CAM_FN float ray_start(CAM_REF(Basis) b, const float d[3])
{
    return b.near_d / (d[0] * b.f[0] + d[1] * b.f[1] + d[2] * b.f[2]);
}

CAM_FN bool project(CAM_REF(Basis) b, const float x[3], float xy[2], float* z)
{
    const float q0 = x[0] - b.p[0], q1 = x[1] - b.p[1], q2 = x[2] - b.p[2];
    const float zz = q0 * b.f[0] + q1 * b.f[1] + q2 * b.f[2];
    const float qr = q0 * b.r[0] + q1 * b.r[1] + q2 * b.r[2];
    const float qu = q0 * b.u[0] + q1 * b.u[1] + q2 * b.u[2];
    xy[0] = 0.5f * (float)b.width * (1.0f + qr / (zz * b.h * b.aspect));
    xy[1] = 0.5f * (float)b.height * (1.0f - qu / (zz * b.h));
    *z = zz;
    return zz >= b.near_d;
}

CAM_FN void sky_colour(const float d[3], const float nadir[3], const float zenith[3], float rgb[3])
{
    const float g = 0.5f * (1.0f + d[2]);
    for (int k = 0; k < 3; ++k) rgb[k] = nadir[k] + g * (zenith[k] - nadir[k]);
}

CAM_FN cam_uint pack_colour(const float rgb[3])
{
    cam_uint out = 0u;
    for (int k = 0; k < 3; ++k) {
        float c = rgb[k];
        c = c < 0.0f ? 0.0f : (c > 1.0f ? 1.0f : c);
        out |= (cam_uint)CAM_RINT(255.0f * c) << (8 * k);
    }
    return out;
}

CAM_FN float grey_map(const float s, const float smin, const float smax)
{
    const float g = (s - smin) / (smax - smin);
    return g < 0.0f ? 0.0f : (g > 1.0f ? 1.0f : g);
}

CAM_FN void flat_shade(const float c0[3], const float n[3], const float f[3], float rgb[3])
{
    const float k = 0.2f + 0.8f * CAM_ABS(n[0] * f[0] + n[1] * f[1] + n[2] * f[2]);
    for (int i = 0; i < 3; ++i) rgb[i] = c0[i] * k;
}

#ifdef __cplusplus
#undef CAM_FN
#undef CAM_REF
#undef CAM_SQRT
#undef CAM_RINT
#undef CAM_ABS
}
#endif
