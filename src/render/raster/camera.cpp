#include "render/raster/camera.hpp"

#include <cmath>

#include "base/error.hpp"

namespace turbolbm::render {

void check_camera(const CameraSetup& c) {
    const auto fail = [&c](const std::string& what) { throw Error(ErrorKind::Configuration, "GFX-19: camera '" + c.name + "': " + what); };
    if (c.width == 0 || c.height == 0) fail("the frame size is " + std::to_string(c.width) + " x " + std::to_string(c.height) + " pixels, but width and height must be at least 1");
    if (!(c.near_distance > 0.0f)) fail("the near distance " + std::to_string(c.near_distance) + " is not positive");
    if (!(c.fov_y > 0.0f && c.fov_y < 3.14159265358979323846f)) fail("the vertical field of view " + std::to_string(c.fov_y) + " rad is not inside (0, pi)");
    double f[3], v[3];
    double len = 0, vlen = 0;
    for (int k = 0; k < 3; ++k) {
        f[k] = static_cast<double>(c.look_at[k]) - static_cast<double>(c.position[k]);
        v[k] = c.up[k];
        len += f[k] * f[k];
        vlen += v[k] * v[k];
    }
    if (!(len > 0.0)) fail("the look-at point equals the position, so the view direction is undefined");
    len = std::sqrt(len);
    vlen = std::sqrt(vlen);
    const double cx = f[1] * v[2] - f[2] * v[1], cy = f[2] * v[0] - f[0] * v[2], cz = f[0] * v[1] - f[1] * v[0];
    const double cross = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (!(vlen > 0.0) || !(cross > 1e-6 * len * vlen)) fail("the up vector is parallel to the view direction (or zero), so the camera has no right vector");
}

namespace cam {

Basis make_basis(const CameraSetup& s) {
    double p[3], f[3], r[3], u[3], v[3];
    double len = 0;
    for (int k = 0; k < 3; ++k) {
        p[k] = s.position[k];
        f[k] = static_cast<double>(s.look_at[k]) - p[k];
        v[k] = s.up[k];
        len += f[k] * f[k];
    }
    len = std::sqrt(len);
    for (double& x : f) x /= len;
    r[0] = f[1] * v[2] - f[2] * v[1];
    r[1] = f[2] * v[0] - f[0] * v[2];
    r[2] = f[0] * v[1] - f[1] * v[0];
    const double rl = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    for (double& x : r) x /= rl;
    u[0] = r[1] * f[2] - r[2] * f[1];
    u[1] = r[2] * f[0] - r[0] * f[2];
    u[2] = r[0] * f[1] - r[1] * f[0];
    Basis b{};
    for (int k = 0; k < 3; ++k) {
        b.p[k] = static_cast<float>(p[k]);
        b.f[k] = static_cast<float>(f[k]);
        b.r[k] = static_cast<float>(r[k]);
        b.u[k] = static_cast<float>(u[k]);
    }
    b.h = static_cast<float>(std::tan(0.5 * static_cast<double>(s.fov_y)));
    b.aspect = static_cast<float>(static_cast<double>(s.width) / static_cast<double>(s.height));
    b.near_d = s.near_distance;
    b.width = s.width;
    b.height = s.height;
    return b;
}

}

}
