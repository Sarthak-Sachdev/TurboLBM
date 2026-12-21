#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "render/raster/camera.h"

namespace turbolbm::render {

struct CameraSetup {
    std::string name;
    std::array<float, 3> position{}, look_at{}, up{};
    float fov_y = 0.0f;
    float near_distance = 0.0f;
    std::uint32_t width = 0, height = 0;
};

void check_camera(const CameraSetup&);

struct SkySpec {
    std::array<float, 3> nadir{}, zenith{};
};

struct TestTriangle {
    std::array<std::array<float, 3>, 3> v{};
    std::array<float, 3> colour{};
};

struct IsoSurface {
    float isovalue = 0.5f;
    std::array<float, 3> colour{};
    bool emit_triangles = false;
};

struct IsoTriangle {
    std::uint32_t cell = 0, index = 0;
    std::array<float, 9> v{};
};

struct SliceScene {
    std::uint32_t axis = 2, cell = 0, source = 0, map = 1;
    float range_min = 0.0f, range_max = 1.0f, opacity = 1.0f;
};

struct QScene {
    float value = 0.0f, range_min = 0.0f, range_max = 0.1f;
    std::uint32_t map = 1;
};

struct RasterScene {
    CameraSetup camera;
    std::array<float, 3> wall_colour{};
    SkySpec sky;
    bool walls = true;
    bool count_fragments = false;
    std::vector<TestTriangle> test_triangles;
    std::optional<IsoSurface> isosurface;
    std::vector<SliceScene> slices;
    std::optional<QScene> q;
};

namespace cam {

Basis make_basis(const CameraSetup&);

}

}
