#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace turbolbm {

struct Camera {
    std::string name;
    std::array<double, 3> position{}, look_at{}, up{0.0, 0.0, 1.0};
    double fov = 60.0;
    double near_distance = 0.5;
};

struct Slice {
    std::string axis = "z";
    double position = 0.5;
    bool fraction = true;
    std::string field = "u";
    std::optional<std::array<double, 2>> range;
    std::string colormap = "viridis";
    double opacity = 1.0;
};

struct QCriterion {
    double value = 2e-6;
    std::optional<std::array<double, 2>> range;
    std::string colormap = "viridis";
};

struct Images {
    std::string path;
    std::uint64_t every = 0;
    std::vector<Camera> cameras;
    std::string name = "frame";
    std::array<std::uint32_t, 2> size{640, 480};
    std::string mode = "raster";
    std::optional<std::string> scalar, tracers, colour_by;
    double iso = 0.5;
    bool walls = true;
    std::array<double, 2> range{0.0, 1.0};
    std::uint32_t depth = 1;
    double refractive_index = 1.333;
    std::array<double, 3> surface_colour{0.3, 0.5, 0.9}, wall_colour{0.6, 0.6, 0.6}, tracer_colour{1.0, 1.0, 1.0}, terminal_colour{0.1, 0.2, 0.5};
    std::array<std::array<double, 3>, 2> sky{{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}}};
    std::string format = "png";
    std::vector<Slice> slices;
    std::optional<QCriterion> q_criterion;
    bool smooth_bodies = true;
};

struct Window {
    Images view;
    bool headless = false;
};

}
