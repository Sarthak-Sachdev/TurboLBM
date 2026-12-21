#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace turbolbm::sim::geo {

enum class Face : std::uint8_t { xm, xp, ym, yp, zm, zp };
Face parse_face(std::string_view);
enum class Condition : std::uint8_t { periodic, wall, moving_wall, equilibrium, pressure, open, wet_velocity, wet_pressure, slip, outflow };
struct FaceSpec {
    Face face;
    Condition cond;
    std::array<double, 3> velocity{};
    double density = 1.0;
    std::uint32_t order = 0;
    double sigma = 0.25;
    std::optional<double> length;
    double mach = 0.0;
    std::optional<double> tangential_rate;
};

struct Grid {
    std::array<std::uint32_t, 3> shape{};
    std::uint32_t dim = 3;
    std::vector<std::uint8_t> kind;
    std::vector<std::uint8_t> user;
    std::vector<std::uint8_t> open;
    std::vector<std::uint8_t> wet;
    std::vector<std::uint8_t> outflow;
    std::vector<float> rho, u;
};

void apply_faces(Grid&, std::span<const FaceSpec>);
std::string describe_faces(std::span<const FaceSpec>, std::array<std::uint32_t, 3> shape, std::uint32_t dim);

void check_open_faces(std::span<const FaceSpec>, std::array<std::uint32_t, 3> shape, std::uint32_t dim);
struct OpenCounts {
    std::uint64_t face = 0, edge = 0, corner = 0;
};
OpenCounts count_open_cells(std::span<const FaceSpec>, std::array<std::uint32_t, 3> shape);

void check_wet_faces(std::span<const FaceSpec>, std::array<std::uint32_t, 3> shape, std::uint32_t dim);
std::array<std::uint64_t, 3> count_wet_cells(std::span<const FaceSpec>, std::array<std::uint32_t, 3> shape);

}
