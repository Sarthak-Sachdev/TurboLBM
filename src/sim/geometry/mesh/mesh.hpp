#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace turbolbm::sim::mesh {

struct Mesh {
    std::vector<std::array<double, 3>> vertices;
    std::vector<std::array<std::uint32_t, 3>> triangles;
};

Mesh read(const std::filesystem::path&);

struct Box3 {
    std::array<double, 3> lo, hi;
};
Box3 bounds(const Mesh&);
void scale(Mesh&, double factor);
void fit(Mesh&, int axis, double extent);
void rotate(Mesh&, std::array<double, 3> axis, double angle_rad);
void at(Mesh&, std::array<double, 3> center);

}
