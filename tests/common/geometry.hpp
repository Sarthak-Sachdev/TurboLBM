#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "draws.hpp"

namespace turbolbm_geom {

struct Box {
    std::uint32_t nx, ny, nz;
    std::size_t cells() const { return static_cast<std::size_t>(nx) * ny * nz; }
};

inline std::size_t index(const Box& b, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return static_cast<std::size_t>(x) + b.nx * (static_cast<std::size_t>(y) + static_cast<std::size_t>(b.ny) * z);
}

inline std::vector<std::uint8_t> channel_2d(std::uint32_t R, std::uint32_t nx) {
    const Box b{nx, 2 * R + 2, 1};
    std::vector<std::uint8_t> m(b.cells(), 0);
    for (std::uint32_t y = 0; y < b.ny; ++y)
        for (std::uint32_t x = 0; x < nx; ++x) m[index(b, x, y, 0)] = (y == 0 || y == 2 * R + 1) ? 1 : 0;
    return m;
}

inline std::vector<std::uint8_t> pipe_3d(std::uint32_t R, std::uint32_t nx) {
    const std::uint32_t n = 2 * R + 2;
    const Box b{nx, n, n};
    std::vector<std::uint8_t> m(b.cells(), 1);
    const std::int64_t rr = 4 * static_cast<std::int64_t>(R) * R;
    for (std::uint32_t z = 0; z < n; ++z)
        for (std::uint32_t y = 0; y < n; ++y) {
            const std::int64_t dy = 2 * static_cast<std::int64_t>(y) - 2 * R - 1, dz = 2 * static_cast<std::int64_t>(z) - 2 * R - 1;
            const bool fluid = dy * dy + dz * dz < rr;
            for (std::uint32_t x = 0; x < nx; ++x) m[index(b, x, y, z)] = fluid ? 0 : 1;
        }
    return m;
}

inline std::vector<std::uint8_t> sphere(std::uint32_t L, std::uint32_t R) {
    const Box b{L, L, L};
    std::vector<std::uint8_t> m(b.cells(), 0);
    const std::int64_t rr = 4 * static_cast<std::int64_t>(R) * R;
    for (std::uint32_t z = 0; z < L; ++z)
        for (std::uint32_t y = 0; y < L; ++y)
            for (std::uint32_t x = 0; x < L; ++x) {
                const std::int64_t dx = 2 * static_cast<std::int64_t>(x) - static_cast<std::int64_t>(L) + 1;
                const std::int64_t dy = 2 * static_cast<std::int64_t>(y) - static_cast<std::int64_t>(L) + 1;
                const std::int64_t dz = 2 * static_cast<std::int64_t>(z) - static_cast<std::int64_t>(L) + 1;
                m[index(b, x, y, z)] = (dx * dx + dy * dy + dz * dz <= rr) ? 1 : 0;
            }
    return m;
}

inline std::vector<std::uint8_t> box_faces(Box b) {
    std::vector<std::uint8_t> m(b.cells(), 0);
    for (std::uint32_t z = 0; z < b.nz; ++z)
        for (std::uint32_t y = 0; y < b.ny; ++y)
            for (std::uint32_t x = 0; x < b.nx; ++x) {
                const bool face = (b.nx > 1 && (x == 0 || x == b.nx - 1)) || (b.ny > 1 && (y == 0 || y == b.ny - 1)) || (b.nz > 1 && (z == 0 || z == b.nz - 1));
                m[index(b, x, y, z)] = face ? 1 : 0;
            }
    return m;
}

inline std::vector<std::uint8_t> walled_box(Box b, unsigned periodic_axis) {
    std::vector<std::uint8_t> m(b.cells(), 0);
    for (std::uint32_t z = 0; z < b.nz; ++z)
        for (std::uint32_t y = 0; y < b.ny; ++y)
            for (std::uint32_t x = 0; x < b.nx; ++x) {
                const bool wx = periodic_axis != 0 && b.nx > 1 && (x == 0 || x == b.nx - 1);
                const bool wy = periodic_axis != 1 && b.ny > 1 && (y == 0 || y == b.ny - 1);
                const bool wz = periodic_axis != 2 && b.nz > 1 && (z == 0 || z == b.nz - 1);
                m[index(b, x, y, z)] = (wx || wy || wz) ? 1 : 0;
            }
    return m;
}

inline void add_random_walls(std::vector<std::uint8_t>& mask, Box b, double fraction, std::mt19937& g) {
    if (mask.size() != b.cells()) throw std::invalid_argument("add_random_walls: mask size differs from the box");
    std::vector<std::size_t> inner;
    for (std::size_t i = 0; i < mask.size(); ++i)
        if (mask[i] == 0) inner.push_back(i);
    const std::size_t k = static_cast<std::size_t>(std::llround(fraction * static_cast<double>(inner.size())));
    turbolbm_draws::shuffle(g, inner);
    for (std::size_t i = 0; i < k; ++i) mask[inner[i]] = 1;
}

}
