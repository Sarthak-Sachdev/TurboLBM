#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "mesh_test_util.hpp"

using namespace turbolbm::sim::mesh;
using namespace turbolbm::sim::mesh::testutil;

namespace {

std::uint64_t disagreements(const Mesh& m, const Shape3& s, bool repair, std::uint64_t& inside_count, std::uint64_t& odd, int* axis = nullptr) {
    VoxelReport rep;
    VoxelOptions o;
    o.repair = repair;
    const std::vector<std::uint8_t> mask = voxelise(m, s, o, &rep);
    REQUIRE(mask.size() == cell_count(s));
    odd = rep.odd_columns;
    if (axis != nullptr) *axis = rep.axis;
    inside_count = count_set(mask);
    const PointTest pt(m, s, repair);
    std::uint64_t bad = 0;
    for (std::uint32_t k = 0; k < s[2]; ++k)
        for (std::uint32_t j = 0; j < s[1]; ++j)
            for (std::uint32_t i = 0; i < s[0]; ++i) {
                const bool want = mask[cell_index(s, i, j, k)] != 0;
                const bool got = pt.inside({static_cast<double>(i), static_cast<double>(j), static_cast<double>(k)});
                if (want != got) {
                    if (bad == 0) MESSAGE("first disagreement at (" << i << ", " << j << ", " << k << "): mask " << want << ", point test " << got);
                    ++bad;
                }
            }
    return bad;
}

}

TEST_CASE("point test equals voxelise") {
    const Shape3 s{10, 10, 10};
    std::uint64_t inside = 0, odd = 0;

    SUBCASE("closed box [2, 6]^3 on integer planes, all 64 triangulations") {
        for (unsigned bits = 0; bits < 64; ++bits) {
            CAPTURE(bits);
            CHECK(disagreements(to_mesh(box_tris({2, 2, 2}, {6, 6, 6}, bits)), s, false, inside, odd) == 0u);
            CHECK(inside == 64u);
            CHECK(odd == 0u);
        }
    }
    SUBCASE("the box without one face, repair") {
        for (int face = 0; face < 6; ++face) {
            CAPTURE(face);
            Tris t = box_tris({2, 2, 2}, {6, 6, 6}, 0b101101);
            t.erase(t.begin() + 2 * face, t.begin() + 2 * face + 2);
            const Mesh m = to_mesh(t);
            int axis = -1;
            CHECK(disagreements(m, s, true, inside, odd, &axis) == 0u);
            if (face / 2 == axis) CHECK(odd > 0u);
            CHECK(inside > 0u);
            CHECK(disagreements(m, s, false, inside, odd) == 0u);
        }
    }
    SUBCASE("the box rotated, vertices off the integers") {
        const Vec3 c{4.3, 4.1, 3.9};
        const double ax = 0.37, ay = -0.52;
        Tris t = box_tris({2.2, 2.6, 1.9}, {6.4, 5.7, 6.1});
        for (Tri& tri : t)
            for (Vec3& p : tri) {
                Vec3 q = sub(p, c);
                q = {q[0], std::cos(ax) * q[1] - std::sin(ax) * q[2], std::sin(ax) * q[1] + std::cos(ax) * q[2]};
                q = {std::cos(ay) * q[0] + std::sin(ay) * q[2], q[1], -std::sin(ay) * q[0] + std::cos(ay) * q[2]};
                p = add(c, q);
            }
        CHECK(disagreements(to_mesh(t), s, false, inside, odd) == 0u);
        CHECK(inside > 20u);
        CHECK(odd == 0u);
    }
}
