#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "mesh_test_util.hpp"

using namespace turbolbm::sim::mesh;
using namespace turbolbm::sim::mesh::testutil;

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Out {
    std::vector<std::uint8_t> mask;
    VoxelReport rep;
};
Out run(const Mesh& m, const Shape3& s, const VoxelOptions& o) {
    Out r;
    r.mask = voxelise(m, s, o, &r.rep);
    return r;
}
Out run(const Tris& t, const Shape3& s, const VoxelOptions& o) { return run(to_mesh(t), s, o); }

std::vector<std::uint8_t> layers_mask(const Shape3& s, const std::vector<int>& ks) {
    std::vector<std::uint8_t> m(cell_count(s), 0);
    for (int k : ks)
        for (std::uint32_t j = 0; j < s[1]; ++j)
            for (std::uint32_t i = 0; i < s[0]; ++i) m[cell_index(s, i, j, static_cast<std::uint32_t>(k))] = 1;
    return m;
}
Tris stack(const std::vector<std::pair<double, bool>>& sheets) {
    Tris t;
    for (const auto& [z, up] : sheets) t.push_back(sheet(z, up));
    return t;
}
double sum_of(const std::vector<float>& v) {
    double s = 0.0;
    for (float x : v) s += x;
    return s;
}
int tetra_class_shifted(const Vec3& p, const std::array<Vec3, 4>& v, int axis) {
    const std::size_t ua = axis == 0 ? 1 : 0, wa = axis == 2 ? 1 : 2, ca = static_cast<std::size_t>(axis);
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 4; ++j) {
            if (i == j || (v[i][ua] == v[j][ua] && v[i][wa] == v[j][wa])) continue;
            const double ex = v[j][ua] - v[i][ua], ey = v[j][wa] - v[i][wa];
            auto f = [&](double x, double y) { return ex * (y - v[i][wa]) - ey * (x - v[i][ua]); };
            bool pos = true, neg = true;
            for (std::size_t m = 0; m < 4; ++m) {
                const double fm = f(v[m][ua], v[m][wa]);
                pos = pos && fm >= 0.0;
                neg = neg && fm <= 0.0;
            }
            if (!pos && !neg) continue;
            const double sg = pos ? 1.0 : -1.0;
            const double t[3] = {sg * f(p[ua], p[wa]), sg * (-ey), sg * ex};
            int sign = 0;
            for (double x : t) {
                if (x != 0.0) {
                    sign = x > 0 ? 1 : -1;
                    break;
                }
            }
            if (sign <= 0) return -1;
        }
    const double D = orient3d(v[0], v[1], v[2], v[3]);
    const double sd = D > 0 ? 1.0 : -1.0;
    auto o = [&](std::size_t m, double z) {
        Vec3 x = p;
        x[ca] = z;
        switch (m) {
            case 0: return orient3d(x, v[1], v[2], v[3]);
            case 1: return orient3d(v[0], x, v[2], v[3]);
            case 2: return orient3d(v[0], v[1], x, v[3]);
            default: return orient3d(v[0], v[1], v[2], x);
        }
    };
    const double k = p[ca];
    for (std::size_t m = 0; m < 4; ++m) {
        const double b = sd * (o(m, 1.0) - o(m, 0.0)), g = sd * o(m, k);
        if (b > 0.0 && !(g > 0.0)) return -1;
        if (b < 0.0 && !(g >= 0.0)) return -1;
        if (b == 0.0 && !(g >= 0.0)) return -1;
    }
    return 1;
}
std::uint64_t count_within(const Shape3& s, const Vec3& c, double rho) {
    std::uint64_t n = 0;
    for (std::uint32_t k = 0; k < s[2]; ++k)
        for (std::uint32_t j = 0; j < s[1]; ++j)
            for (std::uint32_t i = 0; i < s[0]; ++i) n += norm(sub({double(i), double(j), double(k)}, c)) <= rho;
    return n;
}
double inradius(const Tris& tris, const Vec3& c) {
    double r = 1e300;
    for (const Tri& t : tris) {
        const Vec3 n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
        r = std::min(r, std::abs(dot(n, sub(t[0], c))) / norm(n));
    }
    return r;
}

}

TEST_CASE("voxelise box: faces between cell centres give the exact mask, 64 triangulations, every axis") {
    const Shape3 s{10, 10, 10};
    const auto expect = block_mask(s, {3, 3, 3}, {6, 6, 6});
    REQUIRE(count_set(expect) == 64);
    for (unsigned bits = 0; bits < 64; ++bits) {
        CAPTURE(bits);
        const Mesh m = to_mesh(box_tris({2.5, 2.5, 2.5}, {6.5, 6.5, 6.5}, bits));
        for (int axis : {-1, 0, 1, 2}) {
            CAPTURE(axis);
            const Out r = run(m, s, options(axis < 0 ? std::optional<int>{} : std::optional<int>{axis}));
            CHECK(r.mask == expect);
            CHECK(r.rep.odd_columns == 0);
            CHECK_FALSE(r.rep.first_odd.has_value());
            if (axis < 0) CHECK(r.rep.axis == 2);
            else CHECK(r.rep.axis == axis);
        }
    }
}

TEST_CASE("voxelise box: the same box rotated by 90 degrees about z, and built with fit, rotate and at, gives the same mask") {
    const Shape3 s{10, 10, 10};
    const auto expect = block_mask(s, {3, 3, 3}, {6, 6, 6});
    Mesh m = to_mesh(box_tris({2.5, 2.5, 2.5}, {6.5, 6.5, 6.5}, 0b001011));
    rotate(m, {0, 0, 1}, kPi / 2.0);
    CHECK(run(m, s, options()).mask == expect);
    rotate(m, {0, 0, 1}, kPi / 2.0);
    rotate(m, {1, 0, 0}, kPi / 2.0);
    CHECK(run(m, s, options()).mask == expect);

    Mesh u = to_mesh(box_tris({0, 0, 0}, {1, 1, 1}));
    fit(u, 1, 4.0);
    rotate(u, {0, 0, 1}, kPi / 2.0);
    at(u, {4.5, 4.5, 4.5});
    const Out r = run(u, s, options());
    CHECK(r.mask == expect);
    CHECK(r.rep.odd_columns == 0);
}

TEST_CASE("voxelise box: a box with unequal sides gives the same exact mask on every axis, and the default axis has the fewest columns") {
    const Shape3 s{10, 10, 10};
    const Mesh m = to_mesh(box_tris({1.5, 2.5, 3.5}, {8.5, 4.5, 7.5}, 0b110100));
    const auto expect = block_mask(s, {2, 3, 4}, {8, 4, 7});
    REQUIRE(count_set(expect) == 7 * 2 * 4);
    for (int axis = 0; axis < 3; ++axis) {
        CAPTURE(axis);
        const Out r = run(m, s, options(axis));
        CHECK(r.mask == expect);
        CHECK(r.rep.odd_columns == 0);
    }
    const Out a = run(m, s, options());
    CHECK(a.mask == expect);
    CHECK(a.rep.axis == 0);
}

TEST_CASE("axis choice: fewest covered columns, ties to z then y then x; a flat plate follows the documented text") {
    const Shape3 s{16, 16, 16};
    struct Case { Vec3 lo, hi; int axis; std::array<int, 3> clo, chi; };
    const Case cases[] = {
        {{2.5, 2.5, 2.5}, {8.5, 5.5, 5.5}, 0, {3, 3, 3}, {8, 5, 5}},
        {{2.5, 2.5, 2.5}, {4.5, 6.5, 6.5}, 2, {3, 3, 3}, {4, 6, 6}},
        {{2.5, 2.5, 2.5}, {6.5, 6.5, 4.5}, 1, {3, 3, 3}, {6, 6, 4}},
    };
    for (const Case& c : cases) {
        const Out r = run(box_tris(c.lo, c.hi), s, options());
        CHECK(r.rep.axis == c.axis);
        CHECK(r.mask == block_mask(s, c.clo, c.chi));
        CHECK(r.rep.odd_columns == 0);
    }
    const Tris plate = box_tris({1.5, 1.5, 4.6}, {13.5, 11.5, 5.4});
    const auto expect = block_mask(s, {2, 2, 5}, {13, 11, 5});
    REQUIRE(count_set(expect) == 120);
    const Out r = run(plate, s, options());
    CHECK(r.rep.axis == 0);
    CHECK(r.mask == expect);
    for (int axis = 0; axis < 3; ++axis) {
        CAPTURE(axis);
        CHECK(run(plate, s, options(axis)).mask == expect);
    }
}

TEST_CASE("shared edges and vertices: a box on integer planes, all triangulations, columns through edges and corners") {
    const Shape3 s{10, 10, 10};
    auto expect = [&](int axis) {
        std::array<int, 3> lo{2, 2, 2}, hi{5, 5, 5};
        lo[static_cast<std::size_t>(axis)] = 3;
        hi[static_cast<std::size_t>(axis)] = 6;
        return block_mask(s, lo, hi);
    };
    for (unsigned bits = 0; bits < 64; ++bits) {
        CAPTURE(bits);
        const Mesh m = to_mesh(box_tris({2, 2, 2}, {6, 6, 6}, bits));
        for (int axis = 0; axis < 3; ++axis) {
            CAPTURE(axis);
            const Out r = run(m, s, options(axis));
            CHECK(r.mask == expect(axis));
            CHECK(r.rep.odd_columns == 0);
            CHECK_FALSE(r.rep.first_odd.has_value());
        }
        CHECK(run(m, s, options()).mask == expect(2));
    }
    for (int axis = 0; axis < 3; ++axis) {
        CAPTURE(axis);
        const Out bigger = run(box_tris({1.999, 1.999, 1.999}, {6.001, 6.001, 6.001}, 0b101101), s, options(axis));
        CHECK(bigger.mask == block_mask(s, {2, 2, 2}, {6, 6, 6}));
        CHECK(bigger.rep.odd_columns == 0);
        CHECK(run(box_tris({2, 2, 2}, {6, 6, 6}, 0b101101), s, options(axis)).mask == expect(axis));
        const Out smaller = run(box_tris({2.001, 2.001, 2.001}, {5.999, 5.999, 5.999}, 0b101101), s, options(axis));
        CHECK(smaller.mask == block_mask(s, {3, 3, 3}, {5, 5, 5}));
        CHECK(smaller.rep.odd_columns == 0);
    }
}

TEST_CASE("crossing merge: orientation and the tolerance of 1e-6 cell") {
    const Shape3 s{10, 10, 10};
    const VoxelOptions z = options(2);
    const std::uint64_t all = 100;
    {
        const Out r = run(stack({{3.5, true}, {6.5, false}}), s, z);
        CHECK(r.mask == layers_mask(s, {4, 5, 6}));
        CHECK(r.rep.odd_columns == 0);
    }
    {
        for (double d : {5e-7, 9e-7}) {
            CAPTURE(d);
            const Out r = run(stack({{4.5, true}, {4.5 + d, true}, {7.5, false}}), s, z);
            CHECK(r.mask == layers_mask(s, {5, 6, 7}));
            CHECK(r.rep.odd_columns == 0);
        }
    }
    {
        const Out r = run(stack({{4.5, true}, {4.5 + 1.1e-6, true}, {7.5, false}}), s, z);
        CHECK(r.mask == layers_mask(s, {8, 9}));
        CHECK(r.rep.odd_columns == all);
        REQUIRE(r.rep.first_odd.has_value());
        CHECK(*r.rep.first_odd == std::array<std::uint32_t, 2>{0, 0});
    }
    {
        const Out r = run(stack({{4.5, true}, {4.5 + 3e-7, true}, {4.5 + 6e-7, true}, {4.5 + 9e-7, true}, {7.5, false}}), s, z);
        CHECK(r.mask == layers_mask(s, {5, 6, 7}));
        CHECK(r.rep.odd_columns == 0);
    }
    {
        const Out r = run(stack({{4.5, true}, {4.5 + 5e-7, false}, {7.5, true}, {8.5, false}}), s, z);
        CHECK(r.mask == layers_mask(s, {8}));
        CHECK(r.rep.odd_columns == 0);
    }
    {
        const Out r = run(stack({{4.5, true}, {4.5 + 4e-7, false}, {4.5 + 8e-7, true}, {7.5, false}}), s, z);
        CHECK(r.mask == layers_mask(s, {5, 6, 7}));
        CHECK(r.rep.odd_columns == 0);
    }
    {
        Tris t = square(3.5, true, -1, 11, false);
        const Tris u = square(6.5, false, -1, 11, true);
        t.insert(t.end(), u.begin(), u.end());
        const Out r = run(t, s, z);
        CHECK(r.mask == layers_mask(s, {4, 5, 6}));
        CHECK(r.rep.odd_columns == 0);
    }
}

TEST_CASE("grazing: a tetrahedron with the apex on a column and edges and faces met edge-on") {
    const Shape3 s{10, 10, 10};
    struct Case { const char* name; std::array<Vec3, 4> v; std::uint64_t surface_cells; };
    const Case cases[] = {
        {"T1", {Vec3{5, 5, 6}, Vec3{0.5, 0.5, 1.5}, Vec3{9.5, 0.5, 1.5}, Vec3{5, 9.5, 1.5}}, 41},
        {"T2", {Vec3{5, 5, 6}, Vec3{0.5, 1, 1.5}, Vec3{9.5, 1, 1.5}, Vec3{5.5, 9.5, 1.5}}, 1},
    };
    for (const Case& c : cases) {
        CAPTURE(c.name);
        const Tris tris = tetra_tris(c.v);
        REQUIRE(signed_volume(tris) > 0.0);
        std::uint64_t surface = 0;
        for (std::uint32_t k = 0; k < 10; ++k)
            for (std::uint32_t j = 0; j < 10; ++j)
                for (std::uint32_t i = 0; i < 10; ++i) surface += tetra_class({double(i), double(j), double(k)}, c.v) == 0;
        CHECK(surface == c.surface_cells);
        for (int axis = 0; axis < 3; ++axis) {
            CAPTURE(axis);
            const Out r = run(tris, s, options(axis));
            const Comparison cmp = compare_mask(r.mask, s, [&](auto i, auto j, auto k) { return tetra_class_shifted({double(i), double(j), double(k)}, c.v, axis); });
            CHECK(cmp.mismatches == 0);
            CHECK(cmp.ambiguous == 0);
            CHECK(r.rep.odd_columns == 0);
            CHECK(cmp.inside > 0);
        }
    }
}

TEST_CASE("octahedron and tetrahedron: masks equal the plane-equation predicate cell by cell, on every axis") {
    const Shape3 s{10, 10, 10};
    {
        const Vec3 c{4.5, 4.5, 4.5};
        const Tris oct = octahedron_tris(c, 3.25);
        REQUIRE(signed_volume(oct) == doctest::Approx(8.0 / 6.0 * 3.25 * 3.25 * 3.25));
        for (int axis : {-1, 0, 1, 2}) {
            CAPTURE(axis);
            const Out r = run(oct, s, options(axis < 0 ? std::optional<int>{} : std::optional<int>{axis}));
            const Comparison cmp = compare_mask(r.mask, s, [&](auto i, auto j, auto k) { return std::abs(i - c[0]) + std::abs(j - c[1]) + std::abs(k - c[2]) <= 3.25 ? 1 : -1; });
            CHECK(cmp.mismatches == 0);
            CHECK(cmp.ambiguous == 0);
            CHECK(r.rep.odd_columns == 0);
            CHECK(cmp.inside == 32);
        }
    }
    {
        const std::array<Vec3, 4> v = {Vec3{1.25, 1.5, 1.75}, Vec3{8.5, 2.25, 2.5}, Vec3{3.75, 8.25, 3.25}, Vec3{4.5, 4.75, 8.5}};
        const Tris tris = tetra_tris(v);
        for (int axis : {-1, 0, 1, 2}) {
            CAPTURE(axis);
            const Out r = run(tris, s, options(axis < 0 ? std::optional<int>{} : std::optional<int>{axis}));
            const Comparison cmp = compare_mask(r.mask, s, [&](auto i, auto j, auto k) { return tetra_class({double(i), double(j), double(k)}, v); });
            CHECK(cmp.mismatches == 0);
            CHECK(cmp.ambiguous == 0);
            CHECK(r.rep.odd_columns == 0);
            CHECK(cmp.inside > 20);
        }
    }
}

TEST_CASE("not watertight: odd columns are counted and the first one named") {
    const Shape3 s{10, 10, 10};
    SUBCASE("a single triangle") {
        Tris t = {Tri{Vec3{2.25, 2.25, 4.5}, Vec3{6.75, 2.25, 4.5}, Vec3{2.25, 6.75, 4.5}}};
        const Out r = run(t, s, options(2));
        CHECK(r.rep.odd_columns == 6);
        REQUIRE(r.rep.first_odd.has_value());
        CHECK(*r.rep.first_odd == std::array<std::uint32_t, 2>{3, 3});
        CHECK(r.rep.axis == 2);
        std::uint64_t cells = 0;
        for (std::uint32_t j = 3; j <= 6; ++j)
            for (std::uint32_t i = 3; i <= 6; ++i)
                if (i + j <= 8) {
                    for (std::uint32_t k = 0; k < 10; ++k) {
                        CHECK((r.mask[cell_index(s, i, j, k)] != 0) == (k >= 5));
                        cells += r.mask[cell_index(s, i, j, k)];
                    }
                }
        CHECK(cells == 6 * 5);
        CHECK(count_set(r.mask) == 30);
    }
    SUBCASE("a box with one triangle of the top face removed; repair fills it") {
        Tris t = box_tris({2.5, 2.5, 2.5}, {6.5, 6.5, 6.5}, 0);
        REQUIRE(t[10][0][2] == 6.5);
        REQUIRE(t[10][1][0] > t[10][1][1]);
        t.erase(t.begin() + 10);
        const Mesh m = to_mesh(t);
        const Out r = run(m, s, options());
        CHECK(r.rep.axis == 2);
        CHECK(r.rep.odd_columns == 10);
        REQUIRE(r.rep.first_odd.has_value());
        CHECK(*r.rep.first_odd == std::array<std::uint32_t, 2>{3, 3});
        auto open = block_mask(s, {3, 3, 3}, {6, 6, 6});
        for (std::uint32_t j = 3; j <= 6; ++j)
            for (std::uint32_t i = 3; i <= 6; ++i)
                if (i >= j)
                    for (std::uint32_t k = 7; k < 10; ++k) open[cell_index(s, i, j, k)] = 1;
        CHECK(r.mask == open);
        const Out fixed = run(m, s, options({}, true));
        CHECK(fixed.mask == block_mask(s, {3, 3, 3}, {6, 6, 6}));
        CHECK(fixed.rep.odd_columns == 10);
        REQUIRE(fixed.rep.first_odd.has_value());
        CHECK(*fixed.rep.first_odd == std::array<std::uint32_t, 2>{3, 3});
        const Mesh closed = to_mesh(box_tris({2.5, 2.5, 2.5}, {6.5, 6.5, 6.5}, 0));
        const Out ok = run(closed, s, options({}, true));
        CHECK(ok.mask == block_mask(s, {3, 3, 3}, {6, 6, 6}));
        CHECK(ok.rep.odd_columns == 0);
    }
    SUBCASE("repair: the axis of the column abstains, a tie between the other two is inside, two outside votes are outside") {
        Tris t = box_tris({2.5, 2.5, 2.5}, {6.5, 6.5, 6.5}, 0);
        t.resize(4);
        t.push_back(sheet(4.5, true));
        const Out raw = run(t, s, options(2));
        CHECK(raw.rep.odd_columns == 100);
        CHECK(raw.mask == layers_mask(s, {5, 6, 7, 8, 9}));
        const Out fixed = run(t, s, options(2, true));
        CHECK(fixed.mask == block_mask(s, {3, 3, 3}, {6, 6, 6}));
        CHECK(fixed.rep.odd_columns == 100);
    }
}

TEST_CASE("the mask does not depend on the order of triangles or vertices, on their winding, or on the thread count") {
    const Shape3 s{16, 16, 16};
    struct Named { const char* name; Tris tris; };
    const Named meshes[] = {
        {"box on integer planes", box_tris({2, 2, 2}, {9, 9, 9}, 0b011010)},
        {"octahedron", octahedron_tris({7.5, 7.5, 7.5}, 5.25)},
        {"icosphere", icosphere({7.5, 7.5, 7.5}, 6.0, 3)},
    };
    for (const Named& n : meshes) {
        CAPTURE(n.name);
        const Mesh base = to_mesh(n.tris);
        for (int axis : {-1, 0, 1, 2}) {
            CAPTURE(axis);
            const std::optional<int> ax = axis < 0 ? std::optional<int>{} : std::optional<int>{axis};
            const Out ref = run(base, s, options(ax));
            REQUIRE(count_set(ref.mask) > 100);
            for (std::uint32_t seed : {1u, 2u, 3u}) {
                const Out a = run(to_mesh(reordered(n.tris, seed)), s, options(ax));
                CHECK(a.mask == ref.mask);
                CHECK(a.rep.axis == ref.rep.axis);
                CHECK(a.rep.odd_columns == ref.rep.odd_columns);
                const Out b = run(shuffled_indexed(base, seed), s, options(ax));
                CHECK(b.mask == ref.mask);
                CHECK(b.rep.odd_columns == ref.rep.odd_columns);
                const Out c = run(to_mesh(reordered(n.tris, seed, true)), s, options(ax));
                CHECK(c.mask == ref.mask);
                CHECK(c.rep.odd_columns == ref.rep.odd_columns);
            }
            for (std::uint32_t threads : {1u, 2u, 3u, 5u, 8u, 64u}) {
                CAPTURE(threads);
                const Out t = run(base, s, options(ax, false, threads));
                CHECK(t.mask == ref.mask);
                CHECK(t.rep.axis == ref.rep.axis);
                CHECK(t.rep.odd_columns == ref.rep.odd_columns);
            }
        }
    }
    const Shape3 odd{21, 13, 17};
    Tris open = icosphere({10.3, 6.1, 8.4}, 4.9, 3);
    open.erase(open.begin(), open.begin() + 200);
    const Mesh om = to_mesh(open);
    const Out one = run(om, odd, options({}, false, 1));
    CHECK(one.rep.odd_columns > 0);
    for (bool repair : {false, true})
        for (std::uint32_t threads : {2u, 3u, 7u, 100u}) {
            const Out ref = run(om, odd, options({}, repair, 1));
            const Out t = run(om, odd, options({}, repair, threads));
            CHECK(t.mask == ref.mask);
            CHECK(t.rep.odd_columns == ref.rep.odd_columns);
            CHECK(t.rep.first_odd == ref.rep.first_odd);
        }
}

TEST_CASE("sphere mesh: cell by cell against the winding number, count between the inscribed and the circumscribed ball, symmetry") {
    const Shape3 s{16, 16, 16};
    const Vec3 c{7.5, 7.5, 7.5};
    const double R = 6.0;
    const Tris tris = icosphere(c, R, 3);
    REQUIRE(tris.size() == 1280);
    const Out r = run(tris, s, options());
    CHECK(r.rep.odd_columns == 0);

    const Comparison cmp = compare_mask(r.mask, s, [&](auto i, auto j, auto k) { return winding_class({double(i), double(j), double(k)}, tris); });
    CHECK(cmp.mismatches == 0);
    CHECK(cmp.ambiguous == 0);

    const double rin = inradius(tris, c);
    const std::uint64_t inner = count_within(s, c, rin), outer = count_within(s, c, R), C = count_set(r.mask);
    CHECK(R - rin < 0.05);
    CHECK(inner <= C);
    CHECK(C <= outer);
    const double vball = 4.0 / 3.0 * kPi * R * R * R;
    CHECK(std::abs(static_cast<double>(C) - vball) <= 0.02 * vball);
    CHECK(signed_volume(tris) == doctest::Approx(vball).epsilon(0.01));

    for (std::uint32_t k = 0; k < 16; ++k)
        for (std::uint32_t j = 0; j < 16; ++j)
            for (std::uint32_t i = 0; i < 16; ++i) {
                const auto m = r.mask[cell_index(s, i, j, k)];
                REQUIRE(m == r.mask[cell_index(s, 15 - i, j, k)]);
                REQUIRE(m == r.mask[cell_index(s, i, 15 - j, k)]);
                REQUIRE(m == r.mask[cell_index(s, i, j, 15 - k)]);
                REQUIRE(m == r.mask[cell_index(s, j, k, i)]);
            }

    for (int axis = 0; axis < 3; ++axis) {
        CAPTURE(axis);
        CHECK(run(tris, s, options(axis)).mask == r.mask);
    }
}

TEST_CASE("rotated box: a general rotation of the faces against the inverse-rotated box predicate") {
    const Shape3 s{14, 14, 14};
    const Vec3 lo{3.8, 4.2, 3.4}, hi{8.4, 7.6, 9.2};
    const double angle = 0.7;
    const Vec3 ax{1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0};
    Mesh m = to_mesh(box_tris(lo, hi, 0b010011));
    rotate(m, ax, angle);
    const Vec3 c = mul(add(lo, hi), 0.5), h = mul(sub(hi, lo), 0.5);
    auto back = [&](const Vec3& p) {
        const Vec3 d = sub(p, c);
        const double ca = std::cos(angle), sa = -std::sin(angle);
        return add(add(mul(d, ca), mul(cross(ax, d), sa)), mul(ax, dot(ax, d) * (1.0 - ca)));
    };
    auto pred = [&](auto i, auto j, auto k) {
        const Vec3 q = back({double(i), double(j), double(k)});
        double slack = 1e300;
        for (std::size_t a = 0; a < 3; ++a) slack = std::min(slack, h[a] - std::abs(q[a]));
        return std::abs(slack) < 1e-9 ? 0 : (slack > 0 ? 1 : -1);
    };
    for (int axis : {-1, 0, 1, 2}) {
        CAPTURE(axis);
        const Out r = run(m, s, options(axis < 0 ? std::optional<int>{} : std::optional<int>{axis}));
        const Comparison cmp = compare_mask(r.mask, s, pred);
        CHECK(cmp.mismatches == 0);
        CHECK(cmp.ambiguous == 0);
        CHECK(cmp.inside > 50);
        CHECK(r.rep.odd_columns == 0);
    }
}

TEST_CASE("files: ASCII STL, binary STL and OBJ give the mask of the mesh in memory") {
    const auto dir = out_dir("voxelise_files");
    const Shape3 s{10, 10, 10};
    const Vec3 c{4.5, 4.5, 4.5};
    const Tris oct = octahedron_tris(c, 3.25);
    write_binary_stl(dir / "oct_binary.stl", oct);
    write_ascii_stl(dir / "oct_ascii.stl", oct);
    std::string obj = "# octahedron\n";
    const Mesh ref = to_mesh(oct);
    for (const Vec3& v : ref.vertices) obj += "v " + num17(v[0]) + " " + num17(v[1]) + " " + num17(v[2]) + "\n";
    for (const auto& f : ref.triangles) obj += "f " + std::to_string(f[0] + 1) + " " + std::to_string(f[1] + 1) + " " + std::to_string(f[2] + 1) + "\n";
    write_bytes(dir / "oct.obj", obj);
    const Out want = run(ref, s, options());
    const Comparison cmp = compare_mask(want.mask, s, [&](auto i, auto j, auto k) { return std::abs(i - c[0]) + std::abs(j - c[1]) + std::abs(k - c[2]) <= 3.25 ? 1 : -1; });
    REQUIRE(cmp.mismatches == 0);
    for (const char* name : {"oct_binary.stl", "oct_ascii.stl", "oct.obj"}) {
        CAPTURE(name);
        const Out r = run(read(dir / name), s, options());
        CHECK(r.mask == want.mask);
        CHECK(r.rep.odd_columns == 0);
        CHECK(r.rep.axis == want.rep.axis);
    }
    write_ascii_stl(dir / "unit.stl", box_tris({0, 0, 0}, {1, 1, 1}, 0b100001));
    Mesh u = read(dir / "unit.stl");
    fit(u, 0, 4.0);
    rotate(u, {0, 0, 1}, kPi / 2.0);
    at(u, {4.5, 4.5, 4.5});
    CHECK(run(u, s, options()).mask == block_mask(s, {3, 3, 3}, {6, 6, 6}));
}

TEST_CASE("SI: a mesh in metres is voxelised on the cell centres (i m, j m, k m)") {
    const Shape3 s{10, 10, 10};
    const auto expect = block_mask(s, {3, 3, 3}, {6, 6, 6});
    for (double m : {0.5, 0.01, 2.0}) {
        CAPTURE(m);
        const Out r = run(box_tris({2.5 * m, 2.5 * m, 2.5 * m}, {6.5 * m, 6.5 * m, 6.5 * m}, 0b000111), s, options({}, false, 0, m));
        CHECK(r.mask == expect);
        CHECK(r.rep.odd_columns == 0);
        if (m != 1.0) CHECK(run(box_tris({2.5 * m, 2.5 * m, 2.5 * m}, {6.5 * m, 6.5 * m, 6.5 * m}), s, options()).mask != expect);
    }
    const Tris lat = icosphere({4.1, 5.3, 4.7}, 3.3, 2);
    Tris met = lat;
    for (Tri& t : met)
        for (Vec3& p : t) p = mul(p, 0.5);
    const Out a = run(lat, s, options());
    const Out b = run(met, s, options({}, false, 0, 0.5));
    CHECK(a.mask == b.mask);
    CHECK(count_set(a.mask) > 50);
}

TEST_CASE("a mesh outside, partly outside or enclosing the grid") {
    const Shape3 s{10, 10, 10};
    CHECK(count_set(run(box_tris({20.5, 20.5, 20.5}, {24.5, 24.5, 24.5}), s, options()).mask) == 0);
    CHECK(count_set(run(box_tris({-24.5, -24.5, -24.5}, {-20.5, -20.5, -20.5}), s, options()).mask) == 0);
    {
        const Out r = run(box_tris({2.5, 2.5, 20.5}, {6.5, 6.5, 24.5}), s, options(2));
        CHECK(count_set(r.mask) == 0);
        CHECK(r.rep.odd_columns == 0);
    }
    {
        const Out r = run(box_tris({-3.5, -3.5, -3.5}, {2.5, 2.5, 2.5}), s, options());
        CHECK(r.mask == block_mask(s, {0, 0, 0}, {2, 2, 2}));
        CHECK(r.rep.odd_columns == 0);
    }
    {
        const Out r = run(box_tris({2.5, 2.5, -4.5}, {6.5, 6.5, 3.5}), s, options(2));
        CHECK(r.mask == block_mask(s, {3, 3, 0}, {6, 6, 3}));
    }
    {
        const Out r = run(box_tris({-5, -5, -5}, {15, 15, 15}), s, options());
        CHECK(count_set(r.mask) == 1000);
        CHECK(r.rep.odd_columns == 0);
    }
}

TEST_CASE("voxelise refuses an axis that is not 0, 1 or 2") {
    const Mesh m = to_mesh(box_tris({2.5, 2.5, 2.5}, {6.5, 6.5, 6.5}));
    for (int axis : {-1, 3, 7}) {
        CAPTURE(axis);
        const Caught c = catch_error([&] { (void)voxelise(m, {10, 10, 10}, options(axis)); });
        CHECK(c.thrown);
        CHECK(c.kind == turbolbm::ErrorKind::InvalidArgument);
        CHECK(starts_with(c.message, "IO-4"));
    }
}

TEST_CASE("volume fraction of a box from sub-cell centres: exact values q / sub^3") {
    const Shape3 s{10, 10, 10};
    const Vec3 lo{2.3, 1.1, 3.2}, hi{6.8, 5.9, 7.7};
    const Mesh m = to_mesh(box_tris(lo, hi, 0b101010));
    for (std::uint32_t sub : {4u, 3u, 2u, 1u}) {
        CAPTURE(sub);
        auto q1 = [&](std::uint32_t i, std::size_t a) {
            std::uint32_t q = 0;
            for (std::uint32_t t = 0; t < sub; ++t) {
                const double x = double(i) - 0.5 + (t + 0.5) / sub;
                q += (x >= lo[a] && x <= hi[a]);
            }
            return q;
        };
        const auto f = volume_fraction(m, s, sub, options());
        REQUIRE(f.size() == cell_count(s));
        std::uint64_t bad = 0;
        double sum = 0.0;
        for (std::uint32_t k = 0; k < 10; ++k)
            for (std::uint32_t j = 0; j < 10; ++j)
                for (std::uint32_t i = 0; i < 10; ++i) {
                    const double want = double(q1(i, 0)) * q1(j, 1) * q1(k, 2) / (double(sub) * sub * sub);
                    const float got = f[cell_index(s, i, j, k)];
                    bad += std::abs(double(got) - want) > 1e-6;
                    sum += got;
                }
        CHECK(bad == 0);
        CHECK(sum > 50.0);
        if (sub == 4) {
            CHECK(f[cell_index(s, 4, 3, 5)] == 1.0f);
            CHECK(f[cell_index(s, 0, 0, 0)] == 0.0f);
            CHECK(f[cell_index(s, 2, 3, 5)] == 0.25f);
        }
    }
}

TEST_CASE("volume fraction with one sub-cell equals the mask, also for centres on the surface") {
    const Shape3 s{10, 10, 10};
    for (const Tris& t : {box_tris({2, 2, 2}, {6, 6, 6}, 0b110001), box_tris({2.5, 2.5, 2.5}, {6.5, 6.5, 6.5}), octahedron_tris({4.5, 4.5, 4.5}, 3.25)}) {
        const Mesh m = to_mesh(t);
        for (int axis : {-1, 0, 1, 2}) {
            CAPTURE(axis);
            const VoxelOptions o = options(axis < 0 ? std::optional<int>{} : std::optional<int>{axis});
            const auto mask = voxelise(m, s, o);
            const auto f = volume_fraction(m, s, 1, o);
            REQUIRE(f.size() == mask.size());
            std::uint64_t bad = 0;
            for (std::size_t n = 0; n < f.size(); ++n) bad += f[n] != float(mask[n]);
            CHECK(bad == 0);
        }
    }
}

TEST_CASE("volume fraction of a sphere mesh: the sum is the polyhedron volume, full and empty cells, values are multiples of 1/sub^3") {
    const Shape3 s{16, 16, 16};
    const Vec3 c{7.5, 7.5, 7.5};
    const Tris tris = icosphere(c, 6.0, 3);
    REQUIRE(tris.size() == 1280);
    const double vpoly = signed_volume(tris);
    const Mesh m = to_mesh(tris);
    const std::uint32_t nsub = 4;
    const auto f = volume_fraction(m, s, nsub, options());
    REQUIRE(f.size() == cell_count(s));
    double sum = 0.0;
    std::uint64_t not_multiple = 0, partial = 0;
    for (float v : f) {
        sum += v;
        const double q = double(v) * nsub * nsub * nsub;
        not_multiple += std::abs(q - std::round(q)) > 1e-3;
        partial += (v > 0.0f && v < 1.0f);
        CHECK(v >= 0.0f);
        CHECK(v <= 1.0f);
    }
    CHECK(not_multiple == 0);
    CHECK(partial > 100);
    CHECK(std::abs(sum - vpoly) <= 0.02 * vpoly);

    const double rin = inradius(tris, c), h = std::sqrt(3.0) / 2.0;
    std::uint64_t full = 0, empty = 0;
    for (std::uint32_t k = 0; k < 16; ++k)
        for (std::uint32_t j = 0; j < 16; ++j)
            for (std::uint32_t i = 0; i < 16; ++i) {
                const double d = norm(sub({double(i), double(j), double(k)}, c));
                const float v = f[cell_index(s, i, j, k)];
                if (d <= rin - h) {
                    CHECK(v == 1.0f);
                    ++full;
                }
                if (d > 6.0 + h) {
                    CHECK(v == 0.0f);
                    ++empty;
                }
            }
    CHECK(full > 100);
    CHECK(empty > 100);

    const auto f2 = volume_fraction(m, s, 2, options());
    std::uint64_t wrong = 0, ambiguous = 0;
    for (std::uint32_t k = 0; k < 16; ++k)
        for (std::uint32_t j = 0; j < 16; ++j)
            for (std::uint32_t i = 0; i < 16; ++i) {
                int q = 0;
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b)
                        for (int d = 0; d < 2; ++d) {
                            const Vec3 p{double(i) - 0.5 + (a + 0.5) / 2.0, double(j) - 0.5 + (b + 0.5) / 2.0, double(k) - 0.5 + (d + 0.5) / 2.0};
                            const int cl = winding_class(p, tris);
                            ambiguous += cl == 0;
                            q += cl > 0;
                        }
                wrong += std::abs(double(f2[cell_index(s, i, j, k)]) - q / 8.0) > 1e-6;
            }
    CHECK(ambiguous == 0);
    CHECK(wrong == 0);
}

TEST_CASE("volume fraction: SI mode and the thread count") {
    const Shape3 s{10, 10, 10};
    const Tris lat = box_tris({2.3, 1.1, 3.2}, {6.8, 5.9, 7.7}, 0b001100);
    Tris met = lat;
    for (Tri& t : met)
        for (Vec3& p : t) p = mul(p, 0.5);
    const auto a = volume_fraction(to_mesh(lat), s, 4, options());
    const auto b = volume_fraction(to_mesh(met), s, 4, options({}, false, 0, 0.5));
    CHECK(a == b);
    CHECK(sum_of(a) > 50.0);
    for (std::uint32_t threads : {1u, 2u, 5u, 64u}) {
        CAPTURE(threads);
        CHECK(volume_fraction(to_mesh(lat), s, 3, options({}, false, threads)) == volume_fraction(to_mesh(lat), s, 3, options({}, false, 1)));
    }
}

namespace {

struct VertexCase { const char* name; Tris tris; std::function<int(double, double, double)> pred; };

Out check_all_axes(const char* name, const Tris& tris, const Shape3& s, const std::function<int(std::uint32_t, std::uint32_t, std::uint32_t)>& pred,
                   std::uint64_t min_inside) {
    Out last;
    for (int axis = 0; axis < 3; ++axis) {
        INFO(name << " axis " << axis);
        const Out r = run(tris, s, options(axis));
        const Comparison cmp = compare_mask(r.mask, s, pred);
        CHECK(cmp.mismatches == 0);
        CHECK(r.rep.odd_columns == 0);
        CHECK(cmp.inside >= min_inside);
        MESSAGE(name << " axis " << axis << ": " << cmp.ambiguous << " cells excluded (on the surface exactly, or winding number neither 0 nor 1), " << cmp.inside << " inside");
        last = r;
    }
    return last;
}

}

TEST_CASE("vertex on a column: a tetrahedron whose vertex on a column is a corner of the projected outline, all axes") {
    const Shape3 s{10, 10, 10};
    const std::array<Vec3, 4> a = {Vec3{5, 5, 5}, Vec3{8.5, 6.25, 2.5}, Vec3{6.5, 8.75, 7.25}, Vec3{7.75, 5.5, 8.5}};
    std::array<Vec3, 4> b = a;
    for (Vec3& v : b) v = {10.0 - v[0], 10.0 - v[1], v[2]};
    for (const auto& v : {a, b}) {
        const Tris t = tetra_tris(v);
        REQUIRE(signed_volume(t) > 0.0);
        check_all_axes("tetra", t, s, [&](auto i, auto j, auto k) { return tetra_class({double(i), double(j), double(k)}, v); }, 5);
    }
}

TEST_CASE("vertex on a column: the grazing tetrahedra T1 and T2 on every axis") {
    const Shape3 s{10, 10, 10};
    const std::array<Vec3, 4> cases[] = {
        {Vec3{5, 5, 6}, Vec3{0.5, 0.5, 1.5}, Vec3{9.5, 0.5, 1.5}, Vec3{5, 9.5, 1.5}},
        {Vec3{5, 5, 6}, Vec3{0.5, 1, 1.5}, Vec3{9.5, 1, 1.5}, Vec3{5.5, 9.5, 1.5}},
    };
    for (const auto& v : cases) {
        const Tris t = tetra_tris(v);
        check_all_axes("T", t, s, [&](auto i, auto j, auto k) { return tetra_class({double(i), double(j), double(k)}, v); }, 20);
    }
}

TEST_CASE("vertex on a column: folded fans, equatorial vertices and apexes on columns") {
    const Shape3 s{10, 10, 10};
    {
        const Tris t = octahedron_tris({5, 5, 5}, 3.0);
        check_all_axes("octahedron", t, s, [&](auto i, auto j, auto k) { return exact_class({double(i), double(j), double(k)}, t); }, 20);
    }
    {
        const Vec3 e0{2.5, 2.5, 4.75}, e1{8.5, 3.5, 5.5}, e2{4.5, 8.5, 5.25}, top{5, 5, 8}, bot{5, 5, 2};
        Tris t = {Tri{e0, e1, top}, Tri{e1, e2, top}, Tri{e2, e0, top}, Tri{e1, e0, bot}, Tri{e2, e1, bot}, Tri{e0, e2, bot}};
        if (signed_volume(t) < 0.0) for (Tri& x : t) std::swap(x[1], x[2]);
        REQUIRE(signed_volume(t) > 5.0);
        check_all_axes("bipyramid", t, s, [&](auto i, auto j, auto k) { return exact_class({double(i), double(j), double(k)}, t); }, 20);
    }
}

namespace {
Tris snapped_icosphere() {
    Tris t = icosphere({7, 7, 7}, 5.6, 2);
    for (Tri& x : t)
        for (Vec3& p : x)
            for (double& c : p) c = std::round(c);
    return t;
}
}

TEST_CASE("vertex on a column: an icosphere and a rotated box with every vertex snapped onto columns, all axes") {
    const Shape3 s{15, 15, 15};
    const Tris sph = snapped_icosphere();
    REQUIRE(signed_volume(sph) > 100.0);
    check_all_axes("snapped icosphere", sph, s, [&](auto i, auto j, auto k) { return exact_class({double(i), double(j), double(k)}, sph); }, 50);
    Mesh m = to_mesh(box_tris({3, 4, 2}, {10, 9, 8}, 0b101100));
    rotate(m, {1, 0, 0}, kPi / 2.0);
    rotate(m, {0, 0, 1}, kPi / 2.0);
    for (auto& v : m.vertices)
        for (double& c : v) c = std::round(c);
    const Tris box = to_tris(m);
    REQUIRE(signed_volume(box) > 100.0);
    check_all_axes("snapped box", box, s, [&](auto i, auto j, auto k) { return exact_class({double(i), double(j), double(k)}, box); }, 50);
}

TEST_CASE("vertex on a column: the mask is independent of order, winding and threads") {
    const Shape3 s{15, 15, 15};
    const std::array<Vec3, 4> v = {Vec3{5, 5, 5}, Vec3{8.5, 6.25, 2.5}, Vec3{6.5, 8.75, 7.25}, Vec3{7.75, 5.5, 8.5}};
    const std::pair<const char*, Tris> meshes[] = {{"tetra", tetra_tris(v)}, {"octahedron", octahedron_tris({5, 5, 5}, 3.0)}, {"snapped icosphere", snapped_icosphere()}};
    for (const auto& [name, tris] : meshes) {
        CAPTURE(name);
        const Mesh base = to_mesh(tris);
        for (int axis = 0; axis < 3; ++axis) {
            CAPTURE(axis);
            const Out ref = run(base, s, options(axis));
            CHECK(ref.rep.odd_columns == 0);
            REQUIRE(count_set(ref.mask) > 5);
            for (std::uint32_t seed : {1u, 2u, 3u}) {
                CHECK(run(to_mesh(reordered(tris, seed)), s, options(axis)).mask == ref.mask);
                CHECK(run(shuffled_indexed(base, seed), s, options(axis)).mask == ref.mask);
                const Out f = run(to_mesh(reordered(tris, seed, true)), s, options(axis));
                CHECK(f.mask == ref.mask);
                CHECK(f.rep.odd_columns == 0);
            }
            for (std::uint32_t threads : {1u, 3u, 8u}) {
                CAPTURE(threads);
                const Out t = run(base, s, options(axis, false, threads));
                CHECK(t.mask == ref.mask);
                CHECK(t.rep.odd_columns == ref.rep.odd_columns);
            }
        }
    }
}
