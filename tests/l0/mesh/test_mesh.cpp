#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "mesh_test_util.hpp"

using namespace turbolbm::sim::mesh;
using namespace turbolbm::sim::mesh::testutil;

namespace {

std::vector<Tri> canonical(const Mesh& m) {
    std::vector<Tri> out = to_tris(m);
    for (Tri& t : out) std::sort(t.begin(), t.end());
    std::sort(out.begin(), out.end());
    return out;
}
bool valid_indices(const Mesh& m) {
    for (const auto& f : m.triangles)
        for (auto v : f)
            if (v >= m.vertices.size()) return false;
    return true;
}
bool near(const Vec3& a, const Vec3& b, double tol) { return norm(sub(a, b)) <= tol; }

const Vec3 kLo{1, 2, 0.5}, kHi{3, 6, 4.5};

std::string cube_obj(const Mesh& m, bool slashes, bool negative) {
    std::string s = "# cube written by the mesh tests\n\n";
    for (const Vec3& v : m.vertices) s += "v " + num17(v[0]) + " " + num17(v[1]) + " " + num17(v[2]) + "\n";
    const int nv = static_cast<int>(m.vertices.size());
    for (std::size_t i = 0; i + 1 < m.triangles.size(); i += 2) {
        const auto& a = m.triangles[i];
        const auto& b = m.triangles[i + 1];
        const std::array<int, 4> q = {static_cast<int>(a[0]) + 1, static_cast<int>(a[1]) + 1, static_cast<int>(a[2]) + 1, static_cast<int>(b[2]) + 1};
        s += "f";
        for (std::size_t c = 0; c < 4; ++c) {
            const int idx = negative ? q[c] - nv - 1 : q[c];
            s += " " + std::to_string(idx);
            if (slashes) s += (c % 2 == 0) ? "/1/1" : "//1";
        }
        s += "\n";
    }
    return s;
}

}

TEST_CASE("readers: a box as binary STL, ASCII STL and OBJ quads gives the same 12 triangles") {
    const auto dir = out_dir("readers");
    const Tris tris = box_tris(kLo, kHi, 0);
    const Mesh ref = to_mesh(tris);
    REQUIRE(ref.triangles.size() == 12);
    REQUIRE(signed_volume(tris) == doctest::Approx(2.0 * 4.0 * 4.0));

    write_binary_stl(dir / "box_binary.stl", tris);
    write_ascii_stl(dir / "box_ascii.stl", tris);
    write_bytes(dir / "box.obj", cube_obj(ref, false, false));
    write_bytes(dir / "box_slashes.obj", cube_obj(ref, true, false));
    write_bytes(dir / "box_negative.obj", cube_obj(ref, false, true));
    write_bytes(dir / "box_negative_slashes.obj", cube_obj(ref, true, true));

    const auto want = canonical(ref);
    for (const char* name : {"box_binary.stl", "box_ascii.stl", "box.obj", "box_slashes.obj", "box_negative.obj", "box_negative_slashes.obj"}) {
        CAPTURE(name);
        const Mesh m = read(dir / name);
        CHECK(m.triangles.size() == 12);
        CHECK(valid_indices(m));
        CHECK(canonical(m) == want);
        CHECK(signed_volume(to_tris(m)) == doctest::Approx(32.0));
        const Box3 b = bounds(m);
        CHECK(near(b.lo, kLo, 0.0));
        CHECK(near(b.hi, kHi, 0.0));
    }
}

TEST_CASE("readers: a file that starts with \"solid\" but has the binary size is binary") {
    const auto dir = out_dir("readers_solid");
    const Tris tris = box_tris(kLo, kHi, 0b010101);
    write_binary_stl(dir / "solid_header.stl", tris, "solid exported by a CAD tool, binary body follows");
    const std::string bytes = binary_stl_bytes(tris, "solid exported by a CAD tool, binary body follows");
    REQUIRE(bytes.size() == 84 + 50 * 12);
    const Mesh m = read(dir / "solid_header.stl");
    CHECK(m.triangles.size() == 12);
    CHECK(valid_indices(m));
    CHECK(signed_volume(to_tris(m)) == doctest::Approx(32.0));
    CHECK(canonical(m) == canonical(to_mesh(tris)));

    write_ascii_stl(dir / "ascii.stl", tris);
    CHECK(canonical(read(dir / "ascii.stl")) == canonical(to_mesh(tris)));
}

TEST_CASE("readers: refusals carry the requirement id") {
    const auto dir = out_dir("refusals");
    const Tris tris = box_tris(kLo, kHi, 0);
    const std::string full = binary_stl_bytes(tris, "binary part");

    SUBCASE("truncated binary file (header does not start with solid): Io") {
        write_bytes(dir / "trunc_mid_record.stl", full.substr(0, 84 + 50 * 11 + 20));
        const Caught c = catch_error([&] { (void)read(dir / "trunc_mid_record.stl"); });
        CHECK(c.thrown);
        CHECK(c.kind == turbolbm::ErrorKind::Io);
        CHECK(starts_with(c.message, "IO-4"));
        write_bytes(dir / "trunc_records.stl", full.substr(0, 84 + 50 * 5));
        const Caught c2 = catch_error([&] { (void)read(dir / "trunc_records.stl"); });
        CHECK(c2.thrown);
        CHECK(c2.kind == turbolbm::ErrorKind::Io);
        CHECK(starts_with(c2.message, "IO-4"));
    }
    SUBCASE("truncated binary file whose header starts with solid is refused too") {
        const std::string solid = binary_stl_bytes(tris, "solid cut short");
        write_bytes(dir / "trunc_solid.stl", solid.substr(0, 84 + 50 * 7 + 3));
        CHECK(is_refusal(catch_error([&] { (void)read(dir / "trunc_solid.stl"); })));
    }
    SUBCASE("a file shorter than the 84 byte binary header, and text that is not an STL") {
        write_bytes(dir / "tiny.stl", "this is not an stl");
        CHECK(is_refusal(catch_error([&] { (void)read(dir / "tiny.stl"); })));
        write_bytes(dir / "empty.stl", "");
        CHECK(is_refusal(catch_error([&] { (void)read(dir / "empty.stl"); })));
        write_bytes(dir / "garbage.stl", std::string(300, 'x'));
        CHECK(is_refusal(catch_error([&] { (void)read(dir / "garbage.stl"); })));
    }
    SUBCASE("ASCII file with an unreadable number: the message names the line") {
        std::string s = "solid bad\n";
        s += "facet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n";
        s += "facet normal 0 0 1\nouter loop\nvertex 0 0 x7\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid bad\n";
        write_bytes(dir / "bad_number.stl", s);
        const Caught c = catch_error([&] { (void)read(dir / "bad_number.stl"); });
        CHECK(is_refusal(c));
        CHECK(c.message.find("11") != std::string::npos);
    }
    SUBCASE("ASCII file cut inside a facet") {
        write_bytes(dir / "cut.stl", "solid cut\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n");
        CHECK(is_refusal(catch_error([&] { (void)read(dir / "cut.stl"); })));
    }
    SUBCASE("missing file and unknown extension") {
        CHECK(is_refusal(catch_error([&] { (void)read(dir / "does_not_exist.stl"); })));
        write_bytes(dir / "mesh.ply", "ply\nformat ascii 1.0\nend_header\n");
        CHECK(is_refusal(catch_error([&] { (void)read(dir / "mesh.ply"); })));
    }
    SUBCASE("OBJ: a face index beyond the vertices, index 0, a negative index beyond the vertices, a face of two vertices: the message names the line") {
        const std::string head = "# obj\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n";
        const std::string pad = "f 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\nf 1 2 3\nf 1 2 4\n";
        const std::pair<const char*, std::string> bad[] = {{"beyond", "f 1 2 9\n"}, {"zero", "f 0 1 2\n"}, {"negative", "f -9 1 2\n"}, {"two", "f 1 2\n"}};
        for (const auto& [name, line] : bad) {
            CAPTURE(name);
            write_bytes(dir / (std::string("bad_") + name + ".obj"), head + pad + line);
            const Caught c = catch_error([&] { (void)read(dir / (std::string("bad_") + name + ".obj")); });
            CHECK(is_refusal(c));
            CHECK(c.message.find("12") != std::string::npos);
        }
    }
}

TEST_CASE("degenerate triangles in a file are read and ignored by the voxeliser") {
    const auto dir = out_dir("degenerate");
    Tris tris = box_tris({2.5, 2.5, 2.5}, {6.5, 6.5, 6.5}, 0);
    tris.push_back({Vec3{3, 3, 3}, Vec3{5, 5, 5}, Vec3{4, 4, 4}});
    tris.push_back({Vec3{4, 4, 4}, Vec3{4, 4, 4}, Vec3{4, 4, 4}});
    const Shape3 shape{10, 10, 10};
    const auto expect = block_mask(shape, {3, 3, 3}, {6, 6, 6});
    write_binary_stl(dir / "degenerate_binary.stl", tris);
    write_ascii_stl(dir / "degenerate_ascii.stl", tris);
    for (const char* name : {"degenerate_binary.stl", "degenerate_ascii.stl"}) {
        CAPTURE(name);
        const Mesh m = read(dir / name);
        CHECK(m.triangles.size() == 14);
        for (int axis : {-1, 0, 1, 2}) {
            CAPTURE(axis);
            VoxelReport rep;
            const auto mask = voxelise(m, shape, options(axis < 0 ? std::optional<int>{} : std::optional<int>{axis}), &rep);
            CHECK(mask == expect);
            CHECK(rep.odd_columns == 0);
            CHECK_FALSE(rep.first_odd.has_value());
        }
    }
    tris.push_back({Vec3{4, 4, 0}, Vec3{4, 4, 9}, Vec3{5, 4, 5}});
    VoxelReport rep;
    CHECK(voxelise(to_mesh(tris), shape, options(2), &rep) == expect);
    CHECK(rep.odd_columns == 0);
}

TEST_CASE("transformations: bounds, scale, fit, at") {
    Mesh m = to_mesh(box_tris({-1, -1, -1}, {1, 1, 1}));
    scale(m, 2.5);
    Box3 b = bounds(m);
    CHECK(near(b.lo, {-2.5, -2.5, -2.5}, 1e-12));
    CHECK(near(b.hi, {2.5, 2.5, 2.5}, 1e-12));
    CHECK(m.triangles.size() == 12);

    Mesh f = to_mesh(box_tris({1, 1, 1}, {3, 5, 7}));
    fit(f, 2, 3.0);
    b = bounds(f);
    CHECK(b.hi[0] - b.lo[0] == doctest::Approx(1.0).epsilon(1e-12));
    CHECK(b.hi[1] - b.lo[1] == doctest::Approx(2.0).epsilon(1e-12));
    CHECK(b.hi[2] - b.lo[2] == doctest::Approx(3.0).epsilon(1e-12));
    fit(f, 0, 8.0);
    b = bounds(f);
    CHECK(b.hi[0] - b.lo[0] == doctest::Approx(8.0).epsilon(1e-12));
    CHECK(b.hi[1] - b.lo[1] == doctest::Approx(16.0).epsilon(1e-12));
    CHECK(b.hi[2] - b.lo[2] == doctest::Approx(24.0).epsilon(1e-12));

    Mesh a = to_mesh(box_tris({1, 1, 1}, {3, 5, 7}));
    at(a, {10, 20, 30});
    b = bounds(a);
    CHECK(near(b.lo, {9, 18, 27}, 1e-12));
    CHECK(near(b.hi, {11, 22, 33}, 1e-12));

    Mesh p = to_mesh(box_tris({0, 0, 0}, {2, 2, 2}));
    fit(p, 0, 4.0);
    scale(p, 0.5);
    CHECK(bounds(p).hi[0] - bounds(p).lo[0] == doctest::Approx(2.0).epsilon(1e-12));
    Mesh q = to_mesh(box_tris({0, 0, 0}, {2, 2, 2}));
    scale(q, 0.5);
    fit(q, 0, 4.0);
    CHECK(bounds(q).hi[0] - bounds(q).lo[0] == doctest::Approx(4.0).epsilon(1e-12));
}

TEST_CASE("transformations: rotate is right-handed about the bounds centre") {
    {
        Mesh m;
        m.vertices = {{0, 0, 0}, {4, 0, 0}, {0, 2, 0}};
        m.triangles = {{0, 1, 2}};
        rotate(m, {0, 0, 1}, std::acos(-1.0) / 2.0);
        CHECK(near(m.vertices[0], {3, -1, 0}, 1e-12));
        CHECK(near(m.vertices[1], {3, 3, 0}, 1e-12));
        CHECK(near(m.vertices[2], {1, -1, 0}, 1e-12));
        CHECK(m.triangles[0] == std::array<std::uint32_t, 3>{0, 1, 2});
    }
    {
        Mesh m;
        m.vertices = {{1, 0, 0}, {1, 4, 0}, {3, 0, 2}};
        m.triangles = {{0, 1, 2}};
        rotate(m, {1, 0, 0}, std::acos(-1.0) / 2.0);
        CHECK(near(m.vertices[0], {1, 3, -1}, 1e-12));
        CHECK(near(m.vertices[1], {1, 3, 3}, 1e-12));
        CHECK(near(m.vertices[2], {3, 1, -1}, 1e-12));
    }
    {
        Mesh m;
        m.vertices = {{1, 0, 0}, {0, 2, 0}, {0, 0, 4}};
        m.triangles = {{0, 1, 2}};
        const double s = 1.0 / std::sqrt(3.0);
        rotate(m, {s, s, s}, 2.0 * std::acos(-1.0) / 3.0);
        CHECK(near(m.vertices[0], {-1.5, 1.5, 1}, 1e-12));
        CHECK(near(m.vertices[1], {-1.5, 0.5, 3}, 1e-12));
        CHECK(near(m.vertices[2], {2.5, 0.5, 1}, 1e-12));
    }
    {
        Mesh m = to_mesh(box_tris({1, 2, 3}, {4, 6, 9}));
        const Mesh ref = m;
        rotate(m, {0, 1, 0}, 0.0);
        for (std::size_t i = 0; i < m.vertices.size(); ++i) CHECK(near(m.vertices[i], ref.vertices[i], 1e-12));
        rotate(m, {0, 1, 0}, 2.0 * std::acos(-1.0));
        for (std::size_t i = 0; i < m.vertices.size(); ++i) CHECK(near(m.vertices[i], ref.vertices[i], 1e-12));
    }
}
