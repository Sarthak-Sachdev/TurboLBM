#include <doctest/doctest.h>

#include "bodies_front_rig.hpp"

namespace {

using namespace m311b;

ol::ShapeSpec disc_at(double cx, double cy) { return sphere({cx, cy, 0.0}, 3.3); }
ol::Motion drift(double cx, double cy, double vx, double vy = 0.0) {
    MotionModel m;
    m.times = {0.0, 200.0};
    m.position = {{0.0, 0.0, 0.0}, {200.0 * vx, 200.0 * vy, 0.0}};
    m.point = {cx, cy, 0.0};
    return m.to_api();
}

std::vector<std::byte> columns(ol::Simulation& sim, const std::array<std::uint32_t, 3>& shape, std::uint32_t x0, std::uint32_t x1) {
    const ol::FieldArray f = sim.field_host("celltype");
    const std::size_t cells = cells_of(shape), w = f.bytes.size() / cells;
    std::vector<std::byte> out;
    for (std::uint32_t y = 0; y < shape[1]; ++y)
        for (std::uint32_t x = x0; x <= x1; ++x) {
            const std::size_t n = lin(shape, x, y, 0);
            out.insert(out.end(), f.bytes.begin() + static_cast<std::ptrdiff_t>(n * w), f.bytes.begin() + static_cast<std::ptrdiff_t>((n + 1) * w));
        }
    return out;
}

}

TEST_CASE("refusal: a moving body with the implicit wall mode is a configuration error naming its requirement code") {
    ol::Options o = opts_b({32, 24, 1}, {1, 1, 1}, "D2Q9", 0.1);
    o.wall_mode = "implicit";
    ol::Simulation sim(o);
    const Thrown t = catch_error([&] {
        sim.geometry_add_moving(disc_at(16.0, 12.0), drift(16.0, 12.0, 0.05));
        sim.finalize();
    });
    REQUIRE_MESSAGE(t.thrown, "a moving body with wall mode implicit was accepted");
    CHECK(t.kind == turbolbm::ErrorKind::Configuration);
    CHECK_MESSAGE(has(t.message, "IO-6"), t.message);
    ol::Simulation ok(opts_b({32, 24, 1}, {1, 1, 1}, "D2Q9", 0.1));
    ok.geometry_add_moving(disc_at(16.0, 12.0), drift(16.0, 12.0, 0.05));
    ok.finalize();
}

TEST_CASE("refusal: more than three moving bodies") {
    ol::Simulation sim(opts_b({40, 40, 1}, {1, 1, 1}, "D2Q9", 0.1));
    for (int k = 0; k < 3; ++k) {
        const double cy = 6.0 + 10.0 * k;
        const ol::Body b = sim.geometry_add_moving(disc_at(20.0, cy), drift(20.0, cy, 0.05));
        CHECK(b.id == static_cast<std::uint32_t>(k + 1));
    }
    const Thrown t = catch_error([&] {
        sim.geometry_add_moving(disc_at(20.0, 36.0), drift(20.0, 36.0, 0.05));
        sim.finalize();
    });
    REQUIRE_MESSAGE(t.thrown, "a fourth moving body was accepted");
    CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
    CHECK_MESSAGE(has(t.message, "IO-6"), t.message);
}

TEST_CASE("refusal: a new cell in the boundary layer of a non-periodic face is a Numerical error naming its requirement code and the step; the layer is unchanged") {
    const std::array<std::uint32_t, 3> shape{32, 24, 1};
    ol::Simulation sim(opts_b(shape, {1, 1, 1}, "D2Q9", 0.1));
    sim.boundary("x+", fc_wall());
    sim.geometry_add_moving(disc_at(24.0, 12.0), drift(24.0, 12.0, 0.15));
    sim.finalize();
    const std::vector<std::byte> layer = columns(sim, shape, 31, 31);
    REQUIRE(!layer.empty());
    const Thrown t = catch_error([&] { sim.run(80); });
    REQUIRE_MESSAGE(t.thrown, "the body entered the layer of the wall at x+");
    CHECK(t.kind == turbolbm::ErrorKind::Numerical);
    CHECK_MESSAGE(has(t.message, "IO-6"), t.message);
    CHECK_MESSAGE(has(t.message, "step"), t.message);
    CHECK_MESSAGE(sim.time() < 40, "the run went on to step " << sim.time() << " (the layer is reached at about step 25)");
    std::vector<std::byte> after;
    const Thrown rd = catch_error([&] { after = columns(sim, shape, 31, 31); });
    if (!rd.thrown) CHECK_MESSAGE(after == layer, "the cell types of the face layer changed in the refused re-voxelisation");
}

TEST_CASE("refusal: a new cell on a wall is refused by check_move_body (InvalidArgument), the wall cells are unchanged") {
    const std::array<std::uint32_t, 3> shape{40, 24, 1};
    ol::Simulation sim(opts_b(shape, {1, 1, 1}, "D2Q9", 0.1));
    sim.geometry_add(box({29.6, 2.6, -1.0}, {31.4, 21.4, 1.0}), "wall");
    sim.geometry_add_moving(disc_at(22.0, 12.0), drift(22.0, 12.0, 0.12));
    sim.finalize();
    const std::vector<std::byte> wall = columns(sim, shape, 30, 31);
    const Thrown t = catch_error([&] { sim.run(100); });
    REQUIRE_MESSAGE(t.thrown, "the body moved onto the cells of a wall");
    CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
    CHECK_MESSAGE(has(t.message, "IO-6"), t.message);
    std::vector<std::byte> after;
    const Thrown rd = catch_error([&] { after = columns(sim, shape, 30, 31); });
    if (!rd.thrown) CHECK_MESSAGE(after == wall, "wall cells changed in the refused re-voxelisation");
}

TEST_CASE("refusal: two moving bodies that approach each other are refused before a cell would be shared") {
    ol::Simulation sim(opts_b({40, 24, 1}, {1, 1, 1}, "D2Q9", 0.1));
    sim.geometry_add_moving(disc_at(14.0, 12.0), drift(14.0, 12.0, 0.12));
    sim.geometry_add_moving(disc_at(26.0, 12.0), drift(26.0, 12.0, -0.12));
    sim.finalize();
    const Thrown t = catch_error([&] { sim.run(100); });
    REQUIRE_MESSAGE(t.thrown, "two bodies overlapped");
    CHECK(t.kind == turbolbm::ErrorKind::Numerical);
    CHECK_MESSAGE(has(t.message, "IO-6"), t.message);
    CHECK_MESSAGE(has(t.message, "step"), t.message);
}

TEST_CASE("refusal: an edit of the cell types after finalisation is refused, nothing changes") {
    const std::array<std::uint32_t, 3> shape{32, 24, 1};
    ol::Simulation sim(opts_b(shape, {1, 1, 1}, "D2Q9", 0.1));
    sim.geometry_add_moving(disc_at(16.0, 12.0), drift(16.0, 12.0, 0.05));
    sim.finalize();
    const ol::FieldArray base = sim.field_host("celltype");
    ol::FieldArray edited = base;
    const std::size_t w = base.bytes.size() / cells_of(shape);
    edited.bytes[lin(shape, 3, 3, 0) * w] = std::byte{1};
    const Thrown t = catch_error([&] { sim.field_upload("celltype", base, edited); });
    CHECK_MESSAGE(t.thrown, "an edit of celltype after finalisation was accepted");
    const ol::FieldArray after = sim.field_host("celltype");
    CHECK(same_bytes(base.bytes, after.bytes));
}

TEST_CASE("refusal at finalisation: a moving body that overlaps the layer of a non-periodic face at its initial position is InvalidArgument naming its requirement code, before any step") {
    ol::Simulation sim(opts_b({32, 24, 1}, {1, 1, 1}, "D2Q9", 0.1));
    sim.boundary("x+", fc_wall());
    sim.geometry_add_moving(disc_at(28.0, 12.0), drift(28.0, 12.0, 0.05));
    const Thrown t = catch_error([&] {
        sim.finalize();
        sim.run(1);
    });
    REQUIRE_MESSAGE(t.thrown, "a body on the face layer at step 0 was accepted");
    CHECK(t.kind == turbolbm::ErrorKind::InvalidArgument);
    CHECK_MESSAGE(has(t.message, "IO-6"), t.message);
    CHECK(sim.time() == 0);
}
