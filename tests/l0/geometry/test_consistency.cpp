#include <ostream>

#include <doctest/doctest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "sim/geometry/consistency.hpp"
#include "sim/geometry/faces.hpp"

using namespace turbolbm::sim::geo;

namespace {

constexpr std::uint8_t kFluid = 0, kEquil = 3, kPressure = 4;
const std::array<bool, 5> kAll = {true, true, true, true, true};

Grid make_grid(std::uint32_t nx, std::uint32_t ny, std::uint32_t nz, std::uint32_t dim) {
    Grid g;
    g.shape = {nx, ny, nz};
    g.dim = dim;
    const std::size_t n = static_cast<std::size_t>(nx) * ny * nz;
    g.kind.assign(n, kFluid);
    g.user.assign(n, 0);
    g.rho.assign(n, 1.0f);
    g.u.assign(n * dim, 0.0f);
    return g;
}

std::size_t at(const Grid& g, std::uint32_t i, std::uint32_t j, std::uint32_t k) {
    return i + static_cast<std::size_t>(g.shape[0]) * (j + static_cast<std::size_t>(g.shape[1]) * k);
}

FaceSpec spec(Face f, Condition c, std::uint32_t order, std::array<double, 3> v = {0, 0, 0}, double rho = 1.0) {
    FaceSpec s;
    s.face = f;
    s.cond = c;
    s.velocity = v;
    s.density = rho;
    s.order = order;
    return s;
}

std::vector<FaceSpec> cavity_specs(bool xm_periodic = false) {
    return {spec(Face::xm, xm_periodic ? Condition::periodic : Condition::wall, 0), spec(Face::xp, Condition::wall, 1), spec(Face::ym, Condition::wall, 2),
            spec(Face::yp, Condition::moving_wall, 3, {0.1, 0, 0})};
}

Grid cavity() {
    Grid g = make_grid(6, 6, 1, 2);
    apply_faces(g, cavity_specs());
    return g;
}

const Issue* find(const std::vector<Issue>& v, const std::string& requirement) {
    for (const Issue& i : v)
        if (i.requirement == requirement) return &i;
    return nullptr;
}

}

TEST_CASE("a clean cavity gives no issue, with every module enabled and with pressure disabled (negative controls)") {
    const Grid g = cavity();
    CHECK(consistency(g, cavity_specs(), kAll).empty());
    CHECK(consistency(g, cavity_specs(), {true, true, true, true, false}).empty());
    CHECK(consistency(make_grid(5, 4, 3, 3), std::vector<FaceSpec>{}, kAll).empty());
}

TEST_CASE("a kind whose module is not enabled gives one issue with the count, the lowest linear index and the kind in the text") {
    SUBCASE("two pressure cells inside the cavity, pressure disabled") {
        Grid g = cavity();
        g.kind[at(g, 3, 3, 0)] = kPressure;
        g.kind[at(g, 1, 2, 0)] = kPressure;
        const std::vector<Issue> r = consistency(g, cavity_specs(), {true, true, true, true, false});
        REQUIRE(r.size() == 1);
        CHECK(r[0].requirement == "IO-3");
        CHECK(r[0].count == 2);
        CHECK(r[0].first == std::array<std::uint32_t, 3>{1, 2, 0});
        CHECK(r[0].text.find("pressure") != std::string::npos);
        CHECK(consistency(g, cavity_specs(), kAll).empty());
    }
    SUBCASE("the lid of the cavity with moving_wall disabled: 4 cells, first (1,5,0)") {
        const Grid g = cavity();
        const std::vector<Issue> r = consistency(g, cavity_specs(), {true, true, false, true, true});
        REQUIRE(r.size() == 1);
        CHECK(r[0].requirement == "IO-3");
        CHECK(r[0].count == 4);
        CHECK(r[0].first == std::array<std::uint32_t, 3>{1, 5, 0});
        CHECK(r[0].text.find("moving_wall") != std::string::npos);
    }
    SUBCASE("one equilibrium cell, equilibrium disabled; the walls (enabled) are not reported") {
        Grid g = cavity();
        g.kind[at(g, 4, 4, 0)] = kEquil;
        const std::vector<Issue> r = consistency(g, cavity_specs(), {true, true, true, false, true});
        REQUIRE(r.size() == 1);
        CHECK(r[0].requirement == "IO-3");
        CHECK(r[0].count == 1);
        CHECK(r[0].first == std::array<std::uint32_t, 3>{4, 4, 0});
        CHECK(r[0].text.find("equilibrium") != std::string::npos);
    }
    SUBCASE("a 3D grid: the first cell is the lowest linear index, not the lowest k, j or i alone") {
        Grid g = make_grid(4, 4, 4, 3);
        g.kind[at(g, 3, 0, 2)] = kPressure;
        g.kind[at(g, 0, 3, 1)] = kPressure;
        g.kind[at(g, 1, 1, 3)] = kPressure;
        const std::vector<Issue> r = consistency(g, std::vector<FaceSpec>{}, {true, true, true, true, false});
        REQUIRE(r.size() == 1);
        CHECK(r[0].count == 3);
        CHECK(r[0].first == std::array<std::uint32_t, 3>{0, 3, 1});
    }
}

TEST_CASE("a fluid cell in the outermost layer of a face with a condition gives one issue; a periodic face is no issue") {
    SUBCASE("cavity with fluid at (0,2,0) and (2,5,0): count 2, first (0,2,0)") {
        Grid g = cavity();
        g.kind[at(g, 0, 2, 0)] = kFluid;
        g.kind[at(g, 2, 5, 0)] = kFluid;
        const std::vector<Issue> r = consistency(g, cavity_specs(), kAll);
        REQUIRE(r.size() == 1);
        CHECK(r[0].requirement == "MEM-23");
        CHECK(r[0].count == 2);
        CHECK(r[0].first == std::array<std::uint32_t, 3>{0, 2, 0});
        CHECK(!r[0].text.empty());
        const std::vector<Issue> p = consistency(g, cavity_specs(true), kAll);
        REQUIRE(p.size() == 1);
        CHECK(p[0].requirement == "MEM-23");
        CHECK(p[0].count == 1);
        CHECK(p[0].first == std::array<std::uint32_t, 3>{2, 5, 0});
    }
    SUBCASE("4x4x4 box with all six faces walls: fluid cells at (2,3,1) and (0,1,2), the inner cell (1,1,1) is fine") {
        std::vector<FaceSpec> specs;
        for (int f = 0; f < 6; ++f) specs.push_back(spec(static_cast<Face>(f), Condition::wall, static_cast<std::uint32_t>(f)));
        Grid g = make_grid(4, 4, 4, 3);
        apply_faces(g, specs);
        CHECK(consistency(g, specs, kAll).empty());
        g.kind[at(g, 2, 3, 1)] = kFluid;
        g.kind[at(g, 0, 1, 2)] = kFluid;
        const std::vector<Issue> r = consistency(g, specs, kAll);
        REQUIRE(r.size() == 1);
        CHECK(r[0].requirement == "MEM-23");
        CHECK(r[0].count == 2);
        CHECK(r[0].first == std::array<std::uint32_t, 3>{2, 3, 1});
    }
    SUBCASE("a disabled kind and a fluid cell in a wall layer together: one issue of each requirement") {
        Grid g = cavity();
        g.kind[at(g, 3, 3, 0)] = kPressure;
        g.kind[at(g, 0, 2, 0)] = kFluid;
        const std::vector<Issue> r = consistency(g, cavity_specs(), {true, true, true, true, false});
        REQUIRE(r.size() == 2);
        const Issue* io3 = find(r, "IO-3");
        const Issue* mem = find(r, "MEM-23");
        REQUIRE(io3 != nullptr);
        REQUIRE(mem != nullptr);
        CHECK(io3->count == 1);
        CHECK(io3->first == std::array<std::uint32_t, 3>{3, 3, 0});
        CHECK(mem->count == 1);
        CHECK(mem->first == std::array<std::uint32_t, 3>{0, 2, 0});
    }
}

TEST_CASE("the cells that a boundary condition puts into the layer are not an issue (a pressure outlet, a moving wall; the equilibrium lining of an equilibrium face)") {
    std::vector<FaceSpec> specs = {spec(Face::xm, Condition::equilibrium, 0, {0.05, 0, 0}, 1.0), spec(Face::xp, Condition::pressure, 1, {0, 0, 0}, 1.0),
                                   spec(Face::ym, Condition::wall, 2), spec(Face::yp, Condition::moving_wall, 3, {0.02, 0, 0})};
    Grid g = make_grid(8, 6, 1, 2);
    apply_faces(g, specs);
    CHECK(int(g.kind[at(g, 0, 2, 0)]) == int(kEquil));
    CHECK(int(g.kind[at(g, 7, 2, 0)]) == int(kPressure));
    CHECK(consistency(g, specs, kAll).empty());
}

TEST_CASE("a kind code that is not below the size of the enabled array is an issue \"unknown kind\" with its count and lowest linear index") {
    Grid g = cavity();
    g.kind[at(g, 3, 3, 0)] = 7;
    g.kind[at(g, 1, 2, 0)] = 5;
    const std::vector<Issue> r = consistency(g, cavity_specs(), kAll);
    REQUIRE(r.size() == 1);
    CHECK(r[0].requirement == "IO-3");
    CHECK(r[0].count == 2);
    CHECK(r[0].first == std::array<std::uint32_t, 3>{1, 2, 0});
    CHECK(r[0].text.find("unknown kind") != std::string::npos);
    Grid h = cavity();
    CHECK(consistency(h, cavity_specs(), kAll).empty());
    h.kind[at(h, 2, 2, 0)] = 255;
    const std::vector<Issue> q = consistency(h, cavity_specs(), kAll);
    REQUIRE(q.size() == 1);
    CHECK(q[0].count == 1);
    CHECK(q[0].first == std::array<std::uint32_t, 3>{2, 2, 0});
}
