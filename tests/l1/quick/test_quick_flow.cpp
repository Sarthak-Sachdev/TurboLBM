#include <doctest/doctest.h>

#include <cmath>
#include <numbers>
#include <string>
#include <vector>

#include "api_rig.hpp"

using namespace turbolbm_api;

namespace {

double decay_error(const std::string& lattice, std::array<std::uint32_t, 3> shape) {
    const double nu = 0.05, amplitude = 0.02, k = 2.0 * std::numbers::pi / shape[0];
    const std::uint64_t steps = 1000;
    ol::Simulation sim(opts(shape, lattice, nu));
    const std::string flow = "0.02*sin(2*pi*x/Nx)*cos(2*pi*y/Ny), -0.02*cos(2*pi*x/Nx)*sin(2*pi*y/Ny)";
    sim.init("u", lattice == "D2Q9" ? flow : flow + ", 0");
    sim.run(steps);
    const ol::FieldArray f = sim.field_host("u");
    const std::vector<float> u = floats(f.bytes);
    const std::size_t cells = static_cast<std::size_t>(cells_of(shape));
    REQUIRE(f.components >= 2);
    REQUIRE(u.size() == f.components * cells);
    const double left = amplitude * std::exp(-2.0 * nu * k * k * static_cast<double>(steps));
    double diff = 0.0, norm = 0.0;
    for (std::uint32_t z = 0; z < shape[2]; ++z)
        for (std::uint32_t y = 0; y < shape[1]; ++y)
            for (std::uint32_t x = 0; x < shape[0]; ++x) {
                const std::size_t n = lin(shape, x, y, z);
                const double ex = left * std::sin(k * x) * std::cos(k * y), ey = -left * std::cos(k * x) * std::sin(k * y);
                diff += (u[n] - ex) * (u[n] - ex) + (u[cells + n] - ey) * (u[cells + n] - ey);
                norm += ex * ex + ey * ey;
            }
    return std::sqrt(diff / norm);
}

}

TEST_CASE("the Taylor-Green vortex decays as the exact solution") {
    const double e2 = decay_error("D2Q9", {64, 64, 1}), e3 = decay_error("D3Q19", {64, 64, 4});
    MESSAGE("relative error of the velocity after 1000 steps: D2Q9 " << e2 << ", D3Q19 " << e3);
    CHECK(e2 < 0.01);
    CHECK(e3 < 0.01);
}
