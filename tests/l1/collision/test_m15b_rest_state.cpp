#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "collision_rig.hpp"
#include "model/collision/mrt.hpp"

using namespace turbolbm_m15a;

namespace {

struct Case {
    Elem storage;
    WallMode wall;
    bool force;
    F16sVariant variant;
};

std::vector<Case> cases() {
    std::vector<Case> c = {{Elem::f32, WallMode::one_step, true, F16sVariant::software}, {Elem::f32, WallMode::implicit, true, F16sVariant::software}};
    for (const F16sVariant v : f16s_variants()) c.push_back({Elem::f16s, WallMode::one_step, false, v});
    return c;
}

std::string describe(const char* lattice, const Case& c) {
    std::string t = std::string(lattice) + " collision.mrt." + lattice;
    t += c.storage == Elem::f32 ? ", f32" : (c.variant == F16sVariant::hardware ? ", f16s hardware" : ", f16s software");
    t += c.wall == WallMode::one_step ? ", one_step" : ", implicit";
    t += c.force ? ", force.uniform" : ", no force";
    return t;
}

}

TEST_CASE("rest state: MRT on D2Q9, D3Q15 and D3Q19 leaves signed zeros, rho 1, u 0") {
    for (const char* lattice : {"d2q9", "d3q15", "d3q19"}) {
        for (const Case& c : cases()) {
            INFO(describe(lattice, c));
            RigOptions o;
            o.lattice = lattice;
            o.modules = {std::string("collision.mrt.") + lattice};
            if (c.force) o.modules.push_back("force.uniform");
            const bool two_d = turbolbm::lattice(lattice).dim == 2;
            o.block = two_d ? std::array<std::uint32_t, 3>{8, 6, 1} : std::array<std::uint32_t, 3>{8, 6, 4};
            o.storage = c.storage;
            o.wall = c.wall;
            o.variant = c.variant;
            turbolbm::model::MrtRates mr;
            mr.omega = 1.7;
            o.params["mrt_q"] = ParamValue{turbolbm::model::mrt_collision_matrix(turbolbm::lattice(lattice), mr), false};
            Program p(o);
            const turbolbm::Lattice& lat = *p.lat;

            const RestResult r = rest_state(p, [&](std::uint32_t, std::uint32_t y, std::uint32_t z) { return two_d ? y == 0 : z == 0; }, 10);

            const std::size_t eb = c.storage == Elem::f32 ? 4 : 2;
            REQUIRE(r.pop.size() == static_cast<std::size_t>(lat.q) * p.n_cells * eb);
            CHECK(nonzero_populations(r) == 0);

            const std::uint32_t n_cells = p.n_cells;
            std::size_t bad = 0, fluid = 0;
            for (std::uint32_t n = 0; n < n_cells; ++n) {
                if (r.celltype[n] != 0u) {
                    bad += bits_of(r.rho[n]) == kUnset ? 0u : 1u;
                    continue;
                }
                ++fluid;
                bad += r.rho[n] == 1.0f ? 0u : 1u;
                for (int a = 0; a < lat.dim; ++a) bad += r.u[static_cast<std::size_t>(a) * n_cells + n] == 0.0f ? 0u : 1u;
            }
            const std::uint32_t walls = two_d ? 8u : 8u * 6u;
            CHECK(fluid == n_cells - walls);
            CHECK(bad == 0);
        }
    }
}
