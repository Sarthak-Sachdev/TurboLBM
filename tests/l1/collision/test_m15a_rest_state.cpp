#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "collision_rig.hpp"

using namespace turbolbm_m15a;

namespace {

struct OpSet {
    const char* lattice;
    std::vector<std::string> ops;
    bool nu_t;
};

std::vector<OpSet> op_sets() {
    return {{"d2q9", {"collision.trt"}, false},
            {"d3q15", {"collision.trt"}, false},
            {"d3q19", {"collision.trt"}, false},
            {"d3q27", {"collision.trt"}, false},
            {"d2q9", {"collision.srt", "subgrid.smagorinsky"}, false},
            {"d3q19", {"collision.srt", "subgrid.smagorinsky"}, false},
            {"d3q19", {"collision.trt", "subgrid.smagorinsky", "subgrid.nu_t"}, true},
            {"d3q27", {"collision.trt", "subgrid.smagorinsky", "subgrid.nu_t"}, true}};
}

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

std::string describe(const OpSet& s, const Case& c) {
    std::string t = std::string(s.lattice);
    for (const std::string& m : s.ops) t += " " + m;
    t += c.storage == Elem::f32 ? ", f32" : (c.variant == F16sVariant::hardware ? ", f16s hardware" : ", f16s software");
    t += c.wall == WallMode::one_step ? ", one_step" : ", implicit";
    t += c.force ? ", force.uniform" : ", no force";
    return t;
}

}

TEST_CASE("rest state: TRT, SRT with subgrid, TRT with subgrid and nu_t leave signed zeros, rho 1, u 0, nu_t 0") {
    for (const OpSet& s : op_sets()) {
        for (const Case& c : cases()) {
            INFO(describe(s, c));
            RigOptions o;
            o.lattice = s.lattice;
            o.modules = s.ops;
            if (c.force) o.modules.push_back("force.uniform");
            const bool two_d = turbolbm::lattice(s.lattice).dim == 2;
            o.block = two_d ? std::array<std::uint32_t, 3>{8, 6, 1} : std::array<std::uint32_t, 3>{8, 6, 4};
            o.storage = c.storage;
            o.wall = c.wall;
            o.variant = c.variant;
            o.params["omega"] = ParamValue{{1.7}, false};
            Program p(o);
            const turbolbm::Lattice& lat = *p.lat;

            const RestResult r = rest_state(p, [&](std::uint32_t, std::uint32_t y, std::uint32_t z) { return two_d ? y == 0 : z == 0; }, 10);

            const std::size_t eb = c.storage == Elem::f32 ? 4 : 2;
            REQUIRE(r.pop.size() == static_cast<std::size_t>(lat.q) * p.n_cells * eb);
            CHECK(nonzero_populations(r) == 0);

            const bool cr = be::test_device().info().cr_div_sqrt;
            const std::uint32_t n_cells = p.n_cells;
            std::size_t bad = 0, fluid = 0, nu_bad = 0, nu_wall_bad = 0;
            for (std::uint32_t n = 0; n < n_cells; ++n) {
                if (r.celltype[n] != 0u) {
                    bad += bits_of(r.rho[n]) == kUnset ? 0u : 1u;
                    if (s.nu_t) nu_wall_bad += std::isnan(r.nu_t[n]) ? 0u : 1u;
                    continue;
                }
                ++fluid;
                bad += r.rho[n] == 1.0f ? 0u : 1u;
                for (int a = 0; a < lat.dim; ++a) bad += r.u[static_cast<std::size_t>(a) * n_cells + n] == 0.0f ? 0u : 1u;
                if (s.nu_t) {
                    nu_bad += cr ? (r.nu_t[n] == 0.0f ? 0u : 1u) : (std::fabs(r.nu_t[n]) <= 4e-6f ? 0u : 1u);
                }
            }
            const std::uint32_t walls = two_d ? 8u : 8u * 6u;
            CHECK(fluid == n_cells - walls);
            CHECK(bad == 0);
            CHECK(nu_bad == 0);
            CHECK(nu_wall_bad == 0);
            if (s.nu_t) CHECK(r.nu_t.size() == n_cells);
        }
    }
}
