#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <vector>

#include "blocks_rig.hpp"

using namespace turbolbm_m26;

namespace {

bool has_wall_like_neighbour(const Case& c, const State& s, std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    const turbolbm::Lattice& lat = turbolbm::lattice(c.lattice);
    for (int k = 1; k < lat.q; ++k) {
        std::uint32_t p[3];
        const std::uint32_t at[3] = {x, y, z};
        for (std::size_t a = 0; a < 3; ++a) {
            const std::int64_t extent = static_cast<std::int64_t>(c.global[a]);
            p[a] = static_cast<std::uint32_t>((static_cast<std::int64_t>(at[a]) + lat.c[static_cast<std::size_t>(k)][a] + extent) % extent);
        }
        if (wall_like(s.kind[c.index(p[0], p[1], p[2])])) return true;
    }
    return false;
}

}

TEST_CASE("initialisation with a static force field on 2 x 2 unequal blocks equals the single block, u after setup equals u0") {
    for (const U3 global : {U3{24, 20, 1}, U3{16, 14, 1}})
        for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
            const Case c = init_case(global, mode, 109u + global[0]);
            INFO(c.label());
            Pair p(c);
            p.start();

            const Diffs d = p.diff();
            CHECK(d.in == 0);
            CHECK(d.out == 0);
            CHECK(d.raw == 0);

            const std::vector<float> ug = turbolbm_m09b::floats_of(p.group->read_field("u")), ur = turbolbm_m09b::floats_of(p.ref->drv.read_field("u"));
            CHECK(m24::count_diff(ug, ur) == 0);

            const std::size_t N = c.cells();
            const int dim = c.dim();
            REQUIRE(ug.size() == static_cast<std::size_t>(dim) * N);
            std::size_t checked = 0, off = 0, moving_checked = 0, moving_changed = 0;
            for (std::uint32_t z = 0; z < c.global[2]; ++z)
                for (std::uint32_t y = 0; y < c.global[1]; ++y)
                    for (std::uint32_t x = 0; x < c.global[0]; ++x) {
                        const std::size_t n = c.index(x, y, z);
                        if (p.s.kind[n] == static_cast<std::uint8_t>(Kind::moving)) {
                            ++moving_checked;
                            for (int a = 0; a < dim; ++a) moving_changed += std::memcmp(&ug[static_cast<std::size_t>(a) * N + n], &p.s.u[static_cast<std::size_t>(a) * N + n], sizeof(float)) != 0 ? 1u : 0u;
                        } else if (p.s.kind[n] == static_cast<std::uint8_t>(Kind::fluid) && !has_wall_like_neighbour(c, p.s, x, y, z)) {
                            ++checked;
                            for (int a = 0; a < dim; ++a) {
                                const std::size_t at = static_cast<std::size_t>(a) * N + n;
                                if (std::abs(static_cast<double>(ug[at]) - static_cast<double>(p.s.u[at])) > 1e-8) ++off;
                            }
                        }
                    }
            REQUIRE(checked > 0);
            REQUIRE(moving_checked > 0);
            CHECK(off == 0);
            CHECK(moving_changed == 0);
        }
}
