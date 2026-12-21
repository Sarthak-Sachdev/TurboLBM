#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "model/collision/mrt.hpp"
#include "reference/pair_rig.hpp"

using namespace turbolbm_m13b;

TEST_CASE("in-place equals two-array, MRT: every collision.mrt.<l> module of the registry, f32, both wall modes") {
    std::size_t rows = 0;
    for (const LatSpec& lat : lattices()) {
        if (!in_registry(std::string("collision.mrt.") + lat.name)) continue;
        turbolbm::model::MrtRates rates;
        rates.omega = 1.6;
        const std::vector<double> q_matrix = turbolbm::model::mrt_collision_matrix(turbolbm::lattice(lat.name), rates);
        for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
            check_pair_row(Row{lat, Coll::mrt, md::Elem::f32, mode}, q_matrix);
            ++rows;
        }
    }
    CHECK(rows >= 2);
}
