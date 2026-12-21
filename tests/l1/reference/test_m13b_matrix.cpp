#include <doctest/doctest.h>

#include <string>

#include "reference/pair_rig.hpp"

using namespace turbolbm_m13b;

TEST_CASE("in-place equals two-array, every lattice: SRT f32, f16s, f16c and TRT f32, both wall modes, incoming and outgoing at t = 0, 1, 2, 3, 100, rho and u after a writing step") {
    const std::vector<Row> rows = matrix_rows();
    CHECK(rows.size() == 4u * 2u * 2u + 2u * 2u + 4u * 2u);
    for (const Row& row : rows) check_pair_row(row);
}
