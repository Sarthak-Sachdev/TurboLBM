#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "restart/restart_rig.hpp"

using namespace turbolbm_m18;

namespace {

std::vector<std::uint32_t> decoded(md::Elem storage, const std::vector<std::uint32_t>& raw) {
    std::vector<std::uint32_t> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) out[i] = decode_bits(storage, raw[i]);
    return out;
}

}

TEST_CASE("outgoing view equals the reference: matrix M, in-place against two-array, t = 0, 1, 2, 3, and the host gather for t >= 1") {
    const std::vector<Row> rows = matrix_m();
    CHECK(rows.size() == 2u * (4u + 2u * 2u));
    for (const Row& row : rows) {
        INFO("row: " << label(row));
        const HostState hs = make_state(row.lat);
        Pair p(row, hs);
        p.setup();
        const std::size_t eb = storage_bytes(row.storage);
        const std::size_t q = static_cast<std::size_t>(hs.L->q);
        for (const std::uint64_t t : {0u, 1u, 2u, 3u}) {
            INFO("t = " << t);
            p.run_to(t);
            const std::vector<float> a = p.prod().drv->outgoing("f"), b = p.ref().drv->outgoing("f");
            REQUIRE(a.size() == q * static_cast<std::size_t>(hs.n_cells));
            CHECK(differing(a, b) == 0);
            if (t == 0) continue;
            const unsigned parity = static_cast<unsigned>(t % 2);
            const std::vector<std::uint32_t> g_in = decoded(row.storage, gather_inplace_outgoing(hs, row.mode, p.prod().drv->read_field("f"), eb, parity));
            const std::vector<std::uint32_t> g_ref = decoded(row.storage, gather_two_array_outgoing(hs, p.ref().drv->read_field("f"), eb, parity));
            CHECK(differing(bits_of(a), g_in) == 0);
            CHECK(differing(bits_of(b), g_ref) == 0);
        }
    }
}
