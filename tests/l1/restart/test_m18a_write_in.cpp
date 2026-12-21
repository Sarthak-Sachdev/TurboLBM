#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "restart/restart_rig.hpp"

using namespace turbolbm_m18;

namespace {

std::vector<float> unique_view(const HostState& hs, md::Elem storage, float other = 0.0f) {
    const std::size_t q = static_cast<std::size_t>(hs.L->q);
    const std::size_t n_cells = static_cast<std::size_t>(hs.n_cells);
    std::vector<float> v(q * n_cells, other);
    for (std::size_t n = 0; n < n_cells; ++n) {
        if (!hs.updated(n)) continue;
        for (std::size_t k = 0; k < q; ++k) {
            const std::size_t i = q * n + k;
            if (storage == md::Elem::f32) {
                v[k * n_cells + n] = 1.0f + static_cast<float>(i);
            } else {
                const std::vector<std::uint16_t>& pat = unique_patterns(storage);
                REQUIRE(i < pat.size());
                v[k * n_cells + n] = float_of(decode_bits(storage, pat[i]));
            }
        }
    }
    return v;
}

std::size_t nonzero_elements(const std::vector<std::byte>& raw, std::size_t eb) {
    REQUIRE(raw.size() % eb == 0);
    std::size_t count = 0;
    for (std::size_t i = 0; i < raw.size() / eb; ++i) count += pattern_at(raw, i, eb) != 0u ? 1u : 0u;
    return count;
}

}

TEST_CASE("write_in is the inverse of load_in: matrix M, both generators, both wall modes, t = 3 and t = 4") {
    for (const Row& row : matrix_m()) {
        const HostState hs = make_state(row.lat);
        const std::size_t eb = storage_bytes(row.storage);
        const std::size_t q = static_cast<std::size_t>(hs.L->q);
        std::size_t n_updated = 0;
        for (std::uint64_t n = 0; n < hs.n_cells; ++n) n_updated += hs.updated(n) ? 1u : 0u;
        REQUIRE(n_updated > 0);
        const std::vector<float> v = unique_view(hs, row.storage);
        const float sentinel = row.storage == md::Elem::f32 ? 12345.0f : float_of(decode_bits(row.storage, unique_patterns(row.storage).back()));
        const std::vector<float> written = unique_view(hs, row.storage, sentinel);
        CHECK(differing(written, v) > 0);
        for (const char* module : {kInplace, kTwoArray}) {
            Case c;
            c.row = row;
            c.module = module;
            for (const std::uint64_t t : {3u, 4u}) {
                INFO("case: " << c.name() << ", t = " << t);
                const std::unique_ptr<Side> s = make_side(c);
                s->load(hs);
                s->drv->setup();
                s->drv->run(t, "lean");
                REQUIRE(s->drv->step() == t);

                const std::size_t raw_size = s->drv->read_field("f").size();
                s->drv->write_field("f", std::vector<std::byte>(raw_size, std::byte{0}));
                REQUIRE(nonzero_elements(s->drv->read_field("f"), eb) == 0);

                s->drv->write_incoming("f", written);
                CHECK(s->drv->step() == t);
                const std::vector<float> inc = s->drv->incoming("f");
                CHECK(differing(inc, v) == 0);
                CHECK(nonzero_elements(s->drv->read_field("f"), eb) == q * n_updated);
            }
        }
    }
}
