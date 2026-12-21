#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "restart/geometry_rig.hpp"

using namespace turbolbm_m18;

namespace {

constexpr std::uint32_t kSeed = 20261120;

void check_slots(const Case& c, const HostState& h0, std::uint64_t t, bool controls, unsigned phase = 0) {
    INFO("case: " << c.name() << ", t = " << t << ", phase " << phase);
    const std::size_t eb = storage_bytes(c.row.storage);
    const md::Elem storage = c.row.storage;
    const int q = h0.L->q;
    const unsigned P = static_cast<unsigned>((t + phase) & 1u);

    const Kinds to = flips_and_isolated(h0, kSeed + static_cast<std::uint32_t>(t));
    const HostState h1 = with_kinds(h0, to);
    const std::vector<std::uint64_t> cells = newly_updated(h0, h1);
    REQUIRE(!cells.empty());

    const auto prepare = [&](Side& s, std::vector<std::uint32_t>& start) {
        s.load(h0);
        s.drv->setup();
        sm::RawState st = s.drv->raw_state();
        std::vector<std::byte>* f = field_of(st, "f");
        REQUIRE(f != nullptr);
        start.resize(f->size() / eb);
        for (std::size_t i = 0; i < start.size(); ++i) start[i] = pool_pattern(storage, i);
        *f = bytes_of_patterns(start, eb);
        st.step = t;
        for (auto& p : st.parity)
            if (p.first == "f") p.second = static_cast<std::uint8_t>(P);
        s.drv->restore(st);
        REQUIRE(s.drv->step() == t);
    };
    std::vector<std::uint32_t> start;
    std::unique_ptr<Side> side = make_side(c);
    prepare(*side, start);
    const std::size_t n_start = start.size();
    const auto act = [&](std::size_t a, int k) { return pool_pattern(storage, n_start + a * static_cast<std::size_t>(q) + static_cast<std::size_t>(k)); };
    std::vector<float> values;
    for (std::size_t a = 0; a < cells.size(); ++a)
        for (int k = 0; k < q; ++k) values.push_back(float_of(decode_bits(storage, act(a, k))));

    const SlotExpectation expect = expected_slots(c.row.mode, c.two_array(), h0, h1, t + phase, start, cells, act);
    if (!c.two_array() && one_step(c.row)) REQUIRE(expect.refile_links > 0);

    const std::vector<sm::Activation> acts = {sm::Activation{"f", cells, values}};
    side->drv->change_cells(words_of(*side, to), acts);
    const std::vector<std::uint32_t> got = patterns_of(side->drv->read_field("f"), eb);
    CHECK(differing(got, expect.raw) == 0);

    {
        INFO("cell-type buffer");
        CHECK(differing(side->drv->read_field("celltype"), words_of(*side, to, &h1)) == 0);
    }
    CHECK(side->drv->step() == t);

    if (!controls || c.two_array() || !one_step(c.row)) return;

    {
        std::vector<std::uint32_t> start2;
        const std::unique_ptr<Side> faulted = make_side_fault(c, sm::GeometryFault::no_refile);
        prepare(*faulted, start2);
        faulted->drv->change_cells(words_of(*faulted, to), acts);
        const std::size_t diff = silent_diff(patterns_of(faulted->drv->read_field("f"), eb), expect.raw);
        MESSAGE(c.name() << ", t = " << t << ": no_refile, " << diff << " of " << expect.raw.size() << " raw elements differ from the expectation (" << expect.refile_links << " refile links)");
        CHECK(diff > 0);
    }
    {
        const SlotExpectation wide = expected_slots(c.row.mode, false, h0, h1, t + phase, start, cells, act, true);
        const std::size_t diff = silent_diff(got, wide.raw);
        MESSAGE(c.name() << ", t = " << t << ": wider refile condition, " << diff << " raw elements differ from the device result (" << wide.refile_links << " links against " << expect.refile_links << ")");
        CHECK(diff > 0);
    }
}

}

TEST_CASE("refile and activation at slot level: reduced matrix M (8 rows), both generators, driver time 7 or 8, controls") {
    for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
        const std::vector<Row> rows = geometry_rows(mode);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const HostState h0 = make_state(rows[i].lat);
            std::size_t g = 0;
            for (const char* module : {kInplace, kTwoArray}) {
                Case c;
                c.row = rows[i];
                c.module = module;
                const std::uint64_t t = 7u + ((i + g) % 2u);
                ++g;
                check_slots(c, h0, t, true);
            }
        }
    }
}

TEST_CASE("refile and activation in a driver restored with phase 1 (parity not equal to the step modulo 2): D3Q15 f32 one_step and implicit, both generators") {
    for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
        const Row row = geometry_rows(mode)[1];
        const HostState h0 = make_state(row.lat);
        for (const char* module : {kInplace, kTwoArray}) {
            Case c;
            c.row = row;
            c.module = module;
            check_slots(c, h0, 7, false, 1);
            check_slots(c, h0, 8, false, 1);
        }
    }
}
