#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "restart/restart_rig.hpp"

using namespace turbolbm_m18;

namespace {

constexpr std::uint32_t kSteps = 20;

struct Outcome {
    Trace a, b;
    std::size_t out_diff = 0;
};

Outcome restart_from_view(const Case& c, const HostState& hs, std::uint64_t t0, bool with_outputs) {
    Outcome o;
    const std::unique_ptr<Side> a = make_side(c);
    a->load(hs);
    a->drv->setup();
    a->drv->run(t0, "lean");
    sm::RawState s = a->drv->raw_state();
    std::vector<std::byte>* pop = field_of(s, "f");
    REQUIRE(pop != nullptr);
    std::fill(pop->begin(), pop->end(), std::byte{0});

    const std::vector<float> view = a->drv->incoming("f");
    const std::unique_ptr<Side> b = make_side(c);
    b->drv->restore(s);
    REQUIRE(b->drv->step() == t0);
    b->drv->write_incoming("f", view);

    o.a = trace_incoming(*a->drv, kSteps);
    o.b = trace_incoming(*b->drv, kSteps);
    if (with_outputs) {
        a->drv->run(1, "writing");
        b->drv->run(1, "writing");
        o.out_diff = differing(output_bits(*a->drv, false), output_bits(*b->drv, false));
    }
    return o;
}

}

TEST_CASE("incoming-view restart: one_step, matrix M, both generators, bit-equal incoming for 20 steps and rho, u after a writing step") {
    const std::vector<Row> rows = matrix_m_restart();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const Row& row = rows[i];
        if (!one_step(row)) continue;
        const HostState hs = make_state(row.lat);
        std::size_t g = 0;
        for (const char* module : {kInplace, kTwoArray}) {
            Case c;
            c.row = row;
            c.module = module;
            const std::uint64_t t0 = alternating_t0(i, g++);
            INFO("case: " << c.name() << ", t0 = " << t0);
            const Outcome o = restart_from_view(c, hs, t0, true);
            CHECK(trace_diff(o.a, o.b) == 0);
            CHECK(o.out_diff == 0);
        }
    }
}

TEST_CASE("incoming-view restart, negative control: implicit mode differs within 20 steps (03 line 185), matrix M, both generators") {
    const std::vector<Row> rows = matrix_m_restart();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const Row& row = rows[i];
        if (one_step(row)) continue;
        const HostState hs = make_state(row.lat);
        std::size_t g = 0;
        for (const char* module : {kInplace, kTwoArray}) {
            Case c;
            c.row = row;
            c.module = module;
            const std::uint64_t t0 = alternating_t0(i, g++);
            INFO("case: " << c.name() << ", t0 = " << t0);
            const Outcome o = restart_from_view(c, hs, t0, false);
            CHECK(differing(o.a.front(), o.b.front()) == 0);
            const std::size_t d = trace_diff_count(o.a, o.b);
            MESSAGE(c.name() << ", t0 = " << t0 << ": " << d << " incoming values differ within " << kSteps << " steps");
            CHECK(d > 0);
        }
    }
}
