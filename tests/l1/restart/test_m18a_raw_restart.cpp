#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "restart/restart_rig.hpp"

using namespace turbolbm_m18;

namespace {

constexpr std::uint32_t kSteps = 10;
constexpr std::uint32_t kControlSteps = 3;

struct Continuation {
    Trace trace;
    std::vector<std::uint32_t> outputs;
    sm::RawState end;
};

Continuation continue_run(Side& s, bool nu_t) {
    Continuation c;
    c.trace = trace_incoming(*s.drv, kSteps);
    s.drv->run(1, "writing");
    c.outputs = output_bits(*s.drv, nu_t);
    c.end = s.drv->raw_state();
    return c;
}

void check_equal(const Continuation& a, const Continuation& b) {
    CHECK(trace_diff(a.trace, b.trace) == 0);
    CHECK(differing(a.outputs, b.outputs) == 0);
    CHECK(raw_state_diff(a.end, b.end) == 0);
}

void check_case(const Case& c, const HostState& hs, std::uint64_t t0, bool nu_t, bool controls) {
    INFO("case: " << c.name() << ", t0 = " << t0);
    const std::unique_ptr<Side> a = make_side(c);
    a->load(hs);
    a->drv->setup();
    a->drv->run(t0, "lean");
    const sm::RawState s = a->drv->raw_state();
    REQUIRE(s.step == t0);
    const Continuation ca = continue_run(*a, nu_t);

    {
        const std::unique_ptr<Side> b = make_side(c);
        b->drv->restore(s);
        CHECK(b->drv->step() == s.step);
        CHECK(raw_state_diff(s, b->drv->raw_state()) == 0);
        const Continuation cb = continue_run(*b, nu_t);
        check_equal(ca, cb);
    }
    {
        a->drv->restore(s);
        CHECK(a->drv->step() == s.step);
        const Continuation cr = continue_run(*a, nu_t);
        check_equal(ca, cr);
    }
    if (!controls) return;

    {
        sm::RawState flipped = s;
        bool found = false;
        for (auto& p : flipped.parity)
            if (p.first == "f") {
                p.second = static_cast<std::uint8_t>(p.second ^ 1u);
                found = true;
            }
        REQUIRE(found);
        const std::unique_ptr<Side> d = make_side(c);
        d->drv->restore(flipped);
        const std::size_t diff = trace_diff_count(Trace{ca.trace.front()}, Trace{d->drv->incoming("f")});
        MESSAGE(c.name() << ", t0 = " << t0 << ": flipped parity, " << diff << " incoming values differ at t0");
        CHECK(diff > 0);
    }
    if (c.two_array()) {
        sm::RawState zeroed = s;
        std::vector<std::byte>* pop = field_of(zeroed, "f");
        REQUIRE(pop != nullptr);
        REQUIRE(pop->size() % 2 == 0);
        const std::size_t half = pop->size() / 2;
        const std::size_t store_copy = 1u - static_cast<std::size_t>(parity_of(s));
        std::fill(pop->begin() + static_cast<std::ptrdiff_t>(store_copy * half), pop->begin() + static_cast<std::ptrdiff_t>((store_copy + 1) * half), std::byte{0});
        const std::unique_ptr<Side> d = make_side(c);
        d->drv->restore(zeroed);
        Trace expect(ca.trace.begin(), ca.trace.begin() + kControlSteps + 1);
        const Trace got = trace_incoming(*d->drv, kControlSteps);
        const std::size_t diff = trace_diff_count(expect, got);
        MESSAGE(c.name() << ", t0 = " << t0 << ": store copy zeroed, " << diff << " incoming values differ within " << kControlSteps << " steps");
        if (one_step(c.row)) CHECK(diff == 0);
        else CHECK(diff > 0);
    }
}

}

TEST_CASE("raw restart: matrix M, both generators, both wall modes, one t0 per row (5 or 6), 10 further steps, rewind, negative controls") {
    const std::vector<Row> rows = matrix_m_restart();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const HostState hs = make_state(rows[i].lat);
        std::size_t g = 0;
        for (const char* module : {kInplace, kTwoArray}) {
            Case c;
            c.row = rows[i];
            c.module = module;
            check_case(c, hs, alternating_t0(i, g++), false, true);
        }
    }
}

TEST_CASE("raw restart: D3Q19 f32 one_step with collision.trt, collision.mrt.d3q19 and subgrid.smagorinsky with subgrid.nu_t, both generators") {
    const LatSpec& lat = lat_spec("d3q19");
    const HostState hs = make_state(lat);
    std::vector<Case> cases;
    for (const char* module : {kInplace, kTwoArray}) {
        Case trt;
        trt.row = Row{lat, Coll::trt, md::Elem::f32, md::WallMode::one_step};
        trt.module = module;
        cases.push_back(trt);
        Case mrt = trt;
        mrt.row.coll = Coll::mrt;
        mrt.mrt_q = mrt_matrix_of(lat);
        cases.push_back(mrt);
        Case smag = trt;
        smag.row.coll = Coll::srt;
        smag.extra = Extra::smagorinsky;
        cases.push_back(smag);
    }
    for (std::size_t i = 0; i < cases.size(); ++i) check_case(cases[i], hs, alternating_t0(i, 0), cases[i].extra == Extra::smagorinsky, false);
}
