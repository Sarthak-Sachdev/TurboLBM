#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "series_rig.hpp"

using namespace turbolbm_m19b;

namespace {

const std::vector<sm::ForceBody> two_bodies = {ser_id(1), ser_id(2)};

void intermediate_calls(SerFix& f, bool perturb) {
    sm::Driver& d = *f.side.drv;
    (void)d.forces("f", two_bodies);
    (void)d.sum_incoming("f");
    const sm::HealthReport h = d.check_health();
    CHECK(h.step == d.step());
    d.set_parameter("body_force", std::vector<double>{1e-5, -2e-5, 0.0});
    std::vector<float> v = d.incoming("f");
    if (perturb)
        for (float& x : v) x *= 1.001f;
    d.write_incoming("f", v);
}

SerReference reference_with_calls(SerFix& f, const std::vector<std::uint64_t>& times, bool perturb) {
    f.fresh();
    std::vector<std::uint64_t> stops = times;
    stops.push_back(7);
    std::sort(stops.begin(), stops.end());
    SerReference ref;
    for (const std::uint64_t T : stops) {
        if (T > f.side.drv->step()) f.side.drv->run(T - f.side.drv->step(), "lean");
        if (std::find(times.begin(), times.end(), T) != times.end()) ref[T] = {f.side.drv->forces("f", two_bodies)};
        if (T == 7) intermediate_calls(f, perturb);
    }
    return ref;
}

}

TEST_CASE("force series: forces, sum_incoming, check_health, set_parameter and write_incoming between runs with samples pending do not disturb the series") {
    SerFix& f = ser_fix_ext();
    const std::vector<std::uint64_t> times = ser_times(5, 5, 40);
    f.fresh();
    const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 1000));
    f.side.drv->run(7);
    const std::uint64_t h0 = ser_host_bytes();
    intermediate_calls(f, false);
    CHECK(ser_host_bytes() - h0 > 0u);
    f.side.drv->run(10);
    f.side.drv->run(25);
    CHECK(f.side.drv->step() == 42);
    const ForceResults got = f.side.drv->take_force_series(id);
    REQUIRE(got.size() == times.size() * two_bodies.size());
    const SerReference ref = reference_with_calls(f, times, false);
    CHECK(ser_matches(got, times, ref, 0));
    const SerReference changed = reference_with_calls(f, times, true);
    const ForceResults before(got.begin(), got.begin() + 2);
    CHECK(ser_matches(before, {5}, changed, 0));
    CHECK_FALSE(ser_matches(got, times, changed, 0));
    std::size_t differing = 0;
    for (std::size_t i = 1; i < times.size(); ++i)
        for (std::size_t j = 0; j < 2; ++j) differing += ser_same(got[i * 2 + j], changed.at(times[i])[0][j]) ? 0u : 1u;
    MESSAGE("samples after the changed write that differ from the series: " << differing << " of " << (times.size() - 1) * 2);
    CHECK(differing > 0u);
}

TEST_CASE("force series: two series flagged at different times, both pending at setup() or restore: the error names the earliest flagged time") {
    SerFix& f = ser_fix();
    sm::RawState st;
    const auto two_flagged = [&](sm::RawState* state) {
        f.fresh();
        f.side.drv->run(1, "lean");
        if (state != nullptr) *state = f.side.drv->raw_state();
        const std::size_t a = f.side.drv->add_force_series(ser_series("f", std::vector<sm::ForceBody>{ser_id(1)}, 3, 1, 100));
        const std::size_t b = f.side.drv->add_force_series(ser_series("f", std::vector<sm::ForceBody>{ser_id(1)}, 0, 1, 100));
        CHECK(b > a);
        ser_plant(f, std::numeric_limits<float>::quiet_NaN());
        CHECK_NOTHROW(f.side.drv->run(3));
        CHECK(f.side.drv->step() == 4);
    };
    {
        two_flagged(nullptr);
        const Thrown t = ser_catch([&] { f.side.drv->setup(); });
        REQUIRE(t.thrown);
        MESSAGE("error: " << t.what);
        CHECK(t.numerical());
        CHECK(t.starts("ARCH-33"));
        CHECK(t.has("at step 2"));
        CHECK(ser_unusable(f));
    }
    {
        two_flagged(&st);
        const Thrown t = ser_catch([&] { f.side.drv->restore(st); });
        REQUIRE(t.thrown);
        MESSAGE("error: " << t.what);
        CHECK(t.numerical());
        CHECK(t.starts("ARCH-33"));
        CHECK(t.has("at step 2"));
        CHECK(ser_unusable(f));
    }
}

TEST_CASE("force series: on the local wall density program a lean run equals a run with a consumer that needs the writing flavour") {
    SerFix& f = ser_fix_ext();
    const std::vector<std::uint64_t> times = ser_times(5, 5, 25);
    const auto run_with = [&](bool consumer, std::uint64_t& writing_steps) {
        f.computed();
        if (consumer) {
            sm::Consumer c;
            c.name = "needs_rho";
            c.fields = {"rho"};
            c.start = 0;
            c.every = 1;
            (void)f.side.drv->add_consumer(c);
        }
        const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 3));
        f.side.drv->run(25);
        writing_steps = f.side.drv->finish().writing_steps;
        return f.side.drv->take_force_series(id);
    };
    std::uint64_t w_lean = 0, w_writing = 0;
    const ForceResults lean = run_with(false, w_lean);
    const ForceResults writing = run_with(true, w_writing);
    CHECK(w_lean == 0u);
    CHECK(w_writing > 0u);
    REQUIRE(lean.size() == times.size() * 2u);
    CHECK(ser_same(lean, writing));
    const SerReference ref = ser_reference(f, {two_bodies}, times);
    CHECK(ser_matches(lean, times, ref, 0));
}

TEST_CASE("force series: on the program with boundary.pressure and the local wall density (every 5, flush 4) equal forces() of a second driver") {
    SerFix& f = ser_fix_ext();
    const std::vector<std::uint64_t> times = ser_times(5, 5, 40);
    f.fresh();
    const std::size_t id = f.side.drv->add_force_series(ser_series("f", two_bodies, 0, 5, 4));
    f.side.drv->run(42);
    const ForceResults got = f.side.drv->take_force_series(id);
    const SerReference ref = ser_reference(f, {two_bodies}, times);
    CHECK(ser_matches(got, times, ref, 0));
    std::size_t with_links = 0;
    for (const sm::ForceResult& r : got) with_links += r.links > 0 ? 1u : 0u;
    CHECK(with_links == got.size());
}
