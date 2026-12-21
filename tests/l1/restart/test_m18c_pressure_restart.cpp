#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "boundary/pressure_rig.hpp"
#include "restart/restart_rig.hpp"

using namespace turbolbm_m18;

namespace {

constexpr std::uint32_t kSteps = 10;

struct Continuation {
    Trace incoming, payload;
    std::vector<std::uint32_t> outputs;
    sm::RawState end;
};

std::vector<float> payload_of(Side& s) { return turbolbm_m09b::floats_of(s.drv->read_field("outlet_u_prev")); }

Continuation continue_run(Side& s) {
    Continuation c;
    c.incoming.push_back(s.drv->incoming("f"));
    c.payload.push_back(payload_of(s));
    for (std::uint32_t i = 0; i < kSteps; ++i) {
        s.drv->run(1, "lean");
        c.incoming.push_back(s.drv->incoming("f"));
        c.payload.push_back(payload_of(s));
    }
    s.drv->run(1, "writing");
    c.outputs = output_bits(*s.drv, false);
    c.payload.push_back(payload_of(s));
    c.end = s.drv->raw_state();
    return c;
}

void check_equal(const Continuation& a, const Continuation& b) {
    CHECK(trace_diff(a.incoming, b.incoming) == 0);
    CHECK(trace_diff(a.payload, b.payload) == 0);
    CHECK(differing(a.outputs, b.outputs) == 0);
    CHECK(raw_state_diff(a.end, b.end) == 0);
}

struct Shape {
    const char* lat;
    std::uint64_t t0;
};

}

TEST_CASE("restart with the pressure boundary: D2Q9 and D3Q19 f32 one_step, outlet_u_prev bit-equal after every step, rewind, negative control") {
    for (const Shape& sh : {Shape{"d2q9", 5}, Shape{"d3q19", 6}}) {
        const turbolbm_m13b::LatSpec& lat = turbolbm_m13b::lat_spec(sh.lat);
        Case c;
        c.row = turbolbm_m17d::pressure_row(lat, false, false, false);
        c.module = kInplace;
        INFO("case: " << c.name() << ", t0 = " << sh.t0);
        turbolbm_m13b::HostState hs = turbolbm_m13b::make_state(lat, turbolbm_m13b::Fractions{0.15, 0.0, 0.05, 0.0, false});
        turbolbm_m17d::pressure_densities(hs);
        const std::vector<std::uint64_t> list = turbolbm_m17d::outlet_list(hs);
        const std::size_t entries = list.size();
        REQUIRE(entries > 0);

        const std::unique_ptr<Side> a = make_side(c);
        a->load(hs);
        a->drv->setup();
        a->drv->run(sh.t0, "lean");
        const sm::RawState s = a->drv->raw_state();
        REQUIRE(s.step == sh.t0);
        const std::vector<std::byte>* stored = field_of(s, "outlet_u_prev");
        REQUIRE(stored != nullptr);
        CHECK(stored->size() == 3u * entries * sizeof(float));
        const std::vector<float> at_t0 = payload_of(*a);
        CHECK(differing(at_t0, turbolbm_m17d::initial_payload(hs, list)) > 0);
        const Continuation ca = continue_run(*a);

        {
            const std::unique_ptr<Side> b = make_side(c);
            b->drv->restore(s);
            CHECK(b->drv->step() == s.step);
            CHECK(raw_state_diff(s, b->drv->raw_state()) == 0);
            CHECK(differing(payload_of(*b), at_t0) == 0);
            check_equal(ca, continue_run(*b));
        }
        {
            a->drv->restore(s);
            CHECK(a->drv->step() == s.step);
            CHECK(differing(payload_of(*a), at_t0) == 0);
            check_equal(ca, continue_run(*a));
        }
        {
            const std::unique_ptr<Side> d = make_side(c);
            d->drv->restore(s);
            d->drv->write_field("outlet_u_prev", turbolbm_m09b::bytes_of(turbolbm_m17d::initial_payload(hs, list)));
            const Continuation cd = continue_run(*d);
            const std::size_t diff = trace_diff_count(ca.incoming, cd.incoming) + trace_diff_count(ca.payload, cd.payload);
            MESSAGE(c.name() << ", t0 = " << sh.t0 << ": payload at its initial value, " << diff << " incoming and payload values differ over " << kSteps << " steps");
            CHECK(diff > 0);
        }
        {
            const sm::RawState before = a->drv->raw_state();
            for (const int delta : {-1, +1}) {
                sm::RawState bad = s;
                std::vector<std::byte>* p = field_of(bad, "outlet_u_prev");
                REQUIRE(p != nullptr);
                if (delta < 0) p->pop_back();
                else p->push_back(std::byte{0});
                bool thrown = false;
                try {
                    a->drv->restore(bad);
                } catch (const turbolbm::Error& e) {
                    thrown = true;
                    CHECK((e.kind() == turbolbm::ErrorKind::InvalidArgument));
                }
                CHECK(thrown);
            }
            CHECK(raw_state_diff(before, a->drv->raw_state()) == 0);
        }
    }
}
