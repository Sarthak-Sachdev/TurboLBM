#pragma once

#include <cstdint>
#include <vector>

#include <doctest/doctest.h>

#include "boundary/pressure_rig.hpp"
#include "restart/restart_rig.hpp"

namespace turbolbm_m18c {

using namespace turbolbm_m18;

constexpr std::uint32_t kSteps = 10;

struct Continuation {
    Trace incoming, payload;
    std::vector<std::uint32_t> outputs;
    sm::RawState end;
};

inline std::vector<float> payload_of(Side& s) { return turbolbm_m09b::floats_of(s.drv->read_field("outlet_u_prev")); }

inline Continuation continue_run(Side& s) {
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

inline void check_equal(const Continuation& a, const Continuation& b) {
    CHECK(trace_diff(a.incoming, b.incoming) == 0);
    CHECK(trace_diff(a.payload, b.payload) == 0);
    CHECK(differing(a.outputs, b.outputs) == 0);
    CHECK(raw_state_diff(a.end, b.end) == 0);
}

}
