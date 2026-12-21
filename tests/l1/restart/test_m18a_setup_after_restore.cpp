#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "restart/restart_rig.hpp"

using namespace turbolbm_m18;

TEST_CASE("setup after restore: a state of step 6 with phase 1, initial fields uploaded again, setup(): equal to a fresh driver for 10 steps") {
    for (const char* lat : {"d2q9", "d3q19"})
        for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
            Case c;
            c.row = Row{lat_spec(lat), Coll::srt, md::Elem::f32, mode};
            c.module = kInplace;
            INFO("case: " << c.name());
            const HostState hs = make_state(c.row.lat);

            sm::RawState s6;
            {
                const std::unique_ptr<Side> a = make_side(c);
                a->load(hs);
                a->drv->setup();
                a->drv->run(5, "lean");
                s6 = a->drv->raw_state();
                s6.step = 6;
            }

            const std::unique_ptr<Side> fresh = make_side(c);
            fresh->load(hs);
            fresh->drv->setup();
            const Trace expect = trace_incoming(*fresh->drv, 10);

            const std::unique_ptr<Side> r = make_side(c);
            r->drv->restore(s6);
            CHECK(r->drv->step() == 6);
            r->load(hs);
            r->drv->setup();
            CHECK(r->drv->step() == 0);
            const Trace got = trace_incoming(*r->drv, 10);
            CHECK(trace_diff(expect, got) == 0);
        }
}
