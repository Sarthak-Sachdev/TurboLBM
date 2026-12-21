#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "restart/restart_rig.hpp"

using namespace turbolbm_m18;

namespace {

constexpr std::uint32_t kSteps = 10;

std::vector<Case> cases_of_test8() {
    std::vector<Case> out;
    for (const md::WallMode mode : {md::WallMode::one_step, md::WallMode::implicit}) {
        const std::vector<Row> rows = {Row{lat_spec("d2q9"), Coll::srt, md::Elem::f32, mode}, Row{lat_spec("d3q19"), Coll::srt, md::Elem::f32, mode},
                                       Row{lat_spec("d3q19"), Coll::srt, md::Elem::f16s, mode}};
        for (const Row& r : rows)
            for (const char* module : {kInplace, kTwoArray}) {
                Case c;
                c.row = r;
                c.module = module;
                out.push_back(c);
            }
    }
    return out;
}

}

TEST_CASE("phase after restore: S.step = 6 with the parity of t0 = 5 continues the run of t0 = 5; the parity recomputed from 6 differs") {
    for (const Case& c : cases_of_test8()) {
        INFO("case: " << c.name());
        const HostState hs = make_state(c.row.lat);
        const std::unique_ptr<Side> a = make_side(c);
        a->load(hs);
        a->drv->setup();
        a->drv->run(5, "lean");
        const sm::RawState s5 = a->drv->raw_state();
        REQUIRE(s5.step == 5);
        Trace ta, oa;
        ta.push_back(a->drv->incoming("f"));
        oa.push_back(a->drv->outgoing("f"));
        for (std::uint32_t i = 0; i < kSteps; ++i) {
            a->drv->run(1, "lean");
            ta.push_back(a->drv->incoming("f"));
            oa.push_back(a->drv->outgoing("f"));
        }
        a->drv->run(1, "writing");
        const std::vector<std::uint32_t> out_a = output_bits(*a->drv, false);

        {
            sm::RawState s6 = s5;
            s6.step = 6;
            const std::unique_ptr<Side> b = make_side(c);
            b->drv->restore(s6);
            CHECK(b->drv->step() == 6);
            Trace tb, ob;
            tb.push_back(b->drv->incoming("f"));
            ob.push_back(b->drv->outgoing("f"));
            for (std::uint32_t i = 0; i < kSteps; ++i) {
                b->drv->run(1, "lean");
                CHECK(b->drv->step() == 7u + i);
                tb.push_back(b->drv->incoming("f"));
                ob.push_back(b->drv->outgoing("f"));
            }
            CHECK(trace_diff(ta, tb) == 0);
            CHECK(trace_diff(oa, ob) == 0);
            b->drv->run(1, "writing");
            CHECK(differing(out_a, output_bits(*b->drv, false)) == 0);
        }
        {
            sm::RawState s6 = s5;
            s6.step = 6;
            for (auto& p : s6.parity) p.second = static_cast<std::uint8_t>(6u & 1u);
            REQUIRE(parity_of(s5) == 1);
            const std::unique_ptr<Side> b = make_side(c);
            b->drv->restore(s6);
            CHECK(b->drv->step() == 6);
            Trace tb;
            tb.push_back(b->drv->incoming("f"));
            for (std::uint32_t i = 0; i < kSteps; ++i) {
                b->drv->run(1, "lean");
                tb.push_back(b->drv->incoming("f"));
            }
            const std::size_t d = trace_diff_count(ta, tb);
            MESSAGE(c.name() << ": parity recomputed from step 6, " << d << " incoming values differ within " << kSteps << " steps");
            CHECK(d > 0);
        }
    }
}
