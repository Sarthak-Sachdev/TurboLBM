#include <doctest/doctest.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "restart/restart_rig.hpp"
#include "sim_core/m12b_rig.hpp"

using namespace turbolbm_m18;

namespace {

struct Sample {
    std::uint64_t t = 0;
    std::vector<std::uint32_t> bits;
};
using Samples = std::vector<Sample>;

std::vector<std::uint64_t> times_of(const Samples& s) {
    std::vector<std::uint64_t> t;
    for (const Sample& x : s) t.push_back(x.t);
    return t;
}

std::size_t samples_diff(const Samples& a, const Samples& b) {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        INFO("sample " << i << " at t = " << a[i].t);
        d += a[i].t != b[i].t ? 1u : 0u;
        d += differing(a[i].bits, b[i].bits);
    }
    return d;
}

}

TEST_CASE("rewind with a consumer registered: samples after the restore repeat bit for bit, a sample due at the restore time is served again") {
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const md::ModelConfig cfg = turbolbm_m12b::config16();
    for (const std::uint64_t t0 : {5u, 6u}) {
        INFO("restore time t0 = " << t0);
        sm::BuiltModel built = sm::build_model(be::test_device(), reg, cfg);
        sm::DriverOptions opt;
        opt.event_stride = 1;
        opt.max_ahead = 2;
        sm::Driver drv(be::test_device(), built, turbolbm_m12b::computed_schedule(reg, built), opt);
        turbolbm_m09b::load_state(drv, built, turbolbm_m12b::random_walled_16(built));

        Samples log;
        sm::Consumer cons;
        cons.name = "probe";
        cons.fields = {"rho", "u"};
        cons.start = 0;
        cons.every = 3;
        cons.on_sample = [&log](sm::Driver& d, std::uint64_t t) {
            Sample s;
            s.t = t;
            for (const char* name : {"rho", "u"}) {
                const std::vector<std::uint32_t> b = bits_of(turbolbm_m09b::floats_of(d.read(name)));
                s.bits.insert(s.bits.end(), b.begin(), b.end());
            }
            log.push_back(std::move(s));
        };
        drv.add_consumer(cons);
        drv.setup();

        drv.run(t0);
        const sm::RawState state = drv.raw_state();
        REQUIRE(state.step == t0);
        const Samples pre = log;
        log.clear();

        drv.run(10);
        const Samples first = log;
        const sm::RawState end_first = drv.raw_state();
        REQUIRE(drv.step() == t0 + 10);
        CHECK(!first.empty());

        log.clear();
        drv.restore(state);
        CHECK(drv.step() == t0);
        drv.run(10);
        const Samples second = log;
        CHECK(drv.step() == t0 + 10);

        Samples expect = first;
        if (t0 % 3 == 0) {
            REQUIRE(!pre.empty());
            REQUIRE(pre.back().t == t0);
            expect.insert(expect.begin(), pre.back());
        }
        CHECK(times_of(second) == times_of(expect));
        CHECK(samples_diff(second, expect) == 0);
        CHECK(raw_state_diff(end_first, drv.raw_state()) == 0);
        REQUIRE(!second.empty());
        CHECK(second.back().t == first.back().t);
    }
}
