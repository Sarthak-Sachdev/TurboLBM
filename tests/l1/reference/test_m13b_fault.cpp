#include <doctest/doctest.h>

#include <string>

#include "reference/pair_rig.hpp"

using namespace turbolbm_m13b;

TEST_CASE("negative control without second generation: exactly L elements of incoming differ at t = 0, at least one at t = 100, D2Q9 and D3Q19 implicit f32 SRT") {
    for (const char* name : {"d2q9", "d3q19"}) {
        const LatSpec& lat = lat_spec(name);
        const Row row{lat, Coll::srt, md::Elem::f32, md::WallMode::implicit};
        const HostState hs = make_state(lat);
        const std::size_t L = wall_link_count(hs);
        REQUIRE(L > 0);
        MESSAGE(std::string(name) << ": L = " << L);
        for (const bool fault_in_production : {true, false}) {
            INFO("lattice " << std::string(name) << ", the fault is in the " << std::string(fault_in_production ? "production" : "reference") << ", L = " << L);
            Pair p(row, hs, fault_in_production ? md::InitFault::no_second_generation : md::InitFault::none,
                   fault_in_production ? md::InitFault::none : md::InitFault::no_second_generation);
            p.setup();
            CHECK(p.incoming_diff() == L);
            p.run_to(100);
            CHECK(p.incoming_diff() >= 1);
        }
        Pair good(row, hs);
        good.setup();
        CHECK(good.incoming_diff() == 0);
    }
}
