#include <doctest/doctest.h>

#include <string>

#include "reference/pair_rig.hpp"

using namespace turbolbm_m13b;

TEST_CASE("no wall: both wall modes equal the reference, D2Q9 and D3Q19 f32 SRT, incoming at t = 0, 1, 2, 3, 100") {
    for (const char* name : {"d2q9", "d3q19"}) {
        const LatSpec& lat = lat_spec(name);
        INFO("lattice " << std::string(name));
        const HostState hs = make_state(lat, Fractions{0.0, 0.0, 0.0});
        std::size_t wall_like = 0;
        for (std::uint64_t n = 0; n < hs.n_cells; ++n) wall_like += hs.wall_like(n) ? 1u : 0u;
        REQUIRE(wall_like == 0);

        Side one_step(config_of(Row{lat, Coll::srt, md::Elem::f32, md::WallMode::one_step}, "streaming.inplace"));
        Side implicit(config_of(Row{lat, Coll::srt, md::Elem::f32, md::WallMode::implicit}, "streaming.inplace"));
        Side ref(config_of(Row{lat, Coll::srt, md::Elem::f32, md::WallMode::one_step}, "streaming.two_array"));
        for (Side* s : {&one_step, &implicit, &ref}) {
            s->load(hs);
            s->drv->setup();
        }
        std::uint64_t t = 0;
        for (const std::uint64_t target : {0u, 1u, 2u, 3u, 100u}) {
            INFO("t = " << target);
            if (target > t) {
                for (Side* s : {&one_step, &implicit, &ref}) s->drv->run(target - t, "lean");
                t = target;
            }
            const std::vector<float> r = ref.drv->incoming("f");
            CHECK(differing(one_step.drv->incoming("f"), r) == 0);
            CHECK(differing(implicit.drv->incoming("f"), r) == 0);
        }
    }
}
