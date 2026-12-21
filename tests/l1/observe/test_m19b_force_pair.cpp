#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "force_rig.hpp"

using namespace turbolbm_m19b;

namespace {

sm::ForceBody by_id(std::uint32_t id) {
    sm::ForceBody b;
    b.id = id;
    return b;
}

void run_row(const char* lat, bool local, std::uint32_t seed) {
    INFO("lattice " << lat << ", wall density " << (local ? "local" : "reference"));
    const m13::LatSpec spec = std::string(lat) == "d2q9" ? m13::LatSpec{"d2q9", {18, 16, 1}} : m13::LatSpec{"d3q19", {12, 10, 8}};
    m13::Row row{spec, m13::Coll::trt, md::Elem::f32, md::WallMode::one_step};
    row.moving = true;
    row.local = local;
    row.pressure = true;
    const Geometry g = x2_geometry(spec, seed);
    REQUIRE(g.has_pressure);
    REQUIRE(g.count(m13::Kind::wall) > 0);
    REQUIRE(g.count(m13::Kind::moving_wall) > 0);
    MESSAGE(lat << " " << (local ? "local" : "reference") << ": wall cells " << g.count(m13::Kind::wall) << ", moving " << g.count(m13::Kind::moving_wall) << ", pressure " << g.count(m13::Kind::pressure));

    const auto make = [&](const char* streaming) {
        md::ModelConfig cfg = force_config(row, streaming);
        cfg.params["omega"] = md::ParamValue{{1.0 / 0.7}, false};
        cfg.params["body_force"] = md::ParamValue{{1e-5, -4e-6, 0.0}, false};
        return cfg;
    };
    ForceSide inplace(make("streaming.inplace")), two_array(make("streaming.two_array"));
    inplace.load(g);
    two_array.load(g);
    inplace.drv->setup();
    two_array.drv->setup();

    MirrorOptions opt;
    opt.moving_module = true;
    opt.local = local;
    opt.pressure = true;
    const std::vector<sm::ForceBody> bodies = {by_id(1), by_id(2)};
    std::size_t links[2] = {0, 0}, equal_pairs = 0, mirror_ok = 0, total = 0;
    for (std::uint64_t T = 0; T <= 40; ++T) {
        INFO("T = " << T);
        if (T > 0) {
            inplace.drv->run(1, "lean");
            two_array.drv->run(1, "lean");
        }
        const MirrorInput in = inplace.gather(g);
        const std::vector<sm::ForceResult> a = inplace.drv->forces("f", bodies);
        const std::vector<sm::ForceResult> b = two_array.drv->forces("f", bodies);
        REQUIRE(a.size() == 2);
        REQUIRE(b.size() == 2);
        for (std::size_t j = 0; j < 2; ++j) {
            INFO("body " << j + 1);
            bool eq = a[j].links == b[j].links && a[j].step == b[j].step && a[j].s_torque == b[j].s_torque && a[j].R == b[j].R;
            for (std::size_t k = 0; k < 12; ++k) eq = eq && a[j].raw[k] == b[j].raw[k];
            for (std::size_t k = 0; k < 3; ++k) eq = eq && a[j].force[k] == b[j].force[k] && a[j].torque[k] == b[j].torque[k] && a[j].force_rel[k] == b[j].force_rel[k] && a[j].torque_rel[k] == b[j].torque_rel[k];
            CHECK(eq);
            equal_pairs += eq ? 1u : 0u;
            const Check ca = check_body(a[j], in, g, bodies[j], opt, T);
            const Check cb = check_body(b[j], in, g, bodies[j], opt, T);
            CHECK(ca.equal);
            CHECK(cb.equal);
            mirror_ok += (ca.equal && cb.equal) ? 1u : 0u;
            ++total;
            links[j] = static_cast<std::size_t>(a[j].links);
            if (T == 0 || T == 40) MESSAGE("T = " << T << ", body " << j + 1 << ": " << a[j].links << " links");
        }
    }
    CHECK(equal_pairs == total);
    CHECK(mirror_ok == total);
    CHECK(links[0] > 0);
    CHECK(links[1] > 0);
}

}

TEST_CASE("L2 in-place equals two-array (x2_02 single block)") {
    run_row("d2q9", false, 20261118u);
    run_row("d2q9", true, 20261118u);
    run_row("d3q19", true, 20261118u);
}
