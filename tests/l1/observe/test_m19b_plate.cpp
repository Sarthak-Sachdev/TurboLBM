#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "force_rig.hpp"

using namespace turbolbm_m19b;

namespace {

Geometry plate_geometry(const m13::LatSpec& lat, const std::array<float, 2>& v) {
    Geometry g;
    g.hs = m17c::blank_state(lat, 1.0f);
    g.body.assign(g.cells(), 0u);
    g.user.assign(g.cells(), 0u);
    const std::size_t N = g.cells();
    for (std::size_t n = 0; n < N; ++n) {
        g.hs.u[0 * N + n] = v[0];
        g.hs.u[1 * N + n] = v[1];
    }
    for (std::uint32_t x = 4; x <= 11; ++x) set_cell(g, g.index(x, 8), m13::Kind::moving_wall, 0u, 1u, {v[0], v[1], 0.0f});
    for (std::uint32_t x = 3; x <= 12; ++x) set_cell(g, g.index(x, 9), m13::Kind::wall, 0u, 0u);
    return g;
}

}

TEST_CASE("Galilean invariance on a plate") {
    const m13::LatSpec lat{"d2q9", {16, 16, 1}};
    m13::Row row{lat, m13::Coll::srt, md::Elem::f32, md::WallMode::one_step};
    row.moving = true;
    md::ModelConfig cfg = m17c::without_force(m13::config_of(row, "streaming.inplace"));
    cfg.modules.push_back("observe.force");
    ForceSide side(std::move(cfg));

    sm::ForceBody plate;
    plate.user = 1;
    plate.R = std::array<double, 3>{7.5, 8.0, 0.0};
    const std::vector<sm::ForceBody> bodies = {plate};
    MirrorOptions opt;
    opt.moving_module = true;

    for (const std::array<float, 2>& v : {std::array<float, 2>{0.0f, 0.1f}, std::array<float, 2>{0.1f, 0.03f}}) {
        INFO("v = (" << v[0] << ", " << v[1] << ")");
        const Geometry g = plate_geometry(lat, v);
        side.new_driver();
        side.load(g, false);
        side.drv->setup();
        REQUIRE(side.drv->step() == 0);
        const MirrorInput in = side.gather(g);
        const std::vector<sm::ForceResult> res = side.drv->forces("f", bodies);
        REQUIRE(res.size() == 1);
        const sm::ForceResult& r = res[0];
        MESSAGE("links " << r.links << ", F = (" << r.force[0] << ", " << r.force[1] << ", " << r.force[2] << "), T_z = " << r.torque[2]);
        CHECK(r.links == 26);
        CHECK(std::fabs(r.force[1] - 8.0 / 3.0) <= 2e-6);
        CHECK(std::fabs(r.force[0]) <= 1e-6);
        CHECK(r.step == 0);

        const Check c = check_body(r, in, g, plate, opt, 0);
        CHECK(c.equal);
        MirrorOptions conv = opt;
        conv.ctl_conventional = true;
        const std::array<float, 3> Rf = {7.5f, 8.0f, 0.0f};
        const MirrorResult wc = mirror_force(in, plate, Rf, c.s_t, conv);
        turbolbm::Fixed128 fx = wc.raw[0], fy = wc.raw[1];
        fx += wc.raw[6];
        fy += wc.raw[7];
        const double conv_x = fx.to_double(60), conv_y = fy.to_double(60);
        MESSAGE("conventional form: F = (" << conv_x << ", " << conv_y << ")");
        CHECK((std::fabs(conv_y - 8.0 / 3.0) > 2e-6 || std::fabs(conv_x) > 1e-6));
        if (v[0] == 0.0f) CHECK(std::fabs(conv_y - 8.0 / 3.0) > 0.05);
        else CHECK(std::fabs(conv_x) > 0.02);
    }
}
