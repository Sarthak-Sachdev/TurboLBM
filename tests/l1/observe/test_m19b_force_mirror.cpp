#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "force_rig.hpp"

using namespace turbolbm_m19b;

namespace {

struct RowSpec {
    const char* lat;
    const char* streaming;
    md::Elem storage;
    md::WallMode mode;
    bool moving, local, pressure;
};

sm::ForceBody by_id(std::uint32_t id) {
    sm::ForceBody b;
    b.id = id;
    return b;
}
sm::ForceBody by_user(std::uint32_t user, std::array<double, 3> R) {
    sm::ForceBody b;
    b.user = user;
    b.R = R;
    return b;
}

std::string label_of(const RowSpec& r) {
    return std::string(r.lat) + " " + r.streaming + " " + m13::storage_name(r.storage) + (r.mode == md::WallMode::one_step ? " one_step" : " implicit") + (r.moving ? (r.local ? " local" : " reference") : " no moving_wall module") + (r.pressure ? " pressure" : " no pressure");
}

void run_row(const RowSpec& spec) {
    INFO("row: " << label_of(spec));
    m13::Row row{m13::lat_spec(spec.lat), m13::Coll::trt, spec.storage, spec.mode};
    row.moving = spec.moving;
    row.local = spec.local;
    row.pressure = spec.pressure;
    const Geometry g = box_geometry(row.lat, spec.pressure);
    const bool d3 = g.hs.L->dim == 3;
    MESSAGE("cells: walls " << g.count(m13::Kind::wall) << ", moving " << g.count(m13::Kind::moving_wall) << ", pressure " << g.count(m13::Kind::pressure));
    REQUIRE(g.count(m13::Kind::wall) > 0);
    REQUIRE(g.count(m13::Kind::moving_wall) > 0);
    if (spec.pressure) REQUIRE(g.count(m13::Kind::pressure) > 0);

    ForceSide side(force_config(row, spec.streaming));
    side.load(g);
    side.drv->setup();

    MirrorOptions opt;
    opt.moving_module = spec.moving;
    opt.local = spec.local;
    opt.pressure = spec.pressure;
    const std::array<std::uint32_t, 3> box = row.lat.box;
    const std::array<double, 3> centre = {(box[0] - 1) / 2.0, (box[1] - 1) / 2.0, d3 ? (box[2] - 1) / 2.0 : 0.0};
    const std::vector<sm::ForceBody> bodies = {by_id(1), by_id(2), by_user(1, centre)};

    std::size_t ctl_prev = 0, ctl_conv = 0, ctl_rw = 0, ctl_outlet = 0, links_total[3] = {0, 0, 0};
    std::vector<float> prev_out, prev_outlet;
    for (std::uint64_t T = 0; T <= 6; ++T) {
        INFO("T = " << T);
        if (T > 0) side.drv->run(1, "lean");
        REQUIRE(side.drv->step() == T);
        const MirrorInput in = side.gather(g);
        const std::vector<sm::ForceResult> res = side.drv->forces("f", bodies);
        REQUIRE(res.size() == bodies.size());
        for (std::size_t j = 0; j < bodies.size(); ++j) {
            INFO("body " << j);
            const Check c = check_body(res[j], in, g, bodies[j], opt, T);
            CHECK(c.equal);
            if (!c.equal) {
                for (std::size_t k = 0; k < 12; ++k)
                    if (!(res[j].raw[k] == c.want.raw[k])) {
                        MESSAGE("component " << k << " differs (links: device " << res[j].links << ", mirror " << c.want.links << ")");
                        break;
                    }
            }
            CHECK(res[j].links > 0);
            links_total[j] += static_cast<std::size_t>(res[j].links);

            if (T >= 1) {
                MirrorInput old = in;
                old.outgoing = prev_out;
                ctl_prev += same(res[j], mirror_force(old, bodies[j], res[j].R, c.s_t, opt)) ? 0u : 1u;
            }
            if (spec.moving) {
                MirrorOptions o = opt;
                o.ctl_conventional = true;
                ctl_conv += same(res[j], mirror_force(in, bodies[j], res[j].R, c.s_t, o)) ? 0u : 1u;
            }
            if (spec.local) {
                MirrorOptions o = opt;
                o.ctl_rw_one = true;
                ctl_rw += same(res[j], mirror_force(in, bodies[j], res[j].R, c.s_t, o)) ? 0u : 1u;
                if (spec.pressure && T >= 1) {
                    MirrorInput older = in;
                    older.outlet = prev_outlet;
                    ctl_outlet += same(res[j], mirror_force(older, bodies[j], res[j].R, c.s_t, opt)) ? 0u : 1u;
                }
            }
        }
        {
            const std::optional<std::array<double, 3>> cen = centroid_of(g.hs, g.body, 1u);
            REQUIRE(cen.has_value());
            CHECK(res[0].R == (std::array<float, 3>{static_cast<float>((*cen)[0]), static_cast<float>((*cen)[1]), static_cast<float>((*cen)[2])}));
            CHECK(res[2].R == (std::array<float, 3>{static_cast<float>(centre[0]), static_cast<float>(centre[1]), static_cast<float>(centre[2])}));
        }
        prev_out = in.outgoing;
        prev_outlet = in.outlet;
    }
    MESSAGE("links over T = 0 .. 6: body 1 " << links_total[0] << ", body 2 " << links_total[1] << ", body 3 (user u1) " << links_total[2] << "; controls differing (of 21 body evaluations): previous populations " << ctl_prev << ", conventional " << ctl_conv << ", rw = 1 " << ctl_rw
                                              << ", outlet_u_prev of T - 1 " << ctl_outlet);
    CHECK(ctl_prev > 0);
    if (spec.moving) CHECK(ctl_conv > 0);
    if (spec.local) CHECK(ctl_rw > 0);
    if (spec.local && spec.pressure) CHECK(ctl_outlet > 0);
}

}

TEST_CASE("force pass against the host mirror") {
    using S = md::WallMode;
    const md::Elem f32 = md::Elem::f32;
    const std::vector<RowSpec> rows = {
        {"d2q9", "streaming.inplace", f32, S::one_step, true, false, true},     {"d2q9", "streaming.inplace", f32, S::one_step, true, true, true},
        {"d2q9", "streaming.two_array", f32, S::one_step, true, false, true},   {"d2q9", "streaming.two_array", f32, S::one_step, true, true, true},
        {"d3q19", "streaming.inplace", f32, S::one_step, true, false, true},    {"d3q19", "streaming.inplace", f32, S::one_step, true, true, true},
        {"d3q19", "streaming.two_array", f32, S::one_step, true, false, true},  {"d3q19", "streaming.two_array", f32, S::one_step, true, true, true},
        {"d3q19", "streaming.inplace", f32, S::implicit, true, false, false},
        {"d3q19", "streaming.inplace", md::Elem::f16s, S::one_step, true, true, true},
        {"d3q15", "streaming.inplace", f32, S::one_step, true, true, true},
        {"d3q27", "streaming.two_array", f32, S::one_step, true, false, true},
        {"d2q9", "streaming.inplace", f32, S::one_step, false, false, true},
    };
    for (const RowSpec& r : rows) run_row(r);
}
