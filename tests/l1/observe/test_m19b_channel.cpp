#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "../modules_core/m08_output.hpp"
#include "force_rig.hpp"

using namespace turbolbm_m19b;

namespace {

constexpr double kTau = 0.8;
constexpr std::uint32_t kNx = 3, kNy = 18;

Geometry channel_geometry(bool couette) {
    const m13::LatSpec lat{"d2q9", {kNx, kNy, 1}};
    Geometry g;
    g.hs = m17c::blank_state(lat, 1.0f);
    g.body.assign(g.cells(), 0u);
    g.user.assign(g.cells(), 0u);
    for (std::uint32_t x = 0; x < kNx; ++x) {
        set_cell(g, g.index(x, 0), m13::Kind::wall, 0u, 1u);
        if (couette) set_cell(g, g.index(x, kNy - 1), m13::Kind::moving_wall, 0u, 2u, {0.01f, 0.0f, 0.0f});
        else set_cell(g, g.index(x, kNy - 1), m13::Kind::wall, 0u, 1u);
    }
    return g;
}

}

TEST_CASE("channel and Couette") {
    const std::filesystem::path dir = turbolbm_m08::output_dir("m19_force_channel");
    const std::array<double, 3> R = {1.0, 8.5, 0.0};
    const m13::LatSpec lat{"d2q9", {kNx, kNy, 1}};

    {
        const double g_x = 1e-6;
        m13::Row row{lat, m13::Coll::srt, md::Elem::f32, md::WallMode::one_step};
        md::ModelConfig cfg = m13::config_of(row, "streaming.inplace");
        cfg.params["omega"] = md::ParamValue{{1.0 / kTau}, false};
        cfg.params["body_force"] = md::ParamValue{{g_x, 0.0, 0.0}, false};
        cfg.modules.push_back("observe.force");
        const Geometry g = channel_geometry(false);
        ForceSide side(std::move(cfg));
        side.load(g, false);
        side.drv->setup();
        sm::ForceBody walls;
        walls.user = 1;
        walls.R = R;
        const std::vector<sm::ForceBody> one = {walls};
        const double reference = g_x * 3.0 * 16.0;
        turbolbm_m09b::Csv17 csv({"T", "F_x", "reference", "ratio_minus_1"});
        double at_8000 = 0.0;
        for (std::uint64_t T = 0; T <= 8000; T += 200) {
            if (T > 0) side.drv->run(200, "lean");
            const std::vector<sm::ForceResult> r = side.drv->forces("f", one);
            REQUIRE(r.size() == 1);
            const double ratio = r[0].force[0] / reference - 1.0;
            csv.row({static_cast<double>(T), r[0].force[0], reference, ratio});
            if (T == 8000) at_8000 = ratio;
        }
        csv.write(dir / "channel.csv");
        MESSAGE("channel: F_x / (g N_fluid) - 1 at T = 8000: " << at_8000 << " (designer FP32 -1.31e-5)");
        CHECK(std::fabs(at_8000) <= 5e-5);
    }

    {
        m13::Row row{lat, m13::Coll::srt, md::Elem::f32, md::WallMode::one_step};
        row.moving = true;
        md::ModelConfig cfg = m17c::without_force(m13::config_of(row, "streaming.inplace"));
        cfg.params["omega"] = md::ParamValue{{1.0 / kTau}, false};
        cfg.modules.push_back("observe.force");
        const Geometry g = channel_geometry(true);
        ForceSide side(std::move(cfg));
        side.load(g, false);
        side.drv->setup();
        sm::ForceBody bottom, lid;
        bottom.user = 1;
        bottom.R = R;
        lid.user = 2;
        lid.R = R;
        const std::vector<sm::ForceBody> bodies = {bottom, lid};
        const double mu = (kTau - 0.5) / 3.0, U = 0.01, H = 16.0;
        const double shear = mu * U / H;
        turbolbm_m09b::Csv17 csv({"T", "F_lid", "ref_lid", "F_bottom", "ref_bottom", "weight_lid", "ref_weight"});
        double rel_lid = 0.0, rel_bottom = 0.0, weight = 0.0;
        for (std::uint64_t T = 0; T <= 20000; T += 200) {
            if (T > 0) side.drv->run(200, "lean");
            const std::vector<sm::ForceResult> r = side.drv->forces("f", bodies);
            REQUIRE(r.size() == 2);
            const double f_bottom = r[0].force[0] / 3.0, f_lid = r[1].force[0] / 3.0;
            const double w_lid = (r[1].force[1] - r[1].force_rel[1]) / 3.0;
            csv.row({static_cast<double>(T), f_lid, -shear, f_bottom, shear, w_lid, 1.0 / 3.0});
            if (T == 20000) {
                rel_lid = f_lid / (-shear) - 1.0;
                rel_bottom = f_bottom / shear - 1.0;
                weight = w_lid;
            }
        }
        csv.write(dir / "couette.csv");
        MESSAGE("Couette at T = 20000: lid " << rel_lid << " (designer FP32 +6.0e-5), bottom " << rel_bottom << " (designer FP32 -3.6e-5), weight part of the lid " << weight << " (1/3)");
        CHECK(std::fabs(rel_lid) <= 2e-4);
        CHECK(std::fabs(rel_bottom) <= 2e-4);
        CHECK(std::fabs(weight - 1.0 / 3.0) <= 1e-6);
    }
}
