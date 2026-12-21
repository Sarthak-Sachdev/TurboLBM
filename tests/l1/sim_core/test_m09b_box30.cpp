#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "../../common/npz.hpp"
#include "sim_rig.hpp"

using namespace turbolbm_m09b;

namespace {

constexpr std::uint32_t kNx = 8, kNy = 6, kNz = 4, kN = kNx * kNy * kNz;

std::size_t ref_index(std::uint32_t k, std::uint32_t x, std::uint32_t y, std::uint32_t z) { return (((static_cast<std::size_t>(k) * kNx + x) * kNy + y) * kNz) + z; }
std::size_t ref3(std::uint32_t x, std::uint32_t y, std::uint32_t z) { return (static_cast<std::size_t>(x) * kNy + y) * kNz + z; }
std::uint32_t dev3(std::uint32_t x, std::uint32_t y, std::uint32_t z) { return x + kNx * (y + kNy * z); }

}

TEST_CASE("box30 through the driver: incoming at t = 0 and 30, the writing step 30 and the step counter against the reference LBM") {
    const turbolbm::test::Npz box(std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/m0_8/box_walls.npz");
    const std::vector<std::uint8_t> wall = box.at("wall").as<std::uint8_t>();
    const std::vector<float> rho0 = box.at("rho0").as<float>(), uprep = box.at("uprep").as<float>();
    const std::vector<float> omega = box.at("omega").as<float>(), force = box.at("force").as<float>();
    const std::vector<float> in0 = box.at("in_t0").as<float>(), in1 = box.at("in_t1").as<float>(), in30 = box.at("in_t30").as<float>();
    const std::vector<float> rho30 = box.at("rho_t30").as<float>(), u30 = box.at("u_t30").as<float>();
    REQUIRE(wall.size() == kN);
    REQUIRE(in0.size() == 19u * kN);
    REQUIRE(in1.size() == 19u * kN);
    REQUIRE(in30.size() == 19u * kN);
    REQUIRE(omega.size() == 1);
    REQUIRE(force.size() == 3);

    be::Device& dev = be::test_device();
    md::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    md::ModelConfig cfg = core_config({kNx, kNy, kNz}, md::Elem::f32, md::WallMode::one_step, md::F16sVariant::software, true);
    cfg.params["omega"] = md::ParamValue{{static_cast<double>(omega[0])}, false};
    cfg.params["body_force"] = md::ParamValue{{static_cast<double>(force[0]), static_cast<double>(force[1]), static_cast<double>(force[2])}, false};
    sm::BuiltModel built = sm::build_model(dev, reg, cfg);
    sm::Schedule sch = sm::prototype_schedule(built.source, built.active, built.config);
    sch.setup.erase(std::remove_if(sch.setup.begin(), sch.setup.end(), [](const sm::ScheduledPass& p) { return p.name == "prepare"; }), sch.setup.end());
    sm::Driver drv(dev, built, std::move(sch));

    State s(kN);
    std::vector<bool> is_wall(kN, false);
    const std::uint32_t wall_word = wall_code(built);
    for (std::uint32_t x = 0; x < kNx; ++x)
        for (std::uint32_t y = 0; y < kNy; ++y)
            for (std::uint32_t z = 0; z < kNz; ++z) {
                const std::uint32_t n = dev3(x, y, z);
                is_wall[n] = wall[ref3(x, y, z)] != 0;
                s.celltype[n] = is_wall[n] ? wall_word : 0u;
                s.rho[n] = rho0[ref3(x, y, z)];
                for (std::uint32_t a = 0; a < 3; ++a) s.u[a * kN + n] = uprep[a * kN + ref3(x, y, z)];
            }
    load_state(drv, built, s);

    const auto compare_pops = [&](const std::vector<float>& g, const std::vector<float>& in, bool exact, double& max_err) {
        REQUIRE(g.size() == 19u * kN);
        std::size_t differing = 0;
        max_err = 0.0;
        for (std::uint32_t k = 0; k < 19; ++k)
            for (std::uint32_t x = 0; x < kNx; ++x)
                for (std::uint32_t y = 0; y < kNy; ++y)
                    for (std::uint32_t z = 0; z < kNz; ++z) {
                        const std::uint32_t n = dev3(x, y, z);
                        const float d = g[static_cast<std::size_t>(k) * kN + n];
                        if (is_wall[n]) {
                            differing += bits_of(d) == 0u || bits_of(d) == 0x80000000u ? 0u : 1u;
                            continue;
                        }
                        const float r = in[ref_index(k, x, y, z)];
                        max_err = std::max(max_err, static_cast<double>(std::fabs(d - r)));
                        differing += exact ? (bits_of(d) != bits_of(r) ? 1u : 0u) : (std::fabs(d - r) <= 1e-6f ? 0u : 1u);
                    }
        return differing;
    };

    double e0 = 0, e1 = 0, e30 = 0;
    drv.setup();
    CHECK(drv.step() == 0);
    CHECK(compare_pops(drv.incoming("f"), in0, true, e0) == 0);

    {
        double apart = 0.0;
        for (std::uint32_t k = 0; k < 19; ++k)
            for (std::uint32_t x = 0; x < kNx; ++x)
                for (std::uint32_t y = 0; y < kNy; ++y)
                    for (std::uint32_t z = 0; z < kNz; ++z)
                        if (!is_wall[dev3(x, y, z)]) apart = std::max(apart, static_cast<double>(std::fabs(in0[ref_index(k, x, y, z)] - in1[ref_index(k, x, y, z)])));
        CHECK(apart > 1e-4);
        drv.run(1, "lean");
        CHECK(drv.step() == 1);
        CHECK(compare_pops(drv.incoming("f"), in1, false, e1) == 0);
        drv.run(29, "lean");
    }
    CHECK(drv.step() == 30);
    const std::vector<float> g30 = drv.incoming("f");
    CHECK(compare_pops(g30, in30, false, e30) == 0);

    drv.finish();
    drv.write_field("rho", std::vector<std::byte>(kN * 4u, std::byte{0xEF}));
    drv.write_field("u", std::vector<std::byte>(3u * kN * 4u, std::byte{0xEF}));
    drv.run(1, "writing");
    CHECK(drv.step() == 31);
    const std::vector<float> rho_d = floats_of(drv.read_field("rho")), u_d = floats_of(drv.read_field("u"));
    REQUIRE(rho_d.size() == kN);
    REQUIRE(u_d.size() == 3u * kN);

    std::size_t rho_bad = 0, u_bad = 0;
    double rho_err = 0, u_err = 0;
    for (std::uint32_t x = 0; x < kNx; ++x)
        for (std::uint32_t y = 0; y < kNy; ++y)
            for (std::uint32_t z = 0; z < kNz; ++z) {
                const std::uint32_t n = dev3(x, y, z);
                if (is_wall[n]) continue;
                const float dr = rho_d[n], rr = rho30[ref3(x, y, z)];
                rho_err = std::max(rho_err, static_cast<double>(std::fabs(dr - rr)));
                rho_bad += std::fabs(dr - rr) <= 1e-6f ? 0u : 1u;
                for (std::uint32_t a = 0; a < 3; ++a) {
                    const float du = u_d[a * kN + n], ru = u30[a * kN + ref3(x, y, z)];
                    u_err = std::max(u_err, static_cast<double>(std::fabs(du - ru)));
                    u_bad += std::fabs(du - ru) <= 1e-6f ? 0u : 1u;
                }
            }
    INFO("max |device - reference|: in_t0 " << e0 << ", in_t1 " << e1 << ", in_t30 " << e30 << ", rho_t30 " << rho_err << ", u_t30 " << u_err);
    CHECK(rho_bad == 0);
    CHECK(u_bad == 0);

    const std::uint32_t zm = kNz / 2;
    turbolbm_m08::NpzWriter w;
    const auto plane = [&](const std::string& key, const std::vector<float>& dev_field, const std::vector<float>& ref) {
        std::vector<float> d, r;
        for (std::uint32_t x = 0; x < kNx; ++x)
            for (std::uint32_t y = 0; y < kNy; ++y) {
                d.push_back(dev_field[dev3(x, y, zm)]);
                r.push_back(ref[ref3(x, y, zm)]);
            }
        w.add(key + "_dev", {kNx, kNy}, d);
        w.add(key + "_ref", {kNx, kNy}, r);
    };
    plane("rho", rho_d, rho30);
    for (std::uint32_t a = 0; a < 3; ++a) {
        const std::vector<float> ud(u_d.begin() + a * kN, u_d.begin() + (a + 1) * kN), ur(u30.begin() + a * kN, u30.begin() + (a + 1) * kN);
        plane(std::string("u") + "xyz"[a], ud, ur);
    }
    std::vector<float> wl;
    for (std::uint32_t x = 0; x < kNx; ++x)
        for (std::uint32_t y = 0; y < kNy; ++y) wl.push_back(is_wall[dev3(x, y, zm)] ? 1.0f : 0.0f);
    w.add("wall", {kNx, kNy}, wl);
    w.write(turbolbm_m08::output_dir("sim_box30") / "box_walls.npz");
}
