#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "collision_rig.hpp"

using namespace turbolbm_m15a;

namespace {

constexpr std::uint32_t kNx = 8, kNy = 6, kNz = 4, kN = kNx * kNy * kNz;

std::size_t ref_index(std::uint32_t k, std::uint32_t x, std::uint32_t y, std::uint32_t z) { return (((static_cast<std::size_t>(k) * kNx + x) * kNy + y) * kNz) + z; }
std::size_t ref3(std::uint32_t x, std::uint32_t y, std::uint32_t z) { return (static_cast<std::size_t>(x) * kNy + y) * kNz + z; }

void run_box(const char* name) {
    const turbolbm::test::Npz box(std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/m1_5/" + name + ".npz");
    const std::vector<std::uint8_t> wall = box.at("wall").as<std::uint8_t>();
    const std::vector<float> rho0 = box.at("rho0").as<float>(), uprep = box.at("uprep").as<float>();
    const std::vector<float> omega = box.at("omega").as<float>(), force = box.at("force").as<float>(), lam = box.at("lam").as<float>();
    const std::vector<float> in0 = box.at("in_t0").as<float>(), in1 = box.at("in_t1").as<float>(), in30 = box.at("in_t30").as<float>();
    const std::vector<float> rho30 = box.at("rho_t30").as<float>(), u30 = box.at("u_t30").as<float>();
    REQUIRE(wall.size() == kN);
    REQUIRE(in0.size() == 19u * kN);
    REQUIRE(omega.size() == 1);
    REQUIRE(force.size() == 3);
    REQUIRE(lam.size() == 1);
    CHECK(lam[0] == 3.0f / 16.0f);

    RigOptions o;
    o.modules = {"collision.trt", "force.uniform"};
    o.params["omega"] = ParamValue{{static_cast<double>(omega[0])}, false};
    o.params["trt_lambda"] = ParamValue{{static_cast<double>(lam[0])}, false};
    o.params["body_force"] = ParamValue{{static_cast<double>(force[0]), static_cast<double>(force[1]), static_cast<double>(force[2])}, false};
    Program p(o);

    const std::uint32_t wall_code = p.wall_code();
    std::vector<std::uint32_t> ct(kN, 0u);
    std::vector<float> rho(kN), u(3 * kN);
    std::vector<bool> is_wall(kN, false);
    for (std::uint32_t x = 0; x < kNx; ++x)
        for (std::uint32_t y = 0; y < kNy; ++y)
            for (std::uint32_t z = 0; z < kNz; ++z) {
                const std::uint32_t n = p.cell(x, y, z);
                is_wall[n] = wall[ref3(x, y, z)] != 0;
                ct[n] = is_wall[n] ? wall_code : 0u;
                rho[n] = rho0[ref3(x, y, z)];
                for (std::uint32_t a = 0; a < 3; ++a) u[a * kN + n] = uprep[a * kN + ref3(x, y, z)];
            }
    Run run(p, ct, rho, u);

    const auto compare_pops = [&](const std::vector<float>& g, const std::vector<float>& in, bool exact, double& max_err) {
        std::size_t differing = 0;
        max_err = 0.0;
        for (std::uint32_t k = 0; k < 19; ++k)
            for (std::uint32_t x = 0; x < kNx; ++x)
                for (std::uint32_t y = 0; y < kNy; ++y)
                    for (std::uint32_t z = 0; z < kNz; ++z) {
                        const std::uint32_t n = p.cell(x, y, z);
                        if (is_wall[n]) continue;
                        const float d = g[static_cast<std::size_t>(k) * kN + n], r = in[ref_index(k, x, y, z)];
                        max_err = std::max(max_err, static_cast<double>(std::fabs(d - r)));
                        differing += exact ? (bits_of(d) != bits_of(r) ? 1u : 0u) : (std::fabs(d - r) <= 1e-6f ? 0u : 1u);
                    }
        return differing;
    };

    run.launch("tag_wall_adjacent", 0);
    run.launch("init_f", 0);

    double e0 = 0, e1 = 0, e30 = 0;
    CHECK(compare_pops(run.gather(0), in0, true, e0) == 0);
    run.launch("fused_main_lean", 0);
    CHECK(compare_pops(run.gather(1), in1, false, e1) == 0);
    for (std::uint32_t t = 1; t < 30; ++t) run.launch("fused_main_lean", t % 2);
    const std::vector<float> g30 = run.gather(0);
    CHECK(compare_pops(g30, in30, false, e30) == 0);
    run.fill_bits("rho", kUnset);
    run.fill_bits("u", kUnset);
    run.launch("fused_main_writing", 0);
    const std::vector<float> rho_d = run.floats("rho"), u_d = run.floats("u");

    std::size_t rho_bad = 0, u_bad = 0;
    double rho_err = 0, u_err = 0;
    for (std::uint32_t x = 0; x < kNx; ++x)
        for (std::uint32_t y = 0; y < kNy; ++y)
            for (std::uint32_t z = 0; z < kNz; ++z) {
                const std::uint32_t n = p.cell(x, y, z);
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
    INFO(name << ": max |device - reference|: in_t0 " << e0 << ", in_t1 " << e1 << ", in_t30 " << e30 << ", rho_t30 " << rho_err << ", u_t30 " << u_err);
    CHECK(rho_bad == 0);
    CHECK(u_bad == 0);

    const std::uint32_t zm = kNz / 2;
    turbolbm_m08::NpzWriter w;
    const auto plane = [&](const std::string& key, const std::vector<float>& dev, const std::vector<float>& ref, bool dev_is_device_layout) {
        std::vector<float> d, r;
        for (std::uint32_t x = 0; x < kNx; ++x)
            for (std::uint32_t y = 0; y < kNy; ++y) {
                d.push_back(dev[dev_is_device_layout ? p.cell(x, y, zm) : ref3(x, y, zm)]);
                r.push_back(ref[ref3(x, y, zm)]);
            }
        w.add(key + "_dev", {kNx, kNy}, d);
        w.add(key + "_ref", {kNx, kNy}, r);
    };
    plane("rho", rho_d, rho30, true);
    for (std::uint32_t a = 0; a < 3; ++a) {
        const std::vector<float> ud(u_d.begin() + a * kN, u_d.begin() + (a + 1) * kN), ur(u30.begin() + a * kN, u30.begin() + (a + 1) * kN);
        plane(std::string("u") + "xyz"[a], ud, ur, true);
    }
    {
        const std::uint32_t k = 7;
        std::vector<float> d, r, wl;
        for (std::uint32_t x = 0; x < kNx; ++x)
            for (std::uint32_t y = 0; y < kNy; ++y) {
                d.push_back(g30[static_cast<std::size_t>(k) * kN + p.cell(x, y, zm)]);
                r.push_back(in30[ref_index(k, x, y, zm)]);
                wl.push_back(is_wall[p.cell(x, y, zm)] ? 1.0f : 0.0f);
            }
        w.add("pop7_dev", {kNx, kNy}, d);
        w.add("pop7_ref", {kNx, kNy}, r);
        w.add("wall", {kNx, kNy}, wl);
    }
    w.write(turbolbm_m08::output_dir("trt_box30") / (std::string(name) + ".npz"));
}

}

TEST_CASE("trt box against x2_lbm_ref") {
    for (const char* name : {"trt_box_nowall", "trt_box_walls"}) {
        INFO("oracle " << name);
        run_box(name);
    }
}
