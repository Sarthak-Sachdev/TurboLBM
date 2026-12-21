#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "../../common/npz.hpp"
#include "backend/backend.hpp"
#include "modules_root.hpp"
#include "l1_device.hpp"
#include "m08_output.hpp"
#include "../collision/collision_rig.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/assembler/interfaces.hpp"
#include "model/assembler/launch.hpp"
#include "model/gen_storage/selftest.hpp"
#include "model/gen_streaming/init.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"

namespace be = turbolbm::backend;
using namespace turbolbm::model;

namespace {

constexpr std::uint32_t kNx = 8, kNy = 6, kNz = 4, kN = kNx * kNy * kNz;
constexpr std::uint32_t kUnset = 0xDEADBEEFu;

struct Options {
    WallMode wall = WallMode::one_step;
    Elem storage = Elem::f32;
    F16sVariant variant = F16sVariant::software;
    bool force = true;
};

struct Program : turbolbm_m15a::Program {
    explicit Program(const Options& o) : turbolbm_m15a::Program(rig_options(o)) {}
    static turbolbm_m15a::RigOptions rig_options(const Options& o) {
        turbolbm_m15a::RigOptions r;
        r.modules = {"collision.srt"};
        if (o.force) r.modules.push_back("force.uniform");
        r.wall = o.wall;
        r.storage = o.storage;
        r.variant = o.variant;
        r.params["omega"] = ParamValue{{1.7}, false};
        return r;
    }
};

using turbolbm_m15a::Run;
using turbolbm_m15a::f16s_variants;
using turbolbm_m15a::bits_of;

}

TEST_CASE("rest state: tag pass, init, 10 lean steps and one writing step leave signed zeros, rho 1, u 0") {
    struct Case { Elem storage; WallMode wall; bool force; F16sVariant variant; };
    std::vector<Case> cases;
    for (const bool force : {true, false})
        for (const WallMode wall : {WallMode::one_step, WallMode::implicit}) {
            cases.push_back({Elem::f32, wall, force, F16sVariant::software});
            for (const F16sVariant v : f16s_variants()) cases.push_back({Elem::f16s, wall, force, v});
        }

    for (const Case& c : cases) {
        INFO("storage " << (c.storage == Elem::f32 ? "f32" : "f16s") << (c.storage == Elem::f16s ? (c.variant == F16sVariant::hardware ? " hardware" : " software") : "")
                        << ", wall mode " << (c.wall == WallMode::one_step ? "one_step" : "implicit") << ", force.uniform " << c.force);
        Options o;
        o.storage = c.storage;
        o.wall = c.wall;
        o.force = c.force;
        o.variant = c.variant;
        Program p(o);

        const std::uint32_t wall_code = p.mreg->celltypes.find("kind")->code("wall");
        std::vector<std::uint32_t> ct(kN, 0u);
        for (std::uint32_t z = 0; z < kNz; ++z)
            for (std::uint32_t y = 0; y < kNy; ++y)
                for (std::uint32_t x = 0; x < kNx; ++x)
                    if (z == 0) ct[x + kNx * (y + kNy * z)] = wall_code;
        Run run(p, ct, std::vector<float>(kN, 1.0f), std::vector<float>(3 * kN, 0.0f));

        run.launch("tag_wall_adjacent", 0);
        run.launch("init_f", 0);
        for (std::uint32_t t = 0; t < 10; ++t) run.launch("fused_main_lean", t % 2);
        run.fill_bits("rho", kUnset);
        run.fill_bits("u", kUnset);
        run.launch("fused_main_writing", 10 % 2);

        const std::vector<std::uint8_t> raw = run.raw("pop");
        const std::size_t eb = c.storage == Elem::f32 ? 4 : 2;
        REQUIRE(raw.size() == 19 * kN * eb);
        std::size_t nonzero = 0;
        for (std::size_t i = 0; i < raw.size() / eb; ++i) {
            std::uint32_t w = 0;
            std::memcpy(&w, &raw[i * eb], eb);
            const std::uint32_t mag = eb == 4 ? (w & 0x7fffffffu) : (w & 0x7fffu);
            nonzero += mag != 0 ? 1u : 0u;
        }
        CHECK(nonzero == 0);

        const std::vector<float> rho = run.floats("rho"), u = run.floats("u");
        std::size_t bad = 0, fluid = 0;
        for (std::uint32_t n = 0; n < kN; ++n) {
            if (ct[n] != 0u) {
                bad += bits_of(rho[n]) == kUnset ? 0u : 1u;
                continue;
            }
            ++fluid;
            bad += rho[n] == 1.0f ? 0u : 1u;
            for (std::uint32_t a = 0; a < 3; ++a) bad += u[a * kN + n] == 0.0f ? 0u : 1u;
        }
        CHECK(fluid == kN - kNx * kNy);
        CHECK(bad == 0);
    }
}

namespace {

std::size_t ref_index(std::uint32_t k, std::uint32_t x, std::uint32_t y, std::uint32_t z) { return (((static_cast<std::size_t>(k) * kNx + x) * kNy + y) * kNz) + z; }
std::size_t ref3(std::uint32_t x, std::uint32_t y, std::uint32_t z) { return (static_cast<std::size_t>(x) * kNy + y) * kNz + z; }
std::uint32_t dev3(std::uint32_t x, std::uint32_t y, std::uint32_t z) { return x + kNx * (y + kNy * z); }

void run_box(const char* name) {
    const turbolbm::test::Npz box(std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/m0_8/" + name + ".npz");
    const std::vector<std::uint8_t> wall = box.at("wall").as<std::uint8_t>();
    const std::vector<float> rho0 = box.at("rho0").as<float>(), uprep = box.at("uprep").as<float>();
    const std::vector<float> omega = box.at("omega").as<float>(), force = box.at("force").as<float>();
    const std::vector<float> in0 = box.at("in_t0").as<float>(), in1 = box.at("in_t1").as<float>(), in30 = box.at("in_t30").as<float>();
    const std::vector<float> rho30 = box.at("rho_t30").as<float>(), u30 = box.at("u_t30").as<float>();
    REQUIRE(wall.size() == kN);
    REQUIRE(in0.size() == 19u * kN);
    REQUIRE(omega.size() == 1);
    REQUIRE(force.size() == 3);

    Options o;
    Program p(o);
    p.cfg.params["omega"] = ParamValue{{static_cast<double>(omega[0])}, false};
    p.cfg.params["body_force"] = ParamValue{{static_cast<double>(force[0]), static_cast<double>(force[1]), static_cast<double>(force[2])}, false};

    const std::uint32_t wall_code = p.mreg->celltypes.find("kind")->code("wall");
    std::vector<std::uint32_t> ct(kN, 0u);
    std::vector<float> rho(kN), u(3 * kN);
    std::vector<bool> is_wall(kN, false);
    for (std::uint32_t x = 0; x < kNx; ++x)
        for (std::uint32_t y = 0; y < kNy; ++y)
            for (std::uint32_t z = 0; z < kNz; ++z) {
                const std::uint32_t n = dev3(x, y, z);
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
                        const std::uint32_t n = dev3(x, y, z);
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
    INFO(name << ": max |device - reference|: in_t0 " << e0 << ", in_t1 " << e1 << ", in_t30 " << e30 << ", rho_t30 " << rho_err << ", u_t30 " << u_err);
    CHECK(rho_bad == 0);
    CHECK(u_bad == 0);

    const std::uint32_t zm = kNz / 2;
    turbolbm_m08::NpzWriter w;
    const auto plane = [&](const std::string& key, const std::vector<float>& dev, const std::vector<float>& ref) {
        std::vector<float> d, r;
        for (std::uint32_t x = 0; x < kNx; ++x)
            for (std::uint32_t y = 0; y < kNy; ++y) {
                d.push_back(dev[dev3(x, y, zm)]);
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
    {
        const std::uint32_t k = 7;
        std::vector<float> d, r, wl;
        for (std::uint32_t x = 0; x < kNx; ++x)
            for (std::uint32_t y = 0; y < kNy; ++y) {
                d.push_back(g30[static_cast<std::size_t>(k) * kN + dev3(x, y, zm)]);
                r.push_back(in30[ref_index(k, x, y, zm)]);
                wl.push_back(is_wall[dev3(x, y, zm)] ? 1.0f : 0.0f);
            }
        w.add("pop7_dev", {kNx, kNy}, d);
        w.add("pop7_ref", {kNx, kNy}, r);
        w.add("wall", {kNx, kNy}, wl);
    }
    w.write(turbolbm_m08::output_dir("core_box30") / (std::string(name) + ".npz"));
}

}

TEST_CASE("periodic box against the reference LBM: 30 steps, no walls") { run_box("box_nowall"); }

TEST_CASE("periodic box against the reference LBM: 30 steps, random walls") { run_box("box_walls"); }
