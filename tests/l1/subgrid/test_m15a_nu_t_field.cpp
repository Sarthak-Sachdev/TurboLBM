#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "../collision/collision_rig.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "../collision/collide_mirror.hpp"
#include "les_mirror.hpp"

using namespace turbolbm_m15a;

namespace {

constexpr std::uint32_t kNx = 8, kNy = 6, kNz = 4, kN = kNx * kNy * kNz;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

std::size_t ref3(std::uint32_t x, std::uint32_t y, std::uint32_t z) { return (static_cast<std::size_t>(x) * kNy + y) * kNz + z; }

struct Term {
    int k;
    bool plus;
};

std::vector<Term> momentum_terms(const turbolbm::Lattice& lat, int a) {
    std::vector<Term> t;
    for (int i = 1; i < lat.q; i += 2) {
        const int ci = lat.c[static_cast<std::size_t>(i)][static_cast<std::size_t>(a)];
        if (ci == 0) continue;
        const int p = ci == 1 ? i : i + 1;
        const int m = ci == 1 ? i + 1 : i;
        t.push_back({p, true});
        t.push_back({m, false});
    }
    return t;
}

void host_moments(const turbolbm::Lattice& lat, const float* pop, float& rho, float j[3]) {
    float sum = pop[0];
    for (int k = 1; k < lat.q; ++k) sum = sum + pop[k];
    rho = sum + 1.0f;
    for (int a = 0; a < 3; ++a) {
        if (a >= lat.dim) {
            j[a] = 0.0f;
            continue;
        }
        const std::vector<Term> t = momentum_terms(lat, a);
        float acc = pop[t[0].k];
        for (std::size_t i = 1; i < t.size(); ++i) acc = t[i].plus ? acc + pop[t[i].k] : acc - pop[t[i].k];
        j[a] = acc;
    }
}

void host_velocity(const turbolbm::Lattice& lat, const float rho, const float j[3], const float F[3], float u[3]) {
    for (int a = 0; a < 3; ++a) {
        if (a >= lat.dim) {
            u[a] = 0.0f;
            continue;
        }
        const float d = j[a] / rho;
        const float two_rho = 2.0f * rho;
        const float e = F[a] / two_rho;
        u[a] = d + e;
    }
}

void host_equilibrium(const turbolbm::Lattice& lat, float rho, const float u[3], float* feq) {
    const float u0 = u[0], u1 = u[1], u2 = u[2];
    const float a0 = u0 * u0;
    const float a1 = u1 * u1;
    const float s01 = a0 + a1;
    const float a2 = u2 * u2;
    const float uu = s01 + a2;
    const float C = -3.0f * uu;
    const float D0 = rho - 1.0f;
    for (int k = 0; k < lat.q; ++k) {
        const float cx = static_cast<float>(lat.c[static_cast<std::size_t>(k)][0]);
        const float cy = static_cast<float>(lat.c[static_cast<std::size_t>(k)][1]);
        const float cz = static_cast<float>(lat.c[static_cast<std::size_t>(k)][2]);
        const float w = static_cast<float>(lat.w[static_cast<std::size_t>(k)]);
        const float p0 = cx * u0;
        const float p1 = cy * u1;
        const float p01 = p0 + p1;
        const float p2 = cz * u2;
        const float cu = p01 + p2;
        const float B = 3.0f * cu;
        const float A = w * rho;
        const float bb = B * B;
        const float bc = bb + C;
        const float h = 0.5f * bc;
        const float hb = h + B;
        const float r = A * hb;
        const float wd = w * D0;
        feq[k] = r + wd;
    }
}

}

namespace {

void run_case(const char* collision) {
    INFO("collision operator " << std::string(collision));
    const bool trt = std::string(collision) == "collision.trt";
    const turbolbm::test::Npz box(std::string(TURBOLBM_SOURCE_DIR) + "/tests/oracles/m0_8/box_walls.npz");
    const std::vector<std::uint8_t> wall = box.at("wall").as<std::uint8_t>();
    const std::vector<float> rho0 = box.at("rho0").as<float>(), uprep = box.at("uprep").as<float>();
    REQUIRE(wall.size() == kN);

    const double force[3] = {1e-3, -2e-4, 0.0};
    const float omega = 1.9f, cs = 0.2f;
    RigOptions o;
    o.modules = {collision, "subgrid.smagorinsky", "subgrid.nu_t", "force.uniform"};
    o.params["omega"] = ParamValue{{static_cast<double>(omega)}, false};
    if (trt) o.params["trt_lambda"] = ParamValue{{3.0 / 16.0}, false};
    o.params["les_cs"] = ParamValue{{static_cast<double>(cs)}, false};
    o.params["body_force"] = ParamValue{{force[0], force[1], force[2]}, false};
    Program p(o);
    const turbolbm::Lattice& lat = *p.lat;
    const bool cr = be::test_device().info().cr_div_sqrt;

    const std::uint32_t wall_code = p.wall_code();
    std::vector<std::uint32_t> ct(kN, 0u);
    std::vector<float> rho(kN), u(3 * kN);
    std::vector<bool> is_wall(kN, false);
    std::size_t n_wall = 0;
    for (std::uint32_t x = 0; x < kNx; ++x)
        for (std::uint32_t y = 0; y < kNy; ++y)
            for (std::uint32_t z = 0; z < kNz; ++z) {
                const std::uint32_t n = p.cell(x, y, z);
                is_wall[n] = wall[ref3(x, y, z)] != 0;
                n_wall += is_wall[n] ? 1u : 0u;
                ct[n] = is_wall[n] ? wall_code : 0u;
                rho[n] = rho0[ref3(x, y, z)];
                for (std::uint32_t a = 0; a < 3; ++a) u[a * kN + n] = uprep[a * kN + ref3(x, y, z)];
            }
    REQUIRE(n_wall > 0);
    Run run(p, ct, rho, u);
    run.launch("tag_wall_adjacent", 0);
    run.launch("init_f", 0);
    for (std::uint32_t t = 0; t < 4; ++t) run.launch("fused_main_lean", t % 2);
    const std::vector<float> g4 = run.gather(4 % 2);
    run.launch("fused_main_lean", 4 % 2);
    const std::vector<float> g5 = run.gather(5 % 2);

    const float F[3] = {static_cast<float>(force[0]), static_cast<float>(force[1]), static_cast<float>(force[2])};
    std::vector<float> post(static_cast<std::size_t>(lat.q) * kN, 0.0f);
    for (std::uint32_t n = 0; n < kN; ++n) {
        if (is_wall[n]) continue;
        float pop[27], feq[27], rho_c, j[3], uu[3], out[27];
        for (int k = 0; k < lat.q; ++k) pop[k] = g4[static_cast<std::size_t>(k) * kN + n];
        host_moments(lat, pop, rho_c, j);
        host_velocity(lat, rho_c, j, F, uu);
        host_equilibrium(lat, rho_c, uu, feq);
        const float f_om = mirror_smagorinsky(lat, pop, feq, uu, F, true, rho_c, omega, cs).f_omega;
        if (trt) mirror_trt(lat, pop, feq, uu, F, f_om, 3.0f / 16.0f, true, out);
        else mirror_srt(lat, pop, feq, uu, F, f_om, true, out);
        for (int k = 0; k < lat.q; ++k) post[static_cast<std::size_t>(k) * kN + n] = out[k];
    }
    std::size_t evolve_bad = 0;
    double evolve_worst = 0.0;
    for (std::uint32_t x = 0; x < kNx; ++x)
        for (std::uint32_t y = 0; y < kNy; ++y)
            for (std::uint32_t z = 0; z < kNz; ++z) {
                const std::uint32_t n = p.cell(x, y, z);
                if (is_wall[n]) continue;
                for (int k = 0; k < lat.q; ++k) {
                    const auto& c = lat.c[static_cast<std::size_t>(k)];
                    const std::uint32_t ux = (x + kNx - static_cast<std::uint32_t>(c[0] + static_cast<int>(kNx)) % kNx) % kNx;
                    const std::uint32_t uy = (y + kNy - static_cast<std::uint32_t>(c[1] + static_cast<int>(kNy)) % kNy) % kNy;
                    const std::uint32_t uz = (z + kNz - static_cast<std::uint32_t>(c[2] + static_cast<int>(kNz)) % kNz) % kNz;
                    const std::uint32_t nu_ = p.cell(ux, uy, uz);
                    const int opp = k == 0 ? 0 : (k % 2 == 1 ? k + 1 : k - 1);
                    const float want = is_wall[nu_] ? post[static_cast<std::size_t>(opp) * kN + n] : post[static_cast<std::size_t>(k) * kN + nu_];
                    const float got = g5[static_cast<std::size_t>(k) * kN + n];
                    const double d = std::fabs(static_cast<double>(got) - static_cast<double>(want));
                    evolve_worst = std::max(evolve_worst, d);
                    evolve_bad += cr ? (bits_of(got) == bits_of(want) ? 0u : 1u) : (d <= 1e-6 ? 0u : 1u);
                }
            }
    INFO("one step of the mirror chain against the device populations: worst difference " << evolve_worst);
    CHECK(evolve_bad == 0);

    run.fill_bits("nu_t", kNaNBits);
    run.launch("fused_main_writing", 5 % 2);
    const std::vector<float> nu = run.floats("nu_t");
    REQUIRE(nu.size() == kN);

    std::size_t fluid = 0, nonfinite = 0, negative = 0, differ = 0, wall_not_nan = 0;
    double worst = 0.0, nu_max = 0.0;
    std::vector<float> nu_ref(kN, kNaN);
    for (std::uint32_t n = 0; n < kN; ++n) {
        if (is_wall[n]) {
            wall_not_nan += std::isnan(nu[n]) ? 0u : 1u;
            continue;
        }
        ++fluid;
        float pop[27], feq[27], rho_c, j[3], uu[3];
        for (int k = 0; k < lat.q; ++k) pop[k] = g5[static_cast<std::size_t>(k) * kN + n];
        host_moments(lat, pop, rho_c, j);
        host_velocity(lat, rho_c, j, F, uu);
        host_equilibrium(lat, rho_c, uu, feq);
        const LesMirror m = mirror_smagorinsky(lat, pop, feq, uu, F, true, rho_c, omega, cs);
        const float ref = mirror_nu_t(omega, m.f_omega);
        nu_ref[n] = ref;
        nonfinite += std::isfinite(nu[n]) ? 0u : 1u;
        negative += (cr ? nu[n] >= 0.0f : nu[n] >= -4e-6f) ? 0u : 1u;
        const double d = std::fabs(static_cast<double>(nu[n]) - static_cast<double>(ref));
        worst = std::max(worst, d);
        nu_max = std::max(nu_max, static_cast<double>(nu[n]));
        differ += cr ? (bits_of(nu[n]) == bits_of(ref) ? 0u : 1u) : (d <= 4e-6 ? 0u : 1u);
    }
    INFO("device sqrt and division correctly rounded: " << cr << "; worst |nu_t - mirror| " << worst << ", largest nu_t " << nu_max << ", fluid cells " << fluid << ", wall cells " << n_wall);
    CHECK(fluid == kN - n_wall);
    CHECK(nonfinite == 0);
    CHECK(negative == 0);
    CHECK(differ == 0);
    CHECK(wall_not_nan == 0);
    CHECK(nu_max > 0.0);

    run.fill_bits("nu_t", kNaNBits);
    run.launch("fused_main_lean", 6 % 2);
    const std::vector<float> after_lean = run.floats("nu_t");
    std::size_t lean_not_nan = 0;
    for (std::uint32_t n = 0; n < kN; ++n) lean_not_nan += std::isnan(after_lean[n]) ? 0u : 1u;
    CHECK(lean_not_nan == 0);

    const std::uint32_t zm = kNz / 2;
    turbolbm_m08::NpzWriter w;
    std::vector<float> d, r, wl;
    for (std::uint32_t x = 0; x < kNx; ++x)
        for (std::uint32_t y = 0; y < kNy; ++y) {
            d.push_back(nu[p.cell(x, y, zm)]);
            r.push_back(nu_ref[p.cell(x, y, zm)]);
            wl.push_back(is_wall[p.cell(x, y, zm)] ? 1.0f : 0.0f);
        }
    w.add("nu_t_dev", {kNx, kNy}, d);
    w.add("nu_t_ref", {kNx, kNy}, r);
    w.add("wall", {kNx, kNy}, wl);
    w.write(turbolbm_m08::output_dir("les_nu_t") / (trt ? "nu_t_field_trt.npz" : "nu_t_field_srt.npz"));
}

}

TEST_CASE("nu_t field: the writing pass equals the mirror chain on the gathered populations, lean and walls leave NaN, SRT and TRT") {
    run_case("collision.srt");
    run_case("collision.trt");
}
