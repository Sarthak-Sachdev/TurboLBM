#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>

#include "../modules_core/modules_root.hpp"
#include "model/modules/registry.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace {

constexpr float kK = 25.4558449f;

struct Les {
    float tau0, tau, f_omega, nu_t;
};

Les mirror(float pxx, float pyy, float pzz, float pxy, float pyz, float pxz, float rho, float omega, float cs) {
    const float xx = pxx * pxx;
    const float yy = pyy * pyy;
    const float s1 = xx + yy;
    const float zz = pzz * pzz;
    const float diag = s1 + zz;
    const float xy = pxy * pxy;
    const float yz = pyz * pyz;
    const float s2 = xy + yz;
    const float xz = pxz * pxz;
    const float off = s2 + xz;
    const float off2 = 2.0f * off;
    const float n2 = diag + off2;
    const float tau0 = 1.0f / omega;
    const float t0 = tau0 * tau0;
    const float c2 = cs * cs;
    const float k1 = kK * c2;
    const float r = std::sqrt(n2);
    const float k2 = k1 * r;
    const float k3 = k2 / rho;
    const float rad = t0 + k3;
    const float root = std::sqrt(rad);
    const float sum = tau0 + root;
    const float tau = 0.5f * sum;
    const float q = tau0 / tau;
    const float f_omega = omega * q;
    const float num = omega - f_omega;
    const float d1 = 3.0f * omega;
    const float den = d1 * f_omega;
    const float nu_t = num / den;
    return {tau0, tau, f_omega, nu_t};
}

std::uint32_t bits(float f) { return std::bit_cast<std::uint32_t>(f); }

struct Draw {
    float p[6], rho, omega, cs;
};

Draw draw(std::mt19937_64& g) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const auto entry = [&] {
        const double mag = std::pow(10.0, -6.0 + 5.0 * u01(g));
        return static_cast<float>(u01(g) < 0.5 ? -mag : mag);
    };
    Draw d{};
    for (float& v : d.p) v = entry();
    d.rho = static_cast<float>(0.5 + 1.5 * u01(g));
    d.omega = static_cast<float>(0.2 + 1.75 * u01(g));
    d.cs = static_cast<float>(0.3 * u01(g));
    return d;
}

double norm_of(const Draw& d) {
    double n2 = 0.0;
    for (int i = 0; i < 3; ++i) n2 += static_cast<double>(d.p[i]) * static_cast<double>(d.p[i]);
    for (int i = 3; i < 6; ++i) n2 += 2.0 * static_cast<double>(d.p[i]) * static_cast<double>(d.p[i]);
    return std::sqrt(n2);
}

}

TEST_CASE("les algebra: tau satisfies tau = tau0 + 9 C_S^2 |Pi| / (sqrt2 rho tau) to relative 1e-6 on 10000 random states") {
    std::mt19937_64 g(20261118);
    double worst = 0.0, worst_nu = 0.0;
    std::size_t bad = 0, below_tau0 = 0, nu_negative = 0;
    for (int i = 0; i < 10000; ++i) {
        const Draw d = draw(g);
        const Les r = mirror(d.p[0], d.p[1], d.p[2], d.p[3], d.p[4], d.p[5], d.rho, d.omega, d.cs);
        const double tau = r.tau;
        const double tau0 = 1.0 / static_cast<double>(d.omega);
        const double rhs = tau0 + 9.0 * static_cast<double>(d.cs) * static_cast<double>(d.cs) * norm_of(d) / (std::sqrt(2.0) * static_cast<double>(d.rho) * tau);
        const double rel = std::fabs(tau - rhs) / tau;
        worst = std::max(worst, rel);
        bad += rel <= 1e-6 ? 0u : 1u;
        below_tau0 += tau >= static_cast<double>(r.tau0) * (1.0 - 1e-7) ? 0u : 1u;
        const double nu_ref = (tau - tau0) / 3.0;
        worst_nu = std::max(worst_nu, std::fabs(static_cast<double>(r.nu_t) - nu_ref));
        nu_negative += r.nu_t >= 0.0f ? 0u : 1u;
    }
    INFO("worst relative residual of the quadratic " << worst << ", worst |nu_t - (tau_eff - tau0)/3| " << worst_nu);
    CHECK(bad == 0);
    CHECK(below_tau0 == 0);
    CHECK(worst_nu <= 4e-6);
    CHECK(nu_negative == 0);
}

TEST_CASE("les algebra: C_S = 0 returns tau0 exactly, f.omega == omega, nu_t == 0") {
    std::mt19937_64 g(20261119);
    std::size_t bad = 0;
    for (int i = 0; i < 10000; ++i) {
        Draw d = draw(g);
        d.cs = 0.0f;
        const Les r = mirror(d.p[0], d.p[1], d.p[2], d.p[3], d.p[4], d.p[5], d.rho, d.omega, d.cs);
        const bool ok = bits(r.tau) == bits(r.tau0) && bits(r.f_omega) == bits(d.omega) && r.nu_t == 0.0f;
        bad += ok ? 0u : 1u;
    }
    CHECK(bad == 0);
    const Les z = mirror(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.7f, 0.1f);
    CHECK(bits(z.tau) == bits(z.tau0));
    CHECK(bits(z.f_omega) == bits(1.7f));
    CHECK(z.nu_t == 0.0f);
}

TEST_CASE("les algebra: a prescribed strain reproduces tau0 + 3 C_S^2 |S| (review R1 check D, 0.5201376735 to 1e-6)") {
    const double sxy = 1e-3, syz = 2e-4;
    const double smag = std::sqrt(2.0 * (2.0 * sxy * sxy + 2.0 * syz * syz));
    const double rho = 1.1, tau0 = 0.52, cs = 0.15;
    double tt = tau0;
    for (int i = 0; i < 200; ++i) tt = tau0 + 3.0 * cs * cs * smag;
    CHECK(std::fabs(tt - 0.5201376735) <= 1e-9);
    const double f = -(2.0 * rho * tt / 3.0);
    const float omega = static_cast<float>(1.0 / tau0);
    const Les r = mirror(0.0f, 0.0f, 0.0f, static_cast<float>(f * sxy), static_cast<float>(f * syz), 0.0f, static_cast<float>(rho), omega, static_cast<float>(cs));
    INFO("tau " << r.tau << ", tau0 of the float omega " << r.tau0);
    CHECK(std::fabs(static_cast<double>(r.tau) - 0.5201376735) <= 1e-6);
}

TEST_CASE("les algebra: the constant of smagorinsky.clh is the decimal literal 25.4558449f and equals (float)(18 sqrt(2))") {
    turbolbm::model::ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const turbolbm::model::Module* m = reg.find("subgrid.smagorinsky");
    REQUIRE_MESSAGE(m != nullptr, "module subgrid.smagorinsky is not in modules/ yet");
    const float want = static_cast<float>(18.0 * std::sqrt(2.0));
    CHECK(want == kK);
    for (const char* file : {"smagorinsky.clh", "smagorinsky_noforce.clh"}) {
        INFO(file);
        const auto it = m->fragment_text.find(file);
        REQUIRE(it != m->fragment_text.end());
        const std::string& t = it->second;
        CHECK(t.find("0x") == std::string::npos);
        const std::string head = "tau0 * tau0 + ";
        const std::size_t at = t.find(head);
        REQUIRE(at != std::string::npos);
        const std::size_t b = at + head.size();
        const std::size_t e = t.find('f', b);
        REQUIRE(e != std::string::npos);
        const std::string lit = t.substr(b, e - b + 1);
        CHECK(lit == "25.4558449f");
        char* end = nullptr;
        const float v = std::strtof(lit.c_str(), &end);
        CHECK(*end == 'f');
        CHECK(bits(v) == bits(want));
        CHECK(t.find("0x1.974b24p+4f") == std::string::npos);
    }
}
