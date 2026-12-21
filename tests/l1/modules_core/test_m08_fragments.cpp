#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/probe.hpp"
#include "modules_root.hpp"
#include "l1_device.hpp"
#include "m08_output.hpp"
#include "model/lattice/lattice.hpp"
#include "model/modules/registry.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace be = turbolbm::backend;
using namespace turbolbm::model;

namespace {

constexpr std::uint32_t kN = 4096;
constexpr std::uint32_t kSweep = 129;
constexpr std::uint32_t kIn = 30;
constexpr std::uint32_t kOut = 26;

struct Sample {
    float pop[19], rho, j[3], u[3], F[3], presc;
};

float uniform(std::mt19937& g, float lo, float hi) {
    const float x = static_cast<float>(g() >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * x;
}

std::vector<Sample> random_samples() {
    std::mt19937 g(20261117);
    std::vector<Sample> s(kN);
    for (std::uint32_t i = 0; i < kN; ++i) {
        Sample& x = s[i];
        if (i == 0) {
            std::memset(&x, 0, sizeof x);
            x.rho = 1.0f;
            continue;
        }
        for (float& p : x.pop) p = uniform(g, -0.1f, 0.1f);
        x.rho = uniform(g, 0.9f, 1.1f);
        for (float& u : x.u) u = uniform(g, -0.2f, 0.2f);
        for (float& f : x.F) f = uniform(g, -1e-3f, 1e-3f);
        x.presc = i == 1 ? 1.0f : 0.0f;
        for (int a = 0; a < 3; ++a) x.j[a] = x.u[a] * x.rho;
    }
    return s;
}

struct Term { int k; bool plus; };
const std::vector<Term> kMomentum[3] = {
    {{1, true}, {2, false}, {7, true}, {8, false}, {9, true}, {10, false}, {13, true}, {14, false}, {15, true}, {16, false}},
    {{3, true}, {4, false}, {7, true}, {8, false}, {11, true}, {12, false}, {14, true}, {13, false}, {17, true}, {18, false}},
    {{5, true}, {6, false}, {9, true}, {10, false}, {11, true}, {12, false}, {16, true}, {15, false}, {18, true}, {17, false}}};

void host_moments(const Sample& s, float& rho, float j[3]) {
    float sum = s.pop[0];
    for (int k = 1; k < 19; ++k) sum = sum + s.pop[k];
    rho = sum + 1.0f;
    for (int a = 0; a < 3; ++a) {
        const auto& t = kMomentum[a];
        float acc = s.pop[t[0].k];
        for (std::size_t i = 1; i < t.size(); ++i) acc = t[i].plus ? acc + s.pop[t[i].k] : acc - s.pop[t[i].k];
        j[a] = acc;
    }
}

void host_velocity(const Sample& s, bool force, float u[3], float t0[3], float t1[3]) {
    for (int a = 0; a < 3; ++a) {
        if (s.presc != 0.0f) {
            u[a] = s.u[a];
            t0[a] = s.u[a];
            t1[a] = 0.0f;
            continue;
        }
        const float d = s.j[a] / s.rho;
        t0[a] = d;
        if (force) {
            const float two_rho = 2.0f * s.rho;
            const float e = s.F[a] / two_rho;
            t1[a] = e;
            u[a] = d + e;
        } else {
            t1[a] = 0.0f;
            u[a] = d;
        }
    }
}

void host_equilibrium(const turbolbm::Lattice& lat, float rho, const float u[3], float feq[19]) {
    const float u0 = u[0], u1 = u[1], u2 = u[2];
    const float a0 = u0 * u0;
    const float a1 = u1 * u1;
    const float s01 = a0 + a1;
    const float a2 = u2 * u2;
    const float uu = s01 + a2;
    const float C = -3.0f * uu;
    const float D0 = rho - 1.0f;
    for (int k = 0; k < 19; ++k) {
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

std::string hex_float(double v) { return "0x" + std::format("{:a}", static_cast<float>(v)) + "f"; }

std::string tables(const turbolbm::Lattice& lat) {
    std::string t = "#define Q 19\n";
    const char* names[3] = {"CX", "CY", "CZ"};
    for (int a = 0; a < 3; ++a) {
        t += std::string("CONSTANT int ") + names[a] + "[19] = {";
        for (int k = 0; k < 19; ++k) t += (k ? ", " : " ") + std::to_string(lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)]);
        t += " };\n";
    }
    t += "CONSTANT float W[19] = {";
    for (int k = 0; k < 19; ++k) t += (k ? ", " : " ") + hex_float(lat.w[static_cast<std::size_t>(k)]);
    t += " };\n";
    return t;
}

std::string test_kernel(const std::string& name, const std::string& fragment) {
    std::string s;
    s += "KERNEL void " + name + "(const GLOBAL float* restrict in, GLOBAL float* restrict out, const uint count)\n{\n";
    s += "    const uint i = (uint)get_global_id(0);\n    if (i >= count) return;\n";
    s += "    struct locals_f f;\n    f.update = true;\n    f.prescribed = false;\n    f.rho_w = 0.0f;\n    f.omega = 0.0f;\n";
    s += "    float F[3];\n";
    s += "    for (int k = 0; k < 19; k++) { f.pop[k] = in[i * 30u + (uint)k]; f.feq[k] = 0.0f; }\n";
    s += "    f.rho = in[i * 30u + 19u];\n";
    s += "    for (int a = 0; a < 3; a++) { f.j[a] = in[i * 30u + 20u + (uint)a]; f.u[a] = in[i * 30u + 23u + (uint)a]; F[a] = in[i * 30u + 26u + (uint)a]; }\n";
    s += "    f.prescribed = in[i * 30u + 29u] != 0.0f;\n";
    s += "    {\n" + fragment + "\n    }\n";
    s += "    out[i * 26u] = f.rho;\n";
    s += "    for (int a = 0; a < 3; a++) { out[i * 26u + 1u + (uint)a] = f.j[a]; out[i * 26u + 4u + (uint)a] = f.u[a]; }\n";
    s += "    for (int k = 0; k < 19; k++) out[i * 26u + 7u + (uint)k] = f.feq[k];\n}\n";
    return s;
}

struct Rig {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    std::unique_ptr<be::Program> prog;
    std::string frag[4];
    bool cr = false;

    Rig() {
        ModuleRegistry reg;
        reg.load_tree(turbolbm_m08::modules_root());
        const Module* m = reg.find("lattice.d3q19");
        REQUIRE_MESSAGE(m != nullptr, "modules/<group>/lattice.d3q19 is not there yet");
        const char* files[4] = {"moments.clh", "velocity.clh", "velocity_noforce.clh", "equilibrium.clh"};
        for (int i = 0; i < 4; ++i) {
            const auto it = m->fragment_text.find(files[i]);
            REQUIRE_MESSAGE(it != m->fragment_text.end(), "lattice.d3q19: no fragment " << files[i]);
            frag[i] = it->second;
        }
        const std::string names[4] = {"t_moments", "t_velocity", "t_velocity_noforce", "t_equilibrium"};
        std::string text(be::portability_prologue());
        text += tables(lat);
        text += "struct locals_f { bool update; float pop[19]; float rho_w; float rho; float j[3]; float u[3]; bool prescribed; float feq[19]; float omega; };\n";
        std::vector<be::KernelSignature> sigs;
        for (int i = 0; i < 4; ++i) {
            text += test_kernel(names[i], frag[i]);
            sigs.push_back({names[i], {{"in", turbolbm::ArgType::buffer_const}, {"out", turbolbm::ArgType::buffer}, {"count", turbolbm::ArgType::u32}}});
        }
        be::Device& dev = be::test_device();
        cr = dev.info().cr_div_sqrt;
        prog = dev.build(text, sigs, be::BuildOptions{});
    }

    std::vector<float> run(const std::string& kernel, const std::vector<Sample>& samples) {
        be::Device& dev = be::test_device();
        const std::uint32_t n = static_cast<std::uint32_t>(samples.size());
        std::vector<float> in(static_cast<std::size_t>(n) * kIn), out(static_cast<std::size_t>(n) * kOut, -1.0f);
        for (std::uint32_t i = 0; i < n; ++i) {
            float* p = &in[static_cast<std::size_t>(i) * kIn];
            std::memcpy(p, samples[i].pop, 19 * sizeof(float));
            p[19] = samples[i].rho;
            std::memcpy(p + 20, samples[i].j, 3 * sizeof(float));
            std::memcpy(p + 23, samples[i].u, 3 * sizeof(float));
            std::memcpy(p + 26, samples[i].F, 3 * sizeof(float));
            p[29] = samples[i].presc;
        }
        auto bin = dev.allocate(be::BufferDesc{in.size() * sizeof(float), false, false});
        auto bout = dev.allocate(be::BufferDesc{out.size() * sizeof(float), false, false});
        auto q = dev.queue();
        q->write(*bin, 0, in.size() * sizeof(float), in.data()).wait();
        q->write(*bout, 0, out.size() * sizeof(float), out.data()).wait();
        be::Kernel& k = prog->kernel(kernel);
        k.set("in", *bin);
        k.set("out", *bout);
        k.set("count", n);
        be::Launch l;
        l.dims = 1;
        l.global = {(static_cast<std::uint64_t>(n) + 63) / 64 * 64, 1, 1};
        l.local = {64, 1, 1};
        q->launch(k, l).wait();
        q->finish();
        q->read(*bout, 0, out.size() * sizeof(float), out.data()).wait();
        return out;
    }
};

std::uint32_t bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

}

TEST_CASE("moments, velocity, equilibrium: device fragments equal the host mirror") {
    Rig rig;
    const std::vector<Sample> s = random_samples();

    SUBCASE("moments: rho and j bit for bit") {
        const std::vector<float> d = rig.run("t_moments", s);
        std::size_t bad = 0;
        std::int64_t first = -1;
        for (std::uint32_t i = 0; i < kN; ++i) {
            float rho, j[3];
            host_moments(s[i], rho, j);
            const float* o = &d[static_cast<std::size_t>(i) * kOut];
            const bool ok = bits(o[0]) == bits(rho) && bits(o[1]) == bits(j[0]) && bits(o[2]) == bits(j[1]) && bits(o[3]) == bits(j[2]);
            if (!ok && first < 0) first = i;
            bad += ok ? 0u : 1u;
        }
        INFO("first differing sample " << first);
        CHECK(bad == 0);
        CHECK(d[0] == 1.0f);
        CHECK(d[1] == 0.0f);
        CHECK(d[2] == 0.0f);
        CHECK(d[3] == 0.0f);
    }

    for (const bool force : {true, false}) {
        SUBCASE(force ? "velocity with force: u (CORE-6)" : "velocity without force: u") {
            const std::vector<float> d = rig.run(force ? "t_velocity" : "t_velocity_noforce", s);
            std::size_t bad = 0, over = 0;
            std::int64_t worst_ulp = 0;
            for (std::uint32_t i = 0; i < kN; ++i) {
                float u[3], t0[3], t1[3];
                host_velocity(s[i], force, u, t0, t1);
                const float* o = &d[static_cast<std::size_t>(i) * kOut];
                for (int a = 0; a < 3; ++a) {
                    const float dev = o[4 + a];
                    if (s[i].presc != 0.0f) {
                        bad += bits(dev) == bits(s[i].u[a]) ? 0u : 1u;
                    } else if (rig.cr) {
                        bad += bits(dev) == bits(u[a]) ? 0u : 1u;
                    } else {
                        const float scale = std::max({std::fabs(u[a]), std::fabs(t0[a]), std::fabs(t1[a])});
                        const float ulp = std::nextafter(scale, std::numeric_limits<float>::infinity()) - scale;
                        const float err = std::fabs(dev - u[a]);
                        if (ulp > 0.0f) worst_ulp = std::max(worst_ulp, static_cast<std::int64_t>(std::ceil(err / ulp)));
                        over += err <= 3.0f * ulp ? 0u : 1u;
                    }
                }
            }
            INFO("device division correctly rounded: " << rig.cr << ", worst error " << worst_ulp << " ulp");
            CHECK(bad == 0);
            CHECK(over == 0);
            for (int a = 0; a < 3; ++a) CHECK(d[4 + a] == 0.0f);
            REQUIRE(s[1].presc != 0.0f);
            for (int a = 0; a < 3; ++a) CHECK(bits(d[kOut + 4 + static_cast<std::size_t>(a)]) == bits(s[1].u[a]));
        }
    }

    SUBCASE("equilibrium: feq bit for bit") {
        const std::vector<float> d = rig.run("t_equilibrium", s);
        std::size_t bad = 0;
        std::int64_t first = -1;
        for (std::uint32_t i = 0; i < kN; ++i) {
            float feq[19];
            host_equilibrium(rig.lat, s[i].rho, s[i].u, feq);
            const float* o = &d[static_cast<std::size_t>(i) * kOut + 7];
            bool ok = true;
            for (int k = 0; k < 19; ++k) ok = ok && bits(o[k]) == bits(feq[k]);
            if (!ok && first < 0) first = i;
            bad += ok ? 0u : 1u;
        }
        INFO("first differing sample " << first);
        CHECK(bad == 0);
        double worst_m0 = 0.0, worst_m1 = 0.0;
        for (std::uint32_t i = 0; i < kN; ++i) {
            const float* o = &d[static_cast<std::size_t>(i) * kOut + 7];
            double m0 = 0.0, m1[3] = {0.0, 0.0, 0.0};
            for (std::size_t k = 0; k < 19; ++k) {
                m0 += static_cast<double>(o[k]);
                for (std::size_t a = 0; a < 3; ++a) m1[a] += static_cast<double>(rig.lat.c[k][a]) * static_cast<double>(o[k]);
            }
            worst_m0 = std::max(worst_m0, std::fabs(m0 - (static_cast<double>(s[i].rho) - 1.0)));
            for (std::size_t a = 0; a < 3; ++a)
                worst_m1 = std::max(worst_m1, std::fabs(m1[a] - static_cast<double>(s[i].rho) * static_cast<double>(s[i].u[a])));
        }
        INFO("worst |sum feq - (rho - 1)| " << worst_m0 << ", worst |sum c feq - rho u| " << worst_m1);
        CHECK(worst_m0 <= 1e-6);
        CHECK(worst_m1 <= 1e-6);
        for (int k = 0; k < 19; ++k) CHECK(d[7 + static_cast<std::size_t>(k)] == 0.0f);
    }

    SUBCASE("equilibrium: velocity sweep, device and host feq per direction") {
        std::vector<Sample> sweep(kSweep);
        for (std::uint32_t i = 0; i < kSweep; ++i) {
            Sample& x = sweep[i];
            std::memset(&x, 0, sizeof x);
            x.rho = 1.05f;
            const float ux = -0.2f + 0.4f * (static_cast<float>(i) / static_cast<float>(kSweep - 1));
            x.u[0] = ux;
            x.u[1] = 0.5f * ux;
            x.u[2] = -0.25f * ux;
        }
        const std::vector<float> d = rig.run("t_equilibrium", sweep);
        std::vector<std::string> cols = {"rho", "ux", "uy", "uz"};
        for (int k = 0; k < 19; ++k) cols.push_back("device_" + std::to_string(k));
        for (int k = 0; k < 19; ++k) cols.push_back("host_" + std::to_string(k));
        for (int k = 0; k < 19; ++k) cols.push_back("textbook_" + std::to_string(k));
        turbolbm_m08::Csv csv(cols);
        std::size_t bad = 0;
        double textbook_err = 0.0;
        for (std::uint32_t i = 0; i < kSweep; ++i) {
            float feq[19];
            host_equilibrium(rig.lat, sweep[i].rho, sweep[i].u, feq);
            std::vector<double> row = {sweep[i].rho, sweep[i].u[0], sweep[i].u[1], sweep[i].u[2]};
            for (int k = 0; k < 19; ++k) row.push_back(d[static_cast<std::size_t>(i) * kOut + 7 + static_cast<std::size_t>(k)]);
            for (int k = 0; k < 19; ++k) {
                row.push_back(feq[k]);
                bad += bits(d[static_cast<std::size_t>(i) * kOut + 7 + static_cast<std::size_t>(k)]) == bits(feq[k]) ? 0u : 1u;
            }
            {
                const double rho = sweep[i].rho, ux = sweep[i].u[0], uy = sweep[i].u[1], uz = sweep[i].u[2];
                const double uu = ux * ux + uy * uy + uz * uz;
                for (std::size_t k = 0; k < 19; ++k) {
                    const double cu = rig.lat.c[k][0] * ux + rig.lat.c[k][1] * uy + rig.lat.c[k][2] * uz;
                    const double tb = rig.lat.w[k] * (rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu) - 1.0);
                    row.push_back(tb);
                    textbook_err = std::max(textbook_err, std::fabs(static_cast<double>(d[static_cast<std::size_t>(i) * kOut + 7 + k]) - tb));
                }
            }
            csv.row(row);
        }
        csv.write(turbolbm_m08::output_dir("core_feq") / "feq_sweep.csv");
        CHECK(bad == 0);
        INFO("max |device - textbook form in double| " << textbook_err);
        CHECK(textbook_err <= 1e-6);
    }
}
