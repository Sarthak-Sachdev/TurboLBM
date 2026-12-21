#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/probe.hpp"
#include "../modules_core/modules_root.hpp"
#include "l1_device.hpp"
#include "model/lattice/lattice.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace be = turbolbm::backend;

namespace {

constexpr std::uint32_t kN = 4096;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

struct Sample {
    float pop[27], rho, j[3], u[3], F[3], presc;
};

float uniform(std::mt19937& g, float lo, float hi) {
    const float x = static_cast<float>(g() >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * x;
}

std::vector<Sample> random_samples(const turbolbm::Lattice& lat) {
    std::mt19937 g(20261117);
    std::vector<Sample> s(kN);
    for (std::uint32_t i = 0; i < kN; ++i) {
        Sample& x = s[i];
        std::memset(&x, 0, sizeof x);
        if (i == 0) {
            x.rho = 1.0f;
            continue;
        }
        for (int k = 0; k < lat.q; ++k) x.pop[k] = uniform(g, -0.1f, 0.1f);
        x.rho = uniform(g, 0.9f, 1.1f);
        for (int a = 0; a < lat.dim; ++a) {
            x.u[a] = uniform(g, -0.2f, 0.2f);
            x.F[a] = uniform(g, -1e-3f, 1e-3f);
            x.j[a] = x.u[a] * x.rho;
        }
        x.presc = i == 1 ? 1.0f : 0.0f;
    }
    return s;
}

std::vector<Sample> with_nan_z(std::vector<Sample> s, const turbolbm::Lattice& lat) {
    if (lat.dim == 2)
        for (Sample& x : s) x.j[2] = x.u[2] = kNaN;
    return s;
}

std::uint32_t bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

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

void host_moments(const turbolbm::Lattice& lat, const Sample& s, float& rho, float j[3]) {
    float sum = s.pop[0];
    for (int k = 1; k < lat.q; ++k) sum = sum + s.pop[k];
    rho = sum + 1.0f;
    for (int a = 0; a < 3; ++a) {
        if (a >= lat.dim) {
            j[a] = 0.0f;
            continue;
        }
        const std::vector<Term> t = momentum_terms(lat, a);
        float acc = s.pop[t[0].k];
        for (std::size_t i = 1; i < t.size(); ++i) acc = t[i].plus ? acc + s.pop[t[i].k] : acc - s.pop[t[i].k];
        j[a] = acc;
    }
}

void host_velocity(const turbolbm::Lattice& lat, const Sample& s, bool force, float u[3], float t0[3], float t1[3]) {
    for (int a = 0; a < 3; ++a) {
        if (a >= lat.dim) {
            u[a] = 0.0f;
            t0[a] = t1[a] = 0.0f;
            continue;
        }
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

std::string hex_float(double v) { return "0x" + std::format("{:a}", static_cast<float>(v)) + "f"; }

std::string tables(const turbolbm::Lattice& lat) {
    const std::string q = std::to_string(lat.q);
    std::string t = "#define Q " + q + "\n";
    const char* names[3] = {"CX", "CY", "CZ"};
    for (std::size_t a = 0; a < 3; ++a) {
        t += std::string("CONSTANT int ") + names[a] + "[" + q + "] = {";
        for (int k = 0; k < lat.q; ++k) t += (k ? ", " : " ") + std::to_string(lat.c[static_cast<std::size_t>(k)][a]);
        t += " };\n";
    }
    t += "CONSTANT float W[" + q + "] = {";
    for (int k = 0; k < lat.q; ++k) t += (k ? ", " : " ") + hex_float(lat.w[static_cast<std::size_t>(k)]);
    t += " };\n";
    return t;
}

std::string read_fragment(const std::string& lattice, const char* file) {
    const std::filesystem::path p = turbolbm_m08::modules_root() / "lattice" / lattice / file;
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "modules/lattice/" << lattice << "/" << file << " is not there yet");
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::string test_kernel(const turbolbm::Lattice& lat, const std::string& name, const std::string& fragment) {
    const std::string q = std::to_string(lat.q);
    const std::string in = std::to_string(lat.q + 11);
    const std::string out = std::to_string(7 + lat.q);
    std::string s;
    s += "KERNEL void " + name + "(const GLOBAL float* restrict in, GLOBAL float* restrict out, const uint count)\n{\n";
    s += "    const uint i = (uint)get_global_id(0);\n    if (i >= count) return;\n";
    s += "    struct locals_f f;\n    f.update = true;\n    f.prescribed = false;\n    f.rho_w = 0.0f;\n    f.omega = 0.0f;\n";
    s += "    float F[3];\n";
    s += "    for (int k = 0; k < Q; k++) { f.pop[k] = in[i * " + in + "u + (uint)k]; f.feq[k] = 0.0f; }\n";
    s += "    f.rho = in[i * " + in + "u + " + q + "u];\n";
    s += "    for (int a = 0; a < 3; a++) { f.j[a] = in[i * " + in + "u + " + q + "u + 1u + (uint)a]; f.u[a] = in[i * " + in + "u + " + q + "u + 4u + (uint)a]; "
         "F[a] = in[i * " + in + "u + " + q + "u + 7u + (uint)a]; }\n";
    s += "    f.prescribed = in[i * " + in + "u + " + q + "u + 10u] != 0.0f;\n";
    s += "    {\n" + fragment + "\n    }\n";
    s += "    out[i * " + out + "u] = f.rho;\n";
    s += "    for (int a = 0; a < 3; a++) { out[i * " + out + "u + 1u + (uint)a] = f.j[a]; out[i * " + out + "u + 4u + (uint)a] = f.u[a]; }\n";
    s += "    for (int k = 0; k < Q; k++) out[i * " + out + "u + 7u + (uint)k] = f.feq[k];\n}\n";
    return s;
}

struct Rig {
    const turbolbm::Lattice& lat;
    std::unique_ptr<be::Program> prog;
    bool cr = false;
    std::uint32_t k_in, k_out;

    explicit Rig(const std::string& name) : lat(turbolbm::lattice(name)), k_in(static_cast<std::uint32_t>(lat.q) + 11u), k_out(static_cast<std::uint32_t>(lat.q) + 7u) {
        const char* files[4] = {"moments.clh", "velocity.clh", "velocity_noforce.clh", "equilibrium.clh"};
        const char* names[4] = {"t_moments", "t_velocity", "t_velocity_noforce", "t_equilibrium"};
        std::string text(be::portability_prologue());
        text += tables(lat);
        const std::string q = std::to_string(lat.q);
        text += "struct locals_f { bool update; float pop[" + q + "]; float rho_w; float rho; float j[3]; float u[3]; bool prescribed; float feq[" + q + "]; float omega; };\n";
        std::vector<be::KernelSignature> sigs;
        for (int i = 0; i < 4; ++i) {
            text += test_kernel(lat, names[i], read_fragment(name, files[i]));
            sigs.push_back({names[i], {{"in", turbolbm::ArgType::buffer_const}, {"out", turbolbm::ArgType::buffer}, {"count", turbolbm::ArgType::u32}}});
        }
        be::Device& dev = be::test_device();
        cr = dev.info().cr_div_sqrt;
        prog = dev.build(text, sigs, be::BuildOptions{});
    }

    std::vector<float> run(const std::string& kernel, const std::vector<Sample>& samples) {
        be::Device& dev = be::test_device();
        const std::uint32_t n = static_cast<std::uint32_t>(samples.size());
        const std::size_t q = static_cast<std::size_t>(lat.q);
        std::vector<float> in(static_cast<std::size_t>(n) * k_in), out(static_cast<std::size_t>(n) * k_out, -1.0f);
        for (std::uint32_t i = 0; i < n; ++i) {
            float* p = &in[static_cast<std::size_t>(i) * k_in];
            std::memcpy(p, samples[i].pop, q * sizeof(float));
            p[q] = samples[i].rho;
            std::memcpy(p + q + 1, samples[i].j, 3 * sizeof(float));
            std::memcpy(p + q + 4, samples[i].u, 3 * sizeof(float));
            std::memcpy(p + q + 7, samples[i].F, 3 * sizeof(float));
            p[q + 10] = samples[i].presc;
        }
        auto bin = dev.allocate(be::BufferDesc{in.size() * sizeof(float), false, false});
        auto bout = dev.allocate(be::BufferDesc{out.size() * sizeof(float), false, false});
        auto queue = dev.queue();
        queue->write(*bin, 0, in.size() * sizeof(float), in.data()).wait();
        queue->write(*bout, 0, out.size() * sizeof(float), out.data()).wait();
        be::Kernel& k = prog->kernel(kernel);
        k.set("in", *bin);
        k.set("out", *bout);
        k.set("count", n);
        be::Launch l;
        l.dims = 1;
        l.global = {(static_cast<std::uint64_t>(n) + 63) / 64 * 64, 1, 1};
        l.local = {64, 1, 1};
        queue->launch(k, l).wait();
        queue->finish();
        queue->read(*bout, 0, out.size() * sizeof(float), out.data()).wait();
        return out;
    }
};

}

TEST_CASE("moments, velocity, equilibrium, every hydrodynamic lattice") {
    for (const char* name : {"d2q9", "d3q15", "d3q27"}) {
        INFO("lattice " << std::string(name));
        Rig rig(name);
        const turbolbm::Lattice& lat = rig.lat;
        const std::size_t q = static_cast<std::size_t>(lat.q);
        const std::vector<Sample> valid = random_samples(lat);
        const std::vector<Sample> nan_in = with_nan_z(valid, lat);
        const std::uint32_t ko = rig.k_out;

        {
            const std::vector<float> d = rig.run("t_moments", nan_in);
            std::size_t bad = 0;
            std::int64_t first = -1;
            for (std::uint32_t i = 0; i < kN; ++i) {
                float rho, j[3];
                host_moments(lat, valid[i], rho, j);
                const float* o = &d[static_cast<std::size_t>(i) * ko];
                const bool ok = bits(o[0]) == bits(rho) && bits(o[1]) == bits(j[0]) && bits(o[2]) == bits(j[1]) && bits(o[3]) == bits(j[2]);
                if (!ok && first < 0) first = i;
                bad += ok ? 0u : 1u;
            }
            INFO("moments: first differing sample " << first);
            CHECK(bad == 0);
            if (lat.dim == 2)
                for (std::uint32_t i = 0; i < kN; ++i) REQUIRE(bits(d[static_cast<std::size_t>(i) * ko + 3]) == bits(0.0f));
            CHECK(d[0] == 1.0f);
            CHECK(d[1] == 0.0f);
            CHECK(d[2] == 0.0f);
            CHECK(d[3] == 0.0f);
        }

        for (const bool force : {true, false}) {
            const std::vector<float> d = rig.run(force ? "t_velocity" : "t_velocity_noforce", nan_in);
            std::size_t bad = 0, over = 0;
            std::int64_t worst_ulp = 0;
            for (std::uint32_t i = 0; i < kN; ++i) {
                float u[3], t0[3], t1[3];
                host_velocity(lat, valid[i], force, u, t0, t1);
                const float* o = &d[static_cast<std::size_t>(i) * ko];
                for (int a = 0; a < 3; ++a) {
                    const float dev = o[4 + a];
                    if (a >= lat.dim) {
                        bad += bits(dev) == bits(0.0f) ? 0u : 1u;
                    } else if (valid[i].presc != 0.0f) {
                        bad += bits(dev) == bits(valid[i].u[a]) ? 0u : 1u;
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
            INFO((force ? "velocity with force" : "velocity without force") << ": device division correctly rounded: " << rig.cr << ", worst error " << worst_ulp << " ulp");
            CHECK(bad == 0);
            CHECK(over == 0);
            for (int a = 0; a < 3; ++a) CHECK(d[4 + static_cast<std::size_t>(a)] == 0.0f);
            REQUIRE(valid[1].presc != 0.0f);
            for (int a = 0; a < lat.dim; ++a) CHECK(bits(d[ko + 4 + static_cast<std::size_t>(a)]) == bits(valid[1].u[a]));
        }

        {
            const std::vector<float> d = rig.run("t_equilibrium", valid);
            std::size_t bad = 0;
            std::int64_t first = -1;
            std::vector<float> feq(q);
            for (std::uint32_t i = 0; i < kN; ++i) {
                host_equilibrium(lat, valid[i].rho, valid[i].u, feq.data());
                const float* o = &d[static_cast<std::size_t>(i) * ko + 7];
                bool ok = true;
                for (std::size_t k = 0; k < q; ++k) ok = ok && bits(o[k]) == bits(feq[k]);
                if (!ok && first < 0) first = i;
                bad += ok ? 0u : 1u;
            }
            INFO("equilibrium: first differing sample " << first);
            CHECK(bad == 0);
            double worst_m0 = 0.0, worst_m1 = 0.0;
            for (std::uint32_t i = 0; i < kN; ++i) {
                const float* o = &d[static_cast<std::size_t>(i) * ko + 7];
                double m0 = 0.0, m1[3] = {0.0, 0.0, 0.0};
                for (std::size_t k = 0; k < q; ++k) {
                    m0 += static_cast<double>(o[k]);
                    for (std::size_t a = 0; a < 3; ++a) m1[a] += static_cast<double>(lat.c[k][a]) * static_cast<double>(o[k]);
                }
                worst_m0 = std::max(worst_m0, std::fabs(m0 - (static_cast<double>(valid[i].rho) - 1.0)));
                for (std::size_t a = 0; a < 3; ++a)
                    worst_m1 = std::max(worst_m1, std::fabs(m1[a] - static_cast<double>(valid[i].rho) * static_cast<double>(valid[i].u[a])));
            }
            INFO("worst |sum feq - (rho - 1)| " << worst_m0 << ", worst |sum c feq - rho u| " << worst_m1);
            CHECK(worst_m0 <= 1e-6);
            CHECK(worst_m1 <= 1e-6);
            for (std::size_t k = 0; k < q; ++k) CHECK(d[7 + k] == 0.0f);
        }
    }
}
