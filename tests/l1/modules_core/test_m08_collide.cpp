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
#include "l1_device.hpp"
#include "m08_output.hpp"
#include "model/lattice/lattice.hpp"
#include "model/modules/registry.hpp"
#include "modules_root.hpp"

namespace be = turbolbm::backend;
using namespace turbolbm::model;

namespace {

constexpr std::uint32_t kN = 4096;
constexpr std::uint32_t kCsvSamples = 1024;
constexpr std::uint32_t kIn = 45;

struct Sample {
    float pop[19], feq[19], u[3], F[3], omega;
};

float uniform(std::mt19937& g, float lo, float hi) {
    const float x = static_cast<float>(g() >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * x;
}

std::vector<Sample> samples() {
    std::mt19937 g(20261117);
    std::vector<Sample> s(kN);
    for (std::uint32_t i = 0; i < kN; ++i) {
        Sample& x = s[i];
        if (i == 0) {
            std::memset(&x, 0, sizeof x);
            x.omega = 1.7f;
            continue;
        }
        for (float& p : x.pop) p = uniform(g, -0.1f, 0.1f);
        for (float& e : x.feq) e = uniform(g, -0.05f, 0.05f);
        for (float& u : x.u) u = uniform(g, -0.2f, 0.2f);
        for (float& f : x.F) f = uniform(g, -1e-3f, 1e-3f);
        x.omega = uniform(g, 0.2f, 1.95f);
    }
    return s;
}

struct Ref {
    double value[19];
    double scale[19];
};

Ref reference(const turbolbm::Lattice& lat, const Sample& s, bool force) {
    Ref r{};
    const double om = s.omega;
    const double c2 = 1.0 / 3.0, c4 = 1.0 / 9.0;
    double uf = 0.0;
    for (std::size_t a = 0; a < 3; ++a) uf += static_cast<double>(s.u[a]) * static_cast<double>(s.F[a]);
    for (std::size_t k = 0; k < 19; ++k) {
        double cu = 0.0, cf = 0.0;
        for (std::size_t a = 0; a < 3; ++a) {
            cu += lat.c[k][a] * static_cast<double>(s.u[a]);
            cf += lat.c[k][a] * static_cast<double>(s.F[a]);
        }
        const double Fi = force ? lat.w[k] / c4 * (cf * (cu + c2) - c2 * uf) : 0.0;
        const double pop = s.pop[k], feq = s.feq[k];
        const double relax = om * (pop - feq);
        const double src = (1.0 - om / 2.0) * Fi;
        r.value[k] = pop - relax + src;
        r.scale[k] = std::max({std::fabs(pop), std::fabs(om * pop), std::fabs(om * feq), std::fabs(src)});
    }
    return r;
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
    s += "    struct locals_f f;\n    f.update = true;\n    f.prescribed = false;\n    f.rho_w = 0.0f;\n    f.rho = 1.0f;\n";
    s += "    for (int a = 0; a < 3; a++) { f.j[a] = 0.0f; }\n";
    s += "    float F[3];\n";
    s += "    for (int k = 0; k < 19; k++) { f.pop[k] = in[i * 45u + (uint)k]; f.feq[k] = in[i * 45u + 19u + (uint)k]; }\n";
    s += "    for (int a = 0; a < 3; a++) { f.u[a] = in[i * 45u + 38u + (uint)a]; F[a] = in[i * 45u + 41u + (uint)a]; }\n";
    s += "    f.omega = in[i * 45u + 44u];\n";
    s += "    {\n" + fragment + "\n    }\n";
    s += "    for (int k = 0; k < 19; k++) out[i * 19u + (uint)k] = f.pop[k];\n}\n";
    return s;
}

std::vector<float> run(be::Program& prog, const std::string& kernel, const std::vector<Sample>& sm) {
    be::Device& dev = be::test_device();
    const std::uint32_t n = static_cast<std::uint32_t>(sm.size());
    std::vector<float> in(static_cast<std::size_t>(n) * kIn), out(static_cast<std::size_t>(n) * 19, -1.0f);
    for (std::uint32_t i = 0; i < n; ++i) {
        float* p = &in[static_cast<std::size_t>(i) * kIn];
        std::memcpy(p, sm[i].pop, 19 * sizeof(float));
        std::memcpy(p + 19, sm[i].feq, 19 * sizeof(float));
        std::memcpy(p + 38, sm[i].u, 3 * sizeof(float));
        std::memcpy(p + 41, sm[i].F, 3 * sizeof(float));
        p[44] = sm[i].omega;
    }
    auto bin = dev.allocate(be::BufferDesc{in.size() * sizeof(float), false, false});
    auto bout = dev.allocate(be::BufferDesc{out.size() * sizeof(float), false, false});
    auto q = dev.queue();
    q->write(*bin, 0, in.size() * sizeof(float), in.data()).wait();
    q->write(*bout, 0, out.size() * sizeof(float), out.data()).wait();
    be::Kernel& k = prog.kernel(kernel);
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

}

TEST_CASE("srt collision with Guo forcing: device fragments against the double reference") {
    const turbolbm::Lattice& lat = turbolbm::lattice("d3q19");
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());
    const Module* m = reg.find("collision.srt");
    REQUIRE_MESSAGE(m != nullptr, "modules/<group>/collision.srt is not there yet");
    const char* files[2] = {"srt_collide.clh", "srt_collide_noforce.clh"};
    std::string frag[2];
    for (int i = 0; i < 2; ++i) {
        const auto it = m->fragment_text.find(files[i]);
        REQUIRE_MESSAGE(it != m->fragment_text.end(), "collision.srt: no fragment " << files[i]);
        frag[i] = it->second;
    }
    const std::string names[2] = {"t_collide", "t_collide_noforce"};
    std::string text(be::portability_prologue());
    text += tables(lat);
    text += "struct locals_f { bool update; float pop[19]; float rho_w; float rho; float j[3]; float u[3]; bool prescribed; float feq[19]; float omega; };\n";
    std::vector<be::KernelSignature> sigs;
    for (int i = 0; i < 2; ++i) {
        text += test_kernel(names[i], frag[i]);
        sigs.push_back({names[i], {{"in", turbolbm::ArgType::buffer_const}, {"out", turbolbm::ArgType::buffer}, {"count", turbolbm::ArgType::u32}}});
    }
    const auto prog = be::test_device().build(text, sigs, be::BuildOptions{});

    const std::vector<Sample> sm = samples();
    turbolbm_m08::Csv csv({"force", "sample", "k", "omega", "device", "reference", "scale", "error_ulp"});

    for (const bool force : {true, false}) {
        INFO("fragment " << (force ? "srt_collide.clh (Guo force)" : "srt_collide_noforce.clh"));
        const std::vector<float> d = run(*prog, force ? "t_collide" : "t_collide_noforce", sm);
        std::size_t over = 0;
        double worst = 0.0;
        for (std::uint32_t i = 0; i < kN; ++i) {
            const Ref r = reference(lat, sm[i], force);
            for (std::size_t k = 0; k < 19; ++k) {
                const float dev = d[static_cast<std::size_t>(i) * 19 + k];
                const float scale = static_cast<float>(r.scale[k]);
                const double ulp = scale > 0.0f ? static_cast<double>(std::nextafter(scale, std::numeric_limits<float>::infinity()) - scale) : 0.0;
                const double err = std::fabs(static_cast<double>(dev) - r.value[k]);
                const double e_ulp = ulp > 0.0 ? err / ulp : (err == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
                worst = std::max(worst, e_ulp);
                over += e_ulp <= 4.0 ? 0u : 1u;
                if (i < kCsvSamples) csv.row({force ? 1.0 : 0.0, static_cast<double>(i), static_cast<double>(k), sm[i].omega, dev, r.value[k], scale, e_ulp});
            }
        }
        INFO("worst error " << worst << " ulp of the largest term");
        CHECK(over == 0);
        for (std::size_t k = 0; k < 19; ++k) CHECK(d[k] == 0.0f);
    }
    csv.write(turbolbm_m08::output_dir("core_collide") / "core_collide.csv");
}
