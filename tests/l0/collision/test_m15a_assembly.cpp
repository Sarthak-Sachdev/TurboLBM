#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "m15a_assemble.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;
using turbolbm_m15a::build;
using turbolbm_m15a::Built;

namespace {

using turbolbm::test::count_of;

std::vector<std::string> trimmed_lines(const std::string& t) {
    std::vector<std::string> out;
    std::size_t b = 0;
    while (b <= t.size()) {
        std::size_t e = t.find('\n', b);
        if (e == std::string::npos) e = t.size();
        const std::string l = t.substr(b, e - b);
        const auto first = l.find_first_not_of(" \t\r");
        if (first != std::string::npos) out.push_back(l.substr(first, l.find_last_not_of(" \t\r") - first + 1));
        b = e + 1;
    }
    return out;
}

std::string kernel_text(const std::string& program, const std::string& name) {
    const std::size_t b = program.find("KERNEL void " + name + "(");
    REQUIRE_MESSAGE(b != std::string::npos, "no kernel " << name);
    const std::size_t e = program.find("KERNEL void ", b + 1);
    return program.substr(b, e == std::string::npos ? std::string::npos : e - b);
}

bool marker_followed_by(const std::string& kernel, const std::string& marker, const std::string& body) {
    const std::vector<std::string> k = trimmed_lines(kernel), b = trimmed_lines(body);
    for (std::size_t i = 0; i < k.size(); ++i) {
        if (k[i].find(marker) == std::string::npos) continue;
        if (i + 1 + b.size() > k.size()) continue;
        bool all = true;
        for (std::size_t j = 0; j < b.size() && all; ++j) all = k[i + 1 + j] == b[j];
        if (all) return true;
    }
    return false;
}

struct Frag {
    const char* module;
    const char* file;
};

std::string marker(const Frag& f) { return std::string("/* ") + f.module + ": " + f.file + " */"; }

void check_kernel(const Built& b, const std::string& kname, const std::vector<Frag>& want, const std::vector<Frag>& absent) {
    const std::string k = kernel_text(b.ps.text, kname);
    std::size_t last = 0;
    for (const Frag& f : want) {
        const std::string m = marker(f);
        INFO(kname << ": " << m);
        CHECK(count_of(k, m) == 1);
        const Module* mod = b.reg.find(f.module);
        REQUIRE(mod != nullptr);
        CHECK(marker_followed_by(k, m, mod->fragment_text.at(f.file)));
        const std::size_t at = k.find(m);
        REQUIRE(at != std::string::npos);
        CHECK_MESSAGE(at >= last, m << " is out of order");
        last = at;
    }
    for (const Frag& f : absent) {
        INFO(kname << ": " << marker(f));
        CHECK(count_of(k, marker(f)) == 0);
    }
}

constexpr Frag kTrtRate{"collision.trt", "trt_rate.clh"};
constexpr Frag kTrtCollide{"collision.trt", "trt_collide.clh"};
constexpr Frag kTrtCollideNf{"collision.trt", "trt_collide_noforce.clh"};
constexpr Frag kSrtRate{"collision.srt", "srt_rate.clh"};
constexpr Frag kSrtCollide{"collision.srt", "srt_collide.clh"};
constexpr Frag kSrtCollideNf{"collision.srt", "srt_collide_noforce.clh"};
constexpr Frag kSmag{"subgrid.smagorinsky", "smagorinsky.clh"};
constexpr Frag kSmagNf{"subgrid.smagorinsky", "smagorinsky_noforce.clh"};
constexpr Frag kNuT{"subgrid.nu_t", "nu_t.clh"};

std::vector<std::string> kernel_names(const Built& b) {
    std::vector<std::string> names;
    for (const KernelInfo& k : b.ps.kernels) names.push_back(k.name);
    std::sort(names.begin(), names.end());
    return names;
}

const std::vector<std::string> kTwo = {"fused_main_lean", "fused_main_writing"};

}

TEST_CASE("assembly: TRT alone, with and without force.uniform") {
    for (const bool force : {true, false}) {
        INFO("force.uniform " << force);
        const auto b = build({"collision.trt"}, force);
        CHECK(kernel_names(*b) == kTwo);
        for (const char* kname : {"fused_main_lean", "fused_main_writing"}) {
            check_kernel(*b, kname, {kTrtRate, force ? kTrtCollide : kTrtCollideNf},
                         {force ? kTrtCollideNf : kTrtCollide, kSrtRate, kSrtCollide, kSrtCollideNf, kSmag, kSmagNf, kNuT});
        }
        CHECK(b->ps.text.find(force ? "trt_collide_noforce" : "keep_p") == std::string::npos);
        CHECK(b->ps.text.find("smagorinsky") == std::string::npos);
        CHECK(b->ps.text.find("nu_t") == std::string::npos);
    }
}

TEST_CASE("assembly: SRT with the subgrid model, stage 9 order rate then subgrid, force variants as SRT") {
    for (const bool force : {true, false}) {
        INFO("force.uniform " << force);
        const auto b = build({"collision.srt", "subgrid.smagorinsky"}, force);
        CHECK(kernel_names(*b) == kTwo);
        for (const char* kname : {"fused_main_lean", "fused_main_writing"}) {
            check_kernel(*b, kname, {kSrtRate, force ? kSmag : kSmagNf, force ? kSrtCollide : kSrtCollideNf},
                         {force ? kSmagNf : kSmag, force ? kSrtCollideNf : kSrtCollide, kTrtRate, kNuT});
        }
        CHECK(b->ps.text.find("nu_t") == std::string::npos);
    }
}

TEST_CASE("assembly: TRT with the subgrid model and nu_t, stage 9 order rate, subgrid, nu_t; nu_t only in the writing kernel") {
    for (const bool force : {true, false}) {
        INFO("force.uniform " << force);
        const auto b = build({"collision.trt", "subgrid.smagorinsky", "subgrid.nu_t"}, force);
        CHECK(kernel_names(*b) == kTwo);

        const Frag smag = force ? kSmag : kSmagNf;
        const Frag collide = force ? kTrtCollide : kTrtCollideNf;
        check_kernel(*b, "fused_main_writing", {kTrtRate, smag, kNuT, collide}, {force ? kSmagNf : kSmag, force ? kTrtCollideNf : kTrtCollide, kSrtRate});
        check_kernel(*b, "fused_main_lean", {kTrtRate, smag, collide}, {kNuT, force ? kSmagNf : kSmag, force ? kTrtCollideNf : kTrtCollide, kSrtRate});

        const std::string writing = kernel_text(b->ps.text, "fused_main_writing");
        const std::string lean = kernel_text(b->ps.text, "fused_main_lean");
        CHECK(count_of(writing, "FIELD_WRITE(nu_t, n, ") == 1);
        CHECK(count_of(lean, "FIELD_WRITE(nu_t") == 0);
        CHECK(count_of(lean, "nu_t") == 0);
        CHECK(count_of(writing, "FIELD_WRITE(rho, n, f.rho);") == 1);
        CHECK(count_of(lean, "FIELD_WRITE(rho, n, f.rho);") == 0);
    }
}

TEST_CASE("assembly: the module order the user gives does not change the stage 9 order") {
    const auto a = build({"subgrid.nu_t", "subgrid.smagorinsky", "collision.trt"}, true);
    const std::string k = kernel_text(a->ps.text, "fused_main_writing");
    const std::size_t r = k.find(marker(kTrtRate)), s = k.find(marker(kSmag)), n = k.find(marker(kNuT)), c = k.find(marker(kTrtCollide));
    REQUIRE(r != std::string::npos);
    REQUIRE(s != std::string::npos);
    REQUIRE(n != std::string::npos);
    REQUIRE(c != std::string::npos);
    CHECK(r < s);
    CHECK(s < n);
    CHECK(n < c);
}
