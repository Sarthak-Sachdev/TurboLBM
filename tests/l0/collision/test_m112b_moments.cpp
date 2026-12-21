#include <doctest/doctest.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "m15b_assemble.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

using turbolbm::test::count_of;

std::string kernel_text(const std::string& program, const std::string& name) {
    const std::size_t b = program.find("KERNEL void " + name + "(");
    REQUIRE_MESSAGE(b != std::string::npos, "no kernel " << name);
    const std::size_t e = program.find("KERNEL void ", b + 1);
    return program.substr(b, e == std::string::npos ? std::string::npos : e - b);
}

std::string marker(const std::string& module, const std::string& file) { return "/* " + module + ": " + file + " */"; }

struct Assembled {
    turbolbm_m15b::Built built;
    std::string moments;
};

std::unique_ptr<Assembled> assemble_three(const std::vector<std::string>& ops, bool force) {
    auto a = std::make_unique<Assembled>();
    a->built.reg.load_tree(turbolbm_m08::modules_root());
    a->built.cfg = turbolbm_m15b::make_config("d3q19", ops, force, std::nullopt);
    a->built.cfg.flavours = {Flavour::lean, Flavour::writing, Flavour::moments_only};
    a->built.cfg.params["omega"] = ParamValue{{1.6}, false};
    a->built.ps = turbolbm_m15b::assemble_config(a->built.reg, a->built.cfg);
    a->moments = kernel_text(a->built.ps.text, "fused_main_moments");
    return a;
}

}

TEST_CASE("moments-only kernel with the subgrid model: SRT, subgrid fragment present with subgrid.nu_t and no collide fragment, absent without") {
    for (const bool force : {false, true}) {
        INFO("force.uniform " << force);
        const std::string file = force ? "smagorinsky.clh" : "smagorinsky_noforce.clh";
        const std::string sub = marker("subgrid.smagorinsky", file);
        const std::string other_sub = marker("subgrid.smagorinsky", force ? "smagorinsky_noforce.clh" : "smagorinsky.clh");
        {
            const auto a = assemble_three({"collision.srt", "subgrid.smagorinsky", "subgrid.nu_t"}, force);
            CHECK(count_of(a->moments, sub) == 1);
            CHECK(count_of(a->moments, other_sub) == 0);
            const Module* mod = a->built.reg.find("subgrid.smagorinsky");
            REQUIRE(mod != nullptr);
            const std::string& body = mod->fragment_text.at(file);
            REQUIRE_FALSE(body.empty());
            CHECK(a->moments.find("f.omega = P.omega * (tau0 / tau);") != std::string::npos);
            CHECK(count_of(a->moments, marker("collision.srt", "srt_collide.clh")) == 0);
            CHECK(count_of(a->moments, marker("collision.srt", "srt_collide_noforce.clh")) == 0);
            const std::string writing = kernel_text(a->built.ps.text, "fused_main_writing");
            CHECK(count_of(writing, marker("collision.srt", force ? "srt_collide.clh" : "srt_collide_noforce.clh")) == 1);
        }
        {
            const auto a = assemble_three({"collision.srt", "subgrid.smagorinsky"}, force);
            CHECK(count_of(a->moments, sub) == 0);
            CHECK(count_of(a->moments, marker("collision.srt", "srt_collide.clh")) + count_of(a->moments, marker("collision.srt", "srt_collide_noforce.clh")) == 0);
            CHECK(count_of(a->moments, "nu_t") == 0);
        }
    }
}

TEST_CASE("moments-only kernel with the subgrid model: TRT, nu_t.clh after the subgrid text, absent without subgrid.nu_t") {
    for (const bool force : {false, true}) {
        INFO("force.uniform " << force);
        const std::string sub = marker("subgrid.smagorinsky", force ? "smagorinsky.clh" : "smagorinsky_noforce.clh");
        const std::string nut = marker("subgrid.nu_t", "nu_t.clh");
        {
            const auto a = assemble_three({"collision.trt", "subgrid.smagorinsky", "subgrid.nu_t"}, force);
            CHECK(count_of(a->moments, sub) == 1);
            CHECK(count_of(a->moments, nut) == 1);
            const std::size_t s = a->moments.find(sub), n = a->moments.find(nut);
            REQUIRE(s != std::string::npos);
            REQUIRE(n != std::string::npos);
            CHECK(s < n);
            const Module* mod = a->built.reg.find("subgrid.nu_t");
            REQUIRE(mod != nullptr);
            const std::string& body = mod->fragment_text.at("nu_t.clh");
            REQUIRE_FALSE(body.empty());
            const std::size_t first = body.find_first_not_of(" \t\r\n");
            REQUIRE(first != std::string::npos);
            const std::string head = body.substr(first, body.find('\n', first) - first);
            CHECK(a->moments.find(head, n) != std::string::npos);
            CHECK(count_of(a->moments, marker("collision.trt", "trt_collide.clh")) == 0);
            CHECK(count_of(a->moments, marker("collision.trt", "trt_collide_noforce.clh")) == 0);
        }
        {
            const auto a = assemble_three({"collision.trt", "subgrid.smagorinsky"}, force);
            CHECK(count_of(a->moments, sub) == 0);
            CHECK(count_of(a->moments, "nu_t") == 0);
        }
    }
}
