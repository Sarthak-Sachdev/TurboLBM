#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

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

}

TEST_CASE("A4 Appendix A assembles: the six core modules give fused_main_lean and fused_main_writing") {
    ModuleRegistry reg;
    reg.load_tree(turbolbm_m08::modules_root());

    ModelConfig cfg;
    cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
    cfg.storage["f"] = Elem::f32;
    cfg.flavours = {Flavour::lean, Flavour::writing};
    cfg.block = BlockGeometry{{8, 6, 4}, {false, false, false}, 0};
    cfg.derived_outputs = {"rho", "u"};
    cfg.params["omega"] = ParamValue{{1.7}, false};

    const auto fe = make_front_end(cfg);
    AssemblerHooks hooks;
    hooks.streaming = [](std::string_view n) -> const StreamingGenerator* { return n == "streaming.inplace" ? &inplace_streaming() : nullptr; };
    hooks.fragments = [](std::string_view n) -> const FragmentGenerator* { return n == "field_write" ? &field_write_generator() : nullptr; };
    hooks.front = fe.get();

    const ProgramSource ps = assemble_with(reg, cfg, hooks);

    std::vector<std::string> names;
    for (const KernelInfo& k : ps.kernels) names.push_back(k.name);
    std::sort(names.begin(), names.end());
    CHECK(names == std::vector<std::string>{"fused_main_lean", "fused_main_writing"});

    struct Frag { const char* module; const char* file; };
    const Frag frags[] = {{"boundary.wall", "wall_guard.clh"},   {"lattice.d3q19", "moments.clh"},   {"force.uniform", "uniform_force.clh"},
                          {"lattice.d3q19", "velocity.clh"},     {"lattice.d3q19", "equilibrium.clh"}, {"collision.srt", "srt_rate.clh"},
                          {"collision.srt", "srt_collide.clh"}};
    for (const char* kname : {"fused_main_lean", "fused_main_writing"}) {
        const std::string k = kernel_text(ps.text, kname);
        for (const Frag& f : frags) {
            const std::string marker = std::string("/* ") + f.module + ": " + f.file + " */";
            INFO(kname << ": " << marker);
            CHECK(count_of(k, marker) == 1);
            const Module* m = reg.find(f.module);
            REQUIRE(m != nullptr);
            CHECK(marker_followed_by(k, marker, m->fragment_text.at(f.file)));
        }
    }

    CHECK(ps.text.find("_noforce") == std::string::npos);
    CHECK(ps.text.find("srt_collide_noforce") == std::string::npos);

    CHECK(count_of(ps.text, "void f_feq_from_moments(") == 1);

    CHECK(count_of(kernel_text(ps.text, "fused_main_writing"), "FIELD_WRITE(rho, n, f.rho);") == 1);
    CHECK(count_of(kernel_text(ps.text, "fused_main_lean"), "FIELD_WRITE(rho, n, f.rho);") == 0);
    CHECK(count_of(kernel_text(ps.text, "fused_main_lean"), "FIELD_WRITE_C(u") == 0);

    const Module built = output_fields_module(cfg, "f");
    const Module* parsed = reg.find("output.fields");
    REQUIRE(parsed != nullptr);
    REQUIRE(parsed->fragments.size() == 1);
    REQUIRE(built.fragments.size() == 1);
    const FragmentDecl& a = parsed->fragments[0];
    const FragmentDecl& b = built.fragments[0];
    CHECK(a.id == b.id);
    CHECK(a.stage == b.stage);
    CHECK(a.set == b.set);
    CHECK(a.file == b.file);
    CHECK(a.when == b.when);
    CHECK(a.flavours == b.flavours);
    CHECK(a.after == b.after);
    CHECK(a.before == b.before);
    const auto txt = [](const std::vector<Access>& v) {
        std::vector<std::string> o;
        for (const Access& x : v) o.push_back(x.text);
        return o;
    };
    CHECK(txt(a.reads) == txt(b.reads));
    CHECK(txt(a.writes) == txt(b.writes));
    CHECK(parsed->generator == built.generator);
}
