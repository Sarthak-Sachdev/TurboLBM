#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "model/model.hpp"
#include "model/registry/registry.hpp"
#include "sim/core/schedule.hpp"
#include "sim/scheduler/describe.hpp"
#include "sim/scheduler/graph.hpp"

using namespace turbolbm_m17b;

namespace {

namespace sm = turbolbm::sim;
using turbolbm::ArgType;

const char* kPrescribedText =
    "if (CELL_KIND(celltype) == KIND_EQUILIBRIUM) {\n"
    "    f.rho = FIELD_READ(rho, n);\n"
    "    f.u[0] = FIELD_READ_C(u, n, 0);\n"
    "    f.u[1] = FIELD_READ_C(u, n, 1);\n"
    "    f.u[2] = (DIM == 3) ? FIELD_READ_C(u, n, 2) : 0.0f;\n"
    "    f.prescribed = true;\n"
    "}\n";

const char* kPrescribedToml =
    "[module]\nname = \"test.prescribed\"\nrequires = [\"boundary.wall\", \"velocity:f\"]\n\n[[fragment]]\nstage = \"moments\"\nset = \"f\"\nfile = \"equilibrium_moments.clh\"\n"
    "after = [\"lattice.d2q9\", \"lattice.d3q15\", \"lattice.d3q19\", \"lattice.d3q27\"]\nreads = [\"celltype\", \"rho\", \"u\"]\nwrites = [\"f.rho\", \"f.u\", \"f.prescribed\"]\n";

std::string force_toml(const std::string& name, const std::string& reads) {
    return "[module]\nname = \"" + name + "\"\nprovides = [\"force:f\"]\n\n[[fragment]]\nstage = \"force\"\nset = \"f\"\nfile = \"frag.clh\"\nreads = [" + reads + "]\nwrites = [\"F\"]\n";
}

enum class Mix { uniform, stat, both_prescribed };

const char* mix_name(Mix m) { return m == Mix::uniform ? "(i) force.uniform" : (m == Mix::stat ? "(ii) force.static" : "(iii) both and test.prescribed"); }

md::ModelConfig config_mix(const Lat& lat, const char* streaming, md::WallMode wall, Mix mix) {
    md::ModelConfig c = config(lat, streaming, md::WallMode::one_step);
    c.wall = wall;
    c.modules.erase(std::find(c.modules.begin(), c.modules.end(), "force.uniform"));
    std::vector<std::string> add;
    if (mix != Mix::stat) add.push_back("force.uniform");
    if (mix != Mix::uniform) add.push_back("force.static");
    if (mix == Mix::both_prescribed) add.push_back("test.prescribed");
    c.modules.insert(std::find(c.modules.begin(), c.modules.end(), "output.fields"), add.begin(), add.end());
    return c;
}

std::vector<std::string> trimmed_lines(const std::string& text) {
    std::vector<std::string> out;
    for (const std::string& l : split_lines(text)) {
        const std::string t = trim(l);
        if (!t.empty()) out.push_back(t);
    }
    return out;
}

std::vector<std::string> expected_body(const Lat& lat, Mix mix) {
    std::vector<std::string> e;
    e.push_back("const celltype_t celltype = FIELD_READ(celltype, n);");
    e.push_back("if (!f_is_updated(celltype)) return;");
    e.push_back("struct locals_f f;");
    e.push_back("f.prescribed = false;");
    e.push_back("f.rho = FIELD_READ(rho, n);");
    if (mix == Mix::both_prescribed) {
        e.push_back("{ /* test.prescribed: equilibrium_moments.clh */");
        for (const std::string& l : trimmed_lines(kPrescribedText)) e.push_back(l);
        e.push_back("}");
        e.push_back("if (f.prescribed) return;");
    }
    e.push_back("float F[3] = { 0.0f, 0.0f, 0.0f };");
    if (mix != Mix::stat) {
        e.push_back("{ /* force.uniform: uniform_force.clh */");
        for (int a = 0; a < 3; ++a) e.push_back("F[" + std::to_string(a) + "] += P.body_force[" + std::to_string(a) + "];");
        e.push_back("}");
    }
    if (mix != Mix::uniform) {
        e.push_back("{ /* force.static: static_force.clh */");
        for (int a = 0; a < 3; ++a) e.push_back("F[" + std::to_string(a) + "] += FIELD_READ_C(force_static, n, " + std::to_string(a) + ");");
        e.push_back("}");
    }
    const std::uint64_t cells = static_cast<std::uint64_t>(lat.owned[0]) * lat.owned[1] * lat.owned[2];
    for (std::uint32_t a = 0; a < lat.dim; ++a) {
        const std::string s = std::to_string(a) + " * " + std::to_string(cells) + "ul + (ulong)n";
        e.push_back("fld_u_st(fld_u, (ulong)" + s + ", fld_u_ld(fld_u, (ulong)" + s + ") - F[" + std::to_string(a) + "] / (2.0f * f.rho));");
    }
    e.push_back("}");
    return e;
}

struct ExpectedArg {
    std::string name;
    ArgType type;
    md::ArgSource::Kind kind;
    std::string src;
    std::uint32_t component;
};

std::vector<ExpectedArg> expected_args(Mix mix) {
    using K = md::ArgSource::Kind;
    std::vector<ExpectedArg> a;
    a.push_back({"fld_celltype", ArgType::buffer_const, K::field, "celltype", 0});
    if (mix != Mix::uniform) a.push_back({"fld_force_static", ArgType::buffer_const, K::field, "force_static", 0});
    a.push_back({"fld_rho", ArgType::buffer_const, K::field, "rho", 0});
    a.push_back({"fld_u", ArgType::buffer, K::field, "u", 0});
    if (mix != Mix::stat)
        for (std::uint32_t c = 0; c < 3; ++c) a.push_back({"p_body_force_" + std::to_string(c), ArgType::f32, K::param, "body_force", c});
    return a;
}

std::vector<std::string> names_of(const std::vector<sm::ScheduledPass>& v) {
    std::vector<std::string> n;
    for (const sm::ScheduledPass& p : v) n.push_back(p.name);
    return n;
}

}

TEST_CASE("preparation kernel: text, place and KernelInfo, D2Q9 and D3Q19, both streaming modules, three force mixes") {
    const ParsedModule prescribed(kPrescribedToml, {{"equilibrium_moments.clh", kPrescribedText}});
    const md::ModuleRegistry reg = registry_with({&prescribed.module});
    for (const Lat* lat : {&kD2Q9, &kD3Q19}) {
        for (const char* streaming : {"streaming.inplace", "streaming.two_array"}) {
            for (const md::WallMode wall : {md::WallMode::one_step, md::WallMode::implicit}) {
                for (const Mix mix : {Mix::uniform, Mix::stat, Mix::both_prescribed}) {
                    INFO(lat->module << " " << streaming << " " << wall_name(wall) << " " << mix_name(mix));
                    const md::ProgramSource ps = md::assemble(reg, config_mix(*lat, streaming, wall, mix));

                    CHECK(count_of(ps.text, "KERNEL void prepare_f(") == 1);
                    CHECK(count_of(ps.text, "/* ==== kernel prepare_f ==== */") == 1);
                    REQUIRE_FALSE(ps.kernels.empty());
                    CHECK(ps.kernels.back().name == "prepare_f");
                    std::size_t named = 0;
                    for (const md::KernelInfo& k : ps.kernels) named += k.name == "prepare_f" ? 1u : 0u;
                    CHECK(named == 1);
                    REQUIRE(ps.text.size() > 2);
                    CHECK(ps.text.substr(ps.text.size() - 2) == "}\n");
                    const std::size_t marker = ps.text.find("/* ==== kernel prepare_f ==== */");
                    REQUIRE(marker != std::string::npos);
                    CHECK(ps.text.find("KERNEL void", marker + 1) == ps.text.find("KERNEL void prepare_f("));
                    CHECK(ps.text.rfind("/* ==== kernel", std::string::npos) == marker);
                    CHECK(ps.text.find("KERNEL void view_incoming_f(") < marker);
                    CHECK(ps.text.find("KERNEL void activate_f(") < marker);
                    CHECK(ps.text.find("KERNEL void refile_f(") < marker);

                    const std::string k = kernel_text(ps, "prepare_f");
                    const std::vector<std::string> lines = trimmed_lines(k);
                    const auto at = std::find(lines.begin(), lines.end(), "const celltype_t celltype = FIELD_READ(celltype, n);");
                    REQUIRE(at != lines.end());
                    CHECK(std::vector<std::string>(at, lines.end()) == expected_body(*lat, mix));
                    CHECK((count_of(k, "if (f.prescribed) return;") == 1) == (mix == Mix::both_prescribed));
                    CHECK((count_of(k, "F[2] / (2.0f * f.rho)") == 1) == (lat->dim == 3));

                    const md::KernelInfo* info = nullptr;
                    for (const md::KernelInfo& ki : ps.kernels)
                        if (ki.name == "prepare_f") info = &ki;
                    REQUIRE(info != nullptr);
                    CHECK(info->instance == "prepare");
                    CHECK((info->role == md::KernelRole::pass));
                    const std::vector<ExpectedArg> want = expected_args(mix);
                    REQUIRE(info->args.size() == want.size());
                    for (std::size_t i = 0; i < want.size(); ++i) {
                        INFO("argument " << i << " " << want[i].name);
                        CHECK(info->args[i].name == want[i].name);
                        CHECK((info->args[i].type == want[i].type));
                        CHECK((info->args[i].src.kind == want[i].kind));
                        CHECK(info->args[i].src.name == want[i].src);
                        CHECK(info->args[i].src.component == want[i].component);
                    }
                }
            }
        }
    }
}

TEST_CASE("preparation record: both schedules list wall_adjacent_tag, prepare, init (in place) and prepare, init (reference); describe() names prepare before init") {
    const md::ModuleRegistry reg = registry_with();
    for (const Lat* lat : {&kD2Q9, &kD3Q19}) {
        for (const char* streaming : {"streaming.inplace", "streaming.two_array"}) {
            INFO(lat->module << " " << streaming);
            const md::ModelConfig cfg = config(*lat, streaming, md::WallMode::one_step);
            const md::ProgramSource source = md::assemble(reg, cfg);
            const md::ActiveSet active = md::resolve(reg, cfg.modules);
            const bool in_place = std::string(streaming) == "streaming.inplace";
            const std::vector<std::string> want = in_place ? std::vector<std::string>{"wall_adjacent_tag", "prepare", "init"} : std::vector<std::string>{"prepare", "init"};

            const sm::Schedule proto = sm::prototype_schedule(source, active, cfg);
            sm::Schedule computed = sm::make_schedule(sm::program_graph(reg, cfg), sm::ScheduleOptions{});
            sm::bind_kernels(computed, source);
            for (const sm::Schedule* s : std::vector<const sm::Schedule*>{&proto, &computed}) {
                std::vector<std::string> got;
                for (const std::string& n : names_of(s->setup))
                    if (n == "wall_adjacent_tag" || n == "prepare" || n == "init") got.push_back(n);
                CHECK(got == want);
                for (const sm::ScheduledPass& p : s->setup)
                    if (p.name == "prepare") {
                        CHECK(p.kernel == "prepare_f");
                        CHECK(p.domain == "cells");
                        CHECK(std::find(p.writes.begin(), p.writes.end(), "u") != p.writes.end());
                    }
            }

            const md::ModelRegistry mreg = md::build_registry(active, cfg);
            const std::string text = sm::describe(computed, mreg, cfg);
            const std::vector<std::string> dl = split_lines(text);
            std::size_t fin = dl.size(), prep = dl.size(), init = dl.size(), step = dl.size();
            for (std::size_t i = 0; i < dl.size(); ++i) {
                if (dl[i].rfind("finalisation:", 0) == 0) fin = i;
                if (fin < dl.size() && step == dl.size() && dl[i].rfind("step class", 0) == 0) step = i;
                if (fin < dl.size() && i > fin && step == dl.size()) {
                    if (has(dl[i], "prepare") && prep == dl.size()) prep = i;
                    if (has(dl[i], "init") && init == dl.size()) init = i;
                }
            }
            REQUIRE(fin < dl.size());
            REQUIRE(prep < dl.size());
            REQUIRE(init < dl.size());
            CHECK(prep < init);
        }
    }
}

TEST_CASE("without a force module there is no prepare record, kernel or section") {
    const md::ModuleRegistry reg = registry_with();
    for (const Lat* lat : {&kD2Q9, &kD3Q19}) {
        for (const char* streaming : {"streaming.inplace", "streaming.two_array"}) {
            INFO(lat->module << " " << streaming);
            md::ModelConfig cfg = config(*lat, streaming, md::WallMode::one_step);
            cfg.modules.erase(std::find(cfg.modules.begin(), cfg.modules.end(), "force.uniform"));
            const md::ProgramSource ps = md::assemble(reg, cfg);
            CHECK(ps.text.find("prepare") == std::string::npos);
            for (const md::KernelInfo& k : ps.kernels) CHECK(k.name.rfind("prepare", 0) != 0);
            const md::ActiveSet active = md::resolve(reg, cfg.modules);
            const sm::Schedule proto = sm::prototype_schedule(ps, active, cfg);
            const std::vector<std::string> setup_names = names_of(proto.setup);
            CHECK(std::find(setup_names.begin(), setup_names.end(), "prepare") == setup_names.end());
        }
    }
}

TEST_CASE("a fused instance named prepare is refused like the other reserved names") {
    const md::ModuleRegistry reg = registry_with();
    const auto refused = [&](const char* name) {
        md::ModelConfig cfg = config(kD2Q9, "streaming.inplace", md::WallMode::one_step);
        cfg.instances = {md::FusedInstance{name, {"f"}}};
        try {
            md::assemble(reg, cfg);
        } catch (const md::AssemblyError& e) {
            return e;
        }
        FAIL("instance '" << name << "' was accepted");
        return md::AssemblyError(md::ErrorCode::E_MANIFEST, "", "", {}, "");
    };
    const md::AssemblyError init = refused("init");
    const md::AssemblyError prepare = refused("prepare");
    CHECK(prepare.code() == init.code());
    CHECK(prepare.requirement() == init.requirement());
    CHECK(prepare.module() == "prepare");
    const std::string w = prepare.what();
    CHECK(w.find("prepare") != std::string::npos);
    CHECK(w.find("reserved") != std::string::npos);
}

TEST_CASE("a stage-5 fragment that reads what the preparation does not have is refused with E_ACCESS_FORM naming module, fragment and access; one that reads f.rho is accepted") {
    struct Bad {
        const char* module;
        const char* reads;
        const char* text;
        const char* access;
    };
    const Bad bad[] = {
        {"test.force_j", "\"f.j\"", "F[0] += f.j[0];\n", "f.j"},
        {"test.force_nb", "\"nb\"", "for (int k = 1; k < Q; k++) {\n    const index_t m16_y = nb[OPP[k]];\n    if (m16_y == n) { }\n}\n", "nb"},
    };
    for (const Bad& b : bad) {
        INFO(b.module);
        const ParsedModule pm(force_toml(b.module, b.reads), {{"frag.clh", b.text}});
        const md::ModuleRegistry reg = registry_with({&pm.module});
        md::ModelConfig cfg = config(kD2Q9, "streaming.inplace", md::WallMode::one_step);
        cfg.modules.erase(std::find(cfg.modules.begin(), cfg.modules.end(), "force.uniform"));
        cfg.modules.insert(std::find(cfg.modules.begin(), cfg.modules.end(), "output.fields"), std::string(b.module));
        try {
            md::assemble(reg, cfg);
            FAIL("accepted: " << b.module);
        } catch (const md::AssemblyError& e) {
            CHECK(e.code() == md::ErrorCode::E_ACCESS_FORM);
            CHECK(e.requirement() == "CORE-35");
            CHECK(e.module() == b.module);
            const std::string w = e.what();
            CHECK(w.find(b.module) != std::string::npos);
            CHECK(w.find("frag") != std::string::npos);
            CHECK(w.find(b.access) != std::string::npos);
        }
    }
    {
        const ParsedModule pm(force_toml("test.force_rho", "\"f.rho\""), {{"frag.clh", "F[0] += f.rho * 0.0f;\n"}});
        const md::ModuleRegistry reg = registry_with({&pm.module});
        md::ModelConfig cfg = config(kD2Q9, "streaming.inplace", md::WallMode::one_step);
        cfg.modules.erase(std::find(cfg.modules.begin(), cfg.modules.end(), "force.uniform"));
        cfg.modules.insert(std::find(cfg.modules.begin(), cfg.modules.end(), "output.fields"), std::string("test.force_rho"));
        md::ProgramSource ps;
        REQUIRE_NOTHROW(ps = md::assemble(reg, cfg));
        const std::string k = kernel_text(ps, "prepare_f");
        CHECK(has(k, "{ /* test.force_rho: frag.clh */"));
        CHECK(has(k, "F[0] += f.rho * 0.0f;"));
    }
}
