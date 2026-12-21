#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "../../common/text_rules.hpp"
#include "../modules_core/modules_root.hpp"
#include "base/error.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/field_write.hpp"
#include "model/assembler/front_end.hpp"
#include "model/gen_streaming/inplace.hpp"
#include "model/model.hpp"
#include "model/modules/errors.hpp"
#include "model/modules/registry.hpp"
#include "model/program/program.hpp"

#include "sim/core/schedule.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

struct Rig {
    ModuleRegistry reg;
    ModelConfig cfg;

    explicit Rig(std::array<std::uint32_t, 3> owned = {8, 6, 4}) {
        reg.load_tree(turbolbm_m08::modules_root());
        cfg.modules = {"lattice.d3q19", "streaming.inplace", "boundary.wall", "collision.srt", "force.uniform", "output.fields"};
        cfg.storage["f"] = Elem::f32;
        cfg.wall = WallMode::one_step;
        cfg.flavours = {Flavour::lean, Flavour::writing};
        cfg.block = BlockGeometry{owned, {false, false, false}, 0};
        cfg.derived_outputs = {"rho", "u"};
        cfg.params["omega"] = ParamValue{{1.7}, false};
    }
};

using turbolbm::test::count_of;
using turbolbm::test::split_lines;
using turbolbm::test::trim;

std::string between(const std::string& text, const std::string& from, const std::string& to) {
    const std::size_t b = text.find(from);
    REQUIRE_MESSAGE(b != std::string::npos, "no " << from);
    const std::size_t e = text.find(to, b + from.size());
    return text.substr(b, e == std::string::npos ? std::string::npos : e - b);
}

ProgramSource assemble_without_tail(const Rig& r) {
    const auto fe = make_front_end(r.cfg);
    AssemblerHooks hooks;
    hooks.streaming = [](std::string_view n) -> const StreamingGenerator* { return n == "streaming.inplace" ? &inplace_streaming() : nullptr; };
    hooks.fragments = [](std::string_view n) -> const FragmentGenerator* { return n == "field_write" ? &field_write_generator() : nullptr; };
    hooks.front = fe.get();
    return assemble_with(r.reg, r.cfg, hooks);
}

const std::string kProto = "static inline void f_feq_from_moments(const float rho, const float u[3], float feq[19]);";
const std::string kViewHead =
    "KERNEL void view_incoming_f(GLOBAL float* restrict out_f, const GLOBAL pop_f_t* restrict pop_f, "
    "const GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f)";

}

TEST_CASE("A4 ARCH46 assemble appends the tail") {
    const Rig r;
    const ProgramSource base = assemble_without_tail(r);
    const ProgramSource ps = assemble(r.reg, r.cfg);

    REQUIRE(ps.text.size() > base.text.size());
    CHECK(ps.text.compare(0, base.text.size(), base.text) == 0);

    constexpr std::size_t kKernels = 10;
    REQUIRE(ps.kernels.size() == kKernels);
    CHECK(base.kernels.size() == 2);
    std::vector<std::pair<std::string, std::string>> by_name;
    for (const KernelInfo& k : ps.kernels) by_name.emplace_back(k.name, k.instance);
    CHECK(by_name[2] == std::make_pair(std::string("tag_wall_adjacent"), std::string("wall_adjacent_tag")));
    CHECK(by_name[3] == std::make_pair(std::string("init_f"), std::string("init")));
    CHECK(by_name[4] == std::make_pair(std::string("view_incoming_f"), std::string("view")));
    CHECK(by_name[5] == std::make_pair(std::string("view_outgoing_f"), std::string("view")));
    CHECK(by_name[6] == std::make_pair(std::string("write_incoming_f"), std::string("view")));
    CHECK(by_name[7] == std::make_pair(std::string("refile_f"), std::string("view")));
    CHECK(by_name[8] == std::make_pair(std::string("activate_f"), std::string("view")));
    CHECK(by_name[9] == std::make_pair(std::string("prepare_f"), std::string("prepare")));
    std::sort(by_name.begin(), by_name.end());
    std::vector<std::pair<std::string, std::string>> want = {{"fused_main_lean", "main"},
                                                             {"fused_main_writing", "main"},
                                                             {"init_f", "init"},
                                                             {"tag_wall_adjacent", "wall_adjacent_tag"},
                                                             {"view_incoming_f", "view"}};
    want.emplace_back("view_outgoing_f", "view");
    want.emplace_back("write_incoming_f", "view");
    want.emplace_back("refile_f", "view");
    want.emplace_back("activate_f", "view");
    want.emplace_back("prepare_f", "prepare");
    std::sort(want.begin(), want.end());
    CHECK(by_name == want);

    const std::size_t fused = ps.text.find("KERNEL void fused_main_writing(");
    const std::size_t finit = ps.text.find("void f_init(");
    const std::size_t tag = ps.text.find("KERNEL void tag_wall_adjacent(");
    const std::size_t init = ps.text.find("KERNEL void init_f(");
    const std::size_t view = ps.text.find("KERNEL void view_incoming_f(");
    REQUIRE(fused != std::string::npos);
    REQUIRE(finit != std::string::npos);
    REQUIRE(tag != std::string::npos);
    REQUIRE(init != std::string::npos);
    REQUIRE(view != std::string::npos);
    CHECK(fused < finit);
    CHECK(finit < tag);
    CHECK(tag < init);
    CHECK(init < view);
    const std::size_t vout = ps.text.find("KERNEL void view_outgoing_f(");
    const std::size_t win = ps.text.find("KERNEL void write_incoming_f(");
    REQUIRE(vout != std::string::npos);
    REQUIRE(win != std::string::npos);
    CHECK(view < vout);
    CHECK(vout < win);
    CHECK(count_of(ps.text, "KERNEL void view_outgoing_f(") == 1);
    CHECK(count_of(ps.text, "KERNEL void write_incoming_f(") == 1);
    {
        const std::size_t prep = ps.text.find("KERNEL void prepare_f(");
        REQUIRE(prep != std::string::npos);
        CHECK(win < prep);
        CHECK(ps.text.find("KERNEL void activate_f(") < prep);
        CHECK(count_of(ps.text, "KERNEL void prepare_f(") == 1);
    }
    CHECK(count_of(ps.text, "void f_init(") == 1);
    CHECK(count_of(ps.text, "KERNEL void tag_wall_adjacent(") == 1);
    CHECK(count_of(ps.text, "KERNEL void init_f(") == 1);
    CHECK(count_of(ps.text, "KERNEL void view_incoming_f(") == 1);
    CHECK(finit >= base.text.size());

    CHECK(count_of(ps.text, kProto) == 1);
    CHECK(count_of(ps.text, "void f_feq_from_moments(") == 2);
    CHECK(count_of(base.text, "void f_feq_from_moments(") == 1);

    for (std::size_t k = 2; k < kKernels; ++k) CHECK(ps.kernels[k].shape == r.cfg.shape);
    for (std::size_t k = 2; k < kKernels; ++k) CHECK((ps.kernels[k].domain == r.cfg.block.owned));
    const KernelInfo& v = ps.kernels[4];
    REQUIRE(v.args.size() == 4);
    struct Want { const char* name; turbolbm::ArgType type; ArgSource::Kind kind; const char* src; };
    const Want wa[4] = {{"out_f", turbolbm::ArgType::buffer, ArgSource::Kind::output, "out_f"},
                        {"pop_f", turbolbm::ArgType::buffer_const, ArgSource::Kind::population, "f"},
                        {"fld_celltype", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "celltype"},
                        {"parity_f", turbolbm::ArgType::u32, ArgSource::Kind::parity, "f"}};
    for (std::size_t i = 0; i < 4; ++i) {
        INFO("view argument " << i);
        CHECK(v.args[i].name == wa[i].name);
        CHECK((v.args[i].type == wa[i].type));
        CHECK((v.args[i].src.kind == wa[i].kind));
        CHECK(v.args[i].src.name == wa[i].src);
        CHECK(v.args[i].src.component == 0u);
    }

    const std::size_t view_end = std::min(ps.text.find("KERNEL void view_outgoing_f("), ps.text.find("/* ==== kernel prepare_f ==== */"));
    const std::string vk = ps.text.substr(view, view_end == std::string::npos ? std::string::npos : view_end - view);
    const std::vector<std::string> lines = split_lines(vk);
    std::vector<std::string> t;
    for (const std::string& l : lines) {
        const std::string s = trim(l);
        if (!s.empty()) t.push_back(s);
    }
    REQUIRE(!t.empty());
    CHECK(t[0] == kViewHead);
    const std::vector<std::string> body = {
        "const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);",
        "float pop[19];",
        "for (int k = 0; k < 19; k++) pop[k] = 0.0f;",
        "if (f_is_updated(c)) f_load_in(n, xyz, parity_f, pop_f, pop);",
        "for (int k = 0; k < 19; k++) out_f[(ulong)k * N_PAD + (ulong)n] = pop[k];"};
    std::size_t at = 0;
    for (const std::string& b : body) {
        INFO("view body line: " << b);
        const auto it = std::find(t.begin() + static_cast<std::ptrdiff_t>(at), t.end(), b);
        REQUIRE(it != t.end());
        at = static_cast<std::size_t>(it - t.begin()) + 1;
    }
    CHECK(t.back() == "}");
}

TEST_CASE("block reaches the generator") {
    {
        const Rig r;
        const std::string text = assemble(r.reg, r.cfg).text;
        const std::string finit = between(text, "void f_init(", "KERNEL void tag_wall_adjacent(");
        CHECK(count_of(finit, "fld_u_ld(fld_u, (ulong)2 * 192ul + (ulong)n)") >= 1);
        CHECK(count_of(finit, "* 384ul") == 0);
    }
    {
        const Rig r({16, 6, 4});
        const std::string text = assemble(r.reg, r.cfg).text;
        const std::string finit = between(text, "void f_init(", "KERNEL void tag_wall_adjacent(");
        CHECK(count_of(finit, "fld_u_ld(fld_u, (ulong)2 * 384ul + (ulong)n)") >= 1);
        CHECK(count_of(finit, "* 192ul") == 0);
    }
}

TEST_CASE("one line map, deterministic") {
    const Rig r;
    const ProgramSource base = assemble_without_tail(r);
    const ProgramSource ps = assemble(r.reg, r.cfg);
    REQUIRE(!ps.text.empty());
    CHECK(ps.text.back() == '\n');
    const std::uint32_t count = static_cast<std::uint32_t>(count_of(ps.text, "\n"));
    const std::uint32_t base_count = static_cast<std::uint32_t>(count_of(base.text, "\n"));
    REQUIRE(count > base_count);
    const std::size_t prep_at = ps.text.find("/* ==== kernel prepare_f ==== */");
    const std::uint32_t old_count = prep_at == std::string::npos ? count : static_cast<std::uint32_t>(count_of(ps.text.substr(0, prep_at), "\n"));
    for (std::uint32_t l = 1; l <= count; ++l) {
        if (!ps.lines.lookup(l).has_value()) {
            FAIL("line " << l << " has no origin");
            break;
        }
    }
    CHECK(!ps.lines.lookup(count + 1).has_value());
    const auto line_of = [&](const std::string& head) {
        const std::size_t at = ps.text.find(head);
        REQUIRE(at != std::string::npos);
        return static_cast<std::uint32_t>(count_of(ps.text.substr(0, at), "\n")) + 1;
    };
    const std::uint32_t refile_line = line_of("KERNEL void refile_f(");
    const std::uint32_t activate_line = line_of("KERNEL void activate_f(");
    REQUIRE(refile_line < activate_line);
    REQUIRE(refile_line > base_count);
    std::size_t n_stream = 0, n_views = 0;
    for (std::uint32_t l = base_count + 1; l <= old_count; ++l) {
        const auto o = ps.lines.lookup(l);
        REQUIRE(o.has_value());
        const std::string& file = o->first.file;
        if (l < refile_line) CHECK_MESSAGE((file == "gen:streaming.inplace" || file == "gen:views"), "line " << l << " origin " << o->first.module << " " << file);
        else CHECK_MESSAGE(file == "gen:geometry", "line " << l << " origin " << o->first.module << " " << file);
        if (file == "gen:streaming.inplace") ++n_stream;
        if (file == "gen:views") ++n_views;
    }
    CHECK(n_stream > 0);
    CHECK(n_views > 0);
    const std::uint32_t view_line = line_of("KERNEL void view_incoming_f(");
    for (std::uint32_t l = view_line; l < refile_line; ++l) {
        const auto o = ps.lines.lookup(l);
        REQUIRE(o.has_value());
        CHECK(o->first.module == "framework");
        CHECK(o->first.file == "gen:views");
    }
    for (std::uint32_t l = refile_line; l <= old_count; ++l) {
        const auto o = ps.lines.lookup(l);
        REQUIRE(o.has_value());
        CHECK(o->first.module == "framework");
        CHECK(o->first.file == "gen:geometry");
    }
    std::size_t force_fragment_lines = 0;
    for (std::uint32_t l = old_count + 1; l <= count; ++l) {
        const auto o = ps.lines.lookup(l);
        REQUIRE(o.has_value());
        CHECK_MESSAGE((o->first.module == "framework" || o->first.module == "force.uniform"), "line " << l << " origin " << o->first.module << " " << o->first.file);
        if (o->first.module == "force.uniform") ++force_fragment_lines;
        CHECK(o->first.file != "gen:views");
        CHECK(o->first.file != "gen:geometry");
        CHECK(o->first.file != "gen:streaming.inplace");
    }
    CHECK(force_fragment_lines > 0);
    for (std::uint32_t l = 1; l <= base_count; ++l) {
        const auto a = base.lines.lookup(l), b = ps.lines.lookup(l);
        REQUIRE(a.has_value());
        REQUIRE(b.has_value());
        if (a->first.module != b->first.module || a->first.file != b->first.file || a->second != b->second) {
            FAIL("line " << l << " maps differently with the tail");
            break;
        }
    }

    const ProgramSource again = assemble(r.reg, r.cfg);
    CHECK(again.text == ps.text);
    REQUIRE(again.kernels.size() == ps.kernels.size());
    for (std::size_t k = 0; k < ps.kernels.size(); ++k) CHECK(again.kernels[k].name == ps.kernels[k].name);
}

TEST_CASE("view kernel arguments, parity element u32, output buffer of kind output") {
    const Rig r;
    const ProgramSource ps = assemble(r.reg, r.cfg);
    const auto it = std::find_if(ps.kernels.begin(), ps.kernels.end(), [](const KernelInfo& k) { return k.name == "view_incoming_f"; });
    REQUIRE(it != ps.kernels.end());
    const KernelInfo& v = *it;
    REQUIRE(v.args.size() == 4);
    CHECK(v.args[3].name == "parity_f");
    CHECK((v.args[3].elem == Elem::u32));
    CHECK((v.args[0].src.kind == ArgSource::Kind::output));
    CHECK(v.args[0].name == "out_f");
    CHECK(v.args[0].src.name == "out_f");
}

TEST_CASE("the view kernel returns for a thread outside the block before any buffer access") {
    const Rig r(std::array<std::uint32_t, 3>{7, 5, 3});
    const ProgramSource ps = assemble(r.reg, r.cfg);
    const std::size_t head = ps.text.find("KERNEL void view_incoming_f(");
    REQUIRE(head != std::string::npos);
    const std::size_t brace = ps.text.find('{', head);
    REQUIRE(brace != std::string::npos);
    const std::string body = ps.text.substr(brace);
    const std::size_t ret = body.find("return");
    REQUIRE(ret != std::string::npos);
    std::size_t first = std::string::npos;
    for (const char* a : {"fld_celltype_ld(", "f_load_in(", "out_f[", "pop_f["})
        first = std::min(first, body.find(a));
    REQUIRE(first != std::string::npos);
    CHECK(ret < first);
}

TEST_CASE("reserved instance names are rejected") {
    for (const char* name : {"init", "view", "wall_adjacent_tag"}) {
        INFO("instance " << name);
        Rig r;
        r.cfg.instances = {{name, {"f"}}};
        bool thrown = false;
        try {
            (void)assemble(r.reg, r.cfg);
        } catch (const AssemblyError& e) {
            thrown = true;
            CHECK((e.code() == ErrorCode::E_CONFLICT));
            CHECK(e.requirement() == "ARCH-39");
            CHECK(std::string(e.what()).find(name) != std::string::npos);
        }
        CHECK(thrown);
    }
}

TEST_CASE("A3 unknown streaming") {
    Rig r;
    r.cfg.streaming["f"] = "streaming.no_such_generator";
    bool thrown = false;
    try {
        (void)assemble(r.reg, r.cfg);
    } catch (const AssemblyError& e) {
        thrown = true;
        CHECK((e.code() == ErrorCode::E_UNKNOWN_GENERATOR));
        CHECK(std::string(e.what()).find("streaming.no_such_generator") != std::string::npos);
    }
    CHECK(thrown);
}

TEST_CASE("the assembled program has no 3-component vector parameter and inlines its tail helpers") {
    const Rig r;
    const std::string text = assemble(r.reg, r.cfg).text;
    const auto rep = turbolbm::test::scan_vector3_parameters(text);
    CHECK(rep.heads > 6u);
    for (const auto& h : rep.offenders) MESSAGE("3-component vector parameter: " << h);
    CHECK(rep.offenders.empty());

    const std::vector<std::string> lines = split_lines(text);
    std::size_t head = lines.size();
    for (std::size_t i = 0; i < lines.size(); ++i)
        if (lines[i].rfind("static inline void f_init(", 0) == 0) head = i;
    REQUIRE(head < lines.size());
    REQUIRE(head > 0);
    CHECK(lines[head - 1] == "__attribute__((always_inline))");
    CHECK(lines[head].find("const uint4 xyz") != std::string::npos);
    CHECK(count_of(text, kProto) == 1);
    const std::string tail = text.substr(text.find("void f_init("));
    CHECK(count_of(tail, "uint3") == 0);
    CHECK(count_of(tail, "float3") == 0);
    CHECK(count_of(tail, "int3") == 0);
}

TEST_CASE("prototype schedule") {
    const Rig r;
    const ProgramSource ps = assemble(r.reg, r.cfg);
    const ActiveSet active = resolve(r.reg, r.cfg.modules);
    const turbolbm::sim::Schedule s = turbolbm::sim::prototype_schedule(ps, active, r.cfg);

    const auto strs = [](std::initializer_list<const char*> l) { return std::vector<std::string>(l.begin(), l.end()); };
    REQUIRE(s.setup.size() == 3);
    CHECK(s.setup[0].name == "wall_adjacent_tag");
    CHECK(s.setup[0].kernel == "tag_wall_adjacent");
    CHECK(s.setup[0].domain == "cells");
    CHECK(s.setup[0].reads == strs({"celltype"}));
    CHECK(s.setup[0].writes == strs({"celltype:wall_adjacent"}));
    CHECK(s.setup[1].name == "prepare");
    CHECK(s.setup[1].kernel == "prepare_f");
    CHECK(s.setup[1].domain == "cells");
    CHECK(s.setup[1].reads == strs({"celltype", "rho", "u"}));
    CHECK(s.setup[1].writes == strs({"u"}));
    const std::size_t init_at = 2;
    CHECK(s.setup[init_at].name == "init");
    CHECK(s.setup[init_at].kernel == "init_f");
    CHECK(s.setup[init_at].domain == "cells");
    CHECK(s.setup[init_at].reads == strs({"celltype", "rho", "u"}));
    CHECK(s.setup[init_at].writes == strs({"f"}));

    REQUIRE(s.steps.size() == 2);
    const turbolbm::sim::StepClass& lean = s.step_class("lean");
    const turbolbm::sim::StepClass& writing = s.step_class("writing");
    REQUIRE(lean.passes.size() == 1);
    REQUIRE(writing.passes.size() == 1);
    CHECK(lean.passes[0].kernel == "fused_main_lean");
    CHECK(writing.passes[0].kernel == "fused_main_writing");
    CHECK(lean.passes[0].domain == "cells");
    CHECK_THROWS_AS((void)s.step_class("x"), turbolbm::Error);
}
