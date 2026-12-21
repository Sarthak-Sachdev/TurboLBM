#include <ostream>

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../../common/service_kernels_cut.hpp"
#include "../modules_core/modules_root.hpp"
#include "model/assembler/assembler.hpp"
#include "model/assembler/plan.hpp"
#include "model/lattice/lattice.hpp"
#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "model/registry/registry.hpp"
#include "model/program/health.hpp"
#include "model/program/program.hpp"
#include "../../common/text_util.hpp"

using namespace turbolbm::model;

namespace {

struct Case {
    const char* lattice;
    std::array<std::uint32_t, 3> box;
};
const Case kCases[2] = {{"d2q9", {8, 6, 1}}, {"d3q19", {8, 6, 4}}};

ModelConfig config(const Case& cs, const char* streaming, Elem storage, bool with_sums, bool with_health, bool with_force) {
    ModelConfig c;
    c.modules = {std::string("lattice.") + cs.lattice, streaming, "boundary.wall", "collision.srt", "output.fields"};
    if (with_force) c.modules.push_back("force.uniform");
    if (with_sums) c.modules.push_back("observe.sums");
    if (with_health) c.modules.push_back("observe.health");
    c.storage["f"] = storage;
    c.wall = WallMode::one_step;
    c.flavours = {Flavour::lean, Flavour::writing};
    c.block = BlockGeometry{cs.box, {false, false, false}, 0};
    c.derived_outputs = {"rho", "u"};
    c.params["omega"] = ParamValue{{1.7}, false};
    c.f16s = F16sVariant::software;
    return c;
}

ModuleRegistry load() {
    ModuleRegistry r;
    r.load_tree(turbolbm_m08::modules_root());
    return r;
}

using turbolbm::test::split_lines;
using turbolbm::test::trim;
using turbolbm::test::count_of;
using turbolbm::test::kernel_lines;
using turbolbm::test::find_kernel;
using turbolbm::test::kernel_names;

std::ptrdiff_t find_run(const std::vector<std::string>& lines, const std::vector<std::string>& run, std::size_t from = 0) {
    if (from > lines.size()) return -1;
    const auto it = std::search(lines.begin() + static_cast<std::ptrdiff_t>(from), lines.end(), run.begin(), run.end());
    return it == lines.end() ? -1 : it - lines.begin();
}

std::vector<std::string> helper(const std::string& name, const std::string& tree_line) {
    return {"static ulong " + name + "(__local ulong* r, const ulong v)",
            "{",
            "const uint lid = (uint)get_local_id(0);",
            "r[lid] = v;",
            "barrier(CLK_LOCAL_MEM_FENCE);",
            "for (uint h = (uint)get_local_size(0) >> 1; h > 0u; h >>= 1) {",
            tree_line,
            "barrier(CLK_LOCAL_MEM_FENCE);",
            "}",
            "const ulong t = r[0];",
            "barrier(CLK_LOCAL_MEM_FENCE);",
            "return t;",
            "}"};
}
std::vector<std::string> helper_add() { return helper("turbolbm_group_add", "if (lid < h) r[lid] = r[lid] + r[lid + h];"); }
std::vector<std::string> helper_min() { return helper("turbolbm_group_min", "if (lid < h) r[lid] = min(r[lid], r[lid + h]);"); }

const char kAxis[3] = {'x', 'y', 'z'};

std::vector<std::string> health_body(const turbolbm::Lattice& lat, std::uint64_t owned, const std::vector<std::string>& cell_lines, const std::string& call) {
    const std::string q = std::to_string(lat.q);
    std::vector<std::string> w = {"{",
                                  "__local ulong hc_r[256];",
                                  "ulong bad = 0ul;",
                                  "ulong fast = 0ul;",
                                  "ulong first_bad = 0xFFFFFFFFFFFFFFFFul;",
                                  "ulong first_fast = 0xFFFFFFFFFFFFFFFFul;",
                                  "float u2 = 0.0f;",
                                  "const ulong gid = (ulong)get_global_id(0);",
                                  "if (gid < " + std::to_string(owned) + "ul) {"};
    for (const std::string& l : cell_lines) w.push_back(l);
    w.push_back("const celltype_t c = fld_celltype_ld(fld_celltype, (ulong)n);");
    w.push_back("if (f_is_updated(c)) {");
    w.push_back("float pop[" + q + "];");
    w.push_back(call);
    w.push_back("uint inv = 0u;");
    for (int k = 0; k < lat.q; ++k) w.push_back("if (!(fabs(pop[" + std::to_string(k) + "]) < 0x1.ffep0f)) inv = 1u;");
    w.push_back("float s = pop[0];");
    for (int k = 1; k < lat.q; ++k) w.push_back("s = s + pop[" + std::to_string(k) + "];");
    w.push_back("const float rho = s + 1.0f;");
    w.push_back("if (!(rho > 0.0f)) inv = 1u;");
    for (int a = 0; a < lat.dim; ++a) w.push_back(std::string("float j") + kAxis[a] + " = 0.0f;");
    for (int k = 1; k < lat.q; ++k)
        for (int a = 0; a < lat.dim; ++a) {
            const int c = lat.c[static_cast<std::size_t>(k)][static_cast<std::size_t>(a)];
            if (c == 0) continue;
            const std::string j = std::string("j") + kAxis[a];
            w.push_back(j + " = " + j + (c > 0 ? " + " : " - ") + "pop[" + std::to_string(k) + "];");
        }
    w.push_back("if (inv != 0u) {");
    w.push_back("bad = 1ul;");
    w.push_back("first_bad = gid;");
    w.push_back("} else {");
    std::string jj = "const float jj = jx * jx + jy * jy";
    if (lat.dim == 3) jj += " + jz * jz";
    w.push_back(jj + ";");
    w.push_back("const float rr = rho * rho;");
    w.push_back("if (jj > hc_lim2 * rr) {");
    w.push_back("fast = 1ul;");
    w.push_back("first_fast = gid;");
    w.push_back("}");
    w.push_back("u2 = jj / rr;");
    w.push_back("}");
    w.push_back("}");
    w.push_back("}");
    w.push_back("const ulong grp = (ulong)get_group_id(0);");
    w.push_back("const ulong r0 = turbolbm_group_add(hc_r, bad);");
    w.push_back("const ulong r1 = turbolbm_group_add(hc_r, fast);");
    w.push_back("const ulong r2 = turbolbm_group_min(hc_r, first_bad);");
    w.push_back("const ulong r3 = turbolbm_group_min(hc_r, first_fast);");
    w.push_back("const ulong r4 = ~turbolbm_group_min(hc_r, ~(ulong)as_uint(u2));");
    w.push_back("if (get_local_id(0) == 0) {");
    for (int c = 0; c < 5; ++c) w.push_back("hc_part[grp * 5ul + " + std::to_string(c) + "ul] = r" + std::to_string(c) + ";");
    w.push_back("}");
    w.push_back("}");
    return w;
}

std::vector<std::string> combine_body() {
    std::vector<std::string> w = {"{",
                                  "__local ulong hc_r[256];",
                                  "const uint lid = (uint)get_local_id(0);",
                                  "const uint lsz = (uint)get_local_size(0);",
                                  "ulong a0 = 0ul;",
                                  "ulong a1 = 0ul;",
                                  "ulong m2 = 0xFFFFFFFFFFFFFFFFul;",
                                  "ulong m3 = 0xFFFFFFFFFFFFFFFFul;",
                                  "ulong m4 = 0xFFFFFFFFFFFFFFFFul;",
                                  "for (ulong g = (ulong)lid; g < hc_groups; g += (ulong)lsz) {",
                                  "a0 = a0 + hc_part[g * 5ul];",
                                  "a1 = a1 + hc_part[g * 5ul + 1ul];",
                                  "m2 = min(m2, hc_part[g * 5ul + 2ul]);",
                                  "m3 = min(m3, hc_part[g * 5ul + 3ul]);",
                                  "m4 = min(m4, ~hc_part[g * 5ul + 4ul]);",
                                  "}",
                                  "const ulong r0 = turbolbm_group_add(hc_r, a0);",
                                  "const ulong r1 = turbolbm_group_add(hc_r, a1);",
                                  "const ulong r2 = turbolbm_group_min(hc_r, m2);",
                                  "const ulong r3 = turbolbm_group_min(hc_r, m3);",
                                  "const ulong r4 = ~turbolbm_group_min(hc_r, m4);",
                                  "if (lid == 0u) {"};
    for (int c = 0; c < 5; ++c) w.push_back("hc_res[(ulong)hc_slot * 5ul + " + std::to_string(c) + "ul] = r" + std::to_string(c) + ";");
    w.push_back("}");
    w.push_back("}");
    return w;
}

}

TEST_CASE("health text: health_f, health_combine and helpers; D2Q9 8x6 and D3Q19 8x6x4, f32 and f16c, both generators; sums and force.uniform on and off; without the module nothing changes") {
    const ModuleRegistry reg = load();
    const char* const modules[2] = {"streaming.inplace", "streaming.two_array"};
    for (const Case& cs : kCases)
        for (const Elem storage : {Elem::f32, Elem::f16c})
            for (const char* module : modules)
                for (const bool with_sums : {true, false})
                    for (const bool with_force : {true, false}) {
                        INFO("lattice " << cs.lattice << ", storage " << (storage == Elem::f32 ? "f32" : "f16c") << ", streaming module " << module << ", observe.sums " << with_sums << ", force.uniform " << with_force);
                        const ModelConfig cfg = config(cs, module, storage, with_sums, true, with_force);
                        const ProgramSource ps = assemble(reg, cfg);
                        const ProgramSource base = assemble(reg, config(cs, module, storage, with_sums, false, with_force));
                        const std::string& text = ps.text;
                        const turbolbm::Lattice& lat = turbolbm::lattice(cs.lattice);
                        const std::uint64_t owned = static_cast<std::uint64_t>(cs.box[0]) * cs.box[1] * cs.box[2];

                        const std::vector<std::string> all = split_lines(text);
                        std::size_t first = 0, last = 0, in_section = 0;
                        for (std::size_t i = 1; i <= all.size(); ++i) {
                            const auto o = ps.lines.lookup(static_cast<std::uint32_t>(i));
                            if (o && o->first.module == "framework" && o->first.file == "gen:health") {
                                if (in_section++ == 0) first = i;
                                last = i;
                            }
                        }
                        REQUIRE(in_section > 0);
                        CHECK(last - first + 1 == in_section);

                        std::string rest;
                        for (std::size_t i = 1; i <= all.size(); ++i)
                            if (i < first || i > last) rest += all[i - 1] + "\n";
                        CHECK(rest == base.text);
                        CHECK(turbolbm_test::before_service_kernels(text) == turbolbm_test::before_service_kernels(base.text));
                        for (const char* word : {"health", "hc_part", "hc_res", "hc_lim2", "turbolbm_group_add", "turbolbm_group_min"}) CHECK(count_of(base.text, word) == 0);
                        std::vector<std::string> names = kernel_names(ps);
                        const std::vector<std::string> base_names = kernel_names(base);
                        const auto health_at = std::find(names.begin(), names.end(), "health_f");
                        REQUIRE(health_at != names.end());
                        REQUIRE(health_at + 1 != names.end());
                        CHECK(*(health_at + 1) == "health_combine");
                        CHECK(std::count(names.begin(), names.end(), "health_f") == 1);
                        CHECK(std::count(names.begin(), names.end(), "health_combine") == 1);
                        std::vector<std::string> without = names;
                        without.erase(std::remove_if(without.begin(), without.end(), [](const std::string& n) { return n == "health_f" || n == "health_combine"; }), without.end());
                        CHECK(without == base_names);
                        REQUIRE(health_at != names.begin());
                        if (with_sums) CHECK(*(health_at - 1) == "exact_combine");
                        else CHECK(*(health_at - 1) != "exact_combine");
                        if (with_force) {
                            REQUIRE(health_at + 2 != names.end());
                            CHECK(*(health_at + 2) == "prepare_f");
                            CHECK(names.back() == "prepare_f");
                        } else {
                            CHECK(names.back() == "health_combine");
                        }
                        CHECK(count_of(text, "KERNEL void health_f(") == 1);
                        CHECK(count_of(text, "KERNEL void health_combine(") == 1);
                        CHECK(count_of(text, "KERNEL void health_") == 2);
                        CHECK(count_of(text, "static ulong turbolbm_group_add(") == 1);
                        CHECK(count_of(text, "static ulong turbolbm_group_min(") == 1);
                        {
                            std::size_t last_head = 0, marker = all.size() + 1;
                            for (std::size_t i = 1; i < first; ++i)
                                if (trim(all[i - 1]).rfind("KERNEL void ", 0) == 0) last_head = i;
                            for (std::size_t i = last + 1; i <= all.size(); ++i)
                                if (trim(all[i - 1]).rfind("/* ==== kernel prepare_f", 0) == 0) {
                                    marker = i;
                                    break;
                                }
                            REQUIRE(last_head > 0);
                            std::string last_kernel;
                            for (const std::string& n : base_names)
                                if (n != "prepare_f") last_kernel = n;
                            REQUIRE(!last_kernel.empty());
                            CHECK(trim(all[last_head - 1]).rfind("KERNEL void " + last_kernel + "(", 0) == 0);
                            if (with_force) CHECK(marker == last + 1);
                            else CHECK(marker == all.size() + 1);
                        }

                        std::vector<std::string> sec;
                        for (std::size_t i = first; i <= last; ++i) {
                            const std::string l = trim(all[i - 1]);
                            if (!l.empty()) sec.push_back(l);
                        }
                        const std::ptrdiff_t add_at = find_run(sec, helper_add());
                        REQUIRE(add_at >= 0);
                        const std::ptrdiff_t min_at = find_run(sec, helper_min());
                        REQUIRE(min_at >= 0);
                        CHECK(sec.front() == helper_add().front());
                        const std::string health_head = "KERNEL void health_f(GLOBAL ulong* restrict hc_part, const GLOBAL pop_f_t* restrict pop_f, const GLOBAL fld_celltype_t* restrict fld_celltype, const uint parity_f, const float hc_lim2)";
                        const std::string combine_head = "KERNEL void health_combine(const GLOBAL ulong* restrict hc_part, GLOBAL ulong* restrict hc_res, const ulong hc_groups, const uint hc_slot)";
                        const std::ptrdiff_t health_head_at = find_run(sec, {health_head});
                        const std::ptrdiff_t combine_head_at = find_run(sec, {combine_head});
                        REQUIRE(health_head_at >= 0);
                        REQUIRE(combine_head_at >= 0);
                        CHECK(static_cast<std::size_t>(add_at) < static_cast<std::size_t>(min_at));
                        CHECK(static_cast<std::size_t>(min_at) + helper_min().size() <= static_cast<std::size_t>(health_head_at));
                        CHECK(health_head_at < combine_head_at);

                        {
                            const std::vector<std::string> lines = kernel_lines(text, "KERNEL void health_combine(");
                            REQUIRE(lines.size() == 1 + combine_body().size());
                            CHECK(lines.front() == combine_head);
                            CHECK(std::vector<std::string>(lines.begin() + 1, lines.end()) == combine_body());
                        }

                        const std::vector<std::string> lines = kernel_lines(text, "KERNEL void health_f(");
                        REQUIRE(lines.size() > 30);
                        CHECK(lines.front() == health_head);
                        CHECK(lines.back() == "}");
                        CHECK(std::count(lines.begin(), lines.end(), "barrier(CLK_LOCAL_MEM_FENCE);") == 0);
                        for (const std::string& l : lines) CHECK(l.find("return") == std::string::npos);

                        const std::vector<std::string> vlines = kernel_lines(text, "KERNEL void view_incoming_f(");
                        std::vector<std::string> cell_lines, call;
                        for (const std::string& l : vlines) {
                            if (l.rfind("const index_t id =", 0) == 0 || l.rfind("const uint4 xyz =", 0) == 0 || l.rfind("const index_t n =", 0) == 0) cell_lines.push_back(l);
                            if (l.rfind("if (f_is_updated(c)) ", 0) == 0) call.push_back(l.substr(std::string("if (f_is_updated(c)) ").size()));
                        }
                        REQUIRE(cell_lines.size() == 3);
                        REQUIRE(call.size() == 1);
                        const std::vector<std::string> want = health_body(lat, owned, cell_lines, call[0]);
                        REQUIRE(lines.size() == want.size() + 1);
                        for (std::size_t i = 0; i < want.size(); ++i) {
                            INFO("line " << i + 1 << " of health_f");
                            CHECK(lines[i + 1] == want[i]);
                        }
                        {
                            std::string joined;
                            for (const std::string& l : lines) joined += l + "\n";
                            CHECK(count_of(joined, "pop_f_ld(") == 0);
                            CHECK(count_of(joined, "pop_f_st(") == 0);
                            CHECK(count_of(joined, "pop_f[") == 0);
                            CHECK(count_of(joined, "load_in(") == 1);
                            CHECK(count_of(joined, "load_out(") == 0);
                            CHECK(count_of(joined, "atomic") == 0);
                            CHECK(count_of(joined, "isnan") + count_of(joined, "isinf") + count_of(joined, "isfinite") == 0);
                            CHECK(count_of(joined, "sqrt") == 0);
                        }

                        const KernelInfo* hk = find_kernel(ps, "health_f");
                        const KernelInfo* comb = find_kernel(ps, "health_combine");
                        const KernelInfo* vi = find_kernel(ps, "view_incoming_f");
                        REQUIRE(hk != nullptr);
                        REQUIRE(comb != nullptr);
                        REQUIRE(vi != nullptr);
                        for (const KernelInfo* k : {hk, comb}) {
                            INFO("kernel " << k->name);
                            CHECK((k->role == KernelRole::view));
                            CHECK(k->instance == "view");
                            CHECK((k->shape == LaunchShape::linear));
                            CHECK((k->domain == cfg.block.owned));
                        }
                        REQUIRE(hk->args.size() == 5);
                        struct Want {
                            const char* name;
                            turbolbm::ArgType type;
                            ArgSource::Kind kind;
                            const char* src;
                        };
                        const Want w[5] = {{"hc_part", turbolbm::ArgType::buffer, ArgSource::Kind::output, "hc_part"},
                                           {"pop_f", turbolbm::ArgType::buffer_const, ArgSource::Kind::population, "f"},
                                           {"fld_celltype", turbolbm::ArgType::buffer_const, ArgSource::Kind::field, "celltype"},
                                           {"parity_f", turbolbm::ArgType::u32, ArgSource::Kind::parity, "f"},
                                           {"hc_lim2", turbolbm::ArgType::f32, ArgSource::Kind::output, "hc_lim2"}};
                        for (std::size_t i = 0; i < 5; ++i) {
                            INFO("argument " << i);
                            CHECK(hk->args[i].name == w[i].name);
                            CHECK((hk->args[i].type == w[i].type));
                            CHECK((hk->args[i].src.kind == w[i].kind));
                            CHECK(hk->args[i].src.name == w[i].src);
                            CHECK(hk->args[i].src.component == 0u);
                        }
                        CHECK((hk->args[0].elem == Elem::i64));
                        CHECK((hk->args[1].elem == storage));
                        CHECK((hk->args[2].elem == vi->args[2].elem));
                        REQUIRE(comb->args.size() == 4);
                        const Want wc[4] = {{"hc_part", turbolbm::ArgType::buffer_const, ArgSource::Kind::output, "hc_part"},
                                            {"hc_res", turbolbm::ArgType::buffer, ArgSource::Kind::output, "hc_res"},
                                            {"hc_groups", turbolbm::ArgType::u64, ArgSource::Kind::output, "hc_groups"},
                                            {"hc_slot", turbolbm::ArgType::u32, ArgSource::Kind::output, "hc_slot"}};
                        for (std::size_t i = 0; i < 4; ++i) {
                            INFO("combine argument " << i);
                            CHECK(comb->args[i].name == wc[i].name);
                            CHECK((comb->args[i].type == wc[i].type));
                            CHECK((comb->args[i].src.kind == wc[i].kind));
                            CHECK(comb->args[i].src.name == wc[i].src);
                        }
                        CHECK((comb->args[0].elem == Elem::i64));
                        CHECK((comb->args[1].elem == Elem::i64));
                    }
}

TEST_CASE("health text with observe.force active and observe.sums absent: the health section follows exact_combine and precedes prepare_f; the shared helpers appear once") {
    const ModuleRegistry reg = load();
    for (const char* module : {"streaming.inplace", "streaming.two_array"})
        for (const bool with_force : {true, false}) {
            INFO("streaming module " << module << ", force.uniform " << with_force);
            ModelConfig cfg = config(kCases[1], module, Elem::f32, false, false, with_force);
            cfg.modules.push_back("observe.force");
            ModelConfig cfg_h = cfg;
            cfg_h.modules.push_back("observe.health");
            const ProgramSource base = assemble(reg, cfg);
            const ProgramSource ps = assemble(reg, cfg_h);
            const std::string& text = ps.text;
            const std::vector<std::string> names = kernel_names(ps);
            const std::vector<std::string> base_names = kernel_names(base);
            CHECK(count_of(text, "KERNEL void sum_incoming_f(") == 0);
            const auto force_at = std::find(names.begin(), names.end(), "force_f");
            const auto combine_at = std::find(names.begin(), names.end(), "exact_combine");
            const auto health_at = std::find(names.begin(), names.end(), "health_f");
            REQUIRE(force_at != names.end());
            REQUIRE(combine_at != names.end());
            REQUIRE(health_at != names.end());
            CHECK(force_at < combine_at);
            CHECK(health_at == combine_at + 1);
            REQUIRE(health_at + 1 != names.end());
            CHECK(*(health_at + 1) == "health_combine");
            if (with_force) {
                REQUIRE(health_at + 2 != names.end());
                CHECK(*(health_at + 2) == "prepare_f");
                CHECK(names.back() == "prepare_f");
            } else {
                CHECK(names.back() == "health_combine");
            }
            std::vector<std::string> without = names;
            without.erase(std::remove_if(without.begin(), without.end(), [](const std::string& n) { return n == "health_f" || n == "health_combine"; }), without.end());
            CHECK(without == base_names);
            CHECK(text.find("KERNEL void exact_combine(") < text.find("KERNEL void health_f("));
            if (with_force) CHECK(text.find("KERNEL void health_combine(") < text.find("/* ==== kernel prepare_f"));
            for (const char* once : {"static inline long turbolbm_fx(", "static inline void turbolbm_acc(", "static void turbolbm_group_sum(", "static ulong turbolbm_group_add(", "static ulong turbolbm_group_min(", "KERNEL void health_f(", "KERNEL void health_combine(", "KERNEL void exact_combine(", "KERNEL void force_f("}) {
                INFO("text " << once);
                CHECK(count_of(text, once) == 1);
            }
            const std::vector<std::string> all = split_lines(text);
            std::string rest;
            for (std::size_t i = 1; i <= all.size(); ++i) {
                const auto o = ps.lines.lookup(static_cast<std::uint32_t>(i));
                if (!(o && o->first.module == "framework" && o->first.file == "gen:health")) rest += all[i - 1] + "\n";
            }
            CHECK(rest == base.text);
        }
}

TEST_CASE("health text: the module needs only velocity:f; both modules of the reductions can be active together; has_health and health_set") {
    const ModuleRegistry reg = load();
    const Module* m = reg.find("observe.health");
    REQUIRE(m != nullptr);
    CHECK(m->name == "observe.health");
    CHECK(m->requires_ == std::vector<std::string>{"velocity:f"});
    CHECK(m->conflicts.empty());
    CHECK(m->provides.empty());
    CHECK_FALSE(m->generator.has_value());
    CHECK(m->params.empty());
    CHECK(m->fields.empty());
    CHECK(m->fragments.empty());
    CHECK(m->passes.empty());
    CHECK(m->state.empty());

    const ModelConfig cfg = config(kCases[0], "streaming.inplace", Elem::f32, true, true, false);
    const ModelConfig cfg_without = config(kCases[0], "streaming.inplace", Elem::f32, true, false, false);
    const ActiveSet active = resolve(reg, cfg.modules);
    const ActiveSet active_without = resolve(reg, cfg_without.modules);
    const ModelRegistry registry = build_registry(active, cfg);
    const ModelRegistry registry_without = build_registry(active_without, cfg_without);
    const ProgramPlan with{cfg, active, registry, {}, {}};
    const ProgramPlan without{cfg_without, active_without, registry_without, {}, {}};
    CHECK(has_health(with));
    CHECK_FALSE(has_health(without));
    CHECK(health_set(with) == "f");
    CHECK(kHealthComponents == 5u);
}
